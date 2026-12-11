use super::kernel::plane_span_conv_kernel;
use crate::kernels::tiled::routines::{
    PlaneWindowConvBlueprint, PlaneWindowConvRoutine, PlaneWindowConvSettings, UnitBlock,
};
use crate::kernels::tiled::{
    ConvDecline, ConvEpilogueTensors, ConvPartitioning, epilogue_width, ConvPhasing, ConvProblem, ConvTensors,
    SpatialDim,
};
use crate::launch::SpatialWindow;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::{SequenceArg, TensorBinding};
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{BoundaryPolicy, Decline, Vectorization};
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::unit::UnitRegistersMicrokernel;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, Routine};
use cubek_std::{Hardware, InputBinding};

/// The packed sequences of a span convolution, which the kernel reads from its table alone: how
/// many there are, the longest span's rows, and the ring's columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvSpans {
    pub sequences: usize,
    pub max_rows: usize,
    pub columns: usize,
}

/// The operands of a causal per-channel convolution over packed sequences, each a span of rows
/// whose past sits in a ring of its slot.
///
/// - `input` and `out`: `[1, rows, channels]`, dense.
/// - `weight`: `[channels, taps, 1]`, channels innermost in memory.
/// - `ring`: `[slots, columns, channels]` at the input's element, dense, advanced in place.
/// - `table`: `u32` `[sequences, 4]`: slot, positions held, first row, rows.
/// - `epilogue`: what follows each cell's sum, where anything does.
#[derive(Clone)]
pub struct ConvSpanTensors {
    pub input: TensorBinding,
    pub weight: TensorBinding,
    pub out: TensorBinding,
    pub ring: TensorBinding,
    pub table: TensorBinding,
    pub epilogue: Option<ConvEpilogueTensors>,
}

/// The tiled forward's plane window routine over packed sequences: the per-channel problem
/// stated as a batch of `sequences` spans of `max_rows`, its planes laid as the plane window
/// routine lays them, each box placed in the kernel at its sequence's rows, the positions before a
/// span read from its ring. Decode is this routine at one row a sequence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneSpanConvRoutine;

impl Routine for PlaneSpanConvRoutine {
    type Problem = ConvProblem;
    type Microkernel = UnitRegistersMicrokernel;
    type Settings = PlaneWindowConvSettings;
    type Blueprint = PlaneWindowConvBlueprint;
    type Partitioning = ConvPartitioning;

    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        PlaneWindowConvRoutine::settings(hw)
    }

    fn vectorize(
        microkernel: &UnitRegistersMicrokernel,
        partitioning: &ConvPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        PlaneWindowConvRoutine::vectorize(microkernel, partitioning, vectorization);
    }

    fn estimate(
        problem: &ConvProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        PlaneWindowConvRoutine::estimate(problem, blueprint, grid, estimate);
    }

    /// The plane window routine's launch, its unit block deepened to every row that reads the
    /// ring where the setting's is shallower: only the units of a span's first row block read the
    /// ring, so each writes its advance after its own reads.
    fn prepare(
        hw: &Hardware,
        problem: &ConvProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let spatial = &problem.spatial[0];
        let past_rows = (spatial.tap_count - 1) * spatial.window.dilation;
        let ring_readers = past_rows.min(spatial.out_cells).max(1);
        let (blueprint, grid) = PlaneWindowConvRoutine::prepare(hw, problem, settings)?;
        if blueprint.microkernel.rows >= ring_readers {
            return Ok((blueprint, grid));
        }
        let deeper = PlaneWindowConvSettings {
            block: UnitBlock::Fixed {
                rows: ring_readers,
                columns: blueprint.microkernel.settings.columns.get(),
            },
            ..*settings
        };
        let (blueprint, grid) = PlaneWindowConvRoutine::prepare(hw, problem, &deeper)?;
        match blueprint.microkernel.rows >= ring_readers {
            true => Ok((blueprint, grid)),
            false => Err(ConvDecline::SpanBlockRows.into()),
        }
    }
}

/// The causal per-channel convolution of `tensors` over the packed sequences `spans`, taps
/// `dilation` apart, the output and the epilogue's operands of `out_element` and every other
/// operand of `element`, launched on `client` at `settings` or at the first setting that serves.
/// The ring is advanced by the same launch.
///
/// # Errors
///
/// Why the routine cannot run these operands on this device.
pub fn launch_spans(
    client: &Client,
    tensors: ConvSpanTensors,
    spans: ConvSpans,
    dilation: usize,
    element: ElemType,
    out_element: ElemType,
    settings: Option<PlaneWindowConvSettings>,
) -> Result<(), Decline> {
    let ConvSpanTensors {
        input,
        weight,
        out,
        ring,
        table,
        epilogue,
    } = tensors;
    let channels = *input.shape.last().ok_or(ConvDecline::SpanOperands)?;
    let taps = *weight.shape.get(1).ok_or(ConvDecline::SpanOperands)?;
    let past_rows = taps.saturating_sub(1) * dilation;
    check_span_operands(&input, &out, &ring, &table, spans, channels)?;
    if let Some(epilogue) = &epilogue {
        check_epilogue_operands(epilogue, &out, channels)?;
    }
    if spans.columns < past_rows {
        return Err(ConvDecline::RingShorterThanPast.into());
    }
    if spans.sequences == 0 || spans.max_rows == 0 {
        return Ok(());
    }
    let window = SpatialWindow {
        stride: 1,
        padding: past_rows,
        dilation,
    };
    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: element,
        rhs: element,
        out: out_element,
    });
    let out_lines = out.clone();
    let dense = ConvTensors::forward(
        client,
        InputBinding::Normal(input.clone(), element),
        InputBinding::Normal(weight, element),
        None,
        out,
        &[window],
        dtypes,
    )?;
    let packed = dense.problem();
    let problem = ConvProblem {
        batch_count: spans.sequences,
        spatial: vec![SpatialDim {
            gathered_cells: spans.max_rows,
            out_cells: spans.max_rows,
            ..packed.spatial[0]
        }],
        ..packed
    };
    let hw = Hardware::from_client(client);
    let (blueprint, grid) = match settings {
        Some(settings) => PlaneSpanConvRoutine::prepare(&hw, &problem, &settings)?,
        None => PlaneSpanConvRoutine::prepare_first_served(&hw, &problem)?,
    };

    let operands = dense.into_operands();
    let placement = &blueprint.placement;
    let partitioning = &placement.partitioning;
    let roles = problem.roles();
    let launcher = grid.launcher(&operands.client, || {
        (partitioning.kernel(&roles), partitioning.space().clone())
    })?;
    let widths = placement.widths;
    // Every sequence's rows, and its ring slot, are placed in the kernel: both axes are checked
    // whatever extents the launch sees.
    let placed = [Some(Boundary::Zero), Some(Boundary::Zero), None];
    let gathered = |binding: TensorBinding| {
        launcher
            .arg(binding, problem.elements.lhs)
            .gathered(problem.input_projection())
            .vectorize(widths.lhs)
            .boundary(BoundaryPolicy::Every(Boundary::Zero))
            .build()?
            .with_boundaries(&placed)
    };
    let input_tile = gathered(operands.input.clone())?;
    let ring_tile = gathered(ring.clone())?;
    debug_assert_eq!(roles.phasing, ConvPhasing::Whole);
    let rhs_axes = roles.rhs_axes();
    let rhs = launcher
        .arg(operands.rhs, problem.elements.rhs)
        .dimensions(&rhs_axes)
        .vectorize(widths.rhs)
        .build()?;
    let out_axes = roles.out_axes();
    let out_placed: Vec<_> = roles
        .out_coordinates()
        .map(|dimension| (dimension != roles.inner.out).then_some(Boundary::Zero))
        .collect();
    let out = launcher
        .arg(operands.out, problem.elements.out)
        .dimensions(&out_axes)
        .vectorize(widths.out)
        .boundary(BoundaryPolicy::Every(Boundary::Zero))
        .build()?
        .with_boundaries(&out_placed)?;

    let space = partitioning.space();
    let mut extents = SequenceArg::new();
    for &dimension in &blueprint.bounded {
        extents.push(space.extent(dimension));
    }
    let block_columns = blueprint.microkernel.settings.columns.get();
    let unit_lines = block_columns.div_ceil(widths.lhs);
    // The epilogue reads lines no wider than a unit's block, so no two units touch one line.
    let epilogue_width = epilogue_width(block_columns, widths.lhs, epilogue.is_some());
    let flags = epilogue.as_ref().map(ConvEpilogueTensors::epilogue);
    let (bias, gate, scale) = match epilogue {
        Some(epilogue) => (epilogue.bias, epilogue.gate, epilogue.scale),
        None => (None, None, 1.0),
    };
    // SAFETY: every tile is bound through the launcher, which masks the accesses a box reaches
    // past its tensor, and is placed at a sequence's rows only within its buffer. The ring is
    // written through its lines only by the units of a span's first row block, each the channels
    // it alone read the ring for, after those reads; the input's lines are read in bounds.
    unsafe {
        plane_span_conv_kernel::launch_unchecked(
            launcher.client(),
            launcher.cube_count(),
            launcher.cube_dim(),
            widths.lhs,
            epilogue_width,
            input_tile.arg(),
            ring_tile.arg(),
            rhs.arg().runtime_map(Vec::new(), Vec::new()),
            out.arg(),
            operands.input.clone().into_tensor_arg(),
            ring.into_tensor_arg(),
            table.into_tensor_arg(),
            out_lines.into_tensor_arg(),
            operands.input.into_tensor_arg(),
            bias.map(TensorBinding::into_tensor_arg).into(),
            gate.map(TensorBinding::into_tensor_arg).into(),
            scale,
            spans.columns,
            channels,
            launcher.partitioning_arg(),
            blueprint.microkernel.software_matmul().split_edge(),
            blueprint.bounded.clone(),
            past_rows,
            unit_lines,
            flags,
            blueprint.microkernel.rows,
            block_columns / epilogue_width,
            extents,
            placement.elements,
        );
    }
    Ok(())
}

/// Whether the operands are what [`ConvSpanTensors`] states, for `spans` of `channels` channels.
fn check_span_operands(
    input: &TensorBinding,
    out: &TensorBinding,
    ring: &TensorBinding,
    table: &TensorBinding,
    spans: ConvSpans,
    channels: usize,
) -> Result<(), Decline> {
    let dense = |binding: &TensorBinding| {
        let shape = &binding.shape;
        let mut stride = 1;
        (shape.iter().zip(binding.strides.iter()).rev()).all(|(&extent, &step)| {
            let fits = extent == 1 || step == stride;
            stride *= extent;
            fits
        })
    };
    let rows = input.shape.get(1).copied().unwrap_or(0);
    let fits = input.shape.len() == 3
        && input.shape[0] == 1
        && out.shape[..] == input.shape[..]
        && dense(input)
        && dense(out)
        && ring.shape.len() == 3
        && ring.shape[1] == spans.columns
        && ring.shape[2] == channels
        && dense(ring)
        && table.shape[..] == [spans.sequences, 4]
        && spans.max_rows <= rows;
    match fits {
        true => Ok(()),
        false => Err(ConvDecline::SpanOperands.into()),
    }
}

/// Whether the epilogue's bias is `[channels]` and its gate of `out`'s shape, both dense.
fn check_epilogue_operands(
    epilogue: &ConvEpilogueTensors,
    out: &TensorBinding,
    channels: usize,
) -> Result<(), Decline> {
    let bias_fits = (epilogue.bias.as_ref())
        .is_none_or(|bias| bias.shape[..] == [channels] && bias.strides[..] == [1]);
    let gate_fits = (epilogue.gate.as_ref())
        .is_none_or(|gate| gate.shape == out.shape && gate.strides == out.strides);
    match bias_fits && gate_fits {
        true => Ok(()),
        false => Err(ConvDecline::EpilogueOperands.into()),
    }
}
