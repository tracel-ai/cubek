use super::blueprint::PlaneSpanConvBlueprint;
use super::kernel::plane_span_conv_kernel;
use super::settings::PlaneSpanConvSettings;
use crate::kernels::tiled::problem::{OUT, TAP};
use crate::kernels::tiled::{
    ConvBinding, ConvDecline, ConvPartitioning, ConvProblem, ConvSpanProblem, ConvSpanStatement,
    ConvSpanTensors, ConvTensors, G, PlaneWindowConvRoutine, PlaneWindowConvSettings, TapOffsets,
    UnitBlock,
};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{BoundaryPolicy, Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubek_matmul::kernels::{UnitRegistersMatmulRoutine, UnitRegistersMatmulRoutineSettings};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::plane::PlaneWindowMatmulMicrokernel;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// The plane window forward of one filter a channel over packed sequences: a cube for every block
/// of a span's rows, as many as the shapes bound ([`BlockSlots`](super::BlockSlots)), each finding
/// its block in the span table. A span's first block reads the past from the ring and, once its
/// cube has read, advances it.
///
/// It asks nothing of the hardware.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneSpanConvRoutine;

impl PlaneSpanConvRoutine {
    /// `tensors` launched on `hw` at `settings`, or at the first of the routine's own
    /// that serves them. Nothing is launched where no row is written.
    ///
    /// # Assumptions
    ///
    /// `hw` describes the device of `client`, the tensors' client.
    ///
    /// # Errors
    ///
    /// Why the tensors state no span convolution, or why the device cannot run it.
    pub fn launch_on(
        hw: &Hardware,
        client: &Client,
        tensors: ConvSpanTensors,
        settings: Option<PlaneSpanConvSettings>,
    ) -> Result<(), Decline> {
        let (forward, problem, offsets) = tensors.stated(client)?;
        match Self::planned(hw, &problem, settings)? {
            Some((blueprint, grid)) => {
                Self::dispatch(tensors, forward, &problem, offsets, (blueprint, &grid))
            }
            None => Ok(()),
        }
    }

    /// Why [`launch_on`](Self::launch_on) would decline dense tensors stating `statement`.
    ///
    /// # Errors
    ///
    /// Why the statement is no span convolution, or why the device cannot run it.
    pub fn admit_on(
        hw: &Hardware,
        statement: &ConvSpanStatement,
        settings: Option<PlaneSpanConvSettings>,
    ) -> Result<(), Decline> {
        Self::planned(hw, &statement.problem()?, settings).map(drop)
    }
}

impl PlaneSpanConvRoutine {
    /// Planes along the rows of a cube's box at the middle setting.
    const ROW_PLANE_COUNT: usize = 4;
    /// The buffers every launch binds: the input, the filters, the output, the ring and the table.
    const TENSOR_COUNT: usize = 5;

    /// What a launch of `problem` compiles, `None` where no row is written: every decision
    /// [`launch_on`](Self::launch_on) takes past stating its tensors.
    fn planned(
        hw: &Hardware,
        problem: &ConvSpanProblem,
        settings: Option<PlaneSpanConvSettings>,
    ) -> Result<Option<(PlaneSpanConvBlueprint, Grid)>, Decline> {
        Self::check(hw, problem)?;
        if problem.writes_nothing() {
            return Ok(None);
        }
        match settings {
            Some(settings) => Self::prepare(hw, problem, &settings),
            None => Self::prepare_first_served(hw, problem),
        }
        .map(Some)
    }

    /// Why no launch on `hw` computes `problem`, whatever its settings.
    fn check(hw: &Hardware, problem: &ConvSpanProblem) -> Result<(), ConvDecline> {
        let conv = &problem.conv;
        let channels = conv.group_count;
        if !conv.roles().grouping.is_depthwise() {
            return Err(ConvDecline::SpanChannels);
        }
        if conv.batch_count != 1 {
            return Err(ConvDecline::SpanInputBatch);
        }
        if problem.tiled {
            return Err(ConvDecline::SpanTiled);
        }
        if !matches!(problem.ring_shape[..], [_, _, ring] if ring == channels) {
            return Err(ConvDecline::SpanRingShape);
        }
        // A ring of no column has no column to wrap at.
        if problem.ring_column_count() < problem.past_row_count().max(1) {
            return Err(ConvDecline::SpanRingShorterThanPast);
        }
        if !matches!(problem.table_shape[..], [_, 4]) {
            return Err(ConvDecline::SpanTableShape);
        }
        let taps = conv.spatial[0].tap_count;
        let offsets_fit = match &problem.offsets {
            TapOffsets::Absent => true,
            TapOffsets::PerRow(shape) => {
                matches!(shape[..], [rows, groups, offset_taps] if rows == problem.row_count()
                    && offset_taps == taps
                    && groups > 0
                    && channels.is_multiple_of(groups))
            }
        };
        if !offsets_fit {
            return Err(ConvDecline::SpanOffsetsShape);
        }
        if Self::binding_count(problem) > hw.properties.hardware.max_bindings as usize {
            return Err(ConvDecline::SpanBindings);
        }
        Ok(())
    }

    /// The buffers a launch of `problem` binds.
    fn binding_count(problem: &ConvSpanProblem) -> usize {
        let offsets = usize::from(problem.offsets != TapOffsets::Absent);
        Self::TENSOR_COUNT + offsets
    }

    /// What the launch's accesses require of every operand's width: the plane window routine's,
    /// the ring read at the input's width, and offset filters computed a value at a time. One
    /// channel has no run across it, so it is moved a value at a time too.
    fn span_vectorization(
        problem: &ConvSpanProblem,
        blocks: &ConvProblem,
        microkernel: &UnitRegistersMatmulMicrokernel,
        partitioning: &ConvPartitioning,
    ) -> Vectorization<MatmulOperand> {
        let mut vectorization =
            PlaneWindowConvRoutine::vectorization(blocks, microkernel, partitioning);
        let ring_start =
            ElemAlignment::at_start(problem.ring_start_bytes, problem.conv.elements.lhs.size());
        for alignment in [problem.ring_alignment, ring_start] {
            vectorization.require(VectorRequirement::Aligned {
                operand: MatmulOperand::Lhs,
                alignment,
            });
        }
        let elementwise = (problem.offsets != TapOffsets::Absent || problem.conv.group_count == 1)
            .then_some(MatmulOperand::ALL);
        for operand in elementwise.into_iter().flatten() {
            vectorization.require(VectorRequirement::Elementwise { operand });
        }
        vectorization
    }

    /// Launch the kernel `blueprint` compiles over `tensors`.
    fn dispatch(
        tensors: ConvSpanTensors,
        forward: ConvTensors,
        problem: &ConvSpanProblem,
        offsets: Option<(TensorBinding, ElemType)>,
        (blueprint, grid): (PlaneSpanConvBlueprint, &Grid),
    ) -> Result<(), Decline> {
        let placement = &blueprint.placement;
        let partitioning = &placement.partitioning;
        let box_rows = partitioning.space().extent(OUT[0]);
        let blocks = problem.over_slots_of_box_rows(box_rows);
        let roles = blocks.roles();
        let operands = forward.into_operands();
        let launcher = grid.launcher(&operands.client, || {
            (partitioning.kernel(&roles), partitioning.space().clone())
        })?;
        let binding = ConvBinding::bind(launcher, operands, &blocks, placement)?;
        let ConvBinding {
            launcher,
            input,
            rhs,
            out,
            bias: _,
        } = binding;
        let ring = launcher
            .arg(tensors.ring, problem.conv.elements.lhs)
            .gathered(blocks.input_projection())
            .vectorize(placement.widths.lhs)
            .boundary(BoundaryPolicy::Every(Boundary::Zero))
            .build()?;
        let groups = offsets.as_ref().map(|(offsets, _)| offsets.shape[1]);
        let offsets = offsets
            .map(|(offsets, element)| {
                launcher
                    .arg(offsets, element)
                    .dimensions(&[OUT[0], G, TAP[0]])
                    .vectorize(1)
                    .boundary(BoundaryPolicy::Every(Boundary::Zero))
                    .build()
            })
            .transpose()?;
        let channels_per_offset_group = groups.map_or(1, |groups| blocks.group_count / groups);
        // SAFETY: every operand is a tile bound through the launcher, which masks the accesses a
        // box reaches past its tensor, and each run of packed rows or of ring columns is kept
        // inside its buffer where it is placed. The table is read below its sequences.
        unsafe {
            plane_span_conv_kernel::launch_unchecked(
                launcher.client(),
                launcher.cube_count(),
                launcher.cube_dim(),
                input,
                rhs,
                offsets.map(|offsets| offsets.arg()).into(),
                ring.arg(),
                tensors.table.into_tensor_arg(),
                out,
                problem.ring_column_count() as u32,
                channels_per_offset_group as u32,
                problem.past_row_count() as u32,
                launcher.partitioning_arg(),
                PlaneWindowMatmulMicrokernel::from_block(
                    blueprint.microkernel.software_matmul().split_edge(),
                ),
                blueprint.microkernel.block(),
                blueprint.reads_ring,
                placement.elements,
            );
        }
        Ok(())
    }
}

impl Routine for PlaneSpanConvRoutine {
    type Problem = ConvSpanProblem;
    type Microkernel = UnitRegistersMatmulMicrokernel;
    type Settings = PlaneSpanConvSettings;
    type Blueprint = PlaneSpanConvBlueprint;
    type Partitioning = ConvPartitioning;

    /// The largest block of the problem's form, then one cell, each over one, four and a full
    /// cube's planes along the rows: the shallowest box that holds the past serves first, so a
    /// block of one row idles the fewest planes.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let base = UnitRegistersMatmulRoutineSettings::cpu_col_rhs(hw);
        let full = hw.full_cube_planes();
        let mut row_planes = vec![1, Self::ROW_PLANE_COUNT.min(full), full];
        row_planes.dedup();
        [UnitBlock::Largest, UnitBlock::OneCell]
            .into_iter()
            .flat_map(|block| {
                row_planes.iter().map(move |&along_m| Self::Settings {
                    block,
                    planes: MatmulPlaneLayout::new(along_m, 1),
                    blocks_per_plane: base.blocks_per_plane,
                })
            })
            .collect()
    }

    fn vectorize(
        microkernel: &UnitRegistersMatmulMicrokernel,
        partitioning: &ConvPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        PlaneWindowConvRoutine::vectorize(microkernel, partitioning, vectorization);
    }

    /// As the plane window routine's, over the packed rows.
    fn estimate(
        problem: &ConvSpanProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        estimate.staging = Some(
            blueprint
                .placement
                .partitioning
                .staging(&problem.conv.elements, Pipelining::SINGLE),
        );
        blueprint
            .microkernel
            .estimate(&problem.conv.work_item(), &(), grid.planes(), estimate);
    }

    /// The register block `settings` size, a cube for every block slot and box of channels.
    fn prepare(
        hw: &Hardware,
        problem: &ConvSpanProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        Self::check(hw, problem)?;
        let conv = &problem.conv;
        let roles = conv.roles();
        let window = PlaneWindowConvSettings {
            block: settings.block,
            planes: settings.planes,
            blocks_per_plane: settings.blocks_per_plane,
            cube_order: CubeOrder::RowMajor,
        };
        let (block, microkernel) = PlaneWindowConvRoutine::register_block(hw, conv, &window)?;
        let box_rows = microkernel.block().rows.get() * settings.planes.along_m.get();
        if problem.past_row_count() > box_rows {
            return Err(ConvDecline::SpanBlockRows.into());
        }
        let blocks = problem.over_slots_of_box_rows(box_rows);
        let planes = settings.planes.count();
        let plane_width = UnitRegistersMatmulRoutine::plane_width(hw, planes);
        let n = blocks.extent(roles.dimensions().n);
        let partitioning = ConvPartitioning::block_slots(
            &blocks,
            &microkernel,
            block.fitted_blocks_per_plane(n, plane_width),
            settings.planes,
        );
        let cube = CubeResources {
            plane_width,
            shared_memory: 0,
        };
        let vectorization = Self::span_vectorization(problem, &blocks, &microkernel, &partitioning);
        let (placement, grid) =
            PlaneWindowConvRoutine::place(hw, &blocks, &partitioning, vectorization, cube)?;
        let blueprint = PlaneSpanConvBlueprint {
            microkernel,
            placement,
            reads_ring: problem.past_row_count() > 0,
        };
        Ok((blueprint, grid))
    }
}

#[cfg(test)]
mod tests;
