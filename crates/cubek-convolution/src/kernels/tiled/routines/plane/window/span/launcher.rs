use super::super::blueprint::PlaneWindowConvBlueprint;
use super::super::rows::WindowRows;
use super::base::SpanRows;
use super::kernel::plane_window_span_conv_kernel;
use super::settings::PlaneWindowSpanConvSettings;
use crate::kernels::tiled::problem::{OUT, TAP};
use crate::kernels::tiled::{
    ConvBinding, ConvSpanProblem, ConvSpanStatement, ConvSpanTensors, ConvTensors, G,
    PlaneWindowConvRoutine,
};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{BoundaryPolicy, Decline};
use cubek_microkernel::matmul::plane::PlaneWindowMatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::routine::{Grid, Routine};

/// States, plans, binds and launches one causal span convolution, at the settings it names or at
/// the first of the span routine's settings that serves the tensors.
#[derive(Debug, Clone, Copy)]
pub struct ConvSpanLauncher {
    settings: Option<PlaneWindowSpanConvSettings>,
}

impl ConvSpanLauncher {
    pub fn new(settings: Option<PlaneWindowSpanConvSettings>) -> Self {
        Self { settings }
    }

    /// `tensors` launched on `hw`. Nothing is launched where no row is written.
    ///
    /// # Assumptions
    ///
    /// `hw` describes the device of `client`, the tensors' client.
    ///
    /// # Errors
    ///
    /// Why the tensors state no span convolution, or why the device cannot run it.
    pub fn launch(
        &self,
        hw: &Hardware,
        client: &Client,
        tensors: ConvSpanTensors,
    ) -> Result<(), Decline> {
        let (forward, problem, offsets) = tensors.stated(client)?;
        match self.planned(hw, &problem)? {
            Some((blueprint, grid)) => {
                Self::dispatch(tensors, forward, &problem, offsets, (blueprint, &grid))
            }
            None => Ok(()),
        }
    }

    /// Why [`launch`](Self::launch) would decline dense tensors stating `statement`.
    ///
    /// # Errors
    ///
    /// Why the statement is no span convolution, or why the device cannot run it.
    pub fn admit(&self, hw: &Hardware, statement: &ConvSpanStatement) -> Result<(), Decline> {
        self.planned(hw, &statement.problem()?).map(drop)
    }

    /// What a launch of `problem` compiles, `None` where no row is written: every decision
    /// [`launch`](Self::launch) takes past stating its tensors.
    pub fn planned(
        &self,
        hw: &Hardware,
        problem: &ConvSpanProblem,
    ) -> Result<Option<(PlaneWindowConvBlueprint<SpanRows>, Grid)>, Decline> {
        if problem.writes_nothing() {
            return SpanRows::check(hw, problem).map(|()| None);
        }
        match self.settings {
            Some(settings) => PlaneWindowConvRoutine::<SpanRows>::prepare(hw, problem, &settings),
            None => PlaneWindowConvRoutine::<SpanRows>::prepare_first_served(hw, problem),
        }
        .map(Some)
    }
}

impl ConvSpanLauncher {
    /// Launch the kernel `blueprint` compiles over `tensors`.
    fn dispatch(
        tensors: ConvSpanTensors,
        forward: ConvTensors,
        problem: &ConvSpanProblem,
        offsets: Option<(TensorBinding, ElemType)>,
        (blueprint, grid): (PlaneWindowConvBlueprint<SpanRows>, &Grid),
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
            plane_window_span_conv_kernel::launch_unchecked(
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
                blueprint.rows.0,
                placement.elements,
            );
        }
        Ok(())
    }
}
