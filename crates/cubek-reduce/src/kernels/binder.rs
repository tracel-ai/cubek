//! Binds [`ReduceTensors`] and hypercube split workspaces onto a [`PreparedLaunch`] through its
//! tile [`Launcher`].

use crate::kernels::{
    PARTIALS, REDUCED, ReduceBinding, ReduceRoutineProblem, ReduceTensors, ReduceWorkspace, SLOTS,
    WORKSPACE_CHECKED_BY_PREPARE,
};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::{BufferArg, TensorBinding};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{Bound, Decline, Unbound};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, Geometry, Launcher, TileTensorLaunch};
use cubek_compose::PreparedLaunch;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// Bound partial buffers, arrival counters, and split extents for a last-arrival hypercube
/// reduction launch.
pub struct HypercubeWorkspaceBinding {
    pub partials: TileTensorLaunch,
    pub partial_indices: Option<TileTensorLaunch>,
    pub arrivals: BufferArg,
    pub part_count: u32,
    pub value_count: u32,
}

/// Binds reduce tensor operands onto tile launchers according to a [`PreparedLaunch`].
pub struct ReduceBinder;

impl ReduceBinder {
    /// Builds the [`Launcher`] for `tensors` on `prepared` and binds only the output operand.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what preparation admitted.
    pub fn bind_out<In>(
        tensors: &ReduceTensors<In>,
        prepared: &PreparedLaunch,
    ) -> Result<(Launcher, Bound), Decline> {
        let problem = tensors.problem();
        let launcher = prepared.launcher(tensors.client())?;
        let out = output_bound(
            &launcher,
            tensors.out(),
            problem.elements.out,
            problem,
            prepared.width(),
        )?;
        Ok((launcher, out))
    }

    /// Binds input, output, and optional indices of `tensors` as `prepared` states them.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what preparation admitted.
    pub fn bind(
        tensors: &ReduceTensors,
        prepared: &PreparedLaunch,
    ) -> Result<(Launcher, ReduceBinding), Decline> {
        let problem = tensors.problem();
        let lane_count = prepared.width();
        let (launcher, out) = Self::bind_out(tensors, prepared)?;
        let (input, dimensions) = problem.labelled(tensors.input().clone(), REDUCED);
        let input = launcher
            .arg(input, problem.elements.input)
            .dimensions(&dimensions)
            .boundary(problem.input_boundary())
            .vectorize(lane_count)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        let indices = tensors
            .indices()
            .zip(problem.indices)
            .map(|(indices, stated)| {
                output_bound(&launcher, indices, stated.element, problem, lane_count)
            })
            .transpose()?;
        let binding = ReduceBinding {
            input,
            out,
            indices,
            workspace: tensors.workspace().cloned(),
        };
        Ok((launcher, binding))
    }

    /// Builds the unbound input spec and binds the output buffer of `tensors` on `prepared`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what preparation admitted.
    pub fn bind_unbound(
        tensors: &ReduceTensors<Geometry>,
        prepared: &PreparedLaunch,
    ) -> Result<(Launcher, ReduceBinding<Unbound, Bound>), Decline> {
        let problem = tensors.problem();
        let lane_count = prepared.width();
        let (launcher, out) = Self::bind_out(tensors, prepared)?;
        let (input, dimensions) = problem.labelled_geometry(tensors.input(), REDUCED);
        let input = launcher
            .unbound(&input)
            .dimensions(&dimensions)
            .boundary(problem.input_boundary())
            .vectorize(lane_count)
            .build_spec()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        let binding = ReduceBinding {
            input,
            out,
            indices: None,
            workspace: tensors.workspace().cloned(),
        };
        Ok((launcher, binding))
    }

    /// Binds `buffer` holding `along` in place of the reduced axis, in `element` at `lane_count`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the launch cannot bind what preparation admitted.
    pub fn bind_at(
        launcher: &Launcher,
        problem: &ReduceRoutineProblem,
        buffer: TensorBinding,
        along: Dimension,
        element: ElemType,
        lane_count: usize,
    ) -> Result<Bound, Decline> {
        let (buffer, dimensions) = problem.labelled(buffer, along);
        launcher
            .arg(buffer, element)
            .dimensions(&dimensions)
            .vectorize(lane_count)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)
    }

    /// Returns the per-cube split length along `REDUCED` in `prepared`.
    pub fn part_len(prepared: &PreparedLaunch) -> usize {
        prepared
            .blueprint()
            .partitioning()
            .box_of(ComputeScope::Cube)
            .extent(REDUCED)
    }

    /// Binds the caller-owned last-arrival hypercube `workspace` buffers onto `launcher`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] when `workspace` is absent, its arrival counter offset is misaligned,
    /// or the tile engine refuses the partial buffer geometry.
    pub fn bind_hypercube_workspace(
        launcher: &Launcher,
        problem: &ReduceRoutineProblem,
        prepared: &PreparedLaunch,
        workspace: Option<ReduceWorkspace>,
    ) -> Result<HypercubeWorkspaceBinding, Decline> {
        let Some(workspace) = workspace else {
            return Breakable::broken(WORKSPACE_CHECKED_BY_PREPARE);
        };
        if !workspace
            .arrivals
            .offset_start
            .unwrap_or(0)
            .is_multiple_of(size_of::<u32>() as u64)
        {
            return Breakable::broken("reduce workspace arrivals start on a 4-byte boundary");
        }
        let lane_count = prepared.width();
        let part_count = problem.reduced_extent().div_ceil(Self::part_len(prepared)) as u32;
        let value_count = problem.reduced_extent() as u32;
        let partial_count = prepared.concrete_space().extent(PARTIALS);
        let partial_shape = problem.shape_with_reduced_count(partial_count);
        let partial_strides = partial_strides(problem, &partial_shape);
        let counter = ElemType::UInt(UIntKind::U32);

        let bind_partial = |handle: cubecl::server::Handle,
                            shape: Vec<usize>,
                            strides: Vec<usize>,
                            elem: ElemType|
         -> Result<TileTensorLaunch, Decline> {
            let tensor = TensorHandle::new(handle, shape, strides, elem);
            Self::bind_at(
                launcher,
                problem,
                tensor.binding(),
                PARTIALS,
                elem,
                lane_count,
            )
            .map(Bound::arg)
        };
        let partials = bind_partial(
            workspace.partials,
            partial_shape.clone(),
            partial_strides.clone(),
            problem.elements.accumulator,
        )?;
        let partial_indices = problem
            .operation
            .carrier()
            .carries_indices()
            .then(|| {
                bind_partial(
                    workspace.partial_indices,
                    partial_shape,
                    partial_strides,
                    counter,
                )
            })
            .transpose()?;

        let row_boxes = problem.row_box_count_at_lane_count(lane_count);
        let arrivals = TensorHandle::new_contiguous([row_boxes], workspace.arrivals, counter)
            .binding()
            .into_tensor_arg()
            .into_buffer_arg();

        Ok(HypercubeWorkspaceBinding {
            partials,
            partial_indices,
            arrivals,
            part_count,
            value_count,
        })
    }
}

/// Contiguous strides for `partial_shape` with the vectorized axis innermost: `PARTIALS` (at
/// `problem.axis`) when `lines_along == REDUCED`, else the contiguous batch axis.
fn partial_strides(problem: &ReduceRoutineProblem, partial_shape: &[usize]) -> Vec<usize> {
    let inner = match problem.lines_along() == REDUCED {
        true => problem.axis,
        false => problem.contiguous.unwrap_or(partial_shape.len() - 1),
    };
    let mut strides = vec![0; partial_shape.len()];
    strides[inner] = 1;
    let mut stride = partial_shape[inner];
    for dim in (0..partial_shape.len()).rev().filter(|&dim| dim != inner) {
        strides[dim] = stride;
        stride *= partial_shape[dim];
    }
    strides
}

fn output_bound(
    launcher: &Launcher,
    buffer: &TensorBinding,
    element: ElemType,
    problem: &ReduceRoutineProblem,
    lane_count: usize,
) -> Result<Bound, Decline> {
    ReduceBinder::bind_at(
        launcher,
        problem,
        buffer.clone(),
        SLOTS,
        element,
        problem.box_row_count_at_lane_count(lane_count),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{ReduceCandidate, ReduceKernel};
    use cubecl::ir::FloatKind;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::Hardware;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const INPUT_SHAPE: [usize; 2] = [4, 8];
    const BINDS: &str = "a prepared launch binds what it prepared";

    fn across() -> (ReduceTensors, PreparedLaunch) {
        let tensors = ReduceTensors::zeros(&[300, 64], 0, ReduceOperation::Sum);
        let hw = Hardware::from_client(tensors.client());
        let prepared =
            ReduceCandidate::prepare_first_served(&hw, tensors.problem(), ReduceKernel::Unit)
                .expect("the unit routine serves every problem");
        (tensors, prepared)
    }

    #[test]
    fn buffers_are_bound_at_the_prepared_lanes() {
        let (tensors, prepared) = across();
        let (_, binding) = ReduceBinder::bind(&tensors, &prepared).expect(BINDS);
        assert_eq!(
            [binding.input.vector_size(), binding.out.vector_size()],
            [prepared.width(); 2]
        );
    }

    #[test]
    fn an_output_alone_is_bound_at_the_prepared_lanes() {
        let (tensors, prepared) = across();
        let (_, out) = ReduceBinder::bind_out(&tensors, &prepared).expect(BINDS);
        assert_eq!(out.vector_size(), prepared.width());
    }

    #[test]
    fn a_binding_maps_its_operands() {
        let (tensors, prepared) = across();
        let lanes = |operand: Bound| operand.vector_size();
        let (_, binding) = ReduceBinder::bind(&tensors, &prepared).expect(BINDS);
        let made = binding.map_operands(lanes, lanes);
        assert_eq!([made.input, made.out], [prepared.width(); 2]);
    }

    #[test]
    fn a_buffer_is_bound_at_the_lanes_it_is_given() {
        let (tensors, prepared) = across();
        let (launcher, _) = ReduceBinder::bind(&tensors, &prepared).expect(BINDS);
        let bound = ReduceBinder::bind_at(
            &launcher,
            tensors.problem(),
            tensors.out().clone(),
            SLOTS,
            F32,
            1,
        )
        .expect(BINDS);
        assert_eq!(bound.vector_size(), 1);
    }

    #[test]
    fn an_unbound_input_is_handed_its_geometry() {
        let tensors = ReduceTensors::unbound_zeros(&INPUT_SHAPE, 1, ReduceOperation::Sum);
        let hw = Hardware::from_client(tensors.client());
        let prepared =
            ReduceCandidate::prepare_first_served(&hw, tensors.problem(), ReduceKernel::Unit)
                .expect("the unit routine serves every problem");
        let (_, binding) = ReduceBinder::bind_unbound(&tensors, &prepared).expect(BINDS);
        assert_eq!(binding.input.geometry.shape(), INPUT_SHAPE);
    }

    #[test]
    fn partial_strides_places_partials_innermost_when_lines_along_reduced() {
        let problem = ReduceRoutineProblem {
            contiguous: Some(0),
            ..ReduceRoutineProblem::dense(&[5000, 4], 0, ReduceOperation::Sum)
        };
        assert_eq!(problem.lines_along(), REDUCED);
        assert_eq!(partial_strides(&problem, &[16, 4]), vec![1, 16]);
    }
}
