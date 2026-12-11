//! Binds [`ReduceTensors`] onto a prepared [`ReduceBlueprint`] and [`Grid`] through a tile
//! [`Launcher`].

use crate::kernels::{
    REDUCED, ReduceBinding, ReduceBlueprint, ReduceRoutineProblem, ReduceTensors, SLOTS,
};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::{Bound, Decline, Unbound};
use cubecl::tile::{Dimension, Geometry, Launcher};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable, Grid};

/// Binds reduce tensor operands onto tile launchers according to a prepared blueprint.
pub struct ReduceBinder;

impl ReduceBinder {
    /// Builds the [`Launcher`] for `tensors` on `grid` and binds only the output operand.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    pub fn bind_out<In, M>(
        tensors: &ReduceTensors<In>,
        blueprint: &ReduceBlueprint<M>,
        grid: &Grid,
    ) -> Result<(Launcher, Bound), Decline> {
        let problem = tensors.problem();
        let launcher = launcher_of(tensors.client(), problem, blueprint, grid)?;
        let out = output_bound(
            &launcher,
            tensors.out(),
            problem.elements.out,
            problem,
            blueprint,
        )?;
        Ok((launcher, out))
    }

    /// Binds input, output, and optional indices of `tensors` as `blueprint` states them on `grid`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    pub fn bind<M>(
        tensors: &ReduceTensors,
        blueprint: &ReduceBlueprint<M>,
        grid: &Grid,
    ) -> Result<(Launcher, ReduceBinding), Decline> {
        let problem = tensors.problem();
        let (launcher, out) = Self::bind_out(tensors, blueprint, grid)?;
        let (input, dimensions) = problem.labelled(tensors.input().clone(), REDUCED);
        let input = launcher
            .arg(input, problem.elements.input)
            .dimensions(&dimensions)
            .boundary(problem.input_boundary())
            .vectorize(blueprint.lane_count)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        let indices = tensors
            .indices()
            .zip(problem.indices)
            .map(|(indices, stated)| {
                output_bound(&launcher, indices, stated.element, problem, blueprint)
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

    /// Builds the unbound input spec and binds the output buffer of `tensors` on `grid`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    pub fn bind_unbound<M>(
        tensors: &ReduceTensors<Geometry>,
        blueprint: &ReduceBlueprint<M>,
        grid: &Grid,
    ) -> Result<(Launcher, ReduceBinding<Unbound, Bound>), Decline> {
        let problem = tensors.problem();
        let (launcher, out) = Self::bind_out(tensors, blueprint, grid)?;
        let (input, dimensions) = problem.labelled_geometry(tensors.input(), REDUCED);
        let input = launcher
            .unbound(&input)
            .dimensions(&dimensions)
            .boundary(problem.input_boundary())
            .vectorize(blueprint.lane_count)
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
    /// [`Decline::Broken`] where the launch cannot bind what `prepare` admitted.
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
}

fn launcher_of<M>(
    client: &Client,
    problem: &ReduceRoutineProblem,
    blueprint: &ReduceBlueprint<M>,
    grid: &Grid,
) -> Result<Launcher, Decline> {
    grid.launcher(client, || {
        (
            problem.kernel(&blueprint.partitioning),
            blueprint.partitioning.space().clone(),
        )
    })
}

fn output_bound<M>(
    launcher: &Launcher,
    buffer: &TensorBinding,
    element: ElemType,
    problem: &ReduceRoutineProblem,
    blueprint: &ReduceBlueprint<M>,
) -> Result<Bound, Decline> {
    ReduceBinder::bind_at(
        launcher,
        problem,
        buffer.clone(),
        SLOTS,
        element,
        problem.box_row_count_at_lane_count(blueprint.lane_count),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::UnitDirectReduceRoutine;
    use cubecl::ir::FloatKind;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
    use cubek_std::Hardware;
    use cubek_std::routine::Routine;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const INPUT_SHAPE: [usize; 2] = [4, 8];
    const BINDS: &str = "a routine's launch binds what it prepared";

    fn across() -> (
        ReduceTensors,
        ReduceBlueprint<UnitDirectReduceMicrokernel>,
        Grid,
    ) {
        let tensors = ReduceTensors::zeros(&[300, 64], 0, ReduceOperation::Sum);
        let hw = Hardware::from_client(tensors.client());
        let (blueprint, grid) =
            UnitDirectReduceRoutine::prepare_first_served(&hw, tensors.problem())
                .expect("the unit routine serves every problem");
        (tensors, blueprint, grid)
    }

    #[test]
    fn buffers_are_bound_at_the_blueprints_lanes() {
        let (tensors, blueprint, grid) = across();
        let (_, binding) = ReduceBinder::bind(&tensors, &blueprint, &grid).expect(BINDS);
        assert_eq!(
            [binding.input.vector_size(), binding.out.vector_size()],
            [blueprint.lane_count; 2]
        );
    }

    #[test]
    fn an_output_alone_is_bound_at_the_blueprints_lanes() {
        let (tensors, blueprint, grid) = across();
        let (_, out) = ReduceBinder::bind_out(&tensors, &blueprint, &grid).expect(BINDS);
        assert_eq!(out.vector_size(), blueprint.lane_count);
    }

    #[test]
    fn a_binding_maps_its_operands() {
        let (tensors, blueprint, grid) = across();
        let lanes = |operand: Bound| operand.vector_size();
        let (_, binding) = ReduceBinder::bind(&tensors, &blueprint, &grid).expect(BINDS);
        let made = binding.map_operands(lanes, lanes);
        assert_eq!([made.input, made.out], [blueprint.lane_count; 2]);
    }

    #[test]
    fn a_buffer_is_bound_at_the_lanes_it_is_given() {
        let (tensors, blueprint, grid) = across();
        let (launcher, _) = ReduceBinder::bind(&tensors, &blueprint, &grid).expect(BINDS);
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
        let (blueprint, grid) =
            UnitDirectReduceRoutine::prepare_first_served(&hw, tensors.problem())
                .expect("the unit routine serves every problem");
        let (_, binding) = ReduceBinder::bind_unbound(&tensors, &blueprint, &grid).expect(BINDS);
        assert_eq!(binding.input.geometry.shape(), INPUT_SHAPE);
    }
}
