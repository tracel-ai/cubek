//! Prepared interpolation tile launch implementing [`TileLauncher`]:
//! [`InterpolateTileLaunch`].

use crate::kernels::launch::dispatch_mode_into;
use crate::kernels::{InterpolateBinding, InterpolateRoutine, InterpolateTensors};
use cubecl::tile::Geometry;
use cubecl::tile::launch::{
    Decline, DestinationLaunch, OperandPort, OwnerContract, TileLaunchSpec, TileLauncher, Unbound,
};
use cubecl::tile::space::ComputeScope;
use cubek_std::routine::Grid;

/// Prepared interpolation launch implementing [`TileLauncher`], writing each finished block
/// through a caller-chosen [`DestinationLaunch`].
pub struct InterpolateTileLaunch<R: InterpolateRoutine> {
    spec: TileLaunchSpec,
    routine: R,
    tensors: InterpolateTensors<Geometry>,
    binding: InterpolateBinding<Unbound>,
    blueprint: R::Blueprint,
    grid: Grid,
}

impl<R: InterpolateRoutine> InterpolateTileLaunch<R> {
    pub(crate) fn new(
        routine: R,
        tensors: InterpolateTensors<Geometry>,
        blueprint: R::Blueprint,
        grid: Grid,
    ) -> Result<Self, Decline> {
        let binding = routine.bind_for_sink(&tensors, &blueprint, &grid)?;
        let width = R::output_width(&blueprint);
        let out_port = OperandPort {
            width_count: width,
            element_count: binding.output.geometry.shape().iter().product(),
            unbound: binding.output.clone(),
        };
        let partitioning = R::blueprint_partitioning(&blueprint);
        let owner_box = partitioning.box_of(ComputeScope::Cube);
        let space = partitioning.space();
        let covered_axes = binding
            .output
            .spec
            .projection()
            .dimensions()
            .iter()
            .copied()
            .filter(|&dim| {
                owner_box.contains(dim)
                    && space.contains(dim)
                    && owner_box.extent(dim) >= space.extent(dim)
            })
            .collect();
        let spec = TileLaunchSpec {
            inputs: vec![None],
            output: Some(out_port),
            owner_contract: OwnerContract {
                scope: ComputeScope::Cube,
                covered_axes,
                uniform_consume: true,
            },
        };
        Ok(Self {
            spec,
            routine,
            tensors,
            binding,
            blueprint,
            grid,
        })
    }
}

impl<R: InterpolateRoutine> TileLauncher for InterpolateTileLaunch<R> {
    fn spec(&self) -> &TileLaunchSpec {
        &self.spec
    }

    fn launch_into<O: DestinationLaunch>(
        self,
        sink: impl FnOnce(Unbound) -> O::Operand,
    ) -> Result<(), Decline> {
        let out_operand = sink(self.binding.output);
        dispatch_mode_into::<R, O, _>(
            &self.routine,
            &self.tensors,
            InterpolateBinding {
                launcher: self.binding.launcher,
                input: self.binding.input,
                output: out_operand,
            },
            self.blueprint,
            self.grid,
        );
        Ok(())
    }
}
