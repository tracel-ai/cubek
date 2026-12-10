//! Prepared max-pooling tile launch implementing [`TileLauncher`]: [`PoolTileLaunch`].

use crate::kernels::{PoolBinding, PoolRoutine, PoolTensors};
use cubecl::tile::Geometry;
use cubecl::tile::launch::{
    Decline, DestinationLaunch, OperandPort, OwnerContract, TileLaunchSpec, TileLauncher, Unbound,
};
use cubecl::tile::space::ComputeScope;
use cubek_std::routine::Grid;

/// Prepared max-pooling launch implementing [`TileLauncher`], writing each finished block through
/// a caller-chosen [`DestinationLaunch`].
pub struct PoolTileLaunch<R: PoolRoutine> {
    spec: TileLaunchSpec,
    routine: R,
    tensors: PoolTensors<Geometry>,
    binding: PoolBinding<Unbound>,
    width: usize,
    grid: Grid,
}

impl<R: PoolRoutine> PoolTileLaunch<R> {
    pub(crate) fn new(
        routine: R,
        tensors: PoolTensors<Geometry>,
        blueprint: &R::Blueprint,
        grid: Grid,
    ) -> Result<Self, Decline> {
        let binding = routine.bind_for_sink(&tensors, blueprint, &grid)?;
        let width = R::output_width(blueprint);
        let out_port = OperandPort {
            width_count: width,
            element_count: binding.output.geometry.shape().iter().product(),
            unbound: binding.output.clone(),
        };
        let partitioning = R::blueprint_partitioning(blueprint);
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
            width,
            grid,
        })
    }
}

impl<R: PoolRoutine> TileLauncher for PoolTileLaunch<R> {
    fn spec(&self) -> &TileLaunchSpec {
        &self.spec
    }

    fn launch_into<O: DestinationLaunch>(
        self,
        sink: impl FnOnce(Unbound) -> O::Operand,
    ) -> Result<(), Decline> {
        let out_operand = sink(self.binding.output);
        self.routine.dispatch_into::<O, _>(
            &self.tensors,
            PoolBinding {
                launcher: self.binding.launcher,
                input: self.binding.input,
                output: out_operand,
            },
            self.width,
            self.grid,
        );
        Ok(())
    }
}
