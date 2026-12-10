//! Prepared tiled convolution launch implementing [`TileLauncher`]: [`ConvTileLaunch`].

use crate::kernels::tiled::{
    BiasTransform, BiasTransformOperand, ConvBinding, ConvProblem, ConvRoutine, ConvTensors,
    TileConvBlueprint, partitioning::ConvBlock,
};
use cubecl::tile::launch::{
    Decline, DestinationLaunch, MappedDestination, OperandPort, OwnerContract, TileLaunchSpec,
    TileLauncher, Unbound,
};
use cubecl::tile::{Dimension, Geometry, Launcher, TileTensorLaunch};
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::Grid;

/// Why preparation declines an empty convolution before building a sink launch.
pub(crate) const EMPTY_CONV_SINK: Decline = Decline::Unserved {
    why: "an empty convolution has no output elements to write to a destination",
};

/// A prepared tiled convolution launch implementing [`TileLauncher`], writing its finished tiles
/// once through a caller-chosen [`DestinationLaunch`] (automatically applying [`BiasTransform`]
/// ahead of it when per-channel bias is attached).
pub struct ConvTileLaunch<R, M> {
    spec: TileLaunchSpec,
    routine: R,
    problem: ConvProblem,
    blueprint: TileConvBlueprint<M>,
    launcher: Launcher,
    input: TileTensorLaunch,
    rhs: TileTensorLaunch,
    out: Unbound,
    bias: Option<TileTensorLaunch>,
}

impl<R, M> ConvTileLaunch<R, M>
where
    M: Microkernel,
    R: ConvRoutine<M>,
{
    /// Prepare a sink launch for `routine` over `tensors` at `(blueprint, grid)`.
    ///
    /// # Errors
    ///
    /// [`Decline`] when the convolution is empty or its operands cannot bind at `blueprint`'s
    /// widths.
    pub(crate) fn new(
        routine: R,
        problem: ConvProblem,
        tensors: ConvTensors<Geometry>,
        blueprint: TileConvBlueprint<M>,
        grid: Grid,
    ) -> Result<Self, Decline> {
        if tensors.is_empty() {
            return Err(EMPTY_CONV_SINK);
        }
        let binding = tensors.bind_for_sink(&problem, &blueprint, &grid)?;
        let out_port = OperandPort {
            width_count: blueprint.widths.out,
            element_count: binding.out.geometry.shape().iter().product(),
            unbound: binding.out.clone(),
        };
        let contract = owner_contract::<R, M>(
            &problem,
            &blueprint.partitioning,
            binding.out.spec.projection().dimensions(),
        );
        let spec = TileLaunchSpec {
            inputs: vec![None, None],
            output: Some(out_port),
            owner_contract: contract,
        };
        Ok(Self {
            spec,
            routine,
            problem,
            blueprint,
            launcher: binding.launcher,
            input: binding.input,
            rhs: binding.rhs,
            out: binding.out,
            bias: binding.bias,
        })
    }
}

impl<R, M> TileLauncher for ConvTileLaunch<R, M>
where
    M: Microkernel,
    R: ConvRoutine<M>,
{
    fn spec(&self) -> &TileLaunchSpec {
        &self.spec
    }

    fn launch_into<O: DestinationLaunch>(
        self,
        sink: impl FnOnce(Unbound) -> O::Operand,
    ) -> Result<(), Decline> {
        let out_operand = sink(self.out);
        match self.bias {
            Some(bias) => {
                let mapped = (
                    BiasTransformOperand {
                        bias,
                        dimensions: self.problem.roles().bias_dimensions(),
                    },
                    out_operand,
                );
                self.routine
                    .dispatch_into::<MappedDestination<BiasTransform, O>>(
                        &self.problem,
                        ConvBinding {
                            launcher: self.launcher,
                            input: self.input,
                            rhs: self.rhs,
                            out: mapped,
                            bias: None,
                        },
                        self.blueprint,
                    );
            }
            None => {
                self.routine.dispatch_into::<O>(
                    &self.problem,
                    ConvBinding {
                        launcher: self.launcher,
                        input: self.input,
                        rhs: self.rhs,
                        out: out_operand,
                        bias: None,
                    },
                    self.blueprint,
                );
            }
        }
        Ok(())
    }
}

/// Extent covered by a single owner along output axis `dim`.
fn owner_extent(problem: &ConvProblem, block: ConvBlock, dim: Dimension) -> usize {
    let roles = problem.roles();
    let dims = roles.dimensions();
    if dim == dims.m {
        block.rows
    } else if dim == dims.n {
        block.columns
    } else if roles.free.across == Some(dim) {
        block.across
    } else {
        1
    }
}

/// [`OwnerContract`] upheld by tiled convolution routine `R` on `problem` with `partitioning`.
fn owner_contract<R: ConvRoutine<M>, M: Microkernel>(
    problem: &ConvProblem,
    partitioning: &crate::kernels::tiled::ConvPartitioning,
    out_dims: &[Dimension],
) -> OwnerContract {
    let block = partitioning.block();
    let space = partitioning.space();
    let covered_axes = out_dims
        .iter()
        .copied()
        .filter(|&dim| owner_extent(problem, block, dim) >= space.extent(dim))
        .collect();
    OwnerContract {
        scope: R::OWNER_SCOPE,
        covered_axes,
        uniform_consume: R::UNIFORM_CONSUME,
    }
}
