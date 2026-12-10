use super::{
    BiasTransform, BiasTransformOperand, ConvBinding, ConvFlatten, ConvProblem, ConvTensors,
    TileConvBlueprint,
};
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, Decline, DestinationLaunch, MappedDestination};
use cubecl::tile::space::ComputeScope;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::{Grid, Routine};

/// A routine around microkernel `M`: it prepares a [`TileConvBlueprint`] and launches it on
/// tensors.
///
/// A routine states how it places its microkernel and which kernel it dispatches; the launch
/// around those is written once, here.
pub trait ConvRoutine<M: Microkernel>:
    Routine<Problem = ConvProblem, Microkernel = M, Blueprint = TileConvBlueprint<M>>
{
    /// Owner scope at which this routine opens and consumes its output destination.
    const OWNER_SCOPE: ComputeScope;

    /// Whether every unit of the owner scope uniformly reaches `consume`.
    const UNIFORM_CONSUME: bool;

    /// Whether `settings` flatten the batch and the output positions into one dimension.
    fn flatten(_settings: &Self::Settings) -> ConvFlatten {
        ConvFlatten::Unflattened
    }

    /// Launch the kernel `blueprint` compiles over `binding`, writing finished tiles into `O`.
    fn dispatch_into<O: DestinationLaunch>(
        &self,
        problem: &ConvProblem,
        binding: ConvBinding<O::Operand>,
        blueprint: TileConvBlueprint<M>,
    );

    /// Launch the kernel `blueprint` compiles over `binding`, composing [`BiasTransform`] ahead of
    /// [`Buffered`] whenever a bias tensor is attached.
    fn dispatch(
        &self,
        problem: &ConvProblem,
        binding: ConvBinding,
        blueprint: TileConvBlueprint<M>,
    ) {
        let ConvBinding {
            launcher,
            input,
            rhs,
            out,
            bias,
        } = binding;
        match bias {
            Some(bias) => {
                let operand = (
                    BiasTransformOperand {
                        bias,
                        dimensions: problem.roles().bias_dimensions(),
                    },
                    (out, Write::Replace),
                );
                self.dispatch_into::<MappedDestination<BiasTransform, Buffered>>(
                    problem,
                    ConvBinding {
                        launcher,
                        input,
                        rhs,
                        out: operand,
                        bias: None,
                    },
                    blueprint,
                );
            }
            None => {
                self.dispatch_into::<Buffered>(
                    problem,
                    ConvBinding {
                        launcher,
                        input,
                        rhs,
                        out: (out, Write::Replace),
                        bias: None,
                    },
                    blueprint,
                );
            }
        }
    }

    /// The convolution `tensors` state, prepared for `hw` at `settings` and launched on their
    /// client's device.
    ///
    /// # Errors
    ///
    /// Why `hw` cannot run the convolution at these settings.
    fn launch_on(
        &self,
        hw: &Hardware,
        tensors: ConvTensors,
        settings: &Self::Settings,
    ) -> Result<(), Decline> {
        let problem = tensors.problem().with_flatten(Self::flatten(settings))?;
        let prepared = Self::prepare(hw, &problem, settings)?;
        self.launch_prepared(&problem, tensors, prepared)
    }

    /// The convolution `tensors` state, launched at the first of the routine's own settings that
    /// prepares it on `hw`.
    ///
    /// # Errors
    ///
    /// Why the last setting declines it where none serves.
    fn launch_first_served(&self, hw: &Hardware, tensors: ConvTensors) -> Result<(), Decline> {
        let problem = tensors.problem();
        let prepared = Self::prepare_first_served(hw, &problem)?;
        self.launch_prepared(&problem, tensors, prepared)
    }

    /// The convolution `tensors` state of `problem`, launched as `prepared` places it.
    ///
    /// # Errors
    ///
    /// A width the binding cannot serve one of the operands at.
    fn launch_prepared(
        &self,
        problem: &ConvProblem,
        tensors: ConvTensors,
        (blueprint, grid): (TileConvBlueprint<M>, Grid),
    ) -> Result<(), Decline> {
        let binding = tensors.bind(problem, &blueprint, &grid)?;
        self.dispatch(problem, binding, blueprint);
        Ok(())
    }
}
