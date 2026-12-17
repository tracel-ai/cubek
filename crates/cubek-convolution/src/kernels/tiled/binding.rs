use super::tensors::ConvOperands;
use super::{ConvPhasing, ConvPlacement, ConvProblem, ConvReduction, ConvRoutine};
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{BoundaryPolicy, Decline};
use cubecl::tile::{Launcher, TileTensorLaunch};

/// The arguments of one launch, its operands bound under its launcher. Its `Debug` names the type
/// only: the tile DSL's `Launcher` has none.
pub struct ConvBinding {
    pub launcher: Launcher,
    pub input: TileTensorLaunch,
    pub rhs: TileTensorLaunch,
    pub out: TileTensorLaunch,
    pub bias: Option<TileTensorLaunch>,
}

/// One launch ready to dispatch: operands bound for a blueprint, which is the one the kernel
/// compiles.
///
/// # Guarantees
///
/// The binding was bound for the blueprint the value holds: it binds them together.
#[derive(Debug)]
pub struct ConvLaunch<B> {
    binding: ConvBinding,
    blueprint: B,
    /// What runs after the kernel, where its contraction is split.
    reduction: Option<ConvReduction>,
}

impl<B> ConvLaunch<B> {
    /// `operands` of `problem` bound under `launcher` for `blueprint`, the routine `R`'s.
    ///
    /// # Assumptions
    ///
    /// As [`ConvBinding::bind`], for the placement of `blueprint`.
    ///
    /// # Errors
    ///
    /// As [`ConvBinding::bind`].
    pub fn bind<R: ConvRoutine<Blueprint = B> + ?Sized>(
        launcher: Launcher,
        operands: ConvOperands,
        problem: &ConvProblem,
        blueprint: B,
    ) -> Result<Self, Decline> {
        let binding = ConvBinding::bind(launcher, operands, problem, R::placement(&blueprint))?;
        Ok(Self {
            binding,
            blueprint,
            reduction: None,
        })
    }

    /// This launch, writing partials that `reduction` sums once it has run.
    pub fn reduced_by(self, reduction: Option<ConvReduction>) -> Self {
        Self { reduction, ..self }
    }

    /// What runs after the kernel, taken out of the launch.
    pub fn take_reduction(&mut self) -> Option<ConvReduction> {
        self.reduction.take()
    }

    /// The binding and the blueprint it was bound for.
    pub fn into_parts(self) -> (ConvBinding, B) {
        (self.binding, self.blueprint)
    }
}

impl core::fmt::Debug for ConvBinding {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ConvBinding").finish_non_exhaustive()
    }
}

impl ConvBinding {
    /// The `operands` of `problem` bound under `launcher`, each masked where a box of `placement`
    /// overhangs it.
    ///
    /// # Assumptions
    ///
    /// `launcher` was built by the grid prepared for `problem` and `placement`, over the
    /// partitioning and space of `placement`, on the client of `operands`, and `problem` is the
    /// one `operands` state, flattened as `placement` was prepared.
    ///
    /// # Errors
    ///
    /// A width the binding cannot serve one of the operands at. It is the binding's own refusal:
    /// the problem holds the output's strides only, so strides of the input or the rhs that
    /// preparation never saw can refuse a width for real.
    pub fn bind(
        launcher: Launcher,
        operands: ConvOperands,
        problem: &ConvProblem,
        placement: &ConvPlacement,
    ) -> Result<Self, Decline> {
        let partitioning = &placement.partitioning;
        let roles = problem.roles();
        let widths = placement.widths;
        let input = launcher
            .arg(operands.input, problem.elements.lhs)
            .gathered(problem.input_projection())
            .vectorize(widths.lhs);
        // A box that overhangs a gathered dimension reads past the input even where every real
        // output position reads inside it.
        let inside = problem.reads_inside() && !partitioning.overhangs_gathered(&roles);
        let input = match inside {
            true => input,
            false => input.boundary(BoundaryPolicy::Every(Boundary::Zero)),
        };
        let phased = roles.phasing != ConvPhasing::Whole;
        let split = problem.split.is_some();
        let rhs_axes = roles.rhs_axes();
        let rhs = launcher.arg(operands.rhs, problem.elements.rhs);
        let rhs = match (phased, split) {
            (true, _) => rhs.gathered(problem.phased_weight_projection()),
            (false, true) => rhs.gathered(problem.split_rhs_projection()),
            (false, false) => rhs.dimensions(&rhs_axes),
        }
        .vectorize(widths.rhs);
        // A tap past the weight's end reads zero, which only a checked axis does.
        let rhs = match problem.phased_tap_strides().next().is_none() {
            true => rhs,
            false => rhs.boundary(BoundaryPolicy::Every(Boundary::Zero)),
        };
        let out = launcher.arg(operands.out, problem.elements.out);
        let out_axes = roles.out_axes();
        let mut out = match phased {
            true => out.gathered(problem.phased_output_projection()),
            false => out.dimensions(&out_axes),
        }
        .vectorize(widths.out)
        .build()?;
        let masked: Vec<_> = roles
            .out_coordinates()
            .map(|dimension| (dimension == roles.dimensions().m).then_some(Boundary::Zero))
            .collect();
        out = match placement.masks_out && !out.spec().is_checked() {
            true => out.with_boundaries(&masked)?,
            false => out,
        };
        let (input, rhs) = (input.build()?, rhs.build()?);
        let bias = operands
            .bias
            .map(|bias| {
                launcher
                    .arg(bias, problem.elements.out)
                    .dimensions(&roles.bias_dimensions())
                    .vectorize(1)
                    .build()
            })
            .transpose()?;
        Ok(Self {
            launcher,
            input: input.arg(),
            rhs: rhs
                .arg()
                .runtime_map(problem.phased_tap_strides().collect(), Vec::new()),
            out: out.arg(),
            bias: bias.map(|bias| bias.arg()),
        })
    }
}
