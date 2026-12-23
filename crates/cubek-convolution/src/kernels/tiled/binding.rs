use super::tensors::ConvOperands;
use super::{ConvPhasing, ConvPlacement, ConvProblem, ConvRoutine};
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{Arg, BoundaryPolicy, Decline, Labelled};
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

/// The element an input's buffer is bound in.
#[derive(Debug, Clone, Copy)]
enum InputElement {
    Stored(ElemType),
    /// Words of values of this kind, which a stage's fill converts.
    Words(FloatKind),
}

impl InputElement {
    fn of(stored: ElemType, converts: bool) -> Self {
        match (stored, converts) {
            (ElemType::Float(kind), true) => Self::Words(kind),
            _ => Self::Stored(stored),
        }
    }

    fn bound(self) -> ElemType {
        match self {
            Self::Stored(element) => element,
            Self::Words(_) => ElemType::UInt(UIntKind::U32),
        }
    }

    fn read(self, input: Arg<'_, Labelled>) -> Arg<'_, Labelled> {
        match self {
            Self::Stored(_) => input,
            Self::Words(kind) => input.packed(kind),
        }
    }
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
        let placement = R::placement(&blueprint);
        let converts_inputs = R::converts_inputs(&blueprint);
        let binding = ConvBinding::bind(launcher, operands, problem, placement, converts_inputs)?;
        Ok(Self { binding, blueprint })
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
    /// overhangs it, both inputs as words where `converts_inputs`.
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
        converts_inputs: bool,
    ) -> Result<Self, Decline> {
        let partitioning = &placement.partitioning;
        let roles = problem.roles();
        let widths = placement.widths;
        let [lhs, rhs] = [problem.elements.lhs, problem.elements.rhs]
            .map(|stored| InputElement::of(stored, converts_inputs));
        let input = launcher
            .arg(operands.input, lhs.bound())
            .gathered(problem.input_projection());
        let input = lhs.read(input).vectorize(widths.lhs);
        // A box that overhangs a gathered dimension reads past the input even where every real
        // output position reads inside it.
        let inside = problem.reads_inside() && !partitioning.overhangs_gathered(&roles);
        let input = match inside {
            true => input,
            false => input.boundary(BoundaryPolicy::Every(Boundary::Zero)),
        }
        .build()?;
        let input = match problem.reads_inside() {
            true => input,
            false => input.with_boundaries(&problem.input_edges())?,
        };
        let phased = roles.phasing != ConvPhasing::Whole;
        let rhs_axes = roles.rhs_axes();
        let weight = launcher.arg(operands.rhs, rhs.bound());
        let weight = match phased {
            true => weight.gathered(problem.phased_weight_projection()),
            false => weight.dimensions(&rhs_axes),
        };
        let rhs = rhs.read(weight).vectorize(widths.rhs);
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
        let rhs = rhs.build()?;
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
