use super::tensors::ConvOperands;
use super::tensors::axes::Axis;
use super::{ConvPhasing, ConvProblem, ConvRoles, ConvTensors};
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::tile::kind::{Boundary, Write};
use cubecl::tile::launch::{Arg, Bound, BoundaryPolicy, Buffered, Decline, Labelled};
use cubecl::tile::{Dimension, Launcher, Partitioning, TileTensorLaunch};
use cubek_compose::{
    ContractMicrokernel, KernelOperandsLaunch, LaunchOperands, MicrokernelNode, PreparedLaunch,
};
use cubek_microkernel::matmul::MatmulOperands;

/// The arguments of one launch, its operands bound under its launcher. Its `Debug` names the type
/// only: the tile DSL's `Launcher` has none.
pub struct ConvBinding {
    pub launcher: Launcher,
    pub input: TileTensorLaunch,
    pub rhs: TileTensorLaunch,
    pub out: Bound,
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

impl core::fmt::Debug for ConvBinding {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ConvBinding").finish_non_exhaustive()
    }
}

fn bounded_extents_for(prepared: &PreparedLaunch) -> Vec<u32> {
    let Some(MicrokernelNode::Contract(ContractMicrokernel::PlaneWindow(node))) =
        prepared.blueprint().node_at(0)
    else {
        return Vec::new();
    };
    let space = prepared.concrete_space();
    node.bounded_dims
        .iter()
        .map(|&dim| space.extent(dim) as u32)
        .collect()
}

/// The output's buffer and the labels of its axes, in the order a kernel walks them.
struct OutputView {
    pub buffer: TensorBinding,
    /// The dimension of each axis, a flattened one's named once a piece: an Arrival Usage.
    pub axes: Vec<Dimension>,
    /// The dimensions the axes address, each once: an Arrival Usage.
    pub coordinates: Vec<Dimension>,
}

impl OutputView {
    /// `buffer`, stored as `roles` list it, viewed with `last` as its last axis: as stored, or its
    /// last two axes exchanged.
    ///
    /// # Assumptions
    ///
    /// `last` is one of the last two dimensions of [`ConvRoles::out`].
    fn ending_with(
        last: Dimension,
        buffer: TensorBinding,
        roles: &ConvRoles,
    ) -> Result<Self, Decline> {
        let mut axes = roles.out_axes();
        let mut coordinates: Vec<_> = roles.out_coordinates().collect();
        if axes.last() == Some(&last) {
            return Ok(Self {
                buffer,
                axes,
                coordinates,
            });
        }
        exchange_last_two(&mut axes);
        exchange_last_two(&mut coordinates);
        Ok(Self {
            buffer: Axis::rewrite(buffer, |axes| exchange_last_two(axes))?,
            axes,
            coordinates,
        })
    }
}

fn exchange_last_two<T>(axes: &mut [T]) {
    let last = axes.len() - 1;
    axes.swap(last - 1, last);
}

impl ConvBinding {
    /// Whether `prepared`'s stage fill converts both inputs on the fly (e.g. `f32` to `tf32`).
    pub fn converts_inputs(prepared: &PreparedLaunch) -> bool {
        match prepared.blueprint().node_at(0) {
            Some(MicrokernelNode::Contract(ContractMicrokernel::CubeStagedEpilogue(node))) => {
                node.walk.reads() != MatmulOperands::AS_BOUND
            }
            _ => false,
        }
    }

    /// Binds `tensors` against `prepared` for `problem` and executes the composed contraction
    /// kernel.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if the launcher refuses `tensors`' client, if operand binding refuses a
    /// settled width, or if execution preconditions fail.
    pub fn execute_conv_launch(
        prepared: &PreparedLaunch,
        problem: &ConvProblem,
        tensors: ConvTensors,
    ) -> Result<(), Decline> {
        let operands = tensors.into_operands();
        let client = operands.client.clone();
        let launcher = prepared.launcher(&client)?;
        let binding = Self::bind(launcher, operands, problem, prepared)?;
        let widths = prepared
            .operand_widths()
            .expect("contraction launch states operand widths");
        let bounded_extents = bounded_extents_for(prepared);
        let kernel_operands = KernelOperandsLaunch::three_inputs_with_u32_scalars(
            binding.input,
            binding.rhs,
            binding.bias,
            &bounded_extents,
        );
        prepared.execute::<Buffered>(
            &client,
            LaunchOperands {
                partitioning: binding.launcher.partitioning_arg(),
                operands: kernel_operands,
                elements: [
                    problem.sum,
                    problem.elements.lhs,
                    problem.elements.rhs,
                    problem.elements.out,
                ],
                output_width_count: widths[2],
            },
            (binding.out, Write::Replace),
            None,
        )
    }

    /// The `operands` of `problem` bound under `launcher` for `prepared`, each masked where a box
    /// overhangs it, both inputs as words when `prepared` converts inputs on stage fill.
    ///
    /// # Assumptions
    ///
    /// `launcher` was built by `prepared.launcher(&operands.client)`, and `problem` is the one
    /// `operands` state, flattened as `prepared` was prepared.
    ///
    /// # Errors
    ///
    /// A width the binding cannot serve one of the operands at.
    pub fn bind(
        launcher: Launcher,
        operands: ConvOperands,
        problem: &ConvProblem,
        prepared: &PreparedLaunch,
    ) -> Result<Self, Decline> {
        let concrete_partitioning = Partitioning::new(
            prepared.concrete_space().clone(),
            prepared.blueprint().partitioning().levels().to_vec(),
        );
        let roles = problem.roles();
        let [lhs_width, rhs_width, out_width] = prepared
            .operand_widths()
            .expect("contraction launch states operand widths");
        let converts = Self::converts_inputs(prepared);
        let [lhs, rhs] = [problem.elements.lhs, problem.elements.rhs]
            .map(|stored| InputElement::of(stored, converts));
        let input = launcher
            .arg(operands.input, lhs.bound())
            .gathered(problem.input_projection());
        let input = lhs.read(input).vectorize(lhs_width);
        // A box that overhangs a gathered dimension reads past the input even where every real
        // output position reads inside it.
        let overhangs_gathered = roles
            .gathered()
            .any(|dim| concrete_partitioning.overhangs(dim));
        let inside = problem.reads_inside() && !overhangs_gathered;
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
        let rhs = rhs.read(weight).vectorize(rhs_width);
        // A tap past the weight's end reads zero, which only a checked axis does.
        let rhs = match problem.phased_tap_strides().next().is_none() {
            true => rhs,
            false => rhs.boundary(BoundaryPolicy::Every(Boundary::Zero)),
        };
        let columns = roles.dimensions().n;
        let last = prepared.output_lined_along().unwrap_or(columns);
        let view = OutputView::ending_with(last, operands.out, &roles)?;
        let out = launcher.arg(view.buffer, problem.elements.out);
        let mut out = match phased {
            true => out.gathered(problem.phased_output_projection()),
            false => out.dimensions(&view.axes),
        }
        .vectorize(out_width)
        .build()?;
        let masked: Vec<_> = view
            .coordinates
            .into_iter()
            .map(|dimension| (dimension == roles.dimensions().m).then_some(Boundary::Zero))
            .collect();
        out = match prepared.masks_out() && !out.spec().is_checked() {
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
            out,
            bias: bias.map(|bias| bias.arg()),
        })
    }
}
