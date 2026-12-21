use super::ConvOperands;
use super::axes;
use crate::components::ConvolutionOperation;
use crate::kernels::tiled::{
    B, CO, ChannelAxis, ConvChannelOperands, ConvDecline, ConvGrouping, ConvProblem, ConvRoles,
};
use crate::launch::{ConvolutionInputs, SpatialWindow};
use crate::routines::copy::CopyLayout;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::std::tensor::into_contiguous_pitched;
use cubecl::tile::launch::Decline;
use cubecl::tune::Work;
use cubecl::zspace::Strides;
use cubek_matmul::definition::MatmulElems;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};
use cubek_std::InputBinding;
use cubek_std::routine::EstimatedProblem;
use std::sync::{Arc, OnceLock};

/// The tensors of one convolution on one client, held by the role they play in the contraction:
/// the gathered input, the rhs (the weight, or the output gradient) and the output (the
/// activation, or the weight gradient), and a forward's bias. A grouped convolution's tensors have
/// their channels split by group.
///
/// # Guarantees
///
/// An input or rhs whose innermost axis is strided is copied only when the problem, the operands
/// or the bound tensors are first asked of it, never before a device refusal that
/// [`refused_before_copy`](Self::refused_before_copy) can settle.
#[derive(Clone)]
pub struct ConvTensors {
    operation: ConvolutionOperation,
    grouping: ConvGrouping,
    operands: ConvOperands,
    window: Vec<SpatialWindow>,
    dtypes: MatmulElems,
    copies: Option<Arc<PendingCopies>>,
}

/// The tensors as given, whose strided input or rhs a copy replaces, and what the copy gave once
/// made.
struct PendingCopies {
    input: (TensorBinding, ElemType),
    rhs: (TensorBinding, ElemType),
    bias: Option<(TensorBinding, ElemType)>,
    out: TensorBinding,
    window: Vec<SpatialWindow>,
    copied: OnceLock<ConvTensors>,
}

impl core::fmt::Debug for ConvTensors {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ConvTensors").finish_non_exhaustive()
    }
}

impl ConvTensors {
    /// The convolution `inputs` state over `window`, each element as `dtypes` says.
    ///
    /// # Errors
    ///
    /// A [`ConvDecline`] reason, whatever the device.
    pub fn of(
        client: &Client,
        inputs: ConvolutionInputs,
        window: &[SpatialWindow],
        dtypes: MatmulElems,
    ) -> Result<Self, Decline> {
        match inputs {
            ConvolutionInputs::Forward {
                input,
                weight,
                bias,
                out,
            } => Self::forward(client, input, weight, bias, out, window, dtypes),
            ConvolutionInputs::BackwardWeight {
                input,
                out_grad,
                weight_grad,
            } => Self::backward_weight(client, input, out_grad, weight_grad, window, dtypes),
            ConvolutionInputs::BackwardData {
                out_grad,
                weights,
                in_grad,
            } => Self::backward_data(client, out_grad, weights, in_grad, window, dtypes),
        }
    }

    /// The forward convolution of `input` and `weight` into `out` over `window`, each element as
    /// `dtypes` says.
    ///
    /// # Errors
    ///
    /// A [`ConvDecline`] reason, whatever the device.
    pub fn forward(
        client: &Client,
        input: InputBinding,
        weight: InputBinding,
        bias: Option<InputBinding>,
        out: TensorBinding,
        window: &[SpatialWindow],
        dtypes: MatmulElems,
    ) -> Result<Self, Decline> {
        let operation = ConvolutionOperation::Forward;
        let operands = [input, weight];
        Self::checked(operation, client, operands, bias, out, window, dtypes)
    }

    /// The weight gradient of `input` and `out_grad` into `weight_grad` over `window`, each
    /// element as `dtypes` says.
    ///
    /// # Errors
    ///
    /// A [`ConvDecline`] reason, whatever the device.
    pub fn backward_weight(
        client: &Client,
        input: InputBinding,
        out_grad: InputBinding,
        weight_grad: TensorBinding,
        window: &[SpatialWindow],
        dtypes: MatmulElems,
    ) -> Result<Self, Decline> {
        let operation = ConvolutionOperation::BackwardWeight;
        let operands = [input, out_grad];
        Self::checked(
            operation,
            client,
            operands,
            None,
            weight_grad,
            window,
            dtypes,
        )
    }

    /// The data gradient of `out_grad` and `weights` into `in_grad` over `window`, each element
    /// as `dtypes` says.
    ///
    /// # Errors
    ///
    /// [`ConvDecline::DataBackwardStridedDilated`], or another [`ConvDecline`] reason.
    pub fn backward_data(
        client: &Client,
        out_grad: InputBinding,
        weights: InputBinding,
        in_grad: TensorBinding,
        window: &[SpatialWindow],
        dtypes: MatmulElems,
    ) -> Result<Self, Decline> {
        if (window.iter()).any(|window| window.stride > 1 && window.dilation > 1) {
            return Err(ConvDecline::DataBackwardStridedDilated.into());
        }
        let operation = ConvolutionOperation::BackwardData;
        let operands = [out_grad, weights];
        Self::checked(operation, client, operands, None, in_grad, window, dtypes)
    }

    /// Whether the output holds no element, so a launch has nothing to compute.
    pub fn is_empty(&self) -> bool {
        self.operands.writes_nothing()
    }

    /// The client these tensors live on.
    pub fn client(&self) -> &Client {
        &self.operands.client
    }

    /// What the convolution these tensors state asks for, whichever routine runs it.
    pub fn demand(&self) -> Work {
        self.problem().demand()
    }
}

impl ConvTensors {
    /// These tensors as the buffers they bind.
    pub(crate) fn into_operands(self) -> ConvOperands {
        self.copied().operands.clone()
    }

    /// Whether a copy of the input or the rhs is still to be made.
    pub(crate) fn copy_pending(&self) -> bool {
        self.copies
            .as_ref()
            .is_some_and(|copies| copies.copied.get().is_none())
    }

    /// Declines when `serves` declines the problem under every layout the pending copies may
    /// give, without making them. Always `Ok` where no copy is pending.
    ///
    /// The runtime picks the pitch of a copy, so the layouts tried are those of
    /// [`CopyLayout::ALL`].
    ///
    /// # Errors
    ///
    /// The decline of the first layout, where every layout is declined.
    pub(crate) fn refused_before_copy(
        &self,
        serves: impl Fn(&ConvProblem) -> Result<(), Decline>,
    ) -> Result<(), Decline> {
        let Some(copies) = self.copies.as_ref().filter(|_| self.copy_pending()) else {
            return Ok(());
        };
        let mut first = None;
        let mut tried: Vec<ConvProblem> = Vec::new();
        for layout in CopyLayout::ALL {
            let problem = self.problem_with_layout(copies, layout);
            if tried.contains(&problem) {
                continue;
            }
            match serves(&problem) {
                Ok(()) => return Ok(()),
                Err(declined) => {
                    first.get_or_insert(declined);
                }
            }
            tried.push(problem);
        }
        first.map_or(Ok(()), Err)
    }

    /// The problem these tensors state. Their shapes are already the roles' views, as the checks
    /// that built them read each dim through those views.
    pub(crate) fn problem(&self) -> ConvProblem {
        let copied = self.copied();
        ConvProblem::stated_by(
            &copied.operands,
            copied.operation,
            copied.grouping,
            &copied.window,
            &copied.dtypes,
        )
    }

    /// These tensors with their pending copies made, once.
    fn copied(&self) -> &Self {
        let Some(copies) = &self.copies else {
            return self;
        };
        copies.copied.get_or_init(|| {
            let [input, rhs] = [&copies.input, &copies.rhs]
                .map(|operand| Self::innermost_contiguous(&self.operands.client, operand.clone()));
            self.restated(copies, input, rhs)
                .expect("a copy keeps the shapes the tensors were checked on")
        })
    }

    /// The tensors of `operation`, `[input, rhs]`, `bias` and `out`, stated once as given so that
    /// a convolution any check refuses has launched nothing, then again over a copy of each input
    /// whose innermost axis is strided, which the kernels would read one element at a time.
    fn checked(
        operation: ConvolutionOperation,
        client: &Client,
        [input, rhs]: [InputBinding; 2],
        bias: Option<InputBinding>,
        out: TensorBinding,
        window: &[SpatialWindow],
        dtypes: MatmulElems,
    ) -> Result<Self, Decline> {
        let normal = |operand| match operand {
            InputBinding::Normal(tensor, elem) => Ok((tensor, elem)),
            InputBinding::Quantized { .. } => Err(Decline::from(ConvDecline::Quantized)),
        };
        let (input, rhs, bias) = (normal(input)?, normal(rhs)?, bias.map(normal).transpose()?);
        let copies = PendingCopies {
            input,
            rhs,
            bias,
            out,
            window: window.to_vec(),
            copied: OnceLock::new(),
        };
        let tensors = Self::stated_with_bias(
            operation,
            client,
            [copies.input.0.clone(), copies.rhs.0.clone()],
            &copies,
            dtypes,
        )?;
        let narrow = Self::reads_narrow(&copies.input.0) || Self::reads_narrow(&copies.rhs.0);
        match tensors.is_empty() || !narrow {
            true => Ok(tensors),
            false => Ok(Self {
                copies: Some(Arc::new(copies)),
                ..tensors
            }),
        }
    }

    /// The tensors `copies` state with `input` and `rhs` in place of its own.
    fn restated(
        &self,
        copies: &PendingCopies,
        input: TensorBinding,
        rhs: TensorBinding,
    ) -> Result<Self, Decline> {
        Self::stated_with_bias(
            self.operation,
            &self.operands.client,
            [input, rhs],
            copies,
            self.dtypes.clone(),
        )
    }

    fn stated_with_bias(
        operation: ConvolutionOperation,
        client: &Client,
        operands: [TensorBinding; 2],
        copies: &PendingCopies,
        dtypes: MatmulElems,
    ) -> Result<Self, Decline> {
        let tensors = Self::stated(
            operation,
            client,
            operands,
            copies.out.clone(),
            &copies.window,
            dtypes,
        )?;
        match copies.bias.clone() {
            Some((bias, elem)) => tensors.with_bias(bias, elem),
            None => Ok(tensors),
        }
    }

    /// The tensors of `operation`, `[input, rhs]` and `out`, once the roles agree on every extent
    /// they share: the batch, the input channels and the output channels, and the spatial extents
    /// the window states.
    fn stated(
        operation: ConvolutionOperation,
        client: &Client,
        [input, rhs]: [TensorBinding; 2],
        out: TensorBinding,
        window: &[SpatialWindow],
        dtypes: MatmulElems,
    ) -> Result<Self, Decline> {
        if !matches!(dtypes.acc_global, ElemType::Float(_)) {
            return Err(ConvDecline::OutputElement.into());
        }
        let rank = window.len() + 2;
        if [&input, &rhs, &out]
            .iter()
            .any(|tensor| tensor.shape.len() != rank)
        {
            return Err(ConvDecline::RankMismatch.into());
        }
        let channels = ConvChannelOperands::of(operation)?;
        let shapes = MatmulOperands {
            lhs: &input.shape[..],
            rhs: &rhs.shape[..],
            out: &out.shape[..],
        };
        let grouping = channels.grouping(&shapes)?;
        let roles = ConvRoles::of(operation, grouping, window)?;
        let input = axes::split(&roles, MatmulOperand::Lhs, input)?;
        let rhs = axes::split(&roles, MatmulOperand::Rhs, rhs)?;
        let out = axes::split(&roles, MatmulOperand::Out, out)?;
        let (rhs, out) = (axes::rhs_view(&roles, rhs)?, axes::out_view(&roles, out)?);
        let extents = &roles.extents;
        let channels = |dimension| {
            (dimension == roles.inner.lhs).then_some(
                extents
                    .lhs_channels(roles.inner.lhs)
                    .read_shape(&input.shape),
            )
        };
        let checks = [
            (CO, ConvDecline::OutChannels, channels(CO)),
            (
                B,
                ConvDecline::Batch,
                Some(extents.batch.read_shape(&input.shape)),
            ),
        ];
        if let Some(&(_, declined, _)) = checks.iter().find(|&&(dimension, _, extent)| {
            !axes::agree_on(&roles, dimension, extent, [&rhs, &out])
        }) {
            return Err(declined.into());
        }
        let tensors = Self {
            operation,
            grouping,
            operands: ConvOperands {
                client: client.clone(),
                input,
                rhs,
                out,
                bias: None,
            },
            window: window.iter().map(|window| window.canonical()).collect(),
            dtypes,
            copies: None,
        };
        if let Some(declined) = tensors.problem().window_mismatch() {
            return Err(declined.into());
        }
        if !tensors.is_empty() && tensors.problem().contracts_nothing() {
            return Err(ConvDecline::ContractionEmpty.into());
        }
        Ok(tensors)
    }

    /// Whether `operand`'s innermost axis is strided: the kernels read vectors along it only.
    fn reads_narrow(operand: &TensorBinding) -> bool {
        match (operand.shape.last(), operand.strides.last()) {
            (Some(&extent), Some(&stride)) => extent > 1 && stride != 1,
            _ => false,
        }
    }

    /// `operand`, or a copy of it with its innermost axis contiguous where it [reads
    /// narrow](Self::reads_narrow).
    fn innermost_contiguous(
        client: &Client,
        (operand, elem): (TensorBinding, ElemType),
    ) -> TensorBinding {
        match Self::reads_narrow(&operand) {
            true => into_contiguous_pitched(client, operand, elem).binding(),
            false => operand,
        }
    }

    /// The problem as the copies would state it, laid out as `layout`.
    fn problem_with_layout(&self, copies: &PendingCopies, layout: CopyLayout) -> ConvProblem {
        let [input, rhs] =
            [&copies.input, &copies.rhs].map(|operand| Self::as_copied(operand.clone(), layout));
        self.restated(copies, input, rhs)
            .expect("a layout keeps the shapes the tensors were checked on")
            .problem()
    }

    /// `operand` as a copy of it that [reads narrow](Self::reads_narrow) would lie in `layout`;
    /// `operand` itself where it does not.
    fn as_copied((operand, elem): (TensorBinding, ElemType), layout: CopyLayout) -> TensorBinding {
        let strides = layout.strides(&operand.shape, elem.size());
        match Self::reads_narrow(&operand) {
            true => Self::at_buffer_start(operand, strides),
            false => operand,
        }
    }

    /// `operand` over a fresh buffer's `strides`: a copy starts at its buffer's start.
    fn at_buffer_start(mut operand: TensorBinding, strides: Strides) -> TensorBinding {
        operand.strides = strides;
        operand.handle.offset_start = None;
        operand
    }

    /// These tensors with `bias` added to every output channel.
    fn with_bias(self, bias: TensorBinding, element: ElemType) -> Result<Self, Decline> {
        // The bias add reads its values along the output channels, which a depthwise forward
        // does not have: its channels are the groups.
        if self.grouping.is_depthwise() {
            return Err(ConvDecline::Depthwise.into());
        }
        let problem = self.problem();
        if bias.shape.len() != 1 || bias.shape[0] != problem.group_count * problem.out_channel_count
        {
            return Err(ConvDecline::BiasShape.into());
        }
        if element != self.dtypes.acc_global {
            return Err(ConvDecline::BiasElement.into());
        }
        let bias = axes::split_channels(ChannelAxis::First, bias, self.grouping)?;
        Ok(Self {
            operands: ConvOperands {
                bias: Some(bias),
                ..self.operands
            },
            ..self
        })
    }
}
