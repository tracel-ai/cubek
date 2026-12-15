use super::ConvOperands;
use super::axes;
use crate::components::ConvolutionOperation;
use crate::kernels::tiled::{
    B, CO, ChannelAxis, ConvChannelOperands, ConvDecline, ConvGrouping, ConvProblem, ConvRoles,
    LoneChannelKind,
};
use crate::launch::{ConvolutionInputs, SpatialWindow};
use cubecl::client::Client;
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::Decline;
use cubecl::tune::Work;
use cubek_matmul::definition::MatmulElems;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};
use cubek_std::InputBinding;
use cubek_std::routine::EstimatedProblem;

/// The tensors of one convolution on one client, held by the role they play in the contraction:
/// the gathered input, the rhs (the weight, or the output gradient) and the output (the
/// activation, or the weight gradient), and a forward's bias. A grouped convolution's tensors have
/// their channels split by group.
#[derive(Clone)]
pub struct ConvTensors {
    operation: ConvolutionOperation,
    grouping: ConvGrouping,
    operands: ConvOperands,
    window: Vec<SpatialWindow>,
    dtypes: MatmulElems,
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
        let lone_channel = LoneChannelKind::Contracted;
        let operands = [input, weight];
        Self::checked(
            operation,
            lone_channel,
            client,
            operands,
            out,
            window,
            dtypes,
        )?
        .with_any_bias(bias)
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
            LoneChannelKind::Contracted,
            client,
            operands,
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
        Self::checked(
            operation,
            LoneChannelKind::Contracted,
            client,
            operands,
            in_grad,
            window,
            dtypes,
        )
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
    /// [`forward`](Self::forward) run depthwise at one channel too.
    ///
    /// # Errors
    ///
    /// A [`ConvDecline`] reason, whatever the device.
    pub(crate) fn per_channel_forward(
        client: &Client,
        input: InputBinding,
        weight: InputBinding,
        bias: Option<InputBinding>,
        out: TensorBinding,
        window: &[SpatialWindow],
        dtypes: MatmulElems,
    ) -> Result<Self, Decline> {
        let operation = ConvolutionOperation::Forward;
        let lone_channel = LoneChannelKind::PerChannel;
        let operands = [input, weight];
        Self::checked(
            operation,
            lone_channel,
            client,
            operands,
            out,
            window,
            dtypes,
        )?
        .with_any_bias(bias)
    }

    /// These tensors as the buffers they bind.
    pub(crate) fn into_operands(self) -> ConvOperands {
        self.operands
    }

    /// The problem these tensors state. Their shapes are already the roles' views, as the checks
    /// that built them read each dim through those views.
    pub(crate) fn problem(&self) -> ConvProblem {
        ConvProblem::stated_by(
            &self.operands,
            self.operation,
            self.grouping,
            &self.window,
            &self.dtypes,
        )
    }

    /// The tensors of `operation`, `[input, rhs]` and `out`, once the roles agree on every extent
    /// they share: the batch, the input channels and the output channels, and the spatial extents
    /// the window states.
    fn checked(
        operation: ConvolutionOperation,
        lone_channel: LoneChannelKind,
        client: &Client,
        [input, rhs]: [InputBinding; 2],
        out: TensorBinding,
        window: &[SpatialWindow],
        dtypes: MatmulElems,
    ) -> Result<Self, Decline> {
        let (InputBinding::Normal(input, _), InputBinding::Normal(rhs, _)) = (input, rhs) else {
            return Err(ConvDecline::Quantized.into());
        };
        ConvProblem::check_sum_element(&dtypes)?;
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
        let grouping = channels.grouping_with(lone_channel, &shapes)?;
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
        };
        tensors
            .problem()
            .check_extents(&tensors.operands.out.shape)?;
        Ok(tensors)
    }

    /// These tensors with `bias`, where there is one.
    fn with_any_bias(self, bias: Option<InputBinding>) -> Result<Self, Decline> {
        match bias {
            Some(bias) => self.with_bias(bias),
            None => Ok(self),
        }
    }

    /// These tensors with `bias` added to every output channel.
    fn with_bias(self, bias: InputBinding) -> Result<Self, Decline> {
        let InputBinding::Normal(bias, element) = bias else {
            return Err(ConvDecline::Quantized.into());
        };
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
