use super::ConvOperands;
use super::axes;
use crate::components::ConvolutionOperation;
use crate::kernels::tiled::{
    B, CO, ChannelAxis, ConvChannelOperands, ConvDecline, ConvGrouping, ConvProblem, ConvRoles,
};
use crate::launch::{ConvolutionInputs, SpatialWindow};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::Decline;
use cubecl::tune::Work;
use cubek_matmul::definition::MatmulElems;
use cubek_matmul::kernels::MatmulReading;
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
    reading: MatmulReading,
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

    /// These tensors, their inputs read as `reading` allows.
    pub fn with_reading(self, reading: MatmulReading) -> Self {
        Self { reading, ..self }
    }
}

impl ConvTensors {
    /// These tensors as the buffers they bind.
    pub(crate) fn into_operands(self) -> ConvOperands {
        self.operands
    }

    /// The buffers these tensors bind, each as its role views it.
    pub(crate) fn operands(&self) -> &ConvOperands {
        &self.operands
    }

    /// The operation these tensors are of, and how their channels are split.
    pub(crate) fn operation(&self) -> (ConvolutionOperation, ConvGrouping) {
        (self.operation, self.grouping)
    }

    /// The element of the output.
    pub(crate) fn output_element(&self) -> ElemType {
        self.dtypes.acc_global
    }

    /// This convolution as `group_count` groups over `operands`, viewed as a grouped one's are,
    /// summed and written in `sum`.
    pub(crate) fn regrouped(
        &self,
        group_count: usize,
        operands: ConvOperands,
        sum: ElemType,
    ) -> Self {
        Self {
            grouping: ConvGrouping::Grouped(group_count),
            operands,
            dtypes: MatmulElems {
                acc_global: sum,
                acc_stage: sum,
                acc_register: sum,
                ..self.dtypes
            },
            ..self.clone()
        }
    }

    /// The problem these tensors state. Their shapes are already the roles' views, as the checks
    /// that built them read each dim through those views.
    pub(crate) fn problem(&self) -> ConvProblem {
        let stated = ConvProblem::stated_by(
            &self.operands,
            self.operation,
            self.grouping,
            &self.window,
            &self.dtypes,
        );
        ConvProblem {
            reading: self.reading.or_asked_by(&self.dtypes),
            ..stated
        }
    }

    /// The tensors of `operation`, `[input, rhs]`, `bias` and `out`, as given: a strided operand is
    /// read through its strides, one element at a time along a strided innermost axis.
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
        let ((input, _), (rhs, _)) = (normal(input)?, normal(rhs)?);
        let bias = bias.map(normal).transpose()?;
        let tensors = Self::stated(operation, client, [input, rhs], out, window, dtypes)?;
        match bias {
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
            window: window.to_vec(),
            dtypes,
            reading: MatmulReading::AsStored,
        };
        if let Some(declined) = tensors.problem().window_mismatch() {
            return Err(declined.into());
        }
        if !tensors.is_empty() && tensors.problem().contracts_nothing() {
            return Err(ConvDecline::ContractionEmpty.into());
        }
        Ok(tensors)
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
