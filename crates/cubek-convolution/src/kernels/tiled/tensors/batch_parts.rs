use super::{ConvOperands, ConvTensors};
use crate::components::ConvolutionOperation;
use crate::kernels::tiled::ConvGrouping;
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::TensorBinding;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, Strides};
use cubek_reduce::{Reduce, ReduceElements, ReduceOperation, ReduceStrategy, ReduceTensors};

/// The bytes the partial gradients of one weight gradient take at most.
const MAX_PARTIAL_BYTES: usize = 128 * 1024 * 1024;

/// The element the parts are summed in, whatever the operands'.
const PARTIAL: ElemType = ElemType::Float(FloatKind::F32);

/// What a sum of the parts that `cubek-reduce` refuses to state is declined with.
const PARTS_NOT_SUMMED: Decline = Decline::Unserved {
    why: "the partial weight gradients do not state a sum over the weight gradient",
};

/// A weight gradient whose batch is cut into parts, each contracted into a gradient of its own as
/// a group of one grouped convolution, and the `f32` gradients summed into the whole one.
pub struct BatchParts {
    /// The grouped convolution writing one gradient a part.
    pub tensors: ConvTensors,
    /// The gradients of the parts, `[parts, co, taps.., ci]`.
    partials: TensorBinding,
    /// The whole gradient, `[1, co, taps.., ci]`.
    weight_grad: TensorBinding,
    /// The whole gradient's element.
    element: ElemType,
}

impl BatchParts {
    /// The parts of `tensors` with `rows` output positions each, or more: as many as the batch
    /// divides into, up to `most`. `None` where that is a single one, where the parts would be summed in less
    /// precision than the gradient holds, or where the tensors are no weight gradient of one group.
    pub fn of(tensors: &ConvTensors, rows: NonZeroUsize, most: NonZeroUsize) -> Option<Self> {
        let operands = tensors.operands();
        if tensors.operation() != (ConvolutionOperation::BackwardWeight, ConvGrouping::Whole)
            || tensors.output_element().size() > PARTIAL.size()
            || operands.input.tiling.is_tiled()
            || operands.rhs.tiling.is_tiled()
        {
            return None;
        }
        let weight_grad = filters_first(operands.out.clone());
        let elements: usize = weight_grad.shape.iter().product();
        let positions: usize = (operands.rhs.shape.iter().rev().skip(1)).product();
        let held = MAX_PARTIAL_BYTES / (elements * PARTIAL.size()).max(1);
        let most = most.get().min(held).min(positions / rows).max(1);
        let batch = operands.rhs.shape[0];
        let count = 1 << most.ilog2().min(batch.trailing_zeros());
        if count == 1 {
            return None;
        }

        let shape = [&[count], &weight_grad.shape[1..]].concat();
        let partials = TensorHandle::empty(&operands.client, shape, PARTIAL).binding();
        let grouped = ConvOperands {
            input: grouped_before_channels(operands.input.clone(), count),
            rhs: grouped_first(operands.rhs.clone(), count),
            out: filters_last(partials.clone()),
            ..operands.clone()
        };
        Some(Self {
            tensors: tensors.regrouped(count, grouped, PARTIAL),
            partials,
            weight_grad,
            element: tensors.output_element(),
        })
    }

    /// Sums the parts into the whole gradient.
    ///
    /// # Errors
    ///
    /// Why the reduction declines the sum.
    pub fn sum(self) -> Result<(), Decline> {
        let elements = ReduceElements {
            input: PARTIAL,
            accumulator: PARTIAL,
            out: self.element,
        };
        let client = self.tensors.client();
        let (partials, whole) = (self.partials, self.weight_grad);
        ReduceTensors::new(client, partials, whole, 0, ReduceOperation::Sum, elements)
            .and_then(|sum| Reduce::new(ReduceStrategy::Heuristic).launch(sum))
            .map_err(|error| match error {
                cubek_reduce::ReduceError::Declined(why) => why,
                _ => PARTS_NOT_SUMMED,
            })
    }
}

/// `tensor` with its axes, as `(extent, stride)`, rewritten by `rewrite`.
fn rewritten(
    mut tensor: TensorBinding,
    rewrite: impl FnOnce(&mut Vec<(usize, usize)>),
) -> TensorBinding {
    let mut axes: Vec<_> = (tensor.shape.iter().copied())
        .zip(tensor.strides.iter().copied())
        .collect();
    rewrite(&mut axes);
    let (shape, strides): (Vec<_>, Vec<_>) = axes.into_iter().unzip();
    tensor.shape = Shape::from(shape);
    tensor.strides = Strides::new(&strides);
    tensor
}

/// The batch axis `batch` cut into `count` groups: the group's axis, and the batch of one.
fn cut((batch, stride): (usize, usize), count: usize) -> [(usize, usize); 2] {
    let held = batch / count;
    [(count, stride * held), (held, stride)]
}

/// A `[batch, outs.., channels]` activation as `count` groups `[batch, outs.., group, channels]`.
fn grouped_before_channels(tensor: TensorBinding, count: usize) -> TensorBinding {
    rewritten(tensor, |axes| {
        let [group, batch] = cut(axes[0], count);
        axes[0] = batch;
        axes.insert(axes.len() - 1, group);
    })
}

/// A `[batch, outs.., channels]` activation as `count` groups `[group, batch, outs.., channels]`.
fn grouped_first(tensor: TensorBinding, count: usize) -> TensorBinding {
    rewritten(tensor, |axes| {
        axes.splice(0..1, cut(axes[0], count));
    })
}

/// A `[taps.., ci, co]` view of a gradient as `[1, co, taps.., ci]`.
fn filters_first(tensor: TensorBinding) -> TensorBinding {
    rewritten(tensor, |axes| {
        axes.rotate_right(1);
        let span = axes[0].0 * axes[0].1;
        axes.insert(0, (1, span));
    })
}

/// The `[parts, co, taps.., ci]` gradients as the `[parts, taps.., ci, co]` a grouped weight
/// gradient writes.
fn filters_last(tensor: TensorBinding) -> TensorBinding {
    rewritten(tensor, |axes| axes[1..].rotate_left(1))
}
