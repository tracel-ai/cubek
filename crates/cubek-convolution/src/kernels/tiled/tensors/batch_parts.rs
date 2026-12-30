use super::axes::Axis;
use super::{ConvOperands, ConvTensors};
use crate::components::ConvolutionOperation;
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::TensorBinding;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_reduce::{Reduce, ReduceElements, ReduceOperation, ReduceStrategy, ReduceTensors};

/// Parts a weight gradient is cut into at most.
const MAX_PART_COUNT: usize = 64;

/// The bytes the partial gradients of one weight gradient take at most.
const MAX_PARTIAL_BYTES: usize = 128 * 1024 * 1024;

/// The element the parts are summed in, whatever the operands'.
const PARTIAL_ELEMENT: ElemType = ElemType::Float(FloatKind::F32);

/// What a sum of the parts that `cubek-reduce` refuses to state is declined with.
const PARTS_NOT_SUMMED: Decline = Decline::Unserved {
    why: "the partial weight gradients do not state a sum over the weight gradient",
};

/// A weight gradient whose batch is cut into parts, each contracted into a gradient of its own as
/// a group of one grouped convolution, and the `f32` gradients summed into the whole one.
pub struct BatchParts {
    /// The grouped convolution writing one gradient a part.
    tensors: ConvTensors,
    /// The gradients of the parts, `[parts, co, taps.., ci]`.
    partials: TensorBinding,
    /// The whole gradient, `[1, co, taps.., ci]`.
    weight_grad: TensorBinding,
    /// The whole gradient's element.
    element: ElemType,
}

impl BatchParts {
    /// The parts of `tensors` with `position_count` output positions each, or more. `None` where
    /// that is a single one, where the parts would be summed in less precision than the gradient
    /// holds, or where the tensors are no weight gradient of one group in plain layouts.
    pub fn of(tensors: &ConvTensors, position_count: NonZeroUsize) -> Option<Self> {
        let (operands, problem) = (tensors.operands(), tensors.problem());
        let element = problem.elements.out;
        if problem.operation != ConvolutionOperation::BackwardWeight
            || problem.group_count > 1
            || element.size() > PARTIAL_ELEMENT.size()
        {
            return None;
        }
        let weight_grad = filters_first(operands.out.clone()).ok()?;
        let elements: usize = weight_grad.shape.iter().product();
        let positions: usize = (operands.rhs.shape.iter().rev().skip(1)).product();
        let count = part_count(
            operands.rhs.shape[0],
            positions / position_count,
            elements * PARTIAL_ELEMENT.size(),
        );
        if count == 1 {
            return None;
        }

        let input = grouped_before_channels(operands.input.clone(), count).ok()?;
        let rhs = grouped_first(operands.rhs.clone(), count).ok()?;
        let shape = [&[count], &weight_grad.shape[1..]].concat();
        let partials = TensorHandle::empty(&operands.client, shape, PARTIAL_ELEMENT).binding();
        let grouped = ConvOperands {
            input,
            rhs,
            out: filters_last(partials.clone()).ok()?,
            ..operands.clone()
        };
        Some(Self {
            tensors: tensors.regrouped(count, grouped, PARTIAL_ELEMENT),
            partials,
            weight_grad,
            element,
        })
    }

    /// The grouped convolution writing one gradient a part.
    pub fn tensors(&self) -> &ConvTensors {
        &self.tensors
    }

    /// Sums the parts into the whole gradient.
    ///
    /// # Errors
    ///
    /// Why the reduction declines the sum.
    pub fn sum(self) -> Result<(), Decline> {
        let elements = ReduceElements {
            input: PARTIAL_ELEMENT,
            accumulator: PARTIAL_ELEMENT,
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

/// The most parts, a power of two, that divide `batch`, number `wanted` at most and take no more
/// than [`MAX_PARTIAL_BYTES`] at `part_bytes` each.
fn part_count(batch: usize, wanted: usize, part_bytes: usize) -> usize {
    let held = MAX_PARTIAL_BYTES / part_bytes.max(1);
    let most = MAX_PART_COUNT.min(held).min(wanted).max(1);
    1 << most.ilog2().min(batch.trailing_zeros())
}

/// A `[batch, outs.., channels]` activation as `count` groups `[batch, outs.., group, channels]`.
fn grouped_before_channels(tensor: TensorBinding, count: usize) -> Result<TensorBinding, Decline> {
    Axis::rewrite(tensor, |axes| {
        let [group, batch] = axes[0].cut(count);
        axes[0] = batch;
        axes.insert(axes.len() - 1, group);
    })
}

/// A `[batch, outs.., channels]` activation as `count` groups `[group, batch, outs.., channels]`.
fn grouped_first(tensor: TensorBinding, count: usize) -> Result<TensorBinding, Decline> {
    Axis::rewrite(tensor, |axes| {
        axes.splice(0..1, axes[0].cut(count));
    })
}

/// A `[taps.., co, ci]` view of a gradient as `[1, co, taps.., ci]`.
fn filters_first(tensor: TensorBinding) -> Result<TensorBinding, Decline> {
    Axis::rewrite(tensor, |axes| {
        let taps_and_filters = axes.len() - 1;
        axes[..taps_and_filters].rotate_right(1);
        let span = axes[0].extent * axes[0].stride;
        axes.insert(
            0,
            Axis {
                extent: 1,
                stride: span,
            },
        );
    })
}

/// The `[parts, co, taps.., ci]` gradients as the `[parts, taps.., co, ci]` a grouped weight
/// gradient writes.
fn filters_last(tensor: TensorBinding) -> Result<TensorBinding, Decline> {
    Axis::rewrite(tensor, |axes| {
        let channels_in = axes.len() - 1;
        axes[1..channels_in].rotate_left(1);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: usize = 1024;

    #[test]
    fn a_batch_is_cut_into_the_powers_of_two_that_divide_it() {
        assert_eq!(part_count(16, 64, SMALL), 16);
        assert_eq!(part_count(24, 64, SMALL), 8);
        assert_eq!(part_count(7, 64, SMALL), 1);
    }

    #[test]
    fn parts_are_no_more_than_wanted_nor_than_the_most() {
        assert_eq!(part_count(16, 5, SMALL), 4);
        assert_eq!(part_count(16, 0, SMALL), 1);
        assert_eq!(part_count(256, 256, SMALL), MAX_PART_COUNT);
    }

    #[test]
    fn partial_gradients_keep_within_their_memory() {
        assert_eq!(part_count(64, 64, MAX_PARTIAL_BYTES / 4), 4);
        assert_eq!(part_count(64, 64, MAX_PARTIAL_BYTES + 1), 1);
    }
}
