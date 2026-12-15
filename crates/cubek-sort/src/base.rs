//! What a caller can ask sort for.

use crate::kernels::{SortStrategy, SortTensors, select};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

/// `input` sorted along `axis` into `values`, and the position along `axis` each value came from
/// into `indices` where given, by the kernel the selector picks.
///
/// NaN sorts after every number ascending and before every number descending, and equal keys keep
/// the lower position first in both directions.
///
/// # Assumptions
///
/// - `axis < input.shape.len()`.
/// - `values` and `indices` have `input`'s shape.
/// - `element` is what `input` and `values` store; the element beside `indices` is what it stores.
///
/// # Errors
///
/// Why no kernel serves this sort here: [`Decline::Unserved`] for a row longer than `2^31`
/// positions, or indices in an element that is no integer or too narrow for the row's last
/// position. A tensor with no value launches nothing and returns `Ok(())`.
pub fn sort(
    client: &Client,
    input: TensorBinding,
    values: TensorBinding,
    indices: Option<(TensorBinding, ElemType)>,
    axis: usize,
    descending: bool,
    element: ElemType,
) -> Result<(), Decline> {
    sort_with_strategy(
        client,
        input,
        values,
        indices,
        axis,
        descending,
        element,
        SortStrategy::Selected,
    )
}

/// [`sort`], by the kernel `strategy` names.
///
/// # Errors
///
/// As [`sort`], and why the kernel `strategy` names cannot run on this device.
#[allow(clippy::too_many_arguments)]
pub fn sort_with_strategy(
    client: &Client,
    input: TensorBinding,
    values: TensorBinding,
    indices: Option<(TensorBinding, ElemType)>,
    axis: usize,
    descending: bool,
    element: ElemType,
    strategy: SortStrategy,
) -> Result<(), Decline> {
    // An empty tensor holds nothing to sort, and a launch of no cubes is refused.
    if input.shape.contains(&0) {
        return Ok(());
    }
    let hw = Hardware::from_client(client);
    let tensors = SortTensors::new(client, input, values, indices, axis, descending, element);
    select(strategy, &hw).launch(&hw, &tensors)
}
