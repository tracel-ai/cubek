use super::UnitConvertQueryMicrokernel;
use cubecl::prelude::*;
use cubecl::{self as cubecl};

/// A unit for every element of `dst`, the unit at absolute position `i` converting element `i`
/// ([`UnitConvertQueryMicrokernel::convert`]).
///
/// - `src`: the query as stored, read at each coordinate through its own strides.
/// - `dst`: the query at the element its microkernel serves, contiguous over the shape both share,
///   written.
/// - `elements`: the elements `dst` holds.
#[cube(launch_unchecked)]
pub(crate) fn unit_convert_query_attention_kernel<S: Float, D: Float>(
    src: &Tensor<S>,
    dst: &mut Tensor<D>,
    elements: u32,
    #[define(S, D)] _types: [ElemType; 2],
) {
    if ABSOLUTE_POS >= elements as usize {
        terminate!();
    }
    UnitConvertQueryMicrokernel::convert::<S, D>(src, dst, ABSOLUTE_POS);
}
