use super::UnitConvertQueryMicrokernel;
use cubecl::prelude::*;
use cubecl::tile::{Dimension, Partitioning};
use cubecl::{self as cubecl};

/// The query's elements, one a unit: the only dimension of the conversion's space.
pub const ELEMENT: Dimension = Dimension(0);

/// A unit for every element of `dst`, each converting the element its walk of `partitioning`
/// reaches ([`UnitConvertQueryMicrokernel::convert`]).
///
/// - `src`: the query as stored, read at each coordinate through its own strides.
/// - `dst`: the query at the element its microkernel serves, contiguous over the shape both share,
///   written.
/// - `elements`: the elements `dst` holds.
#[cube(launch_unchecked)]
pub fn unit_convert_query_attention_kernel<S: Float, D: Float>(
    src: &Tensor<S>,
    dst: &mut Tensor<D>,
    elements: u32,
    partitioning: Partitioning,
    #[define(S, D)] _types: [ElemType; 2],
) {
    for unit in &partitioning {
        // A unit past the last element still takes a step, past `dst`.
        let element = unit.origin(ELEMENT);
        if element < elements as usize {
            UnitConvertQueryMicrokernel::convert::<S, D>(src, dst, element);
        }
    }
}
