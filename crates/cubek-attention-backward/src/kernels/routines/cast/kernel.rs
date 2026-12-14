use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::G;

/// Every plane of the launch whose cube took the first head of its group casting its keys' and
/// values' gradients out of the sums every cube of the group added into: the other cubes of the
/// group cover the same keys.
///
/// # Operands
///
/// - `key_sum` `[b, kv, s, d]`, `value_sum` `[b, kv, s, dv]`: the `f32` sums, read.
/// - `key_gradient` `[b, kv, s, d]`, `value_gradient` `[b, kv, s, dv]`: written.
/// - `partitioning`: the routine's partitioning of the sums' space.
#[cube(launch_unchecked)]
pub fn cast_key_gradient_kernel(
    key_sum: &TileTensor<'_>,
    value_sum: &TileTensor<'_>,
    key_gradient: &mut TileTensor<'_>,
    value_gradient: &mut TileTensor<'_>,
    partitioning: Partitioning,
) {
    let (key_sum, value_sum) = (key_sum.tile(&partitioning), value_sum.tile(&partitioning));
    let (d_k, d_v) = (
        key_gradient.tile_mut(&partitioning),
        value_gradient.tile_mut(&partitioning),
    );

    for plane in &partitioning {
        if plane.origin(G) == 0 {
            let mut d_k = d_k.at(&plane);
            d_k.copy_cast_from(&key_sum.at(&plane));

            let mut d_v = d_v.at(&plane);
            d_v.copy_cast_from(&value_sum.at(&plane));
        }
    }
}

/// Every plane of the launch casting its queries' gradient out of the sum every cube added into.
///
/// # Operands
///
/// - `sum` `[b, kv, g, q, d]`: the `f32` sum, read.
/// - `query_gradient` `[b, kv, g, q, d]`: written.
/// - `partitioning`: the routine's partitioning of the sum's space.
#[cube(launch_unchecked)]
pub fn cast_query_gradient_kernel(
    sum: &TileTensor<'_>,
    query_gradient: &mut TileTensor<'_>,
    partitioning: Partitioning,
) {
    let (sum, d_q) = (
        sum.tile(&partitioning),
        query_gradient.tile_mut(&partitioning),
    );

    for plane in &partitioning {
        let mut d_q = d_q.at(&plane);
        d_q.copy_cast_from(&sum.at(&plane));
    }
}
