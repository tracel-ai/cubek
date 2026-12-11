use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};

/// Every plane of the launch writing its box of the packed matrix, its scales applied, into the
/// float one, its units taking the box's reads of the words in turns: the decode happens in the
/// copy, a read at a time. `O` is how the float matrix is reached: a buffer.
///
/// # Operand Leaves
///
/// - `packed`: packed block-scaled tile tensor (words under block scales and optional outer scale)
///   bound through `partitioning`.
/// - `out`: destination buffer operand `O::Arg<ER>` served at vector width `VO` over dense rows
///   of the unpacked matrix; must not alias `packed`.
#[cube(launch_unchecked)]
pub fn plane_dequantize_matmul_kernel<ER: Numeric, VO: Size, O: Destination>(
    packed: &TileTensor<'_>,
    out: &mut O::Arg<ER>,
    partitioning: Partitioning,
    #[define(ER)] _element: ElemType,
) {
    let packed = packed.tile(&partitioning);
    let dest = O::serve::<ER, VO>(out, &partitioning);
    let c = dest.tile();

    for plane in &partitioning {
        let mut c = c.at(&plane);
        c.dequantize_from(&packed.at(&plane));
    }
    dest.finish();
}
