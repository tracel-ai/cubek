use super::UnitBlockPagesMicrokernel;
use cubecl::{self as cubecl, cube, prelude::*, std::FastDivmod};

/// A unit for every block each sequence lists, the unit at absolute position `b · listed + j`
/// writing sequence `b`'s `j`-th listed block's page of the view
/// ([`UnitBlockPagesMicrokernel::block_page`]).
///
/// - `blocks`: the blocks each sequence lists, `u32` `[b, listed]`.
/// - `pages`: the pages of the cache each sequence holds, `u32` `[b, pages_per_sequence]`.
/// - `block_pages`: each listed block's page of the view, `u32` `[b, listed]`, written.
/// - `listed`: the blocks each sequence lists.
/// - `blocks_per_page`: the blocks a page of the cache holds.
/// - `page_blocks`: the blocks the view steps from one page of the cache to the next.
/// - `last_page`: the pool's last page.
#[cube(launch)]
pub fn unit_block_pages_attention_kernel(
    blocks: &Tensor<u32>,
    pages: &Tensor<u32>,
    block_pages: &mut Tensor<u32>,
    listed: FastDivmod<u32>,
    blocks_per_page: FastDivmod<u32>,
    page_blocks: u32,
    last_page: u32,
) {
    if ABSOLUTE_POS >= block_pages.len() {
        terminate!();
    }
    let (sequence, slot) = listed.div_mod(ABSOLUTE_POS as u32);
    UnitBlockPagesMicrokernel::block_page(
        blocks,
        pages,
        block_pages,
        sequence as usize,
        slot as usize,
        blocks_per_page,
        page_blocks,
        last_page,
    );
}
