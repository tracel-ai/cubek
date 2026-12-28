//! Component test for [`UnitIndexComposeMicrokernel`]: composes logical block indices with a
//! per-sequence page table into physical block-page indices with clamping.

use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::std::FastDivmod;
use cubecl::{self as cubecl, cube};
use cubek_microkernel::map::unit::UnitIndexComposeMicrokernel;
use cubek_std::tensor::PlainTensor;

const SEQUENCES: usize = 3;
const SLOTS: usize = 5;
const BLOCKS_PER_PAGE: u32 = 3;
const PAGE_BLOCKS: u32 = 4;
const LAST_PAGE: u32 = 3;
const BLOCKS: [[u32; SLOTS]; SEQUENCES] = [[0, 1, 2, 3, 5], [4, 0, 7, 2, 1], [6, 5, 4, 3, 2]];
const PAGES: [[u32; 2]; SEQUENCES] = [[2, 0], [1, 9], [3, 2]];

/// One cube of one unit per output entry, calling [`UnitIndexComposeMicrokernel::index_compose`].
///
/// # Operands
///
/// - `blocks` `[sequences, slots]`: logical block indices, read.
/// - `pages` `[sequences, page_columns]`: page table, read.
/// - `out` `[sequences, slots]`: composed physical block-page indices, written.
#[cube(launch)]
fn unit_index_compose_harness(
    blocks: &Tensor<u32>,
    pages: &Tensor<u32>,
    out: &mut Tensor<u32>,
    #[comptime] slot_count: usize,
    blocks_per_page: FastDivmod<u32>,
    page_blocks: u32,
    last_page: u32,
) {
    let entry = CUBE_POS_X as usize;
    UnitIndexComposeMicrokernel::index_compose(
        blocks,
        pages,
        out,
        entry / slot_count,
        entry % slot_count,
        blocks_per_page,
        page_blocks,
        last_page,
    );
}

#[test]
fn unit_index_compose_matches_host_table() {
    let client: Client = cubecl::test_device().client();
    let (handle, out) =
        PlainTensor::empty_contiguous(&client, [SEQUENCES, SLOTS].into(), u32::elem_type_native());
    let blocks = PlainTensor::from_u32s(&client, &[SEQUENCES, SLOTS], BLOCKS.as_flattened());
    let pages = PlainTensor::from_u32s(&client, &[SEQUENCES, 2], PAGES.as_flattened());

    unit_index_compose_harness::launch(
        &client,
        CubeCount::Static((SEQUENCES * SLOTS) as u32, 1, 1),
        CubeDim::new_single(),
        blocks.binding().clone().into_tensor_arg(),
        pages.binding().clone().into_tensor_arg(),
        out.binding().clone().into_tensor_arg(),
        SLOTS,
        BLOCKS_PER_PAGE,
        PAGE_BLOCKS,
        LAST_PAGE,
    );

    let bytes = client
        .read_one(handle.handle)
        .expect("composed table should read back");
    let got = u32::from_bytes(&bytes).to_vec();

    let mut expected = Vec::new();
    for (seq_blocks, seq_pages) in BLOCKS.iter().zip(PAGES.iter()) {
        for &block in seq_blocks {
            let column = ((block / BLOCKS_PER_PAGE) as usize).min(seq_pages.len() - 1);
            let page = seq_pages[column].min(LAST_PAGE);
            expected.push(page * PAGE_BLOCKS + block % BLOCKS_PER_PAGE);
        }
    }
    assert_eq!(got, expected);
}
