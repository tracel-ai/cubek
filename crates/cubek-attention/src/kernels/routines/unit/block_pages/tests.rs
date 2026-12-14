//! The block-pages microkernel and routine on a device, against the table the host composes.

use super::*;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::std::FastDivmod;
use cubecl::std::tensor::TensorHandle;
use cubecl::{self as cubecl, cube};
use cubek_std::Hardware;
use cubek_std::routine::Routine;
use cubek_std::tensor::PlainTensor;

/// Three sequences of two pages over a pool of four, listing five blocks each of a page of three
/// blocks the view steps four apart: a block past a sequence's pages, and a page past the pool,
/// among them.
const SEQUENCES: usize = 3;
const LISTED: usize = 5;
const BLOCKS_PER_PAGE: u32 = 3;
const PAGE_BLOCKS: u32 = 4;
const LAST_PAGE: u32 = 3;
const BLOCKS: [[u32; LISTED]; SEQUENCES] = [[0, 1, 2, 3, 5], [4, 0, 7, 2, 1], [6, 5, 4, 3, 2]];
const PAGES: [[u32; 2]; SEQUENCES] = [[2, 0], [1, 9], [3, 2]];

/// The table the host composes: each listed block's page, clamped as the microkernel clamps it.
fn host_table() -> Vec<u32> {
    let mut table = Vec::new();
    for (blocks, pages) in BLOCKS.iter().zip(PAGES.iter()) {
        for &block in blocks {
            let column = ((block / BLOCKS_PER_PAGE) as usize).min(pages.len() - 1);
            let page = pages[column].min(LAST_PAGE);
            table.push(page * PAGE_BLOCKS + block % BLOCKS_PER_PAGE);
        }
    }
    table
}

/// The tables on the device: the blocks, the pages, and the table to write, with its handle.
fn device_tables(client: &Client) -> (PlainTensor, PlainTensor, TensorHandle, PlainTensor) {
    let (handle, table) =
        PlainTensor::empty_contiguous(client, [SEQUENCES, LISTED].into(), u32::elem_type_native());
    (
        PlainTensor::from_u32s(client, &[SEQUENCES, LISTED], BLOCKS.as_flattened()),
        PlainTensor::from_u32s(client, &[SEQUENCES, 2], PAGES.as_flattened()),
        handle,
        table,
    )
}

/// What the table behind `handle` holds once written.
fn read(client: &Client, handle: TensorHandle) -> Vec<u32> {
    let bytes = client
        .read_one(handle.handle)
        .expect("the table should read back");
    u32::from_bytes(&bytes).to_vec()
}

/// One cube of one unit an entry, each calling the microkernel alone.
#[cube(launch)]
fn block_page_harness(
    blocks: &Tensor<u32>,
    pages: &Tensor<u32>,
    block_pages: &mut Tensor<u32>,
    #[comptime] listed: usize,
    blocks_per_page: FastDivmod<u32>,
    page_blocks: u32,
    last_page: u32,
) {
    let entry = CUBE_POS_X as usize;
    UnitBlockPagesMicrokernel::block_page(
        blocks,
        pages,
        block_pages,
        entry / listed,
        entry % listed,
        blocks_per_page,
        page_blocks,
        last_page,
    );
}

#[test]
fn a_block_page_is_the_hosts() {
    let client: Client = cubecl::test_device().client();
    let (blocks, pages, handle, table) = device_tables(&client);
    block_page_harness::launch(
        &client,
        CubeCount::Static((SEQUENCES * LISTED) as u32, 1, 1),
        CubeDim::new_single(),
        blocks.binding().clone().into_tensor_arg(),
        pages.binding().clone().into_tensor_arg(),
        table.binding().clone().into_tensor_arg(),
        LISTED,
        BLOCKS_PER_PAGE,
        PAGE_BLOCKS,
        LAST_PAGE,
    );

    assert_eq!(read(&client, handle), host_table());
}

#[test]
fn block_pages_match_the_host_table() {
    let client: Client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let problem = UnitBlockPagesAttentionProblem {
        sequences_count: SEQUENCES,
        listed_count: LISTED,
        blocks_per_page_count: BLOCKS_PER_PAGE as usize,
    };
    let launch = UnitBlockPagesAttentionRoutine::prepare_first_served(&hw, &problem)
        .expect("the routine should prepare on any device");
    let (blocks, pages, handle, table) = device_tables(&client);
    UnitBlockPagesAttentionRoutine::launch(
        &client,
        &problem,
        &launch,
        UnitBlockPagesAttentionArgs {
            blocks: &blocks,
            pages: &pages,
            block_pages: &table,
            page_step_block_count: PAGE_BLOCKS as usize,
            last_page: LAST_PAGE as usize,
        },
    )
    .expect("the device should spawn the grid it was prepared for");

    assert_eq!(read(&client, handle), host_table());
}
