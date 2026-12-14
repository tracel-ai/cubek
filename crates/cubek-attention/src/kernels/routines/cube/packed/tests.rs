//! The compact grid's route on a device: each cube of a launch over strided query ends, routed
//! to its sequence and tile.

use super::PackedTileRoute;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::*;
use cubecl::zspace::{Shape, Strides, shape};
use cubek_test_utils::TestInput;

#[cube(launch)]
fn route_packed_tile_harness(
    ends: &Tensor<u32>,
    out_seq: &mut Tensor<u32>,
    out_q_block: &mut Tensor<u32>,
    out_valid: &mut Tensor<u32>,
    queries: u32,
    max_q_blocks: u32,
    #[comptime] q_block_size: usize,
    #[comptime] last_first: bool,
) {
    let route = PackedTileRoute::route(ends, queries, max_q_blocks, q_block_size, last_first);
    let idx = CUBE_POS_X as usize;
    out_seq[idx] = route.sequence as u32;
    out_q_block[idx] = route.q_block as u32;
    out_valid[idx] = u32::cast_from(route.valid);
}

struct RouteCase<'a> {
    strided_data: &'a [u32],
    num_sequences: usize,
    stride: usize,
    queries: u32,
    max_q_blocks: u32,
    q_block_size: usize,
    tiles: usize,
    last_first: bool,
}

fn run_route_harness(case: RouteCase<'_>) -> Vec<(u32, u32, u32)> {
    let client = cubecl::test_device().client();
    let u32_dtype = ElemType::UInt(UIntKind::U32);
    let ends_buf = client.create_from_slice(u32::as_bytes(case.strided_data));
    let out_seq = TestInput::builder(client.clone(), shape![case.tiles])
        .dtype(u32_dtype)
        .zeros()
        .generate_without_host_data();
    let out_q_block = TestInput::builder(client.clone(), shape![case.tiles])
        .dtype(u32_dtype)
        .zeros()
        .generate_without_host_data();
    let out_valid = TestInput::builder(client.clone(), shape![case.tiles])
        .dtype(u32_dtype)
        .zeros()
        .generate_without_host_data();
    // SAFETY: caller provides `strided_data` covering `num_sequences` entries at `stride`.
    let ends_arg = unsafe {
        TensorArg::from_raw_parts(
            ends_buf,
            Strides::from([case.stride]),
            Shape::from([case.num_sequences]),
        )
    };
    route_packed_tile_harness::launch(
        &client,
        CubeCount::Static(case.tiles as u32, 1, 1),
        CubeDim::new_single(),
        ends_arg,
        out_seq.clone().binding().into_tensor_arg(),
        out_q_block.clone().binding().into_tensor_arg(),
        out_valid.clone().binding().into_tensor_arg(),
        case.queries,
        case.max_q_blocks,
        case.q_block_size,
        case.last_first,
    );
    let got_seq = u32::from_bytes(&client.read_one(out_seq.handle).expect("read seq")).to_vec();
    let got_qb =
        u32::from_bytes(&client.read_one(out_q_block.handle).expect("read q_block")).to_vec();
    let got_valid =
        u32::from_bytes(&client.read_one(out_valid.handle).expect("read valid")).to_vec();
    (0..case.tiles)
        .map(|i| (got_seq[i], got_qb[i], got_valid[i]))
        .collect()
}

#[test]
fn route_maps_strided_ends_in_order() {
    let strided: Vec<u32> = vec![0, 999, 5, 999, 5, 999, 6, 999, 20, 999, 20, 999];
    let got = run_route_harness(RouteCase {
        strided_data: &strided,
        num_sequences: 6,
        stride: 2,
        queries: 13,
        max_q_blocks: 2,
        q_block_size: 4,
        tiles: 7,
        last_first: false,
    });
    assert_eq!(
        got,
        vec![
            (1, 0, 1),
            (1, 1, 1),
            (3, 0, 1),
            (4, 0, 1),
            (4, 1, 1),
            (0, 0, 0),
            (0, 0, 0),
        ]
    );
}

#[test]
fn route_maps_strided_ends_last_first() {
    let strided: Vec<u32> = vec![0, 999, 5, 999, 5, 999, 6, 999, 20, 999, 20, 999];
    let got = run_route_harness(RouteCase {
        strided_data: &strided,
        num_sequences: 6,
        stride: 2,
        queries: 13,
        max_q_blocks: 2,
        q_block_size: 4,
        tiles: 7,
        last_first: true,
    });
    assert_eq!(
        got,
        vec![
            (1, 1, 1),
            (1, 0, 1),
            (3, 0, 1),
            (4, 1, 1),
            (4, 0, 1),
            (0, 0, 0),
            (0, 0, 0),
        ]
    );
}

#[test]
fn route_returns_invalid_when_queries_is_zero() {
    let ends = [0u32, 4, 8];
    let got = run_route_harness(RouteCase {
        strided_data: &ends,
        num_sequences: 3,
        stride: 1,
        queries: 0,
        max_q_blocks: 1,
        q_block_size: 4,
        tiles: 2,
        last_first: false,
    });
    assert_eq!(got, vec![(0, 0, 0), (0, 0, 0)]);
}

#[test]
fn route_does_not_overflow_u32_near_u32_max() {
    let ends = [u32::MAX];
    let got = run_route_harness(RouteCase {
        strided_data: &ends,
        num_sequences: 1,
        stride: 1,
        queries: u32::MAX,
        max_q_blocks: 2,
        q_block_size: 32,
        tiles: 3,
        last_first: false,
    });
    assert_eq!(got, vec![(0, 0, 1), (0, 1, 1), (0, 0, 0)]);
}
