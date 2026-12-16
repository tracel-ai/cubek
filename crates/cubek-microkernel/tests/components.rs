//! Direct component tests for each of the five elementary microkernel families
//! (`contract`, `map`, `reduce`, `scan`, `scatter`) invoked inside minimal `#[cube]` kernels.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::{Dimension, Levels, Monoid, Partitioning, Semiring, Space, Tile, TileTensor};
use cubek_microkernel::contract::{
    plane_shuffle_contract_microkernel, unit_registers_contract_microkernel,
};
use cubek_microkernel::map::{cube_map_microkernel, unit_map_microkernel};
use cubek_microkernel::reduce::{
    cube_online_softmax_product_microkernel, cube_reduce_microkernel, unit_reduce_microkernel,
};
use cubek_microkernel::scan::{cube_scan_microkernel, unit_scan_microkernel};
use cubek_microkernel::scatter::unit_scatter_microkernel;
use cubek_std::Hardware;
use cubek_std::expr::{ExprTree, ReductionAlgebra};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::tensor::PlainTensor;

const M: Dimension = Dimension(0);
const K: Dimension = Dimension(1);
const N: Dimension = Dimension(2);
const F32: ElemType = ElemType::Float(FloatKind::F32);

fn upload_f32(client: &Client, shape: &[usize], data: &[f32]) -> PlainTensor {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let handle = client.create_from_slice(&bytes);
    let strides = cubecl::zspace::striding::row_major_contiguous_strides(shape);
    let meta = cubecl::zspace::metadata::Metadata::new(shape.to_vec(), strides);
    PlainTensor::from_handle(cubecl::std::tensor::TensorHandle::from_metadata(
        handle, meta, F32,
    ))
}

fn download_f32(client: &Client, handle: &cubecl::std::tensor::TensorHandle) -> Vec<f32> {
    let bytes = client
        .read_one(handle.handle.clone())
        .expect("GPU read_one succeeds");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label} mismatch at {i}: actual={a}, expected={e}"
        );
    }
}

fn single_cube_grid(hw: &Hardware, dims: &[(Dimension, usize)], plane_width: u32) -> (Space, Partitioning, Grid) {
    let space = Space::new(dims);
    let levels = Levels::leaf(dims).cubes(&[dims[0].0]).build();
    let part = Partitioning::new(space.clone(), levels);
    let grid = Grid::new(
        hw,
        &part,
        CubeResources {
            plane_width,
            shared_memory: 0,
        },
    )
    .expect("valid single-cube grid");
    (space, part, grid)
}

#[cube(launch_unchecked)]
fn contract_component_kernel(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: &Partitioning,
    #[comptime] use_plane_shuffle: bool,
) {
    for region in partitioning {
        let lhs_tile = lhs.tile(partitioning).at(&region);
        let rhs_tile = rhs.tile(partitioning).at(&region);
        let mut out_tile = out.tile_mut(partitioning).at(&region);
        if comptime!(use_plane_shuffle) {
            plane_shuffle_contract_microkernel(
                &lhs_tile,
                &rhs_tile,
                &mut out_tile,
                Semiring::SumProd,
                comptime!(vec![K]),
            );
        } else {
            unit_registers_contract_microkernel(
                &lhs_tile,
                &rhs_tile,
                &mut out_tile,
                Semiring::SumProd,
                comptime!(vec![K]),
                false,
            );
        }
    }
}

#[cube(launch_unchecked)]
fn map_component_kernel(
    input: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    scalars: &Sequence<f32>,
    partitioning: &Partitioning,
    #[comptime] expr: ExprTree,
    #[comptime] use_cube: bool,
) {
    for region in partitioning {
        let mut inputs = Sequence::<Tile>::new();
        inputs.push(input.tile(partitioning).at(&region));
        let mut out_tile = out.tile_mut(partitioning).at(&region);
        let tree = comptime!(expr.clone());
        if comptime!(use_cube) {
            cube_map_microkernel(&region, &inputs, scalars, &mut out_tile, tree);
        } else {
            unit_map_microkernel(&region, &inputs, scalars, &mut out_tile, tree);
        }
    }
}

#[cube(launch_unchecked)]
fn reduce_component_kernel(
    input: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: &Partitioning,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] use_cube: bool,
) {
    for region in partitioning {
        let in_tile = input.tile(partitioning).at(&region);
        let mut out_tile = out.tile_mut(partitioning).at(&region);
        if comptime!(use_cube) {
            cube_reduce_microkernel(&in_tile, &mut out_tile, algebra, comptime!(vec![K]));
        } else {
            unit_reduce_microkernel(&in_tile, &mut out_tile, algebra, comptime!(vec![K]));
        }
    }
}

#[cube(launch_unchecked)]
fn coupled_softmax_component_kernel(
    scores: &TileTensor<'_>,
    values: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: &Partitioning,
) {
    for region in partitioning {
        let scores_tile = scores.tile(partitioning).at(&region);
        let values_tile = values.tile(partitioning).at(&region);
        let mut out_tile = out.tile_mut(partitioning).at(&region);
        cube_online_softmax_product_microkernel(
            &scores_tile,
            &values_tile,
            &mut out_tile,
            comptime!(vec![K]),
        );
    }
}

#[cube(launch_unchecked)]
fn scan_component_kernel(
    input: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: &Partitioning,
    #[comptime] inclusive: bool,
    #[comptime] use_cube: bool,
) {
    for region in partitioning {
        let in_tile = input.tile(partitioning).at(&region);
        let mut out_tile = out.tile_mut(partitioning).at(&region);
        if comptime!(use_cube) {
            cube_scan_microkernel(&in_tile, &mut out_tile, K, Monoid::Sum, inclusive);
        } else {
            unit_scan_microkernel(&in_tile, &mut out_tile, K, Monoid::Sum, inclusive);
        }
    }
}

#[cube(launch_unchecked)]
fn scatter_component_kernel(
    input: &TileTensor<'_>,
    indices: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: &Partitioning,
) {
    for region in partitioning {
        let in_tile = input.tile(partitioning).at(&region);
        let idx_tile = indices.tile(partitioning).at(&region);
        let mut out_tile = out.tile_mut(partitioning).at(&region);
        unit_scatter_microkernel(&in_tile, &idx_tile, &mut out_tile, Monoid::Sum);
    }
}

#[test]
fn contract_microkernels_match_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let plane_w = hw.plane_size().unwrap_or(1);
    let (m, k, n) = (5usize, 7usize, 6usize);
    let lhs_data: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let rhs_data: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.05 - 0.5).collect();
    let mut expected = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                expected[i * n + j] += lhs_data[i * k + p] * rhs_data[p * n + j];
            }
        }
    }

    let lhs = upload_f32(&client, &[m, k], &lhs_data);
    let rhs = upload_f32(&client, &[k, n], &rhs_data);

    for (use_plane_shuffle, width, label) in [
        (false, 1u32, "unit_registers_contract"),
        (true, plane_w, "plane_shuffle_contract"),
    ] {
        let (space, part, grid) = single_cube_grid(&hw, &[(M, m), (K, k), (N, n)], width);
        let launcher = grid.launcher(&client, || (part.clone(), space.clone())).unwrap();
        let (handle, out) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F32);
        let lhs_arg = launcher.arg(lhs.binding().clone(), F32).dimensions(&[M, K]).vectorize(1).build().unwrap();
        let rhs_arg = launcher.arg(rhs.binding().clone(), F32).dimensions(&[K, N]).vectorize(1).build().unwrap();
        let out_arg = launcher.arg(out.binding().clone(), F32).dimensions(&[M, N]).vectorize(1).build().unwrap();
        unsafe {
            contract_component_kernel::launch_unchecked(
                &client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                lhs_arg.arg(),
                rhs_arg.arg(),
                out_arg.arg(),
                launcher.partitioning_arg(),
                use_plane_shuffle,
            );
        }
        assert_close(&download_f32(&client, &handle), &expected, 1e-4, label);
    }
}

#[test]
fn map_microkernels_match_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let plane_w = hw.plane_size().unwrap_or(1);
    let (m, k) = (5usize, 9usize);
    let data: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.25 - 3.0).collect();
    let scale = 2.5f32;
    let expected: Vec<f32> = data.iter().map(|&v| v * v * scale).collect();

    let mut b = ExprTree::builder();
    let x = b.input(0);
    let sq = b.mul(x, x);
    let s = b.scalar(0);
    let scaled = b.mul(sq, s);
    let expr = b.finish(scaled);

    let input = upload_f32(&client, &[m, k], &data);

    for (use_cube, width, label) in [(false, 1u32, "unit_map"), (true, plane_w, "cube_map")] {
        let (space, part, grid) = single_cube_grid(&hw, &[(M, m), (K, k)], width);
        let launcher = grid.launcher(&client, || (part.clone(), space.clone())).unwrap();
        let (handle, out) = PlainTensor::empty_contiguous(&client, vec![m, k].into(), F32);
        let in_arg = launcher.arg(input.binding().clone(), F32).dimensions(&[M, K]).vectorize(1).build().unwrap();
        let out_arg = launcher.arg(out.binding().clone(), F32).dimensions(&[M, K]).vectorize(1).build().unwrap();
        let mut scalars = SequenceArg::new();
        scalars.push(scale);
        unsafe {
            map_component_kernel::launch_unchecked(
                &client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                in_arg.arg(),
                out_arg.arg(),
                scalars,
                launcher.partitioning_arg(),
                expr.clone(),
                use_cube,
            );
        }
        assert_close(&download_f32(&client, &handle), &expected, 1e-4, label);
    }
}

#[test]
fn reduce_and_coupled_softmax_microkernels_match_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let plane_w = hw.plane_size().unwrap_or(1);
    let (m, k, n) = (4usize, 7usize, 3usize);
    let data: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.15 - 1.2).collect();
    let expected_sum: Vec<f32> = (0..m)
        .map(|row| data[row * k..(row + 1) * k].iter().copied().sum())
        .collect();

    let input = upload_f32(&client, &[m, k], &data);

    for (use_cube, width, label) in [
        (false, 1u32, "unit_reduce"),
        (true, plane_w, "cube_reduce"),
    ] {
        let (space, part, grid) = single_cube_grid(&hw, &[(M, m), (K, k)], width);
        let launcher = grid.launcher(&client, || (part.clone(), space.clone())).unwrap();
        let (handle, out) = PlainTensor::empty_contiguous(&client, vec![m].into(), F32);
        let in_arg = launcher.arg(input.binding().clone(), F32).dimensions(&[M, K]).vectorize(1).build().unwrap();
        let out_arg = launcher.arg(out.binding().clone(), F32).dimensions(&[M]).vectorize(1).build().unwrap();
        unsafe {
            reduce_component_kernel::launch_unchecked(
                &client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                in_arg.arg(),
                out_arg.arg(),
                launcher.partitioning_arg(),
                ReductionAlgebra::from(Monoid::Sum),
                use_cube,
            );
        }
        assert_close(&download_f32(&client, &handle), &expected_sum, 1e-4, label);
    }

    let values_data: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.2 - 0.5).collect();
    let mut expected_attn = vec![0.0f32; m * n];
    for i in 0..m {
        let row = &data[i * k..(i + 1) * k];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = row.iter().map(|&v| (v - max_v).exp()).collect();
        let denom: f32 = weights.iter().copied().sum();
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += (weights[p] / denom) * values_data[p * n + j];
            }
            expected_attn[i * n + j] = acc;
        }
    }

    let (space, part, grid) = single_cube_grid(&hw, &[(M, m), (K, k), (N, n)], plane_w);
    let launcher = grid.launcher(&client, || (part.clone(), space.clone())).unwrap();
    let values = upload_f32(&client, &[k, n], &values_data);
    let (handle, out) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F32);
    let s_arg = launcher.arg(input.binding().clone(), F32).dimensions(&[M, K]).vectorize(1).build().unwrap();
    let v_arg = launcher.arg(values.binding().clone(), F32).dimensions(&[K, N]).vectorize(1).build().unwrap();
    let o_arg = launcher.arg(out.binding().clone(), F32).dimensions(&[M, N]).vectorize(1).build().unwrap();
    unsafe {
        coupled_softmax_component_kernel::launch_unchecked(
            &client,
            grid.launch.cube_count.clone(),
            grid.launch.cube_dim,
            s_arg.arg(),
            v_arg.arg(),
            o_arg.arg(),
            launcher.partitioning_arg(),
        );
    }
    assert_close(
        &download_f32(&client, &handle),
        &expected_attn,
        1e-4,
        "cube_online_softmax_product",
    );
}

#[test]
fn scan_microkernels_match_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let plane_w = hw.plane_size().unwrap_or(1);
    let (m, k) = (4usize, 9usize);
    let data: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.1 - 0.5).collect();
    let mut expected_inc = vec![0.0f32; m * k];
    let mut expected_exc = vec![0.0f32; m * k];
    for row in 0..m {
        let mut acc = 0.0f32;
        for col in 0..k {
            expected_exc[row * k + col] = acc;
            acc += data[row * k + col];
            expected_inc[row * k + col] = acc;
        }
    }

    let input = upload_f32(&client, &[m, k], &data);

    for (use_cube, inclusive, width, expected, label) in [
        (false, true, 1u32, &expected_inc, "unit_scan_inclusive"),
        (true, false, plane_w, &expected_exc, "cube_scan_exclusive"),
    ] {
        let (space, part, grid) = single_cube_grid(&hw, &[(M, m), (K, k)], width);
        let launcher = grid.launcher(&client, || (part.clone(), space.clone())).unwrap();
        let (handle, out) = PlainTensor::empty_contiguous(&client, vec![m, k].into(), F32);
        let in_arg = launcher.arg(input.binding().clone(), F32).dimensions(&[M, K]).vectorize(1).build().unwrap();
        let out_arg = launcher.arg(out.binding().clone(), F32).dimensions(&[M, K]).vectorize(1).build().unwrap();
        unsafe {
            scan_component_kernel::launch_unchecked(
                &client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                in_arg.arg(),
                out_arg.arg(),
                launcher.partitioning_arg(),
                inclusive,
                use_cube,
            );
        }
        assert_close(&download_f32(&client, &handle), expected, 1e-4, label);
    }
}

#[test]
fn scatter_microkernel_matches_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let src_len = 8usize;
    let dst_len = 5usize;
    let src_data = vec![1.0f32, 2.5, -0.5, 4.0, 1.5, 3.0, -2.0, 0.25];
    let idx_data = vec![2.0f32, 0.0, 2.0, 4.0, 1.0, 0.0, 4.0, 2.0];
    let mut expected = vec![0.0f32; dst_len];
    for (&v, &idx) in src_data.iter().zip(&idx_data) {
        expected[idx as usize] += v;
    }

    let (space, part, grid) = single_cube_grid(&hw, &[(M, src_len), (N, dst_len)], 1);
    let launcher = grid.launcher(&client, || (part.clone(), space.clone())).unwrap();
    let src = upload_f32(&client, &[src_len], &src_data);
    let idx = upload_f32(&client, &[src_len], &idx_data);
    let (handle, out) = PlainTensor::empty_contiguous(&client, vec![dst_len].into(), F32);
    let src_arg = launcher.arg(src.binding().clone(), F32).dimensions(&[M]).vectorize(1).build().unwrap();
    let idx_arg = launcher.arg(idx.binding().clone(), F32).dimensions(&[M]).vectorize(1).build().unwrap();
    let out_arg = launcher.arg(out.binding().clone(), F32).dimensions(&[N]).vectorize(1).build().unwrap();
    unsafe {
        scatter_component_kernel::launch_unchecked(
            &client,
            grid.launch.cube_count.clone(),
            grid.launch.cube_dim,
            src_arg.arg(),
            idx_arg.arg(),
            out_arg.arg(),
            launcher.partitioning_arg(),
        );
    }
    assert_close(
        &download_f32(&client, &handle),
        &expected,
        1e-5,
        "unit_scatter",
    );
}
