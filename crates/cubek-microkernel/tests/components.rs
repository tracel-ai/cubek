//! Direct component tests for each of the five elementary microkernel families
//! (`contract`, `map`, `reduce`, `scan`, `scatter`) invoked inside minimal `#[cube]` kernels.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{
    Dimension, Levels, Monoid, Partitioning, Scratch, Semiring, Space, StageStorage, Tile,
    TileTensor,
};
use cubek_microkernel::contract::{
    CubeStagedContractMicrokernel, PlaneShuffleContractMicrokernel,
    plane_shuffle_contract_microkernel, unit_registers_contract_microkernel,
};
use cubek_microkernel::map::{cube_map_microkernel, unit_map_microkernel};
use cubek_microkernel::reduce::{
    CubeFlashAttentionMicrokernel, cube_online_softmax_product_microkernel, cube_reduce_microkernel,
    unit_reduce_microkernel,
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

#[cube(launch_unchecked)]
fn cube_staged_contract_component_kernel(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: &Partitioning,
    #[comptime] config: CubeStagedContractMicrokernel,
) {
    let mk = CubeStagedContractMicrokernel::from_comptime(config);
    for cube in partitioning {
        let lhs_tile = lhs.tile(partitioning).at(&cube);
        let rhs_tile = rhs.tile(partitioning).at(&cube);
        let mut out_tile = out.tile_mut(partitioning).at(&cube);
        mk.contract(&cube, &lhs_tile, &rhs_tile, &mut out_tile);
    }
}

#[cube(launch_unchecked)]
fn plane_shuffle_walked_component_kernel(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: &Partitioning,
    #[comptime] multi_plane: bool,
) {
    let mk = PlaneShuffleContractMicrokernel::from_comptime(Semiring::SumProd, comptime!(vec![K]));
    for region in partitioning {
        let lhs_tile = lhs.tile(partitioning).at(&region);
        let rhs_tile = rhs.tile(partitioning).at(&region);
        let mut out_tile = out.tile_mut(partitioning).at(&region);
        mk.contract_walked(&region, &lhs_tile, &rhs_tile, &mut out_tile, multi_plane);
    }
}

#[cube(launch_unchecked)]
fn flash_attention_component_kernel(
    q: &TileTensor<'_>,
    k: &TileTensor<'_>,
    v: &TileTensor<'_>,
    scalars: &Sequence<f32>,
    out: &mut TileTensor<'_>,
    lse: &mut TileTensor<'_>,
    partitioning: &Partitioning,
    #[comptime] config: CubeFlashAttentionMicrokernel,
) {
    let mk = CubeFlashAttentionMicrokernel::from_comptime(config);
    for cube in partitioning {
        let q_tile = q.tile(partitioning).at(&cube);
        let k_tile = k.tile(partitioning).at(&cube);
        let v_tile = v.tile(partitioning).at(&cube);
        let mut out_tile = out.tile_mut(partitioning).at(&cube);
        let mut lse_tile = lse.tile_mut(partitioning).at(&cube);
        mk.flash_attention(
            &cube,
            &q_tile,
            &k_tile,
            &v_tile,
            scalars,
            &mut out_tile,
            &mut lse_tile,
        );
    }
}

#[test]
fn cooperative_cube_reduce_all_algebras_match_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let Ok(plane_w) = hw.plane_size() else {
        return;
    };
    for (rows, cols, vec_w) in [(1usize, 256usize, 4usize), (8usize, 256usize, 4usize)] {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 37) as f32) * 0.13 - 2.1)
            .collect();
        let input = upload_f32(&client, &[rows, cols], &data);
        let space = Space::new(&[(M, rows), (K, cols)]);
        let levels = Levels::leaf(&[(M, rows), (K, cols)])
            .planes(&[(M, 1)])
            .cubes(&[M])
            .build();
        let part = Partitioning::new(space.clone(), levels);
        // Use 4 planes per cube (128 units) by overriding cube_dim to test multi-plane cooperative merge.
        let grid = Grid::new(
            &hw,
            &part,
            CubeResources {
                plane_width: plane_w,
                shared_memory: 512,
            },
        )
        .expect("valid grid");

        let cases: Vec<(ReductionAlgebra, Vec<f32>, &str)> = vec![
            (
                ReductionAlgebra::Scalar(Monoid::Sum),
                (0..rows)
                    .map(|r| data[r * cols..(r + 1) * cols].iter().copied().sum())
                    .collect(),
                "coop_sum",
            ),
            (
                ReductionAlgebra::SumOfSquares,
                (0..rows)
                    .map(|r| {
                        data[r * cols..(r + 1) * cols]
                            .iter()
                            .map(|&x| x * x)
                            .sum()
                    })
                    .collect(),
                "coop_sum_sq",
            ),
            (
                ReductionAlgebra::MaxAbs,
                (0..rows)
                    .map(|r| {
                        data[r * cols..(r + 1) * cols]
                            .iter()
                            .map(|&x| x.abs())
                            .fold(0.0f32, f32::max)
                    })
                    .collect(),
                "coop_max_abs",
            ),
            (
                ReductionAlgebra::OnlineSoftmax,
                (0..rows)
                    .map(|r| {
                        let row = &data[r * cols..(r + 1) * cols];
                        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        mx + row.iter().map(|&x| (x - mx).exp()).sum::<f32>().ln()
                    })
                    .collect(),
                "coop_lse",
            ),
            (
                ReductionAlgebra::Welford,
                (0..rows)
                    .map(|r| {
                        let row = &data[r * cols..(r + 1) * cols];
                        let mean = row.iter().copied().sum::<f32>() / (cols as f32);
                        row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / (cols as f32)
                    })
                    .collect(),
                "coop_welford",
            ),
        ];

        for (algebra, expected, label) in cases {
            let launcher = grid
                .launcher(&client, || (part.clone(), space.clone()))
                .unwrap();
            let (handle, out) = PlainTensor::empty_contiguous(&client, vec![rows].into(), F32);
            let in_arg = launcher
                .arg(input.binding().clone(), F32)
                .dimensions(&[M, K])
                .vectorize(vec_w)
                .build()
                .unwrap();
            let out_arg = launcher
                .arg(out.binding().clone(), F32)
                .dimensions(&[M])
                .vectorize(1)
                .build()
                .unwrap();
            unsafe {
                reduce_component_kernel::launch_unchecked(
                    &client,
                    grid.launch.cube_count.clone(),
                    CubeDim::new_2d(plane_w, 4),
                    in_arg.arg(),
                    out_arg.arg(),
                    launcher.partitioning_arg(),
                    algebra,
                    true,
                );
            }
            assert_close(&download_f32(&client, &handle), &expected, 1e-3, label);
        }
    }
}

#[test]
fn plane_shuffle_walked_gemv_matches_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let Ok(plane_w) = hw.plane_size() else {
        return;
    };
    let (m, k, n) = (3usize, 73usize, 19usize);
    let lhs_data: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32) * 0.1 - 0.9).collect();
    let rhs_data: Vec<f32> = (0..k * n).map(|i| ((i % 23) as f32) * 0.08 - 0.8).collect();
    let mut expected = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                expected[i * n + j] += lhs_data[i * k + p] * rhs_data[p * n + j];
            }
        }
    }

    let gn = 4usize.min(plane_w as usize);
    let uk = (plane_w as usize) / gn;
    let space = Space::new(&[(M, m), (K, k), (N, n)]);
    let levels = Levels::leaf(&[(M, 1), (N, 1), (K, 1)])
        .units(&[(N, gn), (M, 1), (K, uk)])
        .interleaved(K)
        .walk_every(&[K])
        .cubes(&[M, N])
        .build();
    let part = Partitioning::new(space.clone(), levels);
    let grid = Grid::new(
        &hw,
        &part,
        CubeResources {
            plane_width: plane_w,
            shared_memory: 0,
        },
    )
    .expect("valid GEMV grid");

    let lhs = upload_f32(&client, &[m, k], &lhs_data);
    let rhs = upload_f32(&client, &[k, n], &rhs_data);
    let (handle, out) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F32);
    let launcher = grid
        .launcher(&client, || (part.clone(), space.clone()))
        .unwrap();
    let lhs_arg = launcher
        .arg(lhs.binding().clone(), F32)
        .dimensions(&[M, K])
        .vectorize(1)
        .build()
        .unwrap();
    let rhs_arg = launcher
        .arg(rhs.binding().clone(), F32)
        .dimensions(&[K, N])
        .vectorize(1)
        .build()
        .unwrap();
    let out_arg = launcher
        .arg(out.binding().clone(), F32)
        .dimensions(&[M, N])
        .vectorize(1)
        .build()
        .unwrap();
    unsafe {
        plane_shuffle_walked_component_kernel::launch_unchecked(
            &client,
            grid.launch.cube_count.clone(),
            grid.launch.cube_dim,
            lhs_arg.arg(),
            rhs_arg.arg(),
            out_arg.arg(),
            launcher.partitioning_arg(),
            false,
        );
    }
    assert_close(
        &download_f32(&client, &handle),
        &expected,
        1e-3,
        "plane_shuffle_walked_gemv",
    );
}

#[test]
fn cube_staged_contract_microkernel_matches_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let Ok(plane_w) = hw.plane_size() else {
        return;
    };
    let (m, k, n) = (37usize, 53usize, 41usize);
    let lhs_data: Vec<f32> = (0..m * k).map(|i| ((i % 29) as f32) * 0.07 - 1.0).collect();
    let rhs_data: Vec<f32> = (0..k * n).map(|i| ((i % 31) as f32) * 0.05 - 0.7).collect();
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
    let space = Space::new(&[(M, m), (K, k), (N, n)]);

    // 1. Software tiled register-blocked CubeStaged (works on every GPU with planes).
    {
        let (um, un) = if plane_w >= 32 { (4usize, 8usize) } else { (2usize, 4usize) };
        let levels = Levels::leaf(&[(M, 2), (N, 2), (K, 1)])
            .units(&[(M, um), (N, un)])
            .walk(&[(K, 8)])
            .planes(&[(M, 2), (N, 2)])
            .walk_every(&[K])
            .cubes(&[M, N])
            .build();
        let part = Partitioning::new(space.clone(), levels);
        let grid = Grid::new(
            &hw,
            &part,
            CubeResources {
                plane_width: plane_w,
                shared_memory: 16 * 1024,
            },
        )
        .expect("valid staged software GEMM grid");
        let (handle, out) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F32);
        let launcher = grid
            .launcher(&client, || (part.clone(), space.clone()))
            .unwrap();
        let lhs_arg = launcher
            .arg(lhs.binding().clone(), F32)
            .dimensions(&[M, K])
            .vectorize(1)
            .build()
            .unwrap();
        let rhs_arg = launcher
            .arg(rhs.binding().clone(), F32)
            .dimensions(&[K, N])
            .vectorize(1)
            .build()
            .unwrap();
        let out_arg = launcher
            .arg(out.binding().clone(), F32)
            .dimensions(&[M, N])
            .vectorize(1)
            .build()
            .unwrap();
        let cfg = CubeStagedContractMicrokernel::new(
            Semiring::SumProd,
            K,
            Pipelining::DOUBLE,
            StageStorage::STRIDED,
            Scratch::None,
            None,
            false,
        );
        unsafe {
            cube_staged_contract_component_kernel::launch_unchecked(
                &client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                lhs_arg.arg(),
                rhs_arg.arg(),
                out_arg.arg(),
                launcher.partitioning_arg(),
                cfg,
            );
        }
        assert_close(
            &download_f32(&client, &handle),
            &expected,
            1e-3,
            "cube_staged_software_gemm",
        );
    }

    // 2. Hardware MMA CubeStaged (when device supports f32/f32/f32 CMMA, e.g. Apple Metal).
    if let Some(mma) = hw
        .properties
        .features
        .matmul
        .cmma
        .iter()
        .find(|c| c.a_type == F32 && c.b_type == F32 && c.cd_type == F32)
    {
        let levels = Levels::leaf(&[
            (M, mma.m as usize),
            (N, mma.n as usize),
            (K, mma.k as usize),
        ])
        .walk(&[(M, 2), (N, 2)])
        .walk(&[(K, 2)])
        .planes(&[(M, 2), (N, 2)])
        .walk_every(&[K])
        .cubes(&[M, N])
        .build();
        let part = Partitioning::new(space.clone(), levels);
        let grid = Grid::new(
            &hw,
            &part,
            CubeResources {
                plane_width: plane_w,
                shared_memory: 16 * 1024,
            },
        )
        .expect("valid staged hardware MMA GEMM grid");
        let (handle, out) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F32);
        let launcher = grid
            .launcher(&client, || (part.clone(), space.clone()))
            .unwrap();
        let lhs_arg = launcher
            .arg(lhs.binding().clone(), F32)
            .dimensions(&[M, K])
            .vectorize(1)
            .build()
            .unwrap();
        let rhs_arg = launcher
            .arg(rhs.binding().clone(), F32)
            .dimensions(&[K, N])
            .vectorize(1)
            .build()
            .unwrap();
        let out_arg = launcher
            .arg(out.binding().clone(), F32)
            .dimensions(&[M, N])
            .vectorize(1)
            .build()
            .unwrap();
        let cfg = CubeStagedContractMicrokernel::new(
            Semiring::SumProd,
            K,
            Pipelining::DOUBLE,
            StageStorage::STRIDED,
            Scratch::OneTile,
            None,
            true,
        );
        unsafe {
            cube_staged_contract_component_kernel::launch_unchecked(
                &client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                lhs_arg.arg(),
                rhs_arg.arg(),
                out_arg.arg(),
                launcher.partitioning_arg(),
                cfg,
            );
        }
        assert_close(
            &download_f32(&client, &handle),
            &expected,
            1e-3,
            "cube_staged_hardware_mma_gemm",
        );
    }
}

#[test]
fn cube_flash_attention_microkernel_matches_reference() {
    const Q: Dimension = Dimension(0);
    const KV: Dimension = Dimension(1);
    const D: Dimension = Dimension(2);
    const DV: Dimension = Dimension(3);

    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let Ok(plane_w) = hw.plane_size() else {
        return;
    };
    let (q_len, kv_len, d, dv) = (19usize, 103usize, 64usize, 48usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let q_data: Vec<f32> = (0..q_len * d)
        .map(|i| ((i % 23) as f32) * 0.08 - 0.9)
        .collect();
    let k_data: Vec<f32> = (0..kv_len * d)
        .map(|i| ((i % 29) as f32) * 0.07 - 1.0)
        .collect();
    let v_data: Vec<f32> = (0..kv_len * dv)
        .map(|i| ((i % 19) as f32) * 0.1 - 0.8)
        .collect();

    // Causal offset = kv_len - q_len (standard autoregressive mask: kv <= q + offset).
    let offset = (kv_len - q_len) as i32;
    let mut eb = ExprTree::builder();
    let s = eb.input(0);
    let sc = eb.scalar(0);
    let scaled = eb.mul(s, sc);
    let q_c = eb.coord(Q);
    let kv_c = eb.coord(KV);
    let off = eb.constant(offset as f32);
    let limit = eb.add(q_c, off);
    let vis = eb.le(kv_c, limit);
    let neg_inf = eb.constant(f32::NEG_INFINITY);
    let masked = eb.select(vis, scaled, neg_inf);
    let score_expr = eb.finish(masked);

    // Exact f64 reference.
    let mut expected_out = vec![0.0f32; q_len * dv];
    let mut expected_lse = vec![0.0f32; q_len];
    for qi in 0..q_len {
        let mut scores = vec![f64::NEG_INFINITY; kv_len];
        let mut mx = f64::NEG_INFINITY;
        for ki in 0..kv_len {
            if (ki as i32) <= (qi as i32) + offset {
                let mut dot = 0.0f64;
                for di in 0..d {
                    dot += f64::from(q_data[qi * d + di]) * f64::from(k_data[ki * d + di]);
                }
                let val = dot * f64::from(scale);
                scores[ki] = val;
                mx = mx.max(val);
            }
        }
        let mut denom = 0.0f64;
        for &sv in &scores {
            if sv > f64::NEG_INFINITY {
                denom += (sv - mx).exp();
            }
        }
        expected_lse[qi] = (mx + denom.ln()) as f32;
        for dvi in 0..dv {
            let mut acc = 0.0f64;
            for ki in 0..kv_len {
                if scores[ki] > f64::NEG_INFINITY {
                    acc += ((scores[ki] - mx).exp() / denom) * f64::from(v_data[ki * dv + dvi]);
                }
            }
            expected_out[qi * dv + dvi] = acc as f32;
        }
    }

    let bq_plane = 4usize;
    let plane_count = 4usize;
    let bkv = 32usize;
    let space = Space::new(&[(Q, q_len), (KV, kv_len), (D, d), (DV, dv)]);
    let levels = Levels::leaf(&[(Q, bq_plane), (KV, bkv), (D, d), (DV, dv)])
        .planes(&[(Q, plane_count)])
        .walk_every(&[KV])
        .cubes(&[Q])
        .build();
    let part = Partitioning::new(space.clone(), levels);
    let grid = Grid::new(
        &hw,
        &part,
        CubeResources {
            plane_width: plane_w,
            shared_memory: 24 * 1024,
        },
    )
    .expect("valid FlashAttention grid");

    let q_t = upload_f32(&client, &[q_len, d], &q_data);
    let k_t = upload_f32(&client, &[kv_len, d], &k_data);
    let v_t = upload_f32(&client, &[kv_len, dv], &v_data);
    let (out_handle, out_t) = PlainTensor::empty_contiguous(&client, vec![q_len, dv].into(), F32);
    let (lse_handle, lse_t) = PlainTensor::empty_contiguous(&client, vec![q_len].into(), F32);

    let launcher = grid
        .launcher(&client, || (part.clone(), space.clone()))
        .unwrap();
    let q_arg = launcher
        .arg(q_t.binding().clone(), F32)
        .dimensions(&[Q, D])
        .vectorize(4)
        .build()
        .unwrap();
    let k_arg = launcher
        .arg(k_t.binding().clone(), F32)
        .dimensions(&[KV, D])
        .vectorize(4)
        .build()
        .unwrap();
    let v_arg = launcher
        .arg(v_t.binding().clone(), F32)
        .dimensions(&[KV, DV])
        .vectorize(4)
        .build()
        .unwrap();
    let out_arg = launcher
        .arg(out_t.binding().clone(), F32)
        .dimensions(&[Q, DV])
        .vectorize(1)
        .build()
        .unwrap();
    let lse_arg = launcher
        .arg(lse_t.binding().clone(), F32)
        .dimensions(&[Q])
        .vectorize(1)
        .build()
        .unwrap();
    let mut scalars = SequenceArg::new();
    scalars.push(scale);

    let cfg = CubeFlashAttentionMicrokernel::new(
        Q,
        KV,
        D,
        DV,
        q_len,
        kv_len,
        bq_plane,
        bkv,
        plane_count,
        plane_w as usize,
        Pipelining::SINGLE,
        Some(score_expr),
        true,
    );
    unsafe {
        flash_attention_component_kernel::launch_unchecked(
            &client,
            grid.launch.cube_count.clone(),
            grid.launch.cube_dim,
            q_arg.arg(),
            k_arg.arg(),
            v_arg.arg(),
            scalars,
            out_arg.arg(),
            lse_arg.arg(),
            launcher.partitioning_arg(),
            cfg,
        );
    }
    assert_close(
        &download_f32(&client, &out_handle),
        &expected_out,
        1e-4,
        "cube_flash_attention_out",
    );
    assert_close(
        &download_f32(&client, &lse_handle),
        &expected_lse,
        1e-4,
        "cube_flash_attention_lse",
    );
}
