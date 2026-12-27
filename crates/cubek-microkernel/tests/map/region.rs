//! Component tests for [`CubeRegionMapMicrokernel`] and [`CubeRegionNvfp4MapMicrokernel`]:
//! paired-role SwiGLU, single-role scaled activation, multi-input repacking, `amax` masking, and
//! direct NVFP4 packing across `Rows` and `TileOrder` layouts and `F32`/`F16`/`Bf16` bounds.

use crate::launch::RowBatch;
use crate::launch::map_region::{RegionMapInput, RegionMapLaunch};
use crate::map::{F16, F32};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
    MapStepOp,
};
use cubek_microkernel::row_store::{
    BoundScalarArgs, Nvfp4OutputLayoutArgs, RowsNvfp4LayoutLaunch, TileOrderNvfp4LayoutLaunch,
};
use cubek_std::matmul_dimensions::S;
use cubek_test_utils::{
    HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, TestOutcome, ValidationResult,
    Written,
};

const SCALAR_SCALE: f32 = 0.75;

fn swiglu_region_program() -> MapProgram {
    let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
    inputs[0] = MapInputView {
        operand_index: 0,
        restricted_dim: Some((S, 0)),
    };
    inputs[1] = MapInputView {
        operand_index: 0,
        restricted_dim: Some((S, 1)),
    };
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    steps[0] = MapStep {
        op: MapStepOp::Silu,
        lhs: MapOperand::Input(0),
        rhs: MapOperand::Unused,
    };
    steps[1] = MapStep {
        op: MapStepOp::Mul,
        lhs: MapOperand::Step(0),
        rhs: MapOperand::Input(1),
    };
    MapProgram {
        input_count: 2,
        inputs,
        step_count: 2,
        steps,
        output_step_index: 1,
        has_scalar_input: false,
    }
}

fn single_scaled_silu_program() -> MapProgram {
    let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
    inputs[0] = MapInputView {
        operand_index: 0,
        restricted_dim: None,
    };
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    steps[0] = MapStep {
        op: MapStepOp::Silu,
        lhs: MapOperand::Input(0),
        rhs: MapOperand::Unused,
    };
    steps[1] = MapStep {
        op: MapStepOp::Mul,
        lhs: MapOperand::Step(0),
        rhs: MapOperand::Scalar0,
    };
    MapProgram {
        input_count: 1,
        inputs,
        step_count: 2,
        steps,
        output_step_index: 1,
        has_scalar_input: true,
    }
}

fn binary_scaled_relu_mul_program() -> MapProgram {
    let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
    inputs[0] = MapInputView {
        operand_index: 0,
        restricted_dim: None,
    };
    inputs[1] = MapInputView {
        operand_index: 1,
        restricted_dim: None,
    };
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    steps[0] = MapStep {
        op: MapStepOp::Add,
        lhs: MapOperand::Input(0),
        rhs: MapOperand::Input(1),
    };
    steps[1] = MapStep {
        op: MapStepOp::ReluMul,
        lhs: MapOperand::Step(0),
        rhs: MapOperand::Input(1),
    };
    steps[2] = MapStep {
        op: MapStepOp::Mul,
        lhs: MapOperand::Step(1),
        rhs: MapOperand::Scalar0,
    };
    MapProgram {
        input_count: 2,
        inputs,
        step_count: 3,
        steps,
        output_step_index: 2,
        has_scalar_input: true,
    }
}

fn host_swiglu_out(input: &[f32], rows: usize, dim: usize) -> HostData {
    let out = (0..rows * dim)
        .map(|idx| {
            let (r, d) = (idx / dim, idx % dim);
            let gate = input[r * 2 * dim + d];
            let up = input[r * 2 * dim + dim + d];
            gate / (1.0 + (-gate).exp()) * up
        })
        .collect();
    HostData::row_major(HostDataVec::F32(out), shape![rows, dim])
}

fn host_single_scaled_silu_out(input: &[f32], rows: usize, dim: usize, scale: f32) -> HostData {
    let out = input
        .iter()
        .map(|&x| (x / (1.0 + (-x).exp())) * scale)
        .collect();
    HostData::row_major(HostDataVec::F32(out), shape![rows, dim])
}

struct RegionSwigluChecker;

impl ScopeChecker for RegionSwigluChecker {
    type Case = RegionMapLaunch;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let (rows, columns) = (case.total_rows(), case.total_cols());
        let roles = case.roles.expect("paired-role case");
        let input = TestInput::builder(client.clone(), shape![rows, roles, columns])
            .dtype(case.element)
            .custom(RowBatch::eighths(rows * roles * columns))
            .generate_without_host_data();
        let out = TestInput::builder(client.clone(), shape![rows, columns])
            .dtype(case.element)
            .custom(vec![-7.0; rows * columns])
            .generate_without_host_data();
        case.launch(
            client,
            input.binding().into_tensor_arg(),
            out.clone().binding().into_tensor_arg(),
            None,
        )?;
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let (rows, columns) = (case.total_rows(), case.total_cols());
        let input = RowBatch::eighths(rows * 2 * columns);
        vec![host_swiglu_out(&input, rows, columns)]
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F32 => 1e-5,
            _ => 2e-3,
        }
    }
}

struct RegionSingleScaledChecker;

impl ScopeChecker for RegionSingleScaledChecker {
    type Case = RegionMapLaunch;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let (rows, columns) = (case.total_rows(), case.total_cols());
        let input = TestInput::builder(client.clone(), shape![rows, columns])
            .dtype(case.element)
            .custom(RowBatch::eighths(rows * columns))
            .generate_without_host_data();
        let out = TestInput::builder(client.clone(), shape![rows, columns])
            .dtype(case.element)
            .custom(vec![-7.0; rows * columns])
            .generate_without_host_data();
        case.launch(
            client,
            input.binding().into_tensor_arg(),
            out.clone().binding().into_tensor_arg(),
            Some(SCALAR_SCALE),
        )?;
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let (rows, columns) = (case.total_rows(), case.total_cols());
        let input = RowBatch::eighths(rows * columns);
        vec![host_single_scaled_silu_out(
            &input,
            rows,
            columns,
            SCALAR_SCALE,
        )]
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F32 => 1e-5,
            _ => 2e-3,
        }
    }
}

/// Paired-role restricted SwiGLU region map matches host reference across shared and global input
/// widths, output widths, cube sizes, and non-power-of-two box extents (`37 x 40`).
#[test]
fn cube_region_map_paired_swiglu_matches_its_mirror() {
    let max_units = cubecl::test_device()
        .client()
        .properties()
        .hardware
        .max_units_per_cube as usize;
    let program = swiglu_region_program();
    let inputs = [RegionMapInput::Shared]
        .into_iter()
        .chain([1, 2, 4, 8].map(|width| RegionMapInput::Global { width }));
    let alt_units = if max_units >= 37 {
        37
    } else {
        (max_units / 2).max(1)
    };
    let unit_counts = [96usize.min(max_units), alt_units];
    let cases: Vec<_> = [F16, F32]
        .into_iter()
        .flat_map(|element| inputs.clone().map(move |input| (element, input)))
        .flat_map(|(element, input)| {
            [1, 2, 4, 8].into_iter().flat_map(move |width| {
                unit_counts.map(|units| RegionMapLaunch {
                    program,
                    element,
                    rows: 37,
                    columns: 40,
                    roles: Some(2),
                    cubes: (2, 2),
                    input,
                    width,
                    units,
                })
            })
        })
        .collect();
    RegionSwigluChecker.check(cases);
}

/// Single-role region map with runtime `scalar0` matches host reference across shared and global
/// input widths and repacked output widths.
#[test]
fn cube_region_map_single_role_with_scalar_matches_its_mirror() {
    let max_units = cubecl::test_device()
        .client()
        .properties()
        .hardware
        .max_units_per_cube as usize;
    let units = 64usize.min(max_units).max(1);
    let program = single_scaled_silu_program();
    let cases: Vec<_> = [F16, F32]
        .into_iter()
        .flat_map(|element| {
            [
                RegionMapInput::Shared,
                RegionMapInput::Global { width: 1 },
                RegionMapInput::Global { width: 4 },
            ]
            .into_iter()
            .flat_map(move |input| {
                [1, 4, 8].map(|width| RegionMapLaunch {
                    program,
                    element,
                    rows: 19,
                    columns: 24,
                    roles: None,
                    cubes: (2, 2),
                    input,
                    width,
                    units,
                })
            })
        })
        .collect();
    RegionSingleScaledChecker.check(cases);
}

/// Multi-input (`in0` + `in1` + `scalar0`) region map handles three distinct vector widths
/// (`in0` = 4, `in1` = 2, `out` = 8) via chunk repacking.
#[test]
fn cube_region_map_binary_mismatched_widths_matches_mirror() {
    let client = cubecl::test_device().client();
    let max_units = client.properties().hardware.max_units_per_cube as usize;
    let case = RegionMapLaunch {
        program: binary_scaled_relu_mul_program(),
        element: F32,
        rows: 13,
        columns: 24,
        roles: None,
        cubes: (2, 2),
        input: RegionMapInput::Global { width: 4 },
        width: 8,
        units: 48usize.min(max_units).max(1),
    };
    let (rows, cols) = (case.total_rows(), case.total_cols());
    let a_vals = RowBatch::eighths(rows * cols);
    let b_vals: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 7 + 3) % 33) as f32 - 16.0) / 8.0)
        .collect();
    let in0 = TestInput::builder(client.clone(), shape![rows, cols])
        .dtype(F32)
        .custom(a_vals.clone())
        .generate_without_host_data();
    let in1 = TestInput::builder(client.clone(), shape![rows, cols])
        .dtype(F32)
        .custom(b_vals.clone())
        .generate_without_host_data();
    let out = TestInput::builder(client.clone(), shape![rows, cols])
        .dtype(F32)
        .zeros()
        .generate_without_host_data();
    case.launch_binary(
        &client,
        in0.binding().into_tensor_arg(),
        in1.binding().into_tensor_arg(),
        2,
        out.clone().binding().into_tensor_arg(),
        Some(SCALAR_SCALE),
    )
    .expect("launch_binary succeeds");

    let got = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let expected = (a_vals[idx] + b_vals[idx]).max(0.0) * b_vals[idx] * SCALAR_SCALE;
            let val = got.get_f32(&[r, c]);
            assert!(
                (val - expected).abs() <= 1e-5,
                "[{r}, {c}]: {val} vs {expected}"
            );
        }
    }
}

/// The test device's client and the units a cube takes where it supports plane operations and
/// `u32` atomic max; else `None`, reporting a skip through the test policy.
fn amax_test_client() -> Option<(Client, usize)> {
    use cubecl::features::{AtomicUsage, Plane};
    use cubecl::ir::{ElemType, Type, UIntKind};

    let client = cubecl::test_device().client();
    let props = client.properties();
    let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
    if !props.features.plane.contains(Plane::Ops)
        || !props
            .atomic_type_usage(u32_atomic)
            .contains(AtomicUsage::MinMax)
        || !props
            .shared_atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::LoadStore | AtomicUsage::MinMax)
    {
        TestOutcome::Validated(ValidationResult::Skipped(
            "the test device lacks plane operations or u32 atomic max".to_string(),
        ))
        .enforce();
        return None;
    }
    let plane_dim = props.hardware.plane_size_max as usize;
    Some((client, plane_dim * 2))
}

fn assert_region_map_with_amax(
    program: MapProgram,
    roles: Option<usize>,
    scalar0: Option<f32>,
    element: ElemType,
    values: Vec<f32>,
    valid_rows: usize,
    valid_cols: usize,
) {
    use cubecl::ir::{ElemType, FloatKind};

    let Some((client, units)) = amax_test_client() else {
        return;
    };
    let case = RegionMapLaunch {
        program,
        element,
        rows: 16,
        columns: 16,
        roles,
        cubes: (2, 2),
        input: RegionMapInput::Shared,
        width: 4,
        units,
    };
    let (total_rows, total_cols) = (case.total_rows(), case.total_cols());
    let input = match roles {
        Some(role_count) => {
            TestInput::builder(client.clone(), shape![total_rows, role_count, total_cols])
                .dtype(element)
                .custom(values)
                .generate_without_host_data()
        }
        None => TestInput::builder(client.clone(), shape![total_rows, total_cols])
            .dtype(element)
            .custom(values)
            .generate_without_host_data(),
    };
    let out = TestInput::builder(client.clone(), shape![total_rows, total_cols])
        .dtype(element)
        .zeros()
        .generate_without_host_data();
    let amax = TestInput::builder(client.clone(), shape![1])
        .dtype(ElemType::Float(FloatKind::F32))
        .zeros()
        .generate_without_host_data();
    // SAFETY: `amax` holds one 4-byte `f32` word.
    let amax_arg = unsafe { BufferArg::from_raw_parts(amax.handle.clone(), 1) };
    case.launch_with_amax(
        &client,
        input.binding().into_tensor_arg(),
        out.clone().binding().into_tensor_arg(),
        scalar0,
        amax_arg,
        valid_rows,
        valid_cols,
    )
    .expect("launch_with_amax succeeds");

    let out_host = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    let mut expected_max = 0.0f32;
    for m in 0..valid_rows {
        for j in 0..valid_cols {
            let v = out_host.get_f32(&[m, j]);
            if v.is_finite() {
                expected_max = expected_max.max(v.abs());
            }
        }
    }
    let got = HostData::from_tensor_handle(&client, amax, HostDataType::F32).get_f32(&[0]);
    assert_eq!(
        got.to_bits(),
        expected_max.to_bits(),
        "{element:?}: got {got} != expected {expected_max}"
    );
}

fn overhanging_sentinel_data(
    total_rows: usize,
    total_cols: usize,
    valid_rows: usize,
    valid_cols: usize,
) -> Vec<f32> {
    let mut data = vec![0.0f32; total_rows * 2 * total_cols];
    for m in 0..total_rows {
        for j in 0..total_cols {
            let v = if m < valid_rows && j < valid_cols {
                ((m * 7 + j * 3) % 13) as f32 / 8.0 - 0.75
            } else {
                50.0
            };
            data[(m * 2) * total_cols + j] = v;
            data[(m * 2 + 1) * total_cols + j] = v;
        }
    }
    data
}

/// Multi-cube `map_with_amax` excludes out-of-bounds sentinels past
/// `[0..valid_rows, 0..valid_cols)` in both `f32` and `f16`.
#[test]
fn cube_region_map_with_amax_masks_overhanging_boxes() {
    for element in [F32, F16] {
        assert_region_map_with_amax(
            swiglu_region_program(),
            Some(2),
            None,
            element,
            overhanging_sentinel_data(32, 32, 21, 24),
            21,
            24,
        );
    }
}

/// Single-role `map_with_amax` with runtime `scalar0` masks overhanging cells accurately.
#[test]
fn cube_region_map_with_amax_single_role_with_scalar() {
    let mut values = vec![0.0f32; 32 * 32];
    for m in 0..32 {
        for j in 0..32 {
            values[m * 32 + j] = if m < 21 && j < 24 {
                ((m * 5 + j * 3) % 11) as f32 / 4.0 - 1.0
            } else {
                100.0
            };
        }
    }
    assert_region_map_with_amax(
        single_scaled_silu_program(),
        None,
        Some(SCALAR_SCALE),
        F32,
        values,
        21,
        24,
    );
}

/// Multi-cube `map_with_amax` leaves `amax[0]` at `0.0` on an all-zero box.
#[test]
fn cube_region_map_with_amax_records_zero_on_all_zero_box() {
    assert_region_map_with_amax(
        swiglu_region_program(),
        Some(2),
        None,
        F32,
        vec![0.0f32; 32 * 2 * 32],
        21,
        24,
    );
}

/// Multi-cube `map_with_amax` ignores `+Inf`, `-Inf`, and `NaN` cells and records the largest
/// finite magnitude.
#[test]
fn cube_region_map_with_amax_ignores_non_finite_values() {
    let mut values = overhanging_sentinel_data(32, 32, 21, 24);
    values[0] = f32::INFINITY;
    values[1] = f32::NAN;
    values[2] = f32::NEG_INFINITY;
    values[32] = 1.0;
    assert_region_map_with_amax(swiglu_region_program(), Some(2), None, F32, values, 21, 24);
}

/// The test device's client and the units a cube takes where it supports plane operations, a
/// plane width a multiple of 8, and `e2m1x2`/`e4m3` conversions; else `None`, reporting a skip.
fn nvfp4_test_client() -> Option<(Client, usize)> {
    use cubecl::features::{Plane, TypeUsage};
    use cubecl::ir::{ElemType, FloatKind};

    let client = cubecl::test_device().client();
    let props = client.properties();
    let plane_dim = props.hardware.plane_size_max as usize;
    let has_e2m1 = props
        .features
        .type_usage(ElemType::Float(FloatKind::E2M1x2))
        .contains(TypeUsage::Conversion);
    let has_e4m3 = props
        .features
        .type_usage(ElemType::Float(FloatKind::E4M3))
        .contains(TypeUsage::Conversion);
    if !props.features.plane.contains(Plane::Ops)
        || plane_dim < 8
        || !plane_dim.is_multiple_of(8)
        || !has_e2m1
        || !has_e4m3
    {
        TestOutcome::Validated(ValidationResult::Skipped(
            "the test device lacks plane operations, a plane width a multiple of 8, or \
             e2m1x2/e4m3 conversions"
                .to_string(),
        ))
        .enforce();
        return None;
    }
    Some((client, plane_dim * 2))
}

#[derive(Debug, Clone, Copy)]
enum BoundKind {
    F32,
    F16Large,
    Bf16,
}

#[allow(clippy::too_many_arguments)]
fn assert_nvfp4_microkernel_case(
    client: &Client,
    units: usize,
    program: MapProgram,
    roles: Option<usize>,
    scalar0: Option<f32>,
    element: ElemType,
    input_mode: RegionMapInput,
    tile_order: bool,
    bound_kind: BoundKind,
    valid_cols_override: Option<usize>,
) {
    use cubecl::e4m3;

    let (box_rows, box_cols) = (16usize, 64usize);
    let cubes = (2usize, 2usize);
    let total_rows = box_rows * cubes.0;
    let total_cols = box_cols * cubes.1;
    let valid_rows = if tile_order { total_rows } else { 21 };
    let valid_cols = valid_cols_override.unwrap_or(total_cols);

    let case = RegionMapLaunch {
        program,
        element,
        rows: box_rows,
        columns: box_cols,
        roles,
        cubes,
        input: input_mode,
        width: 1,
        units,
    };
    let (values, expected) = match roles {
        Some(role_count) => {
            let values = RowBatch::eighths(total_rows * role_count * total_cols);
            let expected = host_swiglu_out(&values, total_rows, total_cols);
            (values, expected)
        }
        None => {
            let values = RowBatch::eighths(total_rows * total_cols);
            let expected = host_single_scaled_silu_out(
                &values,
                total_rows,
                total_cols,
                scalar0.unwrap_or(1.0),
            );
            (values, expected)
        }
    };
    let mut amax = 0.0f32;
    for r in 0..valid_rows {
        for c in 0..valid_cols {
            amax = amax.max(expected.get_f32(&[r, c]).abs());
        }
    }
    let (bound_arg, coarse) = match bound_kind {
        BoundKind::F32 => {
            let bound_f32 = amax.max(1e-3);
            let handle = client.create_from_slice(&bound_f32.to_le_bytes());
            // SAFETY: `handle` holds one 4-byte `f32` scalar.
            let arg = BoundScalarArgs::F32(unsafe { BufferArg::from_raw_parts(handle, 1) });
            (
                arg,
                ((bound_f32 * 2.0 / 12.0) / 448.0).max(f32::MIN_POSITIVE),
            )
        }
        BoundKind::F16Large => {
            let bound_f16 = half::f16::from_f32(40_000.0f32);
            let handle = client.create_from_slice(&bound_f16.to_bits().to_le_bytes());
            // SAFETY: `handle` holds one 2-byte `f16` scalar.
            let arg = BoundScalarArgs::F16(unsafe { BufferArg::from_raw_parts(handle, 1) });
            (
                arg,
                ((bound_f16.to_f32() * 2.0 / 12.0) / 448.0).max(f32::MIN_POSITIVE),
            )
        }
        BoundKind::Bf16 => {
            let bound_bf16 = half::bf16::from_f32(amax.max(1e-2));
            let handle = client.create_from_slice(&bound_bf16.to_bits().to_le_bytes());
            // SAFETY: `handle` holds one 2-byte `bf16` scalar.
            let arg = BoundScalarArgs::Bf16(unsafe { BufferArg::from_raw_parts(handle, 1) });
            (
                arg,
                ((bound_bf16.to_f32() * 2.0 / 12.0) / 448.0).max(f32::MIN_POSITIVE),
            )
        }
    };

    let (layout_arg, words_len, scales_len) = if tile_order {
        let tile_k = 128usize;
        let tile_rows = 16usize;
        let strip_words = (total_cols / 8) * tile_rows;
        let strip_scale_words = (total_cols / 64) * tile_rows;
        let strips = valid_rows / tile_rows;
        (
            Nvfp4OutputLayoutArgs::TileOrder(TileOrderNvfp4LayoutLaunch::new(
                tile_k,
                tile_rows,
                strip_words as u32,
                strip_scale_words as u32,
            )),
            strips * strip_words,
            strips * strip_scale_words,
        )
    } else {
        let row_words = valid_cols / 8;
        let row_scale_words = valid_cols / 64;
        (
            Nvfp4OutputLayoutArgs::Rows(RowsNvfp4LayoutLaunch::new(
                row_words as u32,
                row_scale_words as u32,
            )),
            valid_rows * row_words,
            valid_rows * row_scale_words,
        )
    };

    let input = match roles {
        Some(role_count) => {
            TestInput::builder(client.clone(), shape![total_rows, role_count, total_cols])
                .dtype(element)
                .custom(values)
                .generate_without_host_data()
        }
        None => TestInput::builder(client.clone(), shape![total_rows, total_cols])
            .dtype(element)
            .custom(values)
            .generate_without_host_data(),
    };
    let out_words = client.empty(words_len * size_of::<u32>());
    let out_scales = client.empty(scales_len * size_of::<u32>());
    // SAFETY: `out_words` and `out_scales` hold `words_len` and `scales_len` `u32` words.
    let words_arg = unsafe { BufferArg::from_raw_parts(out_words.clone(), words_len) };
    let scales_arg = unsafe { BufferArg::from_raw_parts(out_scales.clone(), scales_len) };
    case.launch_nvfp4(
        client,
        input.binding().into_tensor_arg(),
        scalar0,
        bound_arg,
        layout_arg,
        words_arg,
        scales_arg,
        valid_rows,
        valid_cols,
    )
    .expect("launch_nvfp4 succeeds");

    let words_bytes = client.read_one(out_words).expect("read words");
    let scales_bytes = client.read_one(out_scales).expect("read scales");
    let words: Vec<u32> = words_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let scales: Vec<u32> = scales_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();

    const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for r in 0..valid_rows {
        for k_group in 0..(valid_cols / 64) {
            let k_start = k_group * 64;
            let scale_idx = if tile_order {
                let strip = r / 16;
                let r_in = r % 16;
                let k_tile = k_start / 128;
                let group_in_tile = (k_start % 128) / 64;
                strip * ((total_cols / 64) * 16) + k_tile * 16 * 2 + r_in * 2 + group_in_tile
            } else {
                r * (valid_cols / 64) + k_group
            };
            let packed_scales = scales[scale_idx];
            for blk in 0..4usize {
                let scale_byte = ((packed_scales >> (blk * 8)) & 0xFF) as u8;
                let inner = e4m3::from_bits(scale_byte).to_f32();
                assert!(
                    inner.is_finite(),
                    "non-finite ue4m3 scale at [{r}, blk {}]",
                    k_group * 4 + blk
                );
                let effective = inner * coarse;
                for half_blk in 0..2usize {
                    let lane = blk * 2 + half_blk;
                    let word_idx = if tile_order {
                        let strip = r / 16;
                        let r_in = r % 16;
                        let k_tile = k_start / 128;
                        let group_in_tile = (k_start % 128) / 64;
                        strip * ((total_cols / 8) * 16)
                            + k_tile * 16 * 16
                            + r_in * 16
                            + group_in_tile * 8
                            + lane
                    } else {
                        r * (valid_cols / 8) + k_start / 8 + lane
                    };
                    let word = words[word_idx];
                    for elem in 0..8usize {
                        let col = k_start + lane * 8 + elem;
                        let nibble = ((word >> (elem * 4)) & 0xF) as usize;
                        let mag = E2M1_MAG[nibble & 0x7];
                        let deq = if (nibble & 0x8) != 0 { -mag } else { mag } * effective;
                        let ref_val = expected.get_f32(&[r, col]);
                        let tol = effective.max(1e-6) * 2.0 + ref_val.abs() * 2e-2 + 1e-3;
                        assert!(
                            (deq - ref_val).abs() <= tol,
                            "({element:?}, {input_mode:?}, tile_order={tile_order}, {bound_kind:?}): [{r}, {col}] {deq} vs {ref_val}"
                        );
                    }
                }
            }
        }
    }
}

/// `CubeRegionNvfp4MapMicrokernel` matches host SwiGLU + NVFP4 quantization across shared and
/// global input vector widths `1..=8`.
#[test]
fn cube_region_nvfp4_map_matches_mirror_narrow_widths() {
    let Some((client, units)) = nvfp4_test_client() else {
        return;
    };
    let program = swiglu_region_program();
    for input_mode in [
        RegionMapInput::Shared,
        RegionMapInput::Global { width: 1 },
        RegionMapInput::Global { width: 2 },
        RegionMapInput::Global { width: 4 },
        RegionMapInput::Global { width: 8 },
    ] {
        assert_nvfp4_microkernel_case(
            &client,
            units,
            program,
            Some(2),
            None,
            F16,
            input_mode,
            false,
            BoundKind::F32,
            None,
        );
    }
}

/// `CubeRegionNvfp4MapMicrokernel` handles global input vector width `W > 8` (`width = 16`).
#[test]
fn cube_region_nvfp4_map_matches_mirror_wide_width() {
    let Some((client, units)) = nvfp4_test_client() else {
        return;
    };
    assert_nvfp4_microkernel_case(
        &client,
        units,
        swiglu_region_program(),
        Some(2),
        None,
        F16,
        RegionMapInput::Global { width: 16 },
        false,
        BoundKind::F32,
        None,
    );
}

/// `CubeRegionNvfp4MapMicrokernel` writes `TileOrder` layouts cleanly from `f32` inputs.
#[test]
fn cube_region_nvfp4_map_matches_mirror_tile_order() {
    let Some((client, units)) = nvfp4_test_client() else {
        return;
    };
    assert_nvfp4_microkernel_case(
        &client,
        units,
        swiglu_region_program(),
        Some(2),
        None,
        F32,
        RegionMapInput::Shared,
        true,
        BoundKind::F32,
        None,
    );
}

/// `CubeRegionNvfp4MapMicrokernel` computes coarse scale in `f32` without overflowing an `f16`
/// bound exceeding `f16::MAX / 2` and supports `bf16` bounds and single-role scaled programs.
#[test]
fn cube_region_nvfp4_map_handles_f16_bf16_bounds_and_single_role_program() {
    let Some((client, units)) = nvfp4_test_client() else {
        return;
    };
    assert_nvfp4_microkernel_case(
        &client,
        units,
        swiglu_region_program(),
        Some(2),
        None,
        F16,
        RegionMapInput::Shared,
        false,
        BoundKind::F16Large,
        None,
    );
    assert_nvfp4_microkernel_case(
        &client,
        units,
        single_scaled_silu_program(),
        None,
        Some(SCALAR_SCALE),
        F32,
        RegionMapInput::Shared,
        false,
        BoundKind::Bf16,
        None,
    );
}

/// `CubeRegionNvfp4MapMicrokernel` masks overhanging columns (`valid_cols < total_cols`) without
/// writing past the logical row width.
#[test]
fn cube_region_nvfp4_map_masks_overhanging_columns() {
    let Some((client, units)) = nvfp4_test_client() else {
        return;
    };
    assert_nvfp4_microkernel_case(
        &client,
        units,
        swiglu_region_program(),
        Some(2),
        None,
        F16,
        RegionMapInput::Shared,
        false,
        BoundKind::F32,
        Some(64),
    );
}

/// `CubeRegionMapMicrokernel` evaluates extreme-negative SiLU (`-100.0f32`) cleanly without NaN
/// or infinity underflow artifacts.
#[test]
fn cube_region_map_silu_extreme_negative_underflows_to_zero() {
    let client = cubecl::test_device().client();
    let max_units = client.properties().hardware.max_units_per_cube as usize;
    let case = RegionMapLaunch {
        program: swiglu_region_program(),
        element: F32,
        rows: 8,
        columns: 16,
        roles: Some(2),
        cubes: (1, 1),
        input: RegionMapInput::Shared,
        width: 4,
        units: 32usize.min(max_units).max(1),
    };
    let (rows, cols) = (case.total_rows(), case.total_cols());
    let mut vals = vec![0.0f32; rows * 2 * cols];
    for r in 0..rows {
        for c in 0..cols {
            vals[(r * 2) * cols + c] = -100.0f32;
            vals[(r * 2 + 1) * cols + c] = 3.5f32;
        }
    }
    let input = TestInput::builder(client.clone(), shape![rows, 2, cols])
        .dtype(F32)
        .custom(vals)
        .generate_without_host_data();
    let out = TestInput::builder(client.clone(), shape![rows, cols])
        .dtype(F32)
        .custom(vec![-9.0f32; rows * cols])
        .generate_without_host_data();
    case.launch(
        &client,
        input.binding().into_tensor_arg(),
        out.clone().binding().into_tensor_arg(),
        None,
    )
    .expect("extreme negative SiLU launch succeeds");
    let got = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    for r in 0..rows {
        for c in 0..cols {
            let v = got.get_f32(&[r, c]);
            assert!(v.is_finite(), "[{r}, {c}] produced non-finite {v}");
            assert!(v.abs() <= 1e-6, "[{r}, {c}] expected ~0.0, got {v}");
        }
    }
}

/// Multi-input (`in0`..`in3`) region map exercises 3- and 4-operand selection across distinct
/// vector widths.
#[test]
fn cube_region_map_three_and_four_inputs_match_mirror() {
    let client = cubecl::test_device().client();
    let max_units = client.properties().hardware.max_units_per_cube as usize;
    let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
    for (i, slot) in inputs.iter_mut().enumerate() {
        *slot = MapInputView {
            operand_index: i as u8,
            restricted_dim: None,
        };
    }
    let mut steps3 = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    steps3[0] = MapStep {
        op: MapStepOp::Add,
        lhs: MapOperand::Input(0),
        rhs: MapOperand::Input(1),
    };
    steps3[1] = MapStep {
        op: MapStepOp::Mul,
        lhs: MapOperand::Step(0),
        rhs: MapOperand::Input(2),
    };
    let prog3 = MapProgram {
        input_count: 3,
        inputs,
        step_count: 2,
        steps: steps3,
        output_step_index: 1,
        has_scalar_input: false,
    };

    let mut steps4 = steps3;
    steps4[2] = MapStep {
        op: MapStepOp::Add,
        lhs: MapOperand::Step(1),
        rhs: MapOperand::Input(3),
    };
    let prog4 = MapProgram {
        input_count: 4,
        inputs,
        step_count: 3,
        steps: steps4,
        output_step_index: 2,
        has_scalar_input: false,
    };

    let (rows, cols) = (12usize, 16usize);
    let make_vals = |seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i * (seed + 3) + seed) % 17) as f32 - 8.0) / 4.0)
            .collect()
    };
    let v0 = make_vals(1);
    let v1 = make_vals(2);
    let v2 = make_vals(3);
    let v3 = make_vals(4);
    let t0 = TestInput::builder(client.clone(), shape![rows, cols])
        .dtype(F32)
        .custom(v0.clone())
        .generate_without_host_data();
    let t1 = TestInput::builder(client.clone(), shape![rows, cols])
        .dtype(F32)
        .custom(v1.clone())
        .generate_without_host_data();
    let t2 = TestInput::builder(client.clone(), shape![rows, cols])
        .dtype(F32)
        .custom(v2.clone())
        .generate_without_host_data();
    let t3 = TestInput::builder(client.clone(), shape![rows, cols])
        .dtype(F32)
        .custom(v3.clone())
        .generate_without_host_data();

    for (four_inputs, program) in [(false, prog3), (true, prog4)] {
        let case = RegionMapLaunch {
            program,
            element: F32,
            rows: 6,
            columns: 8,
            roles: None,
            cubes: (2, 2),
            input: RegionMapInput::Global { width: 4 },
            width: 4,
            units: 32usize.min(max_units).max(1),
        };
        let out = TestInput::builder(client.clone(), shape![rows, cols])
            .dtype(F32)
            .zeros()
            .generate_without_host_data();
        case.launch_multi(
            &client,
            t0.clone().binding().into_tensor_arg(),
            Some((t1.clone().binding().into_tensor_arg(), 2)),
            Some((t2.clone().binding().into_tensor_arg(), 1)),
            four_inputs.then(|| (t3.clone().binding().into_tensor_arg(), 4)),
            out.clone().binding().into_tensor_arg(),
            None,
        )
        .expect("multi-input region map succeeds");
        let got = HostData::from_tensor_handle(&client, out, HostDataType::F32);
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let base = (v0[idx] + v1[idx]) * v2[idx];
                let expected = if four_inputs { base + v3[idx] } else { base };
                let val = got.get_f32(&[r, c]);
                assert!(
                    (val - expected).abs() <= 1e-5,
                    "four_inputs={four_inputs} [{r}, {c}]: {val} vs {expected}"
                );
            }
        }
    }
}
