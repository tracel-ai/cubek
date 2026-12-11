//! The region SwiGLU microkernel alone: cubes gating the boxes a product drained, their gates and
//! their ups the boxes' two roles.

use crate::launch::swiglu::{RegionSwigluInput, RegionSwigluLaunch};
use crate::swiglu::{F16, F32};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

/// The input `[rows, 2, columns]` on the host, eighths between `-4` and `4`, exact in `f16`.
fn boxed(rows: usize, columns: usize) -> Vec<f32> {
    (0..rows * 2 * columns)
        .map(|i| ((i * 37) % 65) as f32 / 8.0 - 4.0)
        .collect()
}

/// `silu(gate) · up` of the input, `[rows, columns]`: the mirror of the microkernel.
fn mirror(rows: usize, columns: usize) -> HostData {
    let input = boxed(rows, columns);
    let out = (0..rows * columns)
        .map(|idx| {
            let (m, j) = (idx / columns, idx % columns);
            let gate = input[(m * 2) * columns + j];
            let up = input[(m * 2 + 1) * columns + j];
            gate / (1.0 + (-gate).exp()) * up
        })
        .collect();
    HostData::row_major(HostDataVec::F32(out), shape![rows, columns])
}

struct RegionSwiglu;

impl ScopeChecker for RegionSwiglu {
    type Case = RegionSwigluLaunch;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let [rows, roles, columns] = case.input_shape();
        let input = TestInput::builder(client.clone(), shape![rows, roles, columns])
            .dtype(case.element)
            .custom(boxed(rows, columns))
            .generate_without_host_data();
        let out = TestInput::builder(client.clone(), shape![rows, columns])
            .dtype(case.element)
            .custom(vec![-7.0; rows * columns])
            .generate_without_host_data();
        case.launch(
            client,
            input.binding().into_tensor_arg(),
            out.clone().binding().into_tensor_arg(),
        )?;
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let [rows, _, columns] = case.input_shape();
        vec![mirror(rows, columns)]
    }

    /// The output's own rounding: `f16` keeps ten bits.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F32 => 1e-5,
            _ => 2e-3,
        }
    }
}

/// Two by two cubes, each a box of 37 rows by 40 columns a role, neither a power of two, gated as
/// the host gates it: the output written at every width its rows admit, the roles read from a
/// shared-memory box one element a line, as a product drains it, and where the input lies at
/// every width too. A cube of 96 units divides none of the chunk counts, one of 37 every one: no
/// unit writes past a Region, and every Region but the first lies off the origin.
#[test]
fn cube_region_swiglu_matches_its_mirror() {
    let inputs = [RegionSwigluInput::Shared]
        .into_iter()
        .chain([1, 2, 4, 8].map(|width| RegionSwigluInput::Global { width }));
    let cases: Vec<_> = [F16, F32]
        .into_iter()
        .flat_map(|element| inputs.clone().map(move |input| (element, input)))
        .flat_map(|(element, input)| {
            [1, 2, 4, 8].into_iter().flat_map(move |width| {
                [96, 37].map(|units| RegionSwigluLaunch {
                    element,
                    rows: 37,
                    columns: 40,
                    cubes: (2, 2),
                    input,
                    width,
                    units,
                })
            })
        })
        .collect();
    RegionSwiglu.check(cases);
}

/// Returns `Some((client, units))` when the test device supports plane ops and u32 atomic max,
/// printing a skip reason and returning `None` otherwise.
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
        println!("skipped: test device lacks Plane::Ops or u32 atomic max");
        return None;
    }
    let plane_dim = props.hardware.plane_size_max as usize;
    Some((client, plane_dim * 2))
}

fn assert_swiglu_with_amax(
    element: ElemType,
    values: Vec<f32>,
    valid_rows: usize,
    valid_cols: usize,
) {
    use cubecl::ir::{ElemType, FloatKind};

    let Some((client, units)) = amax_test_client() else {
        return;
    };
    let case = RegionSwigluLaunch {
        element,
        rows: 16,
        columns: 16,
        cubes: (2, 2),
        input: RegionSwigluInput::Shared,
        width: 4,
        units,
    };
    let [total_rows, roles, total_cols] = case.input_shape();
    let input = TestInput::builder(client.clone(), shape![total_rows, roles, total_cols])
        .dtype(element)
        .custom(values)
        .generate_without_host_data();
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
        amax_arg,
        valid_rows,
        valid_cols,
    )
    .expect("launch_with_amax succeeds");

    let out_host = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    let mut expected_max = 0.0f32;
    for m in 0..valid_rows {
        for j in 0..valid_cols {
            expected_max = expected_max.max(out_host.get_f32(&[m, j]).abs());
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

/// Multi-cube `swiglu_with_amax` in `f32` excludes out-of-bounds sentinels past
/// `[0..valid_rows, 0..valid_cols)`.
#[test]
fn cube_region_swiglu_with_amax_masks_overhanging_boxes_f32() {
    let data = overhanging_sentinel_data(32, 32, 21, 24);
    assert_swiglu_with_amax(F32, data, 21, 24);
}

/// Multi-cube `swiglu_with_amax` in `f16` widens magnitudes to `f32` before plane reduction
/// and excludes out-of-bounds sentinels.
#[test]
fn cube_region_swiglu_with_amax_masks_overhanging_boxes_f16() {
    let data = overhanging_sentinel_data(32, 32, 21, 24);
    assert_swiglu_with_amax(F16, data, 21, 24);
}

/// Multi-cube `swiglu_with_amax` leaves `amax[0]` at `0.0` on an all-zero box.
#[test]
fn cube_region_swiglu_with_amax_records_zero_on_all_zero_box() {
    assert_swiglu_with_amax(F32, vec![0.0f32; 32 * 2 * 32], 21, 24);
}

/// Returns `Some((client, units))` when the test device supports plane ops, a plane width
/// divisible by 8, and `e2m1x2`/`e4m3` conversions, printing a skip reason otherwise.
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
        println!(
            "skipped: test device lacks Plane::Ops, multiple-of-8 planes, or e2m1x2/e4m3 conversion"
        );
        return None;
    }
    Some((client, plane_dim * 2))
}

fn assert_nvfp4_microkernel_case(
    client: &Client,
    units: usize,
    element: ElemType,
    input_mode: RegionSwigluInput,
    tile_order: bool,
    f16_large_bound: bool,
) {
    use cubecl::e4m3;
    use cubek_microkernel::swiglu::cube::{
        BoundScalarArgs, Nvfp4OutputLayoutArgs, RowsNvfp4LayoutLaunch, TileOrderNvfp4LayoutLaunch,
    };

    let (box_rows, box_cols) = (16usize, 64usize);
    let cubes = (2usize, 2usize);
    let total_rows = box_rows * cubes.0;
    let total_cols = box_cols * cubes.1;
    let valid_rows = if tile_order { total_rows } else { 21 };
    let valid_cols = total_cols;

    let case = RegionSwigluLaunch {
        element,
        rows: box_rows,
        columns: box_cols,
        cubes,
        input: input_mode,
        width: 1,
        units,
    };
    let values = boxed(total_rows, total_cols);
    let expected = mirror(total_rows, total_cols);
    let mut amax = 0.0f32;
    for r in 0..valid_rows {
        for c in 0..valid_cols {
            amax = amax.max(expected.get_f32(&[r, c]).abs());
        }
    }
    let bound_f32 = if f16_large_bound {
        40_000.0f32
    } else {
        amax.max(1e-3)
    };
    let bound_arg = if f16_large_bound {
        let bits = half::f16::from_f32(bound_f32).to_bits().to_le_bytes();
        let handle = client.create_from_slice(&bits);
        // SAFETY: `handle` holds one 2-byte `f16` scalar.
        BoundScalarArgs::F16(unsafe { BufferArg::from_raw_parts(handle, 1) })
    } else {
        let handle = client.create_from_slice(&bound_f32.to_le_bytes());
        // SAFETY: `handle` holds one 4-byte `f32` scalar.
        BoundScalarArgs::F32(unsafe { BufferArg::from_raw_parts(handle, 1) })
    };
    let coarse = if f16_large_bound {
        ((half::f16::from_f32(bound_f32).to_f32() * 2.0 / 12.0) / 448.0).max(f32::MIN_POSITIVE)
    } else {
        ((bound_f32 * 2.0 / 12.0) / 448.0).max(f32::MIN_POSITIVE)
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

    let input = TestInput::builder(client.clone(), shape![total_rows, 2, total_cols])
        .dtype(element)
        .custom(values)
        .generate_without_host_data();
    let out_words = client.empty(words_len * size_of::<u32>());
    let out_scales = client.empty(scales_len * size_of::<u32>());
    // SAFETY: `out_words` and `out_scales` hold `words_len` and `scales_len` `u32` words.
    let words_arg = unsafe { BufferArg::from_raw_parts(out_words.clone(), words_len) };
    let scales_arg = unsafe { BufferArg::from_raw_parts(out_scales.clone(), scales_len) };
    case.launch_nvfp4(
        client,
        input.binding().into_tensor_arg(),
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
                            "({element:?}, {input_mode:?}, tile_order={tile_order}, f16_large={f16_large_bound}): [{r}, {col}] {deq} vs {ref_val}"
                        );
                    }
                }
            }
        }
    }
}

/// `CubeRegionSwigluNvfp4Microkernel` matches host SwiGLU + NVFP4 quantization across shared and
/// global input vector widths `1..=8`.
#[test]
fn cube_region_swiglu_nvfp4_matches_mirror_narrow_widths() {
    let Some((client, units)) = nvfp4_test_client() else {
        return;
    };
    for input_mode in [
        RegionSwigluInput::Shared,
        RegionSwigluInput::Global { width: 1 },
        RegionSwigluInput::Global { width: 2 },
        RegionSwigluInput::Global { width: 4 },
        RegionSwigluInput::Global { width: 8 },
    ] {
        assert_nvfp4_microkernel_case(&client, units, F16, input_mode, false, false);
    }
}

/// `CubeRegionSwigluNvfp4Microkernel` handles global input vector width `W > 8` (`width = 16`).
#[test]
fn cube_region_swiglu_nvfp4_matches_mirror_wide_width() {
    let Some((client, units)) = nvfp4_test_client() else {
        return;
    };
    assert_nvfp4_microkernel_case(
        &client,
        units,
        F16,
        RegionSwigluInput::Global { width: 16 },
        false,
        false,
    );
}

/// `CubeRegionSwigluNvfp4Microkernel` writes `TileOrder` layouts cleanly from `f32` inputs.
#[test]
fn cube_region_swiglu_nvfp4_matches_mirror_tile_order() {
    let Some((client, units)) = nvfp4_test_client() else {
        return;
    };
    assert_nvfp4_microkernel_case(&client, units, F32, RegionSwigluInput::Shared, true, false);
}

/// `CubeRegionSwigluNvfp4Microkernel` computes coarse scale in `f32` without overflowing an `f16`
/// bound exceeding `f16::MAX / 2`.
#[test]
fn cube_region_swiglu_nvfp4_large_f16_bound_does_not_overflow() {
    let Some((client, units)) = nvfp4_test_client() else {
        return;
    };
    assert_nvfp4_microkernel_case(&client, units, F16, RegionSwigluInput::Shared, false, true);
}
