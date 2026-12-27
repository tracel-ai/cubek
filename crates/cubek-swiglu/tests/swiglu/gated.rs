//! The gated product against the plain product into a buffer, then SwiGLU over that buffer: an
//! NVFP4 activation against an NVFP4 weight whose columns hold a gate and an up laid in pairs.

use cubecl::client::Client;
use cubecl::e4m3;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantValue, ScaleDtype};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::{ElemAlignment, Stagger};
use cubecl::tile::{Dimension, kind::Field};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides, shape};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CandidateGroup, CubeStagedMatmulRoutineSettings, CubeStagedTmaStoredMatmulRoutineSettings,
    MatmulCandidate, MatmulTensors,
};
use cubek_matmul::tiled::storage;
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::PlaneFragmentRowsAlong;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::Operand;
use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_swiglu::kernels::{
    BoundElement, GateActivation, GatedCandidate, GatedEpilogue, GatedOutput, GatedOutputFormat,
    GatedProductCall, GatedQuantizedLayout, GatedQuantizedOutput, GatedRoutineSettings, GatedSink,
    Nvfp4LayoutSpec, SwigluCall, SwigluCandidate,
};
use cubek_test_utils::{HostData, HostDataType, InputDataType, TestInput};

const F16: ElemType = ElemType::Float(FloatKind::F16);

/// A large model's hidden size: the contraction a gate/up projection runs over.
const K_EXTENT: usize = 5120;

/// One role's columns: twelve strips of eight, not a power of two.
const ROLE: usize = 4 * 8 * 3;

/// A decode step's rows, a ragged prompt's, a prompt's.
const ROWS: [usize; 3] = [1, 37, 512];

/// The tile the weight is laid in: the block-scaled step's `128 × 8`.
const TILE: (usize, usize) = (128, 8);

/// The scale a format with one for the whole matrix is built under.
const GLOBAL_SCALE: f32 = 2.;

/// Block scales with one or two mantissa bits, which the quantizer and a `ue4m3` byte hold exactly.
const MANTISSAS: [f32; 4] = [1., 1.5, 2., 3.];

/// On each case and at every setting the routine lists, the gated product writes what the plain
/// product at the same setting, into a buffer, then the SwiGLU over that buffer, write, within one
/// ULP of `f16`: the plain product reads the same weight laid alone, so the reference does not
/// rest on a plain reader of pairs. A setting the device declines as Unsupported is passed over,
/// and the test is a skip where every one is; a Broken one fails.
#[test]
fn the_gated_product_matches_the_product_then_swiglu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let weight = weight_in(&client, K_EXTENT, 2 * ROLE, ColumnRoles::Pairs);
    let alone = weight_in(&client, K_EXTENT, 2 * ROLE, ColumnRoles::Single);
    let mut matched = 0;
    for rows in ROWS {
        let activation = nvfp4_matrix(&client, rows, K_EXTENT, 3 + rows, M, |row| row);
        for candidate in GatedCandidate::staged_list(&hw) {
            let GatedRoutineSettings::Staged {
                microkernel,
                filling_planes_count,
                cube_order,
            } = candidate.settings()
            else {
                unreachable!("staged_list yields Staged settings");
            };
            let call = gated_call(&client, &activation, &weight, rows, ROLE);
            let prepared = match call
                .problem()
                .and_then(|problem| candidate.prepare(&problem))
            {
                Ok(prepared) => prepared,
                Err(decline) if !decline.is_broken() => {
                    println!("skipped {candidate} at {rows} rows: {decline}");
                    continue;
                }
                Err(decline) => panic!("{candidate} at {rows} rows is broken: {decline:?}"),
            };
            let plain_settings = CubeStagedTmaStoredMatmulRoutineSettings {
                microkernel,
                filling_planes: filling_planes_count,
                cube_order,
            };
            let expected = match product_then_swiglu(
                &hw,
                &client,
                &activation,
                &alone,
                rows,
                ROLE,
                &plain_settings,
            ) {
                Ok(expected) => expected,
                Err(decline) if !decline.is_broken() => {
                    println!("skipped {candidate} at {rows} rows, no plain product: {decline}");
                    continue;
                }
                Err(decline) => {
                    panic!("the plain product at {candidate} is broken: {decline:?}")
                }
            };
            candidate
                .launch_prepared(&call, &prepared)
                .unwrap_or_else(|decline| panic!("{candidate} at {rows} rows: {decline:?}"));
            let GatedOutput::Half { half, .. } = call.output else {
                unreachable!("gated_call builds a Half output");
            };
            let gated = HostData::from_tensor_handle(&client, half, HostDataType::F32);
            let expected = HostData::from_tensor_handle(&client, expected, HostDataType::F32);
            assert_within_an_ulp(
                &gated,
                &expected,
                rows,
                &format!("{candidate} at {rows} rows"),
            );
            matched += 1;
        }
    }
    if matched == 0 {
        println!("skipped: the device declined every setting as Unsupported");
    }
}

/// When `amax` is bound, the gated product records the exact maximum magnitude written into
/// `half` across all in-bound cells, including multi-cube overhanging row and column shapes.
#[test]
fn the_gated_product_records_exact_amax_while_gating() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let weight = weight_in(&client, K_EXTENT, 2 * ROLE, ColumnRoles::Pairs);
    let mut matched = 0;
    for rows in [1usize, 37, 65, 512] {
        let activation = nvfp4_matrix(&client, rows, K_EXTENT, 3 + rows, M, |row| row);
        for candidate in GatedCandidate::staged_list(&hw) {
            let amax = TestInput::builder(client.clone(), shape![1])
                .dtype(ElemType::Float(FloatKind::F32))
                .zeros()
                .generate_without_host_data();
            let mut call = gated_call(&client, &activation, &weight, rows, ROLE);
            if let GatedOutput::Half {
                amax: ref mut slot, ..
            } = call.output
            {
                *slot = Some(amax.clone());
            }
            let prepared = match call
                .problem()
                .and_then(|problem| candidate.prepare(&problem))
            {
                Ok(prepared) => prepared,
                Err(decline) if !decline.is_broken() => continue,
                Err(decline) => panic!("{candidate} at {rows} rows is broken: {decline:?}"),
            };
            candidate
                .launch_prepared(&call, &prepared)
                .unwrap_or_else(|decline| panic!("{candidate} at {rows} rows: {decline:?}"));
            let GatedOutput::Half { half, .. } = call.output else {
                unreachable!("gated_call builds a Half output");
            };
            let gated = HostData::from_tensor_handle(&client, half, HostDataType::F32);
            let mut expected_max = 0.0f32;
            for row in 0..rows {
                for col in 0..ROLE {
                    expected_max = expected_max.max(gated.get_f32(&[row, col]).abs());
                }
            }
            assert!(
                expected_max > 0.0,
                "{candidate} at {rows} rows: expected non-trivial gated output"
            );
            let got = HostData::from_tensor_handle(&client, amax, HostDataType::F32).get_f32(&[0]);
            assert_eq!(
                got.to_bits(),
                expected_max.to_bits(),
                "{candidate} at {rows} rows: amax {got} != expected {expected_max}"
            );
            matched += 1;
        }
    }
    if matched == 0 {
        println!("skipped: the device declined every setting as Unsupported");
    }
}

/// On a non-TMA device (or any device admitting decoded-weight region settings), a float
/// activation against an NVFP4 weight laid in pairs matches the plain staged matmul then SwiGLU
/// across every listed setting that prepares.
#[test]
fn the_gated_f16_packed_product_matches_the_product_then_swiglu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let k = 512;
    let role = 64;
    let weight = weight_in(&client, k, 2 * role, ColumnRoles::Pairs);
    let alone = weight_in(&client, k, 2 * role, ColumnRoles::Single);
    let mut matched = 0;
    for rows in [1usize, 37, 128] {
        let act_values: Vec<f32> = (0..rows * k)
            .map(|i| ((hashed(i, 19 + rows) % 200) as f32 - 100.0) / 200.0)
            .collect();
        let act_handle = TestInput::builder(client.clone(), shape![rows, k])
            .dtype(F16)
            .custom(act_values)
            .generate_without_host_data();
        let activation = StoredTensor::plain(PlainTensor::from_handle(act_handle));
        let both = TestInput::builder(client.clone(), shape![rows, 2 * role])
            .dtype(F16)
            .zeros()
            .generate_without_host_data();
        let plain_settings = CubeStagedMatmulRoutineSettings::packed_list(&hw);
        let mut plain_ok = false;
        let plain_tensors = MatmulTensors::writing_into(
            &client,
            activation.clone(),
            alone.clone(),
            PlainTensor::from_handle(both.clone()),
            MatmulRowsKind::Tiled,
        )
        .expect("plain reference tensors bind");
        for &s in &plain_settings {
            match MatmulCandidate::from_settings(hw.clone(), s.into(), CandidateGroup::Packed)
                .launch(&plain_tensors)
            {
                Ok(()) => {
                    plain_ok = true;
                    break;
                }
                Err(decline) if !decline.is_broken() => {}
                Err(decline) => {
                    panic!("the plain reference product at {s} is broken: {decline:?}");
                }
            }
        }
        if !plain_ok {
            continue;
        }
        let expected_handle =
            run_swiglu(&hw, &client, both).expect("SwiGLU launches on plain output");
        let expected = HostData::from_tensor_handle(&client, expected_handle, HostDataType::F32);
        for candidate in GatedCandidate::staged_list(&hw) {
            if matches!(
                candidate.settings(),
                GatedRoutineSettings::Staged {
                    filling_planes_count,
                    ..
                } if filling_planes_count > 0
            ) {
                continue;
            }
            let call = gated_call(&client, &activation, &weight, rows, role);
            let prepared = match call
                .problem()
                .and_then(|problem| candidate.prepare(&problem))
            {
                Ok(prepared) => prepared,
                Err(decline) if !decline.is_broken() => continue,
                Err(decline) => panic!("{candidate} at {rows} rows is broken: {decline:?}"),
            };
            candidate
                .launch_prepared(&call, &prepared)
                .unwrap_or_else(|decline| panic!("{candidate} at {rows} rows: {decline:?}"));
            let GatedOutput::Half { half, .. } = call.output else {
                unreachable!("gated_call builds a Half output");
            };
            let gated = HostData::from_tensor_handle(&client, half, HostDataType::F32);
            for row in 0..rows {
                for col in 0..role {
                    let (a, e) = (gated.get_f32(&[row, col]), expected.get_f32(&[row, col]));
                    assert!(
                        (a - e).abs() <= 2e-2 * e.abs().max(1.0),
                        "{candidate} at {rows} rows: [{row}, {col}] is {a}, expected {e}"
                    );
                }
            }
            matched += 1;
        }
    }
    if matched == 0 {
        println!("skipped: the device declined every non-TMA gated F16 x packed setting");
    }
}

/// `GatedCandidate` shuffle schedules over an `f16` activation and paired NVFP4 tile-order weight
/// matches an exact `f32` CPU reference across `b ∈ {1, 5, 8, 16, 25, 32}`, both `Swiglu` and
/// `SwigluAmax` sinks, and both uncapped and persistent (`cubes_per_worker = 2`) schedules.
#[test]
fn cube_shuffle_gated_product_matches_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let k = 512usize;
    let role = 64usize;
    let weight = weight_in(&client, k, 2 * role, ColumnRoles::Pairs);
    let candidates: Vec<_> = GatedCandidate::shuffle_list(&hw)
        .into_iter()
        .filter(|c| {
            matches!(
                c.settings(),
                GatedRoutineSettings::Shuffle {
                    cubes_per_worker_count,
                    ..
                } if matches!(
                    cubes_per_worker_count.map(core::num::NonZeroUsize::get),
                    None | Some(2)
                )
            )
        })
        .collect();

    let weight_f32: Vec<f32> = (0..(2 * role) * k)
        .map(|i| GLOBAL_SCALE * exact_value(i, 16, 7))
        .collect();
    let mut matched = 0usize;

    for rows in [1usize, 5, 8, 16, 25, 32] {
        // Exact binary fractions in f16 so host reference and device activation agree bit-for-bit.
        let act_values: Vec<f32> = (0..rows * k)
            .map(|i| ((hashed(i, 29 + rows) % 16) as f32 - 8.0) / 16.0)
            .collect();
        let act_handle = TestInput::builder(client.clone(), shape![rows, k])
            .dtype(F16)
            .custom(act_values.clone())
            .generate_without_host_data();
        let activation = StoredTensor::plain(PlainTensor::from_handle(act_handle));
        let expected = cpu_gated_reference(&act_values, &weight_f32, rows, role, k);

        for with_amax in [false, true] {
            for candidate in &candidates {
                let amax = with_amax.then(|| {
                    TestInput::builder(client.clone(), shape![1])
                        .dtype(ElemType::Float(FloatKind::F32))
                        .zeros()
                        .generate_without_host_data()
                });
                let mut call = gated_call(&client, &activation, &weight, rows, role);
                if let GatedOutput::Half {
                    amax: ref mut slot, ..
                } = call.output
                {
                    *slot = amax.clone();
                }
                let prepared = match call
                    .problem()
                    .and_then(|problem| candidate.prepare(&problem))
                {
                    Ok(prepared) => prepared,
                    Err(decline) if !decline.is_broken() => continue,
                    Err(decline) => {
                        panic!("{candidate} (b={rows}, amax={with_amax}) is broken: {decline:?}")
                    }
                };
                candidate
                    .launch_prepared(&call, &prepared)
                    .unwrap_or_else(|decline| {
                        panic!("{candidate} (b={rows}, amax={with_amax}): {decline:?}")
                    });
                let GatedOutput::Half { half, .. } = call.output else {
                    unreachable!("gated_call builds a Half output");
                };
                let gated = HostData::from_tensor_handle(&client, half, HostDataType::F32);
                let mut expected_max = 0.0f32;
                for row in 0..rows {
                    for col in 0..role {
                        let actual = gated.get_f32(&[row, col]);
                        let ref_val = expected[row * role + col];
                        expected_max = expected_max.max(actual.abs());
                        assert!(
                            (actual - ref_val).abs() <= 2e-2 * ref_val.abs().max(1.0),
                            "{candidate} (b={rows}, amax={with_amax}): [{row}, {col}] is {actual}, expected {ref_val}"
                        );
                    }
                }
                if let Some(amax) = amax {
                    assert!(
                        expected_max > 0.0,
                        "{candidate} (b={rows}): expected non-trivial gated output"
                    );
                    let got = HostData::from_tensor_handle(&client, amax, HostDataType::F32)
                        .get_f32(&[0]);
                    assert_eq!(
                        got.to_bits(),
                        expected_max.to_bits(),
                        "{candidate} (b={rows}): amax {got} != expected {expected_max}"
                    );
                }
                matched += 1;
            }
        }
    }

    if matched == 0 {
        println!("skipped: the device declined every cube-shuffle gated setting as Unsupported");
    }
}

/// Targeted dual-role NVFP4 check covering `1×1` (`Descent::Here`), `2×2` (`Rows::N`), and `1×2`
/// (`Rows::M`) fragment grids with distinct non-symmetric gate and up weights, across both
/// non-persistent and persistent (`cubes_per_worker = 2`) launches.
#[test]
fn cube_shuffle_dual_role_nvfp4_fragment_grids_match_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let k = 512usize;
    let cases = [
        (4usize, 16usize, 1usize, 1usize, PlaneFragmentRowsAlong::N),
        (16usize, 32usize, 2usize, 2usize, PlaneFragmentRowsAlong::N),
        (8usize, 16usize, 1usize, 2usize, PlaneFragmentRowsAlong::M),
    ];
    let mut matched = 0usize;

    for (rows, role, along_m, along_n, rows_along) in cases {
        let weight = weight_in(&client, k, 2 * role, ColumnRoles::Pairs);
        let weight_f32: Vec<f32> = (0..(2 * role) * k)
            .map(|i| GLOBAL_SCALE * exact_value(i, 16, 7))
            .collect();
        let act_values: Vec<f32> = (0..rows * k)
            .map(|i| ((hashed(i, 41 + rows + role) % 16) as f32 - 8.0) / 16.0)
            .collect();
        let act_handle = TestInput::builder(client.clone(), shape![rows, k])
            .dtype(F16)
            .custom(act_values.clone())
            .generate_without_host_data();
        let activation = StoredTensor::plain(PlainTensor::from_handle(act_handle));
        let expected = cpu_gated_reference(&act_values, &weight_f32, rows, role, k);

        for cubes_per_worker in [None, core::num::NonZeroUsize::new(2)] {
            let setting = GatedRoutineSettings::shuffle(
                CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    along_m, along_n, 8, 4, rows_along,
                ),
                cubes_per_worker,
            );
            let candidate = GatedCandidate::new(setting, &hw);
            let call = gated_call(&client, &activation, &weight, rows, role);
            let prepared = match call
                .problem()
                .and_then(|problem| candidate.prepare(&problem))
            {
                Ok(prepared) => prepared,
                Err(decline) if !decline.is_broken() => continue,
                Err(decline) => panic!("{candidate} (m={rows}, n={role}) is broken: {decline:?}"),
            };
            candidate
                .launch_prepared(&call, &prepared)
                .unwrap_or_else(|decline| {
                    panic!("{candidate} (m={rows}, n={role}) failed launch: {decline:?}")
                });
            let GatedOutput::Half { half, .. } = call.output else {
                unreachable!("gated_call builds a Half output");
            };
            let gated = HostData::from_tensor_handle(&client, half, HostDataType::F32);
            for row in 0..rows {
                for col in 0..role {
                    let actual = gated.get_f32(&[row, col]);
                    let ref_val = expected[row * role + col];
                    assert!(
                        (actual - ref_val).abs() <= 2e-2 * ref_val.abs().max(1.0),
                        "{candidate} (m={rows}, n={role}): [{row}, {col}] is {actual}, expected {ref_val}"
                    );
                }
            }
            matched += 1;
        }
    }

    if matched == 0 {
        println!("skipped: the device declined every dual-role NVFP4 fragment grid as Unsupported");
    }
}

mod direct_buffer_sink {
    use cubecl::tile::launch::{Destination, DestinationLaunch};
    use cubecl::tile::{Partitioning, Tile, TileTensor, TileTensorLaunch};
    use cubecl::{self as cubecl, cube, prelude::*};

    /// Minimal [`DestinationLaunch`] sink writing directly into a caller-bound `TileTensorLaunch`
    /// constructed from `Unbound`.
    pub struct DirectBufferSink;

    #[cube]
    impl Destination for DirectBufferSink {
        type Arg<E: Numeric> = TileTensor<'static>;
        type Served<E: Numeric> = Tile;

        fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
            arg.tile_mut(partitioning)
        }
    }

    impl DestinationLaunch for DirectBufferSink {
        type Operand = TileTensorLaunch;

        fn arg<E: Numeric>(operand: Self::Operand) -> TileTensorLaunch {
            operand
        }
    }
}

/// `GatedCandidate::prepare_sink_unbound` prepares a `GatedProductSink` for float SwiGLU and
/// writes the same result through `SinkLaunch::launch` as a direct gated launch.
#[test]
fn gated_product_sink_matches_direct_launch() {
    use cubecl::tile::TileTensorLaunch;
    use cubecl::tile::launch::SinkLaunch;
    use cubek_std::sink::SinkContract;
    use direct_buffer_sink::DirectBufferSink;

    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let k = 512usize;
    let role = 64usize;
    let rows = 8usize;
    let weight = weight_in(&client, k, 2 * role, ColumnRoles::Pairs);
    let act_values: Vec<f32> = (0..rows * k)
        .map(|i| ((hashed(i, 73) % 16) as f32 - 8.0) / 16.0)
        .collect();
    let act_handle = TestInput::builder(client.clone(), shape![rows, k])
        .dtype(F16)
        .custom(act_values)
        .generate_without_host_data();
    let activation = StoredTensor::plain(PlainTensor::from_handle(act_handle));

    let mut tested_staged = false;
    let mut tested_shuffle = false;
    for candidate in GatedCandidate::list(&hw) {
        let is_staged = matches!(candidate.settings(), GatedRoutineSettings::Staged { .. });
        if (is_staged && tested_staged) || (!is_staged && tested_shuffle) {
            continue;
        }
        let sink = match candidate.prepare_sink_unbound(
            &client,
            activation.clone(),
            weight.clone(),
            F16,
            SinkContract::default(),
        ) {
            Ok(sink) => sink,
            Err(decline) if !decline.is_broken() => continue,
            Err(decline) => panic!("{candidate} sink prepare is broken: {decline:?}"),
        };
        assert_eq!(sink.elements(), rows * role);
        let direct_call = gated_call(&client, &activation, &weight, rows, role);
        candidate
            .launch(&direct_call)
            .unwrap_or_else(|decline| panic!("{candidate} direct launch failed: {decline:?}"));
        let GatedOutput::Half { half: direct, .. } = direct_call.output else {
            unreachable!("gated_call builds Half output");
        };
        let sink_out = TestInput::builder(client.clone(), shape![rows, role])
            .dtype(F16)
            .zeros()
            .generate_without_host_data();
        let mut binding = PlainTensor::from_handle(sink_out.clone()).binding().clone();
        sink.launch::<DirectBufferSink>(|unbound| {
            binding.shape = unbound.geometry.shape().iter().copied().collect();
            binding.strides = unbound.geometry.strides().iter().copied().collect();
            TileTensorLaunch::new(
                binding.into_tensor_arg(),
                F16,
                unbound.vector_value_count,
                unbound.spec,
            )
        });
        let expected = HostData::from_tensor_handle(&client, direct, HostDataType::F32);
        let actual = HostData::from_tensor_handle(&client, sink_out, HostDataType::F32);
        for row in 0..rows {
            for col in 0..role {
                assert_eq!(
                    actual.get_f32(&[row, col]).to_bits(),
                    expected.get_f32(&[row, col]).to_bits(),
                    "{candidate}: sink output [{row}, {col}] differs from direct launch"
                );
            }
        }
        if is_staged {
            tested_staged = true;
        } else {
            tested_shuffle = true;
        }
        if tested_staged && tested_shuffle {
            break;
        }
    }
    if !tested_staged && !tested_shuffle {
        println!("skipped: the device declined every gated sink candidate as Unsupported");
    }
}

/// CPU `f32` reference for `silu(act · gate) * (act · up)` where `weight` is stored as `[2 * role, k]`.
fn cpu_gated_reference(
    act: &[f32],
    weight: &[f32],
    rows: usize,
    role: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * role];
    for row in 0..rows {
        let a_row = &act[row * k..(row + 1) * k];
        for col in 0..role {
            let gate_row = &weight[col * k..(col + 1) * k];
            let up_row = &weight[(role + col) * k..(role + col + 1) * k];
            let mut gate = 0.0f32;
            let mut up = 0.0f32;
            for kk in 0..k {
                let a = a_row[kk];
                gate += a * gate_row[kk];
                up += a * up_row[kk];
            }
            let silu = gate / (1.0 + (-gate).exp());
            out[row * role + col] = silu * up;
        }
    }
    out
}

/// Each cell of `actual` within one `f16` ULP of `expected`'s.
fn assert_within_an_ulp(actual: &HostData, expected: &HostData, rows: usize, case: &str) {
    for row in 0..rows {
        for column in 0..ROLE {
            let (a, e) = (
                actual.get_f32(&[row, column]),
                expected.get_f32(&[row, column]),
            );
            let ulp = (e.abs().max(f32::MIN_POSITIVE)).log2().floor().max(-14.) - 10.;
            assert!(
                (a - e).abs() <= 2f32.powf(ulp),
                "{case}: [{row}, {column}] is {a}, the product then SwiGLU {e}"
            );
        }
    }
}

/// The gated call of `activation` against `weight`, writing a zeroed half `[rows, half]`.
fn gated_call(
    client: &Client,
    activation: &StoredTensor,
    weight: &StoredTensor,
    rows: usize,
    half: usize,
) -> GatedProductCall {
    let half = TestInput::builder(client.clone(), shape![rows, half])
        .dtype(F16)
        .zeros()
        .generate_without_host_data();
    GatedProductCall {
        client: client.clone(),
        hw: Hardware::from_client(client),
        lhs: activation.clone(),
        rhs: weight.clone(),
        out: F16,
        output: GatedOutput::Half { half, amax: None },
    }
}

/// The plain product at `settings` into a buffer, then the SwiGLU over it: the half the gated
/// product is held to.
fn product_then_swiglu(
    hw: &Hardware,
    client: &Client,
    activation: &StoredTensor,
    weight: &StoredTensor,
    rows: usize,
    role: usize,
    settings: &CubeStagedTmaStoredMatmulRoutineSettings,
) -> Result<TensorHandle, Decline> {
    let both = TestInput::builder(client.clone(), shape![rows, 2 * role])
        .dtype(F16)
        .zeros()
        .generate_without_host_data();
    let tensors = MatmulTensors::writing_into(
        client,
        activation.clone(),
        weight.clone(),
        PlainTensor::from_handle(both.clone()),
        MatmulRowsKind::Tiled,
    )?;
    MatmulCandidate::from_settings(hw.clone(), (*settings).into(), CandidateGroup::Either)
        .launch(&tensors)?;
    run_swiglu(hw, client, both)
}

fn run_swiglu(hw: &Hardware, client: &Client, both: TensorHandle) -> Result<TensorHandle, Decline> {
    let swiglu = SwigluCandidate::list(hw)
        .into_iter()
        .next()
        .expect("SwiGLU lists a candidate");
    swiglu.launch(&SwigluCall {
        client: client.clone(),
        both: PlainTensor::from_handle(both),
    })
}

/// Fused gated product + SwiGLU + NVFP4 quantization matches unfused product -> SwiGLU -> NVFP4
/// quantization on `Rows` layouts across ragged decode/prefill and aligned row counts.
#[test]
fn the_gated_nvfp4_rows_product_matches_product_swiglu_then_quantize() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let n_half = 256usize;
    let weight = weight_in(&client, K_EXTENT, 2 * n_half, ColumnRoles::Pairs);
    let alone = weight_in(&client, K_EXTENT, 2 * n_half, ColumnRoles::Single);
    let mut matched = 0usize;

    for rows in [1usize, 37, 64] {
        let activation = nvfp4_matrix(&client, rows, K_EXTENT, 11 + rows, M, |row| row);
        let layout = Nvfp4LayoutSpec::dense_rows(rows, n_half);
        let words_len = rows * (n_half / 8);
        let scales_len = rows * (n_half / 64);
        matched += check_gated_nvfp4_case(
            &hw,
            &client,
            &activation,
            &weight,
            &alone,
            rows,
            n_half,
            layout,
            words_len,
            scales_len,
        );
    }

    if matched == 0 {
        println!(
            "skipped: the device declined every fused gated NVFP4 Rows setting as Unsupported"
        );
    }
}

/// Fused gated product + SwiGLU + NVFP4 quantization matches unfused product -> SwiGLU -> NVFP4
/// quantization on staggered `TileOrder (128, 16)` layouts.
#[test]
fn the_gated_nvfp4_tile_order_product_matches_product_swiglu_then_quantize() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let n_half = 256usize;
    let weight = weight_in(&client, K_EXTENT, 2 * n_half, ColumnRoles::Pairs);
    let alone = weight_in(&client, K_EXTENT, 2 * n_half, ColumnRoles::Single);

    let rows = 64usize;
    let activation = nvfp4_matrix(&client, rows, K_EXTENT, 99, M, |row| row);
    let (layout, words_len, scales_len) = tile_order_layout(&hw, rows, n_half);
    let matched = check_gated_nvfp4_case(
        &hw,
        &client,
        &activation,
        &weight,
        &alone,
        rows,
        n_half,
        layout,
        words_len,
        scales_len,
    );

    if matched == 0 {
        println!(
            "skipped: the device declined every fused gated NVFP4 TileOrder setting as Unsupported"
        );
    }
}

/// The staggered `TileOrder (128, 16)` layout of an NVFP4 output `[rows, n_half]`, with the words
/// and the block-scale words it spans.
fn tile_order_layout(hw: &Hardware, rows: usize, n_half: usize) -> (Nvfp4LayoutSpec, usize, usize) {
    let scheme = tile_order::nvfp4_scheme();
    let byte_bits = u8::BITS as usize;
    let transaction =
        Stagger::new(hw.transaction_bytes() * byte_bits, byte_bits).expect("bytes divide it");
    let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 16))
        .expect("NVFP4 tile order")
        .staggered(transaction)
        .for_matrix(n_half, rows);
    let words_meta = order.words_in_tiles(n_half, rows);
    let scales_meta = order.scale_words_in_tiles(n_half, rows);
    let strip_words = words_meta.strides()[0];
    let strip_scale_words = scales_meta.strides()[0];
    let strips = rows / 16;
    let layout = Nvfp4LayoutSpec::TileOrder {
        rows,
        n_half,
        tile_k: 128,
        tile_rows: 16,
        strip_words,
        strip_scale_words,
    };
    (layout, strips * strip_words, strips * strip_scale_words)
}

/// A call's problem states the output the call writes: a half at its own alignment and start,
/// recording `amax` where the call binds a buffer for it, or NVFP4 in its layout's order, with no
/// alignment and no `amax`.
#[test]
fn a_call_problem_states_the_output_the_call_writes() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (rows, n_half) = (64, 256);
    let weight = weight_in(&client, K_EXTENT, 2 * n_half, ColumnRoles::Pairs);
    let activation = nvfp4_matrix(&client, rows, K_EXTENT, 5, M, |row| row);
    for (output, epilogue) in outputs_of_each_kind(&client, &hw, rows, n_half) {
        let call = GatedProductCall {
            output,
            ..gated_call(&client, &activation, &weight, rows, n_half)
        };
        let problem = call.problem().expect("a packed weight in pairs");
        assert_eq!(problem.epilogue, epilogue);
    }
}

/// A call's key names the sink its problem drains into, whatever the output it writes: the sink
/// a race keys the call under is the one each blueprint prepared from its problem is built for.
#[test]
fn a_call_key_names_the_sink_its_problem_drains_into() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (rows, n_half) = (64, 256);
    let weight = weight_in(&client, K_EXTENT, 2 * n_half, ColumnRoles::Pairs);
    let activation = nvfp4_matrix(&client, rows, K_EXTENT, 5, M, |row| row);
    for (output, _) in outputs_of_each_kind(&client, &hw, rows, n_half) {
        let call = GatedProductCall {
            output,
            ..gated_call(&client, &activation, &weight, rows, n_half)
        };
        let problem = call.problem().expect("a packed weight in pairs");
        let key = call.key().expect("a half or NVFP4");
        assert_eq!(GatedSink::try_from(&problem.epilogue), Ok(key.sink));
    }
}

/// An output `[rows, n_half]` of each kind, each beside the epilogue a call writing it states:
/// a dense half without and with `amax`, and NVFP4 in rows and in tile order.
fn outputs_of_each_kind(
    client: &Client,
    hw: &Hardware,
    rows: usize,
    n_half: usize,
) -> [(GatedOutput, GatedEpilogue); 4] {
    let half = || {
        TestInput::builder(client.clone(), shape![rows, n_half])
            .dtype(F16)
            .zeros()
            .generate_without_host_data()
    };
    let amax = TestInput::builder(client.clone(), shape![1])
        .dtype(ElemType::Float(FloatKind::F32))
        .zeros()
        .generate_without_host_data();
    let dense = GatedOutputFormat::Float {
        alignment: ElemAlignment::dense_rows(n_half),
        start_bytes: 0,
    };
    let rows_layout = Nvfp4LayoutSpec::dense_rows(rows, n_half);
    let rows_words = (rows_layout.min_words(), rows_layout.min_scale_words());
    let (Some(words_len), Some(scales_len)) = rows_words else {
        panic!("a dense NVFP4 output of {rows} rows by {n_half} columns has a size");
    };
    let (tile_layout, tile_words_len, tile_scales_len) = tile_order_layout(hw, rows, n_half);
    let epilogue = |amax, output| GatedEpilogue {
        activation: GateActivation::Silu,
        amax,
        output,
    };
    let nvfp4 = |layout| GatedOutputFormat::Quantized {
        scheme: QuantScheme::nvfp4(),
        layout,
    };
    [
        (
            GatedOutput::Half {
                half: half(),
                amax: None,
            },
            epilogue(false, dense),
        ),
        (
            GatedOutput::Half {
                half: half(),
                amax: Some(amax),
            },
            epilogue(true, dense),
        ),
        (
            nvfp4_output(client, rows_layout, words_len, scales_len),
            epilogue(false, nvfp4(GatedQuantizedLayout::Rows)),
        ),
        (
            nvfp4_output(client, tile_layout, tile_words_len, tile_scales_len),
            epilogue(
                false,
                nvfp4(GatedQuantizedLayout::TileOrder {
                    tile_k: 128,
                    tile_rows: 16,
                }),
            ),
        ),
    ]
}

/// An NVFP4 output in `layout`, its buffers `words_len` and `scales_len` words long, its bound an
/// `f32` of one.
fn nvfp4_output(
    client: &Client,
    layout: Nvfp4LayoutSpec,
    words_len: usize,
    scales_len: usize,
) -> GatedOutput {
    GatedOutput::Quantized(GatedQuantizedOutput {
        scheme: QuantScheme::nvfp4(),
        out_words: client.empty(words_len * size_of::<u32>()),
        out_words_len: words_len,
        out_scales: client.empty(scales_len * size_of::<u32>()),
        out_scales_len: scales_len,
        out_global_scale: client.empty(size_of::<f32>()),
        bound: client.create_from_slice(&1f32.to_le_bytes()),
        bound_elem: BoundElement::F32,
        layout,
    })
}

#[allow(clippy::too_many_arguments)]
fn check_gated_nvfp4_case(
    hw: &Hardware,
    client: &Client,
    activation: &StoredTensor,
    weight: &StoredTensor,
    alone: &StoredTensor,
    rows: usize,
    n_half: usize,
    layout: Nvfp4LayoutSpec,
    words_len: usize,
    scales_len: usize,
) -> usize {
    let mut matched = 0usize;
    for candidate in GatedCandidate::staged_list(hw) {
        let GatedRoutineSettings::Staged {
            microkernel,
            filling_planes_count,
            cube_order,
        } = candidate.settings()
        else {
            unreachable!("staged_list yields Staged settings");
        };
        let plain_settings = CubeStagedTmaStoredMatmulRoutineSettings {
            microkernel,
            filling_planes: filling_planes_count,
            cube_order,
        };
        let expected =
            match product_then_swiglu(hw, client, activation, alone, rows, n_half, &plain_settings)
            {
                Ok(expected) => expected,
                Err(decline) if !decline.is_broken() => continue,
                Err(decline) => panic!("plain product at {candidate} is broken: {decline:?}"),
            };
        let expected_host = HostData::from_tensor_handle(client, expected, HostDataType::F32);
        let mut bound_val = 0.0f32;
        for r in 0..rows {
            for c in 0..n_half {
                bound_val = bound_val.max(expected_host.get_f32(&[r, c]).abs());
            }
        }
        let bound_val = bound_val.max(1e-3);
        let bound_handle = client.create_from_slice(&bound_val.to_le_bytes());
        let out_words = client.empty(words_len * size_of::<u32>());
        let out_scales = client.empty(scales_len * size_of::<u32>());
        let out_global = client.empty(size_of::<f32>());
        let call = GatedProductCall {
            hw: hw.clone(),
            client: client.clone(),
            lhs: activation.clone(),
            rhs: weight.clone(),
            out: F16,
            output: GatedOutput::Quantized(GatedQuantizedOutput {
                scheme: QuantScheme::nvfp4(),
                out_words: out_words.clone(),
                out_words_len: words_len,
                out_scales: out_scales.clone(),
                out_scales_len: scales_len,
                out_global_scale: out_global.clone(),
                bound: bound_handle,
                bound_elem: BoundElement::F32,
                layout,
            }),
        };
        let prepared = match call
            .problem()
            .and_then(|problem| candidate.prepare(&problem))
        {
            Ok(prepared) => prepared,
            Err(decline) if !decline.is_broken() => continue,
            Err(decline) => panic!("{candidate} ({layout:?}) is broken: {decline:?}"),
        };
        candidate
            .launch_prepared(&call, &prepared)
            .unwrap_or_else(|decline| panic!("{candidate} ({layout:?}): {decline:?}"));

        let global_bytes = client.read_one(out_global).expect("read global scale");
        let actual_global = f32::from_le_bytes(global_bytes[..4].try_into().unwrap());
        let expected_global = ((bound_val * 2.0 / 12.0) / 448.0).max(f32::MIN_POSITIVE);
        assert!(
            (actual_global - expected_global).abs() <= expected_global * 1e-5 + 1e-7,
            "{candidate}: global scale {actual_global} vs {expected_global}"
        );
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
        verify_nvfp4_output(
            &expected_host,
            &words,
            &scales,
            actual_global,
            layout,
            &format!("{candidate} ({layout:?})"),
        );
        matched += 1;
    }
    matched
}

fn verify_nvfp4_output(
    expected: &HostData,
    words: &[u32],
    scales: &[u32],
    global_scale: f32,
    layout: Nvfp4LayoutSpec,
    case: &str,
) {
    const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let (rows, n_half) = (layout.rows(), layout.n_half());
    for r in 0..rows {
        for k_group in 0..(n_half / 64) {
            let k_start = k_group * 64;
            let scale_idx = match layout {
                Nvfp4LayoutSpec::Rows {
                    row_scale_words, ..
                } => r * row_scale_words + k_group,
                Nvfp4LayoutSpec::TileOrder {
                    tile_k,
                    tile_rows,
                    strip_scale_words,
                    ..
                } => {
                    let strip = r / tile_rows;
                    let r_in = r % tile_rows;
                    let k_tile = k_start / tile_k;
                    let group_in_tile = (k_start % tile_k) / 64;
                    strip * strip_scale_words
                        + k_tile * tile_rows * (tile_k / 64)
                        + r_in * (tile_k / 64)
                        + group_in_tile
                }
            };
            let packed_scales = scales[scale_idx];
            for blk in 0..4usize {
                let actual_byte = ((packed_scales >> (blk * 8)) & 0xFF) as u8;
                let actual_inner = e4m3::from_bits(actual_byte).to_f32();
                let effective = actual_inner * global_scale;

                let mut blk_max = 0.0f32;
                for i in 0..16usize {
                    blk_max = blk_max.max(expected.get_f32(&[r, k_start + blk * 16 + i]).abs());
                }
                let wanted_rel = (blk_max * 2.0 / 12.0) / global_scale;
                let ref_inner = ScaleDtype::UE4M3.round_up(wanted_rel);
                let scale_tol = (ref_inner * 0.15).max(e4m3::from_bits(1).to_f32() * 2.0);
                assert!(
                    (actual_inner - ref_inner).abs() <= scale_tol,
                    "{case}: [{r}, blk {}] scale {actual_inner} vs {ref_inner}",
                    k_group * 4 + blk
                );

                for half_blk in 0..2usize {
                    let lane = blk * 2 + half_blk;
                    let word_idx = match layout {
                        Nvfp4LayoutSpec::Rows { row_words, .. } => {
                            r * row_words + k_start / 8 + lane
                        }
                        Nvfp4LayoutSpec::TileOrder {
                            tile_k,
                            tile_rows,
                            strip_words,
                            ..
                        } => {
                            let strip = r / tile_rows;
                            let r_in = r % tile_rows;
                            let k_tile = k_start / tile_k;
                            let group_in_tile = (k_start % tile_k) / 64;
                            strip * strip_words
                                + k_tile * tile_rows * (tile_k / 8)
                                + r_in * (tile_k / 8)
                                + group_in_tile * 8
                                + lane
                        }
                    };
                    let word = words[word_idx];
                    for elem in 0..8usize {
                        let col = k_start + lane * 8 + elem;
                        let nibble = ((word >> (elem * 4)) & 0xF) as usize;
                        let mag = E2M1_MAG[nibble & 0x7];
                        let deq = if (nibble & 0x8) != 0 { -mag } else { mag } * effective;
                        let ref_val = expected.get_f32(&[r, col]);
                        let tol = effective.max(1e-6) * 2.0 + ref_val.abs() * 1e-2 + 1e-4;
                        assert!(
                            (deq - ref_val).abs() <= tol,
                            "{case}: [{r}, {col}] dequantized {deq} vs ref {ref_val} (eff={effective})"
                        );
                    }
                }
            }
        }
    }
}

/// An NVFP4 `[k, n]` weight, the first half of its columns a gate and the second an up, laid in
/// tile order in `roles`, its strips staggered where that pads them, as a writer lays a weight for
/// this device's readers.
///
/// In pairs, stored strip `2·jt + s` is strip `jt` of role `s`, padded as the single order pads
/// its strips: the words are those of the matrix whose rows are the strips in that order, laid
/// alone, and stated in pairs, which a relayout of four dimensions would otherwise state; their
/// scales likewise.
fn weight_in(client: &Client, k: usize, n: usize, roles: ColumnRoles) -> StoredTensor {
    let seed = 7;
    let scheme = tile_order::nvfp4_scheme();
    let hw = Hardware::from_client(client);
    let byte_bits = u8::BITS as usize;
    let transaction =
        Stagger::new(hw.transaction_bytes() * byte_bits, byte_bits).expect("bytes divide it");
    let alone = TileOrder::laid(&scheme, TileWords::RowByRow, TILE)
        .expect("NVFP4 is tile order")
        .staggered(transaction)
        .for_matrix(k, n);
    let order = alone.in_roles(roles);
    let word = ElemType::UInt(UIntKind::U32);
    let words_per_load = hw.load_values(word);
    let blocks = k / order.block();
    let relayout = |source: TensorBinding, dimensions: &[Dimension], field, storage| {
        storage::tile(client, source, dimensions, word, Some(field), storage)
            .unwrap_or_else(|err| panic!("the weight lays out in tile order: {err:?}"))
    };
    let matrix = nvfp4_matrix(client, n, k, seed, N, |row| row);
    let (_, tile_rows) = TILE;
    let stored = match roles {
        ColumnRoles::Single => matrix.clone(),
        ColumnRoles::Pairs => nvfp4_matrix(client, n, k, seed, N, |row| {
            let (strip, within) = (row / tile_rows, row % tile_rows);
            (strip % 2) * (n / 2) + (strip / 2) * tile_rows + within
        }),
    };
    let packed = stored.values();
    let row_words = packed.binding().strides[0];
    let values = packed.bound_as(Metadata::new(
        Shape::from(vec![n, blocks, order.block()]),
        Strides::from(vec![row_words * scheme.num_quants(), order.block(), 1]),
    ));
    let mut values = relayout(
        values,
        &alone.values_dimensions(N),
        Field::from(scheme.value),
        alone.values_storage(N, words_per_load),
    );
    assert_eq!(
        *values.metadata,
        alone.kernel_values_read(k, (N, n), words_per_load),
        "the words should be laid as the single order states them"
    );
    *values.metadata = order.kernel_values_read(k, (N, n), words_per_load);
    // The scales in tiles of their own the same way: those of the matrix whose rows are the
    // strips in stored order, laid alone, then stated in pairs, as the words are. Kept in rows,
    // they stay the weight's own.
    let block_scales = |matrix: &StoredTensor| {
        matrix
            .scales()
            .next()
            .expect("a block-scaled matrix")
            .clone()
    };
    let rows_a_read = order.rows_a_load(N, words_per_load);
    let scales = match alone.scales_storage(N, rows_a_read) {
        None => block_scales(&matrix),
        Some(storage) => {
            let mut scales = relayout(
                block_scales(&stored).bound_as(Metadata::new(
                    Shape::from(vec![n, blocks]),
                    Strides::from(vec![blocks, 1]),
                )),
                &alone.scales_dimensions(N),
                Field::of_scale(ScaleDtype::UE4M3),
                storage,
            );
            assert_eq!(
                Some(*scales.metadata.clone()),
                alone.kernel_scales_read(k, (N, n), rows_a_read),
                "the scales should be laid as the single order states them"
            );
            *scales.metadata = order
                .kernel_scales_read(k, (N, n), rows_a_read)
                .expect("scales in tiles of their own");
            PlainTensor::from_handle(scales)
        }
    };
    let words = PlainTensor::from_handle(values.clone())
        .viewed(tile_order::matrix_values(&values.metadata));
    let sized = [(K, k), (N, n)];
    let operand = Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 blocks k");
    let tiles = StoredTensor::read_in_tiles(&hw, sized, operand, &words.meta())
        .expect("a matrix laid in tile order reads in its tiles");
    assert_eq!(
        tiles.order, order,
        "the words should read back in the order laid"
    );
    StoredTensor::new(
        words,
        scales,
        matrix.scales().nth(1).cloned(),
        scheme,
        K,
        Some(tiles),
        sized,
    )
}

/// An NVFP4 matrix of `rows` rows `across` `k`, its words in rows along `k`, holding values the
/// quantizer reads back exactly: its row `r` holds the values of row `row_of(r)` of the matrix
/// `seed` draws.
fn nvfp4_matrix(
    client: &Client,
    rows: usize,
    k: usize,
    seed: usize,
    across: Dimension,
    row_of: impl Fn(usize) -> usize,
) -> StoredTensor {
    let scheme = tile_order::nvfp4_row_scheme();
    let block = 16;
    let quantized = TestInput::builder(client.clone(), Shape::from(vec![rows, k]))
        .dtype(InputDataType::Quantized(
            QuantScheme::default()
                .with_value(scheme.value)
                .with_levels([BlockScale::per_block([block as u8], ScaleDtype::F32)])
                .with_store(scheme.store),
        ))
        .custom(
            (0..rows * k)
                .map(|i| exact_value(row_of(i / k) * k + i % k, block, seed))
                .collect(),
        )
        .generate_test_tensor();
    let scales = quantized.quantization.expect("a quantized tensor").scale;
    let host = HostData::from_tensor_handle(client, scales, HostDataType::F32);
    let blocks = k / block;
    let bytes: Vec<u8> = (0..rows * blocks)
        .map(|i| e4m3::from_f32(host.get_f32(&[i / blocks, i % blocks])).to_bits())
        .collect();
    let scales = TensorHandle::new_contiguous(
        Shape::from(vec![rows, blocks]),
        client.create_from_slice(&bytes),
        ElemType::from_scale_dtype(ScaleDtype::UE4M3),
    );
    let global = TensorHandle::new_contiguous(
        Shape::from(vec![1, 1]),
        client.create_from_slice(&GLOBAL_SCALE.to_le_bytes()),
        ElemType::Float(FloatKind::F32),
    );
    StoredTensor::new(
        PlainTensor::from_handle(quantized.handle),
        PlainTensor::from_handle(scales),
        Some(PlainTensor::from_handle(global)),
        scheme,
        K,
        None,
        [(across, rows), (K, k)],
    )
}

/// Value `i` of values in blocks of `block`, each block holding its peak and E2M1 codes under its
/// own scale, so the quantizer rounds nothing.
fn exact_value(i: usize, block: usize, seed: usize) -> f32 {
    let codes = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let peak = QuantValue::E2M1.range().1;
    let headroom = peak.log2().ceil() as i32 + 2;
    let (block_at, within) = (i / block, i % block);
    let h = hashed(block_at, seed);
    let scale = MANTISSAS[h % 4] * 2f32.powi(-headroom - ((h / 4) % 3) as i32);
    let pick = hashed(i, seed) % (2 * codes.len());
    let code = match within {
        0 => peak,
        _ if pick < codes.len() => codes[pick],
        _ => -codes[pick - codes.len()],
    };
    code * scale
}

/// A well-mixed number from `i` and `seed`.
fn hashed(i: usize, seed: usize) -> usize {
    let mut x = (i as u64) ^ ((seed as u64) << 32);
    x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (x ^ (x >> 32)) as usize
}
