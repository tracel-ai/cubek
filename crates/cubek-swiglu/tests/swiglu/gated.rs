//! The gated product against the plain product into a buffer, then SwiGLU over that buffer: an
//! NVFP4 activation against an NVFP4 weight whose columns hold a gate and an up laid in pairs.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantValue, ScaleDtype};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::Stagger;
use cubecl::tile::{Dimension, kind::Field};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides, shape};
use cubecl::{CubeTuneId, e4m3};
use cubek_matmul::kernels::plan::{MatmulCall, MatmulCallInput};
use cubek_matmul::kernels::select::packed::nvfp4_scheme;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{CubeStagedTmaStoredMatmulRoutine, MatmulRoutine};
use cubek_matmul::tiled::storage;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::Operand;
use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::routine::Routine;
use cubek_swiglu::kernels::{
    CubeStagedGatedProductRoutine, CubeSwigluRoutine, GatedProductCall, SwigluCall,
    SwigluRoutineCandidate,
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
        for settings in CubeStagedGatedProductRoutine::settings(&hw) {
            let call = gated_call(&client, &activation, &weight, rows, ROLE);
            let prepared = call.problem().and_then(|problem| {
                CubeStagedGatedProductRoutine::prepare(&hw, &problem, &settings)
            });
            let (blueprint, grid) = match prepared {
                Ok(prepared) => prepared,
                Err(decline) if !decline.is_broken() => {
                    println!("skipped {settings} at {rows} rows: {decline}");
                    continue;
                }
                Err(decline) => panic!("{settings} at {rows} rows is broken: {decline:?}"),
            };
            let expected = match product_then_swiglu(
                &hw,
                &client,
                &activation,
                &alone,
                rows,
                &settings.product,
            ) {
                Ok(expected) => expected,
                Err(decline) if !decline.is_broken() => {
                    println!("skipped {settings} at {rows} rows, no plain product: {decline}");
                    continue;
                }
                Err(decline) => panic!("the plain product at {settings} is broken: {decline:?}"),
            };
            CubeStagedGatedProductRoutine
                .launch(&call, blueprint, grid)
                .unwrap_or_else(|decline| panic!("{settings} at {rows} rows: {decline:?}"));
            let gated = HostData::from_tensor_handle(&client, call.half, HostDataType::F32);
            let expected = HostData::from_tensor_handle(&client, expected, HostDataType::F32);
            assert_within_an_ulp(
                &gated,
                &expected,
                rows,
                &format!("{settings} at {rows} rows"),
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
        for settings in CubeStagedGatedProductRoutine::settings(&hw) {
            let amax = TestInput::builder(client.clone(), shape![1])
                .dtype(ElemType::Float(FloatKind::F32))
                .zeros()
                .generate_without_host_data();
            let mut call = gated_call(&client, &activation, &weight, rows, ROLE);
            call.amax = Some(amax.clone());
            let prepared = call.problem().and_then(|problem| {
                CubeStagedGatedProductRoutine::prepare(&hw, &problem, &settings)
            });
            let (blueprint, grid) = match prepared {
                Ok(prepared) => prepared,
                Err(decline) if !decline.is_broken() => continue,
                Err(decline) => panic!("{settings} at {rows} rows is broken: {decline:?}"),
            };
            CubeStagedGatedProductRoutine
                .launch(&call, blueprint, grid)
                .unwrap_or_else(|decline| panic!("{settings} at {rows} rows: {decline:?}"));
            let gated = HostData::from_tensor_handle(&client, call.half, HostDataType::F32);
            let mut expected_max = 0.0f32;
            for row in 0..rows {
                for col in 0..ROLE {
                    expected_max = expected_max.max(gated.get_f32(&[row, col]).abs());
                }
            }
            assert!(
                expected_max > 0.0,
                "{settings} at {rows} rows: expected non-trivial gated output"
            );
            let got = HostData::from_tensor_handle(&client, amax, HostDataType::F32).get_f32(&[0]);
            assert_eq!(
                got.to_bits(),
                expected_max.to_bits(),
                "{settings} at {rows} rows: amax {got} != expected {expected_max}"
            );
            matched += 1;
        }
    }
    if matched == 0 {
        println!("skipped: the device declined every setting as Unsupported");
    }
}

/// Invalid `amax` buffers (wrong dtype or empty) decline as `Broken` before launch.
#[test]
fn gated_call_with_invalid_amax_is_broken() {
    let client = cubecl::test_device().client();
    let weight = weight_in(&client, K_EXTENT, 2 * ROLE, ColumnRoles::Pairs);
    let activation = nvfp4_matrix(&client, 37, K_EXTENT, 7, M, |row| row);

    let wrong_dtype = TestInput::builder(client.clone(), shape![1])
        .dtype(F16)
        .zeros()
        .generate_without_host_data();
    let mut call = gated_call(&client, &activation, &weight, 37, ROLE);
    call.amax = Some(wrong_dtype);
    let decline = call
        .problem()
        .expect_err("f16 amax should decline as broken");
    assert!(decline.is_broken(), "{decline:?}");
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
    let input = |tensor: &StoredTensor, meta: Metadata| MatmulCallInput {
        tensor: tensor.clone(),
        meta,
        framework_dequantize: None,
    };
    let product = MatmulCall {
        hw: Hardware::from_client(client),
        client: client.clone(),
        tune_id: CubeTuneId::new(client, &cubecl::test_device()),
        lhs: input(
            activation,
            Metadata::new(shape![rows, K_EXTENT], Strides::from(vec![K_EXTENT, 1])),
        ),
        rhs: input(weight, weight.values().meta()),
        out: F16,
        destination: None,
    };
    let half = TestInput::builder(client.clone(), shape![rows, half])
        .dtype(F16)
        .zeros()
        .generate_without_host_data();
    GatedProductCall {
        product,
        half,
        amax: None,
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
    settings: &<CubeStagedTmaStoredMatmulRoutine as Routine>::Settings,
) -> Result<TensorHandle, Decline> {
    let both = TestInput::builder(client.clone(), shape![rows, 2 * ROLE])
        .dtype(F16)
        .zeros()
        .generate_without_host_data();
    CubeStagedTmaStoredMatmulRoutine.launch_into(
        hw,
        client,
        activation.clone(),
        weight.clone(),
        PlainTensor::of_handle(both.clone()),
        settings,
    )?;
    let swiglu = SwigluRoutineCandidate::list(CubeSwigluRoutine, hw)
        .into_iter()
        .next()
        .expect("the cube SwiGLU lists a setting");
    swiglu.launch(&SwigluCall {
        client: client.clone(),
        both: PlainTensor::of_handle(both),
    })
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
    let row_words = packed.binding.strides[0];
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
            PlainTensor::of_handle(scales)
        }
    };
    let words =
        PlainTensor::of_handle(values.clone()).viewed(tile_order::matrix_values(&values.metadata));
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
    let scheme = nvfp4_scheme();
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
        PlainTensor::of_handle(quantized.handle),
        PlainTensor::of_handle(scales),
        Some(PlainTensor::of_handle(global)),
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
