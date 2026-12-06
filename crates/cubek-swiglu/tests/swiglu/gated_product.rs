//! A product gated as each cube hands its box over ([`GatedProduct`]) against the same product
//! written into a buffer of the half's element, then gated on the host over the same pairs of
//! runs: both round the gate and the up to the half's element and gate them in `f32` alike, so
//! they agree to the bit.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::quant::scheme::ScaleDtype;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::Dimension;
use cubecl::tile::kind::Field;
use cubecl::tile::launch::Decline;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::shape;
use cubek_matmul::kernels::select::packed::nvfp4_scheme;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeStagedMatmulRoutine, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedTmaStoredMatmulRoutineSettings, MatmulRoutine,
};
use cubek_matmul::tiled::storage;
use cubek_microkernel::matmul::MatmulOperands;
use cubek_std::Hardware;
use cubek_std::layout::stored::Operand;
use cubek_std::layout::tile_order;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::routine::Routine;
use cubek_swiglu::kernels::{GATED_HALF_UNREAD, GatedProduct};
use cubek_test_utils::TestInput;
use half::{bf16, f16};

use crate::swiglu::F16;

const BF16: ElemType = ElemType::Float(FloatKind::BF16);

/// `e2m1` values a `u32` word holds, and values under one `ue4m3` block scale.
const VALUES_PER_WORD: usize = 8;
const BLOCK: usize = 16;

/// `ue4m3` block scales of one or two mantissa bits, `0.5`, `1`, `1.5` and `2`.
const SCALE_BITS: [u8; 4] = [0x30, 0x38, 0x3C, 0x40];

/// How the product's inputs are stored, as a model hands them to the TMA-stored routine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Inputs {
    /// `f16` activations in rows against a weight stored `[n, k]`, its rows along `k`, gated into
    /// an `f16` half.
    F16,
    /// NVFP4 activations in rows against an NVFP4 weight laid in tile order, its tiles those of
    /// the product's block-scaled step, gated into a `bf16` half: the box holds the packed
    /// product's `f32`.
    Nvfp4,
}

impl Inputs {
    /// The element of the half, and of the buffer the reference product is written into.
    fn half(self) -> ElemType {
        match self {
            Inputs::F16 => F16,
            Inputs::Nvfp4 => BF16,
        }
    }
}

/// One product, `m × n × k`, its columns gated in pairs of runs of `run`.
#[derive(Debug, Clone)]
struct GatedCase {
    inputs: Inputs,
    settings: CubeStagedTmaStoredMatmulRoutineSettings,
    m: usize,
    n: usize,
    k: usize,
    run: usize,
}

/// A hash of `i` under `seed`, not periodic in any extent a case uses.
fn hash(i: usize, seed: usize) -> usize {
    (i + seed * 7919)
        .wrapping_mul(2654435761)
        .wrapping_add(40503)
        >> 7
}

/// Values in `[-1, 1)`, offset by `seed`.
fn values(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (hash(i, seed) % 2048) as f32 / 1024.0 - 1.0)
        .collect()
}

/// A dense `f16` `[rows, columns]` matrix of [`values`].
fn upload_f16(client: &Client, rows: usize, columns: usize, seed: usize) -> TensorHandle {
    TestInput::builder(client.clone(), shape![rows, columns])
        .dtype(F16)
        .custom(values(rows * columns, seed))
        .generate_without_host_data()
}

/// An NVFP4 `[rows, k]` matrix in rows, its words, block scales and tensor scale: every `e2m1`
/// code, under the block scales of [`SCALE_BITS`] and a tensor scale of one.
fn nvfp4_rows(
    client: &Client,
    rows: usize,
    k: usize,
    seed: usize,
) -> (TensorHandle, TensorHandle, TensorHandle) {
    let words: Vec<u32> = (0..rows * k / VALUES_PER_WORD)
        .map(|word| {
            (0..VALUES_PER_WORD).fold(0u32, |word_bits, at| {
                let code = hash(word * VALUES_PER_WORD + at, seed) % 16;
                word_bits | ((code as u32) << (4 * at))
            })
        })
        .collect();
    let scales: Vec<u8> = (0..rows * k / BLOCK)
        .map(|block| SCALE_BITS[hash(block, seed + 11) % SCALE_BITS.len()])
        .collect();
    let words = TensorHandle::new_contiguous(
        shape![rows, k / VALUES_PER_WORD],
        client.create_from_slice(
            &words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        ElemType::UInt(UIntKind::U32),
    );
    let scales = TensorHandle::new_contiguous(
        shape![rows, k / BLOCK],
        client.create_from_slice(&scales),
        ElemType::from_scale_dtype(ScaleDtype::UE4M3),
    );
    let tensor_scale = TensorHandle::new_contiguous(
        shape![1, 1],
        client.create_from_slice(&1.0f32.to_le_bytes()),
        ElemType::Float(FloatKind::F32),
    );
    (words, scales, tensor_scale)
}

/// The values of [`nvfp4_rows`] on the host, `[rows, k]`: each `e2m1` code times its block's
/// scale.
fn nvfp4_values(rows: usize, k: usize, seed: usize) -> Vec<f32> {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    const SCALES: [f32; 4] = [0.5, 1.0, 1.5, 2.0];
    (0..rows * k)
        .map(|at| {
            let code = hash(at, seed) % 16;
            let magnitude = E2M1[code & 7];
            let value = if code & 8 == 0 { magnitude } else { -magnitude };
            value * SCALES[hash(at / BLOCK, seed + 11) % SCALES.len()]
        })
        .collect()
}

/// [`nvfp4_rows`] as a product reads an input across `across`, in rows.
fn nvfp4_in_rows(
    client: &Client,
    across: Dimension,
    rows: usize,
    k: usize,
    seed: usize,
) -> StoredTensor {
    let (words, scales, tensor_scale) = nvfp4_rows(client, rows, k, seed);
    let sized = match across {
        M => [(M, rows), (K, k)],
        _ => [(N, rows), (K, k)],
    };
    StoredTensor::new(
        PlainTensor::of_handle(words),
        PlainTensor::of_handle(scales),
        Some(PlainTensor::of_handle(tensor_scale)),
        nvfp4_scheme(),
        K,
        None,
        sized,
    )
}

/// `weight`, an NVFP4 `[k, n]` weight in rows ([`nvfp4_in_rows`] across `N`), laid in tile order
/// as a writer lays a model's weight for this device's readers, in tiles of `tile`, `(k, rows)`,
/// its strips staggered where that pads them.
///
/// # Panics
///
/// Where the device lays no such order, or the weight does not read in its tiles.
fn weight_in_tile_order(
    client: &Client,
    hw: &Hardware,
    weight: &StoredTensor,
    (k, n): (usize, usize),
    tile: (usize, usize),
) -> StoredTensor {
    let scheme = tile_order::nvfp4_scheme();
    let order = storage::tile_order_on(hw, &scheme, tile, (k, n))
        .expect("the device lays NVFP4 in tile order");
    let word = ElemType::UInt(UIntKind::U32);
    let words_per_load = hw.load_values(word);
    let blocks = k / order.block();
    let relayout = |source: TensorBinding, dimensions: &[Dimension], field, storage| {
        storage::tile(
            client,
            source,
            dimensions,
            word,
            Some(field),
            storage,
            storage::StoredColumns::AsStored,
        )
        .unwrap_or_else(|err| panic!("the weight lays out in tile order: {err:?}"))
    };
    let values = weight.values().bound_as(Metadata::new(
        [n, blocks, order.block()],
        [k, order.block(), 1],
    ));
    let values = relayout(
        values,
        &tile_order::values_dimensions(N),
        Field::from(scheme.value),
        order.values_storage(N, words_per_load),
    );
    let mut levels = weight.scales();
    let scales = levels.next().expect("block scales").clone();
    let tensor_scale = levels.next().cloned();
    let scales = match order.scales_storage(N, order.rows_a_load(N, words_per_load)) {
        None => scales,
        Some(storage) => PlainTensor::of_handle(relayout(
            scales.bound_as(Metadata::new([n, blocks], [blocks, 1])),
            &tile_order::scales_dimensions(N),
            Field::of_scale(ScaleDtype::UE4M3),
            storage,
        )),
    };
    let words =
        PlainTensor::of_handle(values.clone()).viewed(tile_order::matrix_values(&values.metadata));
    let sized = [(K, k), (N, n)];
    let operand = Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 blocks k");
    let tiles = StoredTensor::read_in_tiles(hw, sized, operand, &words.meta())
        .expect("a weight laid in tile order reads in its tiles");
    StoredTensor::new(words, scales, tensor_scale, scheme, K, Some(tiles), sized)
}

/// The tile a model's NVFP4 weight is laid in on `hw`: the product's block-scaled step along `K`
/// and `N` ([`CubeStagedMatmulRoutine::block_scaled_step`]). `None` on a device with no
/// block-scaled instruction over NVFP4.
fn nvfp4_weight_tile(
    client: &Client,
    hw: &Hardware,
    (m, n, k): (usize, usize, usize),
) -> Option<(usize, usize)> {
    let packings = MatmulOperands {
        lhs: nvfp4_in_rows(client, M, m, k, 1).packing(),
        rhs: nvfp4_in_rows(client, N, n, k, 2).packing(),
        out: None,
    };
    let step = CubeStagedMatmulRoutine::block_scaled_step(hw, &packings)?;
    Some((step.along(K), step.along(N)))
}

/// NVFP4 activations `[m, k]` in rows and an NVFP4 weight `[k, n]` in the tile order of
/// [`nvfp4_weight_tile`]: `None` where the device has no such step.
fn nvfp4_operands(
    client: &Client,
    hw: &Hardware,
    (m, n, k): (usize, usize, usize),
) -> Option<(StoredTensor, StoredTensor)> {
    let tile = nvfp4_weight_tile(client, hw, (m, n, k))?;
    let weight = nvfp4_in_rows(client, N, n, k, 2);
    Some((
        nvfp4_in_rows(client, M, m, k, 1),
        weight_in_tile_order(client, hw, &weight, (k, n), tile),
    ))
}

impl GatedCase {
    /// The case's inputs, as the routine is handed them.
    fn operands(&self, client: &Client, hw: &Hardware) -> (StoredTensor, StoredTensor) {
        let (m, n, k) = (self.m, self.n, self.k);
        match self.inputs {
            Inputs::F16 => {
                let lhs = PlainTensor::of_handle(upload_f16(client, m, k, 1));
                let rhs = PlainTensor::of_handle(upload_f16(client, n, k, 2))
                    .viewed(Metadata::new([k, n], [1, k]));
                (StoredTensor::plain(lhs), StoredTensor::plain(rhs))
            }
            Inputs::Nvfp4 => nvfp4_operands(client, hw, (m, n, k))
                .expect("the case is listed where the device has the step"),
        }
    }

    /// A `[rows, columns]` buffer of the half's element holding NaN.
    fn poisoned(&self, client: &Client, rows: usize, columns: usize) -> TensorHandle {
        TestInput::builder(client.clone(), shape![rows, columns])
            .dtype(self.inputs.half())
            .custom(vec![f32::NAN; rows * columns])
            .generate_without_host_data()
    }

    /// The gated product, read back in the half's element, as `f32`.
    fn gated(&self, client: &Client, hw: &Hardware) -> Result<Vec<f32>, Decline> {
        let (lhs, rhs) = self.operands(client, hw);
        let half = self.poisoned(client, self.m, self.n / 2);
        let product = CubeStagedTmaStoredMatmulRoutine.sink_launch_on(
            hw,
            client,
            lhs,
            rhs,
            &self.settings,
            GatedProduct::sink(self.run),
        )?;
        GatedProduct::new(PlainTensor::of_handle(half.clone()), self.run)?.launch(product)?;
        Ok(self.read(client, &half))
    }

    /// The same product at the same setting written into a buffer of the half's element, then
    /// gated on the host as the kernel gates: both factors as the element holds them, widened to
    /// `f32`, `g / (1 + e^-g) · u` in `f32`, rounded to the element.
    fn reference(&self, client: &Client, hw: &Hardware) -> Vec<f32> {
        let (lhs, rhs) = self.operands(client, hw);
        let out = self.poisoned(client, self.m, self.n);
        CubeStagedTmaStoredMatmulRoutine
            .launch_into(
                hw,
                client,
                lhs,
                rhs,
                PlainTensor::of_handle(out.clone()),
                &self.settings,
            )
            .unwrap_or_else(|why| {
                panic!("{self:?}: the product the gate launched declined a buffer: {why:?}")
            });
        let product = self.read(client, &out);
        self.assert_is_the_product(&product);
        let (n, run) = (self.n, self.run);
        let mut gated = Vec::with_capacity(self.m * n / 2);
        for row in 0..self.m {
            for column in 0..n / 2 {
                let gate_column = (column / run) * 2 * run + column % run;
                let gate = product[row * n + gate_column];
                let up = product[row * n + gate_column + run];
                gated.push(self.rounded(gate / (1.0 + (-gate).exp()) * up));
            }
        }
        gated
    }

    /// The inputs' values on the host, `[m, k]` and `[n, k]`, as the routine reads them.
    fn host_inputs(&self) -> (Vec<f32>, Vec<f32>) {
        let (m, n, k) = (self.m, self.n, self.k);
        match self.inputs {
            Inputs::F16 => {
                let rounded = |values: Vec<f32>| {
                    values
                        .into_iter()
                        .map(|value| f16::from_f32(value).to_f32())
                        .collect()
                };
                (rounded(values(m * k, 1)), rounded(values(n * k, 2)))
            }
            Inputs::Nvfp4 => (nvfp4_values(m, k, 1), nvfp4_values(n, k, 2)),
        }
    }

    /// Asserts `product`, the reference's product as the device wrote it, is the product of the
    /// inputs computed on the host, within the element's rounding of its largest term's sum: so
    /// the reference the gate is held to is no wrong product the gate shares.
    fn assert_is_the_product(&self, product: &[f32]) {
        let (n, k) = (self.n, self.k);
        let (lhs, rhs) = self.host_inputs();
        let epsilon = match self.inputs {
            Inputs::F16 => 2f64.powi(-10),
            Inputs::Nvfp4 => 2f64.powi(-7),
        };
        let mut worst: Option<(usize, f64, f64)> = None;
        let mut wrong = 0;
        for (at, &got) in product.iter().enumerate() {
            let (row, column) = (at / n, at % n);
            let terms = (0..k).map(|i| lhs[row * k + i] as f64 * rhs[column * k + i] as f64);
            let (sum, magnitude) = terms.fold((0.0, 0.0), |(sum, magnitude), term| {
                (sum + term, magnitude + term.abs())
            });
            let off = (got as f64 - sum).abs();
            // A NaN, a cell never written, is wrong too.
            if off.is_nan() || off > 4.0 * epsilon * (1.0 + magnitude) {
                wrong += 1;
                if worst.is_none_or(|(_, worst, _)| off > worst) {
                    worst = Some((at, off, sum));
                }
            }
        }
        if let Some((at, off, sum)) = worst {
            panic!(
                "{self:?}: {wrong} of {} values of the product written into a buffer are not the                  product, the most at [{}, {}]: {} against {sum}, off by {off}",
                product.len(),
                at / n,
                at % n,
                product[at],
            );
        }
    }

    /// `value` rounded to the half's element.
    fn rounded(&self, value: f32) -> f32 {
        match self.inputs {
            Inputs::F16 => f16::from_f32(value).to_f32(),
            Inputs::Nvfp4 => bf16::from_f32(value).to_f32(),
        }
    }

    /// `handle`, of the half's element, read back as `f32`.
    fn read(&self, client: &Client, handle: &TensorHandle) -> Vec<f32> {
        let bytes = client
            .read_one_unchecked_tensor(handle.clone().into_copy_descriptor())
            .to_vec();
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| {
                let bits = u16::from_le_bytes(pair);
                match self.inputs {
                    Inputs::F16 => f16::from_bits(bits).to_f32(),
                    Inputs::Nvfp4 => bf16::from_bits(bits).to_f32(),
                }
            })
            .collect()
    }
}

/// The run an NVFP4 gate/up weight's pairs are laid in, as a model's is: a box holds whole pairs
/// of it at every block-scaled setting. Not read off
/// [`whole_box_columns`](CubeStagedTmaStoredMatmulRoutine::whole_box_columns), whose probe states
/// none of the buffers a weight in tile order lands from, and answers none for one.
const NVFP4_RUN: usize = 32;

/// The cases: each setting of the TMA-stored routine for its inputs, beside no filling plane and
/// two, over rows no box divides, the run the widest every listed box holds whole pairs of. A
/// device with no bulk tensor copy, or no block-scaled instruction over NVFP4, lists none of
/// them.
fn cases(client: &Client, hw: &Hardware) -> Vec<GatedCase> {
    let routine = CubeStagedTmaStoredMatmulRoutine;
    let filling = |settings: CubeStagedTmaStoredMatmulRoutineSettings| {
        [0, 2].map(|filling_planes| CubeStagedTmaStoredMatmulRoutineSettings {
            filling_planes,
            ..settings
        })
    };
    let mut cases = Vec::new();
    if let Some(columns) =
        CubeStagedTmaStoredMatmulRoutine::whole_box_columns(hw, &MatmulOperands::all(None))
    {
        for settings in CubeStagedTmaStoredMatmulRoutine::settings(hw)
            .into_iter()
            .flat_map(filling)
        {
            for (m, n, k) in [(300, 512, 512), (1000, 256, 1024)] {
                cases.push(GatedCase {
                    inputs: Inputs::F16,
                    settings,
                    m,
                    n,
                    k,
                    run: columns / 2,
                });
            }
        }
    }
    for (m, n, k) in [(300, 512, 512), (512, 512, 1024)] {
        if nvfp4_operands(client, hw, (m, n, k)).is_none() {
            continue;
        }
        for settings in routine.block_scaled_settings(hw) {
            cases.push(GatedCase {
                inputs: Inputs::Nvfp4,
                settings,
                m,
                n,
                k,
                run: NVFP4_RUN,
            });
        }
    }
    cases
}

/// A product whose cubes hand their boxes whole, gated into half its width, equals to the bit the
/// same product written into a buffer of the half's element then a SwiGLU over the same pairs of
/// runs: `f16` inputs into an `f16` half, and NVFP4 inputs, whose box holds `f32`, into a `bf16`
/// half, at every setting of the TMA-stored routine for them ([`cases`]). A case the device
/// declines is passed over, and the test skips where none launches.
#[test]
fn a_gated_product_equals_the_product_then_swiglu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let mut launched = Vec::new();
    let mut refused = Vec::new();
    for case in cases(&client, &hw) {
        let gated = match case.gated(&client, &hw) {
            Ok(gated) => gated,
            Err(why) => {
                refused.push(format!(
                    "{:?} {}×{}×{} at {}: {why:?}",
                    case.inputs, case.m, case.n, case.k, case.settings
                ));
                continue;
            }
        };
        let reference = case.reference(&client, &hw);
        let differing: Vec<(usize, f32, f32)> = (0..reference.len())
            .filter(|&at| gated[at].to_bits() != reference[at].to_bits())
            .map(|at| (at, gated[at], reference[at]))
            .collect();
        if let Some(&(at, got, expected)) = differing
            .iter()
            .max_by(|a, b| (a.1 - a.2).abs().total_cmp(&(b.1 - b.2).abs()))
        {
            let columns = case.n / 2;
            panic!(
                "{case:?}: {} of {} values differ from the product then SwiGLU, the most at \
                 [{}, {}]: {got} against {expected}",
                differing.len(),
                reference.len(),
                at / columns,
                at % columns,
            );
        }
        launched.push(case.inputs);
    }
    for inputs in [Inputs::F16, Inputs::Nvfp4] {
        let count = launched.iter().filter(|&&l| l == inputs).count();
        match count {
            0 => println!("SKIPPED {inputs:?}: no case launched; refused: {refused:#?}"),
            _ => println!(
                "LAUNCHED {inputs:?}: {count} cases equal to the bit; refused: {:#?}",
                refused
                    .iter()
                    .filter(|why| why.starts_with(&format!("{inputs:?} ")))
                    .collect::<Vec<_>>()
            ),
        }
    }
}

/// A half that is not a dense float `[rows, columns]` matrix of whole runs declines.
#[test]
fn a_gated_product_declines_a_half_of_another_shape() {
    let client = cubecl::test_device().client();
    let zeros = |shape: Vec<usize>, element: ElemType| {
        PlainTensor::of_handle(TensorHandle::zeros(&client, shape, element))
    };
    let u32 = ElemType::UInt(UIntKind::U32);

    assert!(GatedProduct::new(zeros(vec![4, 64], F16), 32).is_ok());
    for (half, run) in [
        (zeros(vec![4, 64], F16), 24),
        (zeros(vec![2, 4, 64], F16), 32),
        (zeros(vec![4, 64], u32), 32),
        (zeros(vec![4, 64], F16), 0),
    ] {
        assert_eq!(GatedProduct::new(half, run).err(), Some(GATED_HALF_UNREAD));
    }
}
