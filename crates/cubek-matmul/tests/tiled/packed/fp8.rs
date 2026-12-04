//! 8-bit floats under one scale a row against MXFP4 under one scale a column, as an MXFP8 activation
//! meets an MXFP4 weight: both outer scales factored out of the sum.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore};
use cubecl::zspace::Tiling;
use cubecl::zspace::metadata::Metadata;
use cubecl_common::e4m3;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{CubeStagedMatmulRoutine, PlaneShuffleMatmulRoutine};
use cubek_matmul::tiled::storage::{matrix_storage, tile};
use cubek_std::matmul_dimensions::{K, M};
use cubek_test_utils::{ScopeChecker, TestOutcome, ValidationResult};

use crate::matmul::Declines;
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};
use crate::tiled::{ByRoutine, upload};

/// How [`Fp8Rows`] lie.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Fp8Layout {
    /// Row after row, a byte a value.
    Rows,
    /// Tiles of 16 rows by 8 of `K`, each row by row: `[m / 16][k / 8][m % 16][k % 8]`, as RDNA4's
    /// matrix instruction takes its first operand.
    Tiles,
    /// The same tiles under a scheme that packs four values to a word, as a framework allocates an
    /// activation quantized one scale a row: the tiled binding states them in values, so they are
    /// read as the bytes they are.
    WordsInTiles,
    /// Tiles of `tile` rows by `k`, each row split at the widest read the device serves that it
    /// holds whole, under a scheme that packs four values to a word: as the matmul stores an
    /// activation it reads in a storage tile ([`matrix_storage`]).
    StoredForRead { tile: [usize; 2] },
}

/// `rows` rows of `k` values of `e4m3`, each row under a scale of its own.
pub(crate) struct Fp8Rows {
    rows: usize,
    k: usize,
}

impl Fp8Rows {
    pub(crate) fn of([rows, k]: [usize; 2]) -> Self {
        Self { rows, k }
    }

    /// The matrix as a kernel reads it, its values laid as `layout` says.
    pub(crate) fn stored(&self, client: &Client, layout: Fp8Layout) -> StoredTensor {
        let values = match layout {
            Fp8Layout::Rows => upload(client, &[self.rows, self.k], &self.values()),
            Fp8Layout::Tiles | Fp8Layout::WordsInTiles => self.tiles(client),
            Fp8Layout::StoredForRead { tile } => self.stored_for_read(client, tile),
        };
        let store = match layout {
            Fp8Layout::WordsInTiles | Fp8Layout::StoredForRead { .. } => QuantStore::PackedU32(0),
            Fp8Layout::Rows | Fp8Layout::Tiles => QuantStore::Native,
        };
        let scales: Vec<f32> = (0..self.rows).map(Self::scale).collect();
        StoredTensor::of_quantized(
            client,
            values.binding,
            QuantScheme::fp8_per_row().with_store(store),
            upload(client, &[self.rows, 1], &scales),
            None,
            [M, K],
        )
        .expect("one scale a row over 8-bit floats")
    }

    /// Its values, dequantized, row after row.
    pub(crate) fn dequantized(&self) -> Vec<f32> {
        self.values()
            .chunks(self.k)
            .enumerate()
            .flat_map(|(row, values)| values.iter().map(move |v| v.to_f32() * Self::scale(row)))
            .collect()
    }

    fn values(&self) -> Vec<e4m3> {
        (0..self.rows * self.k)
            .map(|at| {
                let bits = (at * 7919 % 2003) as u8;
                // One to four binades under one, either sign.
                e4m3::from_bits((bits & 0x87) | ((3 + (bits >> 3 & 0b11)) << 3))
            })
            .collect()
    }

    fn scale(row: usize) -> f32 {
        [0.5, 1.25, 1., 0.75][row % 4]
    }

    fn stored_for_read(&self, client: &Client, [rows, columns]: [usize; 2]) -> PlainTensor {
        let element = ElemType::Float(FloatKind::E4M3);
        let plain = upload(client, &[self.rows, self.k], &self.values());
        let storage = matrix_storage(client, element, [(M, rows), (K, columns)]);
        let stored = tile(client, plain.binding, &[M, K], element, None, storage)
            .expect("the tile divides the matrix");
        PlainTensor::of_handle(stored)
    }

    fn tiles(&self, client: &Client) -> PlainTensor {
        let (rows, k) = (self.rows, self.k);
        let values = self.values();
        let mut tiles = vec![e4m3::from_bits(0); rows * k];
        for (at, value) in values.into_iter().enumerate() {
            let (m, kk) = (at / k, at % k);
            let tile = m / 16 * (k / 8) + kk / 8;
            tiles[tile * 128 + m % 16 * 8 + kk % 8] = value;
        }
        let shape = [rows / 16, k / 8, 16, 8];
        let strides = [k * 16, 128, 8, 1];
        let meta = Metadata::new(shape, strides)
            .with_tiling(Tiling::new(&[2, 2]).expect("two pieces a dim"))
            .expect("the tiling lists the dims");
        upload(client, &shape, &tiles).viewed(meta)
    }
}

/// `m` rows of 8-bit floats laid as `layout` says, against MXFP4 columns under a scale each.
fn projection(layout: Fp8Layout) -> PackedProduct {
    PackedProduct::of(
        Stored::Fp8Rows { layout },
        Stored::Packed {
            format: PackedFormat::Mxfp4RowFactored,
            seed: 5,
        },
    )
}

/// Every packed setting of the staged cube answers, those that read the activation where it lies
/// among them, at a prompt's rows and at rows and columns no box divides.
#[test]
fn rows_of_fp8_answer_at_every_staged_setting() {
    let rows = projection(Fp8Layout::Rows);
    check_staged(&[rows.clone().m(128).n(128).k(1024), rows.m(33).n(96).k(512)]);
}

#[test]
fn tiles_of_fp8_answer_at_every_staged_setting() {
    let tiles = projection(Fp8Layout::Tiles);
    check_staged(&[
        tiles.clone().m(128).n(128).k(1024),
        tiles.m(48).n(96).k(512),
    ]);
}

#[test]
fn tiles_of_fp8_packed_in_words_answer_as_tiles_of_bytes() {
    check_staged(&[projection(Fp8Layout::WordsInTiles).m(48).n(96).k(512)]);
}

/// The tile the matmul stores an activation of 8-bit floats in on RDNA4, 16 rows by 32 of `K`, each
/// row read in pieces narrower than it: every packed setting of the staged cube that admits it
/// binds it and answers.
#[test]
fn fp8_stored_for_the_read_answers_at_every_staged_setting() {
    let stored = projection(Fp8Layout::StoredForRead { tile: [16, 32] });
    check_staged(&[
        stored.clone().m(128).n(128).k(1024),
        stored.m(48).n(96).k(512),
    ]);
}

#[test]
fn rows_of_fp8_answer_a_decode_step() {
    let products = [projection(Fp8Layout::Rows).m(4).n(96).k(512)];
    let plane = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    plane.check(plane.at(PlaneShuffleMatmulRoutine::packed_settings(), &products));
}

/// `products` at every packed setting of the staged cube, one of which at least answers on a device
/// that answers any.
fn check_staged(products: &[PackedProduct]) {
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let client = cubecl::test_device().client();
    let cases = staged.at(
        CubeStagedMatmulRoutine.packed_settings(staged.hw()),
        products,
    );
    match cases.first().map(|first| staged.outcome(&client, first)) {
        Some(TestOutcome::Validated(ValidationResult::Skipped(_))) | None => staged.check(cases),
        Some(_) => staged.check_some(cases),
    }
}

/// Spike (report R6, E1), not a test: times every staged setting that reads the lhs where it lies
/// (the weight staged alone) on the tiled lhs, at the shapes `FP8_TIMING` lists as
/// `n:k:m,n:k:m` (default gate/up and down of the 27B at 2048 and 4096 rows). Prints one line a
/// setting with the median over `FP8_TIMING_ITERS` profile windows (default 30) of the device time
/// of one launch, each window ten launches.
#[test]
#[ignore = "timing spike, run by hand"]
fn fp8_tiled_lhs_timing() {
    use cubecl::future;
    use cubecl::tile::stage::StagedOperands;
    use cubek_matmul::kernels::MatmulRoutine;
    
    let client = cubecl::test_device().client();
    let hw = cubek_std::Hardware::from_client(&client);
    // R17 round 2: the served 27B's six projection shapes (and the delta rule's joined qkv + z) at
    // 2048 rows; weights rotated over `FP8_MB` (default 320) MB, as the fork's harness does.
    let shapes = std::env::var("FP8_TIMING").unwrap_or_else(|_| {
        "34816:5120:2048,5120:17408:2048,10240:5120:2048,6144:5120:2048,16384:5120:2048,5120:6144:2048,14336:5120:2048".into()
    });
    let layout = match std::env::var("FP8_LAYOUT").as_deref().unwrap_or("tiles") {
        "rows" => Fp8Layout::Rows,
        "tiles" => Fp8Layout::Tiles,
        "words" => Fp8Layout::WordsInTiles,
        other => panic!("FP8_LAYOUT {other}"),
    };
    let working_mb: usize = std::env::var("FP8_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(320);
    let all_settings = std::env::var("FP8_ALL").is_ok();
    let iters: usize = std::env::var("FP8_TIMING_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    let settings: Vec<_> = match spike_boxes() {
        Some(boxes) => boxes,
        None => CubeStagedMatmulRoutine
            .packed_settings(&hw)
            .into_iter()
            .filter(|s| all_settings || s.microkernel.staged == StagedOperands::Rhs)
            .collect(),
    };
    assert!(!settings.is_empty(), "no setting reads the lhs where it lies on this device");
    for shape in shapes.split(',') {
        let [n, k, m]: [usize; 3] = shape
            .split(':')
            .map(|v| v.parse().expect("n:k:m"))
            .collect::<Vec<_>>()
            .try_into()
            .expect("n:k:m");
        let product = projection(layout).m(m).n(n).k(k);
        // The weight's bytes (two values a byte, a byte of scale every 32) and the lhs's, rotated
        // so no launch finds its operands in the last-level cache.
        let bytes = n * k / 2 + n * k / 32 + m * k;
        let copies = (working_mb << 20).div_ceil(bytes).max(1);
        let operands: Vec<_> = (0..copies).map(|_| product.operands(&client)).collect();
        println!("e1 n={n} k={k} m={m} layout={layout:?} copies={copies} ({} MB)", copies * bytes >> 20);
        let turn = std::sync::atomic::AtomicUsize::new(0);
        for setting in &settings {
            let launch = || {
                let at = turn.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (lhs, rhs, out) = &operands[at % copies];
                CubeStagedMatmulRoutine.launch_into(
                    &hw,
                    &client,
                    lhs.clone(),
                    rhs.clone(),
                    out.clone(),
                    setting,
                )
            };
            if let Err(decline) = launch() {
                println!("e1 n={n} k={k} m={m} {setting} declined: {decline:?}");
                continue;
            }
            for _ in 0..copies.max(3) {
                launch().expect("launched once");
            }
            future::block_on(client.sync()).unwrap();
            // Device time of `ROUND` launches in one profile window, `iters` windows; a launch is
            // a window's time over `ROUND`.
            const ROUND: usize = 10;
            let mut micros: Vec<f64> = (0..iters)
                .map(|_| {
                    let ((), duration) = client
                        .profile(
                            || {
                                for _ in 0..ROUND {
                                    launch().expect("launched once");
                                }
                            },
                            "e1",
                        )
                        .expect("profile");
                    let ticks = future::block_on(duration.resolve()).expect("device ticks");
                    ticks.duration().as_secs_f64() * 1e6 / ROUND as f64
                })
                .collect();
            micros.sort_by(f64::total_cmp);
            let median = micros[iters / 2];
            let tflops = 2.0 * (m * n * k) as f64 / (median * 1e-6) / 1e12;
            println!(
                "e1 n={n} k={k} m={m} median {median:.1} us (min {:.1}, max {:.1}) {tflops:.1} TFLOP/s  {setting}",
                micros[0],
                micros[iters - 1],
            );
        }
    }
}

/// Spike (gap-reuse): `FP8_BOXES=pm.pn.PM.PN.steps[:order],...` (order `grid`, `row4`, `col4`),, boxes autotune does not race, the weight
/// staged alone, one stage at a time.
fn spike_boxes() -> Option<Vec<cubek_matmul::kernels::CubeStagedMatmulRoutineSettings>> {
    let boxes = std::env::var("FP8_BOXES").ok()?;
    Some(
        boxes
            .split(',')
            .map(|b| {
                let mut parts = b.split(':');
                let b = parts.next().expect("a box");
                let order = parts.next().unwrap_or("grid");
                let ring = match parts.next().unwrap_or("single") {
                    "single" => cubek_std::microkernel::StageRing::SINGLE,
                    "reg" => cubek_std::microkernel::StageRing::SINGLE_THROUGH_REGISTERS,
                    "ahead" => cubek_std::microkernel::StageRing::SINGLE_STEP_AHEAD,
                    other => panic!("ring {other}"),
                };
                let v: Vec<usize> = b
                    .split('.')
                    .map(|x| x.parse().expect("pm.pn.PM.PN.steps"))
                    .collect();
                let cube_order = match order {
                    "grid" => cubecl::tile::space::CubeOrder::RowMajor,
                    "row4" => cubecl::tile::space::CubeOrder::SwizzleRow(4),
                    "col4" => cubecl::tile::space::CubeOrder::SwizzleCol(4),
                    "row1" => cubecl::tile::space::CubeOrder::SwizzleRow(1),
                    other => panic!("cube order {other}"),
                };
                cubek_matmul::kernels::CubeStagedMatmulRoutineSettings {
                    microkernel:
                        cubek_microkernel::matmul::cube::CubeStagedMicrokernelSettings::in_steps(
                            (v[0], v[1]),
                            (v[2], v[3]),
                            ring,
                        )
                        .staging(cubecl::tile::stage::StagedOperands::Rhs)
                        .stage_steps(v[4]),
                    cube_order,
                }
            })
            .collect(),
    )
}

/// Spike (gap-reuse): the `FP8_BOXES` boxes answer on the tiled lhs.
#[test]
#[ignore = "spike, run by hand with FP8_BOXES"]
fn fp8_spike_boxes_answer() {
    let tiles = projection(Fp8Layout::Tiles);
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let boxes = spike_boxes().expect("FP8_BOXES");
    staged.check(staged.at(
        boxes,
        &[tiles.clone().m(512).n(256).k(1024), tiles.m(272).n(160).k(512)],
    ));
}
