//! 8-bit floats under one scale a row against MXFP4 under one scale a column, as an MXFP8 activation
//! meets an MXFP4 weight: both outer scales factored out of the sum.

use std::io::Write;
use std::time::Instant;

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore, ScaleDtype};
use cubecl::std::tensor::TensorHandle;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Tiling};
use cubecl_common::e4m3;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeShuffleMatmulRoutineSettings, CubeStagedMatmulRoutine,
    HypercubeLastArrivalMatmulRoutine, MatmulRoutine, MatmulTensors, PlaneShuffleMatmulRoutine,
    PlaneShuffleMatmulRoutineSettings,
};
use cubek_matmul::tiled::storage::{matrix_storage, tile};
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::routine::Routine;
use cubek_test_utils::{ScopeChecker, TestInput};

use crate::matmul::{Declines, skip_unless_matrix_instruction};
use crate::tiled::packed::{Answers, PackedFormat, PackedProduct, Stored, answered};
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

/// Which values [`Fp8Rows`] hold.
#[derive(Debug, Clone, Copy)]
enum Fp8Values {
    /// Either sign, one to four binades under one.
    Mixed,
    /// 4 everywhere but at the first value of every 32 of `K`, which is 0: the peak of a weight's
    /// block scale adds nothing, and positive weights beside them never cancel.
    FoursBetweenPeaks,
}

/// `rows` rows of `k` values of `e4m3`, each row under a scale of its own.
pub(crate) struct Fp8Rows {
    rows: usize,
    k: usize,
    values: Fp8Values,
}

impl Fp8Rows {
    pub(crate) fn of([rows, k]: [usize; 2]) -> Self {
        Self {
            rows,
            k,
            values: Fp8Values::Mixed,
        }
    }

    /// [`of`](Self::of) holding 4 but where a block of 32 of `K` begins, which holds 0.
    pub(crate) fn between_peaks(dims: [usize; 2]) -> Self {
        Self {
            values: Fp8Values::FoursBetweenPeaks,
            ..Self::of(dims)
        }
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
            &Hardware::from_client(client),
            values.into_binding(),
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
            .map(|at| match self.values {
                Fp8Values::Mixed => Self::mixed(at),
                Fp8Values::FoursBetweenPeaks => Self::four_between_peaks(at % self.k),
            })
            .collect()
    }

    fn mixed(at: usize) -> e4m3 {
        let bits = (at * 7919 % 2003) as u8;
        e4m3::from_bits((bits & 0x87) | ((3 + (bits >> 3 & 0b11)) << 3))
    }

    fn four_between_peaks(k: usize) -> e4m3 {
        e4m3::from_f32(if k.is_multiple_of(32) { 0. } else { 4. })
    }

    fn scale(row: usize) -> f32 {
        [0.5, 1.25, 1., 0.75][row % 4]
    }

    fn stored_for_read(&self, client: &Client, [rows, columns]: [usize; 2]) -> PlainTensor {
        let element = ElemType::Float(FloatKind::E4M3);
        let plain = upload(client, &[self.rows, self.k], &self.values());
        let storage = matrix_storage(client, element, [(M, rows), (K, columns)]);
        let stored = tile(
            client,
            plain.into_binding(),
            &[M, K],
            element,
            None,
            storage,
        )
        .expect("the tile divides the matrix");
        PlainTensor::from_handle(stored)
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
    beside(layout, PackedFormat::Mxfp4RowFactored)
}

/// `m` rows of 8-bit floats laid as `layout` says, against columns packed in `format`.
fn beside(layout: Fp8Layout, format: PackedFormat) -> PackedProduct {
    PackedProduct::of(
        Stored::Fp8Rows { layout },
        Stored::Packed { format, seed: 5 },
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

/// Beside NVFP4 columns whose block scales take their values past what `e4m3` holds, and others far
/// under it: neither is clipped nor lost.
#[test]
fn rows_of_fp8_answer_beside_nvfp4_under_wide_block_scales() {
    let product = |format| beside(Fp8Layout::Rows, format).m(128).n(128).k(1024);
    check_staged(&[
        product(PackedFormat::Nvfp4WideBlockScales),
        product(PackedFormat::Nvfp4WideBlockScalesRowFactored),
    ]);
}

/// Beside `e5m2` columns under block scales: the staged cube declines decoding `e5m2` into an
/// `e4m3` stage rather than rounding it, while the shuffle routines serve it accurately in `f32`.
#[test]
fn rows_of_fp8_answer_beside_mxfp8_e5m2() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let staged_product = beside(Fp8Layout::Rows, PackedFormat::Mxfp8E5M2)
        .m(128)
        .n(128)
        .k(256);
    let declined = answered(
        CubeStagedMatmulRoutine,
        CubeStagedMatmulRoutine::packed_settings,
        core::slice::from_ref(&staged_product),
    );
    assert!(
        declined.wrong.is_empty(),
        "e5m2 into e4m3 staged cube should decline cleanly: {:?}",
        declined.wrong
    );
    assert_eq!(
        declined.matched, 0,
        "staged cube should decline decoding e5m2 into an e4m3 stage rather than rounding"
    );
    assert!(
        declined.refused > 0,
        "staged cube should report explicit declines for e5m2 into e4m3"
    );

    let decode_product = beside(Fp8Layout::Rows, PackedFormat::Mxfp8E5M2)
        .m(4)
        .n(96)
        .k(256);
    let answers = shuffle_leads(&decode_product);
    let launched: usize = answers.iter().map(|a| a.matched + a.wrong.len()).sum();
    let wrong: Vec<String> = answers.into_iter().flat_map(|a| a.wrong).collect();
    assert!(
        wrong.is_empty(),
        "shuffle routines misread mxfp8_e5m2: {wrong:?}"
    );
    assert!(launched > 0, "shuffle routines should serve mxfp8_e5m2");
}

#[test]
fn rows_of_fp8_answer_a_decode_step() {
    let products = [projection(Fp8Layout::Rows).m(4).n(96).k(512)];
    let plane = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    plane.check(plane.at(
        PlaneShuffleMatmulRoutine::packed_settings(plane.hw()),
        &products,
    ));
}

/// Small weights keep their digits: MXFP8 `e4m3` values a block scale takes under `2^-6`, where
/// `e4m3` steps by `2^-9`, against rows of `e4m3` under a scale each.
///
/// Every value and partial sum is exact in `f32`, so a product differs from the host's only by its
/// `bf16` output, at most `2^-8` of it, under the `1e-2` allowed. One that rounds each weight times
/// its block scale to `e4m3` reads [1, 5, 9, 13] as [0, 4, 8, 12] quarter steps and loses a
/// seventh. The same weights on `e4m3`'s steps are the control: that rounding leaves them whole.
#[test]
fn fp8_rows_keep_small_mxfp8_weights_at_4_rows() {
    assert_small_weights_kept(4, shuffle_leads);
}

#[test]
fn fp8_rows_keep_small_mxfp8_weights_at_33_rows() {
    assert_small_weights_kept(33, staged_leads);
}

#[test]
fn fp8_rows_keep_small_mxfp8_weights_at_128_rows() {
    assert_small_weights_kept(128, staged_leads);
}

/// Blocks of very different scales (`2^-11`..`2^2`), varying non-periodically by both row and
/// block, answer accurately across 1-, 2- and 4-block stages, a multi-stage ring, and hypercube.
#[test]
fn fp8_rows_keep_mxfp8_blocks_of_very_different_scales() {
    assert_staged_depths_and_ring_kept(
        Stored::Fp8RowsBetweenPeaks,
        Stored::Packed {
            format: PackedFormat::Mxfp8MixedScales,
            seed: 5,
        },
        &[33, 128],
        512,
    );
}

/// Near-maximum `ue8m0` block scales (`2^112`..`2^118`), varying non-periodically by both row and
/// block, stay finite and accurate across 1-, 2- and 4-block stages, multi-stage ring, and
/// hypercube.
#[test]
fn fp8_rows_keep_mxfp8_largest_scales() {
    assert_staged_depths_and_ring_kept(
        Stored::Fp8RowsBetweenPeaks,
        Stored::Packed {
            format: PackedFormat::Mxfp8LargestScales,
            seed: 5,
        },
        &[33, 128],
        512,
    );
}

/// A packed MXFP8 left operand with non-periodic mixed scales answers accurately beside a plain
/// `e4m3` right operand across 1-, 2- and 4-block stages, multi-stage ring, and hypercube.
#[test]
fn packed_mxfp8_lhs_answers_beside_fp8_rhs() {
    assert_staged_depths_and_ring_kept(
        Stored::Packed {
            format: PackedFormat::Mxfp8MixedScales,
            seed: 7,
        },
        Stored::E4m3BetweenPeaks,
        &[33, 128],
        512,
    );
}

/// An odd multiple of 32 (`k = 480`, 15 scale blocks) with non-periodic mixed scales answers
/// accurately on 1-block stages (single and multi-stage ring), while `k = 48` (not a multiple of
/// 32) declines cleanly on both staged routines.
#[test]
fn fp8_rows_keep_mxfp8_at_odd_block_count_and_decline_k_not_multiple_of_32() {
    if !skip_unless_matrix_instruction() {
        for rows in [33, 128] {
            let product = PackedProduct::of(
                Stored::Fp8RowsBetweenPeaks,
                Stored::Packed {
                    format: PackedFormat::Mxfp8MixedScales,
                    seed: 5,
                },
            )
            .m(rows)
            .n(96)
            .k(480);
            let one_block = timed(
                "cube-staged 1-block (k=480)",
                CubeStagedMatmulRoutine,
                |hw| {
                    CubeStagedMatmulRoutine::packed_settings(hw)
                        .into_iter()
                        .filter(|s| {
                            s.microkernel.stage_steps.get() == 1
                                && s.microkernel.pipelining.in_flight_stage_count.get() == 1
                        })
                        .take(1)
                        .collect()
                },
                &product,
            );
            assert!(
                one_block.wrong.is_empty(),
                "k=480 m={rows} 1-block misread: {:?}",
                one_block.wrong
            );
            assert!(
                one_block.matched > 0,
                "k=480 m={rows} 1-block refused: {:?}",
                one_block.reasons
            );
        }
    }

    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let lhs = Fp8Rows::of([33, 48]).stored(&client, Fp8Layout::Rows);
    let words = upload(&client, &[96, 12], &vec![0u32; 96 * 12]);
    let scale_bytes = vec![127u8; 96 * 2];
    let scales = PlainTensor::from_handle(TensorHandle::new_contiguous(
        Shape::from(vec![96, 2]),
        client.create_from_slice(&scale_bytes),
        ElemType::from_scale_dtype(ScaleDtype::UE8M0),
    ));
    let rhs = StoredTensor::new(
        words,
        scales,
        None,
        PackedFormat::Mxfp8.scheme(),
        K,
        None,
        [(N, 96), (K, 48)],
    );
    let out = PlainTensor::from_handle(
        TestInput::builder(client.clone(), Shape::from(vec![33, 96]))
            .dtype(ElemType::Float(FloatKind::BF16))
            .custom(vec![0f32; 33 * 96])
            .generate_without_host_data(),
    );
    let mut declined = 0usize;
    match MatmulTensors::writing_into(&client, lhs, rhs, out, CubeStagedMatmulRoutine::ROWS_KIND) {
        Err(why) => {
            assert!(!why.is_broken(), "k = 48 should decline cleanly: {why:?}");
            declined += 1;
        }
        Ok(tensors) => {
            for settings in CubeStagedMatmulRoutine::packed_settings(&hw) {
                let err = CubeStagedMatmulRoutine::prepare(&hw, &tensors.problem(), &settings)
                    .expect_err("cube-staged should decline mxfp8 when k is not a multiple of 32");
                assert!(!err.is_broken(), "k = 48 should decline cleanly: {err:?}");
                declined += 1;
            }
            for settings in HypercubeLastArrivalMatmulRoutine::packed_settings(&hw) {
                let err =
                    HypercubeLastArrivalMatmulRoutine::prepare(&hw, &tensors.problem(), &settings)
                        .expect_err(
                            "hypercube should decline mxfp8 when k is not a multiple of 32",
                        );
                assert!(!err.is_broken(), "k = 48 should decline cleanly: {err:?}");
                declined += 1;
            }
        }
    }
    assert!(
        declined > 0,
        "k = 48 should record at least one explicit decline"
    );
}

/// Runs `(lhs, rhs)` at each row count in `rows_list` and depth `k`, explicitly asserting that
/// 1-block, 2-block and 4-block stages, a multi-stage ring, and hypercube-last-arrival each
/// launch and match the host reference.
fn assert_staged_depths_and_ring_kept(lhs: Stored, rhs: Stored, rows_list: &[usize], k: usize) {
    if skip_unless_matrix_instruction() {
        return;
    }
    for &rows in rows_list {
        let product = PackedProduct::of(lhs, rhs).m(rows).n(96).k(k);
        let checks: [(&str, Answers); 5] = [
            (
                "cube-staged 1-block",
                timed(
                    "cube-staged 1-block",
                    CubeStagedMatmulRoutine,
                    |hw| {
                        CubeStagedMatmulRoutine::packed_settings(hw)
                            .into_iter()
                            .filter(|s| {
                                s.microkernel.stage_steps.get() == 1
                                    && s.microkernel.pipelining.in_flight_stage_count.get() == 1
                            })
                            .take(1)
                            .collect()
                    },
                    &product,
                ),
            ),
            (
                "cube-staged 2-block",
                timed(
                    "cube-staged 2-block",
                    CubeStagedMatmulRoutine,
                    |hw| {
                        CubeStagedMatmulRoutine::packed_settings(hw)
                            .into_iter()
                            .filter(|s| {
                                s.microkernel.stage_steps.get() == 2
                                    && s.microkernel.pipelining.in_flight_stage_count.get() == 1
                            })
                            .take(1)
                            .collect()
                    },
                    &product,
                ),
            ),
            (
                "cube-staged 4-block",
                timed(
                    "cube-staged 4-block",
                    CubeStagedMatmulRoutine,
                    |hw| {
                        CubeStagedMatmulRoutine::packed_settings(hw)
                            .into_iter()
                            .filter(|s| {
                                s.microkernel.stage_steps.get() == 4
                                    && s.microkernel.pipelining.in_flight_stage_count.get() == 1
                            })
                            .take(1)
                            .collect()
                    },
                    &product,
                ),
            ),
            (
                "cube-staged multi-stage ring",
                timed(
                    "cube-staged multi-stage ring",
                    CubeStagedMatmulRoutine,
                    |hw| {
                        CubeStagedMatmulRoutine::packed_settings(hw)
                            .into_iter()
                            .filter(|s| {
                                s.microkernel.pipelining.in_flight_stage_count.get() > 1
                                    && s.microkernel.stage_steps.get() <= 2
                            })
                            .take(1)
                            .collect()
                    },
                    &product,
                ),
            ),
            (
                "hypercube-last-arrival lead",
                timed(
                    "hypercube-last-arrival lead",
                    HypercubeLastArrivalMatmulRoutine,
                    |hw| {
                        HypercubeLastArrivalMatmulRoutine::packed_settings(hw)
                            .into_iter()
                            .take(1)
                            .collect()
                    },
                    &product,
                ),
            ),
        ];
        for (label, answers) in checks {
            let first: String = answers
                .wrong
                .iter()
                .flat_map(|case| case.chars())
                .take(2000)
                .collect();
            assert!(
                answers.wrong.is_empty(),
                "{label} (m={rows}, k={k}): {} misread, the first:\n{first}",
                answers.wrong.len()
            );
            assert!(
                answers.matched > 0,
                "{label} (m={rows}, k={k}): setting refused ({:?})",
                answers.reasons
            );
        }
    }
}

/// The plane shuffle and the cube shuffle, each at its lead against a packed rhs.
fn shuffle_leads(product: &PackedProduct) -> [Answers; 2] {
    [
        timed(
            "plane-shuffle PACKED",
            PlaneShuffleMatmulRoutine,
            |_| vec![PlaneShuffleMatmulRoutineSettings::PACKED],
            product,
        ),
        timed(
            "cube-shuffle PACKED",
            CubeShuffleMatmulRoutine,
            |_| vec![CubeShuffleMatmulRoutineSettings::PACKED],
            product,
        ),
    ]
}

/// The staged cube and the hypercube, each at the first packed setting it lists.
fn staged_leads(product: &PackedProduct) -> [Answers; 2] {
    [
        timed(
            "cube-staged lead",
            CubeStagedMatmulRoutine,
            |hw| {
                let listed = CubeStagedMatmulRoutine::packed_settings(hw);
                listed.into_iter().take(1).collect()
            },
            product,
        ),
        timed(
            "hypercube-last-arrival lead",
            HypercubeLastArrivalMatmulRoutine,
            |hw| {
                let listed = HypercubeLastArrivalMatmulRoutine::packed_settings(hw);
                listed.into_iter().take(1).collect()
            },
            product,
        ),
    ]
}

/// Runs the control, then the finer weights, `rows` rows deep through `launch`.
fn assert_small_weights_kept(rows: usize, launch: fn(&PackedProduct) -> [Answers; 2]) {
    if skip_unless_matrix_instruction() {
        return;
    }
    for format in [
        PackedFormat::Mxfp8OnE4M3Steps,
        PackedFormat::Mxfp8FinerThanE4M3,
    ] {
        let product = PackedProduct::of(
            Stored::Fp8RowsBetweenPeaks,
            Stored::Packed { format, seed: 5 },
        )
        .m(rows)
        .n(96)
        .k(512);
        let answers = launch(&product);
        let launched: usize = answers.iter().map(|a| a.matched + a.wrong.len()).sum();
        let wrong: Vec<String> = answers.into_iter().flat_map(|a| a.wrong).collect();
        let first: String = wrong
            .iter()
            .flat_map(|case| case.chars())
            .take(2000)
            .collect();
        assert!(
            wrong.is_empty(),
            "{format:?}: {} misread, the first:\n{first}",
            wrong.len()
        );
        assert!(launched > 0, "{format:?}: no routine launched");
    }
}

/// [`answered`] for one product, a line before and after it. Written to `stderr` itself, which the
/// test harness does not capture, so a run cut short still shows where it was.
fn timed<R, M, SM>(
    name: &str,
    routine: R,
    settings: impl FnOnce(&Hardware) -> Vec<R::Settings>,
    product: &PackedProduct,
) -> Answers
where
    R: MatmulRoutine<M, SM>,
    M: MatmulMicrokernel,
    R::Settings: Clone,
{
    log(format_args!("{name}: launching {product:?}"));
    let start = Instant::now();
    let answers = answered(routine, settings, core::slice::from_ref(product));
    log(format_args!(
        "{name}: {} matched, {} wrong, {} refused {:?}, in {:.1?}",
        answers.matched,
        answers.wrong.len(),
        answers.refused,
        answers.reasons,
        start.elapsed()
    ));
    answers
}

fn log(line: core::fmt::Arguments<'_>) {
    let mut stderr = std::io::stderr().lock();
    // A line lost to a closed stream changes no verdict.
    let _ = writeln!(stderr, "{line}").and_then(|()| stderr.flush());
}

/// `products` at every packed setting of the staged cube: every setting that admits a product must
/// match the host reference, and a device that declines every setting skips cleanly.
fn check_staged(products: &[PackedProduct]) {
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let cases = staged.at(
        CubeStagedMatmulRoutine::packed_settings(staged.hw()),
        products,
    );
    staged.check(cases);
}
