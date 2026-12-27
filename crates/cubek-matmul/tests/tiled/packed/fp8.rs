//! 8-bit floats under one scale a row against MXFP4 under one scale a column, as an MXFP8 activation
//! meets an MXFP4 weight: both outer scales factored out of the sum.

use std::io::Write;
use std::time::Instant;

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore};
use cubecl::zspace::Tiling;
use cubecl::zspace::metadata::Metadata;
use cubecl_common::e4m3;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeShuffleMatmulRoutineSettings, CubeStagedMatmulRoutine,
    HypercubeLastArrivalMatmulRoutine, MatmulRoutine, PlaneShuffleMatmulRoutine,
    PlaneShuffleMatmulRoutineSettings,
};
use cubek_matmul::tiled::storage::{matrix_storage, tile};
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M};
use cubek_test_utils::ScopeChecker;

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

/// `e5m2` codes cannot land in an `e4m3` stage without rounding, so the staged cube declines
/// every packed setting while plane shuffle decodes in `f32` and matches at few rows.
#[test]
fn rows_of_fp8_answer_beside_mxfp8_e5m2() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let staged_product = beside(Fp8Layout::Rows, PackedFormat::Mxfp8E5M2)
        .m(128)
        .n(128)
        .k(256);
    let declined = timed(
        "cube-staged e5m2",
        CubeStagedMatmulRoutine,
        CubeStagedMatmulRoutine::packed_settings,
        &staged_product,
    );
    assert_all_declined("cube-staged e5m2", &declined);

    let decode_product = beside(Fp8Layout::Rows, PackedFormat::Mxfp8E5M2)
        .m(4)
        .n(96)
        .k(512);
    let served = timed(
        "plane-shuffle e5m2",
        PlaneShuffleMatmulRoutine,
        |_| vec![PlaneShuffleMatmulRoutineSettings::PACKED],
        &decode_product,
    );
    assert_matched("plane-shuffle e5m2", &served);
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

/// Non-periodic row and block scales spanning 6 binades (`2^-13..=2^-7`) stay exact under one
/// matrix shift across 1, 2 and 4 scale blocks per stage, plus hypercube last-arrival.
#[test]
fn fp8_rows_keep_mxfp8_spread_scales_across_block_steps() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let product = beside(Fp8Layout::Rows, PackedFormat::Mxfp8SpreadWithinBound)
        .m(128)
        .n(128)
        .k(512);
    for steps in [1usize, 2, 4] {
        let label = format!("cube-staged spread steps={steps}");
        let answers = timed(
            &label,
            CubeStagedMatmulRoutine,
            |hw| single_stage_setting(hw, steps),
            &product,
        );
        assert_matched(&label, &answers);
    }
    let ring = timed(
        "cube-staged spread ring steps=2",
        CubeStagedMatmulRoutine,
        |hw| ring_settings(hw, 2),
        &product,
    );
    assert_matched("cube-staged spread ring steps=2", &ring);
    let hypercube = timed(
        "hypercube-last-arrival spread lead",
        HypercubeLastArrivalMatmulRoutine,
        |hw| {
            HypercubeLastArrivalMatmulRoutine::packed_settings(hw)
                .into_iter()
                .take(1)
                .collect()
        },
        &product,
    );
    assert_matched("hypercube-last-arrival spread lead", &hypercube);
}

/// Large non-periodic row and block scales (`2^104..=2^110`) stay finite and match the host
/// reference under a negative matrix shift, where unshifted decoding overflows `e4m3`.
#[test]
fn fp8_rows_keep_mxfp8_largest_scales() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let product = PackedProduct::of(
        Stored::Fp8RowsBetweenPeaks,
        Stored::Packed {
            format: PackedFormat::Mxfp8LargestScales,
            seed: 5,
        },
    )
    .m(128)
    .n(96)
    .k(512);
    let answers = staged_leads(&product);
    assert_matched("cube-staged largest", &answers[0]);
    assert_matched("hypercube largest", &answers[1]);
}

/// Tile-ordered MXFP8 weights carry the same permutation-invariant matrix shift and match on
/// staged cube and hypercube last-arrival.
#[test]
fn fp8_rows_keep_mxfp8_in_tile_order() {
    use cubek_std::layout::tile_order::TileWords;
    if skip_unless_matrix_instruction() {
        return;
    }
    let product = PackedProduct::of(
        Stored::Fp8Rows {
            layout: Fp8Layout::Rows,
        },
        Stored::PackedInExplicitTiles {
            format: PackedFormat::Mxfp8SpreadWithinBound,
            seed: 5,
            words: TileWords::RowByRow,
            tile: (128, 8),
        },
    )
    .m(128)
    .n(128)
    .k(512);
    let answers = staged_leads(&product);
    assert_matched("cube-staged tiled mxfp8", &answers[0]);
    assert_matched("hypercube tiled mxfp8", &answers[1]);
}

/// Understating `max_block_scale_exp` by 1 pushes peak `448` blocks past `e4m3`'s ceiling to
/// `896`, so the exact same kernel that passes with the certified exponent fails validation when
/// understated by 1.
#[test]
fn fp8_rows_fail_when_mxfp8_exponent_is_understated_by_one() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let certified = beside(Fp8Layout::Rows, PackedFormat::Mxfp8SpreadWithinBound)
        .m(128)
        .n(128)
        .k(512);
    let ok = timed(
        "cube-staged certified e_max=-7",
        CubeStagedMatmulRoutine,
        lead_staged_setting,
        &certified,
    );
    assert_matched("cube-staged certified e_max=-7", &ok);

    let understated = PackedProduct::of(
        Stored::Fp8Rows {
            layout: Fp8Layout::Rows,
        },
        Stored::PackedWithExp {
            format: PackedFormat::Mxfp8SpreadWithinBound,
            seed: 5,
            max_exp: Some(-8),
        },
    )
    .m(128)
    .n(128)
    .k(512);
    let bad = timed(
        "cube-staged understated e_max=-8",
        CubeStagedMatmulRoutine,
        lead_staged_setting,
        &understated,
    );
    assert_eq!(
        bad.matched, 0,
        "understating e_max by 1 must not pass validation"
    );
    assert!(
        !bad.wrong.is_empty(),
        "understating e_max by 1 must launch and fail validation, got refused {:?}",
        bad.reasons
    );
}

/// Odd multiples of 32 along `K` (`k = 480`, 15 blocks) run on 1-block staged settings, while
/// shapes where `K` does not divide 32 (`k = 48`) decline every staged setting cleanly.
#[test]
fn fp8_rows_keep_mxfp8_at_odd_multiple_of_block_and_decline_unaligned_k() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let odd_blocks = beside(Fp8Layout::Rows, PackedFormat::Mxfp8SpreadWithinBound)
        .m(128)
        .n(128)
        .k(480);
    let one_block = timed(
        "cube-staged k=480 steps=1",
        CubeStagedMatmulRoutine,
        |hw| single_stage_setting(hw, 1),
        &odd_blocks,
    );
    assert_matched("cube-staged k=480 steps=1", &one_block);

    let unaligned = beside(Fp8Layout::Rows, PackedFormat::Mxfp8SpreadWithinBound)
        .m(128)
        .n(128)
        .k(48);
    let declined = timed(
        "cube-staged k=48",
        CubeStagedMatmulRoutine,
        CubeStagedMatmulRoutine::packed_settings,
        &unaligned,
    );
    assert_all_declined("cube-staged k=48", &declined);
}

/// MXFP8 weights with no certified exponent (`None`, `127`, `-127`) decline every staged cube
/// and hypercube last-arrival packed setting cleanly rather than rounding silently.
#[test]
fn fp8_rows_decline_uncertified_mxfp8_on_staged_cube() {
    if skip_unless_matrix_instruction() {
        return;
    }
    for exp in [None, Some(127), Some(-127)] {
        let product = PackedProduct::of(
            Stored::Fp8RowsBetweenPeaks,
            Stored::PackedWithExp {
                format: PackedFormat::Mxfp8FinerThanE4M3,
                seed: 5,
                max_exp: exp,
            },
        )
        .m(128)
        .n(96)
        .k(512);
        let staged = timed(
            &format!("cube-staged uncertified {exp:?}"),
            CubeStagedMatmulRoutine,
            CubeStagedMatmulRoutine::packed_settings,
            &product,
        );
        assert_all_declined(&format!("cube-staged uncertified {exp:?}"), &staged);
        let hypercube = timed(
            &format!("hypercube uncertified {exp:?}"),
            HypercubeLastArrivalMatmulRoutine,
            HypercubeLastArrivalMatmulRoutine::packed_settings,
            &product,
        );
        assert_all_declined(&format!("hypercube uncertified {exp:?}"), &hypercube);
    }
}

fn lead_staged_setting(
    hw: &Hardware,
) -> Vec<cubek_matmul::kernels::CubeStagedMatmulRoutineSettings> {
    CubeStagedMatmulRoutine::packed_settings(hw)
        .into_iter()
        .take(1)
        .collect()
}

fn single_stage_setting(
    hw: &Hardware,
    steps: usize,
) -> Vec<cubek_matmul::kernels::CubeStagedMatmulRoutineSettings> {
    CubeStagedMatmulRoutine::packed_settings(hw)
        .into_iter()
        .filter(|s| {
            s.microkernel.stage_steps.get() == steps
                && s.microkernel.pipelining.in_flight_stage_count.get() == 1
        })
        .take(1)
        .collect()
}

fn ring_settings(
    hw: &Hardware,
    steps: usize,
) -> Vec<cubek_matmul::kernels::CubeStagedMatmulRoutineSettings> {
    CubeStagedMatmulRoutine::packed_settings(hw)
        .into_iter()
        .filter(|s| {
            s.microkernel.stage_steps.get() == steps
                && s.microkernel.pipelining.in_flight_stage_count.get() > 1
        })
        .take(2)
        .collect()
}

fn assert_matched(label: &str, answers: &Answers) {
    let first: String = answers
        .wrong
        .iter()
        .flat_map(|case| case.chars())
        .take(2000)
        .collect();
    assert!(
        answers.wrong.is_empty(),
        "{label}: {} misread, the first:\n{first}",
        answers.wrong.len()
    );
    assert!(
        answers.matched > 0,
        "{label}: no setting matched (refused {}: {:?})",
        answers.refused,
        answers.reasons
    );
}

fn assert_all_declined(label: &str, answers: &Answers) {
    assert_eq!(
        answers.matched, 0,
        "{label}: expected every setting to decline, but {} matched",
        answers.matched
    );
    assert!(
        answers.wrong.is_empty(),
        "{label}: expected clean declines, got {:?}",
        answers.wrong
    );
    assert!(
        answers.refused > 0,
        "{label}: no settings were evaluated"
    );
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
