//! 8-bit floats under one scale a row against MXFP4 under one scale a column, as an MXFP8 activation
//! meets an MXFP4 weight: both outer scales factored out of the sum.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::stage::StagedOperands;
use cubecl::zspace::Tiling;
use cubecl::zspace::metadata::Metadata;
use cubecl_common::e4m3;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeShuffleMatmulRoutineSettings, CubeStagedMatmulRoutine,
    HypercubeLastArrivalMatmulRoutine, MATMUL_PACKED_WALK_PAST_K, PlaneShuffleMatmulRoutine,
    PlaneShuffleMatmulRoutineSettings,
};
use cubek_matmul::tiled::storage::{matrix_storage, tile};
use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::Microkernel;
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

/// `[k, n]` matrix of `e4m3` values under one per-tensor `f32` scale, for testing a packed
/// left-hand side beside an 8-bit float right-hand side.
pub(crate) struct Fp8PerTensor {
    k: usize,
    n: usize,
}

impl Fp8PerTensor {
    const SCALE: f32 = 0.75;

    pub(crate) fn of([k, n]: [usize; 2]) -> Self {
        Self { k, n }
    }

    pub(crate) fn stored(&self, client: &Client) -> StoredTensor {
        let values = upload(client, &[self.k, self.n], &self.values());
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_store(QuantStore::Native)
            .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
        StoredTensor::of_quantized(
            client,
            &Hardware::from_client(client),
            values.into_binding(),
            scheme,
            upload(client, &[1, 1], &[Self::SCALE]),
            None,
            [K, N],
        )
        .expect("one per-tensor scale over 8-bit floats")
    }

    pub(crate) fn dequantized(&self) -> Vec<f32> {
        self.values()
            .into_iter()
            .map(|value| value.to_f32() * Self::SCALE)
            .collect()
    }

    fn values(&self) -> Vec<e4m3> {
        (0..self.k * self.n).map(Fp8Rows::mixed).collect()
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
    let declined = answered(
        CubeStagedMatmulRoutine,
        CubeStagedMatmulRoutine::packed_settings,
        core::slice::from_ref(&staged_product),
    );
    assert_declined_with(
        "cube-staged e5m2",
        &declined,
        <CubeStagedMatmulMicrokernel as Microkernel>::DECLINE,
    );

    let decode_product = beside(Fp8Layout::Rows, PackedFormat::Mxfp8E5M2)
        .m(4)
        .n(96)
        .k(512);
    let served = answered(
        PlaneShuffleMatmulRoutine,
        |_| vec![PlaneShuffleMatmulRoutineSettings::PACKED],
        core::slice::from_ref(&decode_product),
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
/// matrix shift across 1, 2 and 4 scale blocks per stage, multi-stage rings, and hypercube
/// last-arrival.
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
        let answers = answered(
            CubeStagedMatmulRoutine,
            |hw| single_stage_setting(hw, steps),
            core::slice::from_ref(&product),
        );
        assert_matched(&label, &answers);
    }
    let ring = answered(
        CubeStagedMatmulRoutine,
        |hw| ring_settings(hw, 2),
        core::slice::from_ref(&product),
    );
    assert_matched("cube-staged spread ring steps=2", &ring);
    let hypercube = answered(
        HypercubeLastArrivalMatmulRoutine,
        lead_hypercube_setting,
        core::slice::from_ref(&product),
    );
    assert_matched("hypercube-last-arrival spread lead", &hypercube);
}

/// Two-level MXFP8 (`ue8m0` block scales plus a per-tensor `f32` outer scale) composes its outer
/// scale with the inverse matrix shift on both staged cube and hypercube last-arrival.
#[test]
fn fp8_rows_keep_two_level_mxfp8_spread_scales() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let product = beside(Fp8Layout::Rows, PackedFormat::Mxfp8SpreadTensorFactored)
        .m(128)
        .n(128)
        .k(512);
    for (label, answers) in staged_leads(&product) {
        assert_matched(label, &answers);
    }
}

/// A packed MXFP8 left-hand side beside an 8-bit float right-hand side shifts and matches on
/// staged cube when certified, and declines in `prepare` with `UNSHIFTED_FP8_SCALES` when not.
#[test]
fn fp8_packed_lhs_keeps_mxfp8_spread_scales() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let certified = PackedProduct::of(
        Stored::Packed {
            format: PackedFormat::Mxfp8SpreadWithinBound,
            seed: 5,
        },
        Stored::Fp8PerTensor,
    )
    .m(128)
    .n(128)
    .k(512);
    let served = answered(
        CubeStagedMatmulRoutine,
        lead_both_staged_setting,
        core::slice::from_ref(&certified),
    );
    assert_matched("cube-staged packed lhs", &served);

    let uncertified = PackedProduct::of(
        Stored::PackedWithExp {
            format: PackedFormat::Mxfp8SpreadWithinBound,
            seed: 5,
            max_exp: None,
        },
        Stored::Fp8PerTensor,
    )
    .m(128)
    .n(128)
    .k(512);
    let declined = answered(
        CubeStagedMatmulRoutine,
        lead_both_staged_setting,
        core::slice::from_ref(&uncertified),
    );
    assert_declined_with(
        "cube-staged uncertified packed lhs",
        &declined,
        &CubeStagedMatmulMicrokernel::UNSHIFTED_FP8_SCALES.to_string(),
    );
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
    for (label, answers) in staged_leads(&product) {
        assert_matched(label, &answers);
    }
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
    for (label, answers) in staged_leads(&product) {
        assert_matched(label, &answers);
    }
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
    let ok = answered(
        CubeStagedMatmulRoutine,
        lead_staged_setting,
        core::slice::from_ref(&certified),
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
    let bad = answered(
        CubeStagedMatmulRoutine,
        lead_staged_setting,
        core::slice::from_ref(&understated),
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
/// 2-block settings decline with `MATMUL_PACKED_WALK_PAST_K`.
#[test]
fn fp8_rows_keep_mxfp8_at_odd_multiple_of_block() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let odd_blocks = beside(Fp8Layout::Rows, PackedFormat::Mxfp8SpreadWithinBound)
        .m(128)
        .n(128)
        .k(480);
    let one_block = answered(
        CubeStagedMatmulRoutine,
        |hw| single_stage_setting(hw, 1),
        core::slice::from_ref(&odd_blocks),
    );
    assert_matched("cube-staged k=480 steps=1", &one_block);

    let two_blocks = answered(
        CubeStagedMatmulRoutine,
        |hw| single_stage_setting(hw, 2),
        core::slice::from_ref(&odd_blocks),
    );
    assert_declined_with(
        "cube-staged k=480 steps=2",
        &two_blocks,
        &MATMUL_PACKED_WALK_PAST_K.to_string(),
    );
}

/// MXFP8 weights with no certified exponent (`None`, `127`, `-127`) decline every staged cube
/// and hypercube last-arrival packed setting in `prepare` with `UNSHIFTED_FP8_SCALES`.
#[test]
fn fp8_rows_decline_uncertified_mxfp8_on_staged_cube() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let expected = CubeStagedMatmulMicrokernel::UNSHIFTED_FP8_SCALES.to_string();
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
        let staged = answered(
            CubeStagedMatmulRoutine,
            CubeStagedMatmulRoutine::packed_settings,
            core::slice::from_ref(&product),
        );
        assert_declined_with(
            &format!("cube-staged uncertified {exp:?}"),
            &staged,
            &expected,
        );
        let hypercube = answered(
            HypercubeLastArrivalMatmulRoutine,
            HypercubeLastArrivalMatmulRoutine::packed_settings,
            core::slice::from_ref(&product),
        );
        assert_declined_with(
            &format!("hypercube uncertified {exp:?}"),
            &hypercube,
            &expected,
        );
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

fn lead_both_staged_setting(
    hw: &Hardware,
) -> Vec<cubek_matmul::kernels::CubeStagedMatmulRoutineSettings> {
    CubeStagedMatmulRoutine::packed_settings(hw)
        .into_iter()
        .filter(|s| s.microkernel.staged == StagedOperands::Both)
        .take(1)
        .collect()
}

fn lead_hypercube_setting(
    hw: &Hardware,
) -> Vec<cubek_matmul::kernels::HypercubeLastArrivalMatmulRoutineSettings> {
    HypercubeLastArrivalMatmulRoutine::packed_settings(hw)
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

fn assert_declined_with(label: &str, answers: &Answers, expected_why: &str) {
    assert_eq!(
        answers.matched, 0,
        "{label}: expected every setting to decline, but {} matched",
        answers.matched
    );
    assert!(
        answers.wrong.is_empty(),
        "{label}: expected clean declines (no panics or broken), got {:?}",
        answers.wrong
    );
    assert!(answers.refused > 0, "{label}: no settings were evaluated");
    assert!(
        answers
            .reasons
            .iter()
            .any(|reason| reason.contains(expected_why)),
        "{label}: expected decline containing {expected_why:?}, got {:?}",
        answers.reasons
    );
}

/// Depth of the small-weights test products.
const SMALL_WEIGHTS_K: usize = 512;

/// Smallest `K` that gives `CubeShuffleMatmulRoutineSettings::PACKED` at least two turns of `K`
/// at both plane width 32 and plane width 64 for `N = 96`: `depth_element_count = 128`,
/// `unit_count_along_k = 2`, `groups_along_n` 16 or 32 (dividing 96), and `turns = 3`.
/// Every product and partial sum stays exact in `f32` (at most `744 * 80 * 2^-11`).
const CUBE_SHUFFLE_TWO_TURN_K: usize = 768;

/// The plane shuffle and the cube shuffle, each at its lead against a packed rhs.
fn shuffle_leads(product: &PackedProduct) -> [(&'static str, Answers); 2] {
    let cube_product = product.clone().k(CUBE_SHUFFLE_TWO_TURN_K);
    [
        (
            "plane-shuffle PACKED",
            answered(
                PlaneShuffleMatmulRoutine,
                |_| vec![PlaneShuffleMatmulRoutineSettings::PACKED],
                core::slice::from_ref(product),
            ),
        ),
        (
            "cube-shuffle PACKED",
            answered(
                CubeShuffleMatmulRoutine,
                |_| vec![CubeShuffleMatmulRoutineSettings::PACKED],
                core::slice::from_ref(&cube_product),
            ),
        ),
    ]
}

/// The staged cube and the hypercube, each at the first packed setting it lists.
fn staged_leads(product: &PackedProduct) -> [(&'static str, Answers); 2] {
    [
        (
            "cube-staged lead",
            answered(
                CubeStagedMatmulRoutine,
                lead_staged_setting,
                core::slice::from_ref(product),
            ),
        ),
        (
            "hypercube-last-arrival lead",
            answered(
                HypercubeLastArrivalMatmulRoutine,
                lead_hypercube_setting,
                core::slice::from_ref(product),
            ),
        ),
    ]
}

/// Runs the control, then the finer weights, `rows` rows deep through every routine `launch` names.
fn assert_small_weights_kept(
    rows: usize,
    launch: fn(&PackedProduct) -> [(&'static str, Answers); 2],
) {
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
        .k(SMALL_WEIGHTS_K);
        for (name, answers) in launch(&product) {
            assert_matched(&format!("{format:?} {name}"), &answers);
        }
    }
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
