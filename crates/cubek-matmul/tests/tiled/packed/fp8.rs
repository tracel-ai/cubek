//! 8-bit floats under one scale a row against MXFP4 under one scale a column, as an MXFP8 activation
//! meets an MXFP4 weight: both outer scales factored out of the sum.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore};
use cubecl::zspace::Tiling;
use cubecl::zspace::metadata::Metadata;
use cubecl_common::e4m3;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeStagedMatmulRoutine, HypercubeLastArrivalMatmulRoutine,
    HypercubeShuffleLastArrivalMatmulRoutine, PlaneShuffleMatmulRoutine,
};
use cubek_matmul::tiled::storage::{matrix_storage, tile};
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

/// Beside `e5m2` columns under block scales alone, small as weights are: none is lost. A deeper
/// product sums more roundings to `e4m3` than the tolerance allows.
#[test]
fn rows_of_fp8_answer_beside_mxfp8_e5m2() {
    let product = beside(Fp8Layout::Rows, PackedFormat::Mxfp8E5M2);
    check_staged(&[product.m(128).n(128).k(256)]);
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
/// `e4m3` steps by `2^-9`, against rows of `e4m3` under a scale each, at few rows and at many.
///
/// Every value and partial sum is exact in `f32`, so a product differs from the host's only by its
/// `bf16` output, at most `2^-8` of it, under the `1e-2` allowed. One that rounds each weight times
/// its block scale to `e4m3` reads [1, 5, 9, 13] as [0, 4, 8, 12] quarter steps and loses a
/// seventh. The same weights on `e4m3`'s steps are the control: that rounding leaves them whole.
#[test]
fn rows_of_fp8_keep_the_digits_of_small_mxfp8_weights() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let control = answered_by_row_count(PackedFormat::Mxfp8OnE4M3Steps);
    assert_none_wrong("weights on e4m3's steps", control);
    let finer = answered_by_row_count(PackedFormat::Mxfp8FinerThanE4M3);
    assert_none_wrong("weights finer than e4m3's steps", finer);
}

/// Every routine that takes a packed product, at every packed setting it lists, against weights of
/// `format`: the few-rows routines at up to 32 rows, the many-rows ones past them.
fn answered_by_row_count(format: PackedFormat) -> [(&'static str, Answers); 6] {
    let product = |rows| {
        PackedProduct::of(
            Stored::Fp8RowsBetweenPeaks,
            Stored::Packed { format, seed: 5 },
        )
        .m(rows)
        .n(96)
        .k(512)
    };
    let few = [product(4), product(32)];
    let many = [product(33), product(128)];
    [
        (
            "plane-shuffle, few rows",
            answered(
                PlaneShuffleMatmulRoutine,
                PlaneShuffleMatmulRoutine::packed_settings,
                &few,
            ),
        ),
        (
            "cube-shuffle, few rows",
            answered(
                CubeShuffleMatmulRoutine,
                CubeShuffleMatmulRoutine::packed_settings,
                &few,
            ),
        ),
        (
            "cube-staged one step, few rows",
            answered(
                CubeStagedMatmulRoutine,
                |_| CubeStagedMatmulRoutine::packed_one_step_settings(),
                &few,
            ),
        ),
        (
            "hypercube-shuffle, few rows",
            answered(
                HypercubeShuffleLastArrivalMatmulRoutine,
                HypercubeShuffleLastArrivalMatmulRoutine::packed_settings,
                &few,
            ),
        ),
        (
            "cube-staged, many rows",
            answered(
                CubeStagedMatmulRoutine,
                CubeStagedMatmulRoutine::packed_settings,
                &many,
            ),
        ),
        (
            "hypercube, many rows",
            answered(
                HypercubeLastArrivalMatmulRoutine,
                HypercubeLastArrivalMatmulRoutine::packed_settings,
                &many,
            ),
        ),
    ]
}

/// Fails on the first misread of `lists`, and where no setting launched at few rows or at many.
fn assert_none_wrong(weights: &str, lists: [(&'static str, Answers); 6]) {
    let (mut wrong, mut few, mut many) = (Vec::new(), 0, 0);
    for (list, answers) in lists {
        let launched = answers.matched + answers.wrong.len();
        println!(
            "{weights}, {list}: {} matched, {} wrong, {} refused: {:?}",
            answers.matched,
            answers.wrong.len(),
            answers.refused,
            answers.reasons
        );
        match list.ends_with("few rows") {
            true => few += launched,
            false => many += launched,
        }
        wrong.extend(answers.wrong);
    }
    let first: String = wrong
        .iter()
        .take(1)
        .flat_map(|case| case.chars().take(2000))
        .collect();
    assert!(
        wrong.is_empty(),
        "{weights}: {} misread, the first:\n{first}",
        wrong.len()
    );
    assert!(
        few > 0 && many > 0,
        "{weights}: {few} launched at few rows, {many} at many"
    );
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
