//! A packed activation, as W4A4 runs a projection: against a float weight, and against a packed
//! one, through the cube staged routines that stage a packed input for a matrix instruction.

use cubek_matmul::kernels::{
    CubeStagedFillerMatmulRoutine, CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings,
    CubeStagedTmaStoredMatmulRoutine, HypercubeLastArrivalMatmulRoutine, PlaneShuffleMatmulRoutine,
};
use cubek_test_utils::ScopeChecker;

use crate::matmul::Declines;
use crate::tiled::ByRoutine;
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};

/// NVFP4 activations against a `bf16` weight: a gated-delta projection 48 columns wide at a
/// prompt's rows, and the same 44 wide. A box 32 columns wide reaches past the weight's columns,
/// which binds it at a width dividing them; on an RTX PRO 6000 a box bound eight wide past 48,
/// which no mask stated, refused to bind and the model did not load.
#[test]
fn a_packed_activation_against_a_float_weight_answers_at_every_setting() {
    let projection = PackedProduct::of(
        Stored::Packed {
            format: PackedFormat::Nvfp4,
            seed: 1,
        },
        Stored::Bf16,
    )
    .m(64)
    .k(512);
    let products = [projection.clone().n(48), projection.n(44)];
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let settings = [
        CubeStagedMatmulRoutine::packed_settings(staged.hw()),
        CubeStagedMatmulRoutine::packed_one_step_settings(),
    ]
    .concat();
    staged.check(staged.at(settings, &products));
}

/// Activations against a weight in the same block-scaled format, NVFP4, MXFP4 and MXFP8, a
/// model's projections at a prompt's rows, and at rows and columns no box divides, a prompt's
/// ragged last chunk: every box past the matrix's edge reads zeros and writes nothing. On an RTX
/// PRO 6000 every setting whose planes hold a grid of block-scaled fragments, rather than one,
/// answered zero: the grid's fragments were loaded into copies and contracted unwritten, and the
/// model's prompt was lost. MXFP4 and MXFP8 once reached no block-scaled instruction: a step of
/// it held part of a word of their scales, which they are now read one at a time for.
#[test]
fn a_packed_activation_against_a_packed_weight_answers_at_every_setting() {
    let products: Vec<PackedProduct> = [
        PackedFormat::Nvfp4,
        PackedFormat::Mxfp4,
        PackedFormat::Mxfp8,
    ]
    .into_iter()
    .flat_map(|format| {
        let both = PackedProduct::of(
            Stored::Packed { format, seed: 1 },
            Stored::Packed { format, seed: 2 },
        )
        .k(512);
        [both.clone().m(64).n(128), both.m(33).n(96)]
    })
    .collect();
    let products = products.as_slice();

    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let settings = [
        CubeStagedMatmulRoutine::packed_settings(staged.hw()),
        CubeStagedMatmulRoutine::block_scaled_settings(staged.hw()),
        vec![CubeStagedMatmulRoutineSettings::DEFAULT],
    ]
    .concat();
    staged.check(staged.at(settings, products));

    let filler = ByRoutine::new(CubeStagedFillerMatmulRoutine, Declines::AsItStates);
    filler.check(filler.at(
        CubeStagedFillerMatmulRoutine::packed_settings(filler.hw()),
        products,
    ));

    let stored = ByRoutine::new(CubeStagedTmaStoredMatmulRoutine, Declines::AsItStates);
    stored.check(stored.at(
        CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(stored.hw()),
        products,
    ));

    let hypercube = ByRoutine::new(HypercubeLastArrivalMatmulRoutine, Declines::AsItStates);
    hypercube.check(hypercube.at(
        HypercubeLastArrivalMatmulRoutine::block_scaled_settings(hypercube.hw()),
        products,
    ));
}

/// MXFP4 and MXFP8 activations against a weight in the same format at a `k` whose row of block
/// scales is whole 32-bit words (92 bytes) or not (90 bytes, a `k` of 2880): the block-scaled
/// instruction must run on a device that has one, never fall back to a refusal.
#[test]
fn a_packed_activation_against_a_packed_weight_answers_at_a_k_of_whole_words_of_scales() {
    block_scaled_launches_at_k(2944);
}

#[test]
fn a_packed_activation_against_a_packed_weight_answers_at_a_k_of_part_of_a_word_of_scales() {
    block_scaled_launches_at_k(2880);
}

fn block_scaled_launches_at_k(k: usize) {
    block_scaled_launches(k, &[(64, 128), (33, 96)]);
}

/// The widths of a 2880-wide model's projections, on a few rows: the host reference bounds the
/// rows.
#[test]
fn a_packed_activation_against_a_packed_weight_answers_at_wide_n() {
    for k in [2944, 2880] {
        block_scaled_launches(k, &[(32, 2880), (32, 5760)]);
    }
}

fn block_scaled_launches(k: usize, shapes: &[(usize, usize)]) {
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let settings = CubeStagedMatmulRoutine::block_scaled_settings(staged.hw());
    if settings.is_empty() {
        return;
    }
    for format in [PackedFormat::Mxfp4, PackedFormat::Mxfp8] {
        let both = PackedProduct::of(
            Stored::Packed { format, seed: 1 },
            Stored::Packed { format, seed: 2 },
        )
        .k(k);
        let products: Vec<_> = shapes
            .iter()
            .map(|&(m, n)| both.clone().m(m).n(n))
            .collect();
        // The routines that fill or store by other engines answer correctly or decline with a
        // cause: the hypercube routine's unit-filled settings serve a `k` of part of a word of
        // scales, and the filler and the TMA-stored routine are never wrong.
        let filler = ByRoutine::new(CubeStagedFillerMatmulRoutine, Declines::AsItStates);
        let stored = ByRoutine::new(CubeStagedTmaStoredMatmulRoutine, Declines::AsItStates);
        let hypercube = ByRoutine::new(HypercubeLastArrivalMatmulRoutine, Declines::AsItStates);
        let others = [
            (
                "filler",
                filler.attempt_all(filler.at(
                    CubeStagedFillerMatmulRoutine::packed_settings(filler.hw()),
                    &products,
                )),
            ),
            (
                "TMA-stored",
                stored.attempt_all(stored.at(
                    CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(stored.hw()),
                    &products,
                )),
            ),
            (
                "hypercube",
                hypercube.attempt_all(hypercube.at(
                    HypercubeLastArrivalMatmulRoutine::block_scaled_settings(hypercube.hw()),
                    &products,
                )),
            ),
        ];
        for (name, (launched, refused)) in others {
            assert!(
                launched > 0
                    || (!refused.is_empty() && refused.iter().all(|decline| !decline.is_broken())),
                "{format:?} at k = {k}: {name} neither launched nor declined with a cause"
            );
            if name == "hypercube" && format == PackedFormat::Mxfp8 && k % 128 != 0 {
                assert!(launched > 0, "{format:?} at k = {k}: hypercube served none");
            }
        }
        for product in products {
            let (launched, refused) = staged.attempt_all(staged.at(settings.clone(), &[product]));
            assert!(
                launched > 0,
                "{format:?} at k = {k}: no block-scaled setting launched of {}: {:?}",
                refused.len(),
                refused.first()
            );
        }
    }
}

/// Packed activations against a packed weight of another width, as a decode step mixing formats
/// runs: every packed setting of the plane shuffle. A `q8` activation against a `q4` weight is lined
/// at the eight values a step of the weight serves, two words of the activation; a `q4`
/// activation's word of eight against a `q8` weight's step of four is declined
/// (`PlaneShuffleMatmulMicrokernel::PACKED_LHS_READ_PAST_RHS`):
/// on an RTX PRO 6000 it once panicked compiling every setting.
#[test]
fn packed_inputs_of_two_widths_answer_or_are_declined_by_the_plane_shuffle() {
    let packed = |format, seed| Stored::Packed { format, seed };
    let product = |lhs, rhs| {
        PackedProduct::of(packed(lhs, 1), packed(rhs, 2))
            .m(8)
            .n(64)
            .k(1024)
    };
    let shuffle = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    shuffle.check_some(shuffle.at(
        PlaneShuffleMatmulRoutine::packed_settings(shuffle.hw()),
        &[product(PackedFormat::Q8, PackedFormat::Q4)],
    ));
    shuffle.check(shuffle.at(
        PlaneShuffleMatmulRoutine::packed_settings(shuffle.hw()),
        &[product(PackedFormat::Q4, PackedFormat::Q8)],
    ));
}

/// Tiled MXFP8 activations (`16×128` row-by-row tiles) against tiled MXFP8 weights (`128×8`
/// row-by-row tiles) across the block-scaled staged, TMA-stored, hypercube, and unit-registers
/// routines: manual-MMA settings whose cell walk leaves one operand staged in shared memory with
/// gathered block scales once panicked in `DimensionMap::get` when descending along an `[M, N]`
/// accumulator step that omitted the scale-block dimension.
#[test]
fn a_tiled_mxfp8_activation_against_a_tiled_mxfp8_weight_answers_at_every_setting() {
    use cubek_matmul::kernels::{UnitRegistersMatmulRoutine, UnitRegistersMatmulRoutineSettings};
    use cubek_std::layout::tile_order::TileWords;

    let lhs = Stored::PackedInExplicitTiles {
        format: PackedFormat::Mxfp8,
        seed: 3,
        words: TileWords::RowByRow,
        tile: (128, 16),
    };
    let rhs = Stored::PackedInExplicitTiles {
        format: PackedFormat::Mxfp8,
        seed: 7,
        words: TileWords::RowByRow,
        tile: (128, 8),
    };
    let both = PackedProduct::of(lhs, rhs).k(512);
    let products = [both.clone().m(64).n(128), both.m(128).n(256)];

    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedMatmulRoutine::block_scaled_settings(staged.hw()),
        &products,
    ));

    let stored = ByRoutine::new(CubeStagedTmaStoredMatmulRoutine, Declines::AsItStates);
    stored.check(stored.at(
        CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(stored.hw()),
        &products,
    ));

    let hypercube = ByRoutine::new(HypercubeLastArrivalMatmulRoutine, Declines::AsItStates);
    hypercube.check(hypercube.at(
        HypercubeLastArrivalMatmulRoutine::block_scaled_settings(hypercube.hw()),
        &products,
    ));

    let unit = ByRoutine::new(UnitRegistersMatmulRoutine, Declines::AsItStates);
    unit.check(unit.at([UnitRegistersMatmulRoutineSettings::DEFAULT], &products));
}
