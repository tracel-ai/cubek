//! A packed activation, as W4A4 runs a projection: against a float weight, and against a packed
//! one, through the cube staged routines that stage a packed input for a matrix instruction.

use cubek_matmul::kernels::{
    CubeStagedFillerMatmulRoutine, CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings,
    CubeStagedTmaStoredMatmulRoutine, HypercubeLastArrivalMatmulRoutine, PlaneShuffleMatmulRoutine,
};
use cubek_std::block_scaled_nvfp4;
use cubek_test_utils::{ScopeChecker, TestOutcome, ValidationResult};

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

/// An NVFP4 pair answers where `K` holds an odd number of its scale words, so its last stage
/// reaches past the end of `K`: whole matrices, and an activation that is zero but in its last
/// word, which a dropped last stage answers with zeros. A refused setting is passed over, so each
/// family must launch at least one.
#[test]
fn a_packed_pair_answers_where_k_ends_inside_a_stage() {
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    if !block_scaled_nvfp4(staged.hw()) {
        TestOutcome::Validated(ValidationResult::Skipped(
            "needs an NVFP4 matrix instruction; the device offers none".to_string(),
        ))
        .enforce();
        return;
    }
    let hypercube = ByRoutine::new(HypercubeLastArrivalMatmulRoutine, Declines::AsItStates);
    let staged_settings = CubeStagedMatmulRoutine::block_scaled_settings(staged.hw());
    let hypercube_settings =
        HypercubeLastArrivalMatmulRoutine::block_scaled_settings(hypercube.hw());

    for k in [2112, 8256] {
        for activation in [PackedFormat::Nvfp4, PackedFormat::Nvfp4LastScaleWord] {
            let product = [PackedProduct::of(
                Stored::Packed {
                    format: activation,
                    seed: 1,
                },
                Stored::Packed {
                    format: PackedFormat::Nvfp4,
                    seed: 2,
                },
            )
            .m(64)
            .n(128)
            .k(k)];
            let (launched, refused) =
                staged.attempt_all(staged.at(staged_settings.clone(), &product));
            assert!(launched > 0, "staged, {product:?}: {refused:?}");
            let (launched, refused) =
                hypercube.attempt_all(hypercube.at(hypercube_settings.clone(), &product));
            assert!(launched > 0, "last arrival, {product:?}: {refused:?}");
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
