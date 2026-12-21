//! Each block-scaled pair against itself through every routine that lists block-scaled settings,
//! one test a pair, so a device run of one stays within a short cap.

use cubek_matmul::kernels::{
    CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings, CubeStagedTmaStoredMatmulRoutine,
    HypercubeLastArrivalMatmulRoutine,
};
use cubek_test_utils::ScopeChecker;

use crate::matmul::Declines;
use crate::tiled::ByRoutine;
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};

/// Prompt rows, and rows and columns no box divides, of `format` against itself.
fn check_pair(format: PackedFormat) {
    let both = PackedProduct::of(
        Stored::Packed { format, seed: 1 },
        Stored::Packed { format, seed: 2 },
    )
    .k(512);
    let products = [both.clone().m(64).n(128), both.m(33).n(96)];

    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let settings = [
        CubeStagedMatmulRoutine::block_scaled_settings(staged.hw()),
        vec![CubeStagedMatmulRoutineSettings::DEFAULT],
    ]
    .concat();
    staged.check(staged.at(settings, &products));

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
}

#[test]
fn nvfp4_against_nvfp4_answers_at_every_block_scaled_setting() {
    check_pair(PackedFormat::Nvfp4);
}

#[test]
fn mxfp4_against_mxfp4_answers_at_every_block_scaled_setting() {
    check_pair(PackedFormat::Mxfp4);
}

#[test]
fn mxfp8_against_mxfp8_answers_at_every_block_scaled_setting() {
    check_pair(PackedFormat::Mxfp8);
}
