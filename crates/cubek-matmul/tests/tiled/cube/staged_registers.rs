//! The cube staged registers routine: a cube's units fill its stages and contract them in their
//! registers, on any device whose cubes hold the units and the shared memory a box asks.

use cubecl::zspace::shape;
use cubek_matmul::kernels::CubeStagedRegistersMatmulRoutineSettings;
use cubek_std::layout::tile_order::TileWords;
use cubek_test_utils::ScopeChecker;

use crate::matmul::{Broadcast, Declines, F16, F32, Product, RhsTiles};
use crate::tiled::ByRoutine;
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};

#[test]
fn every_setting_matches_the_host() {
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedRegistersMatmulRoutineSettings::list(staged.hw()),
        &Product::many_rows(),
    ));
}

/// A rhs laid along `K` whose runs land across the stage's rows, at extents its boxes, its stages
/// and its lines divide, and at ones only some or none of them do.
#[test]
fn every_setting_reads_a_col_rhs_at_whole_and_ragged_extents() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let products: Vec<Product> = [F16, F32]
        .into_iter()
        .flat_map(|element| {
            [
                (128, 256, 128),
                (100, 144, 96),
                (100, 136, 100),
                (33, 130, 100),
                (37, 129, 53),
            ]
            .map(|(m, n, k)| Product::of(element).m(m).n(n).k(k))
        })
        .flat_map(|product| [product.clone(), product.rhs_along_k()])
        .collect();
    staged.check(staged.at(
        CubeStagedRegistersMatmulRoutineSettings::list(staged.hw()),
        &products,
    ));
}

#[test]
fn every_setting_sums_i32_exactly() {
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedRegistersMatmulRoutineSettings::list(staged.hw()),
        &Product::integers(32),
    ));
}

/// Batches on both sides, broadcast from either, along two axes and through a stride of zero, a
/// single row and a single column, and an lhs laid along `M`.
#[test]
fn the_lead_matches_the_host_on_every_shape() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let product = Product::of(F16).m(48).n(80).k(64);
    let products = [
        product.clone().batched(shape![3], shape![3]),
        product.clone().rhs_along_k().batched(shape![3], shape![3]),
        product.clone().batched(shape![4], shape![1]),
        product.clone().rhs_along_k().batched(shape![1], shape![4]),
        product
            .clone()
            .rhs_along_k()
            .batched(shape![2, 1], shape![2, 3]),
        product
            .clone()
            .rhs_along_k()
            .batched(shape![2], shape![2])
            .broadcast(Broadcast::RhsBatch),
        product.clone().m(1),
        product.clone().n(1),
        product.clone().rhs_along_k().n(1),
        product.lhs_along_m(),
    ];
    staged.check(staged.at_lead(
        CubeStagedRegistersMatmulRoutineSettings::list(staged.hw()),
        &products,
    ));
}

/// The weight stored in `32 × 32` tiles beside a row-major activation.
#[test]
fn the_lead_reads_a_weight_stored_in_tiles() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let products = [F16, F32].map(|element| {
        Product::of(element).m(128).n(256).k(384).rhs_in(RhsTiles {
            n: 32,
            k: 32,
            in_reads: false,
        })
    });
    staged.check(staged.at_lead(
        CubeStagedRegistersMatmulRoutineSettings::list(staged.hw()),
        &products,
    ));
}

/// `f16` inputs into an `f32` output, and an output laid along its rows.
#[test]
fn the_lead_writes_a_wider_output_and_one_laid_along_its_rows() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let product = Product::of(F16).m(64).n(48).k(96);
    staged.check(staged.at_lead(
        CubeStagedRegistersMatmulRoutineSettings::list(staged.hw()),
        &[product.clone().writing(F32), product.out_along_m()],
    ));
}

/// Every packed format, its words along `K` and along `N`, decoded as the stages fill, at extents
/// the boxes divide and at ones they do not.
#[test]
fn every_packed_setting_matches_the_dequantized_product() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let products: Vec<PackedProduct> = [
        PackedFormat::Q8HalfScales,
        PackedFormat::Q8,
        PackedFormat::Q4,
        PackedFormat::Nvfp4,
        PackedFormat::Mxfp4,
        PackedFormat::Mxfp8,
    ]
    .into_iter()
    .flat_map(|format| {
        let along_k = |lhs| PackedProduct::of(lhs, Stored::Packed { format, seed: 5 });
        let along_n = |lhs| PackedProduct::of(lhs, Stored::PackedAlongN { format, seed: 7 });
        [
            along_k(Stored::Bf16).m(128).n(256).k(256),
            along_k(Stored::F16).m(100).n(144).k(96),
            along_k(Stored::Bf16).m(33).n(77).k(96),
            along_k(Stored::F16).m(33).n(77).k(96),
            along_n(Stored::F16).m(128).n(256).k(256),
            along_n(Stored::Bf16).m(100).n(96).k(77),
        ]
    })
    .collect();
    let cases = staged.at(
        CubeStagedRegistersMatmulRoutineSettings::list(staged.hw()),
        &products,
    );
    staged.check(cases);
}

/// A packed activation beside a float weight, both inputs packed, and a weight in tile order.
#[test]
fn the_packed_lead_reads_either_input_packed_and_a_weight_in_tiles() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let packed = |format, seed| Stored::Packed { format, seed };
    let nvfp4 = PackedFormat::Nvfp4;
    let products = [
        PackedProduct::of(packed(PackedFormat::Q8, 3), Stored::Bf16),
        PackedProduct::of(packed(nvfp4, 3), packed(nvfp4, 5)),
        PackedProduct::of(
            Stored::F16,
            Stored::PackedInExplicitTiles {
                format: nvfp4,
                seed: 5,
                words: TileWords::RowByRow,
                tile: (64, 8),
            },
        ),
    ]
    .map(|product| product.m(100).n(256).k(256));
    staged.check(staged.at_lead(
        CubeStagedRegistersMatmulRoutineSettings::list(staged.hw()),
        &products,
    ));
}
