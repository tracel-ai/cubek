//! An FP8 weight of one scale a row, stated as `e4m3` blocks under scales all one so the kernels
//! that read block scales read it, beside FP8 rows and beside `bf16` activations.

use cubecl::ir::{ElemType, FloatKind};
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeStagedFillerMatmulRoutine, CubeStagedMatmulRoutine,
    HypercubeLastArrivalMatmulRoutine, HypercubeShuffleLastArrivalMatmulRoutine,
    PlaneShuffleMatmulRoutine,
};
use cubek_std::Hardware;
use cubek_test_utils::{TestOutcome, ValidationResult};

use crate::tiled::packed::fp8::Fp8Layout;
use crate::tiled::packed::{Answers, PackedFormat, PackedProduct, Stored, answered};

const FP8_ROWS: Stored = Stored::Fp8Rows {
    layout: Fp8Layout::Rows,
};

/// A list of settings by name, and how it answered.
type Listed = (&'static str, Answers);

fn beside(activation: Stored, format: PackedFormat) -> PackedProduct {
    PackedProduct::of(activation, Stored::Packed { format, seed: 5 })
}

/// `product` at every packed setting of the staged routines.
fn at_staged_settings(product: &PackedProduct) -> Vec<Listed> {
    let products = core::slice::from_ref(product);
    vec![
        (
            "cube staged",
            answered(
                CubeStagedMatmulRoutine,
                CubeStagedMatmulRoutine::packed_settings,
                products,
            ),
        ),
        (
            "cube staged filler",
            answered(
                CubeStagedFillerMatmulRoutine,
                CubeStagedFillerMatmulRoutine::packed_settings,
                products,
            ),
        ),
        (
            "hypercube last arrival",
            answered(
                HypercubeLastArrivalMatmulRoutine,
                HypercubeLastArrivalMatmulRoutine::packed_settings,
                products,
            ),
        ),
    ]
}

/// `product` at every packed setting raced for a few rows.
fn at_few_row_settings(product: &PackedProduct) -> Vec<Listed> {
    let products = core::slice::from_ref(product);
    vec![
        (
            "plane shuffle",
            answered(
                PlaneShuffleMatmulRoutine,
                PlaneShuffleMatmulRoutine::packed_settings,
                products,
            ),
        ),
        (
            "cube shuffle",
            answered(
                CubeShuffleMatmulRoutine,
                CubeShuffleMatmulRoutine::packed_settings,
                products,
            ),
        ),
        (
            "hypercube shuffle last arrival",
            answered(
                HypercubeShuffleLastArrivalMatmulRoutine,
                HypercubeShuffleLastArrivalMatmulRoutine::packed_settings,
                products,
            ),
        ),
        (
            "cube staged one step",
            answered(
                CubeStagedMatmulRoutine,
                |_| CubeStagedMatmulRoutine::packed_one_step_settings(),
                products,
            ),
        ),
        (
            "hypercube last arrival one step",
            answered(
                HypercubeLastArrivalMatmulRoutine,
                HypercubeLastArrivalMatmulRoutine::packed_one_step_settings,
                products,
            ),
        ),
    ]
}

/// Records a skip and returns `true` where no matrix instruction of the device multiplies `e4m3`
/// by `e4m3`: only there must a setting launch.
#[track_caller]
fn skip_unless_e4m3_matrix_instruction() -> bool {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let e4m3 = ElemType::Float(FloatKind::E4M3);
    let matmul = &hw.properties.features.matmul;
    let offered = matmul
        .cmma
        .iter()
        .chain(&matmul.mma)
        .any(|call| call.a_type == e4m3 && call.b_type == e4m3);
    if !offered {
        TestOutcome::Validated(ValidationResult::Skipped(
            "needs a matrix instruction of e4m3 by e4m3".to_string(),
        ))
        .enforce();
    }
    !offered
}

/// How many settings of `lists` launched, each held to the host's product, the refusals printed.
#[track_caller]
fn launched(product: &PackedProduct, lists: Vec<Listed>) -> usize {
    for (list, answers) in &lists {
        println!(
            "{product:?}, {list}: {} matched, {} wrong, {} refused: {:?}",
            answers.matched,
            answers.wrong.len(),
            answers.refused,
            answers.reasons
        );
    }
    let wrong: Vec<&str> = lists
        .iter()
        .flat_map(|(_, answers)| answers.wrong.iter().map(String::as_str))
        .collect();
    assert!(
        wrong.is_empty(),
        "{} wrong, the first: {}",
        wrong.len(),
        wrong[0]
    );
    lists.iter().map(|(_, answers)| answers.matched).sum()
}

/// Every setting `settings` lists that launches answers `product`, and at least one does.
#[track_caller]
fn check_launches(product: PackedProduct, settings: fn(&PackedProduct) -> Vec<Listed>) {
    if skip_unless_e4m3_matrix_instruction() {
        return;
    }
    assert!(
        launched(&product, settings(&product)) > 0,
        "no setting launched {product:?}"
    );
}

#[test]
fn unit_blocks_beside_fp8_rows_answer_a_prompt() {
    let product = beside(FP8_ROWS, PackedFormat::Fp8UnitBlocks);
    check_launches(product.m(128).n(128).k(1024), at_staged_settings);
}

#[test]
fn unit_blocks_beside_bf16_answer_a_prompt() {
    let product = beside(Stored::Bf16, PackedFormat::Fp8UnitBlocks);
    check_launches(product.m(128).n(128).k(1024), at_staged_settings);
}

#[test]
fn unit_blocks_beside_fp8_rows_answer_rows_no_box_divides() {
    let product = beside(FP8_ROWS, PackedFormat::Fp8UnitBlocks);
    check_launches(product.m(33).n(96).k(512), at_staged_settings);
}

#[test]
fn unit_blocks_beside_bf16_answer_rows_no_box_divides() {
    let product = beside(Stored::Bf16, PackedFormat::Fp8UnitBlocks);
    check_launches(product.m(33).n(96).k(512), at_staged_settings);
}

#[test]
fn unit_blocks_beside_fp8_rows_answer_a_decode_step() {
    let product = beside(FP8_ROWS, PackedFormat::Fp8UnitBlocks);
    check_launches(product.m(4).n(96).k(512), at_few_row_settings);
}

#[test]
fn unit_blocks_beside_bf16_answer_a_decode_step() {
    let product = beside(Stored::Bf16, PackedFormat::Fp8UnitBlocks);
    check_launches(product.m(4).n(96).k(512), at_few_row_settings);
}

#[test]
fn unit_blocks_under_uneven_row_scales_answer_a_prompt() {
    for activation in [FP8_ROWS, Stored::Bf16] {
        let product = beside(activation, PackedFormat::Fp8UnitBlocksUneven);
        check_launches(product.m(64).n(96).k(512), at_staged_settings);
    }
}

#[test]
fn unit_blocks_under_uneven_row_scales_answer_a_decode_step() {
    for activation in [FP8_ROWS, Stored::Bf16] {
        let product = beside(activation, PackedFormat::Fp8UnitBlocksUneven);
        check_launches(product.m(4).n(96).k(512), at_few_row_settings);
    }
}

#[test]
fn unit_blocks_of_the_smallest_values_answer_a_prompt() {
    for activation in [FP8_ROWS, Stored::Bf16] {
        let product = beside(activation, PackedFormat::Fp8UnitBlocksSmallest);
        check_launches(product.m(64).n(96).k(512), at_staged_settings);
    }
}

#[test]
fn unit_blocks_of_the_smallest_values_answer_a_decode_step() {
    for activation in [FP8_ROWS, Stored::Bf16] {
        let product = beside(activation, PackedFormat::Fp8UnitBlocksSmallest);
        check_launches(product.m(4).n(96).k(512), at_few_row_settings);
    }
}

/// A row 2112 deep ends on half a word of block scales, which a setting may refuse: a skip where
/// all do.
#[test]
fn unit_blocks_ending_within_a_scale_word_answer_or_are_refused() {
    if skip_unless_e4m3_matrix_instruction() {
        return;
    }
    for activation in [FP8_ROWS, Stored::Bf16] {
        let product = beside(activation, PackedFormat::Fp8UnitBlocks)
            .n(96)
            .k(2112);
        for (product, settings) in [
            (
                product.clone().m(64),
                at_staged_settings as fn(&PackedProduct) -> Vec<Listed>,
            ),
            (product.m(4), at_few_row_settings),
        ] {
            if launched(&product, settings(&product)) == 0 {
                TestOutcome::Validated(ValidationResult::Skipped(format!(
                    "every setting refused {product:?}"
                )))
                .enforce();
            }
        }
    }
}
