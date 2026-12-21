//! An MXFP8 activation against an MXFP4 weight, as the 8-bit block-scaled instruction reads them:
//! the weight stays packed and each fragment load spreads its codes one a byte, into the mixed
//! `e4m3` by `e2m1` instruction.

use cubek_matmul::kernels::CubeStagedMatmulRoutine;
use cubek_std::{Hardware, block_scaled_mma};
use cubek_test_utils::{TestOutcome, ValidationResult};

use crate::tiled::packed::roles::answered;
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};

/// On a device with the 8-bit block-scaled instruction, every block-scaled setting of the staged
/// cube answers the host's product, and at least one admits it: a device that offers the
/// instruction and prepares none has lost the route, which must not pass as a skip. A device
/// without the instruction skips.
#[test]
fn an_mxfp8_activation_against_an_mxfp4_weight_answers_on_the_8_bit_instruction() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    if !block_scaled_mma(&hw).any(|instruction| instruction.spreads_rhs()) {
        TestOutcome::Validated(ValidationResult::Skipped(
            "needs the 8-bit block-scaled instruction; the device offers none".to_string(),
        ))
        .enforce();
        return;
    }
    let packed = |format, seed| Stored::Packed { format, seed };
    let both = PackedProduct::of(
        packed(PackedFormat::Mxfp8, 1),
        packed(PackedFormat::Mxfp4, 2),
    )
    .k(512);
    let products = [
        both.clone().m(64).n(128),
        both.clone().m(33).n(96),
        both.clone().m(1).n(64),
        // Several stages deep, and a depth of 90 scale blocks, which is no word of scales.
        both.clone().m(64).n(128).k(4096),
        both.clone().m(33).n(100).k(2880),
        // A prompt's rows, and columns no tile divides.
        both.clone().m(2048).n(96),
        both.m(128).n(72).k(1024),
    ];
    let answers = answered(
        CubeStagedMatmulRoutine,
        CubeStagedMatmulRoutine::block_scaled_settings,
        &products,
    );
    assert!(
        answers.wrong.is_empty(),
        "{} misread, the first:\n{}",
        answers.wrong.len(),
        answers
            .wrong
            .iter()
            .take(6)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        answers.matched > 0,
        "the device offers the instruction and no setting read the product: {} refused, {:?}",
        answers.refused,
        answers.reasons
    );
}

/// The weight laid in tile order, as a checkpoint may store it: every setting that admits it
/// answers the host's product, and none misreads it. A setting may refuse it.
#[test]
fn an_mxfp4_weight_in_tile_order_under_mxfp8_rows_is_read_or_refused() {
    use cubek_std::layout::tile_order::TileWords;

    let hw = Hardware::from_client(&cubecl::test_device().client());
    if !block_scaled_mma(&hw).any(|instruction| instruction.spreads_rhs()) {
        return;
    }
    let weight = Stored::PackedInExplicitTiles {
        format: PackedFormat::Mxfp4,
        seed: 7,
        words: TileWords::RowByRow,
        tile: (128, 8),
    };
    let activation = Stored::Packed {
        format: PackedFormat::Mxfp8,
        seed: 1,
    };
    let product = PackedProduct::of(activation, weight).m(64).n(128).k(512);
    let answers = answered(
        CubeStagedMatmulRoutine,
        CubeStagedMatmulRoutine::block_scaled_settings,
        &[product],
    );
    assert!(
        answers.wrong.is_empty(),
        "{} misread, the first:\n{}",
        answers.wrong.len(),
        answers
            .wrong
            .iter()
            .take(6)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    println!(
        "tile order: {} matched, {} refused: {:?}",
        answers.matched, answers.refused, answers.reasons
    );
}
