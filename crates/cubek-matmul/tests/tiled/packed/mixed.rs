//! An MXFP8 activation against an MXFP4 weight, as the 8-bit block-scaled instruction reads them:
//! the weight stays packed and each fragment load spreads its codes one a byte, into the mixed
//! `e4m3` by `e2m1` instruction.

use cubek_matmul::kernels::{CubeStagedMatmulRoutine, MATMUL_SCALE_WORDS_IN_TILES};
use cubek_std::{Hardware, block_scaled_mma};
use cubek_test_utils::{TestOutcome, ValidationResult};

use crate::tiled::packed::roles::answered;
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};

/// Skips unless the device offers the 8-bit block-scaled instruction that spreads packed `e2m1`
/// weights, reporting the skip.
fn skip_unless_spread_instruction() -> bool {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let offered = block_scaled_mma(&hw).any(|instruction| instruction.spreads_rhs());
    if !offered {
        TestOutcome::Validated(ValidationResult::Skipped(
            "needs the 8-bit block-scaled instruction; the device offers none".to_string(),
        ))
        .enforce();
    }
    !offered
}

/// The staged cube's block-scaled settings on `product`: none misreads it, and one reads it.
fn read_by_a_block_scaled_setting(product: PackedProduct) {
    let answers = answered(
        CubeStagedMatmulRoutine,
        CubeStagedMatmulRoutine::block_scaled_settings,
        std::slice::from_ref(&product),
    );
    assert!(
        answers.wrong.is_empty(),
        "{product:?}: {} misread, the first:\n{}",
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
        "{product:?}: the device offers the instruction and no setting read the product: {} \
         refused, {:?}",
        answers.refused,
        answers.reasons
    );
}

/// On a device with the 8-bit block-scaled instruction, each product is read by a block-scaled
/// setting of the staged cube and misread by none: a device that offers the instruction and
/// prepares none for a product has lost the route, which must not pass as a skip.
#[test]
fn an_mxfp8_activation_against_an_mxfp4_weight_answers_on_the_8_bit_instruction() {
    if skip_unless_spread_instruction() {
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
    for product in products {
        read_by_a_block_scaled_setting(product);
    }
}

/// Prompt rows against weights as wide and as deep as a model's projections, where a reader that
/// loses a stage or a scale word only far along `n` or `k` shows.
#[test]
fn an_mxfp8_activation_against_a_wide_mxfp4_weight_answers_on_the_8_bit_instruction() {
    if skip_unless_spread_instruction() {
        return;
    }
    let product = PackedProduct::of(
        Stored::Packed {
            format: PackedFormat::Mxfp8,
            seed: 1,
        },
        Stored::Packed {
            format: PackedFormat::Mxfp4,
            seed: 2,
        },
    )
    .m(2048);
    read_by_a_block_scaled_setting(product.clone().n(3072).k(3072));
    read_by_a_block_scaled_setting(product.n(4096).k(4096));
}

/// The weight's rows of `ue8m0` scales each at a power-of-two pitch, as a framework's allocator
/// lays them, at depths whose rows of scales are no power of two: every block-scaled setting that
/// reads the weight steps its scale rows at their pitch.
#[test]
fn an_mxfp4_weight_with_pitched_scale_rows_answers_on_the_8_bit_instruction() {
    if skip_unless_spread_instruction() {
        return;
    }
    let product = PackedProduct::of(
        Stored::Packed {
            format: PackedFormat::Mxfp8,
            seed: 1,
        },
        Stored::PackedPitchedScales {
            format: PackedFormat::Mxfp4,
            seed: 2,
        },
    );
    read_by_a_block_scaled_setting(product.clone().m(64).n(3072).k(3072));
    read_by_a_block_scaled_setting(product.m(33).n(128).k(2880));
}

/// The activation's rows of `ue8m0` scales each at a power-of-two pitch, as a framework's
/// allocator lays a quantized activation's, at depths whose rows of scales are no power of two.
#[test]
fn an_mxfp8_activation_with_pitched_scale_rows_answers_on_the_8_bit_instruction() {
    if skip_unless_spread_instruction() {
        return;
    }
    let product = PackedProduct::of(
        Stored::PackedPitchedScales {
            format: PackedFormat::Mxfp8,
            seed: 1,
        },
        Stored::Packed {
            format: PackedFormat::Mxfp4,
            seed: 2,
        },
    );
    read_by_a_block_scaled_setting(product.clone().m(64).n(3072).k(3072));
    read_by_a_block_scaled_setting(product.m(33).n(128).k(2880));
}

/// `e5m2` rows against the packed MXFP4 weight take the mixed `e5m2` by `e2m1` instruction.
#[test]
fn an_e5m2_activation_against_an_mxfp4_weight_answers_on_the_8_bit_instruction() {
    if skip_unless_spread_instruction() {
        return;
    }
    let product = PackedProduct::of(
        Stored::Packed {
            format: PackedFormat::Mxfp8E5M2,
            seed: 1,
        },
        Stored::Packed {
            format: PackedFormat::Mxfp4,
            seed: 2,
        },
    );
    read_by_a_block_scaled_setting(product.clone().m(64).n(128).k(512));
    read_by_a_block_scaled_setting(product.m(33).n(100).k(2880));
}

/// The weight laid in tile order, as a checkpoint may store it, keeps its scales in tiles that only
/// the TMA engine lands, and a spread weight is read only from stages the units fill: every
/// block-scaled setting declines it for that cause, and none misreads it.
#[test]
fn an_mxfp4_weight_in_tile_order_under_mxfp8_rows_is_declined_for_its_scale_tiles() {
    use cubek_std::layout::tile_order::TileWords;

    if skip_unless_spread_instruction() {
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
    assert!(answers.wrong.is_empty(), "misread: {:?}", answers.wrong);
    assert_eq!(answers.matched, 0);
    assert!(answers.refused > 0);
    assert_eq!(
        answers.reasons.into_iter().collect::<Vec<_>>(),
        vec![MATMUL_SCALE_WORDS_IN_TILES.to_string()]
    );
}

/// The candidates of the race the pair's key enters, as autotune runs them: on a device with the
/// 8-bit instruction the block-scaled ones beside the decoding ones, on a device without it the
/// decoding ones alone. At each product none misreads, and one answers, except in the many-rows
/// race of a device without the instruction, which reports the skip.
#[test]
fn an_mxfp8_activation_against_an_mxfp4_weight_answers_in_its_race() {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::zspace::shape;
    use cubek_matmul::{MatmulCandidate, MatmulKey, MatmulRace, MatmulTensors, PlainTensor};
    use cubek_microkernel::matmul::MatmulRowsKind;
    use cubek_test_utils::{HostData, HostDataType, assert_equals_approx};

    use crate::tiled::RoutineProduct;

    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let bf16 = ElemType::Float(FloatKind::BF16);
    let both = PackedProduct::of(
        Stored::Packed {
            format: PackedFormat::Mxfp8,
            seed: 1,
        },
        Stored::Packed {
            format: PackedFormat::Mxfp4,
            seed: 2,
        },
    );
    for (m, n, k) in [(1, 64, 512), (33, 100, 1024), (128, 256, 1024)] {
        let product = both.clone().m(m).n(n).k(k);
        // Each candidate writes a fresh output, so none passes on the one before it.
        let fresh = || {
            let (lhs, rhs) = product.operands(&client);
            let (out_handle, out) = PlainTensor::empty_contiguous(&client, shape![m, n], bf16);
            let tensors =
                MatmulTensors::writing_into(&client, lhs, rhs, out, MatmulRowsKind::Tiled)
                    .unwrap_or_else(|why| panic!("{product:?} is not admitted: {why}"));
            (out_handle, tensors)
        };
        let key = MatmulKey::from_tensors(&fresh().1);
        let race =
            MatmulRace::from_key(&hw, &key).unwrap_or_else(|| panic!("{product:?} enters no race"));
        let (mut matched, mut refused, mut wrong) =
            (0, std::collections::BTreeSet::new(), Vec::new());
        for candidate in MatmulCandidate::list_for(&hw, race) {
            let (out_handle, tensors) = fresh();
            let outcome = candidate.launch(&tensors).map(|()| {
                let actual = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
                assert_equals_approx(&actual, &product.reference(), product.tolerance())
            });
            match outcome {
                Ok(ValidationResult::Pass) => matched += 1,
                Ok(other) => wrong.push(format!("{}: {other:?}", candidate.name())),
                Err(why) if why.is_broken() => wrong.push(format!("{}: {why}", candidate.name())),
                Err(why) => {
                    refused.insert(why.to_string());
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{product:?} in {}: misread by {wrong:?}",
            race.name()
        );
        println!(
            "{product:?} in {}: {matched} answered, refused for {} reasons",
            race.name(),
            refused.len()
        );
        let outcome = match (matched, race) {
            (0, MatmulRace::ManyRows) => ValidationResult::Skipped(format!(
                "{product:?}: no tiled candidate reads two packed inputs at many rows on this \
                 device, which leaves them to the framework's decoding: {refused:?}"
            )),
            (0, _) => ValidationResult::Fail(format!(
                "{product:?} in {}: no candidate answered, refused for {refused:?}",
                race.name()
            )),
            _ => ValidationResult::Pass,
        };
        TestOutcome::Validated(outcome).enforce();
    }
}
