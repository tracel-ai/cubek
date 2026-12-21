//! An MXFP8 activation against an MXFP4 weight, as the 8-bit block-scaled instruction reads them:
//! the weight stays packed and each fragment load widens its codes to `e4m3` bytes.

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
    if !block_scaled_mma(&hw).any(|instruction| instruction.form.unpacks_rhs) {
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
        both.m(1).n(64),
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
