//! Candidate grouping ([`CandidateGroup`]) and autotune race classification ([`MatmulRace`]).

use crate::kernels::tensor::StoredTensor;
use crate::kernels::{MatmulKey, OperandKind};
use cubecl::quant::scheme::{QuantScheme, QuantValue};
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::plane::{
    PlaneFragmentMatmulMicrokernel, PlaneShuffleMatmulMicrokernel,
};
use cubek_std::layout::stored::Operand;
use cubek_std::matmul_dimensions::K;
use cubek_std::{BlockScaledMma, Hardware, block_scaled_for};

/// Maximum streamed rows routed to [`MatmulRace::FewRows`] for float products: the most rows a
/// plane holds ([`PlaneShuffleMatmulMicrokernel::MAX_ROWS`]).
pub const FLOAT_FEW_ROWS: usize = PlaneShuffleMatmulMicrokernel::MAX_ROWS;

/// Maximum streamed rows routed to [`MatmulRace::FewRows`] / [`MatmulRace::FewRowsBlockScaled`]
/// for packed products: the most rows a plane holds against a packed rhs
/// ([`PlaneFragmentMatmulMicrokernel::MAX_PACKED_ROW_COUNT`]).
pub const QUANTIZED_FEW_ROWS: usize = PlaneFragmentMatmulMicrokernel::MAX_PACKED_ROW_COUNT;

/// Declined when a float-only candidate is invoked on a packed product.
pub const FLOAT_SETTING_PACKED_INPUT: Decline = Decline::Unserved {
    why: "a setting listed for float inputs reads them, and an input is packed",
};

/// Declined when a packed-only candidate is invoked on a float product.
pub const PACKED_SETTING_FLOAT_INPUTS: Decline = Decline::Unserved {
    why: "a setting listed for a packed input reads one, and both inputs are float",
};

/// Which input kinds a [`MatmulCandidate`](crate::kernels::MatmulCandidate) is listed for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CandidateGroup {
    /// Float inputs only.
    Float,
    /// At least one packed input.
    Packed,
    /// Both float and packed inputs.
    Either,
}

impl CandidateGroup {
    /// Returns `Ok(())` if this group admits a product with `is_packed`.
    pub fn admits(self, is_packed: bool) -> Result<(), Decline> {
        match (self, is_packed) {
            (Self::Either, _) | (Self::Float, false) | (Self::Packed, true) => Ok(()),
            (Self::Float, true) => Err(FLOAT_SETTING_PACKED_INPUT),
            (Self::Packed, false) => Err(PACKED_SETTING_FLOAT_INPUTS),
        }
    }
}

/// Autotune race classification for a [`MatmulKey`] on a [`Hardware`] target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatmulRace {
    /// A handful of streamed rows: non-staged shuffle routines (and one-step staged boxes).
    FewRows,
    /// Past the few-rows threshold: cube-staged and hypercube-last-arrival routines.
    ManyRows,
    /// Two packed inputs served directly by hardware block-scaled tensor cores (past few-rows).
    BlockScaled,
    /// Two packed inputs at few rows where both few-rows and block-scaled candidates compete.
    FewRowsBlockScaled,
    /// Packed `e2m1` weights spread under an 8-bit block-scaled instruction (past few-rows),
    /// beside the decoding candidates of [`ManyRows`](Self::ManyRows), which serve a key every
    /// block-scaled setting declines.
    BlockScaledOrDecoded,
}

impl MatmulRace {
    /// Pure race classification from `hw` and `key`.
    ///
    /// Returns `None` if either operand is quantized under a scheme no tiled kernel streams
    /// directly (requiring external dequantization first).
    pub fn from_key(hw: &Hardware, key: &MatmulKey) -> Option<Self> {
        if !key.is_packed() {
            let few = key
                .streamed_rows()
                .is_some_and(|rows| (1..=FLOAT_FEW_ROWS).contains(&rows));
            return Some(match few {
                true => Self::FewRows,
                false => Self::ManyRows,
            });
        }
        for (operand, kind) in [
            (MatmulOperand::Lhs, key.lhs.kind),
            (MatmulOperand::Rhs, key.rhs.kind),
        ] {
            if let OperandKind::Quantized(scheme) = kind
                && !Self::supports_packed_scheme(hw, &scheme, operand)
            {
                return None;
            }
        }
        let few = key
            .streamed_rows()
            .is_some_and(|rows| (1..=QUANTIZED_FEW_ROWS).contains(&rows));
        Some(match (few, Self::block_scaled_instruction(hw, key)) {
            (true, Some(_)) => Self::FewRowsBlockScaled,
            (false, Some(instruction)) if instruction.spreads_rhs() => Self::BlockScaledOrDecoded,
            (false, Some(_)) => Self::BlockScaled,
            (true, None) => Self::FewRows,
            (false, None) => Self::ManyRows,
        })
    }

    /// Stable label naming this race for autotune caches and diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Self::FewRows => "few-rows",
            Self::ManyRows => "many-rows",
            Self::BlockScaled => "block-scaled",
            Self::FewRowsBlockScaled => "few-rows-block-scaled",
            Self::BlockScaledOrDecoded => "block-scaled-or-decoded",
        }
    }

    /// Whether tiled packed kernels can stream `input` stored under `scheme` on `hw`.
    pub fn supports_packed_scheme(
        _hw: &Hardware,
        scheme: &QuantScheme,
        input: MatmulOperand,
    ) -> bool {
        let value = matches!(
            scheme.value,
            QuantValue::Q4F
                | QuantValue::Q4S
                | QuantValue::Q8F
                | QuantValue::Q8S
                | QuantValue::E2M1
                | QuantValue::E4M3
                | QuantValue::E5M2
        );
        let numbers = !scheme.value.is_index();
        let dimensions = input.dimensions();
        let packed = Operand::dimension_of(scheme, dimensions)
            .and_then(|dimension| Operand::of_scheme(scheme, dimension, dimensions))
            .is_some();
        value && numbers && (packed || StoredTensor::reads_scales_along(scheme, dimensions))
    }

    /// Whether hardware block-scaled tensor cores can contract both inputs of `key` directly as
    /// stored on `hw`.
    pub fn block_scaled_supported(hw: &Hardware, key: &MatmulKey) -> bool {
        Self::block_scaled_instruction(hw, key).is_some()
    }
}

impl MatmulRace {
    /// The first block-scaled instruction that contracts both inputs of `key` as stored on `hw`
    /// ([`block_scaled_supported`](Self::block_scaled_supported)).
    fn block_scaled_instruction(hw: &Hardware, key: &MatmulKey) -> Option<BlockScaledMma> {
        let input = |operand: MatmulOperand, kind: OperandKind| match kind {
            OperandKind::Quantized(scheme)
                if Operand::dimension_of(&scheme, operand.dimensions()) == Some(K) =>
            {
                let parsed = Operand::of_scheme(&scheme, K, operand.dimensions())?;
                let block = parsed.scale(K)?;
                Some((scheme, block, block * parsed.scales_per_word()))
            }
            OperandKind::Quantized(_) | OperandKind::Float => None,
        };
        let (Some((lhs, lhs_block, lhs_word)), Some((rhs, rhs_block, rhs_word))) = (
            input(MatmulOperand::Lhs, key.lhs.kind),
            input(MatmulOperand::Rhs, key.rhs.kind),
        ) else {
            return None;
        };
        let whole = key.k_count > 0
            && key.k_count.is_multiple_of(lhs_word)
            && key.k_count.is_multiple_of(rhs_word);
        whole
            .then(|| {
                block_scaled_for(hw, (&lhs, lhs_block), (&rhs, rhs_block)).find(|instruction| {
                    let step = instruction.shape.k as usize;
                    step.is_multiple_of(lhs_block)
                        && step.is_multiple_of(rhs_block)
                        && lhs_word.is_multiple_of(step)
                        && rhs_word.is_multiple_of(step)
                })
            })
            .flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elements::MatmulElements;
    use crate::kernels::{
        MatmulBatching, MatmulReading, OperandKey, OperandLayout, StartAlignment,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::matmul::MatmulDestination;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::layout::tile_order::{nvfp4_row_scheme, nvfp4_scheme};
    use cubek_std::matmul_dimensions::N;
    use cubek_std::tune_key::LineAlignment;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn sample_key(m: usize, lhs: OperandKind, rhs: OperandKind) -> MatmulKey {
        MatmulKey {
            elements: MatmulElements::uniform(F16),
            m_count: m,
            n_count: 4096,
            k_count: 2048,
            batch_count: 1,
            lhs: OperandKey {
                kind: lhs,
                layout: OperandLayout::Along(K),
                batching: MatmulBatching::Shared,
                roles: ColumnRoles::Single,
                line_alignment: LineAlignment::MAX,
                start_alignment: StartAlignment::MAX,
            },
            rhs: OperandKey {
                kind: rhs,
                layout: OperandLayout::Along(N),
                batching: MatmulBatching::Shared,
                roles: ColumnRoles::Single,
                line_alignment: LineAlignment::MAX,
                start_alignment: StartAlignment::MAX,
            },
            out_layout: OperandLayout::Along(N),
            out_alignment: LineAlignment::MAX,
            out_start_alignment: StartAlignment::MAX,
            destination: MatmulDestination::Buffer,
            reading: MatmulReading::AsStored,
            has_workspace: false,
            index: None,
        }
    }

    #[test]
    fn race_classifies_float_and_block_scaled_keys() {
        let h100 = devices::h100();
        let blackwell = devices::offering_nvfp4(devices::h100());

        assert_eq!(
            MatmulRace::from_key(
                &h100,
                &sample_key(1, OperandKind::Float, OperandKind::Float)
            ),
            Some(MatmulRace::FewRows)
        );
        assert_eq!(
            MatmulRace::from_key(
                &h100,
                &sample_key(9, OperandKind::Float, OperandKind::Float)
            ),
            Some(MatmulRace::ManyRows)
        );
        assert_eq!(
            MatmulRace::from_key(
                &blackwell,
                &sample_key(
                    4,
                    OperandKind::Quantized(nvfp4_row_scheme()),
                    OperandKind::Quantized(nvfp4_scheme())
                )
            ),
            Some(MatmulRace::FewRowsBlockScaled)
        );
        assert_eq!(
            MatmulRace::from_key(
                &blackwell,
                &sample_key(
                    32,
                    OperandKind::Quantized(nvfp4_row_scheme()),
                    OperandKind::Quantized(nvfp4_scheme())
                )
            ),
            Some(MatmulRace::FewRowsBlockScaled)
        );
        assert_eq!(
            MatmulRace::from_key(
                &blackwell,
                &sample_key(
                    33,
                    OperandKind::Quantized(nvfp4_row_scheme()),
                    OperandKind::Quantized(nvfp4_scheme())
                )
            ),
            Some(MatmulRace::BlockScaled)
        );
        assert_eq!(
            MatmulRace::from_key(
                &blackwell,
                &sample_key(
                    64,
                    OperandKind::Quantized(nvfp4_row_scheme()),
                    OperandKind::Quantized(nvfp4_scheme())
                )
            ),
            Some(MatmulRace::BlockScaled)
        );
        let full_blackwell = devices::offering_block_scaled(devices::h100());
        let mx_pair = |value: QuantValue| {
            use cubecl::quant::scheme::{BlockScale, QuantStore, ScaleDtype};
            let lhs = QuantScheme::new(value, QuantStore::PackedU32(0))
                .with_levels([BlockScale::per_block([32u8], ScaleDtype::UE8M0)]);
            let rhs = QuantScheme::new(value, QuantStore::PackedU32(1))
                .with_levels([BlockScale::per_block([32u8, 1u8], ScaleDtype::UE8M0)]);
            (OperandKind::Quantized(lhs), OperandKind::Quantized(rhs))
        };
        for value in [QuantValue::E2M1, QuantValue::E4M3] {
            let (lhs, rhs) = mx_pair(value);
            assert_eq!(
                MatmulRace::from_key(&full_blackwell, &sample_key(64, lhs, rhs)),
                Some(MatmulRace::BlockScaled),
                "{value:?}"
            );
            assert_eq!(
                MatmulRace::from_key(&full_blackwell, &sample_key(4, lhs, rhs)),
                Some(MatmulRace::FewRowsBlockScaled),
                "{value:?}"
            );
            assert_eq!(
                MatmulRace::from_key(&h100, &sample_key(64, lhs, rhs)),
                Some(MatmulRace::ManyRows),
                "{value:?}"
            );
        }
    }

    /// MXFP8 rows against MXFP4 weights past the few rows race the spread instruction beside the
    /// decoding candidates, and at few rows the few-rows block-scaled race, which holds both.
    #[test]
    fn mxfp8_rows_against_mxfp4_weights_keep_their_decoding_candidates() {
        use cubecl::quant::scheme::{BlockScale, QuantStore, ScaleDtype};

        let hw = devices::offering_block_scaled(devices::h100());
        let lhs = QuantScheme::new(QuantValue::E4M3, QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_block([32u8], ScaleDtype::UE8M0)]);
        let rhs = QuantScheme::new(QuantValue::E2M1, QuantStore::PackedU32(1))
            .with_levels([BlockScale::per_block([32u8, 1u8], ScaleDtype::UE8M0)]);
        let key = |m| sample_key(m, OperandKind::Quantized(lhs), OperandKind::Quantized(rhs));
        assert_eq!(
            MatmulRace::from_key(&hw, &key(64)),
            Some(MatmulRace::BlockScaledOrDecoded)
        );
        assert_eq!(
            MatmulRace::from_key(&hw, &key(4)),
            Some(MatmulRace::FewRowsBlockScaled)
        );
    }
}
