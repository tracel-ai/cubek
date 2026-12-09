//! What tells two gated products apart for a caller that measures the routines
//! ([`GatedProductKey`]), and the problem a key describes.

use crate::kernels::GatedProductProblem;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::tile::layout::ElemAlignment;
use cubecl::{self as cubecl, AutotuneKey};
use cubek_matmul::kernels::MatmulTuneKey;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::{Operand, Packing, StoredInput};
use cubek_std::matmul_dimensions::{K, N};
use serde::{Deserialize, Serialize};

/// What makes two gated products want the same kernel: the plain product's key, its `n` every
/// role's columns, and the sink the product drains into.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct GatedProductKey {
    pub product: MatmulTuneKey,
    pub sink: GatedSink,
}

/// The sink a gated product drains into, named in its key so that another gate gets a key of its
/// own.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, Serialize, Deserialize)]
pub enum GatedSink {
    /// `silu(gate) ⊙ up`.
    Swiglu,
}

impl GatedProductKey {
    /// The problem this key describes on `hw`, at its bucket's rows: the product as its packed
    /// problem states it ([`MatmulTuneKey::packed_problem`]), its weight read in pairs, and a
    /// dense half starting where its buffer does. `None` where the key states no packed weight
    /// laid in tiles, which no gated product reads, or columns the roles do not split.
    pub fn problem(&self, hw: &Hardware) -> Option<GatedProductProblem> {
        let product = self.product.packed_problem(hw)?;
        let packing = product.inputs.rhs.packing()?;
        let order = packing.operand.tile_order()?.in_roles(ColumnRoles::Pairs);
        let along = Operand::dimension_of(&packing.scheme, [K, N])?;
        let word = ElemType::UInt(UIntKind::U32);
        let operand = Operand::of_scheme(&packing.scheme, along, [K, N])?.in_tile_order(
            order,
            N,
            hw.load_values(word),
        )?;
        let rhs = StoredInput::packed(
            Packing {
                operand,
                scheme: packing.scheme,
            },
            product.inputs.rhs.element,
        );
        ColumnRoles::Pairs.role_width(product.n)?;
        let mut product = product.in_roles(ColumnRoles::Pairs);
        product.inputs.rhs = rhs;
        Some(GatedProductProblem {
            half_alignment: ElemAlignment::dense_rows(product.n),
            half_start_bytes: 0,
            product,
        })
    }
}
