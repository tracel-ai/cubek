use core::fmt::{self, Display};
use cubecl::prelude::*;
use cubecl::std::FastDivmod;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::{self as cubecl, cube};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// 32-bit registers held per unit during page-index composition.
const INDEX_COMPOSE_REGISTER_COUNT: u32 = 8;

/// Operands of [`UnitIndexComposeMicrokernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitIndexComposeOperand {
    /// Logical block index table `[sequence, slot]`.
    Blocks,
    /// Page table mapping `[sequence, page_column]` to physical page index.
    Pages,
    /// Composed physical block-page output table `[sequence, slot]`.
    Out,
}

/// Settings for [`UnitIndexComposeMicrokernel`]: no tunable knobs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UnitIndexComposeMicrokernelSettings;

impl UnitIndexComposeMicrokernelSettings {
    /// Default (sole) setting.
    pub const DEFAULT: Self = Self;
}

impl Display for UnitIndexComposeMicrokernelSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("default")
    }
}

/// Unit-scope microkernel composing logical block indices with a per-sequence page table into
/// physical block-page indices ([`index_compose`](Self::index_compose)).
///
/// # Assumptions
///
/// - `blocks`, `pages`, and `out` are rank-2 `u32` tensors with `pages.shape(1) >= 1`.
/// - `sequence < blocks.shape(0)`, `sequence < pages.shape(0)`, `sequence < out.shape(0)`,
///   `slot < blocks.shape(1)`, and `slot < out.shape(1)`.
///
/// # Guarantees
///
/// - Clamps out-of-range page columns to `pages.shape(1) - 1` and out-of-range page ids to
///   `last_page`, writing `page * page_blocks + within` to `out[sequence, slot]`.
/// - Issues no barrier and runs on every device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UnitIndexComposeMicrokernel;

impl Microkernel for UnitIndexComposeMicrokernel {
    type WorkItem = ();
    type Settings = UnitIndexComposeMicrokernelSettings;
    type Operand = UnitIndexComposeOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the unit index compose microkernel runs on every device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![UnitIndexComposeMicrokernelSettings::DEFAULT]
    }

    fn candidates(
        _hw: &Hardware,
        _item: &(),
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self)
    }

    fn vectorize(&self, _space: &(), vectorization: &mut Vectorization<UnitIndexComposeOperand>) {
        for operand in [
            UnitIndexComposeOperand::Blocks,
            UnitIndexComposeOperand::Pages,
            UnitIndexComposeOperand::Out,
        ] {
            vectorization.require(VectorRequirement::Elementwise { operand });
        }
    }

    fn estimate(
        &self,
        _item: &(),
        _space: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: INDEX_COMPOSE_REGISTER_COUNT,
        });
    }
}

#[cube]
impl UnitIndexComposeMicrokernel {
    /// Composes `out[sequence, slot]` from `blocks[sequence, slot]` and `pages[sequence, ..]`
    /// using precomputed [`FastDivmod`] division by `blocks_per_page`: splits `block` into
    /// `(column, within)`, clamps `column` to the sequence's page table and `page` to `last_page`,
    /// and writes `page * page_blocks + within`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the three tables, the entry's place and the three counts it is composed from"
    )]
    pub fn index_compose(
        blocks: &Tensor<u32>,
        pages: &Tensor<u32>,
        out: &mut Tensor<u32>,
        sequence: usize,
        slot: usize,
        blocks_per_page: FastDivmod<u32>,
        page_blocks: u32,
        last_page: u32,
    ) {
        let block = blocks[sequence * blocks.stride(0) + slot * blocks.stride(1)];
        let (column, within) = blocks_per_page.div_mod(block);
        write_composed_entry(
            pages,
            out,
            sequence,
            slot,
            column,
            within,
            page_blocks,
            last_page,
        );
    }

    /// As [`index_compose`](Self::index_compose), dividing `block` by a runtime `u32`
    /// `blocks_per_page` when no precomputed [`FastDivmod`] is supplied.
    #[expect(
        clippy::too_many_arguments,
        reason = "the three tables, the entry's place and the three counts it is composed from"
    )]
    pub fn index_compose_plain(
        blocks: &Tensor<u32>,
        pages: &Tensor<u32>,
        out: &mut Tensor<u32>,
        sequence: usize,
        slot: usize,
        blocks_per_page: u32,
        page_blocks: u32,
        last_page: u32,
    ) {
        let block = blocks[sequence * blocks.stride(0) + slot * blocks.stride(1)];
        let column = block / blocks_per_page;
        let within = block % blocks_per_page;
        write_composed_entry(
            pages,
            out,
            sequence,
            slot,
            column,
            within,
            page_blocks,
            last_page,
        );
    }
}

#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "page table, output table, entry coordinates, split block indices, and bounds"
)]
fn write_composed_entry(
    pages: &Tensor<u32>,
    out: &mut Tensor<u32>,
    sequence: usize,
    slot: usize,
    column: u32,
    within: u32,
    page_blocks: u32,
    last_page: u32,
) {
    let column = (column as usize).min(pages.shape(1) - 1);
    let page = pages[sequence * pages.stride(0) + column * pages.stride(1)].min(last_page);
    let at = sequence * out.stride(0) + slot * out.stride(1);
    out[at] = page * page_blocks + within;
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    #[test]
    fn runs_on_featureless_hardware() {
        let mk = UnitIndexComposeMicrokernel::best(
            &devices::wgpu_no_subgroups(),
            &(),
            &UnitIndexComposeMicrokernelSettings::DEFAULT,
        );
        assert_eq!(mk, Ok(UnitIndexComposeMicrokernel));
    }
}
