use core::fmt::{self, Display};
#[cfg(test)]
use cubecl::prelude::*;
#[cfg(test)]
use cubecl::std::FastDivmod;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
#[cfg(test)]
use cubecl::{self as cubecl, cube};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// How the block-pages microkernel names its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitBlockPagesOperand {
    Blocks,
    Pages,
    BlockPages,
}

/// The block-pages microkernel's knobs: none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UnitBlockPagesMicrokernelSettings;

impl Display for UnitBlockPagesMicrokernelSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("default")
    }
}

/// One unit writing one entry of the block-pages table ([`block_page`](Self::block_page)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UnitBlockPagesMicrokernel;

impl Microkernel for UnitBlockPagesMicrokernel {
    type WorkItem = ();
    type Settings = UnitBlockPagesMicrokernelSettings;
    type Operand = UnitBlockPagesOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the block-pages microkernel runs on every device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![UnitBlockPagesMicrokernelSettings]
    }

    fn candidates(
        _hw: &Hardware,
        _item: &(),
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self)
    }

    /// Every operand is read and written a `u32` at a time.
    fn vectorize(&self, _space: &(), vectorization: &mut Vectorization<UnitBlockPagesOperand>) {
        for operand in [
            UnitBlockPagesOperand::Blocks,
            UnitBlockPagesOperand::Pages,
            UnitBlockPagesOperand::BlockPages,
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
            registers: 8,
        });
    }
}

#[cfg(test)]
#[cube]
impl UnitBlockPagesMicrokernel {
    /// Writes `block_pages[sequence, slot]`: sequence `sequence`'s `slot`-th listed block,
    /// `blocks[sequence, slot]`, lies in its page `pages[sequence, block / blocks_per_page]`, at
    /// that page's block `block % blocks_per_page`, and the view steps `page_blocks` blocks from
    /// one page to the next.
    ///
    /// A block past the sequence's pages lies in its last page, and a page past the pool,
    /// `last_page` its last, is that last page: a sequence reads no other sequence's pages, and no
    /// block past the view.
    #[expect(
        clippy::too_many_arguments,
        reason = "the three tables, the entry's place and the three counts it is composed from"
    )]
    pub fn block_page(
        blocks: &Tensor<u32>,
        pages: &Tensor<u32>,
        block_pages: &mut Tensor<u32>,
        sequence: usize,
        slot: usize,
        blocks_per_page: FastDivmod<u32>,
        page_blocks: u32,
        last_page: u32,
    ) {
        let block = blocks[sequence * blocks.stride(0) + slot * blocks.stride(1)];
        let (column, within) = blocks_per_page.div_mod(block);
        let column = (column as usize).min(pages.shape(1) - 1);
        let page = pages[sequence * pages.stride(0) + column * pages.stride(1)].min(last_page);
        let at = sequence * block_pages.stride(0) + slot * block_pages.stride(1);
        block_pages[at] = page * page_blocks + within;
    }
}
