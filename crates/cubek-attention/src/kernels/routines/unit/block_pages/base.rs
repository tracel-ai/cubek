//! The table composing listed blocks of keys with a cache's pages
//! ([`UnitBlockPagesAttentionRoutine`]).

use super::kernel::{LISTED, unit_block_pages_attention_kernel};
use crate::kernels::ATTENTION_EXTENT_EMPTY;
use core::fmt::{self, Display};
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::std::FastDivmod;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::space::UnitCube;
use cubecl::tile::{Levels, Partitioning, Space};
use cubecl::tune::Work;
use cubecl::{self as cubecl, cube};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};
use cubek_std::routine::{CubeResources, EstimatedProblem, Grid, Routine};
use cubek_std::tensor::PlainTensor;

/// What the block-pages routine declines of a table whose entries a `u32` does not count.
pub const BLOCK_PAGES_UNCOUNTED: Decline = Decline::Unserved {
    why: "the listed blocks of every sequence are counted in a u32",
};

/// The table naming, in a cache read as pages of one block each, every block each of
/// `sequences_count` sequences lists, `listed_count` a sequence, a page of the cache holding
/// `blocks_per_page_count` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitBlockPagesAttentionProblem {
    pub sequences_count: usize,
    pub listed_count: usize,
    pub blocks_per_page_count: usize,
}

impl UnitBlockPagesAttentionProblem {
    /// Entries the table holds.
    pub fn entry_count(&self) -> usize {
        self.sequences_count * self.listed_count
    }
}

impl EstimatedProblem for UnitBlockPagesAttentionProblem {
    /// Every entry reads its block and its page and writes its own, a division and a few
    /// operations apart.
    fn demand(&self) -> Work {
        let entries = self.entry_count();
        Work {
            bytes: 3 * entries * size_of::<u32>(),
            compute_ops: 4 * entries,
        }
    }
}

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

/// The block-pages routine's knobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitBlockPagesAttentionRoutineSettings {
    /// Units a cube holds.
    pub units: NonZeroUsize,
}

impl UnitBlockPagesAttentionRoutineSettings {
    /// A cube of 256 units.
    pub const DEFAULT: Self = Self {
        units: NonZeroUsize::new(256).expect("256 should be a count"),
    };
}

impl Display for UnitBlockPagesAttentionRoutineSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "units={}", self.units)
    }
}

/// What the block-pages launch compiles: one unit an entry of the table.
#[derive(Debug, Clone, PartialEq)]
pub struct UnitBlockPagesAttentionBlueprint {
    pub partitioning: Partitioning,
}

/// Composes each sequence's listed blocks of keys with the cache's page table into the table of a
/// cache read as pages of one block each, one unit an entry, before the attention reads it.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnitBlockPagesAttentionRoutine;

impl Routine for UnitBlockPagesAttentionRoutine {
    type Problem = UnitBlockPagesAttentionProblem;
    type Microkernel = UnitBlockPagesMicrokernel;
    type Settings = UnitBlockPagesAttentionRoutineSettings;
    type Blueprint = UnitBlockPagesAttentionBlueprint;
    type Partitioning = Partitioning;

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![UnitBlockPagesAttentionRoutineSettings::DEFAULT]
    }

    /// Its own code reads and writes the tables through its microkernel alone.
    fn vectorize(
        microkernel: &Self::Microkernel,
        _partitioning: &Partitioning,
        vectorization: &mut Vectorization<UnitBlockPagesOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    fn prepare(
        hw: &Hardware,
        problem: &Self::Problem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let entries = problem.entry_count();
        if entries == 0 {
            return Err(ATTENTION_EXTENT_EMPTY);
        }
        if u32::try_from(entries).is_err() {
            return Err(BLOCK_PAGES_UNCOUNTED);
        }
        let plane_width = hw.dispatch_plane_size();
        let cube = UnitCube {
            plane_unit_count: plane_width as usize,
            plane_count: settings.units.get().div_ceil(plane_width as usize),
        };
        let levels = Levels::leaf(&[(LISTED, 1)])
            .launch_units(&[LISTED], cube)
            .build();
        let partitioning = Partitioning::new(Space::new(&[(LISTED, entries)]), levels);
        let resources = CubeResources {
            plane_width,
            shared_memory: 0,
        };
        let cubes = partitioning.cube_count_for(&hw.properties.hardware);
        let grid = Grid::with_cube_count(hw, &partitioning, resources, cubes)?;
        Ok((UnitBlockPagesAttentionBlueprint { partitioning }, grid))
    }

    fn estimate(
        _problem: &Self::Problem,
        _blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        UnitBlockPagesMicrokernel.estimate(&(), &(), grid.planes(), estimate);
    }
}

/// The pages of the cache, the view of one block a page and the listed blocks one launch of the
/// block-pages routine reads, and the table it writes.
#[derive(Debug, Clone)]
pub struct UnitBlockPagesAttentionArgs<'a> {
    /// The `u32` blocks each sequence lists, `[b, listed]`.
    pub blocks: &'a PlainTensor,
    /// The `u32` pages of the cache each sequence holds, `[b, pages_per_sequence]`.
    pub pages: &'a PlainTensor,
    /// The `u32` table written, `[b, listed]`.
    pub block_pages: &'a PlainTensor,
    /// Blocks the view steps from one page of the cache to the next.
    pub page_step_block_count: usize,
    /// The pool's last page.
    pub last_page: usize,
}

impl UnitBlockPagesAttentionRoutine {
    /// The launch of `(blueprint, grid)` writing `args`' table for `problem`.
    ///
    /// # Assumptions
    ///
    /// `(blueprint, grid)` is what [`prepare`](Routine::prepare) gave for `problem` on the device
    /// of `client`, and `args` holds tables of `problem`'s sequences and listed blocks.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the device refuses the grid `prepare` admitted.
    pub fn launch(
        client: &Client,
        problem: &UnitBlockPagesAttentionProblem,
        (blueprint, grid): &(UnitBlockPagesAttentionBlueprint, Grid),
        args: UnitBlockPagesAttentionArgs,
    ) -> Result<(), Decline> {
        let partitioning = &blueprint.partitioning;
        let launcher = grid.launcher(client, || {
            (
                partitioning.clone().all_dynamic(),
                partitioning.space().clone(),
            )
        })?;
        unit_block_pages_attention_kernel::launch(
            client,
            grid.launch.cube_count.clone(),
            grid.launch.cube_dim,
            args.blocks.binding().clone().into_tensor_arg(),
            args.pages.binding().clone().into_tensor_arg(),
            args.block_pages.binding().clone().into_tensor_arg(),
            problem.listed_count as u32,
            problem.blocks_per_page_count as u32,
            args.page_step_block_count as u32,
            args.last_page as u32,
            launcher.partitioning_arg(),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    /// The routine asks nothing of the device: it prepares on one lacking every feature.
    #[test]
    fn prepares_on_a_featureless_device() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let problem = UnitBlockPagesAttentionProblem {
            sequences_count: 3,
            listed_count: 5,
            blocks_per_page_count: 4,
        };
        let settings = UnitBlockPagesAttentionRoutineSettings::DEFAULT;

        assert!(UnitBlockPagesAttentionRoutine::prepare(&hw, &problem, &settings).is_ok());
    }

    /// A table listing no block declines.
    #[test]
    fn a_table_of_no_entry_declines() {
        let empty = UnitBlockPagesAttentionProblem {
            sequences_count: 3,
            listed_count: 0,
            blocks_per_page_count: 4,
        };
        let settings = UnitBlockPagesAttentionRoutineSettings::DEFAULT;

        assert_eq!(
            UnitBlockPagesAttentionRoutine::prepare(&devices::m2_pro(), &empty, &settings).err(),
            Some(ATTENTION_EXTENT_EMPTY)
        );
    }
}
