//! The table composing listed blocks of keys with a cache's pages
//! ([`UnitBlockPagesAttentionRoutine`]).

use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::Dimension;
use cubecl::tile::launch::StoredTileOperand;
use cubek_compose::{
    AttentionMicrokernel, CompositionBlueprint, KernelOperandsLaunch, RawOutputsLaunch,
    RawTensorLaunch, VoidDestination, unit_composition_kernel,
};
use cubek_std::scope::Scope;

/// The listed blocks, one a unit: the only dimension of the block-pages space.
const LISTED: Dimension = Dimension(0);
use super::microkernel::{UnitBlockPagesMicrokernel, UnitBlockPagesOperand};
use crate::kernels::ATTENTION_EXTENT_EMPTY;
use core::fmt::{self, Display};
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Levels, Partitioning, Space};
use cubecl::tune::Work;
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{EstimatedProblem, Grid, Routine};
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

/// The block-pages routine's knobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitBlockPagesAttentionRoutineSettings {
    /// Units a cube targets, capped at what the device spawns.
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
        if entries == 0 || problem.blocks_per_page_count == 0 {
            return Err(ATTENTION_EXTENT_EMPTY);
        }
        if u32::try_from(entries).is_err() || u32::try_from(problem.blocks_per_page_count).is_err()
        {
            return Err(BLOCK_PAGES_UNCOUNTED);
        }
        let (cube, resources) = super::super::cube::capped_unit_cube(hw, settings.units);
        let levels = Levels::leaf(&[(LISTED, 1)])
            .launch_units(&[LISTED], cube)
            .build();
        let partitioning = Partitioning::new(Space::new(&[(LISTED, entries)]), levels);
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
        let composed =
            CompositionBlueprint::for_attention(Scope::Unit, AttentionMicrokernel::UnitBlockPages);
        let operands = KernelOperandsLaunch::raw_inputs(
            RawTensorLaunch::u32(args.blocks.binding().clone().into_tensor_arg()),
            Some(RawTensorLaunch::u32(
                args.pages.binding().clone().into_tensor_arg(),
            )),
            &[
                problem.listed_count as u32,
                problem.blocks_per_page_count as u32,
                args.page_step_block_count as u32,
                args.last_page as u32,
            ],
        );
        let raw_out = RawOutputsLaunch::one_raw(RawTensorLaunch::u32(
            args.block_pages.binding().clone().into_tensor_arg(),
        ));
        let u32_elem = ElemType::UInt(UIntKind::U32);
        // SAFETY: every unit past `block_pages.len()` writes nothing; each writes its own entry
        // and clamps its page column and pool page index.
        let address_type = operands
            .required_address_type()
            .max(raw_out.required_address_type());
        unsafe {
            unit_composition_kernel::launch_unchecked::<VoidDestination, StoredTileOperand>(
                client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                address_type,
                1,
                operands,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::Some(raw_out),
                launcher.partitioning_arg(),
                composed,
                [u32_elem, u32_elem, u32_elem, u32_elem],
            );
        }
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

    /// A device whose cubes hold fewer units than the setting targets caps the cube instead of
    /// declining.
    #[test]
    fn prepares_on_a_small_cube_device() {
        let hw = devices::cpu_12();
        let problem = UnitBlockPagesAttentionProblem {
            sequences_count: 3,
            listed_count: 5,
            blocks_per_page_count: 4,
        };
        let settings = UnitBlockPagesAttentionRoutineSettings::DEFAULT;
        let (_, grid) = UnitBlockPagesAttentionRoutine::prepare(&hw, &problem, &settings)
            .expect("the cube should cap to the device");

        assert_eq!(grid.launch.cube_dim.num_elems(), 12);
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
