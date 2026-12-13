use super::kernel::cube_staged_attention_kernel;
use crate::kernels::routines::cube::packed::{COMPACT_REQUIRES_QUERY_ENDS, PackedQueryGrid};
use crate::kernels::{
    AttentionBinder, AttentionBlueprint, AttentionCacheLayout, AttentionPartitioning,
    AttentionRoutine, AttentionRoutineProblem, AttentionTensors, AttentionWorkspaceArgs, KeyFixup,
    PackedLayout, QueryOrder,
};
use cubecl::tile::StageStorage;
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_microkernel::attention::cube::{
    CubeAttentionMicrokernel, CubeAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::{AttentionMicrokernel, AttentionOperand, CacheOrder};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Breakable, CubeResources, Grid, Routine};

/// What the staged cube declines on a packed cache whose keys carry the QJL fix-up: its stage
/// holds the keys decoded from one tile, and the fix-up is a second.
pub const STAGED_FIXUP_UNREAD: Decline = Decline::Unserved {
    why: "the staged cube stages a packed cache's keys from one tile, and a QJL fix-up is a second",
};

/// What the staged cube declines on a packed cache when its planes read the keys transposed: a
/// packed cache is bound as its words lie, a key a row.
pub const STAGED_PACKED_TRANSPOSED: Decline = Decline::Unserved {
    why: "a packed cache is bound as it is stored, and these planes read a side along its keys",
};

/// Attention with every cube owning a box of queries of some heads of the group, and walking
/// nothing else: the cube microkernel stages the keys and values once for its planes, each plane
/// owning its queries of one head. The cubes cover the queries and the heads, one batch and key
/// head each; a group wider than a cube's heads reads its keys once a cube.
///
/// Its planes are fragments of a square matrix instruction, which read the stage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedAttentionRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedAttentionRoutineSettings {
    pub microkernel: CubeAttentionMicrokernelSettings,
    /// The order the cubes take the boxes of queries in: part of the partitioning.
    pub queries: QueryOrder,
}

pub type CubeStagedAttentionRoutineBlueprint =
    AttentionBlueprint<CubeAttentionMicrokernel, StageStorage>;

impl CubeStagedAttentionRoutineSettings {
    /// The cube's lead over plane fragments, its boxes taken in order.
    pub const DEFAULT: Self = Self {
        microkernel: CubeAttentionMicrokernelSettings::FRAGMENT,
        queries: QueryOrder::InOrder,
    };
}

impl core::fmt::Display for CubeStagedAttentionRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}{}", self.microkernel, self.queries)
    }
}

impl Routine for CubeStagedAttentionRoutine {
    type Problem = AttentionRoutineProblem;
    type Microkernel = CubeAttentionMicrokernel;
    type Settings = CubeStagedAttentionRoutineSettings;
    type Blueprint = CubeStagedAttentionRoutineBlueprint;
    type Partitioning = AttentionPartitioning;

    /// Its default, then its microkernel's settings over plane fragments
    /// ([`CubeAttentionMicrokernelSettings::listed`]) with the boxes taken last first. Under a
    /// causal mask a
    /// later box sees more keys, so the heaviest start first and the light ones fill the
    /// device's tail; without one the order changes nothing. On an RTX PRO 6000, a 6016 by 8192
    /// causal `f16` prompt (32/8 heads, head dim 128) takes 8 to 10% less time last first on
    /// every setting tried.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let last_first = CubeAttentionMicrokernelSettings::FRAGMENT
            .listed(hw)
            .into_iter()
            .map(|microkernel| Self::Settings {
                microkernel,
                queries: QueryOrder::LastFirst,
            });
        core::iter::once(Self::Settings::DEFAULT)
            .chain(last_first)
            .collect()
    }

    /// Nothing of its own: it walks cubes, and its microkernel makes every access.
    fn vectorize(
        microkernel: &CubeAttentionMicrokernel,
        partitioning: &AttentionPartitioning,
        vectorization: &mut Vectorization<AttentionOperand>,
    ) {
        microkernel.vectorize(&partitioning.cube_space(), vectorization);
    }

    /// Nothing of its own: the cube microkernel places the staging and its planes the work.
    fn estimate(
        problem: &AttentionRoutineProblem,
        blueprint: &CubeStagedAttentionRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        blueprint.microkernel.estimate(
            &problem.work_item(),
            &blueprint.partitioning.cube_space(),
            grid.planes(),
            estimate,
        );
    }

    /// The best cube at the settings, a cube a box, holding a plane for every
    /// head it holds along every plane of its queries and of their keys, each as many units as
    /// the device's plane, and the shared memory the cube microkernel asks for, its stages laid out
    /// as its planes read them, the cubes taking the boxes in the settings' order. Its planes read
    /// the stage as it is laid out, and merge their queries where they split the keys.
    fn prepare(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.admit_extents()?;
        problem.admit_on(hw)?;
        let packed = match problem.cache {
            AttentionCacheLayout::Packed(PackedLayout {
                fixup: KeyFixup::Qjl,
                ..
            }) => return Err(STAGED_FIXUP_UNREAD),
            AttentionCacheLayout::Packed(_) => true,
            AttentionCacheLayout::Sequences | AttentionCacheLayout::Pages { .. } => false,
        };
        let item = problem.work_item();
        let microkernel = CubeAttentionMicrokernel::best(hw, &item, &settings.microkernel)?;
        if packed && microkernel.cache_order() != CacheOrder::AS_STORED {
            return Err(STAGED_PACKED_TRANSPOSED);
        }
        let packed =
            PackedQueryGrid::for_problem(hw, problem, microkernel.seq_q(), microkernel.heads);
        let partitioning = match packed {
            PackedQueryGrid::FromPartitioning => AttentionPartitioning::new(
                problem.space(),
                microkernel.tiling(),
                microkernel.page_steps,
                AttentionPartitioning::ONE_CUBE_A_BOX,
                settings.queries,
            ),
            PackedQueryGrid::Compact(_) => AttentionPartitioning::compact_packed_queries(
                problem.space(),
                microkernel.tiling(),
                microkernel.page_steps,
                settings.queries,
            ),
        };
        let storage = microkernel.stage_storage(partitioning.stage());
        let cube = CubeResources {
            plane_width: hw.plane_dim()?,
            shared_memory: microkernel.shared_memory(hw, &item, &storage),
        };
        let (cube_count, compact) = match packed {
            PackedQueryGrid::FromPartitioning => (partitioning.as_tile().cube_count(), false),
            PackedQueryGrid::Compact(count) => (count, true),
        };
        let grid = Grid::with_cube_count(hw, partitioning.as_tile(), cube, cube_count)?;
        if settings.microkernel.planes_along_keys.get() > 1 {
            microkernel.plane.merges_rows()?;
        }
        let mut vectorization = Vectorization::new();
        Self::vectorize(&microkernel, &partitioning, &mut vectorization);
        let blueprint = AttentionBlueprint {
            compact_packed_queries: compact,
            ..AttentionBlueprint::new(
                hw,
                problem,
                microkernel,
                partitioning,
                vectorization,
                storage,
            )
        };
        Ok((blueprint, grid))
    }
}

impl AttentionRoutine<CubeAttentionMicrokernel, StageStorage> for CubeStagedAttentionRoutine {
    type Kept = ();

    fn carve(
        _binder: &AttentionBinder,
        _problem: &AttentionRoutineProblem,
        _blueprint: &CubeStagedAttentionRoutineBlueprint,
    ) -> Result<(), Decline> {
        Ok(())
    }

    /// Every cube staging its keys and values once for its planes, which read the stage, laid
    /// out as the blueprint's storage.
    fn bind<'a>(
        tensors: &'a AttentionTensors,
        args: AttentionWorkspaceArgs<()>,
        blueprint: CubeStagedAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let binder = AttentionBinder::new(tensors);
        let scale = binder.scale();
        let binding = binder.bind(&blueprint, &grid, &args.query)?;
        if blueprint.compact_packed_queries && binding.query_ends.is_none() {
            return Result::broken(COMPACT_REQUIRES_QUERY_ENDS);
        }
        let problem = tensors.problem();
        let (key, value) = binding.cache.into_tiles()?;
        // Its planes keep their sums in the first, read the query and the keys' stage in the
        // second and cast their probabilities to the values' element in the last; the output is
        // stored as its tile states.
        let [sum, _, staged, probabilities] = blueprint
            .microkernel
            .served(&problem.work_item())
            .served_kernel_elements();
        let max_q_blocks = PackedQueryGrid::max_q_blocks(
            problem.query_count,
            binding.query_count as usize,
            blueprint.microkernel.seq_q(),
        );
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes of
        // a tile the problem's edge cuts short, the keys and values are read no further than the
        // attended length, capped at the keys the launch is given, the problem's positions the
        // buffers or their table reach, and the kernel indexes no buffer but through its tiles and
        // each sequence's entry of the lengths and of the query ends; each plane's windows are its
        // own.
        Ok(move || unsafe {
            cube_staged_attention_kernel::launch_unchecked(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                binding.query,
                key,
                value,
                binding.out,
                binding.logsumexp.into(),
                binding.mask.into(),
                binding.lengths,
                binding.query_ends.into(),
                binding.query_count,
                max_q_blocks,
                problem.key_count as u32,
                scale,
                binding.launcher.partitioning_arg(),
                blueprint.microkernel,
                blueprint.shared_memory.clone(),
                problem.visibility,
                blueprint.compact_packed_queries,
                [sum, staged, probabilities],
            );
        })
    }
}
