use super::kernel::cube_staged_integer_attention_kernel;
use crate::kernels::routines::cube::packed::{COMPACT_REQUIRES_QUERY_ENDS, PackedQueryGrid};
use crate::kernels::{
    ATTENTION_PACKED_UNREAD, AttentionBinder, AttentionBlueprint, AttentionCacheLayout,
    AttentionPartitioning, AttentionRoutine, AttentionRoutineProblem, AttentionWorkspaceArgs,
    EmptyAttentionWorkspaceView, QueryOrder,
};
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_microkernel::attention::cube::{
    CubeStagedIntegerAttentionMicrokernel, CubeStagedIntegerAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::{AttentionMicrokernel, AttentionOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Breakable, CubeResources, Grid, Routine};

/// Attention with every cube owning a box of queries of some heads of the group, and walking
/// nothing else: its units hold their rows of the query rounded to 8-bit integers, round the keys a
/// stage at a time, and score them in packed dot products. The cubes cover the queries and the
/// heads, one batch and key head each.
///
/// It serves the callers that allow the rounding, on a device whose planes share values and meet:
/// it asks for no matrix instruction, and one without a packed dot product runs the same sum out of
/// others.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedIntegerAttentionRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerAttentionRoutineSettings {
    pub microkernel: CubeStagedIntegerAttentionMicrokernelSettings,
    /// The order the cubes take the boxes of queries in: part of the partitioning.
    pub queries: QueryOrder,
}

pub type CubeStagedIntegerAttentionRoutineBlueprint =
    AttentionBlueprint<CubeStagedIntegerAttentionMicrokernel>;

impl CubeStagedIntegerAttentionRoutineSettings {
    /// The microkernel's default, its boxes taken last first: under a causal mask a later box sees
    /// more keys, so the heaviest start first; without one the order changes nothing.
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedIntegerAttentionMicrokernelSettings::DEFAULT,
        queries: QueryOrder::LastFirst,
    };
}

impl core::fmt::Display for CubeStagedIntegerAttentionRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}{}", self.microkernel, self.queries)
    }
}

impl Routine for CubeStagedIntegerAttentionRoutine {
    type Problem = AttentionRoutineProblem;
    type Microkernel = CubeStagedIntegerAttentionMicrokernel;
    type Settings = CubeStagedIntegerAttentionRoutineSettings;
    type Blueprint = CubeStagedIntegerAttentionRoutineBlueprint;
    type Partitioning = AttentionPartitioning;

    /// Its microkernel's settings, the default's order on each.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedIntegerAttentionMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self::Settings {
                microkernel,
                ..Self::Settings::DEFAULT
            })
            .collect()
    }

    /// Nothing of its own: it walks cubes, and its microkernel makes every access.
    fn vectorize(
        microkernel: &CubeStagedIntegerAttentionMicrokernel,
        partitioning: &AttentionPartitioning,
        vectorization: &mut Vectorization<AttentionOperand>,
    ) {
        microkernel.vectorize(partitioning.cube_space(), vectorization);
    }

    /// Nothing of its own: the cube microkernel places the staging and its units' work.
    fn estimate(
        problem: &AttentionRoutineProblem,
        blueprint: &CubeStagedIntegerAttentionRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        blueprint.microkernel.estimate(
            &problem.work_item(),
            blueprint.partitioning.cube_space(),
            grid.planes(),
            estimate,
        );
    }

    /// The cube the settings size, a cube a box, its planes as wide as the device's, and the shared
    /// memory its microkernel asks for, the cubes taking the boxes in the settings' order.
    fn prepare(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.admit_extents()?;
        problem.admit_on(hw)?;
        problem.allowed_rounding.admit_eight_bits()?;
        if let AttentionCacheLayout::Packed(_) = problem.cache {
            return Err(ATTENTION_PACKED_UNREAD);
        }
        hw.plane_dim()?;
        let item = problem.work_item();
        let microkernel =
            CubeStagedIntegerAttentionMicrokernel::best(hw, &item, &settings.microkernel)?;
        let packed = PackedQueryGrid::for_problem(
            hw,
            problem,
            microkernel.seq_q(),
            microkernel.layout().heads,
        );
        let partitioning = match packed {
            PackedQueryGrid::FromPartitioning => AttentionPartitioning::new(
                problem.space(),
                microkernel.tiling(),
                None,
                AttentionPartitioning::ONE_CUBE_A_BOX,
                settings.queries,
            ),
            PackedQueryGrid::Compact(_) => AttentionPartitioning::compact_packed_queries(
                problem.space(),
                microkernel.tiling(),
                None,
                settings.queries,
            ),
        };
        let cube = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: microkernel.shared_memory(),
        };
        let (cube_count, compact) = match packed {
            PackedQueryGrid::FromPartitioning => (partitioning.as_tile().cube_count(), false),
            PackedQueryGrid::Compact(count) => (count, true),
        };
        let grid = Grid::with_cube_count(hw, partitioning.as_tile(), cube, cube_count)?;
        let mut vectorization = Vectorization::new();
        Self::vectorize(&microkernel, &partitioning, &mut vectorization);
        let blueprint = AttentionBlueprint {
            compact_packed_queries: compact,
            ..AttentionBlueprint::new(hw, problem, microkernel, partitioning, vectorization, ())
        };
        problem.admit_word_bindings(&blueprint)?;
        Ok((blueprint, grid))
    }
}

impl AttentionRoutine<CubeStagedIntegerAttentionMicrokernel> for CubeStagedIntegerAttentionRoutine {
    type Kept = EmptyAttentionWorkspaceView;

    fn kept_shape(
        _problem: &AttentionRoutineProblem,
        _blueprint: &CubeStagedIntegerAttentionRoutineBlueprint,
    ) {
    }

    /// Every cube rounding its keys, and staging them and its values, for its units.
    fn bind<'a>(
        binder: &AttentionBinder<'a>,
        args: AttentionWorkspaceArgs<()>,
        blueprint: CubeStagedIntegerAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let tensors = binder.tensors();
        let binding = binder.bind(&blueprint, &grid, &args.query)?;
        if blueprint.compact_packed_queries && binding.query_ends.is_none() {
            return Result::broken(COMPACT_REQUIRES_QUERY_ENDS);
        }
        let problem = tensors.problem();
        let (key, value) = binding.cache.into_tiles()?;
        let elements = blueprint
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
        // each sequence's entry of the lengths and of the query ends; its shared memory is the
        // cube's own.
        Ok(move || unsafe {
            cube_staged_integer_attention_kernel::launch_unchecked(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                binding.query,
                key,
                value,
                binding.out,
                binding.logsumexp.into(),
                binding.tables,
                binding.lengths,
                binding.query_ends.into(),
                binding.query_count,
                max_q_blocks,
                problem.key_count as u32,
                binding.scale,
                binding.launcher.partitioning_arg(),
                blueprint.microkernel,
                problem.visibility,
                blueprint.compact_packed_queries,
                elements,
            );
        })
    }
}
