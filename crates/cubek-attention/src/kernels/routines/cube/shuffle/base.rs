use crate::kernels::routines::cube::packed::{COMPACT_REQUIRES_QUERY_ENDS, PackedQueryGrid};
use crate::kernels::{
    ATTENTION_PACKED_UNREAD, AttentionBinder, AttentionBlueprint, AttentionCacheLayout,
    AttentionPartitioning, AttentionRoutine, AttentionRoutineProblem, AttentionWorkspaceArgs,
    EmptyAttentionWorkspaceView, QueryOrder,
};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::launch::{Buffered, OutputArgs, StoredTileOperand};
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_compose::{
    AttentionMicrokernel, CompositionBlueprint, KernelOperandsLaunch, RawTensorLaunch,
    cube_composition_kernel,
};
use cubek_microkernel::attention::AttentionOperand;
use cubek_microkernel::attention::cube::{
    CubeUnstagedAttentionMicrokernel, CubeUnstagedAttentionMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Breakable, CubeResources, Grid, Routine};
use cubek_std::scope::Scope;

/// Attention with every cube owning a box of queries of some heads of the group, and walking
/// nothing else: each plane of the cube owns its rows of one head and reads its keys and values
/// where they lie, its units scoring a key in teams and summing their partial dots across the
/// plane, and the cube's planes along the keys merging their rows in shared memory. The cubes
/// cover the queries and the heads, one batch and key head each.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeShuffleAttentionRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleAttentionRoutineSettings {
    pub microkernel: CubeUnstagedAttentionMicrokernelSettings,
    /// The order the cubes take the boxes of queries in: part of the partitioning.
    pub queries: QueryOrder,
}

impl CubeShuffleAttentionRoutineSettings {
    /// Four planes of the plane shuffle's default splitting one head's keys.
    pub const DEFAULT: Self = Self {
        microkernel: CubeUnstagedAttentionMicrokernelSettings::DEFAULT,
        queries: QueryOrder::InOrder,
    };
}

impl core::fmt::Display for CubeShuffleAttentionRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}{}", self.microkernel, self.queries)
    }
}

pub type CubeShuffleAttentionRoutineBlueprint =
    AttentionBlueprint<CubeUnstagedAttentionMicrokernel>;

impl Routine for CubeShuffleAttentionRoutine {
    type Problem = AttentionRoutineProblem;
    type Microkernel = CubeUnstagedAttentionMicrokernel;
    type Settings = CubeShuffleAttentionRoutineSettings;
    type Blueprint = CubeShuffleAttentionRoutineBlueprint;
    type Partitioning = AttentionPartitioning;

    /// Its microkernel's settings
    /// ([`CubeUnstagedAttentionMicrokernelSettings::listed`]) in query order, then its
    /// microkernel's lead with the boxes taken last first.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        CubeUnstagedAttentionMicrokernelSettings::DEFAULT
            .listed()
            .into_iter()
            .map(|microkernel| Self::Settings {
                microkernel,
                queries: QueryOrder::InOrder,
            })
            .chain([Self::Settings {
                queries: QueryOrder::LastFirst,
                ..Self::Settings::DEFAULT
            }])
            .collect()
    }
    /// Nothing of its own: it walks cubes, and its microkernel makes every access.
    fn vectorize(
        microkernel: &CubeUnstagedAttentionMicrokernel,
        partitioning: &AttentionPartitioning,
        vectorization: &mut Vectorization<AttentionOperand>,
    ) {
        microkernel.vectorize(partitioning.cube_space(), vectorization);
    }

    /// Nothing of its own: the cube microkernel places the staging and its planes the work.
    fn estimate(
        problem: &AttentionRoutineProblem,
        blueprint: &CubeShuffleAttentionRoutineBlueprint,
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

    /// The best cube of plane shuffles at the settings, a cube a box, holding a plane for every
    /// head it holds along every plane of its queries and of their keys, each as many units as the
    /// device's plane, and the shared memory the cube microkernel asks for, the cubes taking the
    /// boxes in the settings' order.
    fn prepare(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.admit_extents()?;
        problem.admit_on(hw)?;
        if let AttentionCacheLayout::Packed(_) = problem.cache {
            return Err(ATTENTION_PACKED_UNREAD);
        }
        let item = problem.work_item();
        let microkernel = CubeUnstagedAttentionMicrokernel::best(hw, &item, &settings.microkernel)?;
        problem.admit_registers_on(hw, microkernel.plane().registers_per_unit(&item))?;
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
                microkernel.page_steps(),
                AttentionPartitioning::ONE_CUBE_A_BOX,
                settings.queries,
            ),
            PackedQueryGrid::Compact(_) => AttentionPartitioning::compact_packed_queries(
                problem.space(),
                microkernel.tiling(),
                microkernel.page_steps(),
                settings.queries,
            ),
        };
        let cube = CubeResources {
            plane_width: hw.plane_dim()?,
            shared_memory: microkernel.shared_memory(&item),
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
        Ok((blueprint, grid))
    }
}

impl AttentionRoutine<CubeUnstagedAttentionMicrokernel> for CubeShuffleAttentionRoutine {
    type Kept = EmptyAttentionWorkspaceView;

    fn kept_shape(
        _problem: &AttentionRoutineProblem,
        _blueprint: &CubeShuffleAttentionRoutineBlueprint,
    ) {
    }

    fn bind<'a>(
        binder: &AttentionBinder<'a>,
        args: AttentionWorkspaceArgs<()>,
        blueprint: CubeShuffleAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let tensors = binder.tensors();
        let binding = binder.bind(&blueprint, &grid, &args.query)?;
        if blueprint.compact_packed_queries && binding.query_ends.is_none() {
            return Result::broken(COMPACT_REQUIRES_QUERY_ENDS);
        }
        let problem = tensors.problem();
        let (key, value) = binding.cache.into_tiles()?;
        let max_q_blocks = PackedQueryGrid::max_q_blocks(
            problem.query_count,
            binding.query_count as usize,
            blueprint.microkernel.seq_q(),
        );
        let composed = CompositionBlueprint::for_attention(
            Scope::Cube,
            AttentionMicrokernel::CubeShuffle {
                microkernel: blueprint.microkernel,
                value_dim_count: problem.value_dim_count,
                visibility: problem.visibility,
                compact: blueprint.compact_packed_queries,
            },
        );
        let [sum, eq, ek, _ev, eo] = problem.work_item().operand_elements();
        let operands = KernelOperandsLaunch::attention(
            binding.query,
            key,
            value,
            None,
            binding.tables.mask,
            binding.tables.distance_bias,
            RawTensorLaunch::u32(binding.lengths),
            binding.query_ends.map(RawTensorLaunch::u32),
            &[binding.query_count, max_q_blocks, problem.key_count as u32],
            binding.scale,
        );
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes of
        // a tile the problem's edge cuts short, the keys and values are read no further than the
        // attended length, capped at the keys the launch is given, the problem's positions the
        // buffers or their table reach, and the kernel indexes no buffer but through its tiles and
        // each sequence's entry of the lengths and of the query ends; the slots the planes merge in
        // are the cube's own.
        Ok(move || unsafe {
            cube_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.widths.query,
                operands,
                ComptimeOptionArgs::None,
                OutputArgs::Tensor(binding.out),
                binding.logsumexp.map(Box::new).into(),
                ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [sum, eq, ek, eo],
            );
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_support::{
        FP8_CACHES, cached, featureless, offering, offering_fp8, prepares,
    };
    use crate::kernels::{ATTENTION_REGISTERS_PAST_DEVICE, AttentionCacheLayout, QueryLayout};
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::attention::S;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// A decode step, a few positions of a prompt whose queries divide nothing, and a wide group
    /// over a long cache in `f32`.
    fn problems() -> [AttentionRoutineProblem; 3] {
        [
            AttentionRoutineProblem::dense((1, 32, 8), (1, 2048), (128, 128), F16),
            AttentionRoutineProblem::dense((2, 8, 2), (5, 300), (64, 64), F16),
            AttentionRoutineProblem::dense((1, 16, 1), (1, 4096), (128, 128), F32),
        ]
    }

    /// Every setting prepares where the device commits to a plane width, with no matrix
    /// instruction at all; one other than the default may ask for more than a cube holds, and
    /// says so.
    #[test]
    fn every_setting_prepares_where_planes_run() {
        for hw in [devices::m2_pro(), devices::h100()] {
            for (position, settings) in CubeShuffleAttentionRoutine::settings(&hw)
                .iter()
                .enumerate()
            {
                for problem in problems() {
                    let prepared = CubeShuffleAttentionRoutine::prepare(&hw, &problem, settings);
                    let outgrown = matches!(
                        prepared,
                        Err(Decline::SharedMemoryPastDevice { .. }
                            | Decline::CubePastDevice { .. }
                            | ATTENTION_REGISTERS_PAST_DEVICE)
                    );
                    assert!(
                        prepared.is_ok() || (position > 0 && outgrown),
                        "{settings} on {hw:?}: {prepared:?}"
                    );
                }
            }
        }
    }

    /// Every setting that prepares lines the query, the keys, the values and the output at one
    /// width: the kernel binds them at the query's.
    #[test]
    fn every_setting_lines_its_operands_at_one_width() {
        for hw in [devices::m2_pro(), devices::h100()] {
            let settings = CubeShuffleAttentionRoutine::settings(&hw);
            let prepared = settings
                .iter()
                .flat_map(|settings| {
                    problems().map(|problem| {
                        CubeShuffleAttentionRoutine::prepare(&hw, &problem, settings)
                    })
                })
                .filter_map(Result::ok);
            for (blueprint, _) in prepared {
                let widths = &blueprint.widths;
                assert_eq!(
                    [widths.key, widths.value, widths.out],
                    [widths.query; 3],
                    "{hw:?}"
                );
            }
        }
    }

    /// Every setting declines where the device commits to no plane width, rather than launching
    /// on lanes it would misread.
    #[test]
    fn every_setting_declines_without_a_plane_width() {
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            for settings in CubeShuffleAttentionRoutine::settings(&devices::m2_pro()) {
                for problem in problems() {
                    let declined = CubeShuffleAttentionRoutine::prepare(&hw, &problem, &settings);
                    let unserved = Decline::Unserved {
                        why: CubeUnstagedAttentionMicrokernel::decline(&settings.microkernel),
                    };
                    assert_eq!(declined.err(), Some(unserved), "{settings} on {hw:?}");
                }
            }
        }
    }

    /// A cube over pages of 64 positions walks a page at a time, every page holding several of
    /// its steps: it still stages one step, and its box is still the whole sequence.
    #[test]
    fn a_cube_over_pages_stages_one_step() {
        let [decode, ..] = problems();
        let paged = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Pages { page_size: 64 },
            ..decode
        };
        let settings = &CubeShuffleAttentionRoutine::settings(&devices::m2_pro())[0];
        let (blueprint, _) =
            CubeShuffleAttentionRoutine::prepare(&devices::m2_pro(), &paged, settings)
                .expect("the lead prepares on the M2");
        let keys = blueprint.microkernel.seq_kv();
        assert_eq!(
            blueprint.microkernel.page_steps().map(|steps| steps.get()),
            Some(64 / keys)
        );
        assert_eq!(blueprint.partitioning.stage().extent(S), keys);
        assert_eq!(blueprint.partitioning.cube_space().extent(S), 2048);
    }

    /// A sparse serving batch, its queries end to end, compacts its grid onto the tiles its
    /// queries span, and stages each step as the same problem dense does, over paged and
    /// unpaged caches alike.
    #[test]
    fn a_compact_grid_stages_as_the_dense_one() {
        let hw = devices::rtx_pro_6000();
        let settings = &CubeShuffleAttentionRoutine::settings(&hw)[0];
        let dense = AttentionRoutineProblem::dense((129, 32, 8), (64, 2048), (128, 128), F16);
        for cache in [
            AttentionCacheLayout::Sequences,
            AttentionCacheLayout::Pages { page_size: 64 },
        ] {
            let dense = AttentionRoutineProblem {
                cache,
                ..dense.clone()
            };
            let packed = AttentionRoutineProblem {
                queries: QueryLayout::EndToEnd { total_count: 64 },
                ..dense.clone()
            };
            let (dense, dense_grid) = CubeShuffleAttentionRoutine::prepare(&hw, &dense, settings)
                .expect("the lead should prepare on the RTX PRO 6000");
            let (packed, packed_grid) =
                CubeShuffleAttentionRoutine::prepare(&hw, &packed, settings)
                    .expect("the lead should prepare on the RTX PRO 6000");

            assert!(packed.compact_packed_queries && !dense.compact_packed_queries);
            assert_eq!(packed.partitioning.stage(), dense.partitioning.stage());
            assert_eq!(packed_grid.shared_memory, dense_grid.shared_memory);
        }
    }

    /// A cube's planes split a decode step's keys into up to eight runs.
    #[test]
    fn a_decode_step_reaches_eight_planes_along_the_keys() {
        let settings = CubeShuffleAttentionRoutine::settings(&offering(devices::m2_pro(), 8));
        let planes: std::collections::BTreeSet<usize> = settings
            .iter()
            .map(|s| s.microkernel.planes_along_keys.get())
            .collect();
        assert!(planes.contains(&8), "planes along keys {planes:?}");
    }

    /// The planes widen `e4m3` keys or values into the sum as they read them, at a prompt and at
    /// a decode step.
    #[test]
    fn every_fp8_cache_is_read_at_a_prompt_and_at_a_decode_step() {
        let hw = offering_fp8();
        for (key, value) in FP8_CACHES {
            for queries in [512, 1] {
                let problem = cached(queries, 4096, key, value).unbounded();
                assert!(
                    prepares::<CubeShuffleAttentionRoutine>(&hw, &problem),
                    "{key:?} keys beside {value:?} values at {queries} queries"
                );
            }
        }
    }

    /// Settings whose per-unit register estimate exceeds the device's `unit_register_count`
    /// decline cleanly: on 128-register Apple Silicon (`m2_pro`), `rows = 8, units_per_key = 16`
    /// fits at `head_dim = 64` (88 registers) and declines at `head_dim = 128` (160 registers),
    /// while on 255-register CUDA (`h100`) it fits at `head_dim = 128`.
    #[test]
    fn declines_settings_past_unit_register_count() {
        use cubek_microkernel::attention::plane::PlaneShuffleAttentionMicrokernelSettings;
        let rows_8 = CubeShuffleAttentionRoutineSettings {
            microkernel: CubeUnstagedAttentionMicrokernelSettings {
                plane: PlaneShuffleAttentionMicrokernelSettings {
                    seq_q: core::num::NonZeroUsize::new(8).unwrap(),
                    ..CubeShuffleAttentionRoutineSettings::DEFAULT
                        .microkernel
                        .plane
                },
                ..CubeShuffleAttentionRoutineSettings::DEFAULT.microkernel
            },
            ..CubeShuffleAttentionRoutineSettings::DEFAULT
        };
        let d64 = AttentionRoutineProblem::dense((1, 24, 24), (80, 80), (64, 64), F16);
        let d128 = AttentionRoutineProblem::dense((1, 24, 24), (80, 80), (128, 128), F16);

        assert!(CubeShuffleAttentionRoutine::prepare(&devices::m2_pro(), &d64, &rows_8).is_ok());
        assert_eq!(
            CubeShuffleAttentionRoutine::prepare(&devices::m2_pro(), &d128, &rows_8).err(),
            Some(ATTENTION_REGISTERS_PAST_DEVICE)
        );
        assert!(CubeShuffleAttentionRoutine::prepare(&devices::h100(), &d128, &rows_8).is_ok());
    }

    /// Its planes shuffle across a plane width the device commits to: lacking every feature, the
    /// lead's microkernel serves nothing.
    #[test]
    fn declines_on_a_featureless_device() {
        let hw = featureless(devices::h100());
        let settings = CubeShuffleAttentionRoutineSettings::DEFAULT;
        let [decode, ..] = problems();

        let declined = CubeShuffleAttentionRoutine::prepare(&hw, &decode, &settings);

        let unserved = Decline::Unserved {
            why: CubeUnstagedAttentionMicrokernel::decline(&settings.microkernel),
        };
        assert_eq!(declined.err(), Some(unserved));
    }
}
