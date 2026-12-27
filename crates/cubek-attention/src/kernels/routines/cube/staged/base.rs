use crate::kernels::routines::cube::packed::{COMPACT_REQUIRES_QUERY_ENDS, PackedQueryGrid};
use crate::kernels::{
    AttentionBinder, AttentionBlueprint, AttentionCacheLayout, AttentionPartitioning,
    AttentionRoutine, AttentionRoutineProblem, AttentionWorkspaceArgs, EmptyAttentionWorkspaceView,
    KeyFixup, PackedLayout, QueryOrder,
};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::StageStorage;
use cubecl::tile::launch::{Buffered, OutputArgs, StoredTileOperand};
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, RawTensorLaunch, cube_composition_kernel,
};
use cubek_microkernel::attention::cube::{
    CubeStagedAttentionMicrokernel, CubeStagedAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::{AttentionMicrokernel, AttentionOperand, CacheOrder};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Breakable, CubeResources, Grid, Routine};
use cubek_std::scope::Scope;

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
    pub microkernel: CubeStagedAttentionMicrokernelSettings,
    /// The order the cubes take the boxes of queries in: part of the partitioning.
    pub queries: QueryOrder,
}

pub type CubeStagedAttentionRoutineBlueprint =
    AttentionBlueprint<CubeStagedAttentionMicrokernel, StageStorage>;

impl CubeStagedAttentionRoutineSettings {
    /// The cube's lead over plane fragments, its boxes taken in order.
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedAttentionMicrokernelSettings::DEFAULT,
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
    type Microkernel = CubeStagedAttentionMicrokernel;
    type Settings = CubeStagedAttentionRoutineSettings;
    type Blueprint = CubeStagedAttentionRoutineBlueprint;
    type Partitioning = AttentionPartitioning;

    /// Its default, then its microkernel's settings
    /// ([`CubeStagedAttentionMicrokernelSettings::listed`]) with the boxes taken last first. Under
    /// a causal mask a
    /// later box sees more keys, so the heaviest start first and the light ones fill the
    /// device's tail; without one the order changes nothing. On an RTX PRO 6000, a 6016 by 8192
    /// causal `f16` prompt (32/8 heads, head dim 128) takes 8 to 10% less time last first on
    /// every setting tried.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let last_first = CubeStagedAttentionMicrokernelSettings::DEFAULT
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
        microkernel: &CubeStagedAttentionMicrokernel,
        partitioning: &AttentionPartitioning,
        vectorization: &mut Vectorization<AttentionOperand>,
    ) {
        microkernel.vectorize(partitioning.cube_space(), vectorization);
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
            blueprint.partitioning.cube_space(),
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
        let microkernel = CubeStagedAttentionMicrokernel::best(hw, &item, &settings.microkernel)?;
        if packed && microkernel.cache_order() != CacheOrder::AS_STORED {
            return Err(STAGED_PACKED_TRANSPOSED);
        }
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
        problem.admit_word_bindings(&blueprint)?;
        Ok((blueprint, grid))
    }
}

impl AttentionRoutine<CubeStagedAttentionMicrokernel, StageStorage> for CubeStagedAttentionRoutine {
    type Kept = EmptyAttentionWorkspaceView;

    fn kept_shape(
        _problem: &AttentionRoutineProblem,
        _blueprint: &CubeStagedAttentionRoutineBlueprint,
    ) {
    }

    /// Every cube staging its keys and values once for its planes, which read the stage, laid
    /// out as the blueprint's storage.
    fn bind<'a>(
        binder: &AttentionBinder<'a>,
        args: AttentionWorkspaceArgs<()>,
        blueprint: CubeStagedAttentionRoutineBlueprint,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let tensors = binder.tensors();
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
        let composed = CompositionBlueprint::for_attention_with(
            Scope::Cube,
            cubek_compose::AttentionMicrokernel::CubeStaged {
                microkernel: blueprint.microkernel,
                visibility: problem.visibility,
                compact: blueprint.compact_packed_queries,
            },
            blueprint.shared_memory.clone(),
            1,
            1,
        );
        let out_elem = problem.elements.out;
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
        // each sequence's entry of the lengths and of the query ends; each plane's windows are its
        // own.
        Ok(move || unsafe {
            cube_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                1,
                operands,
                ComptimeOptionArgs::None,
                OutputArgs::Tensor(binding.out),
                binding.logsumexp.map(Box::new).into(),
                ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [sum, staged, probabilities, out_elem],
            );
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_support::{
        featureless, manual_mma, offering, problems, qwen, reach, storing_fp8,
    };
    use crate::kernels::{AttentionRoutineProblem, QueryOrder};
    use cubecl::tile::launch::{CopyEngine, Decline};
    use cubek_microkernel::attention::AttentionRead;
    use cubek_microkernel::attention::cube::CubeStagedAttentionMicrokernelSettings;

    use cubek_microkernel::attention::plane::BLOCK_ROW_BYTES;
    use cubek_std::routine::Routine;
    use cubek_std::{Hardware, devices};

    use core::num::NonZeroUsize;
    use cubecl::features::MmaConfig;
    use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};
    use cubecl::ir::{ElemType, FloatKind, TargetProperties};
    use cubecl::tile::stage::Pipelining;
    use cubecl::tile::stage::RowChunks;
    use cubek_microkernel::attention::plane::{
        PlaneFragmentAttentionMicrokernelSettings, QueryHolder, ROW_STATE_HELD_BY_UNIT, ScoreHolder,
    };
    use cubek_microkernel::attention::{AttentionMicrokernel, CacheLines, D, G, Q, S};
    use cubek_microkernel::matmul::MatmulDim;
    use cubek_std::microkernel::{KernelEstimate, StageLayout};

    type Settings = CubeStagedAttentionRoutineSettings;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// Every setting prepares where the device offers a square instruction and a cube holds a plane
    /// for every head; one other than the default may ask for more than a cube holds, and says
    /// so.
    #[test]
    fn every_setting_prepares_where_planes_run() {
        for hw in [
            offering(devices::m2_pro(), 8),
            offering(devices::h100(), 16),
        ] {
            for (position, settings) in CubeStagedAttentionRoutine::settings(&hw).iter().enumerate()
            {
                for problem in problems() {
                    let prepared = CubeStagedAttentionRoutine::prepare(&hw, &problem, settings);
                    let declined = matches!(
                        prepared,
                        Err(Decline::SharedMemoryPastDevice { .. } | Decline::CubePastDevice { .. })
                    );
                    assert!(
                        prepared.is_ok() || (position > 0 && declined),
                        "{settings} on {hw:?}: {prepared:?}"
                    );
                }
            }
        }
    }

    /// `hw` offering the manual `mma`'s `f16` forms, 16 and 8 deep.
    fn offering_manual_mma(hw: Hardware) -> Hardware {
        devices::offering_mma(hw, [manual_mma(F16, 16), manual_mma(F16, 8)])
    }

    /// `hw` offering what an NVIDIA GPU does through cubecl's fragments: `16×16×16`, `32×8×16`
    /// and `8×32×16` for `f16`, and `16×16×8` for tf32 alone, each summed in `f32`.
    fn offering_nvidia(hw: Hardware) -> Hardware {
        let shape = |element, (m, n, k)| MmaConfig {
            a_type: element,
            b_type: element,
            cd_type: F32,
            m,
            n,
            k,
        };
        devices::offering_cmma(
            devices::without_matrix_instructions(hw),
            [
                shape(F16, (16, 16, 16)),
                shape(F16, (32, 8, 16)),
                shape(F16, (8, 32, 16)),
                shape(ElemType::Float(FloatKind::TF32), (16, 16, 8)),
            ],
        )
    }

    /// On an NVIDIA GPU, `f16` runs on the square `16×16×16` unless a setting asks otherwise.
    #[test]
    fn f16_runs_on_a_square_instruction_by_default() {
        let hw = offering_nvidia(devices::h100());
        let [_, _, f16, _] = problems();
        let (blueprint, _) = CubeStagedAttentionRoutine::prepare(&hw, &f16, &Settings::DEFAULT)
            .expect("f16 prepares on an NVIDIA GPU's shapes");
        let plane = blueprint.microkernel.plane();
        let [(_, m), (_, n), (_, k)] = plane.score().instruction().shape();
        assert_eq!((m, n, k), (16, 16, 16));
    }

    /// On an NVIDIA GPU, which offers `f32` no instruction of its own, `f32` is read as tf32 and
    /// runs on its `16×16×8`: the plane's score is `16` keys by the whole head dim, which the tile
    /// walks in steps of `8`, and the value contracts its `16` keys in steps of `8`.
    #[test]
    fn f32_runs_on_tf32_where_the_device_offers_nothing_exact() {
        let hw = offering_nvidia(devices::h100());
        let [_, _, _, f32] = problems();
        let (blueprint, _) = CubeStagedAttentionRoutine::prepare(&hw, &f32, &Settings::DEFAULT)
            .expect("f32 prepares on tf32's 16×16×8");
        let plane = blueprint.microkernel.plane();
        assert_eq!(
            plane.read(),
            AttentionRead::all(ElemType::Float(FloatKind::TF32))
        );
        assert_eq!(
            (
                plane.score().tile_extent(S),
                plane.score().tile_extent(D),
                plane.score().leaf_extent(MatmulDim::K)
            ),
            (16, 128, 8)
        );
        assert_eq!(
            (
                plane.value().tile_extent(S),
                plane.value().leaf_extent(MatmulDim::K)
            ),
            (16, 8)
        );
    }

    /// Read as tf32, `f32` operands are bound as words, which the units never hold in registers:
    /// a second stage in flight waits in a slot of its own.
    #[test]
    fn tf32_operands_wait_in_their_slots() {
        let hw = offering_nvidia(devices::h100());
        let [_, _, _, f32] = problems();
        let lead = Settings::DEFAULT;
        let double = Settings {
            microkernel: CubeStagedAttentionMicrokernelSettings {
                pipelining: Pipelining::DOUBLE,
                ..lead.microkernel
            },
            ..lead
        };
        let (blueprint, _) =
            CubeStagedAttentionRoutine::prepare(&hw, &f32, &double).expect("f32 prepares on tf32");
        assert_eq!(blueprint.microkernel.pipelining(), Pipelining::DOUBLE);
        assert!(!blueprint.microkernel.ring_shape().held);
    }

    /// A padded stage costs one chunk a row of its keys and values, and of the query staged beside
    /// them in the same layout, and a blocked one lays the same cells out at no cost: what the
    /// cube counts, so a layout that does not fit the device declines instead of overflowing.
    /// Padded blocks cost one chunk a row of a block whose row spans more than one: a stage block
    /// is a cache line wide along the keys' and values' dims, the query's an instruction's tile,
    /// whose row of eight `f16` is one chunk the tile DSL keeps in order.
    #[test]
    fn a_padded_stage_costs_a_chunk_a_row() {
        let hw = offering(devices::m2_pro(), 8);
        let [_, _, problem, _] = problems();
        let item = problem.work_item();
        let prepared = |layout| {
            let settings = Settings {
                microkernel: CubeStagedAttentionMicrokernelSettings {
                    layout,
                    ..Settings::DEFAULT.microkernel
                },
                ..Settings::DEFAULT
            };
            let (blueprint, _) = CubeStagedAttentionRoutine::prepare(&hw, &problem, &settings)
                .expect("the lead's box prepares on the M2 in every layout");
            blueprint
        };
        let bytes = |layout| {
            let blueprint = prepared(layout);
            blueprint
                .microkernel
                .shared_memory(&hw, &item, &blueprint.shared_memory)
        };
        let microkernel = prepared(StageLayout::Strided).microkernel;
        let stage = item.stage(microkernel.seq_kv(), microkernel.cache_order());
        let whole_rows: usize = stage
            .iter()
            .chain([&microkernel.staged_query(&item)])
            .map(|operand| operand.cells() / operand.space.extent(operand.innermost))
            .sum();
        let chunk = RowChunks::CHUNK_BYTES.max(hw.vector_ceiling(F16) * F16.size());
        let strided = bytes(StageLayout::Strided);
        assert_eq!(bytes(StageLayout::PaddedRows), strided + whole_rows * chunk);
        assert_eq!(bytes(StageLayout::Blocks), strided);
        let plane = microkernel.plane();
        assert_eq!(plane.out_edge() * F16.size(), RowChunks::CHUNK_BYTES);
        let block = plane.stage_tile();
        let padded_block_rows: usize = stage
            .iter()
            .map(|operand| {
                let (_, row) = *block
                    .iter()
                    .find(|(dimension, _)| *dimension == operand.innermost)
                    .expect("a stage block spans every dimension of the stage");
                let dim = operand.space.extent(operand.innermost);
                if operand.innermost != S {
                    assert_eq!(
                        row * F16.size(),
                        BLOCK_ROW_BYTES.min(dim * F16.size()),
                        "a block row spans a cache line, or its whole dim"
                    );
                }
                match row * F16.size() > RowChunks::CHUNK_BYTES {
                    true => operand.cells() / row,
                    false => 0,
                }
            })
            .sum();
        assert_eq!(
            bytes(StageLayout::PaddedBlocks),
            strided + padded_block_rows * chunk
        );
    }

    /// A device whose manual `mma` and fragment API are `16 × 16`, 16 or 32 deep, in `f16` and in
    /// `e4m3`, whose manual accumulator is laid as its `A`, and whose cubes hold 64 KiB of shared
    /// memory, as RDNA4's do.
    fn offering_square_mma() -> Hardware {
        let squares = [F16, E4M3].map(|element| {
            [16, 32].map(|k| MmaConfig {
                a_type: element,
                b_type: element,
                cd_type: F32,
                m: 16,
                n: 16,
                k,
            })
        });
        let squares = squares.as_flattened();
        let hw = devices::offering_cmma(devices::bare_h100(), squares.to_vec());
        let mut hw = devices::offering_mma(hw, squares.to_vec());
        devices::topology(&mut hw).max_shared_memory_size = 64 * 1024;
        let target = TargetProperties {
            mma: AmdMatrixCore::Wmma(AmdWmma::Rdna4).mma_properties(),
        };
        storing_fp8(Hardware::new(hw.properties, &target))
    }

    /// Planes holding their query in registers take its stage's bytes out of the cube's shared
    /// memory, so every head of a group of six shares each stage with four planes a head at a head
    /// dim of 256, where staging those planes' query does not fit.
    #[test]
    fn a_query_in_registers_leaves_the_shared_memory_to_the_keys() {
        let hw = offering_square_mma();
        let problem = AttentionRoutineProblem::dense((1, 24, 4), (2048, 4096), (256, 256), F16);
        let item = problem.work_item();
        let shared = |query, heads, planes| {
            let lead = Settings::DEFAULT;
            let settings = Settings {
                microkernel: CubeStagedAttentionMicrokernelSettings {
                    plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
                        .querying(query),
                    heads: NonZeroUsize::new(heads).unwrap(),
                    planes_along_queries: NonZeroUsize::new(planes).unwrap(),
                    // Strided, so the staged query costs its bytes and no padding.
                    layout: StageLayout::Strided,
                    ..lead.microkernel
                },
                ..lead
            };
            let (blueprint, _) = CubeStagedAttentionRoutine::prepare(&hw, &problem, &settings)?;
            Ok::<_, Decline>(blueprint.microkernel.shared_memory(
                &hw,
                &item,
                &blueprint.shared_memory,
            ))
        };
        let query = 16 * 256 * F16.size();
        assert_eq!(
            shared(QueryHolder::Stage, 1, 1).expect("one plane's query fits")
                - shared(QueryHolder::Registers, 1, 1).expect("a query in registers fits"),
            query
        );
        assert!(shared(QueryHolder::Registers, 6, 4).is_ok());
        assert!(matches!(
            shared(QueryHolder::Stage, 6, 4),
            Err(Decline::SharedMemoryPastDevice { .. })
        ));
    }

    /// A cube staging its query writes its box of it into shared memory once, beside the keys and
    /// values, and its planes read their rows of it back on every stage; planes holding it in
    /// registers move none of it through shared memory.
    #[test]
    fn a_staged_query_moves_through_shared_memory_on_every_stage() {
        let hw = offering_square_mma();
        let problem = AttentionRoutineProblem::dense((1, 24, 4), (2048, 4096), (256, 256), F16);
        let staging = |query| {
            let lead = Settings::DEFAULT;
            let settings = Settings {
                microkernel: CubeStagedAttentionMicrokernelSettings {
                    plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
                        .querying(query),
                    heads: NonZeroUsize::MIN,
                    planes_along_queries: NonZeroUsize::MIN,
                    ..lead.microkernel
                },
                ..lead
            };
            let (blueprint, grid) = CubeStagedAttentionRoutine::prepare(&hw, &problem, &settings)
                .expect("one plane's query fits");
            let mut estimate = KernelEstimate::from(&grid);
            CubeStagedAttentionRoutine::estimate(&problem, &blueprint, &grid, &mut estimate);
            let along_keys = blueprint.microkernel.layout().planes_along_keys as u64;
            (
                estimate.staging.expect("the cube sets its staging"),
                along_keys,
            )
        };
        let (staged, along_keys) = staging(QueryHolder::Stage);
        let (held, _) = staging(QueryHolder::Registers);
        let query = staged.reads[0].bytes;
        assert_eq!(staged.shared_writes - held.shared_writes, query);
        assert_eq!(
            staged.shared_reads - held.shared_reads,
            staged.stages * along_keys * query
        );
    }

    /// An `e4m3` cache beside an `f16` query kept in registers is multiplied on the FP8 instruction
    /// on both sides: the query is cast as it loads, the keys and values are staged as stored.
    #[test]
    fn a_query_in_registers_reads_an_fp8_cache_as_it_is_stored() {
        let hw = offering_square_mma();
        let mut problem = AttentionRoutineProblem::dense((1, 24, 4), (2048, 4096), (256, 256), F16);
        problem.elements.key = E4M3;
        problem.elements.value = E4M3;
        let lead = Settings::DEFAULT;
        let settings = Settings {
            microkernel: CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
                    .querying(QueryHolder::Registers),
                heads: NonZeroUsize::new(8).unwrap(),
                planes_along_queries: NonZeroUsize::new(4).unwrap(),
                ..lead.microkernel
            },
            ..lead
        };
        let (blueprint, _) = CubeStagedAttentionRoutine::prepare(&hw, &problem, &settings)
            .expect("the query in registers reads the cache");
        let served = blueprint.microkernel.served(&problem.work_item()).elements;
        assert_eq!([served.query, served.key, served.value], [F16, E4M3, E4M3]);
    }

    /// A query kept in registers is the `A` of a score in fragments: where the device gives no such
    /// score, as RDNA3's transposed accumulator, the setting is declined, not read some other way.
    #[test]
    fn a_query_in_registers_asks_for_a_score_in_fragments() {
        let hw = offering(devices::m2_pro(), 8);
        let [_, _, problem, _] = problems();
        let lead = Settings::DEFAULT;
        let in_registers = Settings {
            microkernel: CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
                    .querying(QueryHolder::Registers),
                ..lead.microkernel
            },
            ..lead
        };
        let declined = CubeStagedAttentionRoutine::prepare(&hw, &problem, &in_registers);

        let why = CubeStagedAttentionMicrokernel::decline(&in_registers.microkernel);
        assert_eq!(declined.err(), Some(Decline::Unserved { why }));
    }

    /// A swizzled stage is one a cmma fragment cannot read, which takes its tiles off a pointer
    /// and a stride: the tile pads its rows instead, so the setting prepares the padded stage
    /// rather than declining.
    #[test]
    fn a_swizzled_stage_is_padded_under_cmma() {
        let hw = offering(devices::m2_pro(), 8);
        let [_, _, problem, _] = problems();
        let storage = |layout| {
            let settings = Settings {
                microkernel: CubeStagedAttentionMicrokernelSettings {
                    layout,
                    ..Settings::DEFAULT.microkernel
                },
                ..Settings::DEFAULT
            };
            let (blueprint, _) = CubeStagedAttentionRoutine::prepare(&hw, &problem, &settings)
                .expect("the lead's box prepares on the M2");
            blueprint.shared_memory
        };
        assert_eq!(
            storage(StageLayout::SwizzledBlocks),
            storage(StageLayout::PaddedBlocks)
        );
    }

    /// A swizzled stage is listed only where the device offers the manual `mma`, the only
    /// transport that reads it swizzled: elsewhere it would lay the padded stage another setting
    /// already names, and a race would time that kernel twice.
    #[test]
    fn a_swizzled_stage_is_listed_only_beside_the_manual_mma() {
        let swizzled = |hw: &Hardware| {
            CubeStagedAttentionRoutine::settings(hw)
                .iter()
                .any(|settings| settings.microkernel.layout == StageLayout::SwizzledBlocks)
        };
        assert!(!swizzled(&offering(devices::m2_pro(), 8)));
        assert!(!swizzled(&offering(devices::h100(), 16)));
        assert!(swizzled(&devices::offering_mma(
            offering(devices::h100(), 16),
            [manual_mma(F16, 16)]
        )));
    }

    /// A query kept in registers is listed only where the device offers the manual `mma` it is the
    /// `A` of.
    #[test]
    fn a_query_in_registers_is_listed_only_beside_the_manual_mma() {
        let in_registers = |hw: &Hardware| {
            CubeStagedAttentionRoutine::settings(hw)
                .iter()
                .any(|settings| settings.microkernel.plane.query == QueryHolder::Registers)
        };
        assert!(!in_registers(&offering(devices::m2_pro(), 8)));
        assert!(in_registers(&offering_square_mma()));
    }

    /// A packed cache is bound as it is stored, so values staged along the keys decline it.
    #[test]
    fn values_along_the_keys_decline_a_packed_cache() {
        use crate::kernels::{AttentionCacheLayout, KeyFixup, KvBitWidths, PackedLayout};
        let hw = offering(devices::h100(), 16);
        let [_, _, problem, _] = problems();
        let packed = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Packed(PackedLayout {
                bits: KvBitWidths {
                    key_bits: 4,
                    value_bits: 4,
                },
                fixup: KeyFixup::RoundOnly,
            }),
            ..problem
        };
        let prepared = |value_lines| {
            let lead = Settings::DEFAULT;
            let settings = Settings {
                microkernel: CubeStagedAttentionMicrokernelSettings {
                    plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
                        .along(value_lines),
                    ..lead.microkernel
                },
                ..lead
            };
            CubeStagedAttentionRoutine::prepare(&hw, &packed, &settings)
        };
        assert!(prepared(CacheLines::AsStored).is_ok());
        assert_eq!(
            prepared(CacheLines::AlongKeys).err(),
            Some(STAGED_PACKED_TRANSPOSED)
        );
    }

    /// The tile fills the stages of keys and values by the copy engine where the device has one,
    /// and by the units where it has none.
    #[test]
    fn the_copy_engine_fills_the_stages_where_the_device_has_one() {
        let hw = offering_nvidia(devices::h100());
        let [_, _, problem, _] = problems();
        let prepared = |hw: &Hardware| {
            let settings = Settings {
                microkernel: CubeStagedAttentionMicrokernelSettings {
                    pipelining: Pipelining::DOUBLE,
                    ..Settings::DEFAULT.microkernel
                },
                ..Settings::DEFAULT
            };
            let (blueprint, _) = CubeStagedAttentionRoutine::prepare(hw, &problem, &settings)
                .expect("the lead prepares on two stages in flight");
            blueprint
        };
        assert_eq!(prepared(&hw).microkernel.engine(), CopyEngine::AsyncCopy);
        let mut no_engine = hw.clone();
        devices::features(&mut no_engine).copy_async = false;
        assert_eq!(prepared(&no_engine).microkernel.engine(), CopyEngine::Units);
    }

    /// A cube's box is its heads over its queries, a plane each, and its stage is that box against
    /// a stage of keys: the keys are staged once for every head the cube holds.
    #[test]
    fn a_cube_stages_its_keys_once_for_every_head() {
        let hw = offering(devices::m2_pro(), 8);
        let [_, problem, _, _] = problems();
        let (blueprint, grid) =
            CubeStagedAttentionRoutine::prepare(&hw, &problem, &Settings::DEFAULT)
                .expect("the default prepares on the M2");
        let (cube, stage) = (
            blueprint.partitioning.cube_space(),
            blueprint.partitioning.stage(),
        );
        let microkernel = blueprint.microkernel;
        let heads = microkernel.layout().heads;
        assert_eq!(heads, problem.group_count.min(4));
        assert_eq!(cube.extent(G), heads);
        assert_eq!(stage.extent(G), heads);
        assert_eq!(stage.extent(S), microkernel.plane().seq_kv());
        assert_eq!(grid.planes().count, heads);
    }

    /// Planes splitting the same rows' keys merge their softmax states row by row, so they read
    /// the score through their windows, where every unit holds every row's; one plane along the
    /// keys keeps it in its fragments.
    #[test]
    fn planes_splitting_the_keys_read_the_score_through_their_windows() {
        let hw = offering_manual_mma(offering(devices::h100(), 16));
        let holder = |settings: CubeStagedAttentionMicrokernelSettings| {
            let (blueprint, _) = CubeStagedAttentionRoutine::prepare(
                &hw,
                &problems()[2],
                &Settings {
                    microkernel: settings,
                    ..Settings::DEFAULT
                },
            )
            .expect("prepares where both cmma and the manual mma are offered");
            blueprint.microkernel.plane().score_holder()
        };
        let settings = CubeStagedAttentionRoutine::settings(&hw);
        let lead = settings[0].microkernel;
        assert_eq!(holder(lead), ScoreHolder::Fragments);
        for split in settings
            .iter()
            .filter(|settings| settings.microkernel.planes_along_keys.get() > 1)
        {
            assert_eq!(holder(split.microkernel), ScoreHolder::Window, "{split}");
        }
    }

    /// A packed cache's stages hold decoded values, so the lead keeps its score in fragments over
    /// it as it does over a float one.
    #[test]
    fn a_packed_cache_keeps_its_score_in_fragments() {
        use crate::kernels::{AttentionCacheLayout, KeyFixup, KvBitWidths, PackedLayout};
        let [_, _, float, _] = problems();
        let packed = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Packed(PackedLayout {
                bits: KvBitWidths {
                    key_bits: 4,
                    value_bits: 4,
                },
                fixup: KeyFixup::RoundOnly,
            }),
            ..float.clone()
        };
        assert_eq!(lead_over(&float).1, ScoreHolder::Fragments);
        assert_eq!(lead_over(&packed).1, ScoreHolder::Fragments);
    }

    /// `e4m3` keys and values read at `f16`, as where no instruction multiplies `e4m3`, are
    /// decoded by their stages as a packed cache is.
    #[test]
    fn a_widened_fp8_cache_keeps_its_score_in_fragments() {
        let [_, _, mut fp8, _] = problems();
        fp8.elements.key = E4M3;
        fp8.elements.value = E4M3;
        let widened = AttentionRead::all(F16);
        assert_eq!(lead_over(&fp8), (widened, ScoreHolder::Fragments));
    }

    /// The elements the lead reads `problem`'s cache in and where it holds its score, on a device
    /// storing `e4m3` and multiplying `f16` alone.
    fn lead_over(problem: &AttentionRoutineProblem) -> (AttentionRead, ScoreHolder) {
        let hw = storing_fp8(offering_manual_mma(offering(devices::h100(), 16)));
        let (blueprint, _) = CubeStagedAttentionRoutine::prepare(&hw, problem, &Settings::DEFAULT)
            .expect("the lead prepares where both cmma and the manual mma are offered");
        let plane = blueprint.microkernel.plane();
        (plane.read(), plane.score_holder())
    }

    /// A score kept in fragments leaves each unit its own rows' state, which no other plane's
    /// merges into: planes splitting the keys decline it where nothing else is offered.
    #[test]
    fn planes_splitting_the_keys_decline_a_score_kept_in_fragments() {
        let hw = offering_manual_mma(devices::offering_cmma(devices::bare_h100(), []));
        let split = CubeStagedAttentionMicrokernelSettings {
            heads: NonZeroUsize::new(1).unwrap(),
            planes_along_keys: NonZeroUsize::new(2).unwrap(),
            ..Settings::DEFAULT.microkernel
        };
        let prepared = CubeStagedAttentionRoutine::prepare(
            &hw,
            &problems()[2],
            &Settings {
                microkernel: split,
                ..Settings::DEFAULT
            },
        );
        assert_eq!(
            prepared.err(),
            Some(ROW_STATE_HELD_BY_UNIT),
            "planes splitting the keys decline a score kept in fragments"
        );
    }

    /// The default takes the boxes of queries in order, and every listed setting after it takes
    /// them last first, the lead holding its score the whole head dim deep among them: the lead
    /// is listed both ways, so a race still weighs the order.
    #[test]
    fn the_listed_settings_after_the_default_take_the_queries_last_first() {
        let settings = CubeStagedAttentionRoutine::settings(&offering(devices::m2_pro(), 8));
        let reversed = Settings {
            queries: QueryOrder::LastFirst,
            ..Settings::DEFAULT
        };

        assert_eq!(settings[0], Settings::DEFAULT);
        assert_eq!(settings[1], reversed);
        assert!(
            settings[1..]
                .iter()
                .all(|settings| settings.queries == QueryOrder::LastFirst)
        );
    }

    /// A setting taking the boxes of queries last first reverses its partitioning along the
    /// queries; one taking them in order does not.
    #[test]
    fn a_setting_taking_the_queries_last_first_reverses_them() {
        let hw = offering(devices::m2_pro(), 8);
        let [_, _, problem, _] = problems();
        let reverses_queries = |queries| {
            let settings = Settings {
                queries,
                ..Settings::DEFAULT
            };
            let (blueprint, _) = CubeStagedAttentionRoutine::prepare(&hw, &problem, &settings)
                .expect("the lead's box prepares on the M2 in either order");
            blueprint
                .partitioning
                .as_tile()
                .levels()
                .iter()
                .any(|level| level.is_reversed(Q))
        };

        assert!(!reverses_queries(QueryOrder::InOrder));
        assert!(reverses_queries(QueryOrder::LastFirst));
    }

    /// A prompt's step reaches 256 keys on a device whose shared memory holds it: the widest a
    /// prompt table needs to race.
    #[test]
    fn a_prompt_reaches_a_step_of_256_keys() {
        let hw = offering(devices::h100(), 16);
        let (steps, _) = reach::<_, _, CubeStagedAttentionRoutine>(&hw, &qwen(512, 512));
        assert!(steps.contains(&256), "cube steps {steps:?}");
    }

    /// The table reaches every other count of stages in flight, each changed alone from the lead,
    /// so a race can tell whether loads in flight pay on a device.
    #[test]
    fn the_cube_reaches_every_ring() {
        let settings = CubeStagedAttentionRoutine::settings(&offering(devices::m2_pro(), 8));
        let lead = Settings::DEFAULT.microkernel;
        for pipelining in [Pipelining::DOUBLE, Pipelining::TRIPLE] {
            let listed = CubeStagedAttentionMicrokernelSettings { pipelining, ..lead };
            assert!(
                settings.iter().any(|s| s.microkernel == listed),
                "{listed} is not listed"
            );
        }
    }

    /// The table reaches every other layout of a stage, each changed alone from the lead, so a
    /// race can tell whether a stage spread over the banks pays on a device.
    #[test]
    fn the_cube_reaches_every_layout() {
        let settings = CubeStagedAttentionRoutine::settings(&offering(devices::m2_pro(), 8));
        let lead = Settings::DEFAULT.microkernel;
        for layout in [
            StageLayout::PaddedRows,
            StageLayout::Blocks,
            StageLayout::PaddedBlocks,
        ] {
            let listed = CubeStagedAttentionMicrokernelSettings { layout, ..lead };
            assert!(
                settings.iter().any(|s| s.microkernel == listed),
                "{listed} is not listed"
            );
        }
    }

    /// Its planes run a matrix instruction on a plane width the device commits to: lacking every
    /// feature, the lead's microkernel serves nothing.
    #[test]
    fn declines_on_a_featureless_device() {
        let hw = featureless(devices::h100());
        let [_, _, problem, _] = problems();

        let declined = CubeStagedAttentionRoutine::prepare(&hw, &problem, &Settings::DEFAULT);

        let unserved = Decline::Unserved {
            why: CubeStagedAttentionMicrokernel::decline(&Settings::DEFAULT.microkernel),
        };
        assert_eq!(declined.err(), Some(unserved));
    }

    /// On a device storing `e4m3` without native FP8 MMA, a paged `e4m3` cache widens to the
    /// query's `bf16`/`f16`; on a device offering FP8 MMA, it stays on native `e4m3` MMA first.
    #[test]
    fn a_paged_fp8_cache_widens_without_fp8_mma_and_uses_native_fp8_with_it() {
        use crate::kernels::ATTENTION_WORD_ALIGNMENT_UNMET;
        use crate::kernels::test_support::{FP8_CACHES, offering_fp8};
        const BF16: ElemType = ElemType::Float(FloatKind::BF16);

        let no_fp8_mma = storing_fp8(devices::offering_cmma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [F16, BF16].map(|element| MmaConfig {
                a_type: element,
                b_type: element,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }),
        ));
        let with_fp8_mma = offering_fp8();

        for query in [F16, BF16] {
            for (key, value) in FP8_CACHES {
                let mut paged =
                    AttentionRoutineProblem::dense((1, 32, 8), (512, 4096), (64, 64), query);
                paged.elements.key = key;
                paged.elements.value = value;
                paged.cache = AttentionCacheLayout::Pages { page_size: 64 };

                let (widened, _) =
                    CubeStagedAttentionRoutine::prepare(&no_fp8_mma, &paged, &Settings::DEFAULT)
                        .expect("paged e4m3 widens to query element without FP8 MMA");
                let served = widened.microkernel.served(&paged.work_item()).elements;
                let expected_key = match key == E4M3 {
                    true => query,
                    false => key,
                };
                let expected_value = match value == E4M3 {
                    true => query,
                    false => value,
                };
                assert_eq!((served.key, served.value), (expected_key, expected_value));
                assert!(widened.widths.key >= 4 && widened.widths.value >= 4);

                let mut unaligned = paged.clone();
                unaligned.start_bytes.key = 2;
                let declined = CubeStagedAttentionRoutine::prepare(
                    &no_fp8_mma,
                    &unaligned,
                    &Settings::DEFAULT,
                );
                match key == E4M3 {
                    true => assert_eq!(declined.err(), Some(ATTENTION_WORD_ALIGNMENT_UNMET)),
                    false => assert!(declined.is_ok()),
                }
            }
        }

        let mut paged_f16_fp8 =
            AttentionRoutineProblem::dense((1, 32, 8), (512, 4096), (128, 128), F16);
        paged_f16_fp8.elements.key = E4M3;
        paged_f16_fp8.elements.value = E4M3;
        paged_f16_fp8.cache = AttentionCacheLayout::Pages { page_size: 64 };
        let native_settings = Settings {
            microkernel: CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 4),
                ..Settings::DEFAULT.microkernel
            },
            ..Settings::DEFAULT
        };
        let (native, _) =
            CubeStagedAttentionRoutine::prepare(&with_fp8_mma, &paged_f16_fp8, &native_settings)
                .expect("paged e4m3 prepares on native FP8 MMA");
        let served = native
            .microkernel
            .served(&paged_f16_fp8.work_item())
            .elements;
        assert_eq!((served.key, served.value), (E4M3, E4M3));
    }

    /// On an NVIDIA GPU without exact `f32` CMMA, a paged `f32` cache rounds to `tf32`.
    #[test]
    fn a_paged_f32_cache_runs_on_tf32_where_the_device_offers_nothing_exact() {
        let hw = offering_nvidia(devices::h100());
        let [_, _, _, f32] = problems();
        let paged = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Pages { page_size: 64 },
            ..f32
        };
        let (blueprint, _) = CubeStagedAttentionRoutine::prepare(&hw, &paged, &Settings::DEFAULT)
            .expect("paged f32 prepares on tf32");
        assert_eq!(
            blueprint.microkernel.plane().read(),
            AttentionRead::all(ElemType::Float(FloatKind::TF32))
        );
    }

    fn wide_head_512_problem(kv_elem: ElemType, seq_q: usize) -> AttentionRoutineProblem {
        use crate::kernels::{AttentionVisibility, QueryDimension, QueryLayout, QueryPlacement};
        const BF16: ElemType = ElemType::Float(FloatKind::BF16);

        let visibility = AttentionVisibility::new(seq_q > 1, None, QueryPlacement::Last);
        let dimension = QueryDimension::new(seq_q, visibility);
        let (group, q_count, read_vis) = dimension.read(8, seq_q, visibility);
        let mut problem = AttentionRoutineProblem {
            group_count: group,
            query_count: q_count,
            visibility: read_vis,
            queries: QueryLayout::Dense { dimension },
            cache: AttentionCacheLayout::Pages { page_size: 64 },
            ..AttentionRoutineProblem::dense((1, 16, 2), (seq_q, 4096), (512, 512), BF16)
        };
        problem.elements.key = kv_elem;
        problem.elements.value = kv_elem;
        problem
    }

    fn surviving_split_value_boxes(
        hw: &Hardware,
        listed: &[Settings],
        problem: &AttentionRoutineProblem,
        decode_only: bool,
    ) -> Vec<(Settings, CubeStagedAttentionRoutineBlueprint, Grid)> {
        listed
            .iter()
            .filter(|s| s.microkernel.planes_along_values.get() > 1)
            .filter(|s| !decode_only || s.microkernel.is_decode_held_query())
            .filter_map(|s| {
                CubeStagedAttentionRoutine::prepare(hw, problem, s)
                    .ok()
                    .map(|(bp, grid)| (*s, bp, grid))
            })
            .collect()
    }

    /// On 64 KiB shared-memory square-MMA hardware, `CubeStaged` lists `planes_along_values ∈
    /// {2, 4}` decode (`seq_q = 1`, `is_decode_held_query`) boxes that prepare within 64 KiB LDS
    /// at `head_dim = val_dim = 512` over `e4m3` and `bf16` KV caches.
    #[test]
    fn wide_head_512_decode_split_value_boxes_prepare_within_64k_lds() {
        use crate::kernels::test_support::manual_mma_64k_lds_with_bf16;
        const BF16: ElemType = ElemType::Float(FloatKind::BF16);

        let hw = manual_mma_64k_lds_with_bf16();
        let listed = CubeStagedAttentionRoutine::settings(&hw);
        for kv_elem in [E4M3, BF16] {
            let problem = wide_head_512_problem(kv_elem, 1);
            let surviving = surviving_split_value_boxes(&hw, &listed, &problem, true);
            assert!(
                surviving
                    .iter()
                    .any(|(s, _, _)| s.microkernel.planes_along_values.get() == 2),
                "missing pv=2 decode for kv={kv_elem:?}"
            );
            assert!(
                surviving
                    .iter()
                    .any(|(s, _, _)| s.microkernel.planes_along_values.get() == 4),
                "missing pv=4 decode for kv={kv_elem:?}"
            );
            for (s, _, grid) in &surviving {
                assert!(
                    grid.shared_memory <= 64 * 1024,
                    "{s} exceeded 64 KiB LDS: {}",
                    grid.shared_memory
                );
            }
        }
    }

    /// On 64 KiB shared-memory square-MMA hardware, `CubeStaged` lists `planes_along_values ∈
    /// {2, 4}` prefill (`seq_q ∈ {64, 512}`) boxes that prepare within 64 KiB LDS at
    /// `head_dim = val_dim = 512` over `e4m3` and `bf16` KV caches.
    #[test]
    fn wide_head_512_prefill_split_value_boxes_prepare_within_64k_lds() {
        use crate::kernels::test_support::manual_mma_64k_lds_with_bf16;
        const BF16: ElemType = ElemType::Float(FloatKind::BF16);

        let hw = manual_mma_64k_lds_with_bf16();
        let listed = CubeStagedAttentionRoutine::settings(&hw);
        for kv_elem in [E4M3, BF16] {
            for seq_q in [64usize, 512] {
                let problem = wide_head_512_problem(kv_elem, seq_q);
                let surviving = surviving_split_value_boxes(&hw, &listed, &problem, false);
                assert!(
                    surviving
                        .iter()
                        .any(|(s, _, _)| s.microkernel.planes_along_values.get() == 2),
                    "missing pv=2 prefill for kv={kv_elem:?} seq_q={seq_q}"
                );
                assert!(
                    surviving
                        .iter()
                        .any(|(s, _, _)| s.microkernel.planes_along_values.get() == 4),
                    "missing pv=4 prefill for kv={kv_elem:?} seq_q={seq_q}"
                );
                for (s, _, grid) in &surviving {
                    assert!(
                        grid.shared_memory <= 64 * 1024,
                        "{s} exceeded 64 KiB LDS: {}",
                        grid.shared_memory
                    );
                }
            }
        }
    }

    /// On 64 KiB shared-memory square-MMA hardware, every surviving `e4m3` `planes_along_values = 4`
    /// box at `head_dim = val_dim = 512` stays within `256` estimated registers across decode and
    /// prefill.
    #[test]
    fn wide_head_512_e4m3_four_value_planes_stay_within_256_registers() {
        use crate::kernels::test_support::manual_mma_64k_lds_with_bf16;

        let hw = manual_mma_64k_lds_with_bf16();
        let listed = CubeStagedAttentionRoutine::settings(&hw);
        for seq_q in [1usize, 64, 512] {
            let problem = wide_head_512_problem(E4M3, seq_q);
            let surviving = surviving_split_value_boxes(&hw, &listed, &problem, seq_q == 1);
            let pv4: Vec<_> = surviving
                .iter()
                .filter(|(s, _, _)| s.microkernel.planes_along_values.get() == 4)
                .collect();
            assert!(!pv4.is_empty(), "missing pv=4 for seq_q={seq_q}");
            for (s, bp, grid) in pv4 {
                let mut est = KernelEstimate::from(grid);
                CubeStagedAttentionRoutine::estimate(&problem, bp, grid, &mut est);
                let regs = est.work.expect("work").registers;
                assert!(
                    regs <= 256,
                    "{s} pv=4 exceeded 256 regs for seq_q={seq_q}: {regs}"
                );
            }
        }
    }

    /// On 64 KiB shared-memory square-MMA hardware at `head_dim = val_dim = 512` (`bf16` Q,
    /// `e4m3` paged KV), `CubeStaged` prefill (`seq_q = 64`, `planes_along_values = 4`) prepares
    /// within 64 KiB LDS and expands cleanly into CubeCL IR for both `SwizzledBlocks` and
    /// `AlongKeys` / `PaddedRows`.
    #[test]
    fn wide_head_512_prefill_expands_in_64k_lds() {
        use crate::kernels::binder::AttentionQueryArg;
        use crate::kernels::test_support::{expansion_scope, manual_mma_64k_lds_with_bf16};
        use crate::kernels::{
            AttentionBinder, AttentionCache, AttentionQueries, AttentionScoring, AttentionTensors,
            AttentionVisibility, KvSource, QueryPlacement,
        };
        use cubecl::ir::UIntKind;
        use cubecl::prelude::{
            ComptimeOption, ComptimeOptionArgs, ComptimeOptionExpand, Const, DynamicScalar,
            GenericSlot, LaunchArg,
        };
        use cubecl::std::tensor::TensorHandle;
        use cubecl::tile::Partitioning;
        use cubecl::tile::launch::{Buffered, Destination, OutputArgs, StoredTileOperand};
        use cubek_compose::{
            CompositionBlueprint, KernelOperands, KernelOperandsLaunch, RawTensorLaunch,
            cube_composition_kernel,
        };
        use cubek_std::scope::Scope;
        use cubek_std::tensor::PlainTensor;

        const BF16: ElemType = ElemType::Float(FloatKind::BF16);
        const U32: ElemType = ElemType::UInt(UIntKind::U32);

        let hw = manual_mma_64k_lds_with_bf16();
        let (batch, heads, kv_heads, head_dim, val_dim) = (1, 16, 2, 512, 512);
        let (page_size, pages_per_seq) = (64, 4);
        let client = cubecl::test_device().client();
        let zeros = |shape: &[usize], elem: ElemType| {
            PlainTensor::from_handle(TensorHandle::zeros(&client, shape.to_vec(), elem))
        };
        let keys = zeros(&[pages_per_seq, kv_heads, page_size, head_dim], E4M3);
        let values = zeros(&[pages_per_seq, kv_heads, page_size, val_dim], E4M3);
        let page_table = zeros(&[batch, pages_per_seq], U32);
        let kv = KvSource::new(AttentionCache::float(keys, values)).paged(page_table);
        let lengths = zeros(&[batch], U32);
        let prefill_queries = AttentionQueries::Dense {
            query: zeros(&[batch, heads, 64, head_dim], BF16),
            lengths,
        };
        let prefill_out = zeros(&[batch, 64, heads, val_dim], BF16);
        let prefill_tensors = AttentionTensors::attention(
            &client,
            prefill_queries,
            kv,
            AttentionScoring::standard(AttentionVisibility::new(true, None, QueryPlacement::Last)),
            prefill_out,
        )
        .expect("prefill tensors");
        let prefill_problem = prefill_tensors.problem();
        let prefill_binder = AttentionBinder::new(&prefill_tensors);
        let listed_cube = CubeStagedAttentionRoutine::settings(&hw);

        for (seq_kv, value_lines, layout, pipelining) in [
            (
                2usize,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
                Pipelining::SINGLE,
            ),
            (
                1,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
                Pipelining::DOUBLE,
            ),
        ] {
            let setting = listed_cube
                .iter()
                .copied()
                .find(|s| {
                    s.microkernel.planes_along_values.get() == 4
                        && s.microkernel.heads.get() == 4
                        && s.microkernel.planes_along_queries.get() == 2
                        && s.microkernel.plane.seq_kv.get() == seq_kv
                        && s.microkernel.plane.value_lines == value_lines
                        && s.microkernel.layout == layout
                        && s.microkernel.pipelining == pipelining
                })
                .unwrap_or_else(|| {
                    panic!("missing prefill setting seq_kv={seq_kv} {value_lines:?} {layout:?}")
                });
            let (bp, grid) = CubeStagedAttentionRoutine::prepare(&hw, prefill_problem, &setting)
                .unwrap_or_else(|e| panic!("prepare prefill seq_kv={seq_kv}: {e:?}"));
            assert!(grid.shared_memory <= 64 * 1024);
            let mut bind_grid = grid.clone();
            bind_grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
            bind_grid.shared_memory = 0;
            let binding = prefill_binder
                .bind(&bp, &bind_grid, &AttentionQueryArg::AsStored)
                .expect("prefill binds");
            let (key_a, val_a) = binding.cache.into_tiles().expect("float cache");
            let [sum, _, staged, prob] = bp
                .microkernel
                .served(&prefill_problem.work_item())
                .served_kernel_elements();
            let out_elem = prefill_problem.elements.out;
            let composed = CompositionBlueprint::for_attention_with(
                Scope::Cube,
                cubek_compose::AttentionMicrokernel::CubeStaged {
                    microkernel: bp.microkernel,
                    visibility: prefill_problem.visibility,
                    compact: bp.compact_packed_queries,
                },
                bp.shared_memory.clone(),
                1,
                1,
            );
            let operands_arg = KernelOperandsLaunch::attention(
                binding.query,
                key_a,
                val_a,
                None,
                binding.tables.mask,
                binding.tables.distance_bias,
                RawTensorLaunch::u32(binding.lengths),
                None,
                &[binding.query_count, 1, prefill_problem.key_count as u32],
                binding.scale,
            );
            let (mut launcher, mut builder) = expansion_scope(&hw, grid.launch.cube_dim);
            type Es = DynamicScalar<GenericSlot<1>>;
            type Ev = DynamicScalar<GenericSlot<2>>;
            type Eo = DynamicScalar<GenericSlot<3>>;
            builder.scope.register_type::<Es>(staged);
            builder.scope.register_type::<Ev>(prob);
            builder.scope.register_type::<Eo>(out_elem);
            let operands_c = KernelOperands::register(operands_arg, &mut launcher);
            let unbound_c = <ComptimeOption<
                <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
            > as LaunchArg>::register(
                ComptimeOptionArgs::None, &mut launcher
            );
            let o_c = <Buffered as Destination>::Arg::<Eo>::register(
                OutputArgs::Tensor(binding.out),
                &mut launcher,
            );
            let part_c = Partitioning::register(binding.launcher.partitioning_arg(), &mut launcher);
            let operands_e = KernelOperands::expand(&operands_c, &mut builder);
            let unbound_e = <ComptimeOption<
                <StoredTileOperand as cubecl::tile::launch::TileOperand>::Arg,
            > as LaunchArg>::expand(&unbound_c, &mut builder);
            let mut o_e = <Buffered as Destination>::Arg::<Eo>::expand(&o_c, &mut builder);
            let part_e = Partitioning::expand(&part_c, &mut builder);
            let mut raw_out_e = ComptimeOptionExpand::None;
            cube_composition_kernel::expand::<f32, Es, Ev, Eo, Const<1>, Buffered, StoredTileOperand>(
                &builder.scope,
                1,
                &operands_e,
                &unbound_e,
                &mut o_e,
                ComptimeOptionExpand::None,
                &mut raw_out_e,
                part_e,
                composed,
                [sum, staged, prob, out_elem],
            );
        }
    }
}
