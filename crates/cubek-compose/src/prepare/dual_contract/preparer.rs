//! Pure launch preparer ([`DualContractPreparer`]) for unit, cube, and hypercube forward
//! streaming dual-contraction stages.

use core::num::NonZeroUsize;

use cubecl::ir::ElemType;
use cubecl::tile::launch::{
    CopyEngine, Decline, MaskedExtent, MoveFill, VectorRequirement, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::UnitCube;
use cubecl::tile::{Space, StageStorage};
use cubek_microkernel::dual_contract::cube::{
    CubeStagedDualContractMicrokernel, CubeStagedDualContractMicrokernelSettings,
    CubeUnstagedDualContractMicrokernel, CubeUnstagedDualContractMicrokernelSettings,
};
use cubek_microkernel::dual_contract::hypercube::{
    HypercubeStagedDualContractMicrokernel, HypercubeStagedDualContractMicrokernelSettings,
    HypercubeUnstagedDualContractMicrokernel, HypercubeUnstagedDualContractMicrokernelSettings,
};
use cubek_microkernel::dual_contract::unit::{
    UnitDualContractMicrokernel, UnitDualContractMicrokernelSettings,
};
use cubek_microkernel::dual_contract::{
    CacheLines, CacheOrder, DualContractMicrokernel, DualContractOperand, DualContractOperands,
    DualContractStagingCount, DualContractWorkItem, Q, S,
};
use cubek_microkernel::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use super::packed_grid::PackedQueryGrid;
use super::partitioning::DualContractPartitioning;
use super::specs::{
    DUAL_CONTRACT_ONE_CUBE, DUAL_CONTRACT_PACKED_QUERIES_UNREAD,
    DUAL_CONTRACT_STAGED_PACKED_TRANSPOSED, DUAL_CONTRACT_STREAM_SCORE_RUNS,
    DUAL_CONTRACT_STREAM_UNSIZED, DUAL_CONTRACT_WORD_ALIGNMENT_UNMET,
    DUAL_CONTRACT_WORKSPACE_ABSENT, DUAL_CONTRACT_WORKSPACE_PAST_DEVICE,
    DUAL_CONTRACT_WORKSPACE_SHORT, DualContractSpecs,
};
use crate::launch::bind_meta::{DualContractBindMeta, DualContractOperandBinding, StageBindMeta};
use crate::planning::{
    ContractMicrokernel, CubeDualContractKind, CubeDualContractNode, HypercubeDualContractKind,
    HypercubeDualContractNode, MicrokernelNode, StagePlan, UnitDualContractNode,
};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::prepare::workspace::{WorkspaceLayout, WorkspacePolicy};
use crate::settings::{
    CubeCompositionSettings, CubeDualContractSettings, DualContractRowOrder,
    HypercubeCompositionSettings, HypercubeDualContractSettings, UnitCompositionSettings,
    UnitDualContractSettings,
};

const PARTIALS_ALIGNMENT_BYTES: u64 = 256;
const SLOT_WIDTH_SCALARS: usize = 4;
const DEFAULT_UNIT_PLANES_COUNT: NonZeroUsize = NonZeroUsize::MIN.saturating_add(1);
const DEFAULT_STAGED_SPLITS_COUNT: NonZeroUsize = NonZeroUsize::MIN.saturating_add(7);
const DEFAULT_UNSTAGED_SPLITS_COUNT: NonZeroUsize = NonZeroUsize::MIN.saturating_add(31);

/// Pure launch preparer for forward streaming dual-contraction stages across unit, cube, and
/// hypercube scopes.
pub struct DualContractPreparer;

impl DualContractPreparer {
    /// Lists baseline unit-scope settings for a forward dual-contraction stage on `hw`.
    pub fn unit_settings(hw: &Hardware) -> Vec<UnitCompositionSettings> {
        let full_planes = NonZeroUsize::MIN.saturating_add(hw.full_cube_planes().saturating_sub(1));
        UnitDualContractMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| UnitCompositionSettings {
                dual_contract: Some(UnitDualContractSettings {
                    microkernel,
                    plane_count: DEFAULT_UNIT_PLANES_COUNT,
                }),
                ..UnitCompositionSettings::DEFAULT
            })
            .chain([UnitCompositionSettings {
                dual_contract: Some(UnitDualContractSettings {
                    microkernel: UnitDualContractMicrokernelSettings::DEFAULT,
                    plane_count: full_planes,
                }),
                ..UnitCompositionSettings::DEFAULT
            }])
            .collect()
    }

    /// Lists baseline cube-scope settings for a forward dual-contraction stage on `hw`.
    pub fn cube_settings(hw: &Hardware) -> Vec<CubeCompositionSettings> {
        let wrap = |dual_contract| CubeCompositionSettings {
            dual_contract: Some(dual_contract),
            ..CubeCompositionSettings::DEFAULT
        };
        let lead = core::iter::once(CubeDualContractSettings::Staged {
            microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
            row_order: DualContractRowOrder::InOrder,
        });
        let staged = CubeStagedDualContractMicrokernelSettings::DEFAULT
            .listed(hw)
            .into_iter()
            .map(|microkernel| CubeDualContractSettings::Staged {
                microkernel,
                row_order: DualContractRowOrder::LastFirst,
            });
        let unstaged = CubeUnstagedDualContractMicrokernelSettings::DEFAULT
            .listed()
            .into_iter()
            .map(|microkernel| CubeDualContractSettings::Unstaged {
                microkernel,
                row_order: DualContractRowOrder::InOrder,
            });
        lead.chain(staged).chain(unstaged).map(wrap).collect()
    }

    /// Lists baseline hypercube-scope settings for a forward dual-contraction stage on `hw`.
    pub fn hypercube_settings(hw: &Hardware) -> Vec<HypercubeCompositionSettings> {
        let has_merge = HypercubeOnlineSoftmaxMergeMicrokernel::runs_on(hw).is_ok();
        let last_arrival = has_merge.then_some([
            HypercubeDualContractSettings::LastArrivalUnstaged {
                microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: DEFAULT_UNSTAGED_SPLITS_COUNT,
            },
            HypercubeDualContractSettings::LastArrivalStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: DEFAULT_STAGED_SPLITS_COUNT,
            },
        ]);
        let stream = (has_merge && hw.workers().is_some()).then_some(
            HypercubeDualContractSettings::StreamStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_per_worker_count: NonZeroUsize::MIN,
            },
        );
        let partial = [
            HypercubeDualContractSettings::PartialUnstaged {
                microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: DEFAULT_UNSTAGED_SPLITS_COUNT,
            },
            HypercubeDualContractSettings::PartialStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: DEFAULT_STAGED_SPLITS_COUNT,
            },
        ];
        last_arrival
            .into_iter()
            .flatten()
            .chain(stream)
            .chain(partial)
            .map(|dual_contract| HypercubeCompositionSettings {
                dual_contract: Some(dual_contract),
                ..HypercubeCompositionSettings::DEFAULT
            })
            .collect()
    }

    /// Prepares a unit-scope forward dual-contraction stage on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when extents or elements are unsupported, the cache is codebook-packed,
    /// rows are ragged `RunDelimited`, or the microkernel or launch grid declines on `hw`.
    pub fn prepare_unit(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractSpecs,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let UnitDualContractSettings {
            microkernel: mk_settings,
            plane_count,
        } = settings.dual_contract.unwrap_or(UnitDualContractSettings {
            microkernel: UnitDualContractMicrokernelSettings::DEFAULT,
            plane_count: DEFAULT_UNIT_PLANES_COUNT,
        });
        specs.admit_float_dense(hw)?;
        let item = specs.work_item();
        let microkernel = UnitDualContractMicrokernel::best(hw, &item, &mk_settings)?;
        let planes = plane_count.get();
        let plane_width = StageExtractor::clamped_plane_width(hw, planes);
        let partitioning = DualContractPartitioning::over_units(
            specs.space(),
            microkernel.tiling(),
            UnitCube {
                plane_unit_count: plane_width as usize,
                plane_count: planes,
            },
        );
        let resources = CubeResources {
            plane_width,
            shared_memory: 0,
        };
        let grid =
            StageExtractor::grid_for_contract(hw, &partitioning.partitioning, resources, contract)?;
        let (widths, bindings, served) =
            settle_widths(hw, specs, &microkernel, &partitioning, None);
        let sum = item.sum;
        let meta = single_launch_meta(
            widths,
            bindings,
            served,
            [sum, sum, sum, specs.elements.out],
            microkernel.cache_order(),
            false,
            microkernel.seq_q(),
        );
        let node = MicrokernelNode::Contract(ContractMicrokernel::UnitDual(Box::new(
            UnitDualContractNode {
                microkernel,
                visibility: specs.visibility,
            },
        )));
        let cube_space = partitioning.cube_space.clone();
        let leaf = partitioning.partitioning.leaf();
        finalize_dual_contract(
            hw,
            stage,
            specs,
            Scope::Unit,
            partitioning,
            grid,
            resources,
            1,
            None,
            StageStorage::STRIDED,
            meta,
            node,
            contract,
            include_estimate,
            |grid, estimate| {
                estimate.staging = Some(unit_staging_estimate(&item, &cube_space, &leaf));
                microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
            },
        )
    }

    /// Prepares a cube-scope forward dual-contraction stage (staged or unstaged) on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when settings mismatch, operands or cache formats are unsupported, or
    /// the microkernel, word bindings, or launch grid decline on `hw`.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractSpecs,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let dual_settings = settings
            .dual_contract
            .unwrap_or(CubeDualContractSettings::Staged {
                microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
                row_order: DualContractRowOrder::InOrder,
            });
        match dual_settings {
            CubeDualContractSettings::Staged {
                microkernel,
                row_order,
            } => prepare_cube_staged(
                hw,
                stage,
                specs,
                &microkernel,
                row_order,
                contract,
                include_estimate,
            ),
            CubeDualContractSettings::Unstaged {
                microkernel,
                row_order,
            } => prepare_cube_unstaged(
                hw,
                stage,
                specs,
                &microkernel,
                row_order,
                contract,
                include_estimate,
            ),
        }
    }

    /// Prepares a hypercube-scope forward dual-contraction stage (partial, last-arrival, or
    /// stream) on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when cubes cannot meet, workspace is absent/short or past device
    /// allocation limits, or the microkernel or grid declines on `hw`.
    #[allow(
        clippy::too_many_arguments,
        reason = "hypercube dual-contract preparation requires hardware, stage, specs, settings, workspace, contract, and estimate flag"
    )]
    pub fn prepare_hypercube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractSpecs,
        settings: &HypercubeCompositionSettings,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let dual_settings =
            settings
                .dual_contract
                .unwrap_or(HypercubeDualContractSettings::LastArrivalUnstaged {
                    microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                    cubes_along_steps_count: DEFAULT_UNSTAGED_SPLITS_COUNT,
                });
        match dual_settings {
            HypercubeDualContractSettings::LastArrivalUnstaged {
                microkernel,
                cubes_along_steps_count,
            } => prepare_hypercube_unstaged(
                hw,
                stage,
                specs,
                &microkernel,
                cubes_along_steps_count,
                true,
                workspace,
                contract,
                include_estimate,
            ),
            HypercubeDualContractSettings::PartialUnstaged {
                microkernel,
                cubes_along_steps_count,
            } => prepare_hypercube_unstaged(
                hw,
                stage,
                specs,
                &microkernel,
                cubes_along_steps_count,
                false,
                workspace,
                contract,
                include_estimate,
            ),
            HypercubeDualContractSettings::PartialStaged {
                microkernel,
                cubes_along_steps_count,
            } => prepare_hypercube_staged_split(
                hw,
                stage,
                specs,
                &microkernel,
                cubes_along_steps_count,
                false,
                workspace,
                contract,
                include_estimate,
            ),
            HypercubeDualContractSettings::LastArrivalStaged {
                microkernel,
                cubes_along_steps_count,
            } => prepare_hypercube_staged_split(
                hw,
                stage,
                specs,
                &microkernel,
                cubes_along_steps_count,
                true,
                workspace,
                contract,
                include_estimate,
            ),
            HypercubeDualContractSettings::StreamStaged {
                microkernel,
                cubes_per_worker_count,
            } => prepare_hypercube_stream_staged(
                hw,
                stage,
                specs,
                &microkernel,
                cubes_per_worker_count,
                workspace,
                contract,
                include_estimate,
            ),
        }
    }
}

fn unit_staging_estimate(
    item: &DualContractWorkItem,
    cube_space: &Space,
    leaf: &Space,
) -> cubek_std::microkernel::CubeStaging {
    let steps = cube_space.extent(S).div_ceil(leaf.extent(S)) as u64;
    let row_readers = (cube_space.extent(Q) / leaf.extent(Q)) as u64;
    DualContractStagingCount {
        seq_kv: leaf.extent(S),
        ring: DualContractStagingCount::UNPIPELINED,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
        runs: DualContractOperands {
            lhs: item.head_dim,
            rhs0: leaf.extent(S),
            rhs1: item.val_dim,
            out: item.val_dim,
        },
        readers: DualContractOperands {
            lhs: steps,
            rhs0: row_readers,
            rhs1: row_readers,
            out: 1,
        },
    }
    .staging(item, cube_space)
}

#[allow(clippy::too_many_arguments, reason = "internal cube-staged helper")]
fn prepare_cube_staged(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &DualContractSpecs,
    mk_settings: &CubeStagedDualContractMicrokernelSettings,
    row_order: DualContractRowOrder,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    specs.admit_base(hw)?;
    let packed_cache = specs.admit_staged_cache()?;
    let item = specs.work_item();
    let microkernel = CubeStagedDualContractMicrokernel::best(hw, &item, mk_settings)?;
    if packed_cache && microkernel.cache_order() != CacheOrder::AS_STORED {
        return Err(DUAL_CONTRACT_STAGED_PACKED_TRANSPOSED);
    }
    let (partitioning, compact_count) =
        PackedQueryGrid::from_specs(hw, specs, microkernel.seq_q(), microkernel.layout().heads)
            .into_cube_partitioning(specs, microkernel.tiling(), None, row_order);
    let storage = microkernel.stage_storage(&partitioning.stage);
    let shared_memory = microkernel.shared_memory(hw, &item, &storage);
    let [sum, _, staged, probabilities] = microkernel.served(&item).served_kernel_elements();
    let compact = compact_count.is_some();
    finish_cube_launch(
        hw,
        stage,
        specs,
        &item,
        &microkernel,
        partitioning,
        compact_count,
        shared_memory,
        storage,
        [sum, staged, probabilities, specs.elements.out],
        microkernel.seq_q(),
        true,
        cube_dual_node(
            CubeDualContractKind::Staged(Box::new(microkernel)),
            specs.visibility,
            compact,
        ),
        contract,
        include_estimate,
    )
}

#[allow(clippy::too_many_arguments, reason = "internal cube-unstaged helper")]
fn prepare_cube_unstaged(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &DualContractSpecs,
    mk_settings: &CubeUnstagedDualContractMicrokernelSettings,
    row_order: DualContractRowOrder,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    specs.admit_base(hw)?;
    specs.admit_float_cache()?;
    let item = specs.work_item();
    let microkernel = CubeUnstagedDualContractMicrokernel::best(hw, &item, mk_settings)?;
    let (partitioning, compact_count) =
        PackedQueryGrid::from_specs(hw, specs, microkernel.seq_q(), microkernel.layout().heads)
            .into_cube_partitioning(
                specs,
                microkernel.tiling(),
                microkernel.page_steps(),
                row_order,
            );
    let shared_memory = microkernel.shared_memory(&item);
    let [sum, eq, ek, _ev, eo] = item.operand_elements();
    let compact = compact_count.is_some();
    finish_cube_launch(
        hw,
        stage,
        specs,
        &item,
        &microkernel,
        partitioning,
        compact_count,
        shared_memory,
        StageStorage::STRIDED,
        [sum, eq, ek, eo],
        microkernel.seq_q(),
        false,
        cube_dual_node(
            CubeDualContractKind::Unstaged { microkernel },
            specs.visibility,
            compact,
        ),
        contract,
        include_estimate,
    )
}

#[allow(clippy::too_many_arguments, reason = "shared cube-scope finalization")]
fn finish_cube_launch<M: DualContractMicrokernel>(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &DualContractSpecs,
    item: &DualContractWorkItem,
    microkernel: &M,
    partitioning: DualContractPartitioning,
    compact_count: Option<cubecl::prelude::CubeCount>,
    shared_memory: usize,
    storage: StageStorage,
    kernel_elements: [ElemType; 4],
    seq_q: usize,
    is_staged: bool,
    node: MicrokernelNode,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    let resources = CubeResources {
        plane_width: hw.plane_dim()?,
        shared_memory,
    };
    let grid_resources = CubeResources {
        shared_memory: shared_memory
            .saturating_add(contract.map_or(0, |c| c.extra_shared_memory_bytes)),
        ..resources
    };
    let compact = compact_count.is_some();
    let cube_count = compact_count.unwrap_or_else(|| partitioning.partitioning.cube_count());
    let grid = Grid::with_cube_count(hw, &partitioning.partitioning, grid_resources, cube_count)?;
    let (widths, bindings, served) = settle_widths(hw, specs, microkernel, &partitioning, None);
    if is_staged {
        admit_word_bindings(widths, bindings)?;
    }
    let meta = single_launch_meta(
        widths,
        bindings,
        served,
        kernel_elements,
        microkernel.cache_order(),
        compact,
        seq_q,
    );
    let lane_count = match is_staged {
        true => 1,
        false => widths.lhs,
    };
    let cube_space = partitioning.cube_space.clone();
    finalize_dual_contract(
        hw,
        stage,
        specs,
        Scope::Cube,
        partitioning,
        grid,
        resources,
        lane_count,
        None,
        storage,
        meta,
        node,
        contract,
        include_estimate,
        |grid, estimate| microkernel.estimate(item, &cube_space, grid.planes(), estimate),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal hypercube-unstaged helper"
)]
fn prepare_hypercube_unstaged(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &DualContractSpecs,
    mk_settings: &HypercubeUnstagedDualContractMicrokernelSettings,
    cubes_along_steps: NonZeroUsize,
    last_arrival: bool,
    workspace: WorkspacePolicy,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    specs.admit_base(hw)?;
    let ragged = specs.is_ragged_queries();
    if ragged && (!last_arrival || (specs.batch_count > 1 && specs.query_count > 1)) {
        return Err(DUAL_CONTRACT_PACKED_QUERIES_UNREAD);
    }
    admit_split_hypercube(hw, cubes_along_steps, last_arrival)?;
    let item = specs.work_item();
    let microkernel = HypercubeUnstagedDualContractMicrokernel::best(hw, &item, mk_settings)?;
    let partitioning = DualContractPartitioning::split_steps(
        specs.space(),
        microkernel.cube().tiling(),
        microkernel.cube().page_steps(),
        cubes_along_steps,
        DualContractRowOrder::InOrder,
        ragged,
    );
    let resources = CubeResources {
        plane_width: hw.plane_dim()?,
        shared_memory: microkernel.shared_memory(&item)
            + usize::from(last_arrival) * size_of::<u32>(),
    };
    let grid =
        StageExtractor::grid_for_contract(hw, &partitioning.partitioning, resources, contract)?;
    let (widths, bindings, served) = settle_widths(hw, specs, &microkernel, &partitioning, None);

    let split_count = partitioning.cubes_along_steps_count.get();
    let box_row_count = microkernel.cube().seq_q();
    let (ws_layout, partial_starts_bytes, arrivals_bytes) = admit_hypercube_workspace(
        hw,
        specs,
        split_count,
        box_row_count,
        last_arrival,
        workspace,
    )?;

    let packed = specs.is_packed_cache();
    let kernel_elements = unstaged_kernel_elements(&item, packed);
    let plane_queries = NonZeroUsize::MIN
        .saturating_add(usize::from(last_arrival) * box_row_count.saturating_sub(1));
    let merge = microkernel.cubes_merge(&item, partitioning.cubes_along_steps_count, plane_queries);
    let kind = match last_arrival {
        true => HypercubeDualContractKind::LastArrivalUnstaged {
            microkernel,
            merge,
            packed,
        },
        false => HypercubeDualContractKind::PartialUnstaged {
            microkernel,
            cube_count: merge.plane().splits(),
            packed,
        },
    };
    let meta = hypercube_meta(
        widths,
        bindings,
        served,
        kernel_elements,
        microkernel.cache_order(),
        box_row_count,
        split_count,
        widths.lhs,
        last_arrival,
        partial_starts_bytes,
        arrivals_bytes,
    );
    let cube_space = partitioning.cube_space.clone();
    finalize_dual_contract(
        hw,
        stage,
        specs,
        Scope::Hypercube,
        partitioning,
        grid,
        resources,
        widths.lhs,
        Some(ws_layout),
        StageStorage::STRIDED,
        meta,
        hypercube_dual_node(kind, specs.visibility),
        contract,
        include_estimate,
        |grid, estimate| {
            microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
            append_last_arrival_read(last_arrival, &item, &cube_space, estimate);
        },
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal hypercube-staged-split helper"
)]
fn prepare_hypercube_staged_split(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &DualContractSpecs,
    mk_settings: &HypercubeStagedDualContractMicrokernelSettings,
    cubes_along_steps: NonZeroUsize,
    last_arrival: bool,
    workspace: WorkspacePolicy,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    let ragged = specs.is_ragged_queries();
    if ragged && !last_arrival {
        return Err(DUAL_CONTRACT_PACKED_QUERIES_UNREAD);
    }
    specs.admit_base(hw)?;
    specs.admit_float_cache()?;
    admit_split_hypercube(hw, cubes_along_steps, last_arrival)?;
    let item = specs.work_item();
    let microkernel = HypercubeStagedDualContractMicrokernel::best(hw, &item, mk_settings)?;
    let partitioning = DualContractPartitioning::split_steps(
        specs.space(),
        microkernel.cube().tiling(),
        None,
        cubes_along_steps,
        DualContractRowOrder::InOrder,
        ragged,
    );
    let split_count = partitioning.cubes_along_steps_count.get();
    let (storage, resources, grid, ws_layout, meta) = settle_hypercube_staged(
        hw,
        specs,
        &item,
        &microkernel,
        &partitioning,
        split_count,
        last_arrival,
        workspace,
        contract,
    )?;
    let kind = match last_arrival {
        true => HypercubeDualContractKind::LastArrivalStaged {
            microkernel,
            cube_count: split_count,
        },
        false => HypercubeDualContractKind::PartialStaged {
            microkernel,
            cube_count: split_count,
        },
    };
    let cube_space = partitioning.cube_space.clone();
    finalize_dual_contract(
        hw,
        stage,
        specs,
        Scope::Hypercube,
        partitioning,
        grid,
        resources,
        1,
        Some(ws_layout),
        storage,
        meta,
        hypercube_dual_node(kind, specs.visibility),
        contract,
        include_estimate,
        |grid, estimate| {
            microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
            append_last_arrival_read(last_arrival, &item, &cube_space, estimate);
        },
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal hypercube-stream-staged helper"
)]
fn prepare_hypercube_stream_staged(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &DualContractSpecs,
    mk_settings: &HypercubeStagedDualContractMicrokernelSettings,
    cubes_per_worker: NonZeroUsize,
    workspace: WorkspacePolicy,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    specs.admit_float_dense(hw)?;
    HypercubeOnlineSoftmaxMergeMicrokernel::runs_on(hw)?;
    let item = specs.work_item();
    let microkernel = HypercubeStagedDualContractMicrokernel::best(hw, &item, mk_settings)?;
    if microkernel.cube().plane().reads_keys_in_runs() {
        return Err(DUAL_CONTRACT_STREAM_SCORE_RUNS);
    }
    let workers = hw
        .workers()
        .and_then(|w| NonZeroUsize::new(w as usize))
        .ok_or(DUAL_CONTRACT_STREAM_UNSIZED)?;
    let total_cubes = workers.saturating_mul(cubes_per_worker);
    let partitioning =
        DualContractPartitioning::shared(specs.space(), microkernel.cube().tiling(), total_cubes);
    let split_count = partitioning.split_count;
    let (storage, resources, grid, ws_layout, meta) = settle_hypercube_staged(
        hw,
        specs,
        &item,
        &microkernel,
        &partitioning,
        split_count,
        true,
        workspace,
        contract,
    )?;
    let cube_space = partitioning.cube_space.clone();
    let step = partitioning.stage.extent(S);
    let line_boxes = partitioning.line_box_count;
    let grid_cubes = partitioning.cube_count;
    let key_count = specs.key_count;
    finalize_dual_contract(
        hw,
        stage,
        specs,
        Scope::Hypercube,
        partitioning,
        grid,
        resources,
        1,
        Some(ws_layout),
        storage,
        meta,
        hypercube_dual_node(
            HypercubeDualContractKind::StreamStaged {
                microkernel,
                split_count,
            },
            specs.visibility,
        ),
        contract,
        include_estimate,
        |grid, estimate| {
            let run = (line_boxes * key_count.div_ceil(step)).div_ceil(grid_cubes) * step;
            let run_space = DualContractPartitioning::space_with_extent(&cube_space, S, run);
            microkernel.estimate(&item, &run_space, grid.planes(), estimate);
        },
    )
}

fn unstaged_kernel_elements(item: &DualContractWorkItem, packed: bool) -> [ElemType; 4] {
    let [sum, e] = item.kernel_elements();
    let [_, eq, ek, _ev, eo] = item.operand_elements();
    match packed {
        true => [sum, e, e, e],
        false => [sum, eq, ek, eo],
    }
}

fn admit_split_hypercube(
    hw: &Hardware,
    cubes_along_steps: NonZeroUsize,
    last_arrival: bool,
) -> Result<(), Decline> {
    if cubes_along_steps.get() < 2 {
        return Err(DUAL_CONTRACT_ONE_CUBE);
    }
    if !last_arrival {
        return Ok(());
    }
    HypercubeOnlineSoftmaxMergeMicrokernel::runs_on(hw)
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "shared hypercube-staged resource, vectorization, workspace, and bind-meta setup"
)]
fn settle_hypercube_staged(
    hw: &Hardware,
    specs: &DualContractSpecs,
    item: &DualContractWorkItem,
    microkernel: &HypercubeStagedDualContractMicrokernel,
    partitioning: &DualContractPartitioning,
    split_count: usize,
    last_arrival: bool,
    workspace: WorkspacePolicy,
    contract: Option<&SinkContract>,
) -> Result<
    (
        StageStorage,
        CubeResources,
        Grid,
        WorkspaceLayout,
        DualContractBindMeta,
    ),
    Decline,
> {
    let storage = microkernel.cube().stage_storage(&partitioning.stage);
    let resources = CubeResources {
        plane_width: hw.plane_dim()?,
        shared_memory: microkernel.shared_memory(hw, item, &storage)
            + usize::from(last_arrival) * size_of::<u32>(),
    };
    let grid =
        StageExtractor::grid_for_contract(hw, &partitioning.partitioning, resources, contract)?;
    let slot_width_scalars = staged_slot_width(hw, specs, microkernel);
    let extra = last_arrival.then_some(VectorRequirement::Access {
        operand: DualContractOperand::Out,
        elements: slot_width_scalars,
    });
    let (widths, bindings, served) = settle_widths(hw, specs, microkernel, partitioning, extra);
    admit_word_bindings(widths, bindings)?;

    let box_row_count = microkernel.cube().seq_q();
    let (ws_layout, partial_starts_bytes, arrivals_bytes) = admit_hypercube_workspace(
        hw,
        specs,
        split_count,
        box_row_count,
        last_arrival,
        workspace,
    )?;
    let [sum, out, staged, probabilities] = microkernel.served(item).served_kernel_elements();
    let out_elem = match last_arrival {
        true => out,
        false => specs.elements.out,
    };
    let meta = hypercube_meta(
        widths,
        bindings,
        served,
        [sum, staged, probabilities, out_elem],
        microkernel.cache_order(),
        box_row_count,
        split_count,
        slot_width_scalars,
        last_arrival,
        partial_starts_bytes,
        arrivals_bytes,
    );
    Ok((storage, resources, grid, ws_layout, meta))
}

#[allow(clippy::too_many_arguments, reason = "shared dual-contract finalizer")]
fn finalize_dual_contract(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &DualContractSpecs,
    scope: Scope,
    partitioning: DualContractPartitioning,
    grid: Grid,
    resources: CubeResources,
    lane_count: usize,
    workspace_layout: Option<WorkspaceLayout>,
    storage: StageStorage,
    meta: DualContractBindMeta,
    node: MicrokernelNode,
    contract: Option<&SinkContract>,
    include_estimate: bool,
    estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
) -> Result<PreparedStage, Decline> {
    let demand = specs.demand();
    StageExtractor::new(stage).finalize_prepared_grid(
        hw,
        contract,
        include_estimate,
        grid,
        StageLaunch {
            scope,
            partitioning: partitioning.partitioning,
            resources,
            lane_count,
            output_element_count: specs.output_element_count(),
            out_elem_size_bytes: specs.elements.out.size().max(1),
            supports_sink: false,
            workspace_layout,
        },
        &[],
        node,
        StageBlueprintMeta {
            storage,
            compiled_partitioning: Some(partitioning.kernel),
            bind_meta: Some(Box::new(StageBindMeta::DualContract(Box::new(meta)))),
            ..StageBlueprintMeta::default()
        },
        |grid, estimate| {
            estimate_fn(grid, estimate);
            estimate.demand = Some(demand);
        },
    )
}

fn cube_dual_node(
    kind: CubeDualContractKind,
    visibility: cubek_std::band::BandVisibility,
    compact: bool,
) -> MicrokernelNode {
    MicrokernelNode::Contract(ContractMicrokernel::CubeDual(Box::new(
        CubeDualContractNode {
            kind,
            visibility,
            compact,
        },
    )))
}

fn hypercube_dual_node(
    kind: HypercubeDualContractKind,
    visibility: cubek_std::band::BandVisibility,
) -> MicrokernelNode {
    MicrokernelNode::Contract(ContractMicrokernel::HypercubeDual(Box::new(
        HypercubeDualContractNode { kind, visibility },
    )))
}

fn append_last_arrival_read(
    last_arrival: bool,
    item: &DualContractWorkItem,
    cube_space: &Space,
    estimate: &mut KernelEstimate,
) {
    if !last_arrival {
        return;
    }
    if let Some(staging) = estimate.staging.as_mut() {
        staging.reads.push(item.partial_stream(cube_space));
    }
}

fn single_launch_meta(
    widths: DualContractOperands<usize>,
    bindings: DualContractOperands<DualContractOperandBinding>,
    served_elements: DualContractOperands<ElemType>,
    kernel_elements: [ElemType; 4],
    cache_order: CacheOrder,
    compact_packed_queries: bool,
    box_row_count: usize,
) -> DualContractBindMeta {
    DualContractBindMeta {
        widths,
        bindings,
        served_elements,
        kernel_elements,
        cache_order,
        compact_packed_queries,
        box_row_count,
        split_count: 1,
        slot_width_scalars: 1,
        needs_second_launch_merge: false,
        needs_arrivals: false,
        partial_starts_bytes: [0; 4],
        arrivals_bytes: 0,
        converted_lhs_elem: bindings.lhs.converted_elem(),
    }
}

#[allow(clippy::too_many_arguments, reason = "hypercube bind-meta assembly")]
fn hypercube_meta(
    widths: DualContractOperands<usize>,
    bindings: DualContractOperands<DualContractOperandBinding>,
    served_elements: DualContractOperands<ElemType>,
    kernel_elements: [ElemType; 4],
    cache_order: CacheOrder,
    box_row_count: usize,
    split_count: usize,
    slot_width_scalars: usize,
    last_arrival: bool,
    partial_starts_bytes: [u64; 4],
    arrivals_bytes: u64,
) -> DualContractBindMeta {
    DualContractBindMeta {
        split_count,
        slot_width_scalars,
        needs_second_launch_merge: !last_arrival,
        needs_arrivals: last_arrival,
        partial_starts_bytes,
        arrivals_bytes,
        ..single_launch_meta(
            widths,
            bindings,
            served_elements,
            kernel_elements,
            cache_order,
            false,
            box_row_count,
        )
    }
}

fn settle_widths<M: DualContractMicrokernel>(
    hw: &Hardware,
    specs: &DualContractSpecs,
    microkernel: &M,
    partitioning: &DualContractPartitioning,
    extra: Option<VectorRequirement<DualContractOperand>>,
) -> (
    DualContractOperands<usize>,
    DualContractOperands<DualContractOperandBinding>,
    DualContractOperands<ElemType>,
) {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&partitioning.cube_space, &mut vectorization);
    if let Some(req) = extra {
        vectorization.require(req);
    }
    let order = microkernel.cache_order();
    for operand in DualContractOperand::ALL {
        require_operand_vectorization(&mut vectorization, specs, partitioning, order, operand);
    }
    let served = microkernel.served(&specs.work_item()).elements;
    let bindings = specs.elements.map(|operand, stored| {
        DualContractOperandBinding::of(operand, stored, served.get(operand))
    });
    let widths = specs.elements.map(|operand, _| {
        vectorization.width(operand, |member| {
            let stored = specs.elements.get(member);
            hw.vector_ceiling(bindings.get(member).converted_elem().unwrap_or(stored))
        })
    });
    (widths, bindings, served)
}

fn require_operand_vectorization(
    vectorization: &mut Vectorization<DualContractOperand>,
    specs: &DualContractSpecs,
    partitioning: &DualContractPartitioning,
    order: CacheOrder,
    operand: DualContractOperand,
) {
    let alignment = match operand.lines(order) {
        CacheLines::AlongSteps => ElemAlignment::ONE,
        CacheLines::AsStored => specs.elem_alignments.get(operand),
    };
    vectorization.require(VectorRequirement::Aligned { operand, alignment });
    vectorization.require(VectorRequirement::Aligned {
        operand,
        alignment: ElemAlignment::at_start(
            specs.start_bytes.get(operand),
            specs.elements.get(operand).size(),
        ),
    });
    let innermost = operand.innermost(order);
    if innermost == S {
        vectorization.require(VectorRequirement::Masked {
            operand,
            extent: MaskedExtent::Unknown,
        });
    } else {
        StageExtractor::apply_overhang_masks(
            vectorization,
            &partitioning.partitioning,
            innermost,
            &[operand],
        );
    }
}

fn admit_word_bindings(
    widths: DualContractOperands<usize>,
    bindings: DualContractOperands<DualContractOperandBinding>,
) -> Result<(), Decline> {
    let ok = DualContractOperand::ALL.into_iter().all(|operand| {
        let width = widths.get(operand);
        bindings
            .get(operand)
            .packed_word_element_count()
            .is_none_or(|per_word| width >= per_word && width.is_multiple_of(per_word))
    });
    if !ok {
        return Err(DUAL_CONTRACT_WORD_ALIGNMENT_UNMET);
    }
    Ok(())
}

fn staged_slot_width(
    hw: &Hardware,
    specs: &DualContractSpecs,
    microkernel: &HypercubeStagedDualContractMicrokernel,
) -> usize {
    let plane_value_dim = specs.value_dim_count / microkernel.cube().layout().planes_along_values;
    let ceiling = SLOT_WIDTH_SCALARS.min(hw.vector_ceiling(DualContractSpecs::SUM));
    [SLOT_WIDTH_SCALARS, 2, 1]
        .into_iter()
        .find(|&width| width <= ceiling && plane_value_dim.is_multiple_of(width))
        .unwrap_or(1)
}

fn admit_hypercube_workspace(
    hw: &Hardware,
    specs: &DualContractSpecs,
    split_count: usize,
    box_row_count: usize,
    needs_arrivals: bool,
    policy: WorkspacePolicy,
) -> Result<(WorkspaceLayout, [u64; 4], u64), Decline> {
    let rows =
        (specs.batch_count * specs.kv_head_count * specs.group_count * specs.query_count) as u64;
    let elem_bytes = DualContractSpecs::SUM.size() as u64;
    let slots = rows * split_count as u64 * elem_bytes;
    let max_off = (slots * specs.value_dim_count as u64).next_multiple_of(PARTIALS_ALIGNMENT_BYTES);
    let sum_off = max_off + slots.next_multiple_of(PARTIALS_ALIGNMENT_BYTES);
    let end = sum_off + slots;
    let starts = [0, max_off, sum_off, end];

    let arrival_count = usize::from(needs_arrivals)
        * specs.batch_count
        * specs.kv_head_count
        * specs.group_count
        * specs.query_count.div_ceil(box_row_count);
    let arrivals_bytes = (arrival_count * size_of::<u32>()) as u64;

    match policy {
        WorkspacePolicy::Absent => return Err(DUAL_CONTRACT_WORKSPACE_ABSENT),
        WorkspacePolicy::Bounded(budget)
            if (budget.value_count as u64).saturating_mul(elem_bytes) < end
                || budget.arrival_count < arrival_count =>
        {
            return Err(DUAL_CONTRACT_WORKSPACE_SHORT);
        }
        WorkspacePolicy::Unbounded | WorkspacePolicy::Bounded(_) => {}
    }
    let max_alloc = hw.properties.memory.max_page_size;
    if end > max_alloc || arrivals_bytes > max_alloc {
        return Err(DUAL_CONTRACT_WORKSPACE_PAST_DEVICE);
    }

    let layout = WorkspaceLayout {
        value_count: (end as usize).div_ceil(DualContractSpecs::SUM.size()),
        index_count: 0,
        arrival_count,
        partials_bytes: end as usize,
        partial_indices_bytes: 0,
        arrivals_bytes: arrivals_bytes as usize,
    };
    Ok((layout, starts, arrivals_bytes))
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroUsize;

    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Semiring, Space};
    use cubek_microkernel::dual_contract::cube::{
        CubeStagedDualContractMicrokernelSettings, CubeUnstagedDualContractMicrokernelSettings,
    };
    use cubek_microkernel::dual_contract::hypercube::{
        HypercubeStagedDualContractMicrokernelSettings,
        HypercubeUnstagedDualContractMicrokernelSettings,
    };
    use cubek_microkernel::dual_contract::unit::UnitDualContractMicrokernelSettings;
    use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S};
    use cubek_std::algebra::Algebra;
    use cubek_std::band::{BandAnchor, BandVisibility};
    use cubek_std::devices;
    use cubek_std::operand::{CodebookSpec, OperandBindingSpec, ProjectionKind};

    use super::super::specs::{DualContractCacheLayout, DualContractQueryLayout};
    use crate::launch::prepared::PreparedLaunch;
    use crate::plan::ExecutionPlan;
    use crate::planning::{
        ContractMicrokernel, HypercubeDualContractKind, MicrokernelNode, StagePlan,
    };
    use crate::prepare::dual_contract::{
        DUAL_CONTRACT_PACKED_QUERIES_UNREAD, DUAL_CONTRACT_WORKSPACE_ABSENT, DualContractSpecs,
    };
    use crate::prepare::stage::StagePreparer;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::settings::{
        CubeCompositionSettings, CubeDualContractSettings, DualContractRowOrder,
        HypercubeCompositionSettings, HypercubeDualContractSettings, ScopeSettings,
        UnitCompositionSettings, UnitDualContractSettings,
    };

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// A part of the graph the kernel has no place for.
    #[derive(Clone, Copy, PartialEq)]
    enum Stray {
        ProbsMap,
        ScoresOutput,
        SoftmaxUnread,
        ScoreSemiring,
    }

    struct ForwardBuilder {
        batch: usize,
        kv_heads: usize,
        group: usize,
        seq_q: usize,
        seq_kv: usize,
        head_dim: usize,
        val_dim: usize,
        elem: ElemType,
        visibility: BandVisibility,
        with_mask: bool,
        with_bias: bool,
        stray: Option<Stray>,
        with_lse: bool,
        paged_block_size: Option<u32>,
        ragged_total_q: Option<Option<usize>>,
        codebook: Option<CodebookSpec>,
    }

    impl Default for ForwardBuilder {
        fn default() -> Self {
            Self {
                batch: 2,
                kv_heads: 4,
                group: 2,
                seq_q: 64,
                seq_kv: 128,
                head_dim: 64,
                val_dim: 64,
                elem: F16,
                visibility: BandVisibility::All,
                with_mask: false,
                with_bias: false,
                stray: None,
                with_lse: false,
                paged_block_size: None,
                ragged_total_q: None,
                codebook: None,
            }
        }
    }

    impl ForwardBuilder {
        fn build_stage(&self, hw: &cubek_std::Hardware) -> StagePlan {
            let mut pc = ProblemComposition::new(Space::new(&[
                (B, self.batch),
                (KV, self.kv_heads),
                (G, self.group),
                (Q, self.seq_q),
                (S, self.seq_kv),
                (D, self.head_dim),
                (DV, self.val_dim),
            ]));
            let q = pc.input(&[B, KV, G, Q, D]);
            let k = pc.input(&[B, KV, S, D]);
            let v = pc.input(&[B, KV, S, DV]);
            let mut bindings = vec![
                OperandBindingSpec::plain(q, self.elem).with_inner_dim(D),
                match self.codebook {
                    Some(cb) => OperandBindingSpec::plain(k, self.elem)
                        .with_inner_dim(D)
                        .with_codebook(cb),
                    None => OperandBindingSpec::plain(k, self.elem).with_inner_dim(D),
                },
                match self.codebook {
                    Some(cb) => OperandBindingSpec::plain(v, self.elem)
                        .with_inner_dim(DV)
                        .with_codebook(CodebookSpec {
                            has_qjl_residual: false,
                            qjl_coord_dim: None,
                            ..cb
                        }),
                    None => OperandBindingSpec::plain(v, self.elem).with_inner_dim(DV),
                },
            ];
            if let Some(page_size_count) = self.paged_block_size {
                let page_table = pc.input(&[B, S]);
                bindings.push(OperandBindingSpec::plain(
                    page_table,
                    ElemType::UInt(cubecl::ir::UIntKind::U32),
                ));
                pc.set_projection(
                    k,
                    ProjectionKind::Paged {
                        page_table_input: page_table,
                        page_size_count,
                    },
                );
                pc.set_projection(
                    v,
                    ProjectionKind::Paged {
                        page_table_input: page_table,
                        page_size_count,
                    },
                );
            }
            if let Some(total_extent_count) = self.ragged_total_q {
                let ends = pc.input(&[B]);
                bindings.push(OperandBindingSpec::plain(
                    ends,
                    ElemType::UInt(cubecl::ir::UIntKind::U32),
                ));
                pc.set_projection(
                    q,
                    ProjectionKind::RunDelimited {
                        ends_input: ends,
                        run_dim: Q,
                        total_extent_count,
                    },
                );
            }
            let scale = pc.scalar();
            let semiring = match self.stray {
                Some(Stray::ScoreSemiring) => Semiring::MaxSum,
                _ => Semiring::SumProd,
            };
            let raw_scores = pc.contract(q, k, semiring, &[D]);
            let mut scores = pc.map(MapOp::Mul, &[raw_scores, scale]);

            if self.with_bias {
                let bias = pc.input(&[B, KV, G, Q, S]);
                scores = pc.map(MapOp::Add, &[scores, bias]);
                bindings.push(OperandBindingSpec::plain(bias, F32).with_inner_dim(S));
            }
            let mut mask_inputs = vec![scores];
            if self.with_mask {
                let mask = pc.input(&[B, KV, G, Q, S]);
                mask_inputs.push(mask);
                bindings.push(OperandBindingSpec::plain(mask, F32).with_inner_dim(S));
            }
            if self.visibility != BandVisibility::All || self.with_mask {
                scores = pc.map(
                    MapOp::BandMask {
                        visibility: self.visibility,
                        has_external_mask: self.with_mask,
                        has_lengths: true,
                    },
                    &mask_inputs,
                );
            }
            let probs = pc.reduce_into(
                scores,
                Algebra::OnlineSoftmax,
                &[S],
                &[B, KV, G, Q, S],
                None,
            );
            let weights = match self.stray {
                Some(Stray::ProbsMap) => pc.map(MapOp::Silu, &[probs]),
                Some(Stray::SoftmaxUnread) => scores,
                _ => probs,
            };
            let out = pc.contract(weights, v, Semiring::SumProd, &[S]);
            pc.output(out);
            bindings.push(OperandBindingSpec::plain(out, self.elem).with_inner_dim(DV));
            if self.with_lse {
                let lse = pc.reduce(scores, Algebra::OnlineSoftmax, &[S]);
                pc.output(lse);
                bindings.push(OperandBindingSpec::plain(lse, F32));
            }
            let exported = (self.stray == Some(Stray::ScoresOutput)).then_some(scores);
            bindings.extend(exported.map(|id| {
                pc.output(id);
                OperandBindingSpec::plain(id, F32)
            }));
            let plan = ExecutionPlan::plan(hw, pc, &bindings).expect("forward plan compiles");
            assert_eq!(
                plan.stages().len(),
                1,
                "forward attention must fuse to 1 stage"
            );
            plan.stages()[0].clone()
        }
    }

    #[test]
    fn structural_extraction_covers_dense_gqa_band_mask_paged_and_codebook() {
        let h100 = devices::h100();

        let dense = ForwardBuilder {
            visibility: BandVisibility::Causal {
                anchor: BandAnchor::Last,
            },
            with_mask: true,
            ..ForwardBuilder::default()
        }
        .build_stage(&h100);
        let specs = DualContractSpecs::extract(&dense).expect("extracts dense GQA stage");
        assert_eq!(specs.batch_count, 2);
        assert_eq!(specs.kv_head_count, 4);
        assert_eq!(specs.group_count, 2);
        assert_eq!(
            specs.visibility,
            BandVisibility::Causal {
                anchor: BandAnchor::Last
            }
        );
        assert_eq!(specs.cache, DualContractCacheLayout::Sequences);
        assert_eq!(specs.queries, DualContractQueryLayout::Dense);
        assert_eq!(
            specs.reading,
            cubek_microkernel::dual_contract::DualContractReading::AsStored
        );

        let paged = ForwardBuilder {
            visibility: BandVisibility::Window {
                anchor: BandAnchor::First,
                window_count: NonZeroUsize::new(32).unwrap(),
            },
            paged_block_size: Some(16),
            ..ForwardBuilder::default()
        }
        .build_stage(&h100);
        let paged_specs = DualContractSpecs::extract(&paged).expect("extracts paged stage");
        assert_eq!(
            paged_specs.cache,
            DualContractCacheLayout::Pages {
                page_size_count: 16
            }
        );

        let codebook_spec = CodebookSpec {
            value_bits: 2,
            codebook_entry_count: 4,
            has_qjl_residual: true,
            qjl_coord_dim: Some(D),
        };
        let packed = ForwardBuilder {
            seq_q: 1,
            seq_kv: 256,
            codebook: Some(codebook_spec),
            ..ForwardBuilder::default()
        }
        .build_stage(&h100);
        let packed_specs = DualContractSpecs::extract(&packed).expect("extracts codebook stage");
        assert_eq!(
            packed_specs.cache,
            DualContractCacheLayout::Packed {
                has_qjl_residual: true
            }
        );
    }

    fn assert_declined(graph: ForwardBuilder) {
        let stage = graph.build_stage(&devices::h100());
        assert!(DualContractSpecs::extract(&stage).is_err());
    }

    #[test]
    fn extraction_declines_a_bias_on_the_scores() {
        assert_declined(ForwardBuilder {
            with_bias: true,
            ..ForwardBuilder::default()
        });
    }

    #[test]
    fn extraction_declines_a_map_on_the_probabilities() {
        assert_declined(ForwardBuilder {
            stray: Some(Stray::ProbsMap),
            ..ForwardBuilder::default()
        });
    }

    #[test]
    fn extraction_declines_a_second_softmax() {
        assert_declined(ForwardBuilder {
            with_lse: true,
            ..ForwardBuilder::default()
        });
    }

    #[test]
    fn extraction_declines_an_output_of_the_scores() {
        assert_declined(ForwardBuilder {
            stray: Some(Stray::ScoresOutput),
            ..ForwardBuilder::default()
        });
    }

    #[test]
    fn extraction_declines_values_that_skip_the_softmax() {
        assert_declined(ForwardBuilder {
            stray: Some(Stray::SoftmaxUnread),
            ..ForwardBuilder::default()
        });
    }

    #[test]
    fn extraction_declines_a_score_semiring_other_than_sum_prod() {
        assert_declined(ForwardBuilder {
            stray: Some(Stray::ScoreSemiring),
            ..ForwardBuilder::default()
        });
    }

    #[test]
    fn ragged_total_extent_count_changes_grid_without_changing_blueprint() {
        let h100 = devices::h100();
        let settings = CubeCompositionSettings {
            dual_contract: Some(CubeDualContractSettings::Staged {
                microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
                row_order: DualContractRowOrder::InOrder,
            }),
            ..CubeCompositionSettings::DEFAULT
        };
        let stage_small = ForwardBuilder {
            batch: 4,
            seq_q: 64,
            ragged_total_q: Some(Some(64)),
            ..ForwardBuilder::default()
        }
        .build_stage(&h100);
        let stage_large = ForwardBuilder {
            batch: 4,
            seq_q: 64,
            ragged_total_q: Some(Some(128)),
            ..ForwardBuilder::default()
        }
        .build_stage(&h100);
        let preparer = StagePreparer::new();
        let scope_settings = ScopeSettings::Cube(settings);
        let p_small = preparer
            .prepare(
                &h100,
                &stage_small,
                &scope_settings,
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("small prepares");
        let p_large = preparer
            .prepare(
                &h100,
                &stage_large,
                &scope_settings,
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("large prepares");
        assert_eq!(
            p_small.blueprint, p_large.blueprint,
            "total_extent_count must NEVER enter CompositionBlueprint"
        );
        assert_ne!(
            format!("{:?}", p_small.grid.launch.cube_count),
            format!("{:?}", p_large.grid.launch.cube_count),
            "total_extent_count must adjust the compacted launch Grid"
        );
    }

    #[test]
    fn hypercube_modes_report_needs_arrivals_and_enforce_workspace_policy() {
        let h100 = devices::h100();
        let stage = ForwardBuilder {
            batch: 1,
            kv_heads: 2,
            group: 2,
            seq_q: 1,
            seq_kv: 2048,
            ..ForwardBuilder::default()
        }
        .build_stage(&h100);

        let preparer = StagePreparer::new();
        let partial = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::PartialUnstaged {
                microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        assert_eq!(
            preparer
                .prepare(
                    &h100,
                    &stage,
                    &partial,
                    WorkspacePolicy::Absent,
                    None,
                    false
                )
                .err(),
            Some(DUAL_CONTRACT_WORKSPACE_ABSENT)
        );
        let prepared_partial = preparer
            .prepare(
                &h100,
                &stage,
                &partial,
                WorkspacePolicy::Unbounded,
                None,
                true,
            )
            .expect("partial unstaged prepares");
        let Some(MicrokernelNode::Contract(ContractMicrokernel::HypercubeDual(node))) =
            prepared_partial.blueprint.node_at(0)
        else {
            panic!("expected HypercubeDual");
        };
        assert!(!node.needs_arrivals());
        assert!(matches!(
            node.kind,
            HypercubeDualContractKind::PartialUnstaged { .. }
        ));

        let last_arrival_staged = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::LastArrivalStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let prepared_la = preparer
            .prepare(
                &h100,
                &stage,
                &last_arrival_staged,
                WorkspacePolicy::Unbounded,
                None,
                true,
            )
            .expect("last-arrival staged prepares on h100");
        let Some(MicrokernelNode::Contract(ContractMicrokernel::HypercubeDual(la_node))) =
            prepared_la.blueprint.node_at(0)
        else {
            panic!("expected HypercubeDual");
        };
        assert!(la_node.needs_arrivals());
        assert!(matches!(
            la_node.kind,
            HypercubeDualContractKind::LastArrivalStaged { .. }
        ));
    }

    #[test]
    fn last_arrival_staged_admits_run_delimited_while_partial_and_stream_decline() {
        let hw = devices::h100();
        let preparer = StagePreparer::new();
        let last_arrival_staged = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::LastArrivalStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(4).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let partial_staged = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::PartialStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(4).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        let stream_staged = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::StreamStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_per_worker_count: NonZeroUsize::new(2).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });

        for (batch, seq_q, total_q) in [(1usize, 64usize, 64usize), (3, 73, 90)] {
            let stage = ForwardBuilder {
                batch,
                kv_heads: 2,
                group: 4,
                seq_q,
                seq_kv: 256,
                head_dim: 64,
                val_dim: 64,
                elem: F16,
                visibility: BandVisibility::Causal {
                    anchor: BandAnchor::Last,
                },
                paged_block_size: Some(64),
                ragged_total_q: Some(Some(total_q)),
                ..ForwardBuilder::default()
            }
            .build_stage(&hw);

            let prepared = preparer
                .prepare(
                    &hw,
                    &stage,
                    &last_arrival_staged,
                    WorkspacePolicy::Unbounded,
                    None,
                    true,
                )
                .expect("last-arrival staged admits run-delimited queries");
            let Some(MicrokernelNode::Contract(ContractMicrokernel::HypercubeDual(node))) =
                prepared.blueprint.node_at(0)
            else {
                panic!("expected HypercubeDual node");
            };
            assert!(node.needs_arrivals());
            assert!(matches!(
                node.kind,
                HypercubeDualContractKind::LastArrivalStaged { .. }
            ));
            // `split_steps(..., packed_rows = true)` places `[Q, S]` inside an outer
            // `[B, KV, G]` cube level.
            let cubecl::CubeCount::Static(cx, cy, cz) = prepared.grid.launch.cube_count else {
                panic!(
                    "expected static cube count, got {:?}",
                    prepared.grid.launch.cube_count
                );
            };
            assert!(cx > 0 && cy > 0);
            assert_eq!(cz as usize, batch * 2 * 4);

            assert_eq!(
                preparer
                    .prepare(
                        &hw,
                        &stage,
                        &partial_staged,
                        WorkspacePolicy::Unbounded,
                        None,
                        false,
                    )
                    .err(),
                Some(DUAL_CONTRACT_PACKED_QUERIES_UNREAD)
            );
            assert_eq!(
                preparer
                    .prepare(
                        &hw,
                        &stage,
                        &stream_staged,
                        WorkspacePolicy::Unbounded,
                        None,
                        false,
                    )
                    .err(),
                Some(DUAL_CONTRACT_PACKED_QUERIES_UNREAD)
            );
        }
    }

    #[test]
    fn multi_device_mocked_hardware_declines_cleanly_and_admits_fallback() {
        let profiles = [
            ("h100", devices::h100()),
            ("rtx_pro_6000", devices::rtx_pro_6000()),
            ("rdna_range", devices::rdna_range()),
            ("cdna_wave64", devices::cdna_wave64()),
            ("m2_pro", devices::m2_pro()),
            ("wgpu_no_subgroups", devices::wgpu_no_subgroups()),
            ("cpu_12", devices::cpu_12()),
            (
                "lacking_every_feature",
                devices::lacking_every_feature(devices::m2_pro()),
            ),
        ];

        for (name, hw) in profiles {
            let stage = ForwardBuilder {
                batch: 1,
                kv_heads: 2,
                group: 2,
                seq_q: 16,
                seq_kv: 64,
                head_dim: 64,
                val_dim: 64,
                elem: F32,
                ..ForwardBuilder::default()
            }
            .build_stage(&hw);

            let preparer = StagePreparer::new();
            // Unit fallback must ALWAYS prepare on every device (even featureless CPU / WGPU).
            let unit_res = preparer.prepare(
                &hw,
                &stage,
                &ScopeSettings::Unit(UnitCompositionSettings {
                    dual_contract: Some(UnitDualContractSettings {
                        microkernel: UnitDualContractMicrokernelSettings::DEFAULT,
                        plane_count: NonZeroUsize::new(2).unwrap(),
                    }),
                    ..UnitCompositionSettings::DEFAULT
                }),
                WorkspacePolicy::Absent,
                None,
                true,
            );
            assert!(
                unit_res.is_ok(),
                "{name} must admit unit dual contraction fallback: {:?}",
                unit_res.err()
            );

            // Cube and hypercube settings must either succeed or decline cleanly (!is_broken()).
            let cube_settings = [
                ScopeSettings::Cube(CubeCompositionSettings {
                    dual_contract: Some(CubeDualContractSettings::Staged {
                        microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
                        row_order: DualContractRowOrder::InOrder,
                    }),
                    ..CubeCompositionSettings::DEFAULT
                }),
                ScopeSettings::Cube(CubeCompositionSettings {
                    dual_contract: Some(CubeDualContractSettings::Unstaged {
                        microkernel: CubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                        row_order: DualContractRowOrder::InOrder,
                    }),
                    ..CubeCompositionSettings::DEFAULT
                }),
            ];
            for setting in &cube_settings {
                if let Err(err) =
                    preparer.prepare(&hw, &stage, setting, WorkspacePolicy::Absent, None, false)
                {
                    assert!(
                        !err.is_broken(),
                        "{name} returned Broken decline on cube dual contraction: {err:?}"
                    );
                }
            }
            let hc_setting = ScopeSettings::Hypercube(HypercubeCompositionSettings {
                dual_contract: Some(HypercubeDualContractSettings::LastArrivalUnstaged {
                    microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                    cubes_along_steps_count: NonZeroUsize::new(4).unwrap(),
                }),
                ..HypercubeCompositionSettings::DEFAULT
            });
            if let Err(err) = preparer.prepare(
                &hw,
                &stage,
                &hc_setting,
                WorkspacePolicy::Unbounded,
                None,
                false,
            ) {
                assert!(
                    !err.is_broken(),
                    "{name} returned Broken decline on hypercube dual contraction: {err:?}"
                );
            }

            // PreparedLaunch exposes dual_contract_meta cleanly.
            let prepared = PreparedLaunch::from_stage(
                StagePreparer::new()
                    .prepare(
                        &hw,
                        &stage,
                        &ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
                        WorkspacePolicy::Absent,
                        None,
                        false,
                    )
                    .expect("PreparedLaunch unit dual contract"),
            );
            assert!(prepared.dual_contract_meta().is_some());
        }
    }
}
