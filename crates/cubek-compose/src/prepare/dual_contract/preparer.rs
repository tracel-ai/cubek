//! Pure launch preparer ([`DualContractPreparer`]) for unit, cube, and hypercube forward
//! streaming dual-contraction stages.

use core::num::NonZeroUsize;

use cubecl::ir::ElemType;
use cubecl::tile::Space;
use cubecl::tile::launch::{
    CopyEngine, Decline, MaskedExtent, MoveFill, VectorRequirement, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::UnitCube;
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
    DualContractStagingCount, Q, S,
};
use cubek_microkernel::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use super::packed_grid::PackedQueryGrid;
use super::partitioning::DualContractPartitioning;
use super::specs::{
    DUAL_CONTRACT_ONE_CUBE, DUAL_CONTRACT_PACKED_QUERIES_UNREAD, DUAL_CONTRACT_PACKED_UNREAD,
    DUAL_CONTRACT_STAGED_FIXUP_UNREAD, DUAL_CONTRACT_STAGED_PACKED_TRANSPOSED,
    DUAL_CONTRACT_STREAM_SCORE_RUNS, DUAL_CONTRACT_STREAM_UNSIZED,
    DUAL_CONTRACT_WORD_ALIGNMENT_UNMET, DUAL_CONTRACT_WORKSPACE_ABSENT,
    DUAL_CONTRACT_WORKSPACE_PAST_DEVICE, DUAL_CONTRACT_WORKSPACE_SHORT, DualContractCacheLayout,
    DualContractQueryLayout, DualContractSpecs,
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

/// Pure launch preparer for forward streaming dual-contraction stages across unit, cube, and
/// hypercube scopes.
pub(crate) struct DualContractPreparer;

impl DualContractPreparer {
    /// Lists baseline unit-scope settings for a forward dual-contraction stage on `hw`.
    pub(crate) fn unit_settings(hw: &Hardware) -> Vec<UnitCompositionSettings> {
        let default_planes = NonZeroUsize::new(2).expect("non-zero");
        let full_planes = NonZeroUsize::new(hw.full_cube_planes().max(1)).expect("non-zero");
        UnitDualContractMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| UnitCompositionSettings {
                dual_contract: Some(UnitDualContractSettings {
                    microkernel,
                    plane_count: default_planes,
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
    pub(crate) fn cube_settings(hw: &Hardware) -> Vec<CubeCompositionSettings> {
        let mut listed = vec![CubeCompositionSettings {
            dual_contract: Some(CubeDualContractSettings::Staged {
                microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
                row_order: DualContractRowOrder::InOrder,
            }),
            ..CubeCompositionSettings::DEFAULT
        }];
        listed.extend(
            CubeStagedDualContractMicrokernelSettings::DEFAULT
                .listed(hw)
                .into_iter()
                .map(|microkernel| CubeCompositionSettings {
                    dual_contract: Some(CubeDualContractSettings::Staged {
                        microkernel,
                        row_order: DualContractRowOrder::LastFirst,
                    }),
                    ..CubeCompositionSettings::DEFAULT
                }),
        );
        listed.extend(
            CubeUnstagedDualContractMicrokernelSettings::DEFAULT
                .listed()
                .into_iter()
                .map(|microkernel| CubeCompositionSettings {
                    dual_contract: Some(CubeDualContractSettings::Unstaged {
                        microkernel,
                        row_order: DualContractRowOrder::InOrder,
                    }),
                    ..CubeCompositionSettings::DEFAULT
                }),
        );
        listed
    }

    /// Lists baseline hypercube-scope settings for a forward dual-contraction stage on `hw`.
    pub(crate) fn hypercube_settings(hw: &Hardware) -> Vec<HypercubeCompositionSettings> {
        let mut listed = Vec::new();
        let default_splits = NonZeroUsize::new(8).expect("non-zero");
        if HypercubeOnlineSoftmaxMergeMicrokernel::runs_on(hw).is_ok() {
            listed.push(HypercubeCompositionSettings {
                dual_contract: Some(HypercubeDualContractSettings::LastArrivalUnstaged {
                    microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                    cubes_along_steps_count: NonZeroUsize::new(32).expect("non-zero"),
                }),
                ..HypercubeCompositionSettings::DEFAULT
            });
            listed.push(HypercubeCompositionSettings {
                dual_contract: Some(HypercubeDualContractSettings::LastArrivalStaged {
                    microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                    cubes_along_steps_count: default_splits,
                }),
                ..HypercubeCompositionSettings::DEFAULT
            });
            if hw.workers().is_some() {
                listed.push(HypercubeCompositionSettings {
                    dual_contract: Some(HypercubeDualContractSettings::StreamStaged {
                        microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                        cubes_per_worker_count: NonZeroUsize::MIN,
                    }),
                    ..HypercubeCompositionSettings::DEFAULT
                });
            }
        }
        listed.push(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::PartialUnstaged {
                microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(32).expect("non-zero"),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        listed.push(HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::PartialStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: default_splits,
            }),
            ..HypercubeCompositionSettings::DEFAULT
        });
        listed
    }

    /// Prepares a unit-scope forward dual-contraction stage on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when extents or elements are unsupported, the cache is codebook-packed,
    /// rows are ragged `RunDelimited`, or the microkernel or launch grid declines on `hw`.
    pub(crate) fn prepare_unit(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractSpecs,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let (mk_settings, plane_count) = match settings.dual_contract {
            Some(UnitDualContractSettings {
                microkernel,
                plane_count,
            }) => (microkernel, plane_count),
            None => (
                UnitDualContractMicrokernelSettings::DEFAULT,
                NonZeroUsize::new(2).expect("non-zero"),
            ),
        };
        specs.admit_extents()?;
        specs.admit_on(hw)?;
        if matches!(specs.cache, DualContractCacheLayout::Packed { .. }) {
            return Err(DUAL_CONTRACT_PACKED_UNREAD);
        }
        if matches!(specs.queries, DualContractQueryLayout::RunDelimited { .. }) {
            return Err(DUAL_CONTRACT_PACKED_QUERIES_UNREAD);
        }
        let item = specs.work_item();
        let microkernel = UnitDualContractMicrokernel::best(hw, &item, &mk_settings)?;
        let planes = plane_count.get();
        let plane_width = (hw.properties.hardware.max_units_per_cube / planes as u32)
            .min(hw.dispatch_plane_size())
            .max(1);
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
            StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(partitioning.cube_space(), &mut vectorization);
        let (widths, bindings, served) =
            settle_widths(hw, specs, &microkernel, &partitioning, vectorization);
        let sum = item.sum;
        let out_elem = specs.elements.out;
        let meta = DualContractBindMeta {
            widths,
            bindings,
            served_elements: served,
            kernel_elements: [sum, sum, sum, out_elem],
            cache_order: microkernel.cache_order(),
            compact_packed_queries: false,
            box_row_count: microkernel.seq_q(),
            split_count: 1,
            slot_width_scalars: 1,
            needs_second_launch_merge: false,
            needs_arrivals: false,
            partial_starts_bytes: [0; 4],
            arrivals_bytes: 0,
            converted_lhs_elem: converted_lhs_elem(bindings.lhs),
        };
        let node = MicrokernelNode::Contract(ContractMicrokernel::UnitDual(Box::new(
            UnitDualContractNode {
                microkernel,
                visibility: specs.visibility,
            },
        )));
        let cube_space = partitioning.cube_space().clone();
        let leaf = partitioning.leaf();
        let compiled = partitioning.kernel().clone();
        let demand = specs.demand();
        StageExtractor::new(stage).finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            StageLaunch {
                scope: Scope::Unit,
                partitioning: partitioning.as_tile().clone(),
                resources,
                lane_count: 1,
                output_element_count: specs.output_element_count(),
                out_elem_size_bytes: out_elem.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &[],
            node,
            StageBlueprintMeta {
                compiled_partitioning: Some(compiled),
                bind_meta: Some(Box::new(StageBindMeta::DualContract(Box::new(meta)))),
                ..StageBlueprintMeta::default()
            },
            |grid, estimate| {
                let steps = cube_space.extent(S).div_ceil(leaf.extent(S)) as u64;
                let row_readers = (cube_space.extent(Q) / leaf.extent(Q)) as u64;
                estimate.staging = Some(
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
                    .staging(&item, &cube_space),
                );
                microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
                estimate.demand = Some(demand);
            },
        )
    }

    /// Prepares a cube-scope forward dual-contraction stage (staged or unstaged) on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when settings mismatch, operands or cache formats are unsupported, or
    /// the microkernel, word bindings, or launch grid decline on `hw`.
    pub(crate) fn prepare_cube(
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
    pub(crate) fn prepare_hypercube(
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
                    cubes_along_steps_count: NonZeroUsize::new(32).expect("non-zero"),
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
    specs.admit_extents()?;
    specs.admit_on(hw)?;
    let packed_cache = match specs.cache {
        DualContractCacheLayout::Packed {
            has_qjl_residual: true,
        } => return Err(DUAL_CONTRACT_STAGED_FIXUP_UNREAD),
        DualContractCacheLayout::Packed {
            has_qjl_residual: false,
        } => true,
        DualContractCacheLayout::Sequences | DualContractCacheLayout::Pages { .. } => false,
    };
    let item = specs.work_item();
    let microkernel = CubeStagedDualContractMicrokernel::best(hw, &item, mk_settings)?;
    if packed_cache && microkernel.cache_order() != CacheOrder::AS_STORED {
        return Err(DUAL_CONTRACT_STAGED_PACKED_TRANSPOSED);
    }
    let packed_grid =
        PackedQueryGrid::from_specs(hw, specs, microkernel.seq_q(), microkernel.layout().heads);
    let partitioning = match packed_grid {
        PackedQueryGrid::FromPartitioning => DualContractPartitioning::new(
            specs.space(),
            microkernel.tiling(),
            None,
            DualContractPartitioning::ONE_CUBE_A_BOX,
            row_order,
        ),
        PackedQueryGrid::Compact(_) => DualContractPartitioning::compact_packed_rows(
            specs.space(),
            microkernel.tiling(),
            None,
            row_order,
        ),
    };
    let storage = microkernel.stage_storage(partitioning.stage());
    let extra_smem = contract.map_or(0, |c| c.extra_shared_memory_bytes);
    let resources = CubeResources {
        plane_width: hw.plane_dim()?,
        shared_memory: microkernel
            .shared_memory(hw, &item, &storage)
            .saturating_add(extra_smem),
    };
    let (cube_count, compact) = match packed_grid {
        PackedQueryGrid::FromPartitioning => (partitioning.as_tile().cube_count(), false),
        PackedQueryGrid::Compact(count) => (count, true),
    };
    let grid = Grid::with_cube_count(hw, partitioning.as_tile(), resources, cube_count)?;
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(partitioning.cube_space(), &mut vectorization);
    let (widths, bindings, served) =
        settle_widths(hw, specs, &microkernel, &partitioning, vectorization);
    admit_word_bindings(widths, bindings)?;

    let [sum, _, staged, probabilities] = microkernel.served(&item).served_kernel_elements();
    let out_elem = specs.elements.out;
    let meta = DualContractBindMeta {
        widths,
        bindings,
        served_elements: served,
        kernel_elements: [sum, staged, probabilities, out_elem],
        cache_order: microkernel.cache_order(),
        compact_packed_queries: compact,
        box_row_count: microkernel.seq_q(),
        split_count: 1,
        slot_width_scalars: 1,
        needs_second_launch_merge: false,
        needs_arrivals: false,
        partial_starts_bytes: [0; 4],
        arrivals_bytes: 0,
        converted_lhs_elem: converted_lhs_elem(bindings.lhs),
    };
    let node = MicrokernelNode::Contract(ContractMicrokernel::CubeDual(Box::new(
        CubeDualContractNode {
            kind: CubeDualContractKind::Staged(Box::new(microkernel)),
            visibility: specs.visibility,
            compact,
        },
    )));
    let cube_space = partitioning.cube_space().clone();
    let compiled = partitioning.kernel().clone();
    let demand = specs.demand();
    StageExtractor::new(stage).finalize_prepared_grid(
        hw,
        contract,
        include_estimate,
        grid,
        StageLaunch {
            scope: Scope::Cube,
            partitioning: partitioning.as_tile().clone(),
            resources,
            lane_count: 1,
            output_element_count: specs.output_element_count(),
            out_elem_size_bytes: out_elem.size().max(1),
            supports_sink: false,
            workspace_layout: None,
        },
        &[],
        node,
        StageBlueprintMeta {
            storage,
            compiled_partitioning: Some(compiled),
            bind_meta: Some(Box::new(StageBindMeta::DualContract(Box::new(meta)))),
            ..StageBlueprintMeta::default()
        },
        |grid, estimate| {
            microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
            estimate.demand = Some(demand);
        },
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
    specs.admit_extents()?;
    specs.admit_on(hw)?;
    if matches!(specs.cache, DualContractCacheLayout::Packed { .. }) {
        return Err(DUAL_CONTRACT_PACKED_UNREAD);
    }
    let item = specs.work_item();
    let microkernel = CubeUnstagedDualContractMicrokernel::best(hw, &item, mk_settings)?;
    let packed_grid =
        PackedQueryGrid::from_specs(hw, specs, microkernel.seq_q(), microkernel.layout().heads);
    let partitioning = match packed_grid {
        PackedQueryGrid::FromPartitioning => DualContractPartitioning::new(
            specs.space(),
            microkernel.tiling(),
            microkernel.page_steps(),
            DualContractPartitioning::ONE_CUBE_A_BOX,
            row_order,
        ),
        PackedQueryGrid::Compact(_) => DualContractPartitioning::compact_packed_rows(
            specs.space(),
            microkernel.tiling(),
            microkernel.page_steps(),
            row_order,
        ),
    };
    let extra_smem = contract.map_or(0, |c| c.extra_shared_memory_bytes);
    let resources = CubeResources {
        plane_width: hw.plane_dim()?,
        shared_memory: microkernel.shared_memory(&item).saturating_add(extra_smem),
    };
    let (cube_count, compact) = match packed_grid {
        PackedQueryGrid::FromPartitioning => (partitioning.as_tile().cube_count(), false),
        PackedQueryGrid::Compact(count) => (count, true),
    };
    let grid = Grid::with_cube_count(hw, partitioning.as_tile(), resources, cube_count)?;
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(partitioning.cube_space(), &mut vectorization);
    let (widths, bindings, served) =
        settle_widths(hw, specs, &microkernel, &partitioning, vectorization);
    let [sum, eq, ek, _ev, eo] = item.operand_elements();
    let meta = DualContractBindMeta {
        widths,
        bindings,
        served_elements: served,
        kernel_elements: [sum, eq, ek, eo],
        cache_order: microkernel.cache_order(),
        compact_packed_queries: compact,
        box_row_count: microkernel.seq_q(),
        split_count: 1,
        slot_width_scalars: 1,
        needs_second_launch_merge: false,
        needs_arrivals: false,
        partial_starts_bytes: [0; 4],
        arrivals_bytes: 0,
        converted_lhs_elem: converted_lhs_elem(bindings.lhs),
    };
    let node = MicrokernelNode::Contract(ContractMicrokernel::CubeDual(Box::new(
        CubeDualContractNode {
            kind: CubeDualContractKind::Unstaged {
                microkernel,
                value_dim_count: specs.value_dim_count,
            },
            visibility: specs.visibility,
            compact,
        },
    )));
    let cube_space = partitioning.cube_space().clone();
    let compiled = partitioning.kernel().clone();
    let demand = specs.demand();
    StageExtractor::new(stage).finalize_prepared_grid(
        hw,
        contract,
        include_estimate,
        grid,
        StageLaunch {
            scope: Scope::Cube,
            partitioning: partitioning.as_tile().clone(),
            resources,
            lane_count: widths.lhs,
            output_element_count: specs.output_element_count(),
            out_elem_size_bytes: specs.elements.out.size().max(1),
            supports_sink: false,
            workspace_layout: None,
        },
        &[],
        node,
        StageBlueprintMeta {
            compiled_partitioning: Some(compiled),
            bind_meta: Some(Box::new(StageBindMeta::DualContract(Box::new(meta)))),
            ..StageBlueprintMeta::default()
        },
        |grid, estimate| {
            microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
            estimate.demand = Some(demand);
        },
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
    specs.admit_extents()?;
    specs.admit_on(hw)?;
    if matches!(specs.queries, DualContractQueryLayout::RunDelimited { .. }) {
        let multi_query_batch = specs.batch_count > 1 && specs.query_count > 1;
        if !last_arrival || multi_query_batch {
            return Err(DUAL_CONTRACT_PACKED_QUERIES_UNREAD);
        }
    }
    if cubes_along_steps.get() < 2 {
        return Err(DUAL_CONTRACT_ONE_CUBE);
    }
    if last_arrival {
        HypercubeOnlineSoftmaxMergeMicrokernel::runs_on(hw)?;
    }
    let item = specs.work_item();
    let microkernel = HypercubeUnstagedDualContractMicrokernel::best(hw, &item, mk_settings)?;
    let partitioning = match specs.queries {
        DualContractQueryLayout::RunDelimited { .. } => {
            DualContractPartitioning::split_steps_packed_rows(
                specs.space(),
                microkernel.cube().tiling(),
                microkernel.cube().page_steps(),
                cubes_along_steps,
                DualContractRowOrder::InOrder,
            )
        }
        DualContractQueryLayout::Dense => DualContractPartitioning::new(
            specs.space(),
            microkernel.cube().tiling(),
            microkernel.cube().page_steps(),
            cubes_along_steps,
            DualContractRowOrder::InOrder,
        ),
    };
    let merge_smem = match last_arrival {
        true => size_of::<u32>(),
        false => 0,
    };
    let resources = CubeResources {
        plane_width: hw.plane_dim()?,
        shared_memory: microkernel.shared_memory(&item) + merge_smem,
    };
    let grid = StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(partitioning.cube_space(), &mut vectorization);
    let (widths, bindings, served) =
        settle_widths(hw, specs, &microkernel, &partitioning, vectorization);

    let split_count = partitioning.cubes_along_steps().get();
    let box_row_count = microkernel.cube().seq_q();
    let (ws_layout, partial_starts_bytes, arrivals_bytes) = admit_hypercube_workspace(
        hw,
        specs,
        split_count,
        box_row_count,
        last_arrival,
        workspace,
    )?;

    let packed = matches!(specs.cache, DualContractCacheLayout::Packed { .. });
    let kernel_elements = match packed {
        true => {
            let [sum, e] = item.kernel_elements();
            [sum, e, e, e]
        }
        false => {
            let [sum, eq, ek, _ev, eo] = item.operand_elements();
            [sum, eq, ek, eo]
        }
    };
    let plane_queries = match last_arrival {
        true => NonZeroUsize::new(box_row_count).expect("a box holds at least one row"),
        false => NonZeroUsize::MIN,
    };
    let merge = microkernel.cubes_merge(&item, partitioning.cubes_along_steps(), plane_queries);
    let kind = match last_arrival {
        true => HypercubeDualContractKind::LastArrivalUnstaged {
            microkernel,
            merge,
            packed,
        },
        false => HypercubeDualContractKind::PartialUnstaged {
            microkernel,
            cube_count: merge.plane().splits(),
            value_dim_count: merge.plane().val_dim(),
            packed,
        },
    };
    let meta = DualContractBindMeta {
        widths,
        bindings,
        served_elements: served,
        kernel_elements,
        cache_order: microkernel.cache_order(),
        compact_packed_queries: false,
        box_row_count,
        split_count,
        slot_width_scalars: widths.lhs,
        needs_second_launch_merge: !last_arrival,
        needs_arrivals: last_arrival,
        partial_starts_bytes,
        arrivals_bytes,
        converted_lhs_elem: converted_lhs_elem(bindings.lhs),
    };
    let node = MicrokernelNode::Contract(ContractMicrokernel::HypercubeDual(Box::new(
        HypercubeDualContractNode {
            kind,
            visibility: specs.visibility,
        },
    )));
    let cube_space = partitioning.cube_space().clone();
    let compiled = partitioning.kernel().clone();
    let demand = specs.demand();
    StageExtractor::new(stage).finalize_prepared_grid(
        hw,
        contract,
        include_estimate,
        grid,
        StageLaunch {
            scope: Scope::Hypercube,
            partitioning: partitioning.as_tile().clone(),
            resources,
            lane_count: widths.lhs,
            output_element_count: specs.output_element_count(),
            out_elem_size_bytes: specs.elements.out.size().max(1),
            supports_sink: false,
            workspace_layout: Some(ws_layout),
        },
        &[],
        node,
        StageBlueprintMeta {
            compiled_partitioning: Some(compiled),
            bind_meta: Some(Box::new(StageBindMeta::DualContract(Box::new(meta)))),
            ..StageBlueprintMeta::default()
        },
        |grid, estimate| {
            microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
            if last_arrival && let Some(staging) = estimate.staging.as_mut() {
                staging.reads.push(item.partial_stream(&cube_space));
            }
            estimate.demand = Some(demand);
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
    specs.admit_extents()?;
    specs.admit_on(hw)?;
    if matches!(specs.cache, DualContractCacheLayout::Packed { .. }) {
        return Err(DUAL_CONTRACT_PACKED_UNREAD);
    }
    if matches!(specs.queries, DualContractQueryLayout::RunDelimited { .. }) {
        return Err(DUAL_CONTRACT_PACKED_QUERIES_UNREAD);
    }
    if cubes_along_steps.get() < 2 {
        return Err(DUAL_CONTRACT_ONE_CUBE);
    }
    if last_arrival {
        HypercubeOnlineSoftmaxMergeMicrokernel::runs_on(hw)?;
    }
    let item = specs.work_item();
    let microkernel = HypercubeStagedDualContractMicrokernel::best(hw, &item, mk_settings)?;
    let partitioning = DualContractPartitioning::new(
        specs.space(),
        microkernel.cube().tiling(),
        None,
        cubes_along_steps,
        DualContractRowOrder::InOrder,
    );
    let storage = microkernel.cube().stage_storage(partitioning.stage());
    let merge_smem = match last_arrival {
        true => size_of::<u32>(),
        false => 0,
    };
    let resources = CubeResources {
        plane_width: hw.plane_dim()?,
        shared_memory: microkernel.shared_memory(hw, &item, &storage) + merge_smem,
    };
    let grid = StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
    let plane_value_dim = specs.value_dim_count / microkernel.cube().layout().planes_along_values;
    let slot_width_scalars = slot_width_for(hw, plane_value_dim);
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(partitioning.cube_space(), &mut vectorization);
    if last_arrival {
        vectorization.require(VectorRequirement::Access {
            operand: DualContractOperand::Out,
            elements: slot_width_scalars,
        });
    }
    let (widths, bindings, served) =
        settle_widths(hw, specs, &microkernel, &partitioning, vectorization);
    admit_word_bindings(widths, bindings)?;

    let split_count = partitioning.cubes_along_steps().get();
    let box_row_count = microkernel.cube().seq_q();
    let (ws_layout, partial_starts_bytes, arrivals_bytes) = admit_hypercube_workspace(
        hw,
        specs,
        split_count,
        box_row_count,
        last_arrival,
        workspace,
    )?;

    let [sum, out, staged, probabilities] = microkernel.served(&item).served_kernel_elements();
    let out_elem = match last_arrival {
        true => out,
        false => specs.elements.out,
    };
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
    let meta = DualContractBindMeta {
        widths,
        bindings,
        served_elements: served,
        kernel_elements: [sum, staged, probabilities, out_elem],
        cache_order: microkernel.cache_order(),
        compact_packed_queries: false,
        box_row_count,
        split_count,
        slot_width_scalars,
        needs_second_launch_merge: !last_arrival,
        needs_arrivals: last_arrival,
        partial_starts_bytes,
        arrivals_bytes,
        converted_lhs_elem: converted_lhs_elem(bindings.lhs),
    };
    let node = MicrokernelNode::Contract(ContractMicrokernel::HypercubeDual(Box::new(
        HypercubeDualContractNode {
            kind,
            visibility: specs.visibility,
        },
    )));
    let cube_space = partitioning.cube_space().clone();
    let compiled = partitioning.kernel().clone();
    let demand = specs.demand();
    StageExtractor::new(stage).finalize_prepared_grid(
        hw,
        contract,
        include_estimate,
        grid,
        StageLaunch {
            scope: Scope::Hypercube,
            partitioning: partitioning.as_tile().clone(),
            resources,
            lane_count: 1,
            output_element_count: specs.output_element_count(),
            out_elem_size_bytes: specs.elements.out.size().max(1),
            supports_sink: false,
            workspace_layout: Some(ws_layout),
        },
        &[],
        node,
        StageBlueprintMeta {
            storage,
            compiled_partitioning: Some(compiled),
            bind_meta: Some(Box::new(StageBindMeta::DualContract(Box::new(meta)))),
            ..StageBlueprintMeta::default()
        },
        |grid, estimate| {
            microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
            if last_arrival && let Some(staging) = estimate.staging.as_mut() {
                staging.reads.push(item.partial_stream(&cube_space));
            }
            estimate.demand = Some(demand);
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
    specs.admit_extents()?;
    specs.admit_on(hw)?;
    if matches!(specs.cache, DualContractCacheLayout::Packed { .. }) {
        return Err(DUAL_CONTRACT_PACKED_UNREAD);
    }
    if matches!(specs.queries, DualContractQueryLayout::RunDelimited { .. }) {
        return Err(DUAL_CONTRACT_PACKED_QUERIES_UNREAD);
    }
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
    let storage = microkernel.cube().stage_storage(partitioning.stage());
    let resources = CubeResources {
        plane_width: hw.plane_dim()?,
        shared_memory: microkernel.shared_memory(hw, &item, &storage) + size_of::<u32>(),
    };
    let grid = StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
    let plane_value_dim = specs.value_dim_count / microkernel.cube().layout().planes_along_values;
    let slot_width_scalars = slot_width_for(hw, plane_value_dim);
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(partitioning.cube_space(), &mut vectorization);
    vectorization.require(VectorRequirement::Access {
        operand: DualContractOperand::Out,
        elements: slot_width_scalars,
    });
    let (widths, bindings, served) =
        settle_widths(hw, specs, &microkernel, &partitioning, vectorization);
    admit_word_bindings(widths, bindings)?;

    let split_count = partitioning.split_count();
    let box_row_count = microkernel.cube().seq_q();
    let (ws_layout, partial_starts_bytes, arrivals_bytes) =
        admit_hypercube_workspace(hw, specs, split_count, box_row_count, true, workspace)?;

    let [sum, out, staged, probabilities] = microkernel.served(&item).served_kernel_elements();
    let meta = DualContractBindMeta {
        widths,
        bindings,
        served_elements: served,
        kernel_elements: [sum, staged, probabilities, out],
        cache_order: microkernel.cache_order(),
        compact_packed_queries: false,
        box_row_count,
        split_count,
        slot_width_scalars,
        needs_second_launch_merge: false,
        needs_arrivals: true,
        partial_starts_bytes,
        arrivals_bytes,
        converted_lhs_elem: converted_lhs_elem(bindings.lhs),
    };
    let node = MicrokernelNode::Contract(ContractMicrokernel::HypercubeDual(Box::new(
        HypercubeDualContractNode {
            kind: HypercubeDualContractKind::StreamStaged {
                microkernel,
                split_count,
            },
            visibility: specs.visibility,
        },
    )));
    let cube_space = partitioning.cube_space().clone();
    let step = partitioning.stage().extent(S);
    let line_boxes = partitioning.line_boxes();
    let grid_cubes = partitioning.cubes();
    let key_count = specs.key_count;
    let compiled = partitioning.kernel().clone();
    let demand = specs.demand();
    StageExtractor::new(stage).finalize_prepared_grid(
        hw,
        contract,
        include_estimate,
        grid,
        StageLaunch {
            scope: Scope::Hypercube,
            partitioning: partitioning.as_tile().clone(),
            resources,
            lane_count: 1,
            output_element_count: specs.output_element_count(),
            out_elem_size_bytes: specs.elements.out.size().max(1),
            supports_sink: false,
            workspace_layout: Some(ws_layout),
        },
        &[],
        node,
        StageBlueprintMeta {
            storage,
            compiled_partitioning: Some(compiled),
            bind_meta: Some(Box::new(StageBindMeta::DualContract(Box::new(meta)))),
            ..StageBlueprintMeta::default()
        },
        |grid, estimate| {
            let line = line_boxes * key_count.div_ceil(step);
            let run = line.div_ceil(grid_cubes) * step;
            let run_space = Space::new(
                &cube_space
                    .extents()
                    .map(|(dim, ext)| (dim, if dim == S { run } else { ext }))
                    .collect::<Vec<_>>(),
            );
            microkernel.estimate(&item, &run_space, grid.planes(), estimate);
            estimate.demand = Some(demand);
        },
    )
}

fn settle_widths<M: DualContractMicrokernel>(
    hw: &Hardware,
    specs: &DualContractSpecs,
    microkernel: &M,
    partitioning: &DualContractPartitioning,
    mut vectorization: Vectorization<DualContractOperand>,
) -> (
    DualContractOperands<usize>,
    DualContractOperands<DualContractOperandBinding>,
    DualContractOperands<ElemType>,
) {
    let order = microkernel.cache_order();
    for operand in DualContractOperand::ALL {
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
        let edge = match (innermost == S, partitioning.overhangs(innermost)) {
            (true, _) => Some(VectorRequirement::Masked {
                operand,
                extent: MaskedExtent::Unknown,
            }),
            (false, true) => Some(VectorRequirement::masked(
                operand,
                partitioning.space(),
                innermost,
            )),
            (false, false) => None,
        };
        if let Some(edge) = edge {
            vectorization.require(edge);
        }
    }
    let served = microkernel.served(&specs.work_item()).elements;
    let bindings = specs.elements.map(|operand, stored| {
        DualContractOperandBinding::of(operand, stored, served.get(operand))
    });
    let widths = specs.elements.map(|operand, _| {
        vectorization.width(operand, |member| {
            let stored = specs.elements.get(member);
            let element = match bindings.get(member) {
                DualContractOperandBinding::ConvertedLhs(target) => target,
                DualContractOperandBinding::Plain(_)
                | DualContractOperandBinding::PackedWords(_) => stored,
            };
            hw.vector_ceiling(element)
        })
    });
    (widths, bindings, served)
}

fn admit_word_bindings(
    widths: DualContractOperands<usize>,
    bindings: DualContractOperands<DualContractOperandBinding>,
) -> Result<(), Decline> {
    let ok = DualContractOperand::ALL.into_iter().all(|operand| {
        let kind = bindings.get(operand);
        let width = widths.get(operand);
        match kind {
            DualContractOperandBinding::PackedWords(_) => kind
                .packed_word_element_count()
                .is_some_and(|per_word| width >= per_word && width.is_multiple_of(per_word)),
            DualContractOperandBinding::Plain(_) | DualContractOperandBinding::ConvertedLhs(_) => {
                true
            }
        }
    });
    match ok {
        true => Ok(()),
        false => Err(DUAL_CONTRACT_WORD_ALIGNMENT_UNMET),
    }
}

fn converted_lhs_elem(binding: DualContractOperandBinding) -> Option<ElemType> {
    match binding {
        DualContractOperandBinding::ConvertedLhs(elem) => Some(elem),
        DualContractOperandBinding::Plain(_) | DualContractOperandBinding::PackedWords(_) => None,
    }
}

fn slot_width_for(hw: &Hardware, plane_value_dim: usize) -> usize {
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

    let arrival_count = match needs_arrivals {
        true => {
            specs.batch_count
                * specs.kv_head_count
                * specs.group_count
                * specs.query_count.div_ceil(box_row_count)
        }
        false => 0,
    };
    let arrivals_bytes = (arrival_count * size_of::<u32>()) as u64;

    match policy {
        WorkspacePolicy::Absent => return Err(DUAL_CONTRACT_WORKSPACE_ABSENT),
        WorkspacePolicy::Unbounded => {}
        WorkspacePolicy::Bounded(budget) => {
            let budget_partials_bytes = (budget.value_count as u64).saturating_mul(elem_bytes);
            if budget_partials_bytes < end || budget.arrival_count < arrival_count {
                return Err(DUAL_CONTRACT_WORKSPACE_SHORT);
            }
        }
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

    use crate::launch::prepared::PreparedLaunch;
    use crate::plan::ExecutionPlan;
    use crate::planning::{
        ContractMicrokernel, HypercubeDualContractKind, MicrokernelNode, StagePlan,
    };
    use crate::prepare::dual_contract::specs::{DualContractCacheLayout, DualContractQueryLayout};
    use crate::prepare::dual_contract::{DUAL_CONTRACT_WORKSPACE_ABSENT, DualContractSpecs};
    use crate::prepare::stage::PreparedStage;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::routines::{CubeRoutine, HypercubeRoutine, UnitRoutine};
    use crate::settings::{
        CubeCompositionSettings, CubeDualContractSettings, DualContractRowOrder,
        HypercubeCompositionSettings, HypercubeDualContractSettings, ScopeSettings,
        UnitCompositionSettings, UnitDualContractSettings,
    };

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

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
            let raw_scores = pc.contract(q, k, Semiring::SumProd, &[D]);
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
            let out = pc.contract(probs, v, Semiring::SumProd, &[S]);
            pc.output(out);
            bindings.push(OperandBindingSpec::plain(out, self.elem).with_inner_dim(DV));
            if self.with_lse {
                let lse = pc.reduce(scores, Algebra::OnlineSoftmax, &[S]);
                pc.output(lse);
                bindings.push(OperandBindingSpec::plain(lse, F32));
            }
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
    fn structural_extraction_covers_dense_gqa_band_bias_mask_paged_ragged_codebook_and_lse() {
        let h100 = devices::h100();

        let dense = ForwardBuilder {
            visibility: BandVisibility::Causal {
                anchor: BandAnchor::Last,
            },
            with_bias: true,
            with_mask: true,
            with_lse: true,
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
            DualContractCacheLayout::Pages { page_size: 16 }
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
        let p_small = CubeRoutine::prepare(&h100, &stage_small, &settings, None, false)
            .expect("small prepares");
        let p_large = CubeRoutine::prepare(&h100, &stage_large, &settings, None, false)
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

        let partial = HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::PartialUnstaged {
                microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        };
        assert_eq!(
            HypercubeRoutine::prepare(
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
        let prepared_partial = HypercubeRoutine::prepare(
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

        let last_arrival_staged = HypercubeCompositionSettings {
            dual_contract: Some(HypercubeDualContractSettings::LastArrivalStaged {
                microkernel: HypercubeStagedDualContractMicrokernelSettings::DEFAULT,
                cubes_along_steps_count: NonZeroUsize::new(8).unwrap(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        };
        let prepared_la = HypercubeRoutine::prepare(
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

            // Unit fallback must ALWAYS prepare on every device (even featureless CPU / WGPU).
            let unit_res = UnitRoutine::prepare(
                &hw,
                &stage,
                &UnitCompositionSettings {
                    dual_contract: Some(UnitDualContractSettings {
                        microkernel: UnitDualContractMicrokernelSettings::DEFAULT,
                        plane_count: NonZeroUsize::new(2).unwrap(),
                    }),
                    ..UnitCompositionSettings::DEFAULT
                },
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
                CubeCompositionSettings {
                    dual_contract: Some(CubeDualContractSettings::Staged {
                        microkernel: CubeStagedDualContractMicrokernelSettings::DEFAULT,
                        row_order: DualContractRowOrder::InOrder,
                    }),
                    ..CubeCompositionSettings::DEFAULT
                },
                CubeCompositionSettings {
                    dual_contract: Some(CubeDualContractSettings::Unstaged {
                        microkernel: CubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                        row_order: DualContractRowOrder::InOrder,
                    }),
                    ..CubeCompositionSettings::DEFAULT
                },
            ];
            for setting in &cube_settings {
                if let Err(err) = CubeRoutine::prepare(&hw, &stage, setting, None, false) {
                    assert!(
                        !err.is_broken(),
                        "{name} returned Broken decline on cube dual contraction: {err:?}"
                    );
                }
            }
            let hc_setting = HypercubeCompositionSettings {
                dual_contract: Some(HypercubeDualContractSettings::LastArrivalUnstaged {
                    microkernel: HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT,
                    cubes_along_steps_count: NonZeroUsize::new(4).unwrap(),
                }),
                ..HypercubeCompositionSettings::DEFAULT
            };
            if let Err(err) = HypercubeRoutine::prepare(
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
                PreparedStage::prepare(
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
