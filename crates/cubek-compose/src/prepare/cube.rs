//! Cube-scope launch preparer ([`CubeLaunchPreparer`]).

use core::num::NonZeroUsize;

use cubecl::tile::launch::Decline;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Levels, Partitioning};
use cubek_microkernel::rms_norm::cube::{
    CubeGroupsRmsNormMicrokernel, CubeGroupsRmsNormMicrokernelSettings, CubeRmsNormMicrokernel,
    CubeRmsNormMicrokernelSettings,
};
use cubek_microkernel::rms_norm::plane::PlaneRmsNormMicrokernelSettings;
use cubek_microkernel::rms_norm::{B as RMS_B, R as RMS_R, RmsNormWorkItem};
use cubek_microkernel::row_store::OwnerMemory;
use cubek_microkernel::swiglu::cube::{CubeSwigluMicrokernel, CubeSwigluMicrokernelSettings};
use cubek_microkernel::swiglu::{H as SWIGLU_H, R as SWIGLU_R, SwigluWorkItem};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::compile::{MapMicrokernel, MicrokernelNode, Pattern, RowNormMicrokernel, StagePlan};
use crate::prepare::pool::{PoolPreparer, PoolSpecs};
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{ReducePreparer, ReduceSpecs};
use crate::prepare::row_ops::{RmsNormSpecs, RowOpLaunch, RowOpPreparer, SwigluSpecs};
use crate::settings::{CubeCompositionSettings, CubeRowNormMode, ScopeSettings};

const MAX_REDUCTION_UNROLL_COUNT: u8 = 16;

const UNSUPPORTED_SCOPE_SETTINGS: &str = "cube launch preparer accepts only cube scope settings";
const UNSUPPORTED_PATTERN: &str = "cube launch preparer currently serves reduction, pooling, RMS normalization, and SwiGLU stages";
const UNSUPPORTED_UNROLL_COUNT: &str =
    "cube composition reduction_unroll_count must be between 1 and 16";
const ZERO_PLANES: &str = "cube composition requires at least one compute plane";

/// Prepares and estimates cube-scope reduction, pooling, RMS normalization, and SwiGLU stages.
#[derive(Debug, Default, Clone, Copy)]
pub struct CubeLaunchPreparer {}

impl CubeLaunchPreparer {
    /// Creates a cube-scope launch preparer.
    pub const fn new() -> Self {
        Self {}
    }
}

fn check_unroll_and_planes(settings: &CubeCompositionSettings) -> Result<(), Decline> {
    if settings.reduction_unroll_count == 0
        || settings.reduction_unroll_count > MAX_REDUCTION_UNROLL_COUNT
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNROLL_COUNT,
        });
    }
    if settings.planes_per_cube_count == 0 {
        return Err(Decline::Unserved { why: ZERO_PLANES });
    }
    Ok(())
}

impl LaunchPreparer for CubeLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        match stage.problem.pattern {
            Pattern::RowReduction => {
                if PoolSpecs::extract(stage).is_ok() {
                    return PoolSpecs::default_settings();
                }
                if ReduceSpecs::is_standalone(stage) {
                    if hw.plane_size().is_err() || ReduceSpecs::extract(stage).is_err() {
                        return Vec::new();
                    }
                } else if RmsNormSpecs::extract(stage).is_err() {
                    return Vec::new();
                }
                cube_settings_for(&[4, 1, 2, 8])
            }
            Pattern::RadixSelect => {
                if hw.plane_size().is_err() || ReduceSpecs::extract(stage).is_err() {
                    return Vec::new();
                }
                cube_settings_for(&[4, 1, 2, 8])
            }
            Pattern::Pointwise => {
                if SwigluSpecs::extract(stage).is_err() {
                    return Vec::new();
                }
                cube_settings_for(&[1, 4])
            }
            _ => Vec::new(),
        }
    }

    fn prepare(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        let ScopeSettings::Cube(cube) = *settings else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SCOPE_SETTINGS,
            });
        };
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        match stage.problem.pattern {
            Pattern::RowReduction => match PoolSpecs::extract(stage) {
                Ok(specs) => {
                    PoolPreparer::prepare_cube(hw, stage, &specs, &cube, effective_contract)
                }
                Err(_) if ReduceSpecs::is_standalone(stage) => {
                    ReducePreparer::prepare_cube(hw, stage, &cube, effective_contract)
                }
                Err(_) => prepare_cube_rms_norm(hw, stage, &cube, effective_contract),
            },
            Pattern::RadixSelect => {
                ReducePreparer::prepare_cube(hw, stage, &cube, effective_contract)
            }
            Pattern::Pointwise => prepare_cube_swiglu(hw, stage, &cube, effective_contract),
            _ => Err(Decline::Unserved {
                why: UNSUPPORTED_PATTERN,
            }),
        }
    }

    fn estimate(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
    ) -> Option<KernelEstimate> {
        self.prepare(hw, stage, settings, None).ok()?.estimate
    }
}

fn cube_settings_for(counts: &[u32]) -> Vec<ScopeSettings> {
    counts
        .iter()
        .copied()
        .map(|planes_per_cube_count| {
            ScopeSettings::Cube(CubeCompositionSettings {
                planes_per_cube_count,
                ..CubeCompositionSettings::DEFAULT
            })
        })
        .collect()
}

fn prepare_cube_rms_norm(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &CubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    check_unroll_and_planes(settings)?;
    let specs = RmsNormSpecs::extract(stage)?;
    let item = specs.widest_width(hw, stage);
    let target_planes =
        NonZeroUsize::new(settings.planes_per_cube_count as usize).unwrap_or(NonZeroUsize::MIN);
    let plane_mk_settings = CubeRmsNormMicrokernelSettings {
        plane: PlaneRmsNormMicrokernelSettings,
        planes: target_planes,
    };

    match settings.row_norm {
        CubeRowNormMode::Auto => {
            if let Ok(microkernel) = CubeRmsNormMicrokernel::best(hw, &item, &plane_mk_settings) {
                return finalize_cube_rms_norm(hw, stage, contract, &specs, item, microkernel);
            }
            finalize_cube_groups_rms_norm(hw, stage, contract, &specs, item, settings)
        }
        CubeRowNormMode::Plane => {
            let microkernel = CubeRmsNormMicrokernel::best(hw, &item, &plane_mk_settings)?;
            finalize_cube_rms_norm(hw, stage, contract, &specs, item, microkernel)
        }
        CubeRowNormMode::Groups => {
            finalize_cube_groups_rms_norm(hw, stage, contract, &specs, item, settings)
        }
    }
}

fn finalize_cube_rms_norm(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    specs: &RmsNormSpecs,
    item: RmsNormWorkItem,
    microkernel: CubeRmsNormMicrokernel,
) -> Result<PreparedStage, Decline> {
    let store = specs.store;
    store.runs_on(hw)?;
    let plane_box = [vec![(RMS_R, 1)], store.width_dimensions(microkernel.run())].concat();
    let levels = Levels::leaf(&plane_box)
        .planes(&[(store.cut(), microkernel.planes())])
        .cubes(&[RMS_R])
        .batches(&[RMS_B])
        .build();
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RmsNormWorkItem {
        lane_count: width,
        ..item
    };
    let stage_bytes = store.stage_bytes(specs.dim_count, specs.element);
    let staging = specs.cube_staging(1, microkernel.run());
    RowOpPreparer::finalize(
        hw,
        stage,
        contract,
        RowOpLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.lanes() as u32,
                shared_memory: microkernel.shared_memory() + stage_bytes,
            },
            lane_count: width,
            element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            include_batch: true,
            store,
        },
        MicrokernelNode::RowNorm(RowNormMicrokernel::CubeRmsNorm { microkernel, store }),
        |grid, estimate| {
            estimate.staging = Some(staging);
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

fn finalize_cube_groups_rms_norm(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    specs: &RmsNormSpecs,
    item: RmsNormWorkItem,
    settings: &CubeCompositionSettings,
) -> Result<PreparedStage, Decline> {
    let mk_settings = CubeGroupsRmsNormMicrokernelSettings {
        units: settings
            .units_per_group_count
            .unwrap_or(CubeGroupsRmsNormMicrokernelSettings::DEFAULT.units),
    };
    let microkernel = CubeGroupsRmsNormMicrokernel::best(hw, &item, &mk_settings)?;
    let store = specs.store;
    store.runs_on(hw)?;
    let staged = store.owners_staged(
        hw,
        OwnerMemory {
            staged_elements: specs.dim_count,
            element: specs.element,
            scratch_bytes: microkernel.shared_memory(),
        },
    );
    let max_by_units =
        (hw.properties.hardware.max_units_per_cube as usize / microkernel.units().max(1)).max(1);
    let target_groups =
        NonZeroUsize::new(settings.planes_per_cube_count as usize).unwrap_or(NonZeroUsize::MIN);
    let groups = target_groups.get().min(max_by_units).min(staged).max(1);
    let row_box = [vec![(RMS_R, 1)], store.width_dimensions(specs.dim_count)].concat();
    let levels = Levels::leaf(&row_box)
        .planes(&[(RMS_R, groups)])
        .cubes(&[RMS_R])
        .batches(&[RMS_B])
        .build();
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RmsNormWorkItem {
        lane_count: width,
        ..item
    };
    let rows = partitioning.box_of(ComputeScope::Cube).extent(RMS_R);
    let staging = specs.cube_staging(rows, specs.dim_count);
    let stage_bytes = store.stage_bytes(groups.saturating_mul(specs.dim_count), specs.element);
    RowOpPreparer::finalize(
        hw,
        stage,
        contract,
        RowOpLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.units() as u32,
                shared_memory: groups
                    .saturating_mul(microkernel.shared_memory())
                    .saturating_add(stage_bytes),
            },
            lane_count: width,
            element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            include_batch: true,
            store,
        },
        MicrokernelNode::RowNorm(RowNormMicrokernel::CubeGroupsRmsNorm { microkernel, store }),
        |grid, estimate| {
            estimate.staging = Some(staging);
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

fn prepare_cube_swiglu(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &CubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    check_unroll_and_planes(settings)?;
    let specs = SwigluSpecs::extract(stage)?;
    let item = specs.widest_width(hw, stage);
    let max_cubes_x = hw.properties.hardware.max_cube_count.0.max(1) as usize;
    let groups_to_fit = specs.row_count.div_ceil(max_cubes_x).max(1);
    let max_units = hw.properties.hardware.max_units_per_cube as usize;
    let target_units = settings
        .units_per_group_count
        .unwrap_or(CubeSwigluMicrokernelSettings::DEFAULT.units)
        .get();
    let capped_units = (max_units / groups_to_fit).max(1).min(target_units);
    let mk_settings = CubeSwigluMicrokernelSettings {
        units: NonZeroUsize::new(capped_units).unwrap_or(NonZeroUsize::MIN),
        lines: settings
            .lines_per_unit_count
            .unwrap_or(CubeSwigluMicrokernelSettings::DEFAULT.lines),
    };
    let microkernel = CubeSwigluMicrokernel::best(hw, &item, &mk_settings)?;
    let store = specs.store;
    store.runs_on(hw)?;
    let staged = store.owners_staged(
        hw,
        OwnerMemory {
            staged_elements: microkernel.run(),
            element: specs.element,
            scratch_bytes: 0,
        },
    );
    let groups = (settings.planes_per_cube_count as usize)
        .max(groups_to_fit)
        .min((max_units / microkernel.units().max(1)).max(1))
        .min(staged)
        .max(1);
    let run_box = [
        vec![(SWIGLU_R, 1), (SWIGLU_H, 2)],
        store.width_dimensions(microkernel.run()),
    ]
    .concat();
    let levels = Levels::leaf(&run_box)
        .planes(&[(SWIGLU_R, groups)])
        .cubes(&[SWIGLU_R, store.cut()])
        .build();
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = SwigluWorkItem {
        lane_count: width,
        ..item
    };
    let cube_box = partitioning.box_of(ComputeScope::Cube);
    let staging = specs.cube_staging(&cube_box);
    let stage_bytes = store.stage_bytes(groups.saturating_mul(microkernel.run()), specs.element);
    let element_count = specs.row_count.saturating_mul(specs.dim_count);
    RowOpPreparer::finalize(
        hw,
        stage,
        contract,
        RowOpLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.units() as u32,
                shared_memory: stage_bytes,
            },
            lane_count: width,
            element_count,
            out_elem_size_bytes: specs.out_elem_size_bytes,
            include_batch: false,
            store,
        },
        MicrokernelNode::Map(MapMicrokernel::CubeSwiglu { microkernel, store }),
        |grid, estimate| {
            estimate.staging = Some(staging);
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}
