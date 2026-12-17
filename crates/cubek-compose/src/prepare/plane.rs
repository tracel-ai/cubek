//! Plane-scope launch preparer ([`PlaneLaunchPreparer`]).

use cubecl::tile::launch::Decline;
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::{Levels, Partitioning};
use cubek_microkernel::rms_norm::plane::{
    PlaneRmsNormMicrokernel, PlaneRmsNormMicrokernelSettings,
};
use cubek_microkernel::rms_norm::{D, R, RmsNormWorkItem};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::compile::{MicrokernelNode, Pattern, RowNormMicrokernel, StagePlan};
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{ReducePreparer, ReduceSpecs};
use crate::prepare::row_ops::{RmsNormSpecs, RowOpLaunch, RowOpPreparer};
use crate::settings::{PlaneCompositionSettings, ScopeSettings};

const DEFAULT_PLANE_COUNTS: [u32; 3] = [4, 1, 8];

const UNSUPPORTED_SCOPE_SETTINGS: &str = "plane launch preparer accepts only plane scope settings";
const UNSUPPORTED_PATTERN: &str =
    "plane launch preparer currently serves reduction and RMS normalization stages";
const ENCODED_STORE_NEEDS_CUBE: &str =
    "plane RMS normalization requires a plain output store; encoded stores require cube scope";
const ZERO_PLANES: &str = "plane composition requires at least one plane per cube";

/// Prepares and estimates plane-scope reduction and RMS normalization stages.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlaneLaunchPreparer {}

impl PlaneLaunchPreparer {
    /// Creates a plane-scope launch preparer.
    pub const fn new() -> Self {
        Self {}
    }
}

impl LaunchPreparer for PlaneLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        match stage.problem.pattern {
            Pattern::RowReduction if ReduceSpecs::is_standalone(stage) => {
                if hw.plane_size().is_err() || ReduceSpecs::extract(stage).is_err() {
                    return Vec::new();
                }
                plane_settings_for(hw, &DEFAULT_PLANE_COUNTS)
            }
            Pattern::RowReduction => {
                if hw.plane_dim().is_err()
                    || !RmsNormSpecs::extract(stage).is_ok_and(|s| s.store == RowStore::Plain)
                {
                    return Vec::new();
                }
                plane_settings_for(hw, &[4, 1, 2, 8])
            }
            Pattern::RadixSelect => {
                if hw.plane_size().is_err() || ReduceSpecs::extract(stage).is_err() {
                    return Vec::new();
                }
                plane_settings_for(hw, &DEFAULT_PLANE_COUNTS)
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
        let ScopeSettings::Plane(plane) = *settings else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SCOPE_SETTINGS,
            });
        };
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        match stage.problem.pattern {
            Pattern::RowReduction => match ReduceSpecs::is_standalone(stage) {
                true => ReducePreparer::prepare_plane(hw, stage, &plane, effective_contract),
                false => prepare_plane_rms_norm(hw, stage, &plane, effective_contract),
            },
            Pattern::RadixSelect => {
                ReducePreparer::prepare_plane(hw, stage, &plane, effective_contract)
            }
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

fn plane_settings_for(hw: &Hardware, counts: &[u32]) -> Vec<ScopeSettings> {
    let max_planes = hw.full_cube_planes().max(1) as u32;
    counts
        .iter()
        .copied()
        .filter(|&count| count <= max_planes)
        .map(|planes_per_cube_count| {
            ScopeSettings::Plane(PlaneCompositionSettings {
                planes_per_cube_count,
                reduction_unroll_count: 1,
            })
        })
        .collect()
}

fn prepare_plane_rms_norm(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &PlaneCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if settings.planes_per_cube_count == 0 {
        return Err(Decline::Unserved { why: ZERO_PLANES });
    }
    let specs = RmsNormSpecs::extract(stage)?;
    if specs.store != RowStore::Plain {
        return Err(Decline::Unserved {
            why: ENCODED_STORE_NEEDS_CUBE,
        });
    }
    let item = specs.widest_width(hw, stage);
    let microkernel = PlaneRmsNormMicrokernel::best(hw, &item, &PlaneRmsNormMicrokernelSettings)?;
    let planes = settings.planes_per_cube_count as usize;
    let levels = Levels::leaf(&[(R, 1), (D, specs.dim_count)])
        .launch_planes(
            &[R, cubek_microkernel::rms_norm::B],
            PlaneOrder::new(&[(R, planes)], CubeOrder::RowMajor),
        )
        .build();
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RmsNormWorkItem {
        lane_count: width,
        ..item
    };
    let rows = partitioning.box_of(ComputeScope::Plane).extent(R) * planes;
    let staging = specs.cube_staging(rows, specs.dim_count);
    RowOpPreparer::finalize(
        hw,
        stage,
        contract,
        RowOpLaunch {
            scope: Scope::Plane,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.lanes() as u32,
                shared_memory: 0,
            },
            lane_count: width,
            element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            include_batch: true,
            store: RowStore::Plain,
        },
        MicrokernelNode::RowNorm(RowNormMicrokernel::PlaneRmsNorm(microkernel)),
        |grid, estimate| {
            estimate.staging = Some(staging);
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}
