//! Pure launch preparer ([`DualContractGradPreparer`]) for unit, plane, cube, and hypercube
//! recomputed-probability adjoint dual-contraction stages.

use core::num::NonZeroUsize;

use cubecl::features::AtomicUsage;
use cubecl::ir::Type;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder, UnitCube};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Levels, Partitioning};
use cubek_microkernel::dual_contract::{B, G, KV, Q, S};
use cubek_microkernel::dual_contract_grad::col_grad::cube::{
    CubeColGradMicrokernel, CubeColGradMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::col_grad::hypercube::{
    HypercubeColGradMicrokernel, HypercubeColGradMicrokernelSettings, RowGradMeeting,
};
use cubek_microkernel::dual_contract_grad::col_grad::plane::{
    PlaneColGradMicrokernel, PlaneColGradMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::col_grad::unit::{
    UnitColGradMicrokernel, UnitColGradMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::row_grad::cube::{
    CubeRowGradMicrokernel, CubeRowGradMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::row_grad::plane::{
    PlaneRowGradMicrokernel, PlaneRowGradMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::row_grad::unit::{
    UnitRowGradMicrokernel, UnitRowGradMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::{
    DualContractGradOperand, DualContractGradOperands, DualContractGradWorkItem,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use super::estimate::{ColGradElement, WalkCount, WalkSharing};
use super::specs::{
    DUAL_CONTRACT_GRAD_NO_ATOMIC_ADD, DUAL_CONTRACT_GRAD_ONE_HEAD_GROUP, DualContractGradRole,
    DualContractGradSpecs,
};
use super::stages::WalkStages;
use crate::launch::bind_meta::{DualContractGradBindMeta, StageBindMeta};
use crate::planning::{
    ContractMicrokernel, CubeDualContractGradKind, CubeDualContractGradNode,
    HypercubeDualContractGradNode, MicrokernelNode, PlaneDualContractGradKind,
    PlaneDualContractGradNode, StagePlan, UnitDualContractGradKind, UnitDualContractGradNode,
};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::settings::{
    CubeCompositionSettings, CubeDualContractGradSettings, HypercubeCompositionSettings,
    HypercubeDualContractGradSettings, PlaneCompositionSettings, PlaneDualContractGradSettings,
    PlaneStageSettings, UnitCompositionSettings, UnitDualContractGradSettings,
};

const UNSUPPORTED_DUAL_GRAD_SETTINGS: &str =
    "dual-contraction-grad settings variant does not match the stage role or scope";
const UNSUPPORTED_DUAL_GRAD_SETTINGS_DECLINE: Decline = Decline::Unserved {
    why: UNSUPPORTED_DUAL_GRAD_SETTINGS,
};
const DEFAULT_PLANE_COUNT: NonZeroUsize = NonZeroUsize::MIN.saturating_add(1);

/// Pure launch preparer for recomputed-probability adjoint dual-contraction stages (`RowGrad`,
/// `ColGrad`, and `JointGrad`) across unit, plane, cube, and hypercube scopes.
pub struct DualContractGradPreparer;

impl DualContractGradPreparer {
    /// Lists baseline unit-scope settings for `specs` on `hw`.
    pub fn unit_settings(
        _hw: &Hardware,
        specs: &DualContractGradSpecs,
    ) -> Vec<UnitCompositionSettings> {
        let wrap = |grad| UnitCompositionSettings {
            dual_contract_grad: Some(grad),
            ..UnitCompositionSettings::DEFAULT
        };
        match specs.role {
            DualContractGradRole::Row => vec![wrap(UnitDualContractGradSettings::Row {
                microkernel: UnitRowGradMicrokernelSettings::DEFAULT,
                plane_count: DEFAULT_PLANE_COUNT,
            })],
            DualContractGradRole::Col => vec![wrap(UnitDualContractGradSettings::Col {
                microkernel: UnitColGradMicrokernelSettings::DEFAULT,
                plane_count: DEFAULT_PLANE_COUNT,
            })],
            DualContractGradRole::Joint => Vec::new(),
        }
    }

    /// Lists baseline plane-scope settings for `specs` on `hw`.
    pub fn plane_settings(
        hw: &Hardware,
        specs: &DualContractGradSpecs,
    ) -> Vec<PlaneCompositionSettings> {
        if hw.plane_dim().is_err() {
            return Vec::new();
        }
        let wrap = |grad| PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::DualContractGrad(grad)),
            ..PlaneCompositionSettings::DEFAULT
        };
        match specs.role {
            DualContractGradRole::Row => vec![wrap(PlaneDualContractGradSettings::Row {
                microkernel: PlaneRowGradMicrokernelSettings::DEFAULT,
                plane_count: DEFAULT_PLANE_COUNT,
                pipelining: Pipelining::SINGLE,
            })],
            DualContractGradRole::Col => vec![wrap(PlaneDualContractGradSettings::Col {
                microkernel: PlaneColGradMicrokernelSettings::DEFAULT,
                plane_count: DEFAULT_PLANE_COUNT,
                pipelining: Pipelining::SINGLE,
            })],
            DualContractGradRole::Joint => Vec::new(),
        }
    }

    /// Lists baseline cube-scope settings for `specs` on `hw`.
    pub fn cube_settings(
        hw: &Hardware,
        specs: &DualContractGradSpecs,
    ) -> Vec<CubeCompositionSettings> {
        if hw.plane_dim().is_err() {
            return Vec::new();
        }
        let wrap = |grad| CubeCompositionSettings {
            dual_contract_grad: Some(grad),
            ..CubeCompositionSettings::DEFAULT
        };
        match specs.role {
            DualContractGradRole::Row => vec![wrap(CubeDualContractGradSettings::Row {
                microkernel: CubeRowGradMicrokernelSettings::DEFAULT,
                pipelining: Pipelining::SINGLE,
            })],
            DualContractGradRole::Col => {
                let apart = (specs.group_count > 1 && supports_f32_atomic_add(hw)).then_some(true);
                core::iter::once(false)
                    .chain(apart)
                    .map(|heads_apart| {
                        wrap(CubeDualContractGradSettings::Col {
                            microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                            pipelining: Pipelining::SINGLE,
                            heads_apart,
                        })
                    })
                    .collect()
            }
            DualContractGradRole::Joint => Vec::new(),
        }
    }

    /// Lists baseline hypercube-scope settings for `specs` on `hw`.
    pub fn hypercube_settings(
        hw: &Hardware,
        specs: &DualContractGradSpecs,
    ) -> Vec<HypercubeCompositionSettings> {
        if specs.role != DualContractGradRole::Joint
            || hw.plane_dim().is_err()
            || !supports_f32_atomic_add(hw)
        {
            return Vec::new();
        }
        let apart = (specs.group_count > 1).then_some(true);
        HypercubeColGradMicrokernel::settings(hw)
            .into_iter()
            .flat_map(|microkernel| {
                core::iter::once(false)
                    .chain(apart)
                    .map(move |heads_apart| HypercubeCompositionSettings {
                        dual_contract_grad: Some(HypercubeDualContractGradSettings {
                            microkernel,
                            pipelining: Pipelining::SINGLE,
                            heads_apart,
                        }),
                        ..HypercubeCompositionSettings::DEFAULT
                    })
            })
            .collect()
    }

    /// Prepares a unit-scope adjoint dual-contraction stage (`RowGrad` or `ColGrad`) on `hw`.
    pub fn prepare_unit(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractGradSpecs,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let selected = match (specs.role, settings.dual_contract_grad) {
            (DualContractGradRole::Row, None) => UnitDualContractGradSettings::Row {
                microkernel: UnitRowGradMicrokernelSettings::DEFAULT,
                plane_count: DEFAULT_PLANE_COUNT,
            },
            (DualContractGradRole::Col, None) => UnitDualContractGradSettings::Col {
                microkernel: UnitColGradMicrokernelSettings::DEFAULT,
                plane_count: DEFAULT_PLANE_COUNT,
            },
            (DualContractGradRole::Row, Some(s @ UnitDualContractGradSettings::Row { .. }))
            | (DualContractGradRole::Col, Some(s @ UnitDualContractGradSettings::Col { .. })) => s,
            _ => return Err(UNSUPPORTED_DUAL_GRAD_SETTINGS_DECLINE),
        };
        let item = specs.work_item();
        let unit_node = |kind| {
            MicrokernelNode::Contract(ContractMicrokernel::UnitDualGrad(Box::new(
                UnitDualContractGradNode {
                    kind,
                    visibility: specs.visibility,
                },
            )))
        };
        match selected {
            UnitDualContractGradSettings::Row {
                microkernel: mk_settings,
                plane_count,
            } => {
                let microkernel = UnitRowGradMicrokernel::best(hw, &item, &mk_settings)?;
                let (cube, resources) = unit_cube(hw, plane_count);
                let partitioning =
                    unit_partitioning(specs, microkernel.tiling(), &[Q, G, B, KV], cube);
                let grid =
                    StageExtractor::grid_for_contract(hw, &partitioning, resources, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let count = WalkCount::row_walk(
                    specs,
                    &partitioning,
                    ComputeScope::Unit,
                    microkernel.seq_kv(),
                );
                finalize_grad_stage(
                    hw,
                    stage,
                    specs,
                    Scope::Unit,
                    partitioning,
                    grid,
                    resources,
                    widths,
                    false,
                    false,
                    (microkernel.seq_q(), microkernel.seq_kv()),
                    unit_node(UnitDualContractGradKind::RowGrad(microkernel)),
                    microkernel,
                    &item,
                    count,
                    contract,
                    include_estimate,
                )
            }
            UnitDualContractGradSettings::Col {
                microkernel: mk_settings,
                plane_count,
            } => {
                let microkernel = UnitColGradMicrokernel::best(hw, &item, &mk_settings)?;
                let (cube, resources) = unit_cube(hw, plane_count);
                let partitioning =
                    unit_partitioning(specs, microkernel.tiling(), &[S, B, KV], cube);
                let grid =
                    StageExtractor::grid_for_contract(hw, &partitioning, resources, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let count = WalkCount::col_walk(
                    specs,
                    &partitioning,
                    ComputeScope::Unit,
                    microkernel.seq_q(),
                    ColGradElement::Stored,
                );
                finalize_grad_stage(
                    hw,
                    stage,
                    specs,
                    Scope::Unit,
                    partitioning,
                    grid,
                    resources,
                    widths,
                    false,
                    false,
                    (microkernel.seq_q(), microkernel.seq_kv()),
                    unit_node(UnitDualContractGradKind::ColGrad(microkernel)),
                    microkernel,
                    &item,
                    count,
                    contract,
                    include_estimate,
                )
            }
        }
    }

    /// Prepares a plane-scope fragment adjoint dual-contraction stage (`RowGrad` or `ColGrad`) on
    /// `hw`.
    pub fn prepare_plane(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractGradSpecs,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let selected = match (specs.role, settings.dual_contract_grad()) {
            (DualContractGradRole::Row, None) => PlaneDualContractGradSettings::Row {
                microkernel: PlaneRowGradMicrokernelSettings::DEFAULT,
                plane_count: DEFAULT_PLANE_COUNT,
                pipelining: Pipelining::SINGLE,
            },
            (DualContractGradRole::Col, None) => PlaneDualContractGradSettings::Col {
                microkernel: PlaneColGradMicrokernelSettings::DEFAULT,
                plane_count: DEFAULT_PLANE_COUNT,
                pipelining: Pipelining::SINGLE,
            },
            (DualContractGradRole::Row, Some(s @ PlaneDualContractGradSettings::Row { .. }))
            | (DualContractGradRole::Col, Some(s @ PlaneDualContractGradSettings::Col { .. })) => s,
            _ => return Err(UNSUPPORTED_DUAL_GRAD_SETTINGS_DECLINE),
        };
        let item = specs.work_item();
        let plane_node = |kind, pipelining, plane_count| {
            MicrokernelNode::Contract(ContractMicrokernel::PlaneDualGrad(Box::new(
                PlaneDualContractGradNode {
                    kind,
                    pipelining,
                    plane_count,
                    visibility: specs.visibility,
                },
            )))
        };
        match selected {
            PlaneDualContractGradSettings::Row {
                microkernel: mk_settings,
                plane_count,
                pipelining,
            } => {
                let microkernel = PlaneRowGradMicrokernel::best(hw, &item, &mk_settings)?;
                let planes = plane_count.get();
                let partitioning =
                    plane_partitioning(specs, microkernel.tiling(), &[Q, G, B, KV], Q, planes);
                let (grid, resources, ring) = WalkStages {
                    stage: specs.stage_operands(S, microkernel.seq_kv()),
                    pipelining,
                    copy_count: planes,
                    window_bytes: microkernel.window_bytes(&item),
                    body_bytes: 0,
                }
                .grid(hw, &partitioning, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let count = WalkCount::row_walk(
                    specs,
                    &partitioning,
                    ComputeScope::Plane,
                    microkernel.seq_kv(),
                )
                .staged(
                    &ring,
                    WalkSharing::row_walk(1, microkernel.walk_bytes(&item)),
                );
                finalize_grad_stage(
                    hw,
                    stage,
                    specs,
                    Scope::Plane,
                    partitioning,
                    grid,
                    resources,
                    widths,
                    false,
                    false,
                    (microkernel.seq_q(), microkernel.seq_kv()),
                    plane_node(
                        PlaneDualContractGradKind::RowGrad(Box::new(microkernel)),
                        ring,
                        planes,
                    ),
                    microkernel,
                    &item,
                    count,
                    contract,
                    include_estimate,
                )
            }
            PlaneDualContractGradSettings::Col {
                microkernel: mk_settings,
                plane_count,
                pipelining,
            } => {
                let microkernel = PlaneColGradMicrokernel::best(hw, &item, &mk_settings)?;
                let planes = plane_count.get();
                let partitioning =
                    plane_partitioning(specs, microkernel.tiling(), &[S, B, KV], S, planes);
                let (grid, resources, ring) = WalkStages {
                    stage: specs.stage_operands(Q, microkernel.seq_q()),
                    pipelining,
                    copy_count: planes,
                    window_bytes: microkernel.window_bytes(&item),
                    body_bytes: 0,
                }
                .grid(hw, &partitioning, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let count = WalkCount::col_walk(
                    specs,
                    &partitioning,
                    ComputeScope::Plane,
                    microkernel.seq_q(),
                    ColGradElement::Stored,
                )
                .staged(
                    &ring,
                    WalkSharing::col_walk(1, microkernel.walk_bytes(&item)),
                );
                finalize_grad_stage(
                    hw,
                    stage,
                    specs,
                    Scope::Plane,
                    partitioning,
                    grid,
                    resources,
                    widths,
                    false,
                    false,
                    (microkernel.seq_q(), microkernel.seq_kv()),
                    plane_node(
                        PlaneDualContractGradKind::ColGrad(Box::new(microkernel)),
                        ring,
                        planes,
                    ),
                    microkernel,
                    &item,
                    count,
                    contract,
                    include_estimate,
                )
            }
        }
    }

    /// Prepares a cube-scope staged adjoint dual-contraction stage (`RowGrad` or `ColGrad`) on
    /// `hw`.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractGradSpecs,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let selected = match (specs.role, settings.dual_contract_grad) {
            (DualContractGradRole::Row, None) => CubeDualContractGradSettings::Row {
                microkernel: CubeRowGradMicrokernelSettings::DEFAULT,
                pipelining: Pipelining::SINGLE,
            },
            (DualContractGradRole::Col, None) => CubeDualContractGradSettings::Col {
                microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                pipelining: Pipelining::SINGLE,
                heads_apart: false,
            },
            (DualContractGradRole::Row, Some(s @ CubeDualContractGradSettings::Row { .. }))
            | (DualContractGradRole::Col, Some(s @ CubeDualContractGradSettings::Col { .. })) => s,
            _ => return Err(UNSUPPORTED_DUAL_GRAD_SETTINGS_DECLINE),
        };
        let item = specs.work_item();
        let cube_node = |kind, pipelining| {
            MicrokernelNode::Contract(ContractMicrokernel::CubeDualGrad(Box::new(
                CubeDualContractGradNode {
                    kind,
                    pipelining,
                    visibility: specs.visibility,
                },
            )))
        };
        match selected {
            CubeDualContractGradSettings::Row {
                microkernel: mk_settings,
                pipelining,
            } => {
                let microkernel = CubeRowGradMicrokernel::best(hw, &item, &mk_settings)?;
                let cubes = microkernel.tiling().cubes(&[Q, G]);
                let cubes = match specs.visibility.is_causal() {
                    true => cubes.reversed(Q),
                    false => cubes,
                };
                let partitioning = batched_cube_partitioning(specs, cubes);
                let (grid, resources, ring) = WalkStages {
                    stage: specs.stage_operands(S, microkernel.seq_kv()),
                    pipelining,
                    copy_count: 1,
                    window_bytes: microkernel.window_bytes(&item),
                    body_bytes: 0,
                }
                .grid(hw, &partitioning, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let count = WalkCount::row_walk(
                    specs,
                    &partitioning,
                    ComputeScope::Cube,
                    microkernel.seq_kv(),
                )
                .staged(
                    &ring,
                    WalkSharing::row_walk(microkernel.plane_count(), microkernel.walk_bytes(&item)),
                );
                finalize_grad_stage(
                    hw,
                    stage,
                    specs,
                    Scope::Cube,
                    partitioning,
                    grid,
                    resources,
                    widths,
                    false,
                    false,
                    (microkernel.seq_q(), microkernel.seq_kv()),
                    cube_node(
                        CubeDualContractGradKind::RowGrad(Box::new(microkernel)),
                        ring,
                    ),
                    microkernel,
                    &item,
                    count,
                    contract,
                    include_estimate,
                )
            }
            CubeDualContractGradSettings::Col {
                microkernel: mk_settings,
                pipelining,
                heads_apart,
            } => {
                if heads_apart && !supports_f32_atomic_add(hw) {
                    return Err(DUAL_CONTRACT_GRAD_NO_ATOMIC_ADD);
                }
                let microkernel = CubeColGradMicrokernel::best(hw, &item, &mk_settings)?;
                let cubes = col_cubes(microkernel.tiling(), specs.group_count, heads_apart)?;
                let partitioning = batched_cube_partitioning(specs, cubes);
                let (grid, resources, ring) = WalkStages {
                    stage: specs.stage_operands(Q, microkernel.seq_q()),
                    pipelining,
                    copy_count: 1,
                    window_bytes: microkernel.window_bytes(&item),
                    body_bytes: 0,
                }
                .grid(hw, &partitioning, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let widths = match heads_apart {
                    true => cap_sum_widths(
                        hw,
                        widths,
                        &[
                            DualContractGradOperand::Rhs0Grad,
                            DualContractGradOperand::Rhs1Grad,
                        ],
                    ),
                    false => widths,
                };
                let written = match heads_apart {
                    true => ColGradElement::Summed,
                    false => ColGradElement::Stored,
                };
                let count =
                    cube_col_walk_count(specs, &partitioning, &microkernel, &ring, written, 0, 0);
                finalize_grad_stage(
                    hw,
                    stage,
                    specs,
                    Scope::Cube,
                    partitioning,
                    grid,
                    resources,
                    widths,
                    heads_apart,
                    false,
                    (microkernel.seq_q(), microkernel.seq_kv()),
                    cube_node(
                        CubeDualContractGradKind::ColGrad {
                            microkernel: Box::new(microkernel),
                            atomic_sum: heads_apart,
                        },
                        ring,
                    ),
                    microkernel,
                    &item,
                    count,
                    contract,
                    include_estimate,
                )
            }
        }
    }

    /// Prepares a hypercube-scope joint adjoint dual-contraction stage (`JointGrad`) on `hw`.
    pub fn prepare_hypercube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractGradSpecs,
        settings: &HypercubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.role != DualContractGradRole::Joint {
            return Err(UNSUPPORTED_DUAL_GRAD_SETTINGS_DECLINE);
        }
        let (mk_settings, pipelining, heads_apart) = match settings.dual_contract_grad {
            None => (
                HypercubeColGradMicrokernelSettings::DEFAULT,
                Pipelining::SINGLE,
                false,
            ),
            Some(HypercubeDualContractGradSettings {
                microkernel,
                pipelining,
                heads_apart,
            }) => (microkernel, pipelining, heads_apart),
        };
        if !supports_f32_atomic_add(hw) {
            return Err(DUAL_CONTRACT_GRAD_NO_ATOMIC_ADD);
        }
        let item = specs.work_item();
        let microkernel = HypercubeColGradMicrokernel::best(hw, &item, &mk_settings)?;
        let cubes = col_cubes(microkernel.tiling(), specs.group_count, heads_apart)?;
        let partitioning = batched_cube_partitioning(specs, cubes);
        let (grid, resources, ring) = WalkStages {
            stage: specs.stage_operands(Q, microkernel.seq_q()),
            pipelining,
            copy_count: 1,
            window_bytes: microkernel.window_bytes(&item),
            body_bytes: microkernel.share_bytes(&item),
        }
        .grid(hw, &partitioning, contract)?;
        let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
        let capped_ops: &[DualContractGradOperand] = match heads_apart {
            true => &[
                DualContractGradOperand::LhsGrad,
                DualContractGradOperand::Rhs0Grad,
                DualContractGradOperand::Rhs1Grad,
            ],
            false => &[DualContractGradOperand::LhsGrad],
        };
        let widths = cap_sum_widths(hw, widths, capped_ops);
        let written = match heads_apart {
            true => ColGradElement::Summed,
            false => ColGradElement::Stored,
        };
        let drain_atomics = match microkernel.meeting() {
            RowGradMeeting::SharedMemory => {
                (microkernel.plane_count() * microkernel.seq_q() * item.head_dim) as u64
            }
            RowGradMeeting::Apart => 0,
        };
        let count = cube_col_walk_count(
            specs,
            &partitioning,
            &microkernel.cube(),
            &ring,
            written,
            microkernel.share_bytes(&item) as u64,
            drain_atomics,
        )
        .adding_row_gradient();
        let node = MicrokernelNode::Contract(ContractMicrokernel::HypercubeDualGrad(Box::new(
            HypercubeDualContractGradNode {
                microkernel,
                pipelining: ring,
                visibility: specs.visibility,
                atomic_kv: heads_apart,
            },
        )));
        finalize_grad_stage(
            hw,
            stage,
            specs,
            Scope::Hypercube,
            partitioning,
            grid,
            resources,
            widths,
            heads_apart,
            true,
            (microkernel.seq_q(), microkernel.seq_kv()),
            node,
            microkernel,
            &item,
            count,
            contract,
            include_estimate,
        )
    }
}

fn unit_partitioning(
    specs: &DualContractGradSpecs,
    tiling: Levels,
    dims: &[cubecl::tile::Dimension],
    cube: UnitCube,
) -> Partitioning {
    Partitioning::new(specs.space(), tiling.launch_units(dims, cube).build())
}

fn plane_partitioning(
    specs: &DualContractGradSpecs,
    tiling: Levels,
    dims: &[cubecl::tile::Dimension],
    plane_dim: cubecl::tile::Dimension,
    planes: usize,
) -> Partitioning {
    Partitioning::new(
        specs.space(),
        tiling
            .launch_planes(
                dims,
                PlaneOrder::new(&[(plane_dim, planes)], CubeOrder::RowMajor),
            )
            .build(),
    )
}

fn batched_cube_partitioning(specs: &DualContractGradSpecs, cubes: Levels) -> Partitioning {
    Partitioning::new(specs.space(), cubes.batches(&[B, KV]).build())
}

fn supports_f32_atomic_add(hw: &Hardware) -> bool {
    hw.properties
        .atomic_type_usage(Type::atomic(DualContractGradSpecs::SUM))
        .contains(AtomicUsage::Add)
}

fn col_cubes(tiling: Levels, group: usize, heads_apart: bool) -> Result<Levels, Decline> {
    if !heads_apart {
        return Ok(tiling.cubes(&[S]));
    }
    match group > 1 {
        true => Ok(tiling.cubes(&[S, G]).across(G, group)),
        false => Err(DUAL_CONTRACT_GRAD_ONE_HEAD_GROUP),
    }
}

fn unit_cube(hw: &Hardware, planes: NonZeroUsize) -> (UnitCube, CubeResources) {
    let plane_count = planes.get();
    let plane_width = (hw.properties.hardware.max_units_per_cube / plane_count as u32)
        .min(hw.dispatch_plane_size())
        .max(1);
    (
        UnitCube {
            plane_unit_count: plane_width as usize,
            plane_count,
        },
        CubeResources {
            plane_width,
            shared_memory: 0,
        },
    )
}

fn settle_grad_widths<M>(
    hw: &Hardware,
    specs: &DualContractGradSpecs,
    microkernel: &M,
    partitioning: &Partitioning,
) -> DualContractGradOperands<usize>
where
    M: Microkernel<
            WorkItem = DualContractGradWorkItem,
            Operand = DualContractGradOperand,
            CubeSpace = (),
        >,
{
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&(), &mut vectorization);
    let elements = specs.elements();
    for operand in DualContractGradOperand::ALL {
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: specs.elem_alignments.get(operand),
        });
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: ElemAlignment::at_start(
                specs.start_bytes.get(operand),
                elements.get(operand).size(),
            ),
        });
        if partitioning.overhangs(operand.innermost()) {
            vectorization.require(VectorRequirement::masked(
                operand,
                partitioning.space(),
                operand.innermost(),
            ));
        }
    }
    elements.map(|operand, &element| vectorization.width(operand, |_| hw.vector_ceiling(element)))
}

fn cap_sum_widths(
    hw: &Hardware,
    widths: DualContractGradOperands<usize>,
    operands: &[DualContractGradOperand],
) -> DualContractGradOperands<usize> {
    let sum_ceiling = hw.vector_ceiling(DualContractGradSpecs::SUM);
    widths.map(|operand, &width| match operands.contains(&operand) {
        true => width.min(sum_ceiling),
        false => width,
    })
}

fn cube_col_walk_count(
    specs: &DualContractGradSpecs,
    partitioning: &Partitioning,
    microkernel: &CubeColGradMicrokernel,
    ring: &Pipelining,
    written: ColGradElement,
    extra_window_bytes: u64,
    drain_atomics: u64,
) -> WalkCount {
    let planes = microkernel.plane_count();
    let windows = microkernel.walk_bytes(&specs.work_item());
    let base_sharing = WalkSharing::col_walk(planes, windows);
    let sharing = WalkSharing {
        window_bytes: base_sharing.window_bytes + extra_window_bytes,
        drain_atomic_count: drain_atomics,
        ..base_sharing
    };
    let count = WalkCount::col_walk(
        specs,
        partitioning,
        ComputeScope::Cube,
        microkernel.seq_q(),
        written,
    )
    .staged(ring, sharing);
    let reads = count
        .reads
        .into_iter()
        .map(|read| super::estimate::WalkStream {
            mover_count: match read.operand {
                DualContractGradOperand::Logsumexp | DualContractGradOperand::RowDot => {
                    planes as u64
                }
                _ => read.mover_count,
            },
            ..read
        })
        .collect();
    WalkCount { reads, ..count }
}

#[allow(clippy::too_many_arguments, reason = "shared adjoint stage finalizer")]
fn finalize_grad_stage<M>(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &DualContractGradSpecs,
    scope: Scope,
    partitioning: Partitioning,
    grid: cubek_std::routine::Grid,
    resources: CubeResources,
    widths: DualContractGradOperands<usize>,
    atomic_kv: bool,
    atomic_q: bool,
    (row_block_count, step_block_count): (usize, usize),
    node: MicrokernelNode,
    microkernel: M,
    item: &DualContractGradWorkItem,
    count: WalkCount,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline>
where
    M: Microkernel<WorkItem = DualContractGradWorkItem, CubeSpace = ()>,
{
    let out_elem = match atomic_kv {
        true => DualContractGradSpecs::SUM,
        false => specs.element,
    };
    let meta = DualContractGradBindMeta {
        widths,
        kernel_elements: [
            DualContractGradSpecs::SUM,
            specs.element,
            specs.element,
            out_elem,
        ],
        atomic_kv,
        atomic_q,
        row_block_count,
        step_block_count,
    };
    let compiled = StageExtractor::with_dynamic_dims(&partitioning, &[B, KV, Q, S]);
    let out_elem_size_bytes = meta.kernel_elements[3].size().max(1);
    StageExtractor::new(stage).finalize_prepared_grid(
        hw,
        contract,
        include_estimate,
        grid,
        StageLaunch {
            scope,
            partitioning,
            resources,
            lane_count: 1,
            output_element_count: specs.primary_output_element_count(),
            out_elem_size_bytes,
            supports_sink: false,
            workspace_layout: None,
        },
        &[],
        node,
        StageBlueprintMeta {
            compiled_partitioning: Some(compiled),
            bind_meta: Some(Box::new(StageBindMeta::DualContractGrad(Box::new(meta)))),
            ..StageBlueprintMeta::default()
        },
        |grid, est| {
            microkernel.estimate(item, &(), grid.planes(), est);
            let (demand, staging) = count.to_work_and_staging(specs, est.cubes);
            est.demand = Some(demand);
            est.staging = Some(staging);
        },
    )
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroUsize;

    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::stage::Pipelining;
    use cubecl::tile::{Monoid, Semiring, Space};
    use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S};
    use cubek_microkernel::dual_contract_grad::col_grad::cube::CubeColGradMicrokernelSettings;
    use cubek_microkernel::dual_contract_grad::col_grad::plane::PlaneColGradMicrokernelSettings;
    use cubek_microkernel::dual_contract_grad::row_grad::cube::CubeRowGradMicrokernelSettings;
    use cubek_microkernel::dual_contract_grad::row_grad::plane::PlaneRowGradMicrokernelSettings;
    use cubek_std::band::{BandAnchor, BandVisibility};
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;

    use crate::launch::prepared::PreparedLaunch;
    use crate::plan::ExecutionPlan;
    use crate::planning::{
        ContractMicrokernel, CubeDualContractGradKind, MicrokernelNode, StagePlan,
    };
    use crate::prepare::dual_contract_grad::specs::DualContractGradRole;
    use crate::prepare::dual_contract_grad::{DualContractGradPreparer, DualContractGradSpecs};
    use crate::prepare::stage::StagePreparer;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::routines::{CubeRoutine, HypercubeRoutine, PlaneRoutine, UnitRoutine};
    use crate::settings::{
        CubeCompositionSettings, CubeDualContractGradSettings, HypercubeCompositionSettings,
        PlaneCompositionSettings, PlaneDualContractGradSettings, PlaneStageSettings, ScopeSettings,
        UnitCompositionSettings,
    };

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn build_backward_stage(
        hw: &cubek_std::Hardware,
        role: DualContractGradRole,
        elem: ElemType,
        group: usize,
        visibility: BandVisibility,
    ) -> StagePlan {
        let mut pc = ProblemComposition::new(Space::new(&[
            (B, 2),
            (KV, 4),
            (G, group),
            (Q, 64),
            (S, 64),
            (D, 64),
            (DV, 64),
        ]));
        let q = pc.input(&[B, KV, G, Q, D]);
        let k = pc.input(&[B, KV, S, D]);
        let v = pc.input(&[B, KV, S, DV]);
        let d_o = pc.input(&[B, KV, G, Q, DV]);
        let lse = pc.input(&[B, KV, G, Q]);
        let scale = pc.scalar();

        let raw_scores = pc.contract(q, k, Semiring::SumProd, &[D]);
        let scaled = pc.map(MapOp::Mul, &[raw_scores, scale]);
        let masked = match visibility {
            BandVisibility::All => scaled,
            vis => pc.map(
                MapOp::BandMask {
                    visibility: vis,
                    has_external_mask: false,
                    has_lengths: false,
                },
                &[scaled],
            ),
        };
        let shifted = pc.map(MapOp::Sub, &[masked, lse]);
        let p = pc.map(MapOp::Exp2, &[shifted]);
        let d_p = pc.contract(d_o, v, Semiring::SumProd, &[DV]);

        let mut bindings = vec![
            OperandBindingSpec::plain(q, elem).with_inner_dim(D),
            OperandBindingSpec::plain(k, elem).with_inner_dim(D),
            OperandBindingSpec::plain(v, elem).with_inner_dim(DV),
            OperandBindingSpec::plain(d_o, elem).with_inner_dim(DV),
            OperandBindingSpec::plain(lse, F32),
        ];

        let delta = match role {
            DualContractGradRole::Row => {
                // Fused row_dot: Map(Mul) -> Reduce(Sum) inside the same stage.
                let o = pc.input(&[B, KV, G, Q, DV]);
                bindings.push(OperandBindingSpec::plain(o, elem).with_inner_dim(DV));
                let prod = pc.map(MapOp::Mul, &[o, d_o]);
                pc.reduce(prod, Monoid::Sum, &[DV])
            }
            DualContractGradRole::Col | DualContractGradRole::Joint => {
                let d = pc.input(&[B, KV, G, Q]);
                bindings.push(OperandBindingSpec::plain(d, F32));
                d
            }
        };

        let centered = pc.map(MapOp::Sub, &[d_p, delta]);
        let d_s_raw = pc.map(MapOp::Mul, &[p, centered]);
        let d_s = pc.map(MapOp::Mul, &[d_s_raw, scale]);

        match role {
            DualContractGradRole::Row => {
                let d_q = pc.contract(d_s, k, Semiring::SumProd, &[S]);
                pc.output(d_q);
                bindings.push(OperandBindingSpec::plain(d_q, elem).with_inner_dim(D));
            }
            DualContractGradRole::Col => {
                let d_k = pc.contract(d_s, q, Semiring::SumProd, &[G, Q]);
                let d_v = pc.contract(p, d_o, Semiring::SumProd, &[G, Q]);
                pc.output(d_k).output(d_v);
                bindings.push(OperandBindingSpec::plain(d_k, elem).with_inner_dim(D));
                bindings.push(OperandBindingSpec::plain(d_v, elem).with_inner_dim(DV));
            }
            DualContractGradRole::Joint => {
                let d_k = pc.contract(d_s, q, Semiring::SumProd, &[G, Q]);
                let d_v = pc.contract(p, d_o, Semiring::SumProd, &[G, Q]);
                let d_q = pc.contract(d_s, k, Semiring::SumProd, &[S]);
                pc.output(d_k).output(d_v).output(d_q);
                bindings.push(OperandBindingSpec::plain(d_k, elem).with_inner_dim(D));
                bindings.push(OperandBindingSpec::plain(d_v, elem).with_inner_dim(DV));
                bindings.push(OperandBindingSpec::plain(d_q, elem).with_inner_dim(D));
            }
        }

        let plan = ExecutionPlan::plan(hw, pc, &bindings).expect("backward plan compiles");
        assert_eq!(
            plan.stages().len(),
            1,
            "backward role {role:?} must fuse to 1 stage"
        );
        plan.stages()[0].clone()
    }

    #[test]
    fn structural_topology_resolves_row_grad_col_grad_and_joint_grad() {
        let h100 = devices::h100();
        let causal = BandVisibility::Causal {
            anchor: BandAnchor::Last,
        };

        let row_stage = build_backward_stage(&h100, DualContractGradRole::Row, F16, 2, causal);
        let row_specs = DualContractGradSpecs::extract(&row_stage).expect("extracts RowGrad");
        assert_eq!(row_specs.role, DualContractGradRole::Row);
        assert_eq!(row_specs.visibility, causal);

        let col_stage = build_backward_stage(
            &h100,
            DualContractGradRole::Col,
            F16,
            2,
            BandVisibility::All,
        );
        let col_specs = DualContractGradSpecs::extract(&col_stage).expect("extracts ColGrad");
        assert_eq!(col_specs.role, DualContractGradRole::Col);

        let joint_stage = build_backward_stage(&h100, DualContractGradRole::Joint, F16, 2, causal);
        let joint_specs = DualContractGradSpecs::extract(&joint_stage).expect("extracts JointGrad");
        assert_eq!(joint_specs.role, DualContractGradRole::Joint);
        assert_eq!(joint_specs.visibility, causal);

        // Cube ColGrad with heads_apart sets atomic_sum=true on GQA (group=2).
        let cube_col = CubeRoutine::prepare(
            &h100,
            &col_stage,
            &CubeCompositionSettings {
                dual_contract_grad: Some(CubeDualContractGradSettings::Col {
                    microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                    pipelining: Pipelining::SINGLE,
                    heads_apart: true,
                }),
                ..CubeCompositionSettings::DEFAULT
            },
            None,
            true,
        )
        .expect("cube ColGrad heads_apart prepares on h100");
        assert!(matches!(
            cube_col.blueprint.node_at(0),
            Some(MicrokernelNode::Contract(ContractMicrokernel::CubeDualGrad(node)))
                if matches!(node.kind, CubeDualContractGradKind::ColGrad { atomic_sum: true, .. })
        ));

        // Hypercube JointGrad prepares on h100 for a hardware-listed heads_apart setting.
        let hc_joint = DualContractGradPreparer::hypercube_settings(&h100, &joint_specs)
            .into_iter()
            .filter(|s| s.dual_contract_grad.is_some_and(|d| d.heads_apart))
            .find_map(|s| {
                HypercubeRoutine::prepare(
                    &h100,
                    &joint_stage,
                    &s,
                    WorkspacePolicy::Absent,
                    None,
                    true,
                )
                .ok()
            })
            .expect("at least one listed hypercube JointGrad setting prepares on h100");
        assert!(matches!(
            hc_joint.blueprint.node_at(0),
            Some(MicrokernelNode::Contract(ContractMicrokernel::HypercubeDualGrad(node)))
                if node.atomic_kv
        ));
    }

    #[test]
    fn multi_device_mocked_hardware_declines_cleanly_and_admits_unit_fallback() {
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
            for role in [DualContractGradRole::Row, DualContractGradRole::Col] {
                let stage = build_backward_stage(&hw, role, F32, 2, BandVisibility::All);
                let unit_res = UnitRoutine::prepare(
                    &hw,
                    &stage,
                    &UnitCompositionSettings::DEFAULT,
                    None,
                    true,
                );
                assert!(
                    unit_res.is_ok(),
                    "{name} must admit unit {role:?} fallback: {:?}",
                    unit_res.err()
                );

                let plane_setting = match role {
                    DualContractGradRole::Row => PlaneCompositionSettings {
                        stage: Some(PlaneStageSettings::DualContractGrad(
                            PlaneDualContractGradSettings::Row {
                                microkernel: PlaneRowGradMicrokernelSettings::DEFAULT,
                                plane_count: NonZeroUsize::new(2).unwrap(),
                                pipelining: Pipelining::SINGLE,
                            },
                        )),
                        ..PlaneCompositionSettings::DEFAULT
                    },
                    DualContractGradRole::Col => PlaneCompositionSettings {
                        stage: Some(PlaneStageSettings::DualContractGrad(
                            PlaneDualContractGradSettings::Col {
                                microkernel: PlaneColGradMicrokernelSettings::DEFAULT,
                                plane_count: NonZeroUsize::new(2).unwrap(),
                                pipelining: Pipelining::SINGLE,
                            },
                        )),
                        ..PlaneCompositionSettings::DEFAULT
                    },
                    DualContractGradRole::Joint => unreachable!(),
                };
                if let Err(err) = PlaneRoutine::prepare(&hw, &stage, &plane_setting, None, false) {
                    assert!(
                        !err.is_broken(),
                        "{name} returned Broken on plane {role:?}: {err:?}"
                    );
                }

                let cube_setting = match role {
                    DualContractGradRole::Row => CubeCompositionSettings {
                        dual_contract_grad: Some(CubeDualContractGradSettings::Row {
                            microkernel: CubeRowGradMicrokernelSettings::DEFAULT,
                            pipelining: Pipelining::SINGLE,
                        }),
                        ..CubeCompositionSettings::DEFAULT
                    },
                    DualContractGradRole::Col => CubeCompositionSettings {
                        dual_contract_grad: Some(CubeDualContractGradSettings::Col {
                            microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                            pipelining: Pipelining::SINGLE,
                            heads_apart: false,
                        }),
                        ..CubeCompositionSettings::DEFAULT
                    },
                    DualContractGradRole::Joint => unreachable!(),
                };
                if let Err(err) = CubeRoutine::prepare(&hw, &stage, &cube_setting, None, false) {
                    assert!(
                        !err.is_broken(),
                        "{name} returned Broken on cube {role:?}: {err:?}"
                    );
                }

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
                        .expect("PreparedLaunch unit dual grad"),
                );
                assert!(prepared.dual_contract_grad_meta().is_some());
            }

            let joint_stage = build_backward_stage(
                &hw,
                DualContractGradRole::Joint,
                F32,
                2,
                BandVisibility::All,
            );
            if let Err(err) = HypercubeRoutine::prepare(
                &hw,
                &joint_stage,
                &HypercubeCompositionSettings::DEFAULT,
                WorkspacePolicy::Absent,
                None,
                false,
            ) {
                assert!(
                    !err.is_broken(),
                    "{name} returned Broken on hypercube JointGrad: {err:?}"
                );
            }
        }
    }
}
