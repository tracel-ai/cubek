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

/// Pure launch preparer for recomputed-probability adjoint dual-contraction stages (`RowGrad`,
/// `ColGrad`, and `JointGrad`) across unit, plane, cube, and hypercube scopes.
pub(crate) struct DualContractGradPreparer;

impl DualContractGradPreparer {
    /// Lists baseline unit-scope settings for `specs` on `hw`.
    pub(crate) fn unit_settings(
        _hw: &Hardware,
        specs: &DualContractGradSpecs,
    ) -> Vec<UnitCompositionSettings> {
        let planes = NonZeroUsize::new(2).expect("non-zero");
        match specs.role {
            DualContractGradRole::Row => vec![UnitCompositionSettings {
                dual_contract_grad: Some(UnitDualContractGradSettings::Row {
                    microkernel: UnitRowGradMicrokernelSettings::DEFAULT,
                    plane_count: planes,
                }),
                ..UnitCompositionSettings::DEFAULT
            }],
            DualContractGradRole::Col => vec![UnitCompositionSettings {
                dual_contract_grad: Some(UnitDualContractGradSettings::Col {
                    microkernel: UnitColGradMicrokernelSettings::DEFAULT,
                    plane_count: planes,
                }),
                ..UnitCompositionSettings::DEFAULT
            }],
            DualContractGradRole::Joint => Vec::new(),
        }
    }

    /// Lists baseline plane-scope settings for `specs` on `hw`.
    pub(crate) fn plane_settings(
        hw: &Hardware,
        specs: &DualContractGradSpecs,
    ) -> Vec<PlaneCompositionSettings> {
        if hw.plane_dim().is_err() {
            return Vec::new();
        }
        let planes = NonZeroUsize::new(2).expect("non-zero");
        match specs.role {
            DualContractGradRole::Row => vec![PlaneCompositionSettings {
                stage: Some(PlaneStageSettings::DualContractGrad(
                    PlaneDualContractGradSettings::Row {
                        microkernel: PlaneRowGradMicrokernelSettings::DEFAULT,
                        plane_count: planes,
                        pipelining: Pipelining::SINGLE,
                    },
                )),
                ..PlaneCompositionSettings::DEFAULT
            }],
            DualContractGradRole::Col => vec![PlaneCompositionSettings {
                stage: Some(PlaneStageSettings::DualContractGrad(
                    PlaneDualContractGradSettings::Col {
                        microkernel: PlaneColGradMicrokernelSettings::DEFAULT,
                        plane_count: planes,
                        pipelining: Pipelining::SINGLE,
                    },
                )),
                ..PlaneCompositionSettings::DEFAULT
            }],
            DualContractGradRole::Joint => Vec::new(),
        }
    }

    /// Lists baseline cube-scope settings for `specs` on `hw`.
    pub(crate) fn cube_settings(
        hw: &Hardware,
        specs: &DualContractGradSpecs,
    ) -> Vec<CubeCompositionSettings> {
        if hw.plane_dim().is_err() {
            return Vec::new();
        }
        match specs.role {
            DualContractGradRole::Row => vec![CubeCompositionSettings {
                dual_contract_grad: Some(CubeDualContractGradSettings::Row {
                    microkernel: CubeRowGradMicrokernelSettings::DEFAULT,
                    pipelining: Pipelining::SINGLE,
                }),
                ..CubeCompositionSettings::DEFAULT
            }],
            DualContractGradRole::Col => {
                let mut listed = vec![CubeCompositionSettings {
                    dual_contract_grad: Some(CubeDualContractGradSettings::Col {
                        microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                        pipelining: Pipelining::SINGLE,
                        heads_apart: false,
                    }),
                    ..CubeCompositionSettings::DEFAULT
                }];
                if specs.group_count > 1 && supports_f32_atomic_add(hw) {
                    listed.push(CubeCompositionSettings {
                        dual_contract_grad: Some(CubeDualContractGradSettings::Col {
                            microkernel: CubeColGradMicrokernelSettings::DEFAULT,
                            pipelining: Pipelining::SINGLE,
                            heads_apart: true,
                        }),
                        ..CubeCompositionSettings::DEFAULT
                    });
                }
                listed
            }
            DualContractGradRole::Joint => Vec::new(),
        }
    }

    /// Lists baseline hypercube-scope settings for `specs` on `hw`.
    pub(crate) fn hypercube_settings(
        hw: &Hardware,
        specs: &DualContractGradSpecs,
    ) -> Vec<HypercubeCompositionSettings> {
        if specs.role != DualContractGradRole::Joint
            || hw.plane_dim().is_err()
            || !supports_f32_atomic_add(hw)
        {
            return Vec::new();
        }
        let mut listed = Vec::new();
        for microkernel in HypercubeColGradMicrokernel::settings(hw) {
            listed.push(HypercubeCompositionSettings {
                dual_contract_grad: Some(HypercubeDualContractGradSettings {
                    microkernel,
                    pipelining: Pipelining::SINGLE,
                    heads_apart: false,
                }),
                ..HypercubeCompositionSettings::DEFAULT
            });
            if specs.group_count > 1 {
                listed.push(HypercubeCompositionSettings {
                    dual_contract_grad: Some(HypercubeDualContractGradSettings {
                        microkernel,
                        pipelining: Pipelining::SINGLE,
                        heads_apart: true,
                    }),
                    ..HypercubeCompositionSettings::DEFAULT
                });
            }
        }
        listed
    }

    /// Prepares a unit-scope adjoint dual-contraction stage (`RowGrad` or `ColGrad`) on `hw`.
    pub(crate) fn prepare_unit(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractGradSpecs,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let default_planes = NonZeroUsize::new(2).expect("non-zero");
        let selected = match (specs.role, settings.dual_contract_grad) {
            (DualContractGradRole::Row, None) => UnitDualContractGradSettings::Row {
                microkernel: UnitRowGradMicrokernelSettings::DEFAULT,
                plane_count: default_planes,
            },
            (DualContractGradRole::Col, None) => UnitDualContractGradSettings::Col {
                microkernel: UnitColGradMicrokernelSettings::DEFAULT,
                plane_count: default_planes,
            },
            (DualContractGradRole::Row, Some(s @ UnitDualContractGradSettings::Row { .. }))
            | (DualContractGradRole::Col, Some(s @ UnitDualContractGradSettings::Col { .. })) => s,
            _ => {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_DUAL_GRAD_SETTINGS,
                });
            }
        };
        let item = specs.work_item();
        match selected {
            UnitDualContractGradSettings::Row {
                microkernel: mk_settings,
                plane_count,
            } => {
                let microkernel = UnitRowGradMicrokernel::best(hw, &item, &mk_settings)?;
                let (cube, resources) = unit_cube(hw, plane_count);
                let partitioning = Partitioning::new(
                    specs.space(),
                    microkernel
                        .tiling()
                        .launch_units(&[Q, G, B, KV], cube)
                        .build(),
                );
                let grid =
                    StageExtractor::grid_for_contract(hw, &partitioning, resources, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let meta = DualContractGradBindMeta {
                    widths,
                    kernel_elements: [
                        DualContractGradSpecs::SUM,
                        specs.element,
                        specs.element,
                        specs.element,
                    ],
                    atomic_kv: false,
                    atomic_q: false,
                    row_block_count: microkernel.seq_q(),
                    step_block_count: microkernel.seq_kv(),
                };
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
                    meta,
                    MicrokernelNode::Contract(ContractMicrokernel::UnitDualGrad(Box::new(
                        UnitDualContractGradNode {
                            kind: UnitDualContractGradKind::RowGrad(microkernel),
                            visibility: specs.visibility,
                        },
                    ))),
                    contract,
                    include_estimate,
                    |grid, est| {
                        microkernel.estimate(&item, &(), grid.planes(), est);
                        count.populate(specs, est);
                    },
                )
            }
            UnitDualContractGradSettings::Col {
                microkernel: mk_settings,
                plane_count,
            } => {
                let microkernel = UnitColGradMicrokernel::best(hw, &item, &mk_settings)?;
                let (cube, resources) = unit_cube(hw, plane_count);
                let partitioning = Partitioning::new(
                    specs.space(),
                    microkernel.tiling().launch_units(&[S, B, KV], cube).build(),
                );
                let grid =
                    StageExtractor::grid_for_contract(hw, &partitioning, resources, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let meta = DualContractGradBindMeta {
                    widths,
                    kernel_elements: [
                        DualContractGradSpecs::SUM,
                        specs.element,
                        specs.element,
                        specs.element,
                    ],
                    atomic_kv: false,
                    atomic_q: false,
                    row_block_count: microkernel.seq_q(),
                    step_block_count: microkernel.seq_kv(),
                };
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
                    meta,
                    MicrokernelNode::Contract(ContractMicrokernel::UnitDualGrad(Box::new(
                        UnitDualContractGradNode {
                            kind: UnitDualContractGradKind::ColGrad(microkernel),
                            visibility: specs.visibility,
                        },
                    ))),
                    contract,
                    include_estimate,
                    |grid, est| {
                        microkernel.estimate(&item, &(), grid.planes(), est);
                        count.populate(specs, est);
                    },
                )
            }
        }
    }

    /// Prepares a plane-scope fragment adjoint dual-contraction stage (`RowGrad` or `ColGrad`) on
    /// `hw`.
    pub(crate) fn prepare_plane(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractGradSpecs,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let default_planes = NonZeroUsize::new(2).expect("non-zero");
        let selected = match (specs.role, settings.dual_contract_grad()) {
            (DualContractGradRole::Row, None) => PlaneDualContractGradSettings::Row {
                microkernel: PlaneRowGradMicrokernelSettings::DEFAULT,
                plane_count: default_planes,
                pipelining: Pipelining::SINGLE,
            },
            (DualContractGradRole::Col, None) => PlaneDualContractGradSettings::Col {
                microkernel: PlaneColGradMicrokernelSettings::DEFAULT,
                plane_count: default_planes,
                pipelining: Pipelining::SINGLE,
            },
            (DualContractGradRole::Row, Some(s @ PlaneDualContractGradSettings::Row { .. }))
            | (DualContractGradRole::Col, Some(s @ PlaneDualContractGradSettings::Col { .. })) => s,
            _ => {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_DUAL_GRAD_SETTINGS,
                });
            }
        };
        let item = specs.work_item();
        match selected {
            PlaneDualContractGradSettings::Row {
                microkernel: mk_settings,
                plane_count,
                pipelining,
            } => {
                let microkernel = PlaneRowGradMicrokernel::best(hw, &item, &mk_settings)?;
                let planes = plane_count.get();
                let partitioning = Partitioning::new(
                    specs.space(),
                    microkernel
                        .tiling()
                        .launch_planes(
                            &[Q, G, B, KV],
                            PlaneOrder::new(&[(Q, planes)], CubeOrder::RowMajor),
                        )
                        .build(),
                );
                let (grid, resources, ring) = WalkStages {
                    stage: specs.stage_operands(S, microkernel.seq_kv()),
                    pipelining,
                    copies: planes,
                    window_bytes: microkernel.window_bytes(&item),
                    body_bytes: 0,
                }
                .grid(hw, &partitioning, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let meta = DualContractGradBindMeta {
                    widths,
                    kernel_elements: [
                        DualContractGradSpecs::SUM,
                        specs.element,
                        specs.element,
                        specs.element,
                    ],
                    atomic_kv: false,
                    atomic_q: false,
                    row_block_count: microkernel.seq_q(),
                    step_block_count: microkernel.seq_kv(),
                };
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
                    meta,
                    MicrokernelNode::Contract(ContractMicrokernel::PlaneDualGrad(Box::new(
                        PlaneDualContractGradNode {
                            kind: PlaneDualContractGradKind::RowGrad(Box::new(microkernel)),
                            pipelining: ring,
                            plane_count: planes,
                            visibility: specs.visibility,
                        },
                    ))),
                    contract,
                    include_estimate,
                    |grid, est| {
                        microkernel.estimate(&item, &(), grid.planes(), est);
                        count.populate(specs, est);
                    },
                )
            }
            PlaneDualContractGradSettings::Col {
                microkernel: mk_settings,
                plane_count,
                pipelining,
            } => {
                let microkernel = PlaneColGradMicrokernel::best(hw, &item, &mk_settings)?;
                let planes = plane_count.get();
                let partitioning = Partitioning::new(
                    specs.space(),
                    microkernel
                        .tiling()
                        .launch_planes(
                            &[S, B, KV],
                            PlaneOrder::new(&[(S, planes)], CubeOrder::RowMajor),
                        )
                        .build(),
                );
                let (grid, resources, ring) = WalkStages {
                    stage: specs.stage_operands(Q, microkernel.seq_q()),
                    pipelining,
                    copies: planes,
                    window_bytes: microkernel.window_bytes(&item),
                    body_bytes: 0,
                }
                .grid(hw, &partitioning, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let meta = DualContractGradBindMeta {
                    widths,
                    kernel_elements: [
                        DualContractGradSpecs::SUM,
                        specs.element,
                        specs.element,
                        specs.element,
                    ],
                    atomic_kv: false,
                    atomic_q: false,
                    row_block_count: microkernel.seq_q(),
                    step_block_count: microkernel.seq_kv(),
                };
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
                    meta,
                    MicrokernelNode::Contract(ContractMicrokernel::PlaneDualGrad(Box::new(
                        PlaneDualContractGradNode {
                            kind: PlaneDualContractGradKind::ColGrad(Box::new(microkernel)),
                            pipelining: ring,
                            plane_count: planes,
                            visibility: specs.visibility,
                        },
                    ))),
                    contract,
                    include_estimate,
                    |grid, est| {
                        microkernel.estimate(&item, &(), grid.planes(), est);
                        count.populate(specs, est);
                    },
                )
            }
        }
    }

    /// Prepares a cube-scope staged adjoint dual-contraction stage (`RowGrad` or `ColGrad`) on
    /// `hw`.
    pub(crate) fn prepare_cube(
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
            _ => {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_DUAL_GRAD_SETTINGS,
                });
            }
        };
        let item = specs.work_item();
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
                let partitioning =
                    Partitioning::new(specs.space(), cubes.batches(&[B, KV]).build());
                let (grid, resources, ring) = WalkStages {
                    stage: specs.stage_operands(S, microkernel.seq_kv()),
                    pipelining,
                    copies: 1,
                    window_bytes: microkernel.window_bytes(&item),
                    body_bytes: 0,
                }
                .grid(hw, &partitioning, contract)?;
                let widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                let meta = DualContractGradBindMeta {
                    widths,
                    kernel_elements: [
                        DualContractGradSpecs::SUM,
                        specs.element,
                        specs.element,
                        specs.element,
                    ],
                    atomic_kv: false,
                    atomic_q: false,
                    row_block_count: microkernel.seq_q(),
                    step_block_count: microkernel.seq_kv(),
                };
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
                    meta,
                    MicrokernelNode::Contract(ContractMicrokernel::CubeDualGrad(Box::new(
                        CubeDualContractGradNode {
                            kind: CubeDualContractGradKind::RowGrad(Box::new(microkernel)),
                            pipelining: ring,
                            visibility: specs.visibility,
                        },
                    ))),
                    contract,
                    include_estimate,
                    |grid, est| {
                        microkernel.estimate(&item, &(), grid.planes(), est);
                        count.populate(specs, est);
                    },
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
                let partitioning =
                    Partitioning::new(specs.space(), cubes.batches(&[B, KV]).build());
                let (grid, resources, ring) = WalkStages {
                    stage: specs.stage_operands(Q, microkernel.seq_q()),
                    pipelining,
                    copies: 1,
                    window_bytes: microkernel.window_bytes(&item),
                    body_bytes: 0,
                }
                .grid(hw, &partitioning, contract)?;
                let mut widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
                if heads_apart {
                    cap_sum_widths(
                        hw,
                        &mut widths,
                        &[
                            DualContractGradOperand::Rhs0Grad,
                            DualContractGradOperand::Rhs1Grad,
                        ],
                    );
                }
                let written = match heads_apart {
                    true => ColGradElement::Summed,
                    false => ColGradElement::Stored,
                };
                let out_elem = match heads_apart {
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
                    atomic_kv: heads_apart,
                    atomic_q: false,
                    row_block_count: microkernel.seq_q(),
                    step_block_count: microkernel.seq_kv(),
                };
                let count = cube_col_walk_count(specs, &partitioning, &microkernel, &ring, written);
                finalize_grad_stage(
                    hw,
                    stage,
                    specs,
                    Scope::Cube,
                    partitioning,
                    grid,
                    resources,
                    meta,
                    MicrokernelNode::Contract(ContractMicrokernel::CubeDualGrad(Box::new(
                        CubeDualContractGradNode {
                            kind: CubeDualContractGradKind::ColGrad {
                                microkernel: Box::new(microkernel),
                                atomic_sum: heads_apart,
                            },
                            pipelining: ring,
                            visibility: specs.visibility,
                        },
                    ))),
                    contract,
                    include_estimate,
                    |grid, est| {
                        microkernel.estimate(&item, &(), grid.planes(), est);
                        count.populate(specs, est);
                    },
                )
            }
        }
    }

    /// Prepares a hypercube-scope joint adjoint dual-contraction stage (`JointGrad`) on `hw`.
    pub(crate) fn prepare_hypercube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DualContractGradSpecs,
        settings: &HypercubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.role != DualContractGradRole::Joint {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_DUAL_GRAD_SETTINGS,
            });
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
        let partitioning = Partitioning::new(specs.space(), cubes.batches(&[B, KV]).build());
        let (grid, resources, ring) = WalkStages {
            stage: specs.stage_operands(Q, microkernel.seq_q()),
            pipelining,
            copies: 1,
            window_bytes: microkernel.window_bytes(&item),
            body_bytes: microkernel.share_bytes(&item),
        }
        .grid(hw, &partitioning, contract)?;
        let mut widths = settle_grad_widths(hw, specs, &microkernel, &partitioning);
        cap_sum_widths(hw, &mut widths, &[DualContractGradOperand::LhsGrad]);
        if heads_apart {
            cap_sum_widths(
                hw,
                &mut widths,
                &[
                    DualContractGradOperand::Rhs0Grad,
                    DualContractGradOperand::Rhs1Grad,
                ],
            );
        }
        let written = match heads_apart {
            true => ColGradElement::Summed,
            false => ColGradElement::Stored,
        };
        let out_elem = match heads_apart {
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
            atomic_kv: heads_apart,
            atomic_q: true,
            row_block_count: microkernel.seq_q(),
            step_block_count: microkernel.seq_kv(),
        };
        let mut count =
            cube_col_walk_count(specs, &partitioning, &microkernel.cube(), &ring, written)
                .adding_row_gradient();
        if let Some(sharing) = count.sharing.as_mut() {
            sharing.window_bytes += microkernel.share_bytes(&item) as u64;
            sharing.drain_atomics = match microkernel.meeting() {
                RowGradMeeting::SharedMemory => {
                    (microkernel.plane_count() * microkernel.seq_q() * item.head_dim) as u64
                }
                RowGradMeeting::Apart => 0,
            };
        }
        finalize_grad_stage(
            hw,
            stage,
            specs,
            Scope::Hypercube,
            partitioning,
            grid,
            resources,
            meta,
            MicrokernelNode::Contract(ContractMicrokernel::HypercubeDualGrad(Box::new(
                HypercubeDualContractGradNode {
                    microkernel,
                    pipelining: ring,
                    visibility: specs.visibility,
                    atomic_kv: heads_apart,
                },
            ))),
            contract,
            include_estimate,
            |grid, est| {
                microkernel.estimate(&item, &(), grid.planes(), est);
                count.populate(specs, est);
            },
        )
    }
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
    widths: &mut DualContractGradOperands<usize>,
    operands: &[DualContractGradOperand],
) {
    let sum_ceiling = hw.vector_ceiling(DualContractGradSpecs::SUM);
    *widths = widths.map(|operand, &width| match operands.contains(&operand) {
        true => width.min(sum_ceiling),
        false => width,
    });
}

fn cube_col_walk_count(
    specs: &DualContractGradSpecs,
    partitioning: &Partitioning,
    microkernel: &CubeColGradMicrokernel,
    ring: &Pipelining,
    written: ColGradElement,
) -> WalkCount {
    let planes = microkernel.plane_count();
    let windows = microkernel.walk_bytes(&specs.work_item());
    let mut count = WalkCount::col_walk(
        specs,
        partitioning,
        ComputeScope::Cube,
        microkernel.seq_q(),
        written,
    )
    .staged(ring, WalkSharing::col_walk(planes, windows));
    for read in &mut count.reads {
        if matches!(
            read.operand,
            DualContractGradOperand::Logsumexp | DualContractGradOperand::RowDot
        ) {
            read.movers = planes as u64;
        }
    }
    count
}

#[allow(clippy::too_many_arguments, reason = "shared adjoint stage finalizer")]
fn finalize_grad_stage(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &DualContractGradSpecs,
    scope: Scope,
    partitioning: Partitioning,
    grid: cubek_std::routine::Grid,
    resources: CubeResources,
    meta: DualContractGradBindMeta,
    node: MicrokernelNode,
    contract: Option<&SinkContract>,
    include_estimate: bool,
    estimate_fn: impl FnOnce(&cubek_std::routine::Grid, &mut cubek_std::microkernel::KernelEstimate),
) -> Result<PreparedStage, Decline> {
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
        estimate_fn,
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
    use crate::prepare::stage::PreparedStage;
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
                    PreparedStage::prepare(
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
