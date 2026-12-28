//! Crate-private behavior struct ([`AttentionBackwardScheduleMapper`]) mapping attention backward
//! strategy settings onto `cubek-compose` [`ScopeSettings`].

use crate::kernels::KeyHeads;
use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_compose::settings::{
    CubeColGradMicrokernelSettings, CubeCompositionSettings, CubeDualContractGradSettings,
    CubeRowGradMicrokernelSettings, HypercubeColGradMicrokernelSettings,
    HypercubeCompositionSettings, HypercubeDualContractGradSettings,
    PlaneColGradMicrokernelSettings, PlaneCompositionSettings, PlaneCopyCastSettings,
    PlaneDualContractGradSettings, PlaneRowDotMicrokernelSettings, PlaneRowGradMicrokernelSettings,
    PlaneStageSettings, RowDotSettings, ScopeSettings, UnitColGradMicrokernelSettings,
    UnitCompositionSettings, UnitDualContractGradSettings, UnitRowGradMicrokernelSettings,
};
use cubek_std::microkernel::FRAGMENTS_AHEAD;

/// Crate-private behavior struct mapping attention-backward strategy knobs onto `cubek-compose`
/// [`ScopeSettings`].
pub struct AttentionBackwardScheduleMapper;

impl AttentionBackwardScheduleMapper {
    /// Maps unit row-gradient (`dQ`, `delta`) settings onto [`ScopeSettings::Unit`].
    pub const fn map_unit_row(
        microkernel: UnitRowGradMicrokernelSettings,
        plane_count: NonZeroUsize,
    ) -> ScopeSettings {
        ScopeSettings::Unit(UnitCompositionSettings {
            dual_contract_grad: Some(UnitDualContractGradSettings::Row {
                microkernel,
                plane_count,
            }),
            ..UnitCompositionSettings::DEFAULT
        })
    }

    /// Maps unit column-gradient (`dK`, `dV`) settings onto [`ScopeSettings::Unit`].
    pub const fn map_unit_col(
        microkernel: UnitColGradMicrokernelSettings,
        plane_count: NonZeroUsize,
    ) -> ScopeSettings {
        ScopeSettings::Unit(UnitCompositionSettings {
            dual_contract_grad: Some(UnitDualContractGradSettings::Col {
                microkernel,
                plane_count,
            }),
            ..UnitCompositionSettings::DEFAULT
        })
    }

    /// Maps plane fragment row-gradient (`dQ`, `delta`) settings onto [`ScopeSettings::Plane`].
    pub const fn map_plane_row(
        microkernel: PlaneRowGradMicrokernelSettings,
        plane_count: NonZeroUsize,
        pipelining: Pipelining,
    ) -> ScopeSettings {
        ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::DualContractGrad(
                PlaneDualContractGradSettings::Row {
                    microkernel,
                    plane_count,
                    pipelining,
                },
            )),
            ..PlaneCompositionSettings::DEFAULT
        })
    }

    /// Maps plane fragment column-gradient (`dK`, `dV`) settings onto [`ScopeSettings::Plane`].
    pub const fn map_plane_col(
        microkernel: PlaneColGradMicrokernelSettings,
        plane_count: NonZeroUsize,
        pipelining: Pipelining,
    ) -> ScopeSettings {
        ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::DualContractGrad(
                PlaneDualContractGradSettings::Col {
                    microkernel,
                    plane_count,
                    pipelining,
                },
            )),
            ..PlaneCompositionSettings::DEFAULT
        })
    }

    /// Maps cube staged row-gradient (`dQ`, `delta`) settings onto [`ScopeSettings::Cube`].
    pub const fn map_cube_row(
        microkernel: CubeRowGradMicrokernelSettings,
        pipelining: Pipelining,
    ) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            dual_contract_grad: Some(CubeDualContractGradSettings::Row {
                microkernel,
                pipelining,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }

    /// Maps cube staged column-gradient (`dK`, `dV`) settings onto [`ScopeSettings::Cube`].
    pub const fn map_cube_col(
        microkernel: CubeColGradMicrokernelSettings,
        pipelining: Pipelining,
        key_heads: KeyHeads,
    ) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            dual_contract_grad: Some(CubeDualContractGradSettings::Col {
                microkernel,
                pipelining,
                heads_apart: key_heads.is_apart(),
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }

    /// Maps hypercube joint-gradient (`dK`, `dV`, atomic `dQ`) settings onto
    /// [`ScopeSettings::Hypercube`].
    pub const fn map_hypercube_joint(
        microkernel: HypercubeColGradMicrokernelSettings,
        pipelining: Pipelining,
        key_heads: KeyHeads,
    ) -> ScopeSettings {
        ScopeSettings::Hypercube(HypercubeCompositionSettings {
            dual_contract_grad: Some(HypercubeDualContractGradSettings {
                microkernel,
                pipelining,
                heads_apart: key_heads.is_apart(),
            }),
            ..HypercubeCompositionSettings::DEFAULT
        })
    }

    /// Maps standalone plane row-dot (`delta`) settings onto [`ScopeSettings::Plane`].
    pub const fn map_delta(microkernel: PlaneRowDotMicrokernelSettings) -> ScopeSettings {
        ScopeSettings::Plane(PlaneCompositionSettings {
            planes_per_cube_count: 1,
            stage: Some(PlaneStageSettings::RowDot(RowDotSettings { microkernel })),
            ..PlaneCompositionSettings::DEFAULT
        })
    }

    /// Maps plane copy-cast settings onto [`ScopeSettings::Plane`].
    pub const fn map_copy_cast() -> ScopeSettings {
        ScopeSettings::Plane(PlaneCompositionSettings {
            planes_per_cube_count: 1,
            stage: Some(PlaneStageSettings::CopyCast(PlaneCopyCastSettings::DEFAULT)),
            ..PlaneCompositionSettings::DEFAULT
        })
    }

    /// The settings `settings` makes of each of `rings` with its products' fragments loaded ahead
    /// ([`FRAGMENTS_AHEAD`]), each ring's whole load left to the race's other settings.
    pub fn fragments_ahead<S>(
        rings: [Pipelining; 2],
        settings: impl Fn(Pipelining) -> S,
    ) -> Vec<S> {
        rings
            .into_iter()
            .flat_map(|ring| FRAGMENTS_AHEAD.map(|fragments| ring.with_fragments(fragments)))
            .map(settings)
            .collect()
    }

    /// Maps every non-lead microkernel setting in `items` (skipping the first) with `build`.
    pub fn non_lead<T, S>(items: Vec<T>, build: impl Fn(T) -> S) -> impl Iterator<Item = S> {
        items.into_iter().skip(1).map(build)
    }
}
