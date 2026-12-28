//! Scope-specific dual-contraction and dual-contraction-gradient tunable sub-settings.

use core::num::NonZeroUsize;

use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
pub use cubek_microkernel::dual_contract::cube::{
    CubeStagedDualContractMicrokernelSettings, CubeUnstagedDualContractMicrokernelSettings,
};
pub use cubek_microkernel::dual_contract::hypercube::{
    HypercubeStagedDualContractMicrokernelSettings,
    HypercubeUnstagedDualContractMicrokernelSettings,
};
pub use cubek_microkernel::dual_contract::plane::PlaneShuffleDualContractMicrokernelSettings;
pub use cubek_microkernel::dual_contract::plane::ScoreHolder;
use cubek_microkernel::dual_contract::unit::UnitDualContractMicrokernel;
pub use cubek_microkernel::dual_contract::unit::UnitDualContractMicrokernelSettings;
pub use cubek_microkernel::dual_contract::{
    B, CacheLines, CacheOrder, D, DV, DualContractCacheKind, DualContractOperand,
    DualContractOperands, DualContractReading, DualContractWorkItem, G, KV, Q, S,
};
use cubek_microkernel::dual_contract_grad::col_grad::cube::CubeColGradMicrokernel;
pub use cubek_microkernel::dual_contract_grad::col_grad::cube::CubeColGradMicrokernelSettings;
use cubek_microkernel::dual_contract_grad::col_grad::hypercube::HypercubeColGradMicrokernel;
pub use cubek_microkernel::dual_contract_grad::col_grad::hypercube::HypercubeColGradMicrokernelSettings;
use cubek_microkernel::dual_contract_grad::col_grad::plane::PlaneColGradMicrokernel;
pub use cubek_microkernel::dual_contract_grad::col_grad::plane::PlaneColGradMicrokernelSettings;
use cubek_microkernel::dual_contract_grad::col_grad::unit::UnitColGradMicrokernel;
pub use cubek_microkernel::dual_contract_grad::col_grad::unit::UnitColGradMicrokernelSettings;
use cubek_microkernel::dual_contract_grad::row_grad::cube::CubeRowGradMicrokernel;
pub use cubek_microkernel::dual_contract_grad::row_grad::cube::CubeRowGradMicrokernelSettings;
use cubek_microkernel::dual_contract_grad::row_grad::plane::PlaneRowGradMicrokernel;
pub use cubek_microkernel::dual_contract_grad::row_grad::plane::PlaneRowGradMicrokernelSettings;
use cubek_microkernel::dual_contract_grad::row_grad::unit::UnitRowGradMicrokernel;
pub use cubek_microkernel::dual_contract_grad::row_grad::unit::UnitRowGradMicrokernelSettings;
pub use cubek_microkernel::dual_contract_grad::{
    DualContractGradOperand, DualContractGradOperands,
};
pub use cubek_microkernel::map::plane::PlaneCopyCastMicrokernelSettings;
use cubek_microkernel::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
pub use cubek_microkernel::row_reduce::plane::dot::PlaneRowDotMicrokernelSettings;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

/// Order in which cubes traverse row boxes of a dual-contraction launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DualContractRowOrder {
    /// First row box to the first cube launched.
    #[default]
    InOrder,
    /// Last row box to the first cube launched so heavier causal boxes start first.
    LastFirst,
}

/// Tunable sub-settings for a unit-scope forward dual-contraction launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitDualContractSettings {
    /// Underlying unit dual-contraction microkernel knobs.
    pub microkernel: UnitDualContractMicrokernelSettings,
    /// Planes grouped into each cube.
    pub plane_count: NonZeroUsize,
}

impl UnitDualContractSettings {
    /// Lists unit dual-contraction microkernel settings admitted on `hw`.
    pub fn listed_microkernels(hw: &Hardware) -> Vec<UnitDualContractMicrokernelSettings> {
        UnitDualContractMicrokernel::settings(hw)
    }
}

/// Tunable sub-settings for a cube-scope forward dual-contraction launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeDualContractSettings {
    /// Staged dual contraction with plane fragments reading shared-memory stages.
    Staged {
        /// Underlying cube-staged dual-contraction microkernel knobs.
        microkernel: CubeStagedDualContractMicrokernelSettings,
        /// Order in which cubes traverse row boxes.
        row_order: DualContractRowOrder,
    },
    /// Unstaged dual contraction with plane shuffles reading steps directly.
    Unstaged {
        /// Underlying cube-unstaged dual-contraction microkernel knobs.
        microkernel: CubeUnstagedDualContractMicrokernelSettings,
        /// Order in which cubes traverse row boxes.
        row_order: DualContractRowOrder,
    },
}

/// Tunable sub-settings for a hypercube-scope forward dual-contraction launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HypercubeDualContractSettings {
    /// Unstaged dual contraction merged in one launch on the last arriving cube.
    LastArrivalUnstaged {
        /// Underlying hypercube-unstaged dual-contraction microkernel knobs.
        microkernel: HypercubeUnstagedDualContractMicrokernelSettings,
        /// Number of cubes sharing each row box along the step axis.
        cubes_along_steps_count: NonZeroUsize,
    },
    /// Unstaged dual contraction leaving partial slots for a follow-up merge pass.
    PartialUnstaged {
        /// Underlying hypercube-unstaged dual-contraction microkernel knobs.
        microkernel: HypercubeUnstagedDualContractMicrokernelSettings,
        /// Number of cubes sharing each row box along the step axis.
        cubes_along_steps_count: NonZeroUsize,
    },
    /// Staged dual contraction leaving partial slots for a follow-up merge pass.
    PartialStaged {
        /// Underlying hypercube-staged dual-contraction microkernel knobs.
        microkernel: HypercubeStagedDualContractMicrokernelSettings,
        /// Number of cubes sharing each row box along the step axis.
        cubes_along_steps_count: NonZeroUsize,
    },
    /// Staged dual contraction merged in one launch on the last arriving cube.
    LastArrivalStaged {
        /// Underlying hypercube-staged dual-contraction microkernel knobs.
        microkernel: HypercubeStagedDualContractMicrokernelSettings,
        /// Number of cubes sharing each row box along the step axis.
        cubes_along_steps_count: NonZeroUsize,
    },
    /// Streaming staged dual contraction sharing all boxes' step runs across a worker-scaled grid.
    StreamStaged {
        /// Underlying hypercube-staged dual-contraction microkernel knobs.
        microkernel: HypercubeStagedDualContractMicrokernelSettings,
        /// Target cubes launched per hardware worker.
        cubes_per_worker_count: NonZeroUsize,
    },
}

impl HypercubeDualContractSettings {
    /// Checks whether `hw` supports last-arrival cube merges within one launch.
    ///
    /// # Errors
    ///
    /// Returns [`DUAL_CONTRACT_CUBES_UNMET`](crate::DUAL_CONTRACT_CUBES_UNMET) when cubes cannot
    /// observe one another's stores within a launch.
    pub fn admits_last_arrival(hw: &Hardware) -> Result<(), Decline> {
        HypercubeOnlineSoftmaxMergeMicrokernel::runs_on(hw)
    }
}

/// Tunable sub-settings for a unit-scope recomputed-probability adjoint dual-contraction launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitDualContractGradSettings {
    /// Unit-scope row-gradient (`dLhs` + `row_dot`) walk.
    Row {
        /// Underlying unit row-gradient microkernel knobs.
        microkernel: UnitRowGradMicrokernelSettings,
        /// Planes grouped into each cube.
        plane_count: NonZeroUsize,
    },
    /// Unit-scope column-gradient (`dRhs0`, `dRhs1`) walk.
    Col {
        /// Underlying unit column-gradient microkernel knobs.
        microkernel: UnitColGradMicrokernelSettings,
        /// Planes grouped into each cube.
        plane_count: NonZeroUsize,
    },
}

impl UnitDualContractGradSettings {
    /// Lists unit row-gradient microkernel settings admitted on `hw`.
    pub fn listed_row_microkernels(hw: &Hardware) -> Vec<UnitRowGradMicrokernelSettings> {
        UnitRowGradMicrokernel::settings(hw)
    }

    /// Lists unit column-gradient microkernel settings admitted on `hw`.
    pub fn listed_col_microkernels(hw: &Hardware) -> Vec<UnitColGradMicrokernelSettings> {
        UnitColGradMicrokernel::settings(hw)
    }
}

/// Tunable sub-settings for a plane-scope recomputed-probability adjoint dual-contraction launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneDualContractGradSettings {
    /// Plane-scope fragment row-gradient (`dLhs` + `row_dot`) walk.
    Row {
        /// Underlying plane row-gradient microkernel knobs.
        microkernel: PlaneRowGradMicrokernelSettings,
        /// Planes grouped into each cube.
        plane_count: NonZeroUsize,
        /// Ring pipelining depth per plane.
        pipelining: Pipelining,
    },
    /// Plane-scope fragment column-gradient (`dRhs0`, `dRhs1`) walk.
    Col {
        /// Underlying plane column-gradient microkernel knobs.
        microkernel: PlaneColGradMicrokernelSettings,
        /// Planes grouped into each cube.
        plane_count: NonZeroUsize,
        /// Ring pipelining depth per plane.
        pipelining: Pipelining,
    },
}

impl PlaneDualContractGradSettings {
    /// Lists plane row-gradient microkernel settings admitted on `hw`.
    pub fn listed_row_microkernels(hw: &Hardware) -> Vec<PlaneRowGradMicrokernelSettings> {
        PlaneRowGradMicrokernel::settings(hw)
    }

    /// Lists plane column-gradient microkernel settings admitted on `hw`.
    pub fn listed_col_microkernels(hw: &Hardware) -> Vec<PlaneColGradMicrokernelSettings> {
        PlaneColGradMicrokernel::settings(hw)
    }
}

/// Tunable sub-settings for a cube-scope recomputed-probability adjoint dual-contraction launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeDualContractGradSettings {
    /// Cube-scope staged row-gradient (`dLhs` + `row_dot`) walk.
    Row {
        /// Underlying cube row-gradient microkernel knobs.
        microkernel: CubeRowGradMicrokernelSettings,
        /// Shared-memory ring pipelining depth.
        pipelining: Pipelining,
    },
    /// Cube-scope staged column-gradient (`dRhs0`, `dRhs1`) walk, with group heads together
    /// (`heads_apart = false`) or split across cubes accumulating atomically in `f32`
    /// (`heads_apart = true`).
    Col {
        /// Underlying cube column-gradient microkernel knobs.
        microkernel: CubeColGradMicrokernelSettings,
        /// Shared-memory ring pipelining depth.
        pipelining: Pipelining,
        /// Whether group heads are distributed across distinct cubes accumulating atomically.
        heads_apart: bool,
    },
}

impl CubeDualContractGradSettings {
    /// Lists cube row-gradient microkernel settings admitted on `hw`.
    pub fn listed_row_microkernels(hw: &Hardware) -> Vec<CubeRowGradMicrokernelSettings> {
        CubeRowGradMicrokernel::settings(hw)
    }

    /// Lists cube column-gradient microkernel settings admitted on `hw`.
    pub fn listed_col_microkernels(hw: &Hardware) -> Vec<CubeColGradMicrokernelSettings> {
        CubeColGradMicrokernel::settings(hw)
    }
}

/// Tunable sub-settings for a hypercube-scope joint adjoint dual-contraction launch (`dRhs0`,
/// `dRhs1`, atomic `dLhs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeDualContractGradSettings {
    /// Underlying hypercube column-gradient microkernel knobs.
    pub microkernel: HypercubeColGradMicrokernelSettings,
    /// Shared-memory ring pipelining depth.
    pub pipelining: Pipelining,
    /// Whether group heads are distributed across distinct cubes accumulating all three gradients
    /// atomically in `f32`.
    pub heads_apart: bool,
}

impl HypercubeDualContractGradSettings {
    /// Lists hypercube column-gradient microkernel settings admitted on `hw`.
    pub fn listed_microkernels(hw: &Hardware) -> Vec<HypercubeColGradMicrokernelSettings> {
        HypercubeColGradMicrokernel::settings(hw)
    }
}
