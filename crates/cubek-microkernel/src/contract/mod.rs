//! Single-task contraction microkernels (`UnitRegisters`, `PlaneShuffle`, `PlaneFragment`,
//! `CubeStaged`) parameterized by [`Semiring`].

mod cube_staged;
mod plane_fragment;
mod plane_shuffle;
mod strided;
mod unit;

pub use cube_staged::{CubeStagedContractMicrokernel, cube_staged_contract_microkernel};
pub use plane_fragment::{PlaneFragmentContractMicrokernel, plane_fragment_contract_microkernel};
pub use plane_shuffle::{
    PlaneShuffleContractMicrokernel, plane_shuffle_contract_microkernel,
    plane_shuffle_walked_contract_microkernel,
};
pub use unit::{UnitRegistersContractMicrokernel, unit_registers_contract_microkernel};
