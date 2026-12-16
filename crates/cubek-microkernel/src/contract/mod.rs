//! Single-task contraction microkernels (`UnitRegisters`, `PlaneShuffle`, `PlaneFragment`)
//! parameterized by [`Semiring`].

mod plane_fragment;
mod plane_shuffle;
mod strided;
mod unit;

pub use plane_fragment::plane_fragment_contract_microkernel;
pub use plane_shuffle::plane_shuffle_contract_microkernel;
pub use unit::unit_registers_contract_microkernel;
