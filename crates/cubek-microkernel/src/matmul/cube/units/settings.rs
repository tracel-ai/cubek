use crate::matmul::cube::{MatmulPlaneLayout, MatmulUnitLayout};
use crate::matmul::unit::UnitRegistersMatmulMicrokernelSettings;
use core::num::NonZeroUsize;

/// The knobs of a [`CubeUnitsMatmulMicrokernel`](crate::matmul::cube::CubeUnitsMatmulMicrokernel):
/// what each unit holds, how the units and the planes lie over the box, and how long its stages
/// are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeUnitsMatmulMicrokernelSettings {
    /// The block each unit holds in its registers.
    pub unit: UnitRegistersMatmulMicrokernelSettings,
    /// How the units of a plane are laid out over its share of the box.
    pub units: MatmulUnitLayout,
    /// How the planes are laid out over the box.
    pub planes: MatmulPlaneLayout,
    /// Block steps of the contraction one stage holds at most.
    pub stage_step_count: NonZeroUsize,
}
