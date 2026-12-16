//! Plane-fragment contraction microkernel with optional hardware matrix instructions.

use cubecl::tile::{Dimension, Semiring, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::contract::strided::contract_strided;

/// Compile-time facade for plane-fragment contraction microkernels.
#[derive(CubeType, Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlaneFragmentContractMicrokernel {
    #[cube(comptime)]
    pub semiring: Semiring,
    #[cube(comptime)]
    pub contracted: Vec<Dimension>,
    #[cube(comptime)]
    pub use_hardware_mma: bool,
}

impl PlaneFragmentContractMicrokernel {
    /// Construct a [`PlaneFragmentContractMicrokernel`] facade.
    pub fn new(semiring: Semiring, contracted: Vec<Dimension>, use_hardware_mma: bool) -> Self {
        Self {
            semiring,
            contracted,
            use_hardware_mma,
        }
    }
}

#[cube]
impl PlaneFragmentContractMicrokernel {
    /// Construct a device-side facade handle from comptime configuration `config`.
    pub fn from_comptime(#[comptime] config: PlaneFragmentContractMicrokernel) -> Self {
        PlaneFragmentContractMicrokernel {
            semiring: comptime!(config.semiring),
            contracted: comptime!(config.contracted.clone()),
            use_hardware_mma: comptime!(config.use_hardware_mma),
        }
    }

    /// Execute the plane-fragment contraction on `lhs` and `rhs` into `out`.
    pub fn contract(&self, lhs: &Tile, rhs: &Tile, out: &mut Tile) {
        plane_fragment_contract_microkernel(
            lhs,
            rhs,
            out,
            comptime!(self.semiring),
            comptime!(self.contracted.clone()),
            comptime!(self.use_hardware_mma),
        );
    }
}

/// Execute a single-task `PlaneFragment` contraction on `lhs` and `rhs` into `out`.
///
/// # Assumptions
///
/// - Every dimension in `contracted` belongs to `lhs.space()` and `rhs.space()` with matching
///   extent and is absent from `out.space()`.
/// - When `use_hardware_mma` is `true`, Kernel Selection has verified that hardware MMA supports
///   the operand element types, shared-memory residency, and 2-D tile dimensions, and only one
///   plane owns `out`.
///
/// # Guarantees
///
/// Writes `out = sum_{k in contracted} mul(lhs, rhs)` accumulated in `f32` under `semiring`.
#[cube]
pub fn plane_fragment_contract_microkernel(
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
    #[comptime] use_hardware_mma: bool,
) {
    if comptime!(use_hardware_mma) {
        run_hardware_mma(lhs, rhs, out, semiring);
    } else {
        contract_strided(
            lhs,
            rhs,
            out,
            semiring,
            contracted,
            UNIT_POS as usize,
            CUBE_DIM as usize,
        );
    }
}

#[cube]
fn run_hardware_mma(lhs: &Tile, rhs: &Tile, out: &mut Tile, #[comptime] semiring: Semiring) {
    let mut acc = out.accumulator::<f32>(lhs, rhs, semiring);
    acc.mm(lhs, rhs);
    let dst = out.clone();
    acc.drained_into(&dst);
}
