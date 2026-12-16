//! Unit-scope register contraction microkernel.

use cubecl::tile::{Dimension, Semiring, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::contract::strided::contract_strided;
use crate::indexing::{UNIT_START, UNIT_STRIDE};

/// Register budget passed to `SoftwareMatmul` when `use_register_mma` is enabled.
const SOFTWARE_MMA_REGISTER_COUNT: usize = 64;

/// Compile-time facade for unit-scope register contraction microkernels.
#[derive(CubeType, Debug, Clone, PartialEq, Eq, Hash)]
pub struct UnitRegistersContractMicrokernel {
    #[cube(comptime)]
    pub semiring: Semiring,
    #[cube(comptime)]
    pub contracted: Vec<Dimension>,
    #[cube(comptime)]
    pub use_register_mma: bool,
}

impl UnitRegistersContractMicrokernel {
    /// Construct a [`UnitRegistersContractMicrokernel`] facade.
    pub fn new(semiring: Semiring, contracted: Vec<Dimension>, use_register_mma: bool) -> Self {
        Self {
            semiring,
            contracted,
            use_register_mma,
        }
    }
}

#[cube]
impl UnitRegistersContractMicrokernel {
    /// Construct a device-side facade handle from comptime configuration `config`.
    pub fn from_comptime(#[comptime] config: UnitRegistersContractMicrokernel) -> Self {
        UnitRegistersContractMicrokernel {
            semiring: comptime!(config.semiring),
            contracted: comptime!(config.contracted.clone()),
            use_register_mma: comptime!(config.use_register_mma),
        }
    }

    /// Execute the unit-scope register contraction on `lhs` and `rhs` into `out`.
    pub fn contract(&self, lhs: &Tile, rhs: &Tile, out: &mut Tile) {
        unit_registers_contract_microkernel(
            lhs,
            rhs,
            out,
            comptime!(self.semiring),
            comptime!(self.contracted.clone()),
            comptime!(self.use_register_mma),
        );
    }
}

/// Execute a single-task `UnitRegisters` contraction on `lhs` and `rhs` into `out`.
///
/// # Assumptions
///
/// - Every dimension in `contracted` belongs to `lhs.space()` and `rhs.space()` with matching
///   extent and is absent from `out.space()`.
/// - When `use_register_mma` is `true`, `lhs`, `rhs`, and `out` are 2-D matrix tiles sharing one
///   contracted dimension compatible with `Tile::register_accumulator`.
///
/// # Guarantees
///
/// Writes `out = sum_{k in contracted} mul(lhs, rhs)` accumulated in `f32` under `semiring`.
#[cube]
pub fn unit_registers_contract_microkernel(
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
    #[comptime] use_register_mma: bool,
) {
    if comptime!(use_register_mma) {
        run_register_mma(lhs, rhs, out, semiring);
    } else {
        contract_strided(lhs, rhs, out, semiring, contracted, UNIT_START, UNIT_STRIDE);
    }
}

#[cube]
fn run_register_mma(lhs: &Tile, rhs: &Tile, out: &mut Tile, #[comptime] semiring: Semiring) {
    let mut acc = out.register_accumulator::<f32>(
        lhs,
        rhs,
        comptime!(SoftwareMatmul::with_register_budget(
            SOFTWARE_MMA_REGISTER_COUNT
        )),
        semiring,
    );
    acc.mm(lhs, rhs);
    let dst = out.clone();
    acc.drained_into(&dst);
}
