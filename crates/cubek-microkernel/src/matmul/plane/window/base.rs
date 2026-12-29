use super::microkernel::plane_window_microkernel;
use cubecl::tile::{Dimension, Region, SoftwareMatmul, Space, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube};
use cubek_std::{Hardware, UnitDispatch};

/// Registers a unit holds its block in where the device sweeps its units over cores (CPU).
const SWEPT_UNIT_REGISTER_COUNT: usize = 256;

/// Registers a unit holds its block in where the device spreads its cubes over workers (GPU).
const SPREAD_UNIT_REGISTER_COUNT: usize = 64;

/// Each unit of a plane writing `out = a · b` over its block as a memory window, whatever the cell
/// held: the leaf walks every contracted axis itself, the way a block whose operand a register
/// accumulator cannot step (a gathered one) is contracted.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneWindowMatmulMicrokernel {
    /// The software matmul each unit's window accumulates under.
    #[cube(comptime)]
    block: SoftwareMatmul,
}

impl PlaneWindowMatmulMicrokernel {
    /// The window whose units accumulate under `block`.
    ///
    /// # Assumptions
    ///
    /// - `block` is the unit block a plane's partitioning cuts the output into.
    ///
    /// # Guarantees
    ///
    /// - Its task method contracts each unit's block under `block`.
    pub fn from_block(block: SoftwareMatmul) -> Self {
        Self { block }
    }

    /// Selects a hardware-appropriate [`SoftwareMatmul`] register block for a leaf box `leaf`
    /// vectorized along `width_dim`: 256 registers split along the edge on sweeping CPU devices, and
    /// 64 registers with component fanout on spread GPU devices.
    ///
    /// # Assumptions
    ///
    /// - `leaf` contains `width_dim`.
    ///
    /// # Panics
    ///
    /// Panics if `width_dim` is not declared in `leaf`, violating its Assumption.
    pub fn for_box(hw: &Hardware, leaf: &Space, width_dim: Dimension) -> Self {
        let _ = leaf.extent(width_dim);
        Self {
            block: select_box_block(hw),
        }
    }

    /// Returns the [`SoftwareMatmul`] register-block policy selected for each unit.
    pub fn software_matmul(&self) -> SoftwareMatmul {
        self.block
    }
}

#[cube]
impl PlaneWindowMatmulMicrokernel {
    /// `out = a · b` over each unit's block of `plane` (`plane_window_microkernel`). Run by one
    /// plane, each unit on its own block; it reads `a` and `b`, writes `out`, and issues no
    /// barrier.
    ///
    /// # Assumptions
    ///
    /// - `plane` is one plane's region of a partitioning whose units cover `out`, `a` and `b`.
    ///
    /// # Guarantees
    ///
    /// - Each unit's block of `out` holds `a · b`, whatever it held; `a` and `b` are only read.
    pub fn matmul(&self, plane: &Region, a: &Tile, b: &Tile, out: &Tile) {
        plane_window_microkernel(plane, a, b, out, self.block)
    }
}

fn select_box_block(hw: &Hardware) -> SoftwareMatmul {
    match hw.unit_dispatch() {
        UnitDispatch::Sweeping { .. } => {
            SoftwareMatmul::with_register_budget(SWEPT_UNIT_REGISTER_COUNT).split_edge()
        }
        UnitDispatch::Spread => {
            SoftwareMatmul::with_register_budget(SPREAD_UNIT_REGISTER_COUNT).component_fanout()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    const C: Dimension = Dimension(0);

    #[test]
    fn for_box_selects_sweeping_and_spread_register_budgets() {
        let leaf = Space::new(&[(C, 4)]);
        let cpu = PlaneWindowMatmulMicrokernel::for_box(&devices::cpu_12(), &leaf, C);
        assert_eq!(
            cpu.software_matmul(),
            SoftwareMatmul::with_register_budget(SWEPT_UNIT_REGISTER_COUNT).split_edge()
        );

        let gpu = PlaneWindowMatmulMicrokernel::for_box(
            &devices::lacking_every_feature(devices::m2_pro()),
            &leaf,
            C,
        );
        assert_eq!(
            gpu.software_matmul(),
            SoftwareMatmul::with_register_budget(SPREAD_UNIT_REGISTER_COUNT).component_fanout()
        );
    }
}
