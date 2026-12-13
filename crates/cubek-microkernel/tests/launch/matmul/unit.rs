//! The unit matmul microkernel on one unit's block of the output, the cube's only unit, walking `K`
//! a step of its block at a time.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::space::{ComputeScope, UnitCube};
use cubecl::tile::{Partitioning, Semiring, TileTensor};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
    unit_registers_microkernel,
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{M, N};
use cubek_std::microkernel::Microkernel;

use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperands};

use super::{MatmulElements, MatmulLaunch, OneCube};
use crate::launch::Lines;

/// One unit registers microkernel ready to launch on one unit's block, `steps` steps of `K` deep,
/// its operands `widths` values a line.
#[derive(Debug, Clone)]
pub struct UnitRegistersLaunch {
    pub microkernel: UnitRegistersMatmulMicrokernel,
    pub elements: MatmulElements,
    widths: MatmulOperands<usize>,
    one_cube: OneCube,
}

impl UnitRegistersLaunch {
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        elements: MatmulElements,
        settings: &UnitRegistersMatmulMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        let microkernel =
            UnitRegistersMatmulMicrokernel::best(hw, &elements.work_item(), settings)?;
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let levels = microkernel
            .statement()
            .tiling
            .launch_units(
                &[M, N],
                UnitCube {
                    plane_unit_count: 1,
                    plane_count: 1,
                },
            )
            .build();
        Ok(Self {
            microkernel,
            elements,
            widths: elements.widths(hw, lines, &vectorization),
            one_cube: OneCube::new(levels, ComputeScope::Unit, steps),
        })
    }
}

impl MatmulLaunch for UnitRegistersLaunch {
    fn elements(&self) -> MatmulElements {
        self.elements
    }

    fn shape(&self) -> [usize; 3] {
        self.one_cube.shape
    }

    fn launch(
        &self,
        client: &Client,
        lhs: TensorArg,
        rhs: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let launcher = self.one_cube.launcher(client, 1)?;
        let [lhs, rhs, out] =
            self.elements
                .bound(&launcher, [lhs, rhs, out], self.rhs_layout(), self.widths);
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; it holds no shared memory.
        unsafe {
            unit_registers_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                lhs,
                rhs,
                out,
                launcher.partitioning_arg(),
                self.microkernel,
                [self.elements.sum, self.elements.out],
            );
        }
        Ok(())
    }
}

/// Every unit summing its block, walked within the rhs, and draining it into `out`.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn unit_registers_kernel<EA: Numeric, E: Numeric>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: UnitRegistersMatmulMicrokernel,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let c = out.tile_mut(&partitioning);
    for unit in &partitioning {
        let (c, a, b) = (c.at(&unit), a.at(&unit), b.at(&unit));
        let mut sum = c.register_accumulator::<EA>(
            &a,
            &b,
            microkernel.drained_software_matmul(),
            Semiring::SumProd,
        );
        sum.zero();
        for step in unit.walk_within(&b) {
            unit_registers_microkernel(&step, &sum, &a, &b);
        }
        sum.drained_into(&c);
    }
}
