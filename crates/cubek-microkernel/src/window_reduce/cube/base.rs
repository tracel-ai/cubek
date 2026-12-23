use super::microkernel::cube_window_reduce_microkernel;
use super::settings::CubeWindowReduceMicrokernelSettings;
use crate::window_reduce::{WindowReduceCubeSpace, WindowReduceOperand, WindowReduceWorkItem};
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// One block of a cube's walk: every output cell combines its gathered window's taps under a
/// compile-time [`Monoid`].
///
/// Runs on every device and holds no device-specific state.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeWindowReduceMicrokernel {
    #[cube(comptime)]
    monoid: Monoid,
}

impl CubeWindowReduceMicrokernel {
    /// Associative monoid combining window taps.
    pub fn monoid(&self) -> Monoid {
        self.monoid
    }
}

#[cube]
impl CubeWindowReduceMicrokernel {
    /// Reduces each output cell of `block` across its gathered window taps of `input` under
    /// [`monoid`](Self::monoid), writing into `output`: this plane's rows, then this unit's
    /// columns and channel lines.
    ///
    /// # Assumptions
    ///
    /// - `block` is a block of a cube's walk whose levels below it are a plane's rows and a unit's
    ///   cells, and `output` and `input` are tiles at `block`, `input` spanning the tap dimensions
    ///   `output` omits.
    /// - Every tap past `input`'s edge is masked with [`monoid`](Self::monoid)'s identity, and
    ///   `input` stores its values unpacked.
    /// - The operands are bound at a width [`vectorize`](Microkernel::vectorize) admits for the
    ///   box the launch's cubes cover.
    ///
    /// # Guarantees
    ///
    /// - Each unit writes every output cell of its own and reads only its own windows: no two
    ///   units touch one cell of `output`, and it issues no barrier.
    /// - Every output cell holds the combination of its in-bounds window taps under
    ///   [`monoid`](Self::monoid), or [`monoid`](Self::monoid)'s identity when no tap lies inside
    ///   the input.
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the operands do not span what the Assumptions state.
    pub fn window_reduce(&self, block: &Region, output: &Tile, input: &Tile) {
        cube_window_reduce_microkernel(block, output, input, comptime!(self.monoid))
    }
}

impl Microkernel for CubeWindowReduceMicrokernel {
    type WorkItem = WindowReduceWorkItem;
    type Settings = CubeWindowReduceMicrokernelSettings;
    type Operand = WindowReduceOperand;
    type CubeSpace = WindowReduceCubeSpace;

    const DECLINE: &'static str = "the cube window reduce runs on every device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![CubeWindowReduceMicrokernelSettings]
    }

    fn candidates(
        _hw: &Hardware,
        item: &WindowReduceWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self {
            monoid: item.monoid,
        })
    }

    fn vectorize(
        &self,
        cube_space: &WindowReduceCubeSpace,
        vectorization: &mut Vectorization<WindowReduceOperand>,
    ) {
        for requirement in requirements_for_channel_count(cube_space.channel_count) {
            vectorization.require(requirement);
        }
    }

    fn estimate(
        &self,
        item: &WindowReduceWorkItem,
        _: &WindowReduceCubeSpace,
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: item.output_count as u32,
        });
    }
}

fn requirements_for_channel_count(
    channel_count: usize,
) -> [VectorRequirement<WindowReduceOperand>; 3] {
    [
        VectorRequirement::Access {
            operand: WindowReduceOperand::Input,
            elements: channel_count,
        },
        VectorRequirement::Access {
            operand: WindowReduceOperand::Output,
            elements: channel_count,
        },
        VectorRequirement::Together {
            operand: WindowReduceOperand::Input,
            with: WindowReduceOperand::Output,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;
    use cubek_std::microkernel::CubeFootprint;

    #[test]
    fn lines_divide_channels_held_by_unit() {
        const WIDEST_COUNT: usize = 8;
        let item = WindowReduceWorkItem {
            monoid: Monoid::Min,
            output_count: 12,
        };
        let mk = CubeWindowReduceMicrokernel::best(
            &devices::h100(),
            &item,
            &CubeWindowReduceMicrokernelSettings,
        )
        .unwrap();
        assert_eq!(mk.monoid(), Monoid::Min);
        let widths = [24, 6].map(|channel_count| {
            let mut vectorization = Vectorization::new();
            mk.vectorize(&WindowReduceCubeSpace { channel_count }, &mut vectorization);
            [WindowReduceOperand::Input, WindowReduceOperand::Output]
                .map(|operand| vectorization.width(operand, |_| WIDEST_COUNT))
        });
        assert_eq!(widths, [[8, 8], [2, 2]]);
    }

    #[test]
    fn estimate_counts_reduced_outputs() {
        let item = WindowReduceWorkItem {
            monoid: Monoid::Sum,
            output_count: 12,
        };
        let mk = CubeWindowReduceMicrokernel::best(
            &devices::h100(),
            &item,
            &CubeWindowReduceMicrokernelSettings,
        )
        .unwrap();
        let planes = CubePlanes { count: 1, width: 1 };
        let mut estimate = KernelEstimate {
            cubes: None,
            cube: CubeFootprint {
                units: 1,
                shared_memory: 0,
            },
            demand: None,
            staging: None,
            work: None,
        };
        mk.estimate(
            &item,
            &WindowReduceCubeSpace { channel_count: 4 },
            planes,
            &mut estimate,
        );
        assert_eq!(estimate.work.map(|work| work.registers), Some(12));
    }
}
