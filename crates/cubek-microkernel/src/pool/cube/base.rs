use super::microkernel::cube_max_pool_microkernel;
use super::settings::CubeMaxPoolMicrokernelSettings;
use crate::pool::{PoolCubeSpace, PoolOperand, PoolWorkItem};
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// One block of a cube's walk: every output cell of it the largest tap of its window.
///
/// Every device runs it, and it holds nothing a device changes.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeMaxPoolMicrokernel {}

#[cube]
impl CubeMaxPoolMicrokernel {
    /// Every output cell of `block` the largest of its window's taps of `input`, written to
    /// `output`: this plane's rows, then this unit's columns and channel lines.
    ///
    /// # Assumptions
    ///
    /// - `block` is a block of a cube's walk whose levels below it are a plane's rows and a unit's
    ///   cells, and `output` and `input` are tiles at `block`, `input` spanning the tap dimensions
    ///   `output` omits.
    /// - Every tap past `input`'s edge is masked, and `input` stores its values unpacked.
    /// - The operands are bound at a width [`vectorize`](Microkernel::vectorize) admits for the
    ///   box the launch's cubes cover.
    ///
    /// # Guarantees
    ///
    /// - Each unit writes every output cell of its own and reads only its own windows: no two
    ///   units touch one cell of `output`, and it issues no barrier.
    /// - Every output cell holds the largest tap of its window that lies inside the input,
    ///   whatever it held: a NaN tap wins, and a window with no tap inside holds the element's
    ///   lowest value (`-inf` for a float).
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the operands do not span what the Assumptions state.
    pub fn pool(&self, block: &Region, output: &Tile, input: &Tile) {
        cube_max_pool_microkernel(block, output, input)
    }
}

impl Microkernel for CubeMaxPoolMicrokernel {
    type WorkItem = PoolWorkItem;
    type Settings = CubeMaxPoolMicrokernelSettings;
    type Operand = PoolOperand;
    type CubeSpace = PoolCubeSpace;

    const DECLINE: &'static str = "the cube max pool runs on every device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![CubeMaxPoolMicrokernelSettings]
    }

    fn candidates(
        _hw: &Hardware,
        _item: &PoolWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self {})
    }

    /// Its units read the input and write the output in lines along the channels, a line of the
    /// input beside a line of the output: the width divides the channels a unit holds.
    fn vectorize(
        &self,
        cube_space: &PoolCubeSpace,
        vectorization: &mut Vectorization<PoolOperand>,
    ) {
        for requirement in channel_requirements(cube_space.channel_count) {
            vectorization.require(requirement);
        }
    }

    /// It holds the outputs it reduces into: a lower bound, the registers it keeps live.
    fn estimate(
        &self,
        item: &PoolWorkItem,
        _: &PoolCubeSpace,
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: item.output_count as u32,
        });
    }
}

/// A unit's lines of the input and the output, each dividing its `channel_count` channels, one
/// line of each per step.
fn channel_requirements(channel_count: usize) -> [VectorRequirement<PoolOperand>; 3] {
    [
        VectorRequirement::Access {
            operand: PoolOperand::Input,
            elements: channel_count,
        },
        VectorRequirement::Access {
            operand: PoolOperand::Output,
            elements: channel_count,
        },
        VectorRequirement::Together {
            operand: PoolOperand::Input,
            with: PoolOperand::Output,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;
    use cubek_std::microkernel::CubeFootprint;

    const SETTINGS: CubeMaxPoolMicrokernelSettings = CubeMaxPoolMicrokernelSettings;
    const ITEM: PoolWorkItem = PoolWorkItem { output_count: 12 };

    #[test]
    fn it_runs_on_a_device_lacking_every_feature() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        assert!(CubeMaxPoolMicrokernel::best(&hw, &ITEM, &SETTINGS).is_ok());
    }

    /// Lines of eight where a unit holds 24 channels, of two where it holds six, the input's as
    /// wide as the output's.
    #[test]
    fn its_lines_divide_the_channels_a_unit_holds() {
        const WIDEST_COUNT: usize = 8;
        let widths = [24, 6].map(|channel_count| {
            let mut vectorization = Vectorization::new();
            CubeMaxPoolMicrokernel {}
                .vectorize(&PoolCubeSpace { channel_count }, &mut vectorization);
            [PoolOperand::Input, PoolOperand::Output]
                .map(|operand| vectorization.width(operand, |_| WIDEST_COUNT))
        });
        assert_eq!(widths, [[8, 8], [2, 2]]);
    }

    #[test]
    fn it_holds_the_outputs_it_reduces_into() {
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
        let cube_space = PoolCubeSpace { channel_count: 4 };
        CubeMaxPoolMicrokernel {}.estimate(&ITEM, &cube_space, planes, &mut estimate);
        assert_eq!(estimate.work.map(|work| work.registers), Some(12));
    }
}
