use super::microkernel::cube_interpolate_microkernel;
use super::settings::CubeInterpolateMicrokernelSettings;
use crate::interpolate::{InterpolateCubeSpace, InterpolateOperand, InterpolateWorkItem};
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::{Region, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};
use cubek_std::{Hardware, UnitDispatch};

/// Registers a unit holds its block in where the device sweeps its units over cores, as a CPU
/// runtime does: a core holds a wide block.
const SWEPT_UNIT_REGISTER_COUNT: usize = 256;

/// Registers a unit holds its block in where the device spreads its cubes over workers, as a GPU
/// does: a unit holds a narrow block.
const SPREAD_UNIT_REGISTER_COUNT: usize = 64;

/// One block of a cube's walk: every output cell of it contracts its tap window, weights by
/// samples, in the registers its unit holds.
///
/// Every device runs it: the register block is the one the device's units hold best.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeInterpolateMicrokernel {
    #[cube(comptime)]
    software_matmul: SoftwareMatmul,
}

#[cube]
impl CubeInterpolateMicrokernel {
    /// Every output cell of `block` its window's taps of `input`, each weighted by `weights`,
    /// summed into `output`: this plane's rows, then this unit's columns and channel lines.
    ///
    /// # Assumptions
    ///
    /// - `block` is a block of a cube's walk whose levels below it are a plane's rows and a unit's
    ///   cells, and `output`, `weights` and `input` are tiles at `block`.
    /// - `weights` and `input` span the tap dimensions `output` omits, and `input` reads zero, or
    ///   what its projection clamps to, past its edge.
    /// - The operands are bound at a width [`vectorize`](Microkernel::vectorize) admits for the
    ///   box the launch's cubes cover.
    ///
    /// # Guarantees
    ///
    /// - Each unit writes every output cell of its own and reads only its own windows: no two
    ///   units touch one cell of `output`, and it issues no barrier.
    /// - Every output cell holds the sum over its taps of weight times sample, whatever it held.
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the operands do not span what the Assumptions state.
    pub fn interpolate(&self, block: &Region, output: &Tile, weights: &Tile, input: &Tile) {
        cube_interpolate_microkernel(
            block,
            output,
            weights,
            input,
            comptime!(self.software_matmul),
        )
    }
}

impl Microkernel for CubeInterpolateMicrokernel {
    type WorkItem = InterpolateWorkItem;
    type Settings = CubeInterpolateMicrokernelSettings;
    type Operand = InterpolateOperand;
    type CubeSpace = InterpolateCubeSpace;

    const DECLINE: &'static str = "the cube interpolate runs on every device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![CubeInterpolateMicrokernelSettings]
    }

    /// A unit a core sweeps holds a wide block and splits it along its edge; a unit of a cube
    /// spread over a worker holds a narrow one and spreads its components.
    fn candidates(
        hw: &Hardware,
        _item: &InterpolateWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let software_matmul = match hw.unit_dispatch() {
            UnitDispatch::Sweeping { .. } => {
                SoftwareMatmul::with_register_budget(SWEPT_UNIT_REGISTER_COUNT).split_edge()
            }
            UnitDispatch::Spread => {
                SoftwareMatmul::with_register_budget(SPREAD_UNIT_REGISTER_COUNT).component_fanout()
            }
        };
        core::iter::once(Self { software_matmul })
    }

    /// Its units read the input and write the output in lines along the channels, a line of the
    /// input beside a line of the output: the width divides the channels a unit holds.
    fn vectorize(
        &self,
        cube_space: &InterpolateCubeSpace,
        vectorization: &mut Vectorization<InterpolateOperand>,
    ) {
        for requirement in channel_requirements(cube_space.channel_count) {
            vectorization.require(requirement);
        }
    }

    /// It holds the outputs it accumulates: a lower bound, the registers it keeps live.
    fn estimate(
        &self,
        item: &InterpolateWorkItem,
        _: &InterpolateCubeSpace,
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
fn channel_requirements(channel_count: usize) -> [VectorRequirement<InterpolateOperand>; 3] {
    [
        VectorRequirement::Access {
            operand: InterpolateOperand::Input,
            elements: channel_count,
        },
        VectorRequirement::Access {
            operand: InterpolateOperand::Output,
            elements: channel_count,
        },
        VectorRequirement::Together {
            operand: InterpolateOperand::Input,
            with: InterpolateOperand::Output,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;
    use cubek_std::microkernel::CubeFootprint;

    const SETTINGS: CubeInterpolateMicrokernelSettings = CubeInterpolateMicrokernelSettings;
    const ITEM: InterpolateWorkItem = InterpolateWorkItem { output_count: 12 };

    #[test]
    fn it_runs_on_a_device_lacking_every_feature() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        assert!(CubeInterpolateMicrokernel::best(&hw, &ITEM, &SETTINGS).is_ok());
    }

    #[test]
    fn a_unit_a_core_sweeps_holds_a_wide_block_split_along_its_edge() {
        let microkernel = CubeInterpolateMicrokernel::best(&devices::cpu_12(), &ITEM, &SETTINGS);
        let wide = SoftwareMatmul::with_register_budget(SWEPT_UNIT_REGISTER_COUNT).split_edge();
        assert_eq!(microkernel.map(|it| it.software_matmul), Ok(wide));
    }

    #[test]
    fn a_unit_of_a_spread_cube_holds_a_narrow_block_over_its_components() {
        let microkernel = CubeInterpolateMicrokernel::best(&devices::m2_pro(), &ITEM, &SETTINGS);
        let narrow =
            SoftwareMatmul::with_register_budget(SPREAD_UNIT_REGISTER_COUNT).component_fanout();
        assert_eq!(microkernel.map(|it| it.software_matmul), Ok(narrow));
    }

    /// Lines of eight where a unit holds 24 channels, of two where it holds six, the input's as
    /// wide as the output's.
    #[test]
    fn its_lines_divide_the_channels_a_unit_holds() {
        const WIDEST_COUNT: usize = 8;
        let microkernel = CubeInterpolateMicrokernel::best(&devices::m2_pro(), &ITEM, &SETTINGS)
            .expect("every device runs it");
        let widths = [24, 6].map(|channel_count| {
            let mut vectorization = Vectorization::new();
            microkernel.vectorize(&InterpolateCubeSpace { channel_count }, &mut vectorization);
            [InterpolateOperand::Input, InterpolateOperand::Output]
                .map(|operand| vectorization.width(operand, |_| WIDEST_COUNT))
        });
        assert_eq!(widths, [[8, 8], [2, 2]]);
    }

    #[test]
    fn it_holds_the_outputs_it_accumulates() {
        let microkernel = CubeInterpolateMicrokernel::best(&devices::m2_pro(), &ITEM, &SETTINGS)
            .expect("every device runs it");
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
        let cube_space = InterpolateCubeSpace { channel_count: 4 };
        microkernel.estimate(&ITEM, &cube_space, planes, &mut estimate);
        assert_eq!(estimate.work.map(|work| work.registers), Some(12));
    }
}
