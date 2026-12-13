use super::plan::UnitRegistersPlan;
use crate::matmul::unit::{
    UnitRegistersBlock, UnitRegistersMatmulMicrokernelSettings, unit_registers_microkernel,
};
use crate::matmul::{
    MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRows, MatmulStatement,
    MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::{Levels, Region, SoftwareMatmul, Space, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube};
use cubek_std::layout::BindingOrder;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};
use cubek_std::{Hardware, UNIT_REGISTERS};

/// A block of the output one unit owns, summed in registers while it walks `K`, as its settings
/// size it. It asks nothing of the hardware, so it is its block and the order it reads the rhs
/// in. Where its work item holds every row whole, the block holds all of them, compiled in.
///
/// It reads the rhs along the dimension its buffer runs: a col rhs down `K`, a line of it merged
/// with a line of the lhs into each cell, and a row rhs, or one lined along neither dimension,
/// along `N`, lined with the output's cells.
///
/// # Guarantees
///
/// - Its values are private and resolved together by the constructor that built it, so no caller
///   sets one out of step with the others; one `candidates` yields serves the item it was built for.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRegistersMatmulMicrokernel {
    /// Its block, the order each operand is read in and the caller's dimensions.
    #[cube(comptime)]
    plan: UnitRegistersPlan,
}

#[cube]
impl UnitRegistersMatmulMicrokernel {
    /// `sum += a · b` over one step `step` of one unit's block (`unit_registers_microkernel`),
    /// run by one unit alone, which reads `a` and `b` and adds into `sum`; no barrier.
    ///
    /// # Assumptions
    ///
    /// - `sum` is the unit's register accumulator of its block, which the caller opens, walks
    ///   through `K` and drains.
    /// - `step` is one step of that walk, inside the regions `sum`, `a` and `b` cover.
    ///
    /// # Guarantees
    ///
    /// - The unit's block of `sum` holds what it held plus `a · b` over `step`; `a` and `b` are
    ///   only read.
    pub fn matmul(&self, step: &Region, sum: &Tile, a: &Tile, b: &Tile) {
        unit_registers_microkernel(step, sum, a, b)
    }
}

impl UnitRegistersMatmulMicrokernel {
    /// The most rows a block holds where it holds every row whole: each row is a row of the
    /// block the kernel unrolls, compiled in.
    pub const MAX_WHOLE_ROWS: usize = 8;

    /// What a work item holding no rows, or more than a block holds whole, is declined with.
    pub const WHOLE_ROWS_OUT_OF_RANGE: Decline = Decline::Unserved {
        why: "the unit microkernel holds from one to `UnitRegistersMatmulMicrokernel::MAX_WHOLE_ROWS` rows whole, each a row of the block it unrolls",
    };

    /// The block one unit owns, and how deep one step of its walk reads.
    pub fn block(&self) -> UnitRegistersBlock {
        self.plan.block
    }

    /// 32-bit registers one unit keeps its block in: its accumulator, and one step's rows of the
    /// lhs and columns of the rhs.
    ///
    /// # Guarantees
    ///
    /// - A lower bound on what the compiled kernel holds, which adds addressing and loop state.
    pub fn registers_per_unit(&self, item: &MatmulWorkItem) -> u32 {
        self.plan.registers_per_unit(item)
    }

    /// The software matmul a unit's sum opens as: its accumulator's cells, unrolled while they fit
    /// a unit's registers. An accumulator past them, such as an attention unit's sum over a
    /// 512-wide value dim, walks its cells at runtime.
    pub fn software_matmul(&self) -> SoftwareMatmul {
        Self::register_budget()
    }

    /// [`software_matmul`](Self::software_matmul) with partials: with a col rhs, each cell keeps
    /// one partial sum per lane of a `K` line and reduces them once at the drain, instead of a
    /// horizontal sum every step. Only for an accumulator read solely at its drain, like a matmul's
    /// output; an attention score is read by its softmax first and uses `software_matmul`.
    pub fn drained_software_matmul(&self) -> SoftwareMatmul {
        Self::register_budget().partials()
    }

    /// The block alone, `rows × columns` of the output with every contracted axis left whole, for
    /// a contraction the leaf walks itself: a gathered operand's taps, which a register
    /// accumulator cannot step.
    pub fn block_tiling(&self) -> Levels {
        self.plan.block_tiling()
    }

    /// The software matmul a memory window is accumulated under: unrolled while its cells fit a
    /// unit's registers.
    pub fn register_budget() -> SoftwareMatmul {
        SoftwareMatmul::with_register_budget(UNIT_REGISTERS as usize)
    }

    /// What it asks of its reads whatever its block: a col rhs is lined with the lhs, any other
    /// with the output.
    pub fn lined(&self) -> VectorRequirement<MatmulOperand> {
        self.plan.lined()
    }

    /// The region of its block along the caller's dimensions: what its registers compute at once.
    ///
    /// # Guarantees
    ///
    /// - It spans the dimensions its levels are stated along, `m` by `n` by `k`, at the block's
    ///   rows, columns and depth.
    pub fn region(&self) -> Space {
        self.plan.region()
    }
}

/// Its block, and the order it reads the rhs in.
impl core::fmt::Display for UnitRegistersMatmulMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(&self.plan, f)
    }
}

impl Microkernel for UnitRegistersMatmulMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = UnitRegistersMatmulMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the unit microkernel asks nothing of the hardware";

    /// Its [`RACED`](UnitRegistersMatmulMicrokernelSettings::RACED) blocks, the same on every
    /// device.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::RACED.to_vec()
    }

    /// A work item holding every row whole holds from one to
    /// [`MAX_WHOLE_ROWS`](Self::MAX_WHOLE_ROWS) of them; one that tiles them, any.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        admitted(item)
    }

    /// The block the settings size, every row of a work item that holds them whole, reading the rhs
    /// along the dimension its buffer runs. It asks nothing of the hardware, so every device runs
    /// it.
    fn candidates(
        _hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let rhs = match item.layouts.rhs {
            MatmulLayout::Col => BindingOrder::InBufferOrder,
            MatmulLayout::Row | MatmulLayout::Strided => BindingOrder::Stated,
        };
        rows_held(item, settings.rows)
            .map(|rows| Self {
                plan: UnitRegistersPlan {
                    block: UnitRegistersBlock {
                        rows,
                        columns: settings.columns,
                        depth: settings.depth,
                    },
                    orders: MatmulOperands {
                        rhs,
                        ..MatmulOperands::all(BindingOrder::Stated)
                    },
                    dimensions: item.dimensions,
                },
            })
            .into_iter()
    }

    /// The lhs's step is the block's depth down `K`, the rhs's its extent along its own contiguous
    /// dimension, and the output's one value for a col rhs, the block's columns for a row rhs.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<MatmulOperand>) {
        for requirement in self.plan.requirements() {
            vectorization.require(requirement);
        }
    }

    /// It holds its block in registers and contracts it with the device's vector arithmetic: the
    /// work. Its steps' reads are its routine's to count, which places its units.
    fn estimate(
        &self,
        item: &MatmulWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: self.plan.registers_per_unit(item),
        });
    }
}

impl MatmulMicrokernel for UnitRegistersMatmulMicrokernel {
    /// Its tiling is the levels inside one unit's block, which a routine states the rest of the
    /// partitioning around: one step of the block, walked through all of `K`.
    fn statement(&self) -> MatmulStatement {
        self.plan.statement()
    }
}

/// The rows a unit's block holds of `item`: every one where it holds them whole, from one to
/// [`MAX_WHOLE_ROWS`](UnitRegistersMatmulMicrokernel::MAX_WHOLE_ROWS), and `tiled` where it tiles
/// them. None for an item holding none whole, or more.
fn rows_held(item: &MatmulWorkItem, tiled: NonZeroUsize) -> Option<NonZeroUsize> {
    match item.rows {
        MatmulRows::Whole(rows) if rows <= UnitRegistersMatmulMicrokernel::MAX_WHOLE_ROWS => {
            NonZeroUsize::new(rows)
        }
        MatmulRows::Whole(_) => None,
        MatmulRows::Tiled => Some(tiled),
    }
}

/// Why `item` is one no unit's block serves, if it is.
fn admitted(item: &MatmulWorkItem) -> Result<(), Decline> {
    rows_held(item, NonZeroUsize::MIN)
        .map(drop)
        .ok_or(UnitRegistersMatmulMicrokernel::WHOLE_ROWS_OUT_OF_RANGE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{MatmulDestination, MatmulDimensions, MatmulReading};
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{KI, MI, NI};
    use cubek_std::microkernel::OperandSource;

    /// A unit's block spans the dimensions its item states the product along, inside a packed
    /// input's blocks as well as over `M`, `N` and `K`.
    #[test]
    fn region_spans_the_items_dimensions() {
        let f32 = ElemType::Float(FloatKind::F32);
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f32),
            sum: f32,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let settings = UnitRegistersMatmulMicrokernelSettings::DEFAULT;
        let unit =
            UnitRegistersMatmulMicrokernel::candidates(&devices::strix_halo(), &item, &settings)
                .next()
                .expect("a unit holds any tiled item");
        assert_eq!(unit.region(), Space::new(&[(MI, 4), (NI, 4), (KI, 4)]));
    }
}
