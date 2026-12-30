use super::microkernel::unit_registers_microkernel;
use super::plan::UnitRegistersPlan;
use crate::matmul::unit::{UnitRegistersBlock, UnitRegistersMatmulMicrokernelSettings};
use crate::matmul::{
    MatmulDimensions, MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRows,
    MatmulStatement, MatmulWorkItem,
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

/// The most partials a unit keeps, half its registers: past that too few are left to read its
/// operands in.
const MAX_PARTIAL_COUNT: u32 = UNIT_REGISTERS.div_ceil(2);

/// A block of the output one unit owns, summed in registers while it walks `K`, as its settings
/// size it. It asks nothing of the hardware, so it is its block and the order it reads the rhs
/// in. Where its work item holds every row whole, the block holds all of them, compiled in.
///
/// It reads the rhs along the dimension its buffer runs: a col rhs down `K`, a line of it merged
/// with a line of the lhs into each cell, and a row rhs, or one lined along neither dimension,
/// along `N`, lined with the output's cells.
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
    pub const MAX_WHOLE_ROW_COUNT: usize = 8;

    /// What a work item holding no rows, or more than a block holds whole, is declined with.
    pub const WHOLE_ROWS_OUT_OF_RANGE: Decline = Decline::Unserved {
        why: "the unit microkernel holds from one to \
              `UnitRegistersMatmulMicrokernel::MAX_WHOLE_ROW_COUNT` rows whole, each a row of the \
              block it unrolls",
    };

    /// The block one unit owns, and how deep one step of its walk reads.
    pub fn block(&self) -> UnitRegistersBlock {
        self.plan.block
    }

    /// The dimensions its block lies along.
    pub fn dimensions(&self) -> MatmulDimensions {
        self.plan.dimensions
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
    /// horizontal sum every step.
    ///
    /// # Assumptions
    ///
    /// - The accumulator opened on it is read only at its drain, as a matmul's output is; one read
    ///   before, as an attention score is by its softmax, opens on `software_matmul`.
    pub fn drained_software_matmul(&self) -> SoftwareMatmul {
        Self::register_budget().partials()
    }

    /// [`drained_software_matmul`](Self::drained_software_matmul) while its partials leave the unit
    /// registers to read its operands in, [`software_matmul`](Self::software_matmul) past that.
    ///
    /// # Assumptions
    ///
    /// - `drained_software_matmul`'s.
    pub fn widest_software_matmul(&self) -> SoftwareMatmul {
        let block = self.block();
        let partials = block.rows.get() * block.columns.get() * block.depth.get();
        match partials <= MAX_PARTIAL_COUNT as usize {
            true => self.drained_software_matmul(),
            false => self.software_matmul(),
        }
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
    /// [`MAX_WHOLE_ROW_COUNT`](Self::MAX_WHOLE_ROW_COUNT) of them; one that tiles them, any.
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
/// [`MAX_WHOLE_ROW_COUNT`](UnitRegistersMatmulMicrokernel::MAX_WHOLE_ROW_COUNT), and `tiled`
/// where it tiles them. None for an item holding none whole, or more.
fn rows_held(item: &MatmulWorkItem, tiled: NonZeroUsize) -> Option<NonZeroUsize> {
    match item.rows {
        MatmulRows::Whole(rows) if rows <= UnitRegistersMatmulMicrokernel::MAX_WHOLE_ROW_COUNT => {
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
    use crate::matmul::{MatmulDestination, MatmulReading};
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{KI, MI, NI};
    use cubek_std::microkernel::OperandSource;

    /// An `f32` item whose rows a stage tiles, its rhs laid `rhs`, over `M`, `N` and `K`.
    fn tiled(rhs: MatmulLayout) -> MatmulWorkItem {
        let f32 = ElemType::Float(FloatKind::F32);
        MatmulWorkItem {
            elements: MatmulOperands::all(f32),
            sum: f32,
            layouts: MatmulOperands {
                rhs,
                ..MatmulOperands::all(MatmulLayout::Row)
            },
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// The first unit the default settings yield for `item`, if any.
    fn unit(item: &MatmulWorkItem) -> Option<UnitRegistersMatmulMicrokernel> {
        let settings = UnitRegistersMatmulMicrokernelSettings::DEFAULT;
        UnitRegistersMatmulMicrokernel::candidates(&devices::strix_halo(), item, &settings).next()
    }

    /// A unit's block spans the dimensions its item states the product along, inside a packed
    /// input's blocks as well as over `M`, `N` and `K`.
    #[test]
    fn region_spans_the_items_dimensions() {
        let item = MatmulWorkItem {
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            ..tiled(MatmulLayout::Row)
        };
        let unit = unit(&item).expect("a unit holds any tiled item");
        assert_eq!(unit.region(), Space::new(&[(MI, 4), (NI, 4), (KI, 4)]));
    }

    /// Rows held whole are the block's rows from one to `MAX_WHOLE_ROW_COUNT`; outside them no
    /// block is yielded and `admits` declines.
    #[test]
    fn whole_rows_past_the_bound_yield_no_block() {
        let whole = |rows| MatmulWorkItem {
            rows: MatmulRows::Whole(rows),
            ..tiled(MatmulLayout::Row)
        };
        let max = UnitRegistersMatmulMicrokernel::MAX_WHOLE_ROW_COUNT;
        for rows in [0, max + 1] {
            assert!(unit(&whole(rows)).is_none(), "{rows} rows");
            assert_eq!(
                UnitRegistersMatmulMicrokernel::admits(&whole(rows)),
                Err(UnitRegistersMatmulMicrokernel::WHOLE_ROWS_OUT_OF_RANGE)
            );
        }
        let held = unit(&whole(max)).expect("a unit holds the most rows whole");
        assert_eq!(held.block().rows.get(), max);
        assert_eq!(UnitRegistersMatmulMicrokernel::admits(&whole(max)), Ok(()));
    }

    /// A col rhs is read down `K`, lined with the lhs, and the output written a value at a time;
    /// a row rhs, or one lined along neither dimension, along `N`, lined with the output, which is
    /// written the block's columns at a time.
    #[test]
    fn the_rhs_layout_picks_its_reads_and_the_outputs() {
        let requirements = |rhs| {
            let unit = unit(&tiled(rhs)).expect("a unit holds any tiled item");
            let mut vectorization = Vectorization::new();
            unit.vectorize(&(), &mut vectorization);
            (unit.lined(), vectorization)
        };
        let access = |operand, elements| VectorRequirement::Access { operand, elements };
        let together = |with| VectorRequirement::Together {
            operand: MatmulOperand::Rhs,
            with,
        };
        let (lined, col) = requirements(MatmulLayout::Col);
        assert_eq!(lined, together(MatmulOperand::Lhs));
        assert_eq!(
            col,
            expected([
                access(MatmulOperand::Lhs, 4),
                access(MatmulOperand::Rhs, 4),
                access(MatmulOperand::Out, 1),
                together(MatmulOperand::Lhs),
            ])
        );
        for rhs in [MatmulLayout::Row, MatmulLayout::Strided] {
            let (lined, row) = requirements(rhs);
            assert_eq!(lined, together(MatmulOperand::Out), "{rhs:?}");
            assert_eq!(
                row,
                expected([
                    access(MatmulOperand::Lhs, 4),
                    access(MatmulOperand::Rhs, 4),
                    access(MatmulOperand::Out, 4),
                    together(MatmulOperand::Out),
                ]),
                "{rhs:?}"
            );
        }
    }

    /// The vectorization holding exactly `requirements`.
    fn expected(
        requirements: [VectorRequirement<MatmulOperand>; 4],
    ) -> Vectorization<MatmulOperand> {
        let mut vectorization = Vectorization::new();
        for requirement in requirements {
            vectorization.require(requirement);
        }
        vectorization
    }
}
