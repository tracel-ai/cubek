use super::box_side::BoxSide;
use super::plan::{CubeStagedRegistersPlan, CubeStagedRegistersReads, DECODED};
use super::resolved::{
    CubeStagedRegistersMatmulResolution, CubeStagedRegistersMatmulResolved, CubeStagedRegistersWalk,
};
use super::settings::CubeStagedRegistersMatmulMicrokernelSettings;
use crate::matmul::cube::MatmulCubeSpace;
use crate::matmul::unit::{UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings};
use crate::matmul::{
    MatmulDim, MatmulLayout, MatmulLines, MatmulMicrokernel, MatmulOperand, MatmulOperands,
    MatmulRows, MatmulStage, MatmulStagingCount, MatmulStatement, MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::quant::scheme::QuantStore;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::stage::{RingFill, RingRoom, RingShape, StagedOperands};
use cubecl::tile::{Dimension, Space};
use cubek_std::layout::stored::Packing;
use cubek_std::matmul_dimensions::{K, KB};
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, RingLayout, StagedOperand,
    UnitWork,
};
use cubek_std::{Hardware, UNIT_REGISTERS};

/// A box of the output one cube owns, both operands of a step of `K` staged for its units, each
/// summing the block of cells it is dealt in its registers.
///
/// It asks for no matrix instruction and no plane operation, only barriers and shared memory. Its
/// stages hold a float input in `f32` whatever it is stored in, so no unit computes in an element
/// the device is slow at, and a packed input's values, decoded once a cube.
///
/// Its stages of the rhs lie along `N`, the direction a unit's products share an lhs value in, a
/// col rhs's too: its fill reads runs of `K` and lands each across the rows of the stage
/// ([`MatmulLines::WordsAlongK`]).
///
/// It contracts along `K` alone:
/// [`CubeUnitsMatmulMicrokernel`](crate::matmul::cube::CubeUnitsMatmulMicrokernel) walks several
/// contracted dimensions, as a convolution's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersMatmulMicrokernel {
    plan: CubeStagedRegistersPlan,
}

impl CubeStagedRegistersMatmulMicrokernel {
    /// What a work item holding every row whole is declined with.
    pub const ROWS_HELD_WHOLE: Decline = Decline::Unserved {
        why: "a cube staging for its units' registers cuts the rows into boxes",
    };

    /// What a work item whose lhs is packed along its rows is declined with.
    pub const LHS_PACKED_ALONG_ROWS: Decline = Decline::Unserved {
        why: "a cube staging for its units' registers reads the lhs along K, which a packed lhs \
              whose words run along M is not stored in",
    };

    /// What a work item whose packed input lies in elements of its own is declined with.
    pub const PACKED_OUTSIDE_WORDS: Decline = Decline::Unserved {
        why: "a cube staging for its units' registers decodes a packed input out of u32 words",
    };

    /// The dimensions its routine's cubes take their boxes along.
    pub fn box_dimensions(&self) -> Vec<Dimension> {
        self.plan.box_dimensions()
    }

    /// The dimension one line of `operand`'s binding runs along.
    pub fn lined_along(&self, operand: MatmulOperand) -> MatmulDim {
        self.plan.lined_along(operand)
    }

    /// Values of `K` one step of a unit's walk contracts.
    pub fn step_depth(&self) -> usize {
        self.plan.cell.block().depth.get()
    }

    /// Stages in flight while its units contract one, that one included.
    pub fn stage_count(&self) -> usize {
        self.plan.pipelining.stage_count()
    }

    /// The units one plane of its cubes is launched as wide as.
    pub fn plane_width(&self) -> usize {
        self.plan.plane_width()
    }

    /// This microkernel as `hw` runs it for `item`, one of its stages covering `stage`.
    ///
    /// # Guarantees
    ///
    /// - A slot is counted at no fewer bytes than its stages declare at any width an operand binds
    ///   at, and the ring at one for every stage in flight, the most the tile lays out: which fills
    ///   the units hold in registers instead is the tile's to find as the kernel expands.
    pub fn resolve(
        &self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        stage: &MatmulStage,
    ) -> CubeStagedRegistersMatmulResolution {
        let storage = self.plan.storage(stage.space());
        let staged = self.staged_operands(item, stage);
        let stage_bytes = staged
            .iter()
            .zip(MatmulOperand::INPUTS)
            .map(|(staged, operand)| {
                staged.bytes(hw, item.sources.get(operand), &storage) * stage.blocks_of(operand)
            })
            .sum();
        let room = RingRoom {
            stage_bytes,
            budget_bytes: hw.shared_memory_budget(),
        };
        CubeStagedRegistersMatmulResolution {
            walk: CubeStagedRegistersMatmulResolved::new(CubeStagedRegistersWalk {
                cell: self.plan.cell,
                decoded: self.decoded(),
                pipelining: self.plan.pipelining,
                room,
            }),
            storage,
            ring: RingLayout::new(room, self.plan.pipelining, RingFill::Unheld),
        }
    }
}

impl core::fmt::Display for CubeStagedRegistersMatmulMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(&self.plan, f)
    }
}

impl Microkernel for CubeStagedRegistersMatmulMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = CubeStagedRegistersMatmulMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = MatmulCubeSpace;

    const DECLINE: &'static str =
        "a cube staging for its units' registers asks nothing of the instructions";

    /// Its [`RACED`](CubeStagedRegistersMatmulMicrokernelSettings::RACED) boxes, the same on every
    /// device.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::RACED.to_vec()
    }

    /// Tiled rows, each packed input in words, the lhs's along `K`.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        if item.rows != MatmulRows::Tiled {
            return Err(Self::ROWS_HELD_WHOLE);
        }
        let packings = item.packings();
        if [packings.lhs, packings.rhs]
            .into_iter()
            .flatten()
            .any(|packing| !matches!(packing.scheme.store, QuantStore::PackedU32(_)))
        {
            return Err(Self::PACKED_OUTSIDE_WORDS);
        }
        match packings.lhs.map(|packing| packing.operand.lined()) {
            None | Some(K) => Ok(()),
            Some(_) => Err(Self::LHS_PACKED_ALONG_ROWS),
        }
    }

    /// One for each way the inputs can be bound, the fewest loads a value first. The rhs: a col one
    /// in runs of `K` across a stage lying along `N`, or in the order of its buffer, `K` innermost
    /// in the stage too, whose lines a cell contracts whole; any other along `N`. Each float input
    /// as its words, decoded in the fill, or as its elements, staged as they are: what an input
    /// whose rows start partway into a word is read as. Which of them its buffers admit is its
    /// routine's to check.
    fn candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let stage_depth = stage_depth_in(item, settings.stage_depth);
        rhs_bindings(item).into_iter().flat_map(move |binding| {
            let depth = match binding.layout {
                MatmulLayout::Col => stage_depth,
                MatmulLayout::Row | MatmulLayout::Strided => {
                    greatest_common_divisor(settings.unit.depth, stage_depth)
                }
            };
            let cell = cell(hw, item, binding.layout, depth);
            float_lines(item, MatmulOperand::Lhs)
                .iter()
                .filter_map(move |&lhs| {
                    let reads = CubeStagedRegistersReads {
                        lines: MatmulOperands {
                            lhs,
                            rhs: binding.lines,
                            out: MatmulLines::AsStored,
                        },
                        stage_depth,
                    };
                    cell.map(|cell| Self {
                        plan: CubeStagedRegistersPlan::new(settings, cell, item, reads),
                    })
                })
        })
    }

    fn vectorize(&self, _: &MatmulCubeSpace, vectorization: &mut Vectorization<MatmulOperand>) {
        for requirement in self.plan.requirements() {
            vectorization.require(requirement);
        }
    }

    /// Its ring: both operands read once a cube and staged in the element it contracts, every
    /// plane reading its rows and columns of them back; and its units' vector arithmetic.
    fn estimate(
        &self,
        item: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        let stage = self.stage_of(cube_space);
        let staged = self.staged_operands(item, &stage);
        let in_flight = self.plan.pipelining.stage_count();
        let ring = RingShape {
            in_flight,
            slot_count: in_flight,
            held: false,
        };
        let columns = MatmulStage::spanned(stage.space(), self.plan.dimensions.n);
        let count = MatmulStagingCount {
            fill: StagedOperand::stage_fill(&staged),
            ..MatmulStagingCount::new(&cube_space.space, &stage, self.plan.orders(), ring, columns)
        };
        let boxes = count.boxes(&cube_space.space);
        let mut staging = count.staging(item, &cube_space.space);
        let [lhs, rhs] = [(0, boxes.lhs), (1, boxes.rhs)]
            .map(|(input, values)| values * staged[input].element.size() as u64);
        let planes = |side: &BoxSide| (side.plane_count * side.block_plane_count) as u64;
        staging.shared_writes = lhs + rhs;
        staging.shared_reads = lhs * planes(&self.plan.columns) + rhs * planes(&self.plan.rows);
        estimate.staging = Some(staging);
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: self.plan.registers_per_unit(item).min(UNIT_REGISTERS),
        });
    }
}

impl MatmulMicrokernel for CubeStagedRegistersMatmulMicrokernel {
    fn statement(&self) -> MatmulStatement {
        self.plan.statement()
    }
}

impl CubeStagedRegistersMatmulMicrokernel {
    /// The element its stages hold what lies in words in, none where it reads no input so.
    fn decoded(&self) -> Option<ElemType> {
        self.plan.reads().decoded_stage()
    }

    /// What a stage holds of one block of each input of `item`, the lhs first: a float one read out
    /// of words decoded as a packed one is.
    fn staged_operands(&self, item: &MatmulWorkItem, stage: &MatmulStage) -> Vec<StagedOperand> {
        let reads = self.plan.reads();
        let elements = item
            .elements
            .map(|operand, element| reads.get(operand).staged().unwrap_or(element));
        let staged = stage.operands(
            StagedOperands::Both,
            elements,
            self.plan.orders(),
            reads,
            item.packings(),
        );
        staged
            .into_iter()
            .zip(MatmulOperand::INPUTS)
            .map(|(staged, operand)| match self.plan.lines.get(operand) {
                _ if item.packings().get(operand).is_some() => staged,
                MatmulLines::AsStored | MatmulLines::WholeWords => staged,
                MatmulLines::Words | MatmulLines::WordsAlongK => {
                    staged.decoded_by_fill(item.elements.get(operand).size_bits())
                }
            })
            .collect()
    }

    /// The box one stage holds of `cube_space`.
    fn stage_of(&self, cube_space: &MatmulCubeSpace) -> MatmulStage {
        let depth = self.plan.stage_depth.get();
        let extents: Vec<_> = cube_space
            .space
            .extents()
            .map(|(dimension, extent)| match dimension {
                KB => (dimension, 1),
                dimension if dimension == self.plan.dimensions.k => (dimension, depth),
                dimension => (dimension, extent),
            })
            .collect();
        MatmulStage::new(Space::new(&extents), self.plan.dimensions)
    }
}

/// One way a launch can bind the rhs.
#[derive(Clone, Copy)]
struct RhsBinding {
    /// How the cells read it: a col one along `K`, any other along `N`.
    layout: MatmulLayout,
    lines: MatmulLines,
}

/// The ways a launch can bind the rhs of `item`, the fewest loads a value first: a float one beside
/// a packed lhs in the contiguous rows a launch reads it in.
fn rhs_bindings(item: &MatmulWorkItem) -> Vec<RhsBinding> {
    let packing = item.packings().rhs;
    let layout = match (packing, item.blocks) {
        (Some(packing), _) => MatmulLayout::of_packing(&packing, MatmulOperand::Rhs),
        (None, Some(_)) => MatmulLayout::Row,
        (None, None) => item.layouts.rhs,
    };
    let in_words = packing.is_some() || in_float_words(item, MatmulOperand::Rhs);
    let across = (layout == MatmulLayout::Col && in_words && !packing.is_some_and(in_tiles))
        .then_some(RhsBinding {
            layout: MatmulLayout::Row,
            lines: MatmulLines::WordsAlongK,
        });
    let along = float_lines(item, MatmulOperand::Rhs)
        .iter()
        .map(|&lines| RhsBinding { layout, lines });
    across.into_iter().chain(along).collect()
}

/// The lines a launch can bind `operand` of `item` in along the dimension it is bound innermost
/// along, the fewest loads a value first.
fn float_lines(item: &MatmulWorkItem, operand: MatmulOperand) -> &'static [MatmulLines] {
    match item.packings().get(operand).is_none() && in_float_words(item, operand) {
        true => &[MatmulLines::Words, MatmulLines::AsStored],
        false => &[MatmulLines::AsStored],
    }
}

/// Whether the fill can decode `operand`, a float input of `item`, out of words into the element
/// the sum is in.
fn in_float_words(item: &MatmulWorkItem, operand: MatmulOperand) -> bool {
    item.sum == DECODED && matches!(item.elements.get(operand), ElemType::Float(_))
}

/// Whether `packing` is stored in tile order.
fn in_tiles(packing: Packing) -> bool {
    packing.operand.tile_order().is_some()
}

/// `stage_depth`, or the deepest part of it whole scale blocks of `item` hold a whole number of.
fn stage_depth_in(item: &MatmulWorkItem, stage_depth: NonZeroUsize) -> NonZeroUsize {
    item.blocks
        .map(|blocks| blocks.dimensions(K))
        .filter(|[(_, block_count), _]| *block_count > 1)
        .and_then(|[_, (_, block_value_count)]| NonZeroUsize::new(block_value_count))
        .map_or(stage_depth, |block| {
            greatest_common_divisor(stage_depth, block)
        })
}

fn greatest_common_divisor(left: NonZeroUsize, right: NonZeroUsize) -> NonZeroUsize {
    match NonZeroUsize::new(left.get() % right) {
        None => right,
        Some(rest) => greatest_common_divisor(right, rest),
    }
}

/// The unit microkernel summing one cell of `item`, `depth` deep, its rhs lined as `layout` says.
fn cell(
    hw: &Hardware,
    item: &MatmulWorkItem,
    layout: MatmulLayout,
    depth: NonZeroUsize,
) -> Option<UnitRegistersMatmulMicrokernel> {
    let item = MatmulWorkItem {
        layouts: MatmulOperands {
            rhs: layout,
            ..item.layouts
        },
        ..*item
    };
    let settings = UnitRegistersMatmulMicrokernelSettings {
        rows: NonZeroUsize::MIN,
        columns: NonZeroUsize::MIN,
        depth,
    };
    UnitRegistersMatmulMicrokernel::candidates(hw, &item, &settings).next()
}
