use super::box_side::BoxSide;
use super::settings::CubeStagedRegistersMatmulMicrokernelSettings;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use crate::matmul::{
    MatmulBlocks, MatmulDim, MatmulDimensions, MatmulLines, MatmulMicrokernel, MatmulOperand,
    MatmulOperands, MatmulRead, MatmulStatement, MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::VectorRequirement;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Levels, Space, StageStorage};
use cubek_std::layout::BindingOrder;
use cubek_std::matmul_dimensions::{KB, M, N};
use cubek_std::microkernel::StageLayout;

/// The element a fill decodes the values it reads out of words into.
pub const DECODED: ElemType = ElemType::Float(FloatKind::F32);

/// What a cube staging for its units' registers resolves to, from which its levels, its stages and
/// its width requirements follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersPlan {
    /// What a unit runs on one cell of its block: one value of the output, a step of `K` deep.
    pub cell: UnitRegistersMatmulMicrokernel,
    /// The box along `M`.
    pub rows: BoxSide,
    /// The box along `N`.
    pub columns: BoxSide,
    /// Values of `K` one stage holds, a whole number of cells deep.
    pub stage_depth: NonZeroUsize,
    pub pipelining: Pipelining,
    pub stage_layout: StageLayout,
    /// What one line of each input's binding holds.
    pub lines: MatmulOperands<MatmulLines>,
    /// The caller's dimensions its levels are stated along.
    pub dimensions: MatmulDimensions,
    /// The block-split space of a product with packed inputs, each at its finest reads, so a stage
    /// is as deep as it asks however many blocks a word of scales covers.
    pub blocks: Option<MatmulBlocks>,
}

/// How a candidate reads the product's inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubeStagedRegistersReads {
    /// What one line of each input's binding holds.
    pub lines: MatmulOperands<MatmulLines>,
    /// Values of `K` one stage holds, a whole number of cells deep.
    pub stage_depth: NonZeroUsize,
}

impl CubeStagedRegistersPlan {
    /// `settings` on `cell` for `item`, its inputs read as `reads` says.
    pub fn new(
        settings: &CubeStagedRegistersMatmulMicrokernelSettings,
        cell: UnitRegistersMatmulMicrokernel,
        item: &MatmulWorkItem,
        reads: CubeStagedRegistersReads,
    ) -> Self {
        let blocks = item.blocks.map(|blocks| blocks.finest());
        Self {
            cell,
            rows: BoxSide::new(
                M,
                item.dimensions.m,
                blocks,
                settings.unit.rows,
                settings.units.along_m,
                settings.planes.along_m,
            ),
            columns: BoxSide::new(
                N,
                item.dimensions.n,
                blocks,
                settings.unit.columns,
                settings.units.along_n,
                settings.planes.along_n,
            ),
            stage_depth: reads.stage_depth,
            pipelining: settings.pipelining,
            stage_layout: settings.stage_layout,
            lines: reads.lines,
            dimensions: item.dimensions,
            blocks,
        }
    }

    /// The order each operand is bound in.
    pub fn orders(&self) -> MatmulOperands<BindingOrder> {
        self.cell.statement().orders
    }

    /// The units one plane of a cube is launched as wide as.
    pub fn plane_width(&self) -> usize {
        self.rows.unit_count * self.columns.unit_count
    }

    /// How its fill reads each operand: decoded where its lines are words.
    pub fn reads(&self) -> MatmulOperands<MatmulRead> {
        MatmulOperands::all(()).map(|operand, ()| match self.in_words(operand) {
            true => MatmulRead::Dequantized(DECODED),
            false => MatmulRead::AsBound,
        })
    }

    /// The dimensions the cubes take their boxes along.
    pub fn box_dimensions(&self) -> Vec<Dimension> {
        [self.rows, self.columns]
            .into_iter()
            .flat_map(|side| side.blocks.into_iter().chain([side.inside]))
            .collect()
    }

    /// Its levels, innermost first: a cell for each unit of a plane, the cells of a unit's block,
    /// the steps of a stage, the planes, and the stages. The units lie inside the cells of a block,
    /// so a plane deals them rows and columns in turns: what it reads at once is neighbours in the
    /// stage, on banks of their own, where runs of rows would read the same banks.
    pub fn tiling(&self) -> Levels {
        let k = self.dimensions.k;
        let (rows, columns) = (&self.rows, &self.columns);
        let depth = self.cell.block().depth.get();
        let blocks_of_k = self.blocks.map(|_| KB);
        let one_block = [rows.blocks, columns.blocks, blocks_of_k]
            .into_iter()
            .flatten()
            .map(|blocks| (blocks, 1));
        let cell: Vec<(Dimension, usize)> = one_block
            .chain([(rows.inside, 1), (columns.inside, 1), (k, depth)])
            .collect();
        let planes: Vec<(Dimension, usize)> = rows.planes().chain(columns.planes()).collect();
        let walked: Vec<Dimension> = blocks_of_k.into_iter().chain([k]).collect();
        Levels::leaf(&cell)
            .units(&[
                (rows.inside, rows.unit_count),
                (columns.inside, columns.unit_count),
            ])
            .walk(&[
                (rows.inside, rows.unit_value_count),
                (columns.inside, columns.unit_value_count),
            ])
            .walk(&[(k, self.stage_depth.get() / depth)])
            .planes(&planes)
            .walk_every(&walked)
    }

    /// The storage a stage over `stage` is held in, tiled by a plane's share of it.
    pub fn storage(&self, stage: &Space) -> StageStorage {
        let share = stage
            .extents()
            .map(|(dimension, extent)| match dimension {
                dimension if dimension == self.rows.inside => {
                    (dimension, extent / self.rows.plane_count)
                }
                dimension if dimension == self.columns.inside => {
                    (dimension, extent / self.columns.plane_count)
                }
                dimension => (dimension, extent),
            })
            .collect();
        self.stage_layout.storage(stage, share)
    }

    /// Its statement: its levels, and its inputs in the lines and at the reads it takes.
    pub fn statement(&self) -> MatmulStatement {
        MatmulStatement {
            lines: self.lines,
            planned_space: self.blocks,
            ..MatmulStatement::new(self.tiling(), self.orders())
        }
    }

    /// The dimension one line of `operand` runs along.
    pub fn lined_along(&self, operand: MatmulOperand) -> MatmulDim {
        match self.lines.get(operand) {
            MatmulLines::WordsAlongK | MatmulLines::WholeWords => MatmulDim::K,
            MatmulLines::AsStored | MatmulLines::Words => self.orders().innermost(operand),
        }
    }

    /// The width requirements of its accesses. A fill that decodes lands each value apart, in lines
    /// as wide as a cell reads, so it reads runs as long as the stage; one that copies lands the
    /// lines it read, which a cell reads whole. A cell contracting a line of the rhs along `K` takes
    /// one of the lhs as long. Each cell drains one value.
    pub fn requirements(&self) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> {
        let lined_together =
            (self.orders().rhs == BindingOrder::InBufferOrder).then(|| self.cell.lined());
        MatmulOperand::ALL
            .map(|operand| VectorRequirement::Access {
                operand,
                elements: self.line_value_limit(operand),
            })
            .into_iter()
            .chain(lined_together)
    }

    /// 32-bit registers one unit keeps its work in: its sums, and one step's values of its rows
    /// and of its columns.
    pub fn registers_per_unit(&self, item: &MatmulWorkItem) -> u32 {
        let (rows, columns) = (self.rows.unit_value_count, self.columns.unit_value_count);
        let depth = self.cell.block().depth.get();
        let bytes = rows * columns * item.sum.size() + (rows + columns) * depth * DECODED.size();
        bytes.div_ceil(size_of::<u32>()) as u32
    }
}

impl CubeStagedRegistersPlan {
    /// Whether the fill reads `operand` out of words: a packed input, or a float one bound so.
    fn in_words(&self, operand: MatmulOperand) -> bool {
        let packed = self
            .blocks
            .is_some_and(|blocks| blocks.packings.get(operand).is_some());
        packed || self.lines.get(operand) != MatmulLines::AsStored
    }

    /// The most values of `operand` one line may hold.
    fn line_value_limit(&self, operand: MatmulOperand) -> usize {
        match (self.lined_along(operand), self.in_words(operand)) {
            (_, _) if operand == MatmulOperand::Out => 1,
            (MatmulDim::K, true) => self.stage_depth.get(),
            (MatmulDim::N, true) => self.columns.inside_value_count(),
            (MatmulDim::K, false) => self.cell.block().depth.get(),
            (MatmulDim::N, false) | (MatmulDim::M, _) => 1,
        }
    }
}

impl core::fmt::Display for CubeStagedRegistersPlan {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (rows, columns) = (&self.rows, &self.columns);
        write!(
            f,
            "block={}x{}x{} units={}x{} planes={}x{} stage_depth={} stages={}{} rhs={}",
            rows.unit_value_count,
            columns.unit_value_count,
            self.cell.block().depth,
            rows.unit_count,
            columns.unit_count,
            rows.plane_count * rows.block_plane_count,
            columns.plane_count * columns.block_plane_count,
            self.stage_depth,
            self.pipelining.stage_count(),
            self.stage_layout,
            self.orders().rhs,
        )
    }
}
