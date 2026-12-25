use super::block::IntegerUnitBlock;
use super::settings::CubeStagedIntegerMatmulMicrokernelSettings;
use crate::matmul::cube::staged_registers::BoxSide;
use crate::matmul::{
    MatmulBlocks, MatmulDimensions, MatmulLines, MatmulOperand, MatmulOperands, MatmulStatement,
    MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::tile::launch::VectorRequirement;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Levels, Space, StageStorage};
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::Packing;
use cubek_std::matmul_dimensions::{K, KB, KI, M, MB, N, NB};
use cubek_std::microkernel::StageLayout;

/// Words of codes the widest load of a unit brings: 128 bits.
const LOAD_WORDS: usize = 4;

/// What a cube staging packed codes for its units resolves to, from which its levels, its stages
/// and its width requirements follow. `K` is counted in words throughout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerPlan {
    pub block: IntegerUnitBlock,
    /// The box along `M`.
    pub rows: BoxSide,
    /// The box along `N`.
    pub columns: BoxSide,
    /// Words of `K` one scale covers.
    pub scale_word_count: usize,
    /// Scale blocks of `K` one stage holds.
    pub stage_block_count: NonZeroUsize,
    pub pipelining: Pipelining,
    pub stage_layout: StageLayout,
    /// The dimensions its levels are stated along.
    pub dimensions: MatmulDimensions,
    /// The block-split space of the product, `K` counted in words.
    pub blocks: MatmulBlocks,
}

impl CubeStagedIntegerPlan {
    /// `settings` for `item`, both of whose inputs `blocks` reads in whole words. `None` where a
    /// scale covers no whole word of either.
    pub fn new(
        settings: &CubeStagedIntegerMatmulMicrokernelSettings,
        item: &MatmulWorkItem,
        blocks: MatmulBlocks,
    ) -> Option<Self> {
        let [lhs, rhs] = [blocks.packings.lhs?, blocks.packings.rhs?];
        let [_, (_, scale_word_count)] = blocks.dimensions(K);
        let side = |dimension, inside, values, units, planes| {
            BoxSide::new(dimension, inside, Some(blocks), values, units, planes)
        };
        let rows = side(
            M,
            item.dimensions.m,
            settings.unit_row_count,
            settings.units.along_m,
            settings.planes.along_m,
        );
        let columns = side(
            N,
            item.dimensions.n,
            settings.unit_column_count,
            settings.units.along_n,
            settings.planes.along_n,
        );
        Some(Self {
            block: IntegerUnitBlock {
                row_count: rows.unit_value_count,
                column_count: columns.unit_value_count,
                word_count: greatest_common_divisor(IntegerUnitBlock::MOST_WORDS, scale_word_count),
                row_scale: scale_element(&lhs),
                column_scale: scale_element(&rhs),
            },
            rows,
            columns,
            scale_word_count,
            stage_block_count: settings.stage_block_count,
            pipelining: settings.pipelining,
            stage_layout: settings.stage_layout,
            dimensions: item.dimensions,
            blocks,
        })
    }

    /// Both inputs in rows of `K`, the output in rows.
    pub fn orders(&self) -> MatmulOperands<BindingOrder> {
        MatmulOperands {
            rhs: BindingOrder::InBufferOrder,
            ..MatmulOperands::all(BindingOrder::Stated)
        }
    }

    /// The units one plane of a cube is launched as wide as.
    pub fn plane_width(&self) -> usize {
        self.rows.unit_count * self.columns.unit_count
    }

    /// The dimensions the cubes take their boxes along.
    pub fn box_dimensions(&self) -> Vec<Dimension> {
        vec![self.rows.inside, self.columns.inside]
    }

    /// Its levels, innermost first: a cell for each unit of a plane, the cells of a unit's block,
    /// the runs of `K` of a stage, the planes, and the stages. The units lie inside the cells of a
    /// block, so a plane deals them rows and columns in turns: what it reads at once is neighbours
    /// in the stage.
    pub fn tiling(&self) -> Levels {
        let (rows, columns) = (&self.rows, &self.columns);
        let word_count = self.block.word_count;
        let cell = [
            (MB, 1),
            (rows.inside, 1),
            (NB, 1),
            (columns.inside, 1),
            (KB, 1),
            (KI, word_count),
        ];
        let planes: Vec<(Dimension, usize)> = rows.planes().chain(columns.planes()).collect();
        Levels::leaf(&cell)
            .units(&[
                (rows.inside, rows.unit_count),
                (columns.inside, columns.unit_count),
            ])
            .walk(&[
                (rows.inside, rows.unit_value_count),
                (columns.inside, columns.unit_value_count),
            ])
            .walk(&[
                (KB, self.stage_block_count.get()),
                (KI, self.scale_word_count / word_count),
            ])
            .planes(&planes)
            .walk_every(&[KB, KI])
    }

    /// The storage a stage over `stage` is held in, tiled by a plane's share of it by one load.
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
                KI => (dimension, greatest_common_divisor(LOAD_WORDS, extent)),
                dimension => (dimension, extent),
            })
            .collect();
        self.stage_layout.storage(stage, share)
    }

    /// Its statement: its levels, and its inputs in whole words of codes.
    pub fn statement(&self) -> MatmulStatement {
        MatmulStatement {
            lines: MatmulOperands {
                out: MatmulLines::AsStored,
                ..MatmulOperands::all(MatmulLines::WholeWords)
            },
            planned_space: Some(self.blocks),
            ..MatmulStatement::new(self.tiling(), self.orders())
        }
    }

    /// The width requirements of its accesses: a unit reads runs of whole words, and drains one
    /// value a cell.
    pub fn requirements(&self) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> {
        let word_count = self.block.word_count;
        MatmulOperand::ALL
            .map(|operand| VectorRequirement::Access {
                operand,
                elements: match operand {
                    MatmulOperand::Out => 1,
                    MatmulOperand::Lhs | MatmulOperand::Rhs => word_count,
                },
            })
            .into_iter()
    }

    /// 32-bit registers one unit keeps its work in: its sums, the codes of its rows and of one
    /// column, and their scales.
    pub fn registers_per_unit(&self) -> u32 {
        let IntegerUnitBlock {
            row_count,
            column_count,
            word_count,
            ..
        } = self.block;
        (row_count * column_count + (row_count + 1) * (word_count + 1)) as u32
    }
}

/// The element `packing`'s block scales are stored in.
fn scale_element(packing: &Packing) -> ElemType {
    let block = packing
        .scheme
        .levels()
        .next()
        .expect("a packing's scheme should state its block scales");
    ElemType::from_scale_dtype(block.dtype)
}

/// The greatest count dividing both `left` and `right`, neither zero.
fn greatest_common_divisor(left: usize, right: usize) -> usize {
    match left % right {
        0 => right,
        rest => greatest_common_divisor(right, rest),
    }
}

impl core::fmt::Display for CubeStagedIntegerPlan {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (rows, columns) = (&self.rows, &self.columns);
        write!(
            f,
            "block={}x{}x{}w units={}x{} planes={}x{} stage_blocks={} stages={}{}",
            rows.unit_value_count,
            columns.unit_value_count,
            self.block.word_count,
            rows.unit_count,
            columns.unit_count,
            rows.plane_count,
            columns.plane_count,
            self.stage_block_count,
            self.pipelining.stage_count(),
            self.stage_layout,
        )
    }
}
