use crate::matmul::plane::PlaneShuffleBlocks;
use crate::matmul::{
    MatmulDim, MatmulDimensions, MatmulOperand, MatmulOperands, MatmulStatement, MatmulWorkItem,
};
use cubecl::tile::launch::VectorRequirement;
use cubecl::tile::{Dimension, Levels, SoftwareMatmul};
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::{Spread, Walked};
use cubek_std::matmul_dimensions::{K, M, blocked};

/// Bytes one stored word of a packed rhs holds: it binds one `u32` per line whatever it packs.
const WORD_BYTES: usize = core::mem::size_of::<u32>();

/// What a plane shuffle resolves to on a device: a unit's rows and step, the plane's units and
/// how the operands are read, from which its levels, its registers and its width requirements
/// follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShufflePlan {
    /// Rows of the lhs one unit holds, each against every column it reads: every row of the
    /// product, or the settings' share of them.
    ///
    /// An extent a blueprint holds, an exception to the crate's rule: every row sits in registers
    /// beside each step of the rhs, so each row count is a kernel of its own whatever the
    /// binding says.
    pub row_count: usize,
    /// Elements of the output's columns one unit reads a step: the settings' columns, each a
    /// vector where the rhs runs along `N`, or a packed rhs's steps of them.
    pub column_element_count: usize,
    /// Elements of `K` one unit reads a step: the settings' depth, each a vector where the rhs
    /// runs along `K`, or a packed rhs's step of it.
    pub depth_element_count: usize,
    /// Scalars one cell of a unit's accumulator holds: a col rhs's line of partials, summed on
    /// drain, a packed rhs's read along `K`, one for a row rhs. Widths settle after the
    /// microkernel, so a line covers the widest vector the rhs could bind.
    pub cell_scalar_count: usize,
    /// Units side by side along `M`, each holding its own `row_count`: one where a unit holds every
    /// row.
    pub unit_count_along_m: usize,
    /// Units sharing one run of columns and rows, each taking every `unit_count_along_k`-th step of
    /// `K`: its settings' `k_split`, resolved against the plane's share left by the units along
    /// `M`, the device's transaction size and the element.
    pub unit_count_along_k: usize,
    /// Groups of `unit_count_along_m × unit_count_along_k` units the plane holds beside each
    /// other along `N`: the rest of the width the device commits to, so the groups and their units
    /// fill the plane exactly.
    pub group_count_along_n: usize,
    /// The order each operand is read in. The rhs's is the dimension each unit's step runs along:
    /// [`InBufferOrder`](BindingOrder::InBufferOrder) for a col rhs, contiguous along `K`,
    /// and [`Stated`](BindingOrder::Stated) for a row rhs, contiguous along `N`; the others are
    /// read as the product names them.
    pub orders: MatmulOperands<BindingOrder>,
    /// The caller's dimensions its levels are stated along.
    pub dimensions: MatmulDimensions,
    /// The rhs's scale blocks and the step a unit moves in, where it is packed; none for a
    /// float rhs.
    pub blocks: Option<PlaneShuffleBlocks>,
}

impl PlaneShufflePlan {
    /// The plane width this kernel is compiled for, which its launch must match: the units add
    /// their partials across exactly this many lanes.
    pub fn plane_width(&self) -> usize {
        self.group_count_along_n * self.unit_count_along_m * self.unit_count_along_k
    }

    /// The dimension a unit's columns land on, and how many of it a unit holds: the one of the
    /// dimensions a packed rhs's blocks split `N` into.
    pub fn column_cut(&self) -> (Dimension, usize) {
        self.blocks
            .map_or((self.dimensions.n, self.column_element_count), |blocks| {
                blocks.column_cut
            })
    }

    /// The extent along `dim` of one unit's step: the leaf of its statement's
    /// [`tiling`](crate::matmul::MatmulStatement::tiling).
    pub fn leaf_extent(&self, dim: MatmulDim) -> usize {
        match dim {
            MatmulDim::M => self.row_count,
            MatmulDim::N => self.column_element_count,
            MatmulDim::K => self.depth_element_count,
        }
    }

    /// 32-bit registers one unit keeps: its accumulator, summed in `item.sum`, and one step's
    /// block of the lhs and the rhs, a packed rhs's a word a column. The compiler adds
    /// addressing and loop state on top.
    pub fn registers_per_unit(&self, item: &MatmulWorkItem) -> u32 {
        let [rows, columns] = [self.row_count, self.column_element_count];
        let (lhs, rhs) = match &self.blocks {
            None => (
                rows * self.depth_element_count,
                columns * self.depth_element_count * item.elements.rhs.size(),
            ),
            Some(blocks) => {
                let rhs_operand = blocks.space.operand(MatmulOperand::Rhs);
                let words = blocks.space.packings.rhs.map_or(1, |packing| {
                    (rhs_operand.read_values() / packing.scheme.num_quants()).max(1)
                });
                (rows * rhs_operand.read(K), columns * words * WORD_BYTES)
            }
        };
        let bytes =
            self.accumulator_scalars() * item.sum.size() + lhs * item.elements.lhs.size() + rhs;
        bytes.div_ceil(4) as u32
    }

    /// The software matmul a plane's sum opens as: all of one unit's accumulator.
    pub fn software_matmul(&self) -> SoftwareMatmul {
        SoftwareMatmul::with_register_budget(self.accumulator_scalars())
    }

    /// Scalars one unit's accumulator holds: a cell per row and column.
    pub fn accumulator_scalars(&self) -> usize {
        self.row_count * self.column_element_count * self.cell_scalar_count
    }

    /// The turns the plane's units take through a packed rhs's `K`, each unit stepping
    /// [`depth_element_count`](Self::depth_element_count) elements a turn, which a cube's planes
    /// divide between them. `None` for a float rhs, where the scales group no `K`, or where the
    /// blocks do not divide evenly into positive whole turns.
    pub fn turns(&self) -> Option<usize> {
        let space = &self.blocks?.space;
        let operand = space.operand(MatmulOperand::Rhs);
        let block = operand.grouping(K, space.k)?;
        let [(_, blocks), _] = operand.dimensions(K, space.k);
        let blocks_per_unit_turn = self.depth_element_count / block;
        let blocks_per_turn = blocks_per_unit_turn.checked_mul(self.unit_count_along_k)?;
        if blocks_per_turn == 0 || !blocks.is_multiple_of(blocks_per_turn) {
            return None;
        }
        let turns = blocks / blocks_per_turn;
        (turns > 0).then_some(turns)
    }

    /// What one step of the plane covers where its units take `K` in turns: one unit's step, and
    /// the plane's units over `K` in turns, over `M` and over `N` beside each other. A cube whose
    /// planes share a step states them around this. `None` where each unit walks a run of a packed
    /// rhs's `K` of its own, which planes cannot split without splitting the run.
    pub fn step_levels(&self) -> Option<Levels> {
        let Some(blocks) = &self.blocks else {
            return Some(self.float_step_levels());
        };
        let spread = self.spread(blocks);
        matches!(spread.walk, Walked::Above(_)).then(|| self.in_turns(blocks, &spread))
    }

    /// The width requirements of the operands a unit reads in vectors. Each operand's step is the
    /// leaf's extent along the dimension it is bound innermost along: the lhs down `K`, the rhs
    /// along its own contiguous dimension, the output along `N`. A col rhs's step is contracted
    /// with the lhs's, a line of each at a time; a row rhs's lands in the output's cells, lined
    /// with it. A col rhs sums each cell from a line of partials along `K`, one lane each, so a
    /// unit holding more than one column writes its cells one element at a time. None against a
    /// packed rhs: every width follows from its packing.
    pub fn requirements(&self) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> {
        let float = self.blocks.is_none();
        let accesses = MatmulOperand::ALL.map(|operand| VectorRequirement::Access {
            operand,
            elements: self.leaf_extent(self.orders.innermost(operand)),
        });
        let lined = VectorRequirement::Together {
            operand: MatmulOperand::Rhs,
            with: self.rhs_partner(),
        };
        let elementwise = (self.orders.rhs == BindingOrder::InBufferOrder
            && self.column_element_count > 1)
            .then_some(VectorRequirement::Elementwise {
                operand: MatmulOperand::Out,
            });
        accesses
            .into_iter()
            .chain([lined])
            .chain(elementwise)
            .filter(move |_| float)
    }

    /// Its statement: the plane's levels, its planned space a packed rhs's blocks over the rows it
    /// holds.
    pub fn statement(&self) -> MatmulStatement {
        MatmulStatement {
            planned_space: self.blocks.map(|blocks| blocks.space),
            ..MatmulStatement::new(self.tiling(), self.orders)
        }
    }
}

impl PlaneShufflePlan {
    /// The levels inside one plane, which a routine states the rest of the partitioning around:
    /// `step_levels`, then the walk through all of `K`, above the units where
    /// they take `K` in turns, below them where each takes a run of a packed rhs's `K`.
    fn tiling(&self) -> Levels {
        let Some(blocks) = &self.blocks else {
            return self.float_step_levels().walk_every(&[self.dimensions.k]);
        };
        let spread = self.spread(blocks);
        match spread.walk {
            Walked::Above(_) => self.in_turns(blocks, &spread).walk_every(&[blocked(K).0]),
            Walked::Below(dimension, steps) => self.in_runs(&spread, (dimension, steps)),
        }
    }

    /// `step_levels` for a float rhs.
    ///
    /// A dimension the units do not spread over is not stated: the tile DSL reads a stated level of
    /// one as a level the accumulator has to shape itself to.
    fn float_step_levels(&self) -> Levels {
        let unit_count_along_k = self.unit_count_along_k;
        let MatmulDimensions { m, n, k } = self.dimensions;
        let leaf = Levels::leaf(&[
            (m, self.row_count),
            (n, self.column_element_count),
            (k, self.depth_element_count),
        ]);
        let units: Vec<_> = [
            (n, self.group_count_along_n),
            (m, self.unit_count_along_m),
            (k, unit_count_along_k),
        ]
        .into_iter()
        .filter(|&(_, count)| count > 1)
        .collect();
        // Stated even when it cuts nothing, on a plane of one unit: the walk steps into it.
        match unit_count_along_k {
            1 => leaf.units(&units),
            _ => leaf.units(&units).interleaved(k),
        }
    }

    /// The cut of `M` a unit's rows land on in a packed rhs's space, where units along `M`
    /// split them.
    fn row_cut(&self) -> Option<(Dimension, usize)> {
        (self.unit_count_along_m > 1).then(|| (blocked(M).1, self.row_count))
    }

    /// The unit's step and the plane's units, the units taking `K`'s scale blocks in turns.
    fn in_turns(&self, blocks: &PlaneShuffleBlocks, spread: &Spread) -> Levels {
        let space = &blocks.space;
        let along_k =
            space
                .operand(MatmulOperand::Rhs)
                .span(K, space.k, blocks.depth_element_count);
        let leaf = Levels::leaf(
            &[self.column_cut()]
                .into_iter()
                .chain(self.row_cut())
                .chain(along_k)
                .collect::<Vec<_>>(),
        );
        spread.interleaved.iter().fold(
            leaf.units(&self.block_units(spread)),
            |tiling, &dimension| tiling.interleaved(dimension),
        )
    }

    /// The unit's block walked `walk` below the plane's units, each unit taking a run of `K`.
    fn in_runs(&self, spread: &Spread, walk: (Dimension, usize)) -> Levels {
        let leaf = Levels::leaf(
            &[self.column_cut()]
                .into_iter()
                .chain(self.row_cut())
                .chain(spread.leaf.iter().copied())
                .collect::<Vec<_>>(),
        );
        leaf.walk(&[walk]).units(&self.block_units(spread))
    }

    /// How the plane's units spread a packed rhs's `K`.
    fn spread(&self, blocks: &PlaneShuffleBlocks) -> Spread {
        let space = &blocks.space;
        space
            .operand(MatmulOperand::Rhs)
            .spread_across(K, space.k, self.unit_count_along_k)
            .expect("candidates hold the units to a spread of K")
    }

    /// The plane's units over a packed rhs's space: its groups side by side along `N`, the
    /// units of each along `M`, and along `K`.
    fn block_units(&self, spread: &Spread) -> Vec<(Dimension, usize)> {
        [(self.column_cut().0, self.group_count_along_n)]
            .into_iter()
            .chain(
                self.row_cut()
                    .map(|(dimension, _)| (dimension, self.unit_count_along_m)),
            )
            .chain(spread.units.iter().copied())
            .collect()
    }

    /// The operand a rhs read is lined with: the lhs for a col rhs, merged into each cell, the
    /// output for a row rhs, lined with its cells.
    fn rhs_partner(&self) -> MatmulOperand {
        match self.orders.rhs {
            BindingOrder::InBufferOrder => MatmulOperand::Lhs,
            BindingOrder::Stated => MatmulOperand::Out,
        }
    }
}

/// Its rows, a unit's step in elements, its units along `M`, `K` and `N`, and how the rhs lies.
impl core::fmt::Display for PlaneShufflePlan {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let weight = match self.orders.rhs {
            BindingOrder::InBufferOrder => "col",
            BindingOrder::Stated => "row",
        };
        write!(
            f,
            "rows={} block={}x{} units={}x{}x{} rhs={weight}",
            self.row_count,
            self.column_element_count,
            self.depth_element_count,
            self.unit_count_along_m,
            self.unit_count_along_k,
            self.group_count_along_n
        )
    }
}
