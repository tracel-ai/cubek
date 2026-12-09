use crate::matmul::plane::{PlaneShuffleKSplit, PlaneShuffleMicrokernelSettings};
use crate::matmul::{
    MatmulBlocks, MatmulDim, MatmulDimensions, MatmulLayout, MatmulMicrokernel, MatmulOperand,
    MatmulOperands, MatmulRows, MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::Run;
use cubecl::tile::{Dimension, Levels, SoftwareMatmul};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::{Spread, Walked};
use cubek_std::matmul_dimensions::{K, M, N, blocked};
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// Bytes one stored word of a packed rhs holds: it binds one `u32` per line whatever it packs.
const WORD_BYTES: usize = core::mem::size_of::<u32>();

/// Every row of a run of the output's columns, owned by one plane: its units split `K` between
/// them in turns, each summing its share in registers, and their partials merge inside the plane
/// when the walk ends.
///
/// Where a unit holding every row would hold more sums than its registers keep, units side by
/// side along `M` split the rows: they read the same columns and the same share of `K`, so the
/// plane's loads are the same addresses, and only their sums are their own.
///
/// A unit's step is a block of the output's columns and of `K`, counted in the reads the rhs
/// is loaded in: along the dimension its buffer runs a read is one vector, across it one line. So a
/// col rhs's block is one column, a run of vectors down `K` merged into its cell, and a row
/// rhs's is a few vectors of columns, each read at a few rows of `K`.
///
/// Against a packed rhs ([`PlaneShuffleBlocks`]) the units multiply each read by its block's
/// scale, and a step is the rhs's ([`VectorRegion`](cubecl::tile::VectorRegion)). Where the scales group `K`, a unit takes
/// a word of scales a turn and the units take turns, so a unit holds whole blocks and the walk
/// over them sits above the units; where they do not, each unit takes a contiguous run of `K`. A
/// unit's columns are whole reads of the rhs, or whole words of scales where the scales group
/// `N`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShuffleMicrokernel {
    pub settings: PlaneShuffleMicrokernelSettings,
    /// Rows of the lhs one unit holds, each against every column it reads: every row of the
    /// product, or the settings' share of them.
    ///
    /// An extent a blueprint holds, an exception to the crate's rule: every row sits in registers
    /// beside each step of the rhs, so each row count is a kernel of its own whatever the
    /// binding says.
    pub rows: usize,
    /// Units side by side along `M`, each holding its own `rows`: one where a unit holds every
    /// row.
    pub units_along_m: usize,
    /// Units sharing one run of columns and rows, each taking every `units_along_k`-th step of
    /// `K`: its settings' `k_split`, resolved against the plane's share left by the units along
    /// `M`, the device's transaction size and the element.
    pub units_along_k: usize,
    /// Groups of `units_along_m × units_along_k` units the plane holds beside each other along
    /// `N`: the rest of the width the device commits to, so the groups and their units fill the
    /// plane exactly.
    pub groups_along_n: usize,
    /// The widest vector the device reads the rhs's element in, which sizes a read along the
    /// rhs's dimension and the accumulator's register budget: a col rhs's cell holds a vector of
    /// partials, and the widths are settled after the microkernel, so the budget covers the widest
    /// vector it could bind. A narrower bound vector inlines inside it.
    pub rhs_vector_ceiling: usize,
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

/// A packed rhs as the plane shuffle reads it: its blocks, and the step a unit's columns and its
/// share of `K` move in.
///
/// Its levels are stated over the problem's block-split space: the dimensions the
/// blocks split `N` and `K` into, and the position inside a block of `M`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShuffleBlocks {
    /// The space the rhs's blocks cut.
    pub space: MatmulBlocks,
    /// Elements of `N` one unit reads: the settings' steps of `N`, narrowed until `n` closes in
    /// them.
    ///
    /// Read off an extent, an exception to the crate's rule: the space is cut into scale blocks
    /// and compiled in whole, so a unit's columns are a cut of that space.
    pub columns: usize,
    /// Elements of `K` one unit reads a turn: one step, a word of scales where they group `K`.
    pub depth: usize,
}

impl PlaneShuffleMicrokernel {
    /// The most rows a plane holds: every row is summed against each step of the rhs in
    /// registers, so past this many the registers, not the rhs, bound the kernel.
    pub const MAX_ROWS: usize = 8;

    /// What a packed lhs whose read along `K` is longer than the packed rhs's is declined with: the
    /// plane lines the lhs at the values the rhs serves a step, which would split a word of the
    /// lhs. A `q4` activation's word of eight against a `q8` weight's of four, say.
    pub const PACKED_LHS_READ_PAST_RHS: Decline = Decline::Unserved {
        why: "the plane shuffle lines a packed lhs at the values the rhs serves a step, and a read of the lhs along K is longer than the rhs's",
    };

    /// What a product of no rows, or of more than [`MAX_ROWS`](Self::MAX_ROWS), is declined with.
    pub const ROWS_OUT_OF_RANGE: Decline = Decline::Unserved {
        why: "the plane shuffle holds from one row to `PlaneShuffleMicrokernel::MAX_ROWS`, every one against one read of the rhs",
    };

    /// What an rhs lined along neither of its dimensions is declined with.
    pub(crate) const STRIDED_RHS: Decline = Decline::Unserved {
        why: "the plane shuffle reads an rhs lined along `K` or `N`",
    };

    /// The order this microkernel reads an rhs `layout` lies as in, where it reads it: a col
    /// rhs in its buffer's order, a row rhs as the product names it, and none for an rhs
    /// lined along neither dimension.
    fn order_of(layout: MatmulLayout) -> Option<BindingOrder> {
        match layout {
            MatmulLayout::Col => Some(BindingOrder::InBufferOrder),
            MatmulLayout::Row => Some(BindingOrder::Stated),
            MatmulLayout::Strided => None,
        }
    }

    /// Elements of the output's columns one unit reads a step: its block's columns, each a vector
    /// where the rhs runs along `N`, or a packed rhs's steps of them.
    pub fn columns(&self) -> usize {
        if let Some(blocks) = &self.blocks {
            return blocks.columns;
        }
        self.settings.columns.get()
            * match self.orders.rhs {
                BindingOrder::InBufferOrder => 1,
                BindingOrder::Stated => self.rhs_vector_ceiling,
            }
    }

    /// Elements of `K` one unit reads a step: its block's depth, each a vector where the rhs
    /// runs along `K`, or a packed rhs's step of it.
    pub(crate) fn depth(&self) -> usize {
        if let Some(blocks) = &self.blocks {
            return blocks.depth;
        }
        self.settings.depth.get()
            * match self.orders.rhs {
                BindingOrder::InBufferOrder => self.rhs_vector_ceiling,
                BindingOrder::Stated => 1,
            }
    }

    /// The turns the plane's units take through a packed rhs's `K`, a word of scale blocks a
    /// unit a turn, which a cube's planes divide between them. `None` for a float rhs, and
    /// where the scales group no `K`.
    pub(crate) fn turns(&self) -> Option<usize> {
        let space = &self.blocks?.space;
        space.operand(MatmulOperand::Rhs).grouping(K, space.k)?;
        let [(_, blocks), _] = space.operand(MatmulOperand::Rhs).dimensions(K, space.k);
        Some(blocks / (space.operand(MatmulOperand::Rhs).scales_per_word() * self.units_along_k))
    }

    /// The plane width this kernel is compiled for, which its launch must match: the units add
    /// their partials across exactly this many lanes.
    pub fn plane_width(&self) -> usize {
        self.groups_along_n * self.units_along_m * self.units_along_k
    }

    /// What one step of the plane covers where its units take `K` in turns: one unit's step, and
    /// the plane's units over `K` in turns, over `M` and over `N` beside each other. A cube whose
    /// planes share a step states them around this. `None` where each unit walks a run of a packed
    /// rhs's `K` of its own, which planes cannot split without splitting the run.
    pub(crate) fn step_levels(&self) -> Option<Levels> {
        let Some(blocks) = &self.blocks else {
            return Some(self.float_step_levels());
        };
        let spread = self.spread(blocks);
        matches!(spread.walk, Walked::Above(_)).then(|| self.in_turns(blocks, &spread))
    }

    /// `step_levels` for a float rhs.
    ///
    /// A dimension the units do not spread over is not stated: the tile DSL reads a stated level of
    /// one as a level the accumulator has to shape itself to.
    fn float_step_levels(&self) -> Levels {
        let units_along_k = self.units_along_k;
        let MatmulDimensions { m, n, k } = self.dimensions;
        let leaf = Levels::leaf(&[(m, self.rows), (n, self.columns()), (k, self.depth())]);
        let units: Vec<_> = [
            (n, self.groups_along_n),
            (m, self.units_along_m),
            (k, units_along_k),
        ]
        .into_iter()
        .filter(|&(_, count)| count > 1)
        .collect();
        // Stated even when it cuts nothing, on a plane of one unit: the walk steps into it.
        match units_along_k {
            1 => leaf.units(&units),
            _ => leaf.units(&units).interleaved(k),
        }
    }

    /// The columns a unit reads of a packed rhs, whose blocks cut `space`, and the units along `K`
    /// that spread it, for each count of steps of `N` ([`VectorRegion`](cubecl::tile::VectorRegion)) from the settings' down to
    /// one whose columns close `n` on one split dimension and leave `shared` units, the plane's
    /// share left by the units along `M`, whole groups along `N`.
    ///
    /// A unit reads one step of `K` a turn, the units as many as the scales' words divide: where
    /// the units take a word of scales a turn, a turn is a step along `K`, and a step a load makes
    /// deeper than a word of scales is declined. The whole share splits `K`
    /// ([`WholePlane`](PlaneShuffleKSplit::WholePlane)), or as many units as read one run of the
    /// rhs whole, the rest along `N` ([`PlaneShuffleKSplit::Run`]): the reads down `K` the run
    /// holds, in the order the rhs is stored
    /// ([`Operand::reads_down_k`](cubek_std::layout::stored::Operand::reads_down_k)), so a plane's
    /// load is that run of memory at once. Settings stating another depth, or a stored tile where
    /// none is stored or that holds one read down `K`, which would size the one-read plane again,
    /// size none.
    fn packed_steps(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &PlaneShuffleMicrokernelSettings,
        space: MatmulBlocks,
        shared: usize,
    ) -> impl Iterator<Item = (usize, PlaneShuffleBlocks)> {
        let operand = space.operand(MatmulOperand::Rhs);
        let vectors = space.operands().vector_region(hw, &item.elements);
        let (depth, columns_a_step) = (vectors.along(K), vectors.along(N));
        let value_bits = space
            .packings
            .rhs
            .map_or(item.elements.rhs.size_bits(), |packing| {
                packing.value_bits()
            });
        let matrix = (space.k, space.n);
        let wanted = match settings.k_split {
            PlaneShuffleKSplit::WholePlane => Some(shared),
            PlaneShuffleKSplit::Run(run) => operand
                .reads_down_k(run, N, matrix, value_bits, hw.transaction_bytes())
                .filter(|&reads| run != Run::StoredTile || reads > 1)
                .map(|reads| reads.clamp(1, shared)),
        };
        let target_units = operand.units_distributing(K, space.k, wanted.unwrap_or(1));
        let max_units_by_depth = space.k / depth.max(1);
        let units_along_k = (1..=target_units.min(max_units_by_depth))
            .rev()
            .find(|&units| {
                shared.is_multiple_of(units)
                    && match operand.spread_across(K, space.k, units) {
                        Ok(Spread {
                            walk: Walked::Below(_, steps),
                            ..
                        }) => steps > 0,
                        Ok(Spread { .. }) => true,
                        Err(_) => false,
                    }
            })
            .unwrap_or(0);
        let groups_along_n = shared.checked_div(units_along_k).unwrap_or(1);
        let one_step_a_turn = units_along_k > 0
            && wanted.is_some()
            && settings.depth == NonZeroUsize::MIN
            && operand
                .grouping(K, space.k)
                .is_none_or(|block| depth == block * operand.scales_per_word())
            && operand.spread_across(K, space.k, units_along_k).is_ok();
        let steps = match one_step_a_turn {
            true => settings.columns.get(),
            false => 0,
        };
        (1..=steps)
            .rev()
            .map(move |steps| steps * columns_a_step)
            .filter(move |&columns| {
                space.n.is_multiple_of(columns)
                    && (space.n / columns).is_multiple_of(groups_along_n)
                    && operand.cut(N, space.n, columns).len() == 1
            })
            .map(move |columns| {
                (
                    units_along_k,
                    PlaneShuffleBlocks {
                        space,
                        columns,
                        depth,
                    },
                )
            })
    }

    /// The dimension a unit's columns land on, and how many of it a unit holds: the one of the
    /// dimensions a packed rhs's blocks split `N` into.
    pub fn column_cut(&self) -> (Dimension, usize) {
        let Some(blocks) = &self.blocks else {
            return (self.dimensions.n, self.columns());
        };
        let [cut] = blocks
            .space
            .operand(MatmulOperand::Rhs)
            .cut(N, blocks.space.n, blocks.columns)[..]
        else {
            unreachable!("candidates hold the columns to one split dimension");
        };
        cut
    }

    /// The cut of `M` a unit's rows land on in a packed rhs's space, where units along `M`
    /// split them.
    fn row_cut(&self) -> Option<(Dimension, usize)> {
        (self.units_along_m > 1).then(|| (blocked(M).1, self.rows))
    }

    /// The unit's step and the plane's units, the units taking `K`'s scale blocks in turns.
    fn in_turns(&self, blocks: &PlaneShuffleBlocks, spread: &Spread) -> Levels {
        let space = &blocks.space;
        let along_k = space
            .operand(MatmulOperand::Rhs)
            .span(K, space.k, blocks.depth);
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
            .spread_across(K, space.k, self.units_along_k)
            .expect("candidates hold the units to a spread of K")
    }

    /// The plane's units over a packed rhs's space: its groups side by side along `N`, the
    /// units of each along `M`, and along `K`.
    fn block_units(&self, spread: &Spread) -> Vec<(Dimension, usize)> {
        [(self.column_cut().0, self.groups_along_n)]
            .into_iter()
            .chain(
                self.row_cut()
                    .map(|(dimension, _)| (dimension, self.units_along_m)),
            )
            .chain(spread.units.iter().copied())
            .collect()
    }

    /// The extent along `dim` of one unit's step: the leaf of [`tiling`](Self::tiling).
    pub fn leaf_extent(&self, dim: MatmulDim) -> usize {
        match dim {
            MatmulDim::M => self.rows,
            MatmulDim::N => self.columns(),
            MatmulDim::K => self.depth(),
        }
    }

    /// 32-bit registers one unit keeps: its accumulator, summed in `item.sum`, and one step's
    /// block of the lhs and the rhs, a packed rhs's a word a column. The compiler adds
    /// addressing and loop state on top.
    pub fn registers_per_unit(&self, item: &MatmulWorkItem) -> u32 {
        let [rows, columns] = [self.rows, self.columns()];
        let (lhs, rhs) = match &self.blocks {
            None => (
                rows * self.depth(),
                columns * self.depth() * item.elements.rhs.size(),
            ),
            Some(blocks) => (
                rows * blocks.space.operand(MatmulOperand::Rhs).read(K),
                columns * WORD_BYTES,
            ),
        };
        let bytes =
            self.accumulator_scalars() * item.sum.size() + lhs * item.elements.lhs.size() + rhs;
        bytes.div_ceil(4) as u32
    }

    /// Scalars one unit's accumulator holds: a cell per row and column, which for a col rhs is
    /// a line of partials summed on drain, a packed rhs's a read of its values along `K`.
    fn accumulator_scalars(&self) -> usize {
        let cell = match (&self.blocks, self.orders.rhs) {
            (Some(blocks), _) => blocks.space.operand(MatmulOperand::Rhs).read(K),
            (None, BindingOrder::InBufferOrder) => self.rhs_vector_ceiling,
            (None, BindingOrder::Stated) => 1,
        };
        self.rows * self.columns() * cell
    }

    /// The software matmul a plane's sum opens as: all of one unit's accumulator.
    pub fn software_matmul(&self) -> SoftwareMatmul {
        SoftwareMatmul::with_register_budget(self.accumulator_scalars())
    }
}

/// Its rows, its settings, and how the rhs lies.
impl core::fmt::Display for PlaneShuffleMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let weight = match self.orders.rhs {
            BindingOrder::InBufferOrder => "col",
            BindingOrder::Stated => "row",
        };
        write!(f, "rows={} {} rhs={weight}", self.rows, self.settings)
    }
}

impl Microkernel for PlaneShuffleMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = PlaneShuffleMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the plane shuffle needs a plane width the device commits to, and against a packed rhs unit columns that close n";

    /// The default, then one dimension off it at a time, then the blocks a star never reaches: deep
    /// reads by units that own their columns, the row rhs's wide blocks, and the default at two
    /// rows a unit. Sixteen columns is the accumulator's bound, not the device's: at eight rows a
    /// wider block outgrows a unit's registers and spills, unless units split the rows.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![
            Self::Settings::DEFAULT,
            Self::Settings::ONE_READ,
            Self::Settings::TWO_COLUMNS,
            Self::Settings::ONE_TRANSACTION,
            Self::Settings::EIGHT_READS_ONE_TRANSACTION,
            Self::Settings::ONE_READ_ONE_TRANSACTION,
            Self::Settings::TWO_ROW_VECTORS,
            Self::Settings::FOUR_ROW_VECTORS,
            Self::Settings::TWO_ROWS_A_UNIT,
        ]
    }

    /// From one row to [`MAX_ROWS`](Self::MAX_ROWS), every one held whole, an rhs lined along one
    /// of its dimensions, and a packed lhs read along `K` no longer than a packed rhs.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        match item.rows {
            MatmulRows::Whole(rows) if (1..=Self::MAX_ROWS).contains(&rows) => {}
            MatmulRows::Whole(_) | MatmulRows::Tiled => return Err(Self::ROWS_OUT_OF_RANGE),
        }
        let lhs_read_past_rhs = item.blocks.is_some_and(|space| {
            let [lhs, rhs] = MatmulOperand::INPUTS.map(|input| space.packings.get(input));
            lhs.zip(rhs)
                .is_some_and(|(lhs, rhs)| lhs.operand.read(K) > rhs.operand.read(K))
        });
        if lhs_read_past_rhs {
            return Err(Self::PACKED_LHS_READ_PAST_RHS);
        }
        match item.layouts.rhs {
            MatmulLayout::Col | MatmulLayout::Row => Ok(()),
            MatmulLayout::Strided => Err(Self::STRIDED_RHS),
        }
    }

    /// The one the settings size, where the device commits to a plane width: its units merge their
    /// partials across the plane, so a guessed width sums the wrong units. It holds every row of
    /// the product, one to [`MAX_ROWS`](Self::MAX_ROWS), and reads an rhs lined along one of its
    /// dimensions. Against a packed rhs, one for each count of steps of `N` from the settings' down
    /// to one (its packed steps).
    fn candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let rows = match item.rows {
            MatmulRows::Whole(rows) if (1..=Self::MAX_ROWS).contains(&rows) => Some(rows),
            MatmulRows::Whole(_) | MatmulRows::Tiled => None,
        };
        let rhs = Self::order_of(item.layouts.rhs);
        let plane_width = hw.plane_size().ok().map(|width| width as usize);
        let Some(((rows, rhs), plane_width)) = rows.zip(rhs).zip(plane_width) else {
            return Vec::new().into_iter();
        };
        let units_along_m = settings.units_along_m(rows, plane_width);
        // The plane's share left by the units along `M`, for the units along `K` and `N`.
        let shared = plane_width / units_along_m;
        let sized = |units_along_k: usize, blocks| Self {
            settings: *settings,
            rows: rows / units_along_m,
            units_along_m,
            units_along_k,
            groups_along_n: shared / units_along_k,
            rhs_vector_ceiling: hw.vector_ceiling(item.elements.rhs),
            orders: MatmulOperands {
                rhs,
                ..MatmulOperands::all(BindingOrder::Stated)
            },
            dimensions: item.dimensions,
            blocks,
        };
        match item.blocks {
            // One tile reads a packed rhs's stored tiles, which a float rhs has none of.
            None if settings.k_split == PlaneShuffleKSplit::Run(Run::StoredTile) => Vec::new(),
            None if settings.by_block => Vec::new(),
            None => {
                let units_along_k = settings.k_split.units(hw, item, settings.depth, shared);
                vec![sized(units_along_k, None)]
            }
            // Read by block, the units load one block of one row of each packed input and its
            // scale: the space is planned so, and its routine binds it as planned.
            Some(space) => {
                let planned = match settings.by_block {
                    true => space.by_block(),
                    false => Some(space),
                };
                planned
                    .into_iter()
                    .flat_map(|space| {
                        let planned = item.with_blocks(space);
                        Self::packed_steps(hw, &planned, settings, space, shared)
                            .collect::<Vec<_>>()
                    })
                    .map(|(units_along_k, blocks)| sized(units_along_k, Some(blocks)))
                    .collect()
            }
        }
        .into_iter()
    }

    /// Each operand's step is the leaf's extent along the dimension it is bound innermost along:
    /// the lhs down `K`, the rhs along its own contiguous dimension, the output along `N`. A col
    /// rhs's step is contracted with the lhs's, a line of each at a time; a row rhs's lands in the
    /// output's cells, lined with it.
    ///
    /// Nothing against a packed rhs: every width follows from its packing, and a count of a
    /// float element's vectors means nothing for words.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<MatmulOperand>) {
        if self.blocks.is_some() {
            return;
        }
        for operand in MatmulOperand::ALL {
            vectorization.require(VectorRequirement::Access {
                operand,
                elements: self.leaf_extent(self.orders.innermost(operand)),
            });
        }
        let rhs_partner = match self.orders.rhs {
            BindingOrder::InBufferOrder => MatmulOperand::Lhs,
            BindingOrder::Stated => MatmulOperand::Out,
        };
        vectorization.require(VectorRequirement::Together {
            operand: MatmulOperand::Rhs,
            with: rhs_partner,
        });
        // A col rhs sums each cell from a line of partials along `K`, one lane each, so a unit
        // holding more than one column writes its cells one element at a time.
        if self.orders.rhs == BindingOrder::InBufferOrder && self.settings.columns.get() > 1 {
            vectorization.require(VectorRequirement::Elementwise {
                operand: MatmulOperand::Out,
            });
        }
    }

    /// It holds its sums in registers and contracts them with the device's vector arithmetic: the
    /// work. The reads are its routine's to count, which places its units.
    fn estimate(
        &self,
        item: &MatmulWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: self.registers_per_unit(item),
        });
    }
}

impl MatmulMicrokernel for PlaneShuffleMicrokernel {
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

    fn orders(&self) -> MatmulOperands<BindingOrder> {
        self.orders
    }

    fn planned_space(&self) -> Option<MatmulBlocks> {
        self.blocks.map(|blocks| blocks.space)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{MatmulDestination, MatmulDimensions, MatmulReading, MatmulRows};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order;
    use cubek_std::microkernel::OperandSource;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// `rows` rows of `f16` against a col rhs, every row held whole.
    fn item(rows: usize) -> MatmulWorkItem {
        MatmulWorkItem {
            elements: MatmulOperands::all(F16),
            sum: F32,
            layouts: MatmulOperands {
                rhs: MatmulLayout::Col,
                ..MatmulOperands::all(MatmulLayout::Row)
            },
            blocks: None,
            rows: MatmulRows::Whole(rows),
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// The plane at `rows` rows and `settings`, on a 32-wide plane.
    fn plane(rows: usize, settings: PlaneShuffleMicrokernelSettings) -> PlaneShuffleMicrokernel {
        PlaneShuffleMicrokernel::candidates(&devices::m2_pro(), &item(rows), &settings)
            .next()
            .expect("the plane is sized")
    }

    /// Eight rows at two a unit: four units along `M`, which leave eight of the plane's units to
    /// share `K`, and the plane still filled.
    #[test]
    fn units_split_eight_rows_two_a_unit() {
        let plane = plane(8, PlaneShuffleMicrokernelSettings::TWO_ROWS_A_UNIT);
        assert_eq!(
            (plane.rows, plane.units_along_m, plane.units_along_k),
            (2, 4, 8)
        );
        assert_eq!(plane.plane_width(), 32);
    }

    /// Rows a unit's share cannot split stay whole: one row, and three rows the plane's width does
    /// not divide.
    #[test]
    fn rows_no_unit_split_divides_stay_whole() {
        let one_a_unit = PlaneShuffleMicrokernelSettings {
            rows_per_unit: NonZeroUsize::new(1),
            ..PlaneShuffleMicrokernelSettings::DEFAULT
        };
        assert_eq!(plane(1, one_a_unit).units_along_m, 1);
        assert_eq!(plane(3, one_a_unit).units_along_m, 1);
    }

    /// Split rows cut a unit's registers: a quarter of the accumulator at eight rows, two a unit.
    #[test]
    fn split_rows_hold_fewer_sums_a_unit() {
        let whole = plane(8, PlaneShuffleMicrokernelSettings::DEFAULT);
        let split = plane(8, PlaneShuffleMicrokernelSettings::TWO_ROWS_A_UNIT);
        assert_eq!(whole.accumulator_scalars(), 4 * split.accumulator_scalars());
    }

    /// `rows` rows against a `4096 × 4096` NVFP4 rhs in tile order, read at four words a load:
    /// values a block down `k` a read, scales a word of four blocks.
    fn tile_order(rows: usize) -> MatmulWorkItem {
        tile_order_in(rows, tile_order::TileWords::RowByRow, (128, 8))
    }

    /// [`tile_order`] with its tiles' words in `words` order, each tile `tile` values `(k, rows)`.
    fn tile_order_in(
        rows: usize,
        words: tile_order::TileWords,
        tile: (usize, usize),
    ) -> MatmulWorkItem {
        let rhs = Operand::packed(K, 8, K, cubek_std::NVFP4_BLOCK, 4)
            .in_tile_order(
                tile_order::TileOrder::laid(&tile_order::nvfp4_scheme(), words, tile)
                    .expect("NVFP4 is tile order"),
                N,
                4,
            )
            .expect("tile order is read");
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: F16,
                rhs: F32,
                out: F16,
            },
            sum: F32,
            layouts: MatmulOperands {
                rhs: MatmulLayout::Col,
                ..MatmulOperands::all(MatmulLayout::Row)
            },
            blocks: Some(MatmulBlocks {
                packings: MatmulOperands {
                    rhs: Some(Packing {
                        operand: rhs,
                        scheme: tile_order::nvfp4_scheme(),
                    }),
                    ..MatmulOperands::all(None)
                },
                m: rows,
                n: 4096,
                k: 4096,
            }),
            rows: MatmulRows::Whole(rows),
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// The lead plane against the packed rhs at `rows` rows and `rows_per_unit` rows a unit,
    /// on a 32-wide plane.
    fn packed(rows: usize, rows_per_unit: usize) -> PlaneShuffleMicrokernel {
        let settings = PlaneShuffleMicrokernelSettings::stepping(1, Some(rows_per_unit));
        PlaneShuffleMicrokernel::candidates(&devices::m2_pro(), &tile_order(rows), &settings)
            .next()
            .expect("the lead plane is sized")
    }

    /// `rows` rows against a transposed `[k, n]` q4/q8 rhs whose `k` is one block: `PackedU32(1)`
    /// with 32-wide blocks, as a tied embedding reaches matmul.
    fn transposed_single_block(rows: usize, value: QuantValue) -> MatmulWorkItem {
        let scheme = QuantScheme::default()
            .with_value(value)
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::F32)])
            .with_store(QuantStore::PackedU32(1));
        let rhs = Operand::of_scheme(&scheme, K, [K, N]).expect("a transposed packed rhs");
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: F16,
                rhs: F32,
                out: F16,
            },
            sum: F32,
            layouts: MatmulOperands {
                rhs: MatmulLayout::Col,
                ..MatmulOperands::all(MatmulLayout::Row)
            },
            blocks: Some(MatmulBlocks {
                packings: MatmulOperands {
                    rhs: Some(Packing {
                        operand: rhs,
                        scheme,
                    }),
                    ..MatmulOperands::all(None)
                },
                m: rows,
                n: 32,
                k: 32,
            }),
            rows: MatmulRows::Whole(rows),
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// Eight rows at two a unit against a packed rhs: four units along `M`, which leave eight
    /// of the plane's units to share `K`; the step is one column by a word of scales, sixty-four
    /// of `k`.
    #[test]
    fn units_split_eight_rows_of_a_packed_product_two_a_unit() {
        let plane = packed(8, 2);
        assert_eq!(
            (plane.rows, plane.units_along_m, plane.units_along_k),
            (2, 4, 8)
        );
        assert_eq!(plane.plane_width(), 32);
        assert_eq!((plane.columns(), plane.depth()), (1, 64));
    }

    /// Rows a unit's share cannot split stay whole against a packed rhs too: one row, and three
    /// rows the plane's width does not divide.
    #[test]
    fn packed_rows_no_unit_split_divides_stay_whole() {
        assert_eq!(packed(1, 2).units_along_m, 1);
        assert_eq!(packed(3, 1).units_along_m, 1);
    }

    /// A packed rhs is read a step of `K` a turn: a setting stating a deeper block sizes no plane
    /// against it.
    #[test]
    fn a_packed_rhs_is_read_one_step_a_turn() {
        let settings = PlaneShuffleMicrokernelSettings::DEFAULT;
        assert_eq!(
            PlaneShuffleMicrokernel::candidates(&devices::m2_pro(), &tile_order(1), &settings)
                .count(),
            0,
        );
    }

    /// One transaction's worth of units along `K` against a packed rhs whose rows each lie in a
    /// run of their own: fewer than the plane, the rest of it along `N`, every unit a turn.
    #[test]
    fn one_transaction_puts_the_rest_of_the_plane_along_n() {
        let hw = devices::m2_pro();
        let settings = PlaneShuffleMicrokernelSettings::stepping(1, None).one_transaction();
        let planes: Vec<_> =
            PlaneShuffleMicrokernel::candidates(&hw, &tile_order(1), &settings).collect();
        assert!(!planes.is_empty());
        for plane in planes {
            assert!(plane.units_along_k < plane.plane_width(), "{plane}");
            assert!(plane.groups_along_n > 1, "{plane}");
        }
    }

    /// A tile's worth of units along `K` against a packed rhs laid block by block, whose 64-deep
    /// tiles each lie as one run: four units along `K`, each read two rows of one block, read the
    /// tile whole between them with the plane's other units beside them along `N`.
    #[test]
    fn one_tile_reads_a_block_by_block_tile_whole() {
        let settings = PlaneShuffleMicrokernelSettings::stepping(1, None).one_tile();
        let item = tile_order_in(1, tile_order::TileWords::BlockByBlock, (64, 16));
        let planes: Vec<_> =
            PlaneShuffleMicrokernel::candidates(&devices::m2_pro(), &item, &settings).collect();
        assert!(!planes.is_empty());
        for plane in planes {
            assert_eq!(plane.units_along_k, 4, "{plane}");
            assert_eq!(plane.groups_along_n, 8, "{plane}");
        }
    }

    /// A tile laid row by row is one run too, each row's blocks one after another: one tile reads
    /// it whole, a few units along `K` beside the plane's others along its rows.
    #[test]
    fn one_tile_reads_a_row_by_row_tile_whole() {
        let settings = PlaneShuffleMicrokernelSettings::stepping(1, None).one_tile();
        let item = tile_order_in(1, tile_order::TileWords::RowByRow, (64, 16));
        let planes: Vec<_> =
            PlaneShuffleMicrokernel::candidates(&devices::m2_pro(), &item, &settings).collect();
        assert!(!planes.is_empty());
        for plane in planes {
            assert!(plane.units_along_k > 1, "{plane}");
            assert!(plane.groups_along_n > 1, "{plane}");
        }
    }

    /// A float rhs has no stored tiles: one tile sizes no plane there, where it would be one
    /// transaction again.
    #[test]
    fn one_tile_sizes_nothing_against_a_float_rhs() {
        let settings = PlaneShuffleMicrokernelSettings::stepping(1, None).one_tile();
        assert_eq!(
            PlaneShuffleMicrokernel::candidates(&devices::m2_pro(), &item(1), &settings).count(),
            0
        );
    }

    /// A transposed q4/q8 rhs whose `k` is one block sizes planes whose `K` walk is non-empty:
    /// every candidate tiles, and none reads deeper than `k`.
    #[test]
    fn a_transposed_single_block_rhs_sizes_only_nonempty_k_walks() {
        let settings = PlaneShuffleMicrokernelSettings::stepping(1, None);
        for value in [QuantValue::Q8S, QuantValue::Q4S] {
            for rows in [1, 3] {
                let item = transposed_single_block(rows, value);
                let planes: Vec<_> =
                    PlaneShuffleMicrokernel::candidates(&devices::m2_pro(), &item, &settings)
                        .collect();
                assert!(!planes.is_empty(), "{value:?} rows={rows}");
                for plane in planes {
                    let _ = plane.tiling();
                    assert!(plane.depth() <= 32, "{plane}");
                }
            }
        }
    }
}
