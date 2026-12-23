use super::plan::PlaneShufflePlan;
use crate::matmul::plane::{
    PlaneFragmentRowsAlong, PlaneShuffleKSplit, PlaneShuffleMatmulMicrokernelSettings,
    plane_shuffle_microkernel,
};
use crate::matmul::{
    MatmulBlocks, MatmulDim, MatmulDimensions, MatmulLayout, MatmulMicrokernel, MatmulOperand,
    MatmulOperands, MatmulRead, MatmulRows, MatmulStatement, MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::layout::Run;
use cubecl::tile::{Dimension, Levels, Region, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::matmul_dimensions::{K, N};
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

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
/// scale, and a step is the rhs's ([`VectorRegion`](cubecl::tile::VectorRegion)). Where the scales
/// group `K`, a unit takes a word of scales a turn and the units take turns, so a unit holds whole
/// blocks and the walk over them sits above the units; where they do not, each unit takes a
/// contiguous run of `K`. A unit's columns are whole reads of the rhs, or whole words of scales
/// where the scales group `N`.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShuffleMatmulMicrokernel {
    /// Its rows and step, the plane's units, the operands' orders and dimensions, and a packed
    /// rhs's blocks, resolved together.
    #[cube(comptime)]
    plan: PlaneShufflePlan,
}

#[cube]
impl PlaneShuffleMatmulMicrokernel {
    /// `sum += a · b` over one step `step` of one plane, each unit adding its block
    /// (`plane_shuffle_microkernel`). Run by one plane, each unit on its own block; it reads `a`
    /// and `b` and adds into `sum`, and issues no barrier. Each unit reads its window of each
    /// operand as `reads` says.
    ///
    /// # Assumptions
    ///
    /// - `sum` is the plane's register accumulator of its units' blocks, which the caller opens,
    ///   walks through `K` and drains, the drain summing the units' partials across the plane.
    /// - `step` is one step of that walk, inside the regions `sum`, `a` and `b` cover.
    ///
    /// # Guarantees
    ///
    /// - Each unit's block of `sum` holds what it held plus the unit's share of `a · b` over
    ///   `step`; `a` and `b` are only read.
    pub fn matmul(
        &self,
        step: &Region,
        sum: &Tile,
        a: &Tile,
        b: &Tile,
        #[comptime] reads: MatmulOperands<MatmulRead>,
    ) {
        plane_shuffle_microkernel(step, sum, a, b, reads, PlaneFragmentRowsAlong::M)
    }
}

/// A packed rhs as the plane shuffle reads it: its blocks over the rows the plane holds, and the
/// cut a unit's columns and its share of `K` move in.
///
/// Its levels are stated over the problem's block-split space: the dimensions the
/// blocks split `N` and `K` into, and the position inside a block of `M`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShuffleBlocks {
    /// The space the rhs's blocks cut, over the rows the plane holds
    /// ([`MatmulBlocks::over_rows`]): every product whose rows it holds runs one kernel.
    pub space: MatmulBlocks,
    /// The dimension a unit's columns land on, one of those the blocks split `N` into, and how
    /// many of it a unit holds: the settings' steps of `N`, narrowed until `n` closes in them.
    ///
    /// Read off an extent, an exception to the crate's rule: the space is cut into scale blocks
    /// and compiled in whole, so a unit's columns are a cut of that space.
    pub column_cut: (Dimension, usize),
    /// Elements of `K` one unit reads a turn: one step, a word of scales where they group `K`.
    pub depth_element_count: usize,
}

impl PlaneShuffleMatmulMicrokernel {
    /// The most rows a plane holds: each row is held in registers against every step of the rhs,
    /// a row the kernel unrolls, compiled in.
    pub const MAX_ROWS: usize = 8;

    /// What a product of no rows, or of more than [`MAX_ROWS`](Self::MAX_ROWS), is declined with.
    pub const ROWS_OUT_OF_RANGE: Decline = Decline::ShapeUnserved {
        why: "the plane shuffle holds from one row to `PlaneShuffleMatmulMicrokernel::MAX_ROWS`, \
              every one against one read of the rhs",
    };

    /// Elements of the output's columns one unit reads a step: its block's columns, each a vector
    /// where the rhs runs along `N`, or a packed rhs's steps of them.
    pub fn columns(&self) -> usize {
        self.plan.column_element_count
    }

    /// Rows of the lhs one unit holds, each against every column it reads.
    #[cfg(feature = "testing")]
    pub fn rows(&self) -> usize {
        self.plan.row_count
    }

    /// Groups of units the plane holds beside each other along `N`, each reading its own run of
    /// columns.
    pub fn groups_along_n(&self) -> usize {
        self.plan.group_count_along_n
    }

    /// Units sharing one run of columns and rows, each taking every `units_along_k`-th step of
    /// `K`.
    pub fn units_along_k(&self) -> usize {
        self.plan.unit_count_along_k
    }

    /// The plane width this kernel is compiled for, which its launch must match: the units add
    /// their partials across exactly this many lanes.
    pub fn plane_width(&self) -> usize {
        self.plan.plane_width()
    }

    /// The dimension a unit's columns land on, and how many of it a unit holds: the one of the
    /// dimensions a packed rhs's blocks split `N` into.
    pub fn column_cut(&self) -> (Dimension, usize) {
        self.plan.column_cut()
    }

    /// The extent along `dim` of one unit's step: the leaf of its statement's
    /// [`tiling`](crate::matmul::MatmulStatement::tiling).
    pub fn leaf_extent(&self, dim: MatmulDim) -> usize {
        self.plan.leaf_extent(dim)
    }

    /// 32-bit registers one unit keeps: its accumulator, summed in `item.sum`, and one step's
    /// block of the lhs and the rhs, a packed rhs's a word a column.
    ///
    /// # Guarantees
    ///
    /// - A lower bound on what the compiled kernel holds, which adds addressing and loop state.
    pub fn registers_per_unit(&self, item: &MatmulWorkItem) -> u32 {
        self.plan.registers_per_unit(item)
    }

    /// The software matmul a plane's sum opens as: all of one unit's accumulator.
    pub fn software_matmul(&self) -> SoftwareMatmul {
        self.plan.software_matmul()
    }
}

impl PlaneShuffleMatmulMicrokernel {
    /// What a packed lhs whose read along `K` is longer than the packed rhs's is declined with: the
    /// plane lines the lhs at the values the rhs serves a step, which would split a word of the
    /// lhs. A `q4` activation's word of eight against a `q8` weight's of four, say.
    pub(crate) const PACKED_LHS_READ_PAST_RHS: Decline = Decline::FormatUnserved {
        why: "the plane shuffle lines a packed lhs at the values the rhs serves a step, and a read \
              of the lhs along K is longer than the rhs's",
    };

    /// What an rhs lined along neither of its dimensions is declined with.
    const STRIDED_RHS: Decline = Decline::FormatUnserved {
        why: "the plane shuffle reads an rhs lined along `K` or `N`",
    };

    /// The turns the plane's units take through a packed rhs's `K`, a word of scale blocks a
    /// unit a turn, which a cube's planes divide between them. `None` for a float rhs, and
    /// where the scales group no `K`.
    pub(crate) fn turns(&self) -> Option<usize> {
        self.plan.turns()
    }

    /// What one step of the plane covers where its units take `K` in turns: one unit's step, and
    /// the plane's units over `K` in turns, over `M` and over `N` beside each other. A cube whose
    /// planes share a step states them around this. `None` where each unit walks a run of a packed
    /// rhs's `K` of its own, which planes cannot split without splitting the run.
    pub(crate) fn step_levels(&self) -> Option<Levels> {
        self.plan.step_levels()
    }

    /// The rhs's scale blocks and the step a unit moves in, where it is packed.
    pub(crate) fn blocks(&self) -> Option<PlaneShuffleBlocks> {
        self.plan.blocks
    }

    /// The caller's dimensions its levels are stated along.
    pub(crate) fn dimensions(&self) -> MatmulDimensions {
        self.plan.dimensions
    }
}

/// Its rows, a unit's step in elements, its units along `M`, `K` and `N`, and how the rhs lies.
impl core::fmt::Display for PlaneShuffleMatmulMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(&self.plan, f)
    }
}

impl Microkernel for PlaneShuffleMatmulMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = PlaneShuffleMatmulMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = concat!(
        "the plane shuffle needs a plane width the device commits to, and against a packed rhs ",
        "settings one read deep, a split of K its scale words close and unit columns that close n",
    );

    /// [`DECLINE`](Self::DECLINE), and for settings reading in stored tiles or by block that
    /// they read a packed rhs alone.
    fn decline(settings: &Self::Settings) -> &'static str {
        settings.decline()
    }

    /// Its [`RACED`](PlaneShuffleMatmulMicrokernelSettings::RACED) settings, the same on every
    /// device.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::RACED.to_vec()
    }

    /// From one row to [`MAX_ROWS`](Self::MAX_ROWS), every one held whole, an rhs lined along one
    /// of its dimensions, and a packed lhs read along `K` no longer than a packed rhs.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        admitted(item)
    }

    /// Settings for a packed rhs asked about a float one, then a device committing to no plane
    /// width, then extents the settings do not close.
    fn refusal(hw: &Hardware, item: &MatmulWorkItem, settings: &Self::Settings) -> Decline {
        let why = settings.decline();
        if item.blocks.is_none() && settings.reads_packed_alone() {
            return Decline::NotItsInput { why };
        }
        match hw.plane_dim() {
            Err(_) => Decline::CardLacks { why },
            Ok(_) => Decline::ShapeUnserved { why },
        }
    }

    /// The one the settings size, where the device commits to a plane width: its units merge their
    /// partials across the plane, so a guessed width sums the wrong units. It holds every row of
    /// the product, one to [`MAX_ROWS`](Self::MAX_ROWS), and reads an rhs lined along one of its
    /// dimensions, and a packed lhs whose read along `K` ends within a packed rhs's. Against a
    /// packed rhs, one for each count of steps of `N` from the settings' down to one (its packed
    /// steps).
    fn candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let settings = *settings;
        let rhs = order_of(item.layouts.rhs);
        let plane_width = hw.plane_size().ok().map(|width| width as usize);
        let sizing = lhs_read_within_rhs(item)
            .ok()
            .and(rows_held(item))
            .zip(rhs)
            .zip(plane_width);
        sizing
            .into_iter()
            .flat_map(move |((rows, rhs), plane_width)| {
                let units_along_m = settings.units_along_m(rows, plane_width);
                // The plane's share left by the units along `M`, for the units along `K` and `N`.
                let shared = plane_width / units_along_m;
                let sized = move |units_along_k: usize, step: (usize, usize, usize), blocks| {
                    let (columns, depth, cell) = step;
                    Self {
                        plan: PlaneShufflePlan {
                            row_count: rows / units_along_m,
                            column_element_count: columns,
                            depth_element_count: depth,
                            cell_scalar_count: cell,
                            unit_count_along_m: units_along_m,
                            unit_count_along_k: units_along_k,
                            group_count_along_n: shared / units_along_k,
                            orders: MatmulOperands {
                                rhs,
                                ..MatmulOperands::all(BindingOrder::Stated)
                            },
                            dimensions: item.dimensions,
                            blocks,
                        },
                    }
                };
                let float = float_settings(item, &settings).map(move |settings| {
                    let units_along_k = settings.k_split.units(hw, item, settings.depth, shared);
                    let rhs_vectors = hw.vector_ceiling(item.elements.rhs);
                    sized(units_along_k, float_step(settings, rhs, rhs_vectors), None)
                });
                // Read by block or by explicit tiled word width, the space is planned so and its
                // routine binds it as planned.
                let planned = item.blocks.and_then(|space| {
                    match (settings.by_block, settings.load_word_count) {
                        (true, _) => space.by_block(),
                        (false, Some(words)) => space.by_load(words.get()),
                        (false, None) => Some(space),
                    }
                });
                let packed = planned.into_iter().flat_map(move |space| {
                    let planned = item.with_blocks(space);
                    let held = space.over_rows(rows);
                    packed_steps(hw, &planned, &settings, held, shared).map(
                        move |(units_along_k, columns, blocks)| {
                            let cell = space.operand(MatmulOperand::Rhs).read(K);
                            sized(
                                units_along_k,
                                (columns, blocks.depth_element_count, cell),
                                Some(blocks),
                            )
                        },
                    )
                });
                float.into_iter().chain(packed)
            })
    }

    /// Each operand's step is the leaf's extent along the dimension it is bound innermost along,
    /// a col rhs's contracted with the lhs's and a row rhs's lined with the output's cells.
    /// Nothing against a packed rhs: every width follows from its packing.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<MatmulOperand>) {
        for requirement in self.plan.requirements() {
            vectorization.require(requirement);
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
            registers: self.plan.registers_per_unit(item),
        });
    }
}

impl MatmulMicrokernel for PlaneShuffleMatmulMicrokernel {
    /// Its tiling is the plane's levels, its planned space a packed rhs's blocks.
    fn statement(&self) -> MatmulStatement {
        self.plan.statement()
    }
}

/// Why `item` is one no plane shuffle serves on any device, if it is.
fn admitted(item: &MatmulWorkItem) -> Result<(), Decline> {
    rows_held(item).ok_or(PlaneShuffleMatmulMicrokernel::ROWS_OUT_OF_RANGE)?;
    lhs_read_within_rhs(item)?;
    match item.layouts.rhs {
        MatmulLayout::Col | MatmulLayout::Row => Ok(()),
        MatmulLayout::Strided => Err(PlaneShuffleMatmulMicrokernel::STRIDED_RHS),
    }
}

/// The rows the plane holds of `item`: every one, from one to
/// [`MAX_ROWS`](PlaneShuffleMatmulMicrokernel::MAX_ROWS). None for an item outside them, or that
/// tiles its rows.
fn rows_held(item: &MatmulWorkItem) -> Option<usize> {
    match item.rows {
        MatmulRows::Whole(rows)
            if (1..=PlaneShuffleMatmulMicrokernel::MAX_ROWS).contains(&rows) =>
        {
            Some(rows)
        }
        MatmulRows::Whole(_) | MatmulRows::Tiled => None,
    }
}

/// That a packed lhs's read along `K` ends within a packed rhs's, where both are packed: a longer
/// one would split an lhs word between the rhs's reads.
fn lhs_read_within_rhs(item: &MatmulWorkItem) -> Result<(), Decline> {
    let past = item.blocks.is_some_and(|space| {
        let [lhs, rhs] = MatmulOperand::INPUTS.map(|input| space.packings.get(input));
        lhs.zip(rhs)
            .is_some_and(|(lhs, rhs)| lhs.operand.read(K) > rhs.operand.read(K))
    });
    match past {
        true => Err(PlaneShuffleMatmulMicrokernel::PACKED_LHS_READ_PAST_RHS),
        false => Ok(()),
    }
}

/// `settings` where they read `item`'s rhs as a float one: none for a packed rhs, nor for
/// settings reading one in stored tiles, by block, or by explicit tiled word width, which a float
/// rhs has none of.
fn float_settings<'a>(
    item: &MatmulWorkItem,
    settings: &'a PlaneShuffleMatmulMicrokernelSettings,
) -> Option<&'a PlaneShuffleMatmulMicrokernelSettings> {
    match (
        item.blocks,
        settings.by_block,
        settings.load_word_count,
        settings.k_split,
    ) {
        (Some(_), _, _, _)
        | (None, true, _, _)
        | (None, _, Some(_), _)
        | (None, false, None, PlaneShuffleKSplit::Run(Run::StoredTile)) => None,
        (
            None,
            false,
            None,
            PlaneShuffleKSplit::WholePlane | PlaneShuffleKSplit::Run(Run::Load | Run::Transaction),
        ) => Some(settings),
    }
}

/// A unit's step against a float rhs read in `rhs` order at `settings`, as its columns and
/// depth in elements and its accumulator's cell in scalars: a read along the rhs's own
/// dimension is one vector of `rhs_vectors` elements, the widest the device reads it in, and a
/// col rhs's cell a line of partials as wide.
fn float_step(
    settings: &PlaneShuffleMatmulMicrokernelSettings,
    rhs: BindingOrder,
    rhs_vectors: usize,
) -> (usize, usize, usize) {
    let (columns, depth) = (settings.columns.get(), settings.depth.get());
    match rhs {
        BindingOrder::InBufferOrder => (columns, depth * rhs_vectors, rhs_vectors),
        BindingOrder::Stated => (columns * rhs_vectors, depth, 1),
    }
}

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

/// The units along `K` that spread a packed rhs whose blocks cut `space`, the columns a unit reads
/// of it and the blocks it reads them in, for each count of steps of `N` ([`VectorRegion`](cubecl::tile::VectorRegion))
/// from the settings' down to one whose columns close `n` on one split dimension and leave `shared`
/// units, the plane's share left by the units along `M`, whole groups along `N`.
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
    settings: &PlaneShuffleMatmulMicrokernelSettings,
    space: MatmulBlocks,
    shared: usize,
) -> impl Iterator<Item = (usize, usize, PlaneShuffleBlocks)> + use<> {
    let operand = space.operand(MatmulOperand::Rhs);
    let vectors = space.operands().vector_region(hw, &item.elements);
    let (step_k, columns_a_step) = (vectors.along(K), vectors.along(N));
    let depth_steps = settings.depth.get();
    let depth = step_k * depth_steps;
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
    let units_along_k = units_distributing_depth(&operand, space.k, depth, wanted.unwrap_or(1));
    let groups_along_n = shared / units_along_k;
    let grouped = operand.grouping(K, space.k);
    let depth_allowed = settings.depth == NonZeroUsize::MIN
        || (grouped.is_some() && depth_steps.is_power_of_two() && depth_steps <= 2);
    let step_aligned = grouped.is_none_or(|block| {
        step_k == operand.read(K).max(block * operand.scales_per_word())
            && step_k.is_multiple_of(block)
    });
    let fits_turns = wanted.is_some()
        && depth_allowed
        // A whole plane walks `K` with every unit it can spread; the splits that put the rest
        // of the plane along `N` need groups that fill it.
        && (settings.k_split == PlaneShuffleKSplit::WholePlane
            || shared.is_multiple_of(units_along_k))
        && step_aligned
        && depth
            .checked_mul(units_along_k)
            .is_some_and(|turn| space.k.is_multiple_of(turn))
        && operand.spread_across(K, space.k, units_along_k).is_ok();
    let steps = match fits_turns {
        true => settings.columns.get(),
        false => 0,
    };
    (1..=steps)
        .rev()
        .map(move |steps| steps * columns_a_step)
        .filter(move |&columns| {
            space.n.is_multiple_of(columns) && (space.n / columns).is_multiple_of(groups_along_n)
        })
        .filter_map(move |columns| match operand.cut(N, space.n, columns)[..] {
            [column_cut] => Some((
                units_along_k,
                columns,
                PlaneShuffleBlocks {
                    space,
                    column_cut,
                    depth_element_count: depth,
                },
            )),
            _ => None,
        })
}

/// The widest divisor of `wanted` units that evenly distributes `extent` in turns of `depth`
/// elements along a grouped `K`, falling back to
/// [`cubek_std::layout::stored::Operand::units_distributing`] when `K` is ungrouped or `depth`
/// does not divide `extent`.
fn units_distributing_depth(
    operand: &cubek_std::layout::stored::Operand,
    extent: usize,
    depth: usize,
    wanted: usize,
) -> usize {
    if operand.grouping(K, extent).is_none() || depth == 0 || !extent.is_multiple_of(depth) {
        return operand.units_distributing(K, extent, wanted);
    }
    let unit_turns = extent / depth;
    (1..=wanted)
        .rev()
        .find(|&group| wanted.is_multiple_of(group) && unit_turns.is_multiple_of(group))
        .unwrap_or(wanted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{MatmulDestination, MatmulDimensions, MatmulReading};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order;
    use cubek_std::matmul_dimensions::M;
    use cubek_std::microkernel::OperandSource;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// `value` packed down `K` of an input laid over `dimensions`, under `f32` scales of 32 along
    /// it.
    fn packed_down_k(value: QuantValue, dimensions: [Dimension; 2]) -> Packing {
        let (block, store) = match dimensions[0] {
            K => ([32, 1], QuantStore::PackedU32(1)),
            _ => ([1, 32], QuantStore::PackedU32(0)),
        };
        let scheme = QuantScheme::default()
            .with_value(value)
            .with_levels([BlockScale::per_block(block, ScaleDtype::F32)])
            .with_store(store);
        Packing {
            operand: Operand::of_scheme(&scheme, K, dimensions).expect("one dimension a block"),
            scheme,
        }
    }

    /// Eight rows of a packed `lhs` against a packed col `rhs`, both read down `K`.
    fn two_packed(lhs: QuantValue, rhs: QuantValue) -> MatmulWorkItem {
        MatmulWorkItem {
            elements: MatmulOperands {
                out: F16,
                ..MatmulOperands::all(F32)
            },
            blocks: Some(MatmulBlocks {
                packings: MatmulOperands {
                    lhs: Some(packed_down_k(lhs, [M, K])),
                    rhs: Some(packed_down_k(rhs, [K, N])),
                    out: None,
                },
                m: 8,
                n: 64,
                k: 1024,
            }),
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            ..item(8)
        }
    }

    /// A `q4` lhs's word of eight read against a `q8` rhs's word of four yields no plane, as
    /// `admits` declines it; the other way round, a `q8` lhs against a `q4` rhs yields some.
    #[test]
    fn a_packed_lhs_read_past_the_rhs_yields_no_plane() {
        let hw = devices::m2_pro();
        let settings = PlaneShuffleMatmulMicrokernelSettings::stepping(1, None);
        let planes = |item: &MatmulWorkItem| {
            PlaneShuffleMatmulMicrokernel::candidates(&hw, item, &settings).count()
        };
        let past = two_packed(QuantValue::Q4S, QuantValue::Q8S);
        assert_eq!(
            PlaneShuffleMatmulMicrokernel::admits(&past),
            Err(PlaneShuffleMatmulMicrokernel::PACKED_LHS_READ_PAST_RHS)
        );
        assert_eq!(planes(&past), 0);
        let within = two_packed(QuantValue::Q8S, QuantValue::Q4S);
        assert_eq!(PlaneShuffleMatmulMicrokernel::admits(&within), Ok(()));
        assert!(planes(&within) > 0);
    }

    /// `admits` holds from one row to `MAX_ROWS`, every one whole; candidates yield no plane
    /// outside the rows either.
    #[test]
    fn admits_refuses_rows_out_of_range() {
        let settings = PlaneShuffleMatmulMicrokernelSettings::DEFAULT;
        let hw = devices::m2_pro();
        let max = PlaneShuffleMatmulMicrokernel::MAX_ROWS;
        let out_of_range = [
            item(0),
            item(max + 1),
            MatmulWorkItem {
                rows: MatmulRows::Tiled,
                ..item(1)
            },
        ];
        for item in out_of_range {
            assert_eq!(
                PlaneShuffleMatmulMicrokernel::admits(&item),
                Err(PlaneShuffleMatmulMicrokernel::ROWS_OUT_OF_RANGE),
                "{:?}",
                item.rows
            );
            let planes = PlaneShuffleMatmulMicrokernel::candidates(&hw, &item, &settings);
            assert_eq!(planes.count(), 0, "{:?}", item.rows);
        }
        assert_eq!(PlaneShuffleMatmulMicrokernel::admits(&item(max)), Ok(()));
    }

    /// `admits` holds an rhs lined along `K` or `N`, and refuses one lined along neither.
    #[test]
    fn admits_refuses_a_strided_rhs() {
        let strided = MatmulWorkItem {
            layouts: MatmulOperands {
                rhs: MatmulLayout::Strided,
                ..item(1).layouts
            },
            ..item(1)
        };
        assert_eq!(
            PlaneShuffleMatmulMicrokernel::admits(&strided),
            Err(PlaneShuffleMatmulMicrokernel::STRIDED_RHS)
        );
    }

    /// A device committing to no plane width, as RDNA's wave32 or wave64 range does, runs no
    /// plane: its units add their partials across a width the kernel is compiled for.
    #[test]
    fn a_device_committing_to_no_plane_width_runs_no_plane() {
        let (hw, item) = (devices::rdna_range(), item(8));
        let settings = PlaneShuffleMatmulMicrokernelSettings::DEFAULT;
        let planes = PlaneShuffleMatmulMicrokernel::candidates(&hw, &item, &settings);
        assert_eq!(planes.count(), 0);
    }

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
    fn plane(
        rows: usize,
        settings: PlaneShuffleMatmulMicrokernelSettings,
    ) -> PlaneShuffleMatmulMicrokernel {
        PlaneShuffleMatmulMicrokernel::candidates(&devices::m2_pro(), &item(rows), &settings)
            .next()
            .expect("the plane is sized")
    }

    /// Eight rows at two a unit: four units along `M`, which leave eight of the plane's units to
    /// share `K`, and the plane still filled.
    #[test]
    fn units_split_eight_rows_two_a_unit() {
        let plane = plane(8, PlaneShuffleMatmulMicrokernelSettings::TWO_ROWS_A_UNIT);
        assert_eq!(
            (
                plane.plan.row_count,
                plane.plan.unit_count_along_m,
                plane.plan.unit_count_along_k
            ),
            (2, 4, 8)
        );
        assert_eq!(plane.plane_width(), 32);
    }

    /// Rows a unit's share cannot split stay whole: one row, and three rows the plane's width does
    /// not divide.
    #[test]
    fn rows_no_unit_split_divides_stay_whole() {
        let one_a_unit = PlaneShuffleMatmulMicrokernelSettings {
            rows_per_unit: NonZeroUsize::new(1),
            ..PlaneShuffleMatmulMicrokernelSettings::DEFAULT
        };
        assert_eq!(plane(1, one_a_unit).plan.unit_count_along_m, 1);
        assert_eq!(plane(3, one_a_unit).plan.unit_count_along_m, 1);
    }

    /// Split rows cut a unit's registers: a quarter of the accumulator at eight rows, two a unit.
    #[test]
    fn split_rows_hold_fewer_sums_a_unit() {
        let whole = plane(8, PlaneShuffleMatmulMicrokernelSettings::DEFAULT);
        let split = plane(8, PlaneShuffleMatmulMicrokernelSettings::TWO_ROWS_A_UNIT);
        assert_eq!(
            whole.plan.accumulator_scalars(),
            4 * split.plan.accumulator_scalars()
        );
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
    fn packed(rows: usize, rows_per_unit: usize) -> PlaneShuffleMatmulMicrokernel {
        let settings = PlaneShuffleMatmulMicrokernelSettings::stepping(1, Some(rows_per_unit));
        PlaneShuffleMatmulMicrokernel::candidates(&devices::m2_pro(), &tile_order(rows), &settings)
            .next()
            .expect("the lead plane is sized")
    }

    /// Eight rows at two a unit against a packed rhs: four units along `M`, which leave eight
    /// of the plane's units to share `K`; the step is one column by a word of scales, sixty-four
    /// of `k`.
    #[test]
    fn units_split_eight_rows_of_a_packed_product_two_a_unit() {
        let plane = packed(8, 2);
        assert_eq!(
            (
                plane.plan.row_count,
                plane.plan.unit_count_along_m,
                plane.plan.unit_count_along_k
            ),
            (2, 4, 8)
        );
        assert_eq!(plane.plane_width(), 32);
        assert_eq!((plane.columns(), plane.plan.depth_element_count), (1, 64));
    }

    /// Rows a unit's share cannot split stay whole against a packed rhs too: one row, and three
    /// rows the plane's width does not divide.
    #[test]
    fn packed_rows_no_unit_split_divides_stay_whole() {
        assert_eq!(packed(1, 2).plan.unit_count_along_m, 1);
        assert_eq!(packed(3, 1).plan.unit_count_along_m, 1);
    }

    /// A packed rhs is read a step of `K` a turn: a setting stating a deeper block sizes no plane
    /// against it.
    #[test]
    fn a_packed_rhs_is_read_one_step_a_turn() {
        let settings = PlaneShuffleMatmulMicrokernelSettings::DEFAULT;
        assert_eq!(
            PlaneShuffleMatmulMicrokernel::candidates(
                &devices::m2_pro(),
                &tile_order(1),
                &settings
            )
            .count(),
            0,
        );
    }

    /// One transaction's worth of units along `K` against a packed rhs whose rows each lie in a
    /// run of their own: fewer than the plane, the rest of it along `N`, every unit a turn.
    #[test]
    fn one_transaction_puts_the_rest_of_the_plane_along_n() {
        let hw = devices::m2_pro();
        let settings = PlaneShuffleMatmulMicrokernelSettings::stepping(1, None).one_transaction();
        let planes: Vec<_> =
            PlaneShuffleMatmulMicrokernel::candidates(&hw, &tile_order(1), &settings).collect();
        assert!(!planes.is_empty());
        for plane in planes {
            assert!(
                plane.plan.unit_count_along_k < plane.plane_width(),
                "{plane}"
            );
            assert!(plane.groups_along_n() > 1, "{plane}");
        }
    }

    /// A tile's worth of units along `K` against a packed rhs laid block by block, whose 64-deep
    /// tiles each lie as one run: four units along `K`, each read two rows of one block, read the
    /// tile whole between them with the plane's other units beside them along `N`.
    #[test]
    fn one_tile_reads_a_block_by_block_tile_whole() {
        let settings = PlaneShuffleMatmulMicrokernelSettings::stepping(1, None).one_tile();
        let item = tile_order_in(1, tile_order::TileWords::BlockByBlock, (64, 16));
        let planes: Vec<_> =
            PlaneShuffleMatmulMicrokernel::candidates(&devices::m2_pro(), &item, &settings)
                .collect();
        assert!(!planes.is_empty());
        for plane in planes {
            assert_eq!(plane.plan.unit_count_along_k, 4, "{plane}");
            assert_eq!(plane.groups_along_n(), 8, "{plane}");
        }
    }

    /// A tile laid row by row is one run too, each row's blocks one after another: one tile reads
    /// it whole, a few units along `K` beside the plane's others along its rows.
    #[test]
    fn one_tile_reads_a_row_by_row_tile_whole() {
        let settings = PlaneShuffleMatmulMicrokernelSettings::stepping(1, None).one_tile();
        let item = tile_order_in(1, tile_order::TileWords::RowByRow, (64, 16));
        let planes: Vec<_> =
            PlaneShuffleMatmulMicrokernel::candidates(&devices::m2_pro(), &item, &settings)
                .collect();
        assert!(!planes.is_empty());
        for plane in planes {
            assert!(plane.plan.unit_count_along_k > 1, "{plane}");
            assert!(plane.groups_along_n() > 1, "{plane}");
        }
    }

    /// A float rhs has no stored tiles: one tile sizes no plane there, where it would be one
    /// transaction again.
    #[test]
    fn one_tile_sizes_nothing_against_a_float_rhs() {
        let settings = PlaneShuffleMatmulMicrokernelSettings::stepping(1, None).one_tile();
        assert_eq!(
            PlaneShuffleMatmulMicrokernel::candidates(&devices::m2_pro(), &item(1), &settings)
                .count(),
            0
        );
    }

    /// `depth = 2` doubles each unit's K-step and halves the plane's turn count on grouped packed
    /// weights, while `by_load(4)` widens tile-ordered NVFP4 row-by-row loads to 32 elements.
    #[test]
    fn packed_depth_two_and_wide_load_scale_depth_and_turns() {
        let hw = devices::rtx_pro_6000();
        let item = tile_order(1);

        let depth1 = PlaneShuffleMatmulMicrokernelSettings::stepping(1, None)
            .by_block()
            .one_tile();
        let depth2 = depth1.with_depth(2);
        let p1 = PlaneShuffleMatmulMicrokernel::candidates(&hw, &item, &depth1)
            .next()
            .expect("depth=1 by_block one_tile should size");
        let p2 = PlaneShuffleMatmulMicrokernel::candidates(&hw, &item, &depth2)
            .next()
            .expect("depth=2 by_block one_tile should size");
        assert_eq!(p1.plan.depth_element_count, 16);
        assert_eq!(p2.plan.depth_element_count, 32);
        assert_eq!(p1.turns(), Some(32));
        assert_eq!(p2.turns(), Some(16));

        let wide = PlaneShuffleMatmulMicrokernelSettings::stepping(1, None)
            .by_load(4)
            .one_tile();
        let p_wide = PlaneShuffleMatmulMicrokernel::candidates(&hw, &item, &wide)
            .next()
            .expect("4-word load one_tile should size");
        let planned = p_wide.blocks().expect("packed plan");
        assert_eq!(planned.space.operand(MatmulOperand::Rhs).read(K), 32);
        assert_eq!(p_wide.plan.depth_element_count, 64);
        assert_eq!(p_wide.units_along_k(), 4);
        assert_eq!(p_wide.groups_along_n(), 8);
        assert_eq!(p_wide.turns(), Some(16));

        // `by_load(4)` declines float rhs and BlockByBlock rhs.
        assert_eq!(
            PlaneShuffleMatmulMicrokernel::candidates(&hw, &self::item(1), &wide).count(),
            0
        );
        let block_by_block = tile_order_in(1, tile_order::TileWords::BlockByBlock, (128, 8));
        assert_eq!(
            PlaneShuffleMatmulMicrokernel::candidates(&hw, &block_by_block, &wide).count(),
            0
        );
    }
}
