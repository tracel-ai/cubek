use crate::kernels::dense::workspace::{MatmulReading, MatmulWorkspaceCapacity};
use crate::kernels::tensor::{PlainTensor, PlainTensorMatmulExt};
use core::num::NonZeroUsize;
use std::borrow::Cow;

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::Geometry;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Indexing, Semiring};
use cubecl::tune::Work;
use cubecl::zspace::metadata::Metadata;
use cubek_compose::{Composable, CompositionRecorder};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulBuffers, MatmulDestination, MatmulDim, MatmulDimensions, MatmulLayout,
    MatmulOperand, MatmulOperands, MatmulStoredTile,
};
use cubek_std::layout::stored::{BlockScales, OuterScale, OuterScaleSpread, Packing, StoredInput};
use cubek_std::layout::tile_order::TileOrder;
use cubek_std::layout::{BindingOrder, ColumnRoles};
use cubek_std::matmul_dimensions::{EXPERT, K, M, N, S, batch_dimension};
use cubek_std::operand::{OperandBindingSpec, ProjectionKind, StoredTileSpec, TensorId};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;

/// `out[b] = lhs[b] · rhs[b]` for every batch `b`, as the host describes it, each input as it is
/// stored ([`inputs`](Self::inputs)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulRoutineProblem {
    /// The output's batch extents, outermost first. An operand of extent one there is broadcast.
    pub batches: Vec<usize>,
    /// The lhs's rows as the problem was stated, which mean one batch's rows for a problem read
    /// off a tuning key, and every row, its batches already merged, for one read off tensors that
    /// hold every row whole. A launch reads it through
    /// [`MatmulView::rows`](crate::kernels::MatmulView::rows); only what is right for both forms
    /// reads it as stated: a problem that states no batches (the grouped and routed cases), and the
    /// demand estimate, whose batches multiply it either way.
    pub stated_rows: usize,
    pub n: usize,
    pub k: usize,
    /// The element each operand is read at: a float operand's stored one, a packed one's the
    /// element its words unpack into ([`inputs`](Self::inputs) says how it is stored).
    pub elements: MatmulOperands<ElemType>,
    /// Batches each operand holds: the output's, or fewer where an operand is broadcast.
    pub batches_held: MatmulOperands<usize>,
    /// The alignment of each operand's buffer in elements, over the dimensions the product names:
    /// the line widths a launch may bind it at, before the device or any component narrows them.
    pub elem_alignments: MatmulOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start: a slice of a larger tensor
    /// starts partway into it.
    pub start_bytes: MatmulOperands<u64>,
    /// How each operand's buffer lies, which a microkernel may bind it in the order of.
    pub layouts: MatmulOperands<MatmulLayout>,
    /// Each operand's alignment over the order its buffer steps, which a col operand bound in
    /// that order is read at; the stated one for any other.
    pub buffer_alignments: MatmulOperands<ElemAlignment>,
    /// The tile each operand is stored in, where it is one a descriptor lands whole rows of; none
    /// for an operand in rows, or stored in tiles no descriptor here reads.
    pub stored_tiles: MatmulOperands<Option<MatmulStoredTile>>,
    /// Where the output goes.
    pub destination: MatmulDestination,
    /// How each operand is stored: what its values are, the element they stand for, and how a read
    /// of them and of their scales lies. A float operand is the case with no scales.
    pub inputs: MatmulOperands<StoredInput>,
    /// The table an input reads one entry of per batch, where the product has one: which slab of
    /// a stacked rhs a batch contracts against, or the run of `K` it sums.
    pub index: Option<MatmulIndex>,
    /// The matrices the weight's columns hold: one, or two read in pairs, whose roles the space
    /// states along [`S`](cubek_std::matmul_dimensions::S), `n` then being one role's columns.
    pub roles: ColumnRoles,
    /// Caller-explicit lossy input rounding mode applied during contraction.
    pub reading: MatmulReading,
    /// Capacity of the caller-owned scratch workspace, when provided.
    pub workspace: Option<MatmulWorkspaceCapacity>,
}

/// What each batch's entry of a product's table says, the table's dims being the batches: one
/// entry per batch, read where the launch cuts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulIndex {
    /// The slab of the rhs the batch contracts against: the rhs is a stack of `slabs` `[k, n]`
    /// slabs along [`EXPERT`], which no level cuts, and an entry past it names no slab, so its
    /// batch sums nothing. `rows` says how the lhs and the output hold each batch's rows.
    Slab { slabs: usize, rows: SlabRows },
    /// Where the batch's run of `K` ends, both inputs holding every run end to end: the entry
    /// before it along the batches is where it starts. A run that ends before it starts sums
    /// nothing.
    RunOfK,
}

/// How the lhs and the output of a [`MatmulIndex::Slab`] product hold each batch's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlabRows {
    /// Each batch has rows of its own, `[batches.., rows, k]` and `[batches.., rows, n]`.
    PerBatch,
    /// The output is flat, `[rows, n]`, and a table ends each batch's group of rows, the end
    /// before it being where it starts. Rows past a group's end are never written, and no group is
    /// longer than the table's `max_rows`. `lhs` says how the lhs finds each group's rows.
    Grouped { lhs: GroupedLhs },
}

/// How the lhs of [`SlabRows::Grouped`] rows finds each group's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GroupedLhs {
    /// The lhs is flat, `[rows, k]`, in the order of the groups: each group's rows are the run
    /// its end table gives. Rows past a group's end read zero.
    Runs,
    /// The lhs is a buffer of source rows `[sources, k]` in any order, and a table
    /// `[batches, max_rows]` names the source row each row of each group reads, as
    /// [`RowGroups`](crate::kernels::RowGroups) states.
    Gathered,
}

/// How a table places one operand that reads it: how an entry places it, and what it reads of
/// the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TablePlacement {
    /// A flat operand whose group rows, along `rows`, run end to end, each group ending where the
    /// table's ends say.
    RowRuns { rows: Dimension },
    /// One slab per entry of the table, each entry picking a slab along the stack's dimension.
    SlabPerEntry,
    /// Entries that are run ends along `K`.
    RunsOfK,
    /// A pool of one-row pages over the groups, which are the product's one batch dimension, their
    /// rows along `rows`: each entry the page its row reads.
    RowPages { rows: Dimension },
}

/// Which tensor of a product's table an operand reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TableBuffer {
    /// The entries, one per batch, keyed by the batches.
    Entries,
    /// The ends of the row groups, one per batch, keyed by the batches.
    Ends,
    /// The source row of each row of each group, keyed by the group and the row.
    SourceRows,
}

impl TablePlacement {
    /// The dimension a pool of pages labels its pages by, the product's one batch dimension.
    pub fn page_group() -> Dimension {
        batch_dimension(0)
    }

    /// How an entry places the operand.
    pub fn indexing(&self) -> Indexing {
        match *self {
            Self::RowRuns { rows } => Indexing::Run(rows),
            Self::SlabPerEntry => Indexing::Coordinate(EXPERT),
            Self::RunsOfK => Indexing::Run(K),
            Self::RowPages { .. } => Indexing::Coordinate(Self::page_group()),
        }
    }

    /// What the operand reads of the table.
    pub fn buffer(&self) -> TableBuffer {
        match self {
            Self::RowRuns { .. } => TableBuffer::Ends,
            Self::SlabPerEntry | Self::RunsOfK => TableBuffer::Entries,
            Self::RowPages { .. } => TableBuffer::SourceRows,
        }
    }

    /// The dimensions the axes of the buffer it reads are keyed by, `batches` being the table's
    /// own.
    pub fn keys(&self, batches: Vec<Dimension>) -> Vec<Dimension> {
        match *self {
            Self::RowPages { rows } => vec![Self::page_group(), rows],
            _ => batches,
        }
    }
}

impl SlabRows {
    /// How the table places the lhs, whose rows lie along `rows`: not at all for rows each batch
    /// holds itself.
    fn lhs_placement(self, rows: Dimension) -> Option<TablePlacement> {
        match self {
            Self::PerBatch => None,
            Self::Grouped {
                lhs: GroupedLhs::Runs,
            } => Some(TablePlacement::RowRuns { rows }),
            Self::Grouped {
                lhs: GroupedLhs::Gathered,
            } => Some(TablePlacement::RowPages { rows }),
        }
    }

    /// How the table places the output, whose rows lie along `rows`: not at all for rows each
    /// batch holds itself.
    fn out_placement(self, rows: Dimension) -> Option<TablePlacement> {
        match self {
            Self::PerBatch => None,
            Self::Grouped { .. } => Some(TablePlacement::RowRuns { rows }),
        }
    }
}

impl MatmulIndex {
    /// The dimension the index adds to the product's space, with its extent: the stack's slabs,
    /// which an entry picks one of.
    pub fn dimension(self) -> Option<(Dimension, usize)> {
        match self {
            Self::Slab { slabs, .. } => Some((EXPERT, slabs)),
            Self::RunOfK => None,
        }
    }

    /// How the lhs finds each group's rows, none where the rows are not grouped.
    pub fn grouped_lhs(self) -> Option<GroupedLhs> {
        match self {
            Self::Slab {
                rows: SlabRows::Grouped { lhs },
                ..
            } => Some(lhs),
            _ => None,
        }
    }

    /// How the table places each operand that reads it, none for one that does not. `rows` is the
    /// dimension the product's rows lie along.
    pub fn placements(self, rows: Dimension) -> MatmulOperands<Option<TablePlacement>> {
        match self {
            Self::Slab {
                rows: slab_rows, ..
            } => MatmulOperands {
                lhs: slab_rows.lhs_placement(rows),
                rhs: Some(TablePlacement::SlabPerEntry),
                out: slab_rows.out_placement(rows),
            },
            Self::RunOfK => MatmulOperands {
                lhs: Some(TablePlacement::RunsOfK),
                rhs: Some(TablePlacement::RunsOfK),
                out: None,
            },
        }
    }
}

impl MatmulRoutineProblem {
    /// Where the outer scales of `input` are multiplied in under a microkernel that prefers
    /// `preferred`.
    ///
    /// # Guarantees
    ///
    /// [`OuterScale::Kept`] where they are [`OuterScaleSpread::PerSlabRow`]; otherwise `preferred`
    /// read in the decoded element ([`OuterScale::read_in`]).
    pub fn outer_scale(&self, input: MatmulOperand, preferred: OuterScale) -> OuterScale {
        match self.inputs.get(input).outer_spread {
            OuterScaleSpread::PerSlabRow => OuterScale::Kept,
            _ => preferred.read_in(self.decoded_element()),
        }
    }

    /// Whether an input's outer scales are [`OuterScaleSpread::PerSlabRow`].
    pub fn has_slab_row_scales(&self) -> bool {
        MatmulOperand::INPUTS
            .into_iter()
            .any(|input| self.inputs.get(input).outer_spread == OuterScaleSpread::PerSlabRow)
    }

    /// Checks the element its packed inputs are decoded in holds every outer scale
    /// [`outer_scale`](Self::outer_scale) keeps in the values: what a routine reading a packed
    /// stack declines first.
    ///
    /// # Errors
    ///
    /// [`MATMUL_SLAB_ROW_SCALES_IN_8_BITS`].
    pub fn check_outer_scales(&self) -> Result<(), Decline> {
        let kept = OuterScale::Kept.read_in(self.decoded_element()) == OuterScale::Kept;
        match self.has_slab_row_scales() && !kept {
            true => Err(MATMUL_SLAB_ROW_SCALES_IN_8_BITS),
            false => Ok(()),
        }
    }

    /// Checks every operand is float: what a routine whose kernel reads no packed operand
    /// declines first.
    ///
    /// # Errors
    ///
    /// [`MATMUL_PACKED_UNREAD`], for a packed operand.
    pub fn check_plain(&self) -> Result<(), Decline> {
        match self.packings() == MatmulOperands::all(None) {
            true => Ok(()),
            false => Err(MATMUL_PACKED_UNREAD),
        }
    }

    /// This problem with its packed inputs read as `planned` states: the problem a microkernel
    /// that re-read them plans and is bound on
    /// ([`MatmulStatement::planned_space`](cubek_microkernel::matmul::MatmulStatement::planned_space)).
    /// Itself where `planned` is `None` or reads every input as it is.
    pub fn read_as(&self, planned: Option<MatmulBlocks>) -> Cow<'_, Self> {
        let Some(planned) = planned else {
            return Cow::Borrowed(self);
        };
        let inputs = self
            .inputs
            .map(|operand, input| match planned.packings.get(operand) {
                Some(packing) => StoredInput {
                    operand: packing.operand,
                    ..input
                },
                None => input,
            });
        match inputs == self.inputs {
            true => Cow::Borrowed(self),
            false => Cow::Owned(Self {
                inputs,
                ..self.clone()
            }),
        }
    }

    /// Checks that the weight holds a single column role (not paired roles along `S`).
    ///
    /// # Errors
    ///
    /// [`MATMUL_ROLES_UNSUPPORTED`] for multi-role weights.
    pub fn check_single_role(&self) -> Result<(), Decline> {
        match self.roles {
            ColumnRoles::Single => Ok(()),
            ColumnRoles::Pairs => Err(MATMUL_ROLES_UNSUPPORTED),
        }
    }

    /// Checks no input reads a table: what a routine whose kernel walks no indexed input
    /// declines first.
    ///
    /// # Errors
    ///
    /// [`MATMUL_INDEX_UNREAD`], for a product with a table.
    pub fn check_unindexed(&self) -> Result<(), Decline> {
        match self.index {
            None => Ok(()),
            Some(_) => Err(MATMUL_INDEX_UNREAD),
        }
    }

    /// Resolves how each packed input's block scales are bound in non-TMA launches for a
    /// microkernel preferring `preferred` and filling stages by TMA where `by_tma`.
    ///
    /// When `preferred` is [`BlockScales::Fields`] (decoded-in-registers staging), every operand
    /// binds as [`BlockScales::Fields`]. When `preferred` is [`BlockScales::Words`] (block-scaled
    /// MMA staging): under TMA, non-TMA fallback bindings use [`BlockScales::Fields`] while TMA
    /// descriptors land tiled scales directly; off TMA, single-row tiled scales (`RowByRow`) bind
    /// as [`BlockScales::Fields`], row-major scales bind as [`BlockScales::Words`], and multi-row
    /// tiled scales (`BlockByBlock`) decline with [`MATMUL_SCALE_WORDS_IN_TILES`].
    ///
    /// # Errors
    ///
    /// [`MATMUL_SCALE_WORDS_IN_TILES`] when `preferred == BlockScales::Words`, `!by_tma`, and a
    /// packed input keeps multi-row scales in tiles.
    pub fn block_scales_for(
        &self,
        preferred: BlockScales,
        by_tma: bool,
    ) -> Result<MatmulOperands<BlockScales>, Decline> {
        Ok(MatmulOperands {
            lhs: self.operand_block_scales(MatmulOperand::Lhs, M, preferred, by_tma)?,
            rhs: self.operand_block_scales(MatmulOperand::Rhs, N, preferred, by_tma)?,
            out: BlockScales::Fields,
        })
    }

    /// The product of `lhs` and `rhs` written into `out`.
    ///
    /// # Assumptions
    ///
    /// - `lhs`, `rhs`, and `out` share a logical rank of at least two, with `out`'s leading
    ///   extents holding the broadcast batch dimensions of `lhs` and `rhs`.
    ///
    /// # Guarantees
    ///
    /// - Sets `destination` to [`MatmulDestination::Buffer`], `start_bytes` to each operand's
    ///   buffer offset, and `inputs` to plain inputs at each operand's element type.
    ///
    /// # Panics
    ///
    /// Panics if `lhs`, `rhs`, or `out` has logical rank `< 2` or fewer dimensions than `lhs`
    /// (violating the rank assumption).
    pub fn new(lhs: &PlainTensor, rhs: &PlainTensor, out: &PlainTensor) -> Self {
        Self::with_output(
            lhs,
            rhs,
            OutputLayout {
                shape: &out.binding().shape,
                strides: &out.binding().strides,
                element: out.elem(),
                start_bytes: out.start_bytes(),
                destination: MatmulDestination::Buffer,
            },
        )
    }

    /// This problem over a weight whose columns hold `roles`: `n` one role's columns.
    ///
    /// # Assumptions
    ///
    /// The roles divide `n` ([`ColumnRoles::role_width`]); a caller stating roles checks it first.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn in_roles(self, roles: ColumnRoles) -> Self {
        let n = roles
            .role_width(self.n)
            .expect("the weight's roles should divide its columns");
        Self { n, roles, ..self }
    }

    /// The product of `lhs` and `rhs` handed to a sink counted over `layout` in `lhs`'s element.
    ///
    /// # Assumptions
    ///
    /// - `lhs`, `rhs`, and `layout` share a logical rank of at least two, with `layout`'s leading
    ///   extents holding the broadcast batch dimensions of `lhs` and `rhs`.
    ///
    /// # Guarantees
    ///
    /// - Sets `destination` to [`MatmulDestination::Sink`], `elements.out` and `inputs.out` to
    ///   `lhs`'s element, and `start_bytes.out` to `0`.
    ///
    /// # Panics
    ///
    /// Panics if `lhs`, `rhs`, or `layout` has rank `< 2` or fewer dimensions than `lhs`
    /// (violating the rank assumption).
    pub fn sink(lhs: &PlainTensor, rhs: &PlainTensor, layout: &Geometry) -> Self {
        Self::sink_written_in(lhs, rhs, layout, lhs.elem())
    }

    /// The product of `lhs` and `rhs` handed to a sink counted over `layout` and written in
    /// `element`.
    ///
    /// # Assumptions
    ///
    /// - `lhs`, `rhs`, and `layout` share a logical rank of at least two, with `layout`'s leading
    ///   extents holding the broadcast batch dimensions of `lhs` and `rhs`.
    ///
    /// # Guarantees
    ///
    /// - Sets `destination` to [`MatmulDestination::Sink`], `elements.out` and `inputs.out` to
    ///   `element`, and `start_bytes.out` to `0`.
    ///
    /// # Panics
    ///
    /// Panics if `lhs`, `rhs`, or `layout` has rank `< 2` or fewer dimensions than `lhs`
    /// (violating the rank assumption).
    pub fn sink_written_in(
        lhs: &PlainTensor,
        rhs: &PlainTensor,
        layout: &Geometry,
        element: ElemType,
    ) -> Self {
        Self::with_output(
            lhs,
            rhs,
            OutputLayout {
                shape: layout.shape(),
                strides: layout.strides(),
                element,
                start_bytes: 0,
                destination: MatmulDestination::Sink,
            },
        )
    }

    /// One unbatched product of dense operands of `element` throughout, every one in rows: the
    /// problem a key of these extents describes. [`laid`](Self::laid) lays an input another way.
    pub fn dense(m: usize, n: usize, k: usize, element: ElemType) -> Self {
        let rows = MatmulOperands {
            lhs: ElemAlignment::dense_rows(k),
            rhs: ElemAlignment::dense_rows(n),
            out: ElemAlignment::dense_rows(n),
        };
        Self {
            batches: Vec::new(),
            stated_rows: m,
            n,
            k,
            elements: MatmulOperands::all(element),
            batches_held: MatmulOperands::all(1),
            elem_alignments: rows,
            // A key describes operands a launch allocates or views whole.
            start_bytes: MatmulOperands::all(0),
            layouts: MatmulOperands::all(MatmulLayout::Row),
            buffer_alignments: rows,
            stored_tiles: MatmulOperands::all(None),
            // A launch the table times allocates its output.
            destination: MatmulDestination::Buffer,
            inputs: MatmulOperands::all(StoredInput::plain(element)),
            index: None,
            roles: ColumnRoles::Single,
            reading: MatmulReading::AsStored,
            workspace: None,
        }
    }

    /// This dense problem with `input` laid as `layout`, its alignments those of a dense buffer
    /// so laid.
    pub fn laid(mut self, input: MatmulOperand, layout: MatmulLayout) -> Self {
        let shape = input.dims().map(|dim| match dim {
            MatmulDim::M => self.stated_rows,
            MatmulDim::N => self.n,
            MatmulDim::K => self.k,
        });
        let (alignment, buffer_alignment) = match layout.dense_strides(shape) {
            Some(strides) => (
                ElemAlignment::new(&shape, &strides),
                layout.buffer_alignment(&shape, &strides),
            ),
            None => (ElemAlignment::ONE, ElemAlignment::ONE),
        };
        self.layouts = self.layouts.with(input, layout);
        self.elem_alignments = self.elem_alignments.with(input, alignment);
        self.buffer_alignments = self.buffer_alignments.with(input, buffer_alignment);
        self
    }

    /// `rows` rows of `element` against one slab of `slabs`, a stack viewed `[slabs, k, n]` one
    /// slab a batch: what one slab of a grouped or routed product states. The rows and the output
    /// are dense rows a launch allocates; the slab is read where the view starts, aligned as a slab
    /// of the stack is so a line never reads across two, and in tiles to the tile it is stored in.
    ///
    /// # Assumptions
    ///
    /// - `slabs` has logical rank `3` (`[slabs, k, n]`).
    ///
    /// # Guarantees
    ///
    /// - Preserves `slabs`'s element type, layout, alignments, and `start_bytes` on `rhs` while
    ///   modelling `lhs` and `out` as dense row-major buffers in `element`.
    ///
    /// # Panics
    ///
    /// Panics if `slabs` does not have logical rank `3` (violating the rank assumption).
    pub fn slab(rows: usize, element: ElemType, slabs: &PlainTensor) -> Self {
        let rhs_layout = MatmulLayout::new(&slabs.meta(), MatmulOperand::Rhs);
        let [_, k, n] = <[usize; 3]>::try_from(slabs.shape().to_vec())
            .expect("a stack viewed as its slabs is [slabs, k, n]");
        let dense = Self::dense(rows, n, k, element).laid(MatmulOperand::Rhs, rhs_layout);
        Self {
            elements: MatmulOperands {
                rhs: slabs.elem(),
                ..dense.elements
            },
            inputs: MatmulOperands {
                rhs: StoredInput::plain(slabs.elem()),
                ..dense.inputs
            },
            elem_alignments: MatmulOperands {
                rhs: slabs.elem_alignment(),
                ..dense.elem_alignments
            },
            start_bytes: MatmulOperands {
                rhs: slabs.start_bytes(),
                ..dense.start_bytes
            },
            buffer_alignments: MatmulOperands {
                rhs: slabs.buffer_alignment(rhs_layout),
                ..dense.buffer_alignments
            },
            ..dense
        }
    }

    /// How each input is packed, where its values are codes: `None` for an input of elements.
    pub fn packings(&self) -> MatmulOperands<Option<Packing>> {
        self.inputs.map(|_, input| input.packing())
    }

    /// The element a packed operand's words unpack into, so nothing rounds before the sum.
    pub const PACKED: ElemType = ElemType::Float(cubecl::ir::FloatKind::F32);

    /// `m` rows by `n` columns, `k` deep, each operand of `element` or packed as `packings` says,
    /// a packed one read at [`PACKED`](Self::PACKED): one unbatched product, its rows every row
    /// of the lhs, its leading dims merged, since each of them reads the same rhs. Its
    /// operands are whole and dense, as a key describes them; the packed routines read none of
    /// a packed operand's buffer facts. Each packed operand is one matrix, its outer scales
    /// spread as its packing states ([`StoredInput::packed`]): no stack.
    pub fn packed(
        m: usize,
        n: usize,
        k: usize,
        element: ElemType,
        packings: MatmulOperands<Option<Packing>>,
    ) -> Self {
        let dense = MatmulOperands {
            lhs: ElemAlignment::dense_rows(k),
            rhs: ElemAlignment::dense_rows(n),
            out: ElemAlignment::dense_rows(n),
        };
        let alignments = dense.map(|operand, alignment| match packings.get(operand) {
            Some(_) => ElemAlignment::ONE,
            None => alignment,
        });
        Self {
            batches: Vec::new(),
            stated_rows: m,
            n,
            k,
            elements: packings.map(|_, packing| match packing {
                Some(_) => Self::PACKED,
                None => element,
            }),
            batches_held: MatmulOperands::all(1),
            elem_alignments: alignments,
            start_bytes: MatmulOperands::all(0),
            layouts: packings.map(|operand, packing| match packing {
                Some(packing) => MatmulLayout::of_packing(&packing, operand),
                None => MatmulLayout::Row,
            }),
            buffer_alignments: alignments,
            stored_tiles: MatmulOperands::all(None),
            destination: MatmulDestination::Buffer,
            inputs: packings.map(|_, packing| match packing {
                Some(packing) => StoredInput::packed(packing, element),
                None => StoredInput::plain(element),
            }),
            index: None,
            roles: ColumnRoles::Single,
            reading: MatmulReading::AsStored,
            workspace: None,
        }
    }

    /// `m` rows of an NVFP4 lhs against `n` of an NVFP4 rhs, `k` deep: the
    /// [`dense`](Self::dense) problem, its operands stored in `e2m1` and its output in `out`.
    pub fn nvfp4(m: usize, n: usize, k: usize, out: ElemType) -> Self {
        let e2m1 = ElemType::Float(cubecl::ir::FloatKind::E2M1);
        Self {
            elements: MatmulOperands {
                lhs: e2m1,
                rhs: e2m1,
                out,
            },
            ..Self::dense(m, n, k, out).laid(MatmulOperand::Rhs, MatmulLayout::Col)
        }
    }

    /// `self` with caller-owned scratch `workspace` capacity attached.
    pub fn with_workspace(mut self, workspace: MatmulWorkspaceCapacity) -> Self {
        self.workspace = Some(workspace);
        self
    }

    /// `self` with caller-explicit lossy input rounding `reading`.
    pub fn with_reading(mut self, reading: MatmulReading) -> Self {
        self.reading = reading;
        self
    }

    /// `operand`'s alignment bound in `order`: over its buffer's order, or as the product names
    /// it. Which order a launch binds it in is its microkernel's choice
    /// ([`MatmulStatement::orders`](cubek_microkernel::matmul::MatmulStatement::orders)).
    pub fn alignment(&self, operand: MatmulOperand, order: BindingOrder) -> ElemAlignment {
        match order {
            BindingOrder::InBufferOrder => self.buffer_alignments.get(operand),
            BindingOrder::Stated => self.elem_alignments.get(operand),
        }
    }

    /// What each operand asks of a read of it, bound in the order `orders` says: to lie inside a
    /// run its layout aligns; a view starting partway into its buffer, to line up with where it
    /// starts; and an operand a table places along its innermost dimension, to bring one value,
    /// which an entry places.
    pub fn require_reads(
        &self,
        orders: MatmulOperands<BindingOrder>,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        for operand in MatmulOperand::ALL {
            vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: self.alignment(operand, orders.get(operand)),
            });
            vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: ElemAlignment::at_start(
                    self.start_bytes.get(operand),
                    self.elements.get(operand).size(),
                ),
            });
            let innermost = MatmulDimensions::MNK.of(orders.innermost(operand));
            let indexed_along_a_line = self
                .placements()
                .get_ref(operand)
                .as_ref()
                .is_some_and(|placement| placement.indexing().dimension() == innermost);
            if indexed_along_a_line {
                vectorization.require(VectorRequirement::Elementwise { operand });
            }
        }
    }

    /// Where each operand's buffer starts and how it is aligned over the order `orders` binds it
    /// in ([`alignment`](Self::alignment)).
    pub fn buffers(&self, orders: MatmulOperands<BindingOrder>) -> MatmulBuffers {
        MatmulBuffers {
            alignments: orders.map(|operand, order| self.alignment(operand, order)),
            start_bytes: self.start_bytes,
            stored_tiles: self.stored_tiles,
        }
    }

    /// Whether `operand`, bound in `order`, may be rows one element wide, more than one of them:
    /// a `[k, 1]` rhs, or its `[m, 1]` output. Each row steps to the next by the one element it
    /// holds, a stride no tensor map takes, while its alignment, which a dim of one element leaves
    /// out, reads as the column it is.
    ///
    /// Read as stated, those are its columns. Read in its buffer's order, a col operand's two
    /// dims swap only where its strides say the second is the coarser, which a dense `[k, 1]`
    /// buffer, both strides one, does not: so either extent of one counts there.
    pub fn rows_one_element_wide(&self, operand: MatmulOperand, order: BindingOrder) -> bool {
        let [rows, columns] = match operand {
            MatmulOperand::Lhs => [self.stated_rows, self.k],
            MatmulOperand::Rhs => [self.k, self.n],
            MatmulOperand::Out => [self.stated_rows, self.n],
        };
        let one_wide = |rows: usize, columns: usize| columns == 1 && rows > 1;
        match (order, self.layouts.get(operand)) {
            (BindingOrder::InBufferOrder, MatmulLayout::Col) => {
                one_wide(rows, columns) || one_wide(columns, rows)
            }
            _ => one_wide(rows, columns),
        }
    }

    /// The element type used to accumulate the product.
    ///
    /// # Guarantees
    ///
    /// Integer and `f64` products accumulate in their input type. Other floating-point
    /// products accumulate in `f32`. The output type does not affect accumulation.
    pub fn sum(&self) -> ElemType {
        match self.elements.lhs {
            elem @ (ElemType::Int(_) | ElemType::Float(FloatKind::F64)) => elem,
            _ => ElemType::Float(FloatKind::F32),
        }
    }

    /// This problem of flat rows restated as `batches` of `max_rows` rows, each a group of rows of
    /// the output and, for [`GroupedLhs::Runs`], of the lhs ([`SlabRows::Grouped`]).
    pub fn batched_by_groups(self, max_rows: NonZeroUsize, batches: Vec<usize>) -> Self {
        let held = batches.iter().product();
        Self {
            batches,
            stated_rows: max_rows.get(),
            batches_held: MatmulOperands {
                lhs: held,
                rhs: 1,
                out: held,
            },
            ..self
        }
    }

    /// The dimensions the product is stated over: matmul's own, or those inside a packed input's
    /// blocks.
    pub fn dimensions(&self) -> MatmulDimensions {
        match self.packings() == MatmulOperands::all(None) {
            true => MatmulDimensions::MNK,
            false => MatmulDimensions::INSIDE_BLOCKS,
        }
    }

    /// The dimension the rows lie along where a table ends groups of them
    /// ([`SlabRows::Grouped`]), which no level cuts.
    pub fn grouped_rows(&self) -> Option<Dimension> {
        self.index
            .and_then(MatmulIndex::grouped_lhs)
            .map(|_| self.dimensions().m)
    }

    /// How the table places each operand, none for one that reads no table.
    pub fn placements(&self) -> MatmulOperands<Option<TablePlacement>> {
        match self.index {
            Some(index) => index.placements(self.dimensions().m),
            None => MatmulOperands {
                lhs: None,
                rhs: None,
                out: None,
            },
        }
    }

    /// Every batch dimension, one per leading dim: what an operand's leading dims bind to.
    pub fn batch_dimensions(&self) -> Vec<Dimension> {
        Self::batch_dimensions_of(self.batches.len())
    }

    /// The dimensions `dims` batch dims are labelled with, outermost first: past `M`, `N` and `K`.
    pub fn batch_dimensions_of(dims: usize) -> Vec<Dimension> {
        (0..dims).map(batch_dimension).collect()
    }

    /// Distinct bytes each operand holds across the launch, counting broadcast operands once and
    /// packed operands as their words and block scales.
    pub fn operand_bytes(&self) -> MatmulOperands<u64> {
        let values = MatmulOperands {
            lhs: self.stated_rows.saturating_mul(self.k),
            rhs: self.k.saturating_mul(self.n),
            out: self.stated_rows.saturating_mul(self.n),
        };
        values.map(|operand, values| {
            let held = self.inputs.get(operand).bytes(values);
            self.batches_held.get(operand).saturating_mul(held) as u64
        })
    }
}

#[cfg(test)]
impl MatmulRoutineProblem {
    /// This problem against a float lhs of `element`.
    pub(crate) fn with_lhs_in(self, element: ElemType) -> Self {
        Self {
            elements: MatmulOperands {
                lhs: element,
                ..self.elements
            },
            inputs: MatmulOperands {
                lhs: StoredInput::plain(element),
                ..self.inputs
            },
            ..self
        }
    }

    /// One `f16` token routed to 3 of 4 slabs of an NVFP4 stack `2048 × 2048` under one outer
    /// scale a row, spread as `spread` says.
    pub(crate) fn routed_over_row_scaled_stack(spread: OuterScaleSpread) -> Self {
        use cubecl::quant::scheme::{BlockScale, BlockSize, ScaleDtype};
        use cubek_std::layout::stored::Operand;
        use cubek_std::layout::tile_order::nvfp4_row_scheme;
        let base = nvfp4_row_scheme();
        let scheme = base.with_levels([
            base.levels[0].expect("block scales"),
            BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32),
        ]);
        let packing = Packing {
            operand: Operand::of_scheme(&scheme, K, [N, K]).expect("words along k"),
            scheme,
        };
        let (rows, columns, depth) = (1, 2048, 2048);
        let problem = Self::packed(
            rows,
            columns,
            depth,
            ElemType::Float(FloatKind::F16),
            MatmulOperands {
                rhs: Some(packing),
                ..MatmulOperands::all(None)
            },
        );
        let rhs = StoredInput {
            outer_spread: spread,
            ..problem.inputs.rhs
        };
        Self {
            batches: vec![1, 3],
            batches_held: MatmulOperands {
                lhs: 1,
                rhs: 1,
                out: 3,
            },
            inputs: MatmulOperands {
                rhs,
                ..problem.inputs
            },
            index: Some(MatmulIndex::Slab {
                slabs: 4,
                rows: SlabRows::PerBatch,
            }),
            ..problem
        }
    }
}

impl MatmulRoutineProblem {
    /// The product of `lhs` and `rhs` whose cubes drain whole Regions of `element` into shared
    /// memory for a destination writing its own output of `shape`, with no intermediate float
    /// buffer.
    ///
    /// # Assumptions
    ///
    /// - `lhs` and `rhs` share a logical rank of at least two, with broadcast-compatible leading
    ///   batch dimensions.
    ///
    /// # Guarantees
    ///
    /// - Returns a problem over the broadcast batch dimensions and `shape`, with contiguous output
    ///   strides and `start_bytes.out == 0`.
    ///
    /// # Panics
    ///
    /// Panics if `lhs` or `rhs` has logical rank `< 2` or differing ranks (violating the rank
    /// assumption).
    pub(crate) fn region_unbound(
        lhs: &PlainTensor,
        rhs: &PlainTensor,
        shape: [usize; 2],
        element: ElemType,
    ) -> Self {
        let rank = lhs.shape().num_dims();
        assert!(
            rank >= 2 && rhs.shape().num_dims() == rank,
            "region_unbound requires matching operand ranks >= 2"
        );
        let mut out_shape = Vec::with_capacity(rank);
        for (&l, &r) in lhs.shape().as_slice()[..rank - 2]
            .iter()
            .zip(&rhs.shape().as_slice()[..rank - 2])
        {
            out_shape.push(l.max(r));
        }
        out_shape.extend_from_slice(&shape);
        let mut strides = vec![1usize; rank];
        for axis in (0..rank.saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1] * out_shape[axis + 1];
        }
        Self::with_output(
            lhs,
            rhs,
            OutputLayout {
                shape: &out_shape,
                strides: &strides,
                element,
                start_bytes: 0,
                destination: MatmulDestination::Buffer,
            },
        )
    }

    /// The element its packed inputs are decoded in: the float input's, the output's where both
    /// are packed.
    fn decoded_element(&self) -> ElemType {
        [MatmulOperand::Lhs, MatmulOperand::Rhs]
            .into_iter()
            .find(|&input| self.inputs.get(input).packing().is_none())
            .map_or(self.elements.out, |input| self.elements.get(input))
    }

    fn with_output(lhs: &PlainTensor, rhs: &PlainTensor, out: OutputLayout<'_>) -> Self {
        let (lhs_shape, rhs_shape) = (lhs.shape(), rhs.shape());
        let rank = lhs_shape.num_dims();
        let held = |shape: &[usize]| shape[..rank - 2].iter().product();
        let start = |tensor: &PlainTensor| tensor.start_bytes();
        let layouts = MatmulOperands {
            lhs: MatmulLayout::new(&lhs.meta(), MatmulOperand::Lhs),
            rhs: MatmulLayout::new(&rhs.meta(), MatmulOperand::Rhs),
            out: MatmulLayout::new(&Metadata::new(out.shape, out.strides), MatmulOperand::Out),
        };
        Self {
            batches: out.shape[..rank - 2].to_vec(),
            stated_rows: lhs_shape[rank - 2],
            n: rhs_shape[rank - 1],
            k: lhs_shape[rank - 1],
            elements: MatmulOperands {
                lhs: lhs.elem(),
                rhs: rhs.elem(),
                out: out.element,
            },
            batches_held: MatmulOperands {
                lhs: held(lhs_shape.as_slice()),
                rhs: held(rhs_shape.as_slice()),
                out: held(out.shape),
            },
            elem_alignments: MatmulOperands {
                lhs: lhs.elem_alignment(),
                rhs: rhs.elem_alignment(),
                out: ElemAlignment::new(out.shape, out.strides),
            },
            start_bytes: MatmulOperands {
                lhs: start(lhs),
                rhs: start(rhs),
                out: out.start_bytes,
            },
            layouts,
            buffer_alignments: MatmulOperands {
                lhs: lhs.buffer_alignment(layouts.lhs),
                rhs: rhs.buffer_alignment(layouts.rhs),
                out: layouts.out.buffer_alignment(out.shape, out.strides),
            },
            stored_tiles: MatmulOperands::all(None),
            destination: out.destination,
            inputs: MatmulOperands {
                lhs: StoredInput::plain(lhs.elem()),
                rhs: StoredInput::plain(rhs.elem()),
                out: StoredInput::plain(out.element),
            },
            index: None,
            roles: ColumnRoles::Single,
            reading: MatmulReading::AsStored,
            workspace: None,
        }
    }

    fn operand_block_scales(
        &self,
        which: MatmulOperand,
        across: Dimension,
        preferred: BlockScales,
        by_tma: bool,
    ) -> Result<BlockScales, Decline> {
        let operand = self.inputs.get(which).operand;
        let tiled = operand.tile_order().is_some_and(TileOrder::scales_in_tiles);
        match (preferred, by_tma, tiled, operand.scale_read(across) > 1) {
            (BlockScales::Fields, _, _, _) => Ok(BlockScales::Fields),
            (BlockScales::Words, true, _, _) => Ok(BlockScales::Fields),
            (BlockScales::Words, false, true, true) => Err(MATMUL_SCALE_WORDS_IN_TILES),
            (BlockScales::Words, false, true, false) => Ok(BlockScales::Fields),
            (BlockScales::Words, false, false, _) => Ok(BlockScales::Words),
        }
    }
}

const MAX_BATCH_DIMS: usize = 16;

impl MatmulRoutineProblem {
    /// Records this problem's contraction graph and full physical bindings onto `recorder` without
    /// heap allocation, optionally overriding the output operand's [`Placement`] (used by
    /// region-handoff launches).
    pub(crate) fn describe_with_out_placement(
        &self,
        recorder: &mut CompositionRecorder,
        out_placement_override: Option<Placement>,
    ) {
        let batch_len = self.batches.len();
        if batch_len > MAX_BATCH_DIMS {
            recorder.decline(Decline::Unserved {
                why: "matmul supports at most 16 batch dimensions",
            });
            return;
        }
        let mut batch_dims = [M; MAX_BATCH_DIMS];
        for (index, &extent) in self.batches.iter().enumerate() {
            let dim = batch_dimension(index);
            batch_dims[index] = dim;
            recorder.dim(dim, extent);
        }
        let all_batches = &batch_dims[..batch_len];

        recorder.dims(&[(M, self.stated_rows), (N, self.n), (K, self.k)]);
        if self.roles == ColumnRoles::Pairs {
            recorder.dim(S, 2);
        }
        if let Some(MatmulIndex::Slab { slabs, .. }) = self.index {
            recorder.dim(EXPERT, slabs);
        }

        let mut lhs_batches = [M; MAX_BATCH_DIMS];
        let lhs_batch_len =
            select_batch_dims(&self.batches, self.batches_held.lhs, &mut lhs_batches);
        let mut lhs_dims = [M; MAX_BATCH_DIMS + 2];
        lhs_dims[..lhs_batch_len].copy_from_slice(&lhs_batches[..lhs_batch_len]);
        lhs_dims[lhs_batch_len] = M;
        lhs_dims[lhs_batch_len + 1] = K;
        let lhs = recorder.input(&lhs_dims[..lhs_batch_len + 2]);

        let mut rhs_batches = [M; MAX_BATCH_DIMS];
        let rhs_batch_len =
            select_batch_dims(&self.batches, self.batches_held.rhs, &mut rhs_batches);
        let mut rhs_dims = [M; MAX_BATCH_DIMS + 4];
        let mut rhs_len = rhs_batch_len;
        rhs_dims[..rhs_len].copy_from_slice(&rhs_batches[..rhs_len]);
        if matches!(self.index, Some(MatmulIndex::Slab { .. })) {
            rhs_dims[rhs_len] = EXPERT;
            rhs_len += 1;
        }
        if self.roles == ColumnRoles::Pairs {
            rhs_dims[rhs_len] = S;
            rhs_len += 1;
        }
        rhs_dims[rhs_len] = K;
        rhs_dims[rhs_len + 1] = N;
        rhs_len += 2;
        let rhs = recorder.input(&rhs_dims[..rhs_len]);
        recorder.set_roles(rhs, self.roles);

        let grouped_ends = match self.index {
            Some(MatmulIndex::Slab { rows, .. }) => {
                let entries = recorder.input(all_batches);
                recorder.set_projection(
                    rhs,
                    ProjectionKind::Slabbed {
                        table_input: entries,
                        slab_dim: EXPERT,
                    },
                );
                match rows {
                    SlabRows::PerBatch => None,
                    SlabRows::Grouped {
                        lhs: GroupedLhs::Runs,
                    } => {
                        let ends = recorder.input(all_batches);
                        recorder.set_projection(
                            lhs,
                            ProjectionKind::RunDelimited {
                                ends_input: ends,
                                run_dim: M,
                            },
                        );
                        Some(ends)
                    }
                    SlabRows::Grouped {
                        lhs: GroupedLhs::Gathered,
                    } => {
                        let ends = recorder.input(all_batches);
                        let gather_dims = match all_batches.first() {
                            Some(&first) => [first, M],
                            None => [batch_dimension(0), M],
                        };
                        let gather_slice = match all_batches.is_empty() {
                            true => &gather_dims[1..],
                            false => &gather_dims[..],
                        };
                        let source_rows = recorder.input(gather_slice);
                        recorder.set_projection(
                            lhs,
                            ProjectionKind::Indexed {
                                table_input: source_rows,
                            },
                        );
                        Some(ends)
                    }
                }
            }
            Some(MatmulIndex::RunOfK) => {
                let ends = recorder.input(all_batches);
                recorder.set_projection(
                    lhs,
                    ProjectionKind::RunDelimited {
                        ends_input: ends,
                        run_dim: K,
                    },
                );
                recorder.set_projection(
                    rhs,
                    ProjectionKind::RunDelimited {
                        ends_input: ends,
                        run_dim: K,
                    },
                );
                None
            }
            None => None,
        };

        let out = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
        if let Some(ends) = grouped_ends {
            recorder.set_projection(
                out,
                ProjectionKind::RunDelimited {
                    ends_input: ends,
                    run_dim: M,
                },
            );
        }
        recorder.output(out);

        let rounded_tf32 = self.reading == MatmulReading::RoundedTf32;
        recorder.bind(self.operand_binding_spec(lhs, MatmulOperand::Lhs, None, rounded_tf32));
        recorder.bind(self.operand_binding_spec(rhs, MatmulOperand::Rhs, None, rounded_tf32));
        let mut out_spec =
            self.operand_binding_spec(out, MatmulOperand::Out, out_placement_override, false);
        out_spec.accumulator_elem = Some(self.sum());
        recorder.bind(out_spec);
    }

    fn operand_binding_spec(
        &self,
        id: TensorId,
        which: MatmulOperand,
        placement_override: Option<Placement>,
        rounded_tf32: bool,
    ) -> OperandBindingSpec {
        let input = self.inputs.get(which);
        let placement = placement_override.unwrap_or(Placement {
            elem_alignment: self.elem_alignments.get(which),
            start_bytes: self.start_bytes.get(which),
        });
        let stored_tile = self.stored_tiles.get(which).map(|tile| StoredTileSpec {
            tile_row_count: tile.rows as u16,
            tile_col_count: tile.columns as u16,
        });
        match input.packing() {
            Some(packing) => {
                let mut spec =
                    OperandBindingSpec::stored(id, self.decoded_element(), packing.scheme);
                spec.inner_dim = Some(packing.operand.lined());
                spec.placement = placement;
                spec.buffer_alignment = Some(self.buffer_alignments.get(which));
                spec.stored_tile = stored_tile;
                spec.tile_order = packing.operand.tile_order();
                spec.outer_scale_spread = input.outer_spread;
                spec.rounded_tf32 = rounded_tf32;
                spec
            }
            None => {
                let inner_dim = match (which, self.layouts.get(which)) {
                    (MatmulOperand::Lhs, MatmulLayout::Row) => Some(K),
                    (MatmulOperand::Lhs, MatmulLayout::Col) => Some(M),
                    (MatmulOperand::Rhs, MatmulLayout::Row) => Some(N),
                    (MatmulOperand::Rhs, MatmulLayout::Col) => Some(K),
                    (MatmulOperand::Out, MatmulLayout::Row) => Some(N),
                    (MatmulOperand::Out, MatmulLayout::Col) => Some(M),
                    (_, MatmulLayout::Strided) => None,
                };
                let mut spec = OperandBindingSpec::plain(id, self.elements.get(which));
                spec.inner_dim = inner_dim;
                spec.placement = placement;
                spec.buffer_alignment = Some(self.buffer_alignments.get(which));
                spec.stored_tile = stored_tile;
                spec.rounded_tf32 = rounded_tf32;
                spec
            }
        }
    }
}

fn select_batch_dims(
    batches: &[usize],
    held: usize,
    out: &mut [Dimension; MAX_BATCH_DIMS],
) -> usize {
    let total: usize = batches.iter().copied().product();
    if batches.is_empty() || (held == 1 && total != 0) {
        return 0;
    }
    if held == total {
        for (i, slot) in out.iter_mut().take(batches.len()).enumerate() {
            *slot = batch_dimension(i);
        }
        return batches.len();
    }
    let mut remaining = held;
    let mut len = 0usize;
    for (i, &ext) in batches.iter().enumerate() {
        if ext > 1 && remaining.is_multiple_of(ext) {
            out[len] = batch_dimension(i);
            len += 1;
            remaining /= ext;
        }
    }
    len
}

impl Composable for MatmulRoutineProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        self.describe_with_out_placement(recorder, None);
    }
}

/// What a problem reads of its output: the layout over the product's dimensions, the element, where
/// its view starts, and where it goes.
struct OutputLayout<'a> {
    pub shape: &'a [usize],
    pub strides: &'a [usize],
    pub element: ElemType,
    pub start_bytes: u64,
    pub destination: MatmulDestination,
}

impl EstimatedProblem for MatmulRoutineProblem {
    /// Two operations per multiply-add of every batch, and every operand's elements in the batches
    /// it holds, a broadcast one counted once; a packed one as its words and block scales. Over a
    /// weight whose columns hold several roles ([`roles`](Self::roles)), `n` is one role's columns,
    /// so it counts one role's product and one role's output: a caller reading every role counts
    /// the others.
    fn demand(&self) -> Work {
        let batches = self
            .batches
            .iter()
            .copied()
            .fold(1usize, usize::saturating_mul);
        let bytes = self.operand_bytes();
        let compute_ops = 2usize
            .saturating_mul(batches)
            .saturating_mul(self.stated_rows)
            .saturating_mul(self.n)
            .saturating_mul(self.k);
        Work {
            compute_ops,
            bytes: (bytes.lhs as usize)
                .saturating_add(bytes.rhs as usize)
                .saturating_add(bytes.out as usize),
        }
    }
}

/// What a routine whose kernel reads no packed operand declines: a packed one, which the packed
/// routines read.
pub const MATMUL_PACKED_UNREAD: Decline = Decline::Unserved {
    why: "this routine reads float operands; a packed one runs on the packed routines",
};

/// What a launch declines for a packed stack under [`OuterScaleSpread::PerSlabRow`] scales whose
/// values are decoded in an 8-bit element, which holds no product with them.
pub const MATMUL_SLAB_ROW_SCALES_IN_8_BITS: Decline = Decline::Unserved {
    why: "a packed stack's outer scales of each slab's rows are multiplied into its values as \
          they are read, which an 8-bit element holds no product with",
};

/// What a routine whose planes cut the rows declines: grouped rows, which no level cuts.
pub const MATMUL_GROUPED_ROWS_UNREAD: Decline = Decline::Unserved {
    why: "this routine's planes cut the rows, which a table ending row groups places whole",
};

/// What a launch declines whatever the device: a cube's box holding other rows than a row group,
pub use cubek_compose::{
    MATMUL_ATOMIC_U32_UNSUPPORTED, MATMUL_BOX_OTHER_THAN_ROW_GROUP, MATMUL_GROUPED_ROWS_SWIZZLED,
    MATMUL_INDEX_UNREAD, MATMUL_INDEX_UNREAD_BY_TMA, MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA,
    MATMUL_PACKED_WALK_PAST_K, MATMUL_ROLES_UNSUPPORTED, MATMUL_ROW_SCALES_IN_A_RING,
    MATMUL_SCALE_WORDS_IN_TILES, MATMUL_STORAGE_TILE_OVERHANGS, MATMUL_TILE_LANDS_NO_TMA_BOX,
    MATMUL_WORKSPACE_REQUIRED, MATMUL_WORKSPACE_TOO_SMALL, MATMUL_ZERO_EXTENT_UNSUPPORTED,
    PLANE_SHUFFLE_PERSISTENT_BATCHED,
};

/// What a launch declines whatever the device: grouped rows over an lhs stored in tiles, which a
/// row group is not placed over.
pub const MATMUL_GROUPED_ROWS_OVER_TILED_LHS: Decline = Decline::Unserved {
    why: "grouped rows are read in rows, which an lhs stored in tiles is not",
};

/// What a launch declines whatever the device: gathered rows over an lhs whose rows are not
/// contiguous, which a row read through a table is.
pub const MATMUL_GATHERED_LHS_ROWS_NOT_CONTIGUOUS: Decline = Decline::Unserved {
    why: "gathered rows are read a whole row at a time, which needs an lhs whose rows are contiguous",
};

/// What a launch declines whatever the device: gathered rows whose table is not one source row per
/// row of each group.
pub const MATMUL_SOURCE_ROWS_NOT_ONE_PER_GROUP_ROW: Decline = Decline::Unserved {
    why: "the table of source rows holds one `u32` per row of each group, `[groups, max_rows]`",
};

/// What a launch declines whatever the device: grouped rows written anywhere but a buffer.
pub const MATMUL_GROUPED_ROWS_BUFFER_ONLY: Decline = Decline::Unserved {
    why: "grouped rows are written into a buffer, which masks their end; a sink or an accumulating destination cannot",
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{MatmulBatching, MatmulKey, OperandKey};
    use cubecl::ir::FloatKind;
    use cubecl::zspace::metadata::Metadata;
    use cubek_std::layout::stored::Operand;
    use cubek_std::matmul_dimensions::{K, N};

    /// Four rows of `lhs` against an NVFP4 rhs whose outer scales vary as `outer` says.
    fn against_packed(lhs: ElemType, outer: OuterScaleSpread) -> MatmulRoutineProblem {
        let scheme = cubek_std::layout::tile_order::nvfp4_row_scheme();
        let packing = Packing {
            operand: Operand::of_scheme(&scheme, K, [N, K]).expect("words along k"),
            scheme,
        };
        let f32 = ElemType::Float(FloatKind::F32);
        let (rows, columns, depth) = (4, 16, 64);
        let problem = MatmulRoutineProblem::packed(
            rows,
            columns,
            depth,
            f32,
            MatmulOperands {
                lhs: None,
                rhs: Some(packing),
                out: None,
            },
        );
        let rhs = StoredInput {
            outer_spread: outer,
            ..problem.inputs.rhs
        };
        MatmulRoutineProblem {
            inputs: MatmulOperands {
                rhs,
                ..problem.inputs
            },
            ..problem
        }
        .with_lhs_in(lhs)
    }

    #[test]
    fn scales_per_slab_row_go_into_the_values_whatever_the_microkernel_prefers() {
        let problem = against_packed(
            ElemType::Float(FloatKind::F32),
            OuterScaleSpread::PerSlabRow,
        );
        let picked = problem.outer_scale(MatmulOperand::Rhs, OuterScale::Factored);
        assert_eq!(picked, OuterScale::Kept);
    }

    #[test]
    fn scales_per_slab_row_decoded_in_8_bits_decline() {
        let problem = against_packed(
            ElemType::Float(FloatKind::E4M3),
            OuterScaleSpread::PerSlabRow,
        );
        assert_eq!(
            problem.check_outer_scales(),
            Err(MATMUL_SLAB_ROW_SCALES_IN_8_BITS)
        );
    }

    #[test]
    fn scales_per_row_decoded_in_8_bits_are_admitted() {
        let problem = against_packed(ElemType::Float(FloatKind::E4M3), OuterScaleSpread::PerRow);
        assert_eq!(problem.check_outer_scales(), Ok(()));
    }

    #[test]
    fn scales_per_row_follow_the_microkernel() {
        let problem = against_packed(ElemType::Float(FloatKind::F32), OuterScaleSpread::PerRow);
        let picked = problem.outer_scale(MatmulOperand::Rhs, OuterScale::Factored);
        assert_eq!(picked, OuterScale::Factored);
    }

    /// The problem a key describes states the layout and alignments of the tensors that key was
    /// made from.
    #[test]
    fn a_key_states_the_layout_of_its_tensors() {
        let (m, k, n) = (128, 64, 48);
        let key = |rhs| {
            MatmulKey::dense(
                ElemType::Float(FloatKind::F16),
                m,
                n,
                k,
                1,
                OperandKey::float(Some(K), MatmulBatching::Batched),
                OperandKey::float(rhs, MatmulBatching::Shared),
            )
        };
        let cases: [(Option<Dimension>, [usize; 2]); 3] =
            [(Some(K), [1, k]), (Some(N), [n, 1]), (None, [2, 2 * k])];
        for (dimension, strides) in cases {
            let problem = key(dimension).to_float_problem();
            assert_eq!(
                problem.layouts.rhs,
                MatmulLayout::new(&Metadata::new([k, n], strides), MatmulOperand::Rhs),
                "{dimension:?}"
            );
            assert_eq!(
                problem.elem_alignments.rhs,
                ElemAlignment::new(&[k, n], &strides),
                "{dimension:?}"
            );
        }
    }

    /// A shared rhs is held once, however many batches read it; a batched one, by every batch.
    /// Only the rhs's count moves.
    #[test]
    fn a_shared_rhs_is_held_once() {
        let key = |batching| {
            MatmulKey::dense(
                ElemType::Float(FloatKind::F16),
                16,
                48,
                64,
                4,
                OperandKey::float(Some(K), MatmulBatching::Batched),
                OperandKey::float(Some(N), batching),
            )
        };
        let shared = key(MatmulBatching::Shared).to_float_problem();
        let batched = key(MatmulBatching::Batched).to_float_problem();
        assert_eq!(shared.batches_held.rhs, 1);
        assert_eq!(batched.batches_held.rhs, 4);
        assert_eq!(
            MatmulRoutineProblem {
                batches_held: batched.batches_held,
                ..shared
            },
            batched
        );
    }

    /// A col rhs's buffer steps along `K`, so its alignment in the buffer's order is not the one
    /// the product names; a row rhs's buffer steps as the product names it, so the two agree.
    #[test]
    fn the_rhs_aligns_in_the_order_it_is_bound() {
        let f16 = ElemType::Float(FloatKind::F16);
        let rhs = MatmulOperand::Rhs;
        let col =
            MatmulRoutineProblem::dense(4, 48, 64, f16).laid(MatmulOperand::Rhs, MatmulLayout::Col);
        assert_eq!(
            col.alignment(rhs, BindingOrder::InBufferOrder),
            col.buffer_alignments.rhs
        );
        assert_ne!(
            col.alignment(rhs, BindingOrder::InBufferOrder),
            col.alignment(rhs, BindingOrder::Stated)
        );
        let row = MatmulRoutineProblem::dense(4, 48, 64, f16);
        assert_eq!(
            row.alignment(rhs, BindingOrder::InBufferOrder),
            row.alignment(rhs, BindingOrder::Stated)
        );
    }

    /// Where the lines lie is read off the strides, so an rhs with no single
    /// lined dimension has no problem at all — it is not a col rhs and not a row
    /// rhs, and there is no third tiling to sort it into.
    ///
    /// Neither stride one: an rhs narrowed along both dims, which no line walks.
    /// Both stride one at full extents: the two dims alias, and the addressability
    /// check refuses what the contiguity read alone could not. And a stride below
    /// the row it steps over is a narrowed or aliasing view this binding cannot
    /// describe.
    #[test]
    fn an_rhs_with_no_single_lined_dimension_has_no_problem() {
        for strides in [[2, 8192], [1, 1], [1, 4092]] {
            assert!(
                MatmulLayout::lines([K, N], [4096, 4096], strides).is_none(),
                "{strides:?}"
            );
        }
        assert_eq!(
            MatmulLayout::lines([K, N], [4096, 4096], [1, 4096 + 4]),
            Some((K, 4096 + 4)),
            "padding is served: the launch binds the real stride"
        );
        assert_eq!(
            MatmulLayout::lines([K, N], [4096, 4096], [4096, 1]),
            Some((N, 4096))
        );
    }

    #[test]
    fn sink_written_in_sets_output_element_and_sink_destination() {
        use cubecl::std::tensor::TensorHandle;
        use cubek_test_utils::client;

        let client = client();
        let f32 = ElemType::Float(FloatKind::F32);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let lhs = PlainTensor::from_handle(TensorHandle::zeros(&client, vec![4, 8], f32));
        let rhs = PlainTensor::from_handle(TensorHandle::zeros(&client, vec![8, 16], f32));
        let layout = Geometry::row_major(&[4, 16]);

        let problem = MatmulRoutineProblem::sink_written_in(&lhs, &rhs, &layout, bf16);

        assert_eq!(problem.elements.out, bf16);
        assert_eq!(problem.inputs.out, StoredInput::plain(bf16));
        assert_eq!(problem.destination, MatmulDestination::Sink);
        assert_eq!(problem.start_bytes.out, 0);
    }
}
