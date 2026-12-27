//! Core representation and pure queries for [`StoredTensor`].

use super::{bind, ingest, tma, view};
use crate::kernels::OperandKind;
use crate::kernels::tensor::PlainTensor;
use crate::kernels::tensor::scaled;
use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::{TensorBinding, TensorMapSwizzle};
use cubecl::quant::scheme::{BlockScale, QuantScheme};
use cubecl::server::BufferBinding;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Launcher, Space, TileTensorLaunch};
use cubecl::zspace::SmallVec;
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::{MatmulBlocks, MatmulOperand, MatmulStoredTile};
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::{BlockScales, Operand, OuterScale, OuterScaleSpread, Packing};
use cubek_std::layout::tile_order::{TileOrder, TileWords};
use cubek_std::matmul_dimensions::K;
use cubek_std::storage::{StoragePartitioning, StoredValues};

/// The element a packed matrix's words and scales are bound in: whole `u32` words.
pub const WORD: ElemType = ElemType::UInt(UIntKind::U32);

/// What [`StoredTensor::of_quantized`] declines: a scheme with no block scales along the dimension
/// its words run along, or with a coarser level of more than one scale.
pub const SCALES_NOT_ALONG_WORDS: Decline = Decline::Unserved {
    why: "the packed routines read block scales along the dimension the words run along, under \
          at most one scale for the whole tensor",
};

/// What [`StoredTensor::of_quantized`] declines: a batch of matrices, or values stored other than
/// in contiguous rows.
pub const PACKED_NOT_ONE_MATRIX_IN_ROWS: Decline = Decline::Unserved {
    why: "the packed routines read one quantized matrix in row-major rows",
};

/// What reading a packed tensor as a stack of slabs declines: slabs that split one read of its
/// words, one block of its scales or one word of block scales; and for words stored in tiles,
/// slabs along anything but its rows, or that split a strip of its tiles.
pub const PACKED_STACK_UNREAD: Decline = Decline::Unserved {
    why: "a packed stack is read slab by slab, each slab whole reads, whole scale blocks and \
          whole words of block scales, and in tiles whole strips of its rows",
};

/// What reading a packed tensor as a batch of matrices, or a window of its rows, declines: words
/// stored in tiles, outer scales a batch cannot share (any but the whole tensor's) or any under a
/// window, a read already stacked or windowed, rows a batch does not divide, or rows past the
/// matrix's.
pub const PACKED_BATCH_UNREAD: Decline = Decline::Unserved {
    why: "a packed batch or window is read from words in rows, a batch with no outer scale but \
          the whole tensor's and a window with none, once, over rows the matrix holds",
};

/// What a read of a packed tensor declines: values stored in tiles it reads no whole load of.
pub const STORED_TILES_UNREAD: Decline = Decline::Unserved {
    why: "a packed read takes values stored in tiles shaped [n, k / block, block] from a \
          whole word, a load one run along k and one along n",
};

/// How a kernel reads a [`StoredTensor`]: the one question every reader of one asks, answered by
/// its scheme and where its values lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "a read is asked of an operand and answered by value, never held"
)]
pub enum StoredRead {
    /// Its values as they are, under no scale.
    Float,
    /// 8-bit floats read as they are, under one level of scales constant along the contraction:
    /// one scale for each position of this dimension, or one for the whole matrix. A product sums
    /// the values as stored, and the scales come out of the sum.
    ScalesAlong(Option<Dimension>),
    /// Packed words under their scales, read as this operand states.
    Blocks(Operand),
}

impl StoredRead {
    /// Whether a product sums the values as they are stored: floats, and 8-bit floats whose scales
    /// come out of the sum. Not packed words, which a product decodes first.
    pub fn sums_values(&self) -> bool {
        !matches!(self, Self::Blocks(_))
    }
}

/// Where a packed matrix's words lie in tile order, and what one load of the device reading them
/// takes: what, with its scheme and the dimension its words run along, says how it is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoredTiles {
    /// The order its words and scales are laid in.
    pub order: TileOrder,
    /// The dimension the matrix lies across, the one other than `K`.
    pub across: Dimension,
    /// The words one load of the device takes.
    pub words: usize,
}

/// A run of a packed matrix's rows read where they lie: the matrix's extent along its rows is the
/// run's, its words and scales bound over every row `stored` holds, and the dimension its rows
/// split into shifted by `at`, a dynamic offset, so one compiled launch reads every run of its
/// length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowWindow {
    pub at: usize,
    pub stored: usize,
}

/// The matrices a packed tensor holds past its first, bound as a leading dim of its words and
/// scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedStack {
    /// `slabs` matrices end to end along one of its dimensions, `along`: bound as a leading
    /// [`EXPERT`](cubek_std::matmul_dimensions::EXPERT) dim a table's entry picks one of.
    Slabs { slabs: usize, along: Dimension },
    /// `batches` matrices end to end along its rows, each `pitch` rows of its words and scales
    /// past the one before, bound as a leading dim over `dimension`.
    Batch {
        batches: usize,
        pitch: usize,
        dimension: Dimension,
    },
}

/// 8-bit floats under one level of scales constant along the contraction.
#[derive(Debug, Clone)]
pub struct ScaledMatrix {
    pub values: PlainTensor,
    pub scheme: QuantScheme,
    pub scales: PlainTensor,
    pub matrix: [(Dimension, usize); 2],
    pub scaled_along: Option<Dimension>,
}

/// Packed words under block scales and an optional outer per-tensor/per-row scale.
#[derive(Debug, Clone)]
pub struct PackedMatrix {
    pub words: PlainTensor,
    pub scheme: QuantScheme,
    pub block_scales: PlainTensor,
    pub outer_scales: Option<PlainTensor>,
    pub matrix: [(Dimension, usize); 2],
    pub lined: Dimension,
    pub tiles: Option<StoredTiles>,
    pub stack: Option<PackedStack>,
    pub window: Option<RowWindow>,
}

/// Explicit internal representation of a [`StoredTensor`], enforcing per-variant invariants at
/// compile time instead of coupled `Option` fields.
#[derive(Debug, Clone)]
pub enum StoredRepr {
    Float(PlainTensor),
    Scaled(Box<ScaledMatrix>),
    Packed(Box<PackedMatrix>),
}

/// An operand as a kernel reads it: floats under no scale ([`plain`](Self::plain)), 8-bit floats
/// under contraction-constant scales, or packed words under block scales and optional outer scale.
/// How a kernel reads it is answered by [`read`](Self::read).
#[derive(Debug, Clone)]
pub struct StoredTensor {
    pub(super) repr: StoredRepr,
}

impl StoredTensor {
    /// A packed matrix over `dimensions`, each with its extent, its words running along `lined`
    /// under `scheme`.
    ///
    /// # Assumptions
    ///
    /// - `outer_scales` is given where `scheme` has two levels, and only there.
    /// - `scheme` reads words along `lined` over `dimensions` ([`Operand::of_scheme`]), and, in
    ///   `tiles`, in their order ([`Operand::in_tile_order`]).
    ///
    /// # Panics
    ///
    /// Outer scales given for a one-level scheme, or none for a two-level one.
    pub fn new(
        words: PlainTensor,
        block_scales: PlainTensor,
        outer_scales: Option<PlainTensor>,
        scheme: QuantScheme,
        lined: Dimension,
        tiles: Option<StoredTiles>,
        dimensions: [(Dimension, usize); 2],
    ) -> Self {
        ingest::new_packed(
            words,
            block_scales,
            outer_scales,
            scheme,
            lined,
            tiles,
            dimensions,
        )
    }

    /// A plain unscaled operand: `values` as they are, carrying no quantization scheme.
    pub fn plain(values: PlainTensor) -> Self {
        ingest::new_plain(values)
    }

    /// A quantized matrix over `dimensions`, in the order its shape states them, as a framework
    /// stores one: 8-bit floats under contraction-constant scales, or packed words in rows or tile
    /// order.
    ///
    /// # Errors
    ///
    /// [`crate::kernels::tensor::SCALES_WITHIN_CONTRACTION`], [`SCALES_NOT_ALONG_WORDS`],
    /// [`PACKED_NOT_ONE_MATRIX_IN_ROWS`], and [`STORED_TILES_UNREAD`].
    pub fn of_quantized(
        client: &Client,
        hw: &Hardware,
        values: TensorBinding,
        scheme: QuantScheme,
        block_scales: PlainTensor,
        outer_scales: Option<PlainTensor>,
        dimensions: [Dimension; 2],
    ) -> Result<Self, Decline> {
        ingest::of_quantized(
            client,
            hw,
            values,
            scheme,
            block_scales,
            outer_scales,
            dimensions,
        )
    }

    /// Where its outer scales vary: its packing's, one a row of a stack whose slabs each hold
    /// rows of their own being per slab.
    pub(crate) fn outer_spread(&self) -> OuterScaleSpread {
        match self.packing().map(|packing| packing.outer_spread()) {
            Some(OuterScaleSpread::PerRow) if self.slabs_hold_rows() => {
                OuterScaleSpread::PerSlabRow
            }
            outer => outer.unwrap_or(OuterScaleSpread::Absent),
        }
    }

    /// Whether it is a stack whose slabs lie along its rows, each slab holding rows of its own.
    fn slabs_hold_rows(&self) -> bool {
        match &self.repr {
            StoredRepr::Packed(packed) => {
                matches!(packed.stack, Some(PackedStack::Slabs { along, .. }) if along != packed.lined)
            }
            StoredRepr::Float(_) | StoredRepr::Scaled(_) => false,
        }
    }

    /// Where the words of a matrix `sized` so, read as `operand` in rows, lie in the tile order
    /// `matrix` states ([`TileOrder::of_operand`]), and what one load of `hw` takes of them.
    ///
    /// # Errors
    ///
    /// [`STORED_TILES_UNREAD`].
    pub fn read_in_tiles(
        hw: &Hardware,
        sized: [(Dimension, usize); 2],
        operand: Operand,
        matrix: &Metadata,
    ) -> Result<StoredTiles, Decline> {
        ingest::read_in_tiles(hw, sized, operand, matrix)
    }

    /// This matrix read as `slabs` matrices laid end to end along `along`, each its extent there
    /// divided by `slabs`.
    ///
    /// # Errors
    ///
    /// [`PACKED_STACK_UNREAD`].
    pub fn stacked(self, slabs: usize, along: Dimension) -> Result<Self, Decline> {
        view::stacked(self, slabs, along)
    }

    /// This matrix read as `batches` matrices laid end to end along its rows, each its rows divided
    /// by `batches`.
    ///
    /// # Errors
    ///
    /// [`PACKED_BATCH_UNREAD`].
    pub fn batched(self, batches: usize, dimension: Dimension) -> Result<Self, Decline> {
        view::batched(self, batches, dimension)
    }

    /// This matrix's rows `at..at + count` read where they lie, of the dimension its words do not
    /// run along.
    ///
    /// # Errors
    ///
    /// [`PACKED_BATCH_UNREAD`].
    pub fn window(self, at: usize, count: usize) -> Result<Self, Decline> {
        view::window(self, at, count)
    }

    /// This matrix with its dimension `from` named `to`: the same bytes, read by a kernel that
    /// names the matrix's dimensions otherwise.
    pub fn renamed(self, from: Dimension, to: Dimension) -> Self {
        view::renamed(self, from, to)
    }

    /// The dims [`restated`](Self::restated) states dense rows of `rows` by `columns`, each with
    /// its extent, `step` apart, in: one for each dimension of the block-split space, `(dimension,
    /// extent, stride)`, coarsest first.
    pub fn restated_dims(
        &self,
        rows: (Dimension, usize),
        columns: (Dimension, usize),
        step: usize,
    ) -> Vec<(Dimension, usize, usize)> {
        view::restated_dims(self, rows, columns, step)
    }

    /// `tensor`, dense rows of `rows` by `columns`, restated over the dimensions each is in the
    /// block-split space.
    pub fn restated(
        &self,
        tensor: &PlainTensor,
        rows: (Dimension, usize),
        columns: (Dimension, usize),
    ) -> (PlainTensor, Vec<Dimension>) {
        view::restated(self, tensor, rows, columns)
    }

    /// The matrix as one tile under `launcher`, its words `width` values wide: the words under
    /// their block scales, read as `scales` says, under the per-tensor scale where the scheme has
    /// one, multiplied in as `outer` says.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared, on block
    /// scales read as words that lie in tiles or under a window of rows, or on a non-4B-aligned
    /// scale row pitch.
    pub fn bind(
        &self,
        launcher: &Launcher,
        operand: Operand,
        width: usize,
        scales: BlockScales,
        outer: OuterScale,
    ) -> Result<TileTensorLaunch, Decline> {
        bind::bind(self, launcher, operand, width, scales, outer)
    }

    /// `values`, its values bound as a tile, under its scales: one operand the kernel factors them
    /// out of.
    ///
    /// # Assumptions
    ///
    /// - `values` hold the rows and columns `blocks` states, a row a page along `page` where they
    ///   are a pool.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses the scales as the routine prepared them.
    pub fn bind_scales_along(
        &self,
        launcher: &Launcher,
        blocks: &MatmulBlocks,
        page: Option<Dimension>,
        values: TileTensorLaunch,
    ) -> Result<TileTensorLaunch, Decline> {
        bind::bind_scales_along(self, launcher, blocks, page, values)
    }

    /// `values`, a producer's rows of 8-bit floats bound over
    /// [`MI`](cubek_std::matmul_dimensions::MI) and the row span, under this matrix's one scale a
    /// row, which the producer writes.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses to gather the scales.
    pub fn bind_scales_of_rows(
        &self,
        launcher: &Launcher,
        values: TileTensorLaunch,
    ) -> Result<TileTensorLaunch, Decline> {
        bind::bind_scales_of_rows(self, launcher, values)
    }

    /// The matrix as one tile under `launcher`, its words moved by the TMA engine through a
    /// descriptor over rows or row-by-row tiles.
    ///
    /// # Errors
    ///
    /// As [`bind`](Self::bind), plus [`Decline::Broken`] on mismatched roles, paired roles without
    /// tiled block scales, block-by-block tiles, stacks, dynamic row windows, or stages that do
    /// not align with tile or swizzle spans.
    #[expect(
        clippy::too_many_arguments,
        reason = "a descriptor's stage is its rows, its depth and its swizzle, beside the reads"
    )]
    pub fn bind_by_tma(
        &self,
        launcher: &Launcher,
        operand: Operand,
        width: usize,
        (stage_rows, roles): (usize, ColumnRoles),
        stage_k: usize,
        swizzle: TensorMapSwizzle,
        scales: BlockScales,
    ) -> Result<TileTensorLaunch, Decline> {
        tma::bind_by_tma(
            self,
            launcher,
            operand,
            width,
            (stage_rows, roles),
            stage_k,
            swizzle,
            scales,
        )
    }

    /// The matrices it holds where it is read as a batch ([`batched`](Self::batched)).
    pub fn batches(&self) -> Option<usize> {
        match &self.repr {
            StoredRepr::Packed(packed) => match packed.stack {
                Some(PackedStack::Batch { batches, .. }) => Some(batches),
                Some(PackedStack::Slabs { .. }) | None => None,
            },
            StoredRepr::Float(_) | StoredRepr::Scaled(_) => None,
        }
    }

    /// The slabs it holds where it is read as a stack ([`stacked`](Self::stacked)).
    pub fn slabs(&self) -> Option<usize> {
        match &self.repr {
            StoredRepr::Packed(packed) => match packed.stack {
                Some(PackedStack::Slabs { slabs, .. }) => Some(slabs),
                Some(PackedStack::Batch { .. }) | None => None,
            },
            StoredRepr::Float(_) | StoredRepr::Scaled(_) => None,
        }
    }

    /// The tensor holding its values: floats, 8-bit floats a byte each, or packed words.
    pub fn values(&self) -> &PlainTensor {
        match &self.repr {
            StoredRepr::Float(values) => values,
            StoredRepr::Scaled(scaled) => &scaled.values,
            StoredRepr::Packed(packed) => &packed.words,
        }
    }

    /// The tensor holding its values, taken out of it.
    pub fn into_values(self) -> PlainTensor {
        match self.repr {
            StoredRepr::Float(values) => values,
            StoredRepr::Scaled(scaled) => scaled.values,
            StoredRepr::Packed(packed) => packed.words,
        }
    }

    /// The tensors holding its scales, one for each level of its scheme, the innermost first.
    pub fn scales(&self) -> impl Iterator<Item = &PlainTensor> {
        let (first, second) = match &self.repr {
            StoredRepr::Float(_) => (None, None),
            StoredRepr::Scaled(scaled) => (Some(&scaled.scales), None),
            StoredRepr::Packed(packed) => {
                (Some(&packed.block_scales), packed.outer_scales.as_ref())
            }
        };
        first.into_iter().chain(second)
    }

    /// How its quantized values are stored, or `None` for plain unscaled operands.
    pub fn scheme(&self) -> Option<QuantScheme> {
        match &self.repr {
            StoredRepr::Float(_) => None,
            StoredRepr::Scaled(scaled) => Some(scaled.scheme),
            StoredRepr::Packed(packed) => Some(packed.scheme),
        }
    }

    /// How a kernel reads it: as floats, as 8-bit floats under scales constant along the
    /// contraction, or as packed words read as an operand states.
    pub fn read(&self) -> StoredRead {
        match &self.repr {
            StoredRepr::Float(_) => StoredRead::Float,
            StoredRepr::Scaled(scaled) => StoredRead::ScalesAlong(scaled.scaled_along),
            StoredRepr::Packed(_) => StoredRead::Blocks(self.operand()),
        }
    }

    /// What one read of its packed words brings and what one of its scales covers, over its
    /// dimensions.
    ///
    /// # Assumptions
    ///
    /// Its values are packed words ([`StoredRead::Blocks`]).
    ///
    /// # Panics
    ///
    /// Where its values are not packed words, against its Assumption.
    pub fn operand(&self) -> Operand {
        let packed = packed_ref(self);
        let rows = Operand::of_scheme(&packed.scheme, packed.lined, self.dimensions())
            .expect("a packed tensor's scheme should read its words along `lined`, as it assumes");
        match packed.tiles {
            Some(tiles) => rows
                .in_tile_order(tiles.order, tiles.across, tiles.words)
                .expect(
                    "a packed tensor's words should be read in their tile order, as it assumes",
                ),
            None => rows,
        }
    }

    /// How it is packed when read as `operand` states.
    ///
    /// # Panics
    ///
    /// On a plain float operand carrying no quantization scheme.
    pub fn read_as(&self, operand: Operand) -> Packing {
        Packing {
            operand,
            scheme: self
                .scheme()
                .expect("a packed operand carries a quantization scheme"),
        }
    }

    /// How its words are packed: their reads and scales, and its scheme. `None` where its values
    /// are not packed words.
    pub fn packing(&self) -> Option<Packing> {
        match self.read() {
            StoredRead::Blocks(operand) => Some(self.read_as(operand)),
            StoredRead::Float | StoredRead::ScalesAlong(_) => None,
        }
    }

    /// What the operand is, as a key tells operands apart: float, or quantized under its scheme.
    pub fn kind(&self) -> OperandKind {
        match self.scheme() {
            None => OperandKind::Float,
            Some(scheme) => OperandKind::Quantized(scheme),
        }
    }

    /// What `dimension` measures, of the two `dimensions` it states last.
    ///
    /// # Panics
    ///
    /// On a dimension not among them.
    pub fn extent(&self, dimensions: [Dimension; 2], dimension: Dimension) -> usize {
        match &self.repr {
            StoredRepr::Float(values) => {
                let shape = values.shape();
                let position = dimensions
                    .iter()
                    .position(|&own| own == dimension)
                    .unwrap_or_else(|| panic!("{dimension:?} is not one of {dimensions:?}"));
                shape[shape.len() - 2 + position]
            }
            StoredRepr::Scaled(scaled) => {
                let shape = scaled.values.shape();
                let position = dimensions
                    .iter()
                    .position(|&own| own == dimension)
                    .unwrap_or_else(|| panic!("{dimension:?} is not one of {dimensions:?}"));
                shape[shape.len() - 2 + position]
            }
            StoredRepr::Packed(_) => self.matrix_extent(dimension),
        }
    }

    /// Every buffer it binds, in the order its binding holds them: its values, then its scales,
    /// the innermost level first.
    pub fn buffers(&self) -> impl Iterator<Item = &BufferBinding> + '_ {
        self.tensors().map(|tensor| &tensor.binding().handle)
    }

    /// The bytes it occupies: the union of the regions its [`buffers`](Self::buffers) name,
    /// allocation by allocation.
    pub fn bytes(&self) -> usize {
        union_bytes(
            self.tensors()
                .map(|tensor| tensor.binding().handle.claim_key()),
        ) as usize
    }

    /// How each of [`buffers`](Self::buffers) lies, in its order.
    pub fn layouts(&self) -> impl Iterator<Item = Metadata> + '_ {
        self.tensors().map(PlainTensor::meta)
    }

    /// Logical element type of this operand as stated in a [`MatmulRoutineProblem`](crate::kernels::MatmulRoutineProblem) and
    /// [`MatmulKey`](crate::kernels::MatmulKey): the stored value element for float and 8-bit
    /// scaled operands, or [`MatmulRoutineProblem::PACKED`](crate::kernels::MatmulRoutineProblem::PACKED)
    /// for packed word operands.
    pub fn logical_elem(&self) -> ElemType {
        match self.read().sums_values() {
            true => self.values().elem(),
            false => crate::kernels::MatmulRoutineProblem::PACKED,
        }
    }

    /// Logical metadata in `expected` matrix order (`[M, K]` for LHS, `[K, N]` for RHS), suitable
    /// for keying via [`MatmulKey::from_metadata`](crate::kernels::MatmulKey::from_metadata).
    ///
    /// Plain float, 8-bit scaled, and storage-tiled packed tensors already carry logical metadata
    /// on their values tensor (with single-slab extents restored when stacked in slabs). Untiled
    /// packed tensors unpack their word shape and row stride by `scheme.num_quants()` along
    /// `lined` and reorder into `expected`.
    pub fn logical_meta(&self, expected: [Dimension; 2]) -> Metadata {
        match &self.repr {
            StoredRepr::Float(plain) => plain.meta(),
            StoredRepr::Scaled(scaled) => scaled.values.meta(),
            StoredRepr::Packed(packed) => {
                if let Some(tiles) = packed.tiles {
                    let mut meta = packed.words.meta();
                    if let Some(PackedStack::Slabs { slabs, along }) = packed.stack
                        && slabs > 1
                        && let Some(pos) = expected.iter().position(|&d| d == along)
                    {
                        let dims = meta.tiling.physical_dims(2);
                        let coarse = dims[pos][0];
                        let total = meta.shape[coarse];
                        let _ = tiles;
                        meta.shape[coarse] = total / slabs;
                    }
                    return meta;
                }
                let [d0, d1] = expected;
                let ext0 = self.matrix_extent(d0);
                let ext1 = self.matrix_extent(d1);
                let num_quants = packed.scheme.num_quants();
                let words_binding = packed.words.binding();
                let row_words = match words_binding.shape[0] <= 1 {
                    true => words_binding.shape[1],
                    false => words_binding.strides[0],
                };
                let row_stride = row_words * num_quants;
                let (s0, s1) = match packed.lined == d1 {
                    true => (row_stride, 1),
                    false => (1, row_stride),
                };
                match packed.stack {
                    Some(PackedStack::Batch { batches, pitch, .. }) => {
                        Metadata::new([batches, ext0, ext1], [pitch * row_stride, s0, s1])
                    }
                    _ => Metadata::new([ext0, ext1], [s0, s1]),
                }
            }
        }
    }

    /// The matrix's two dimensions, in the order its caller stated them.
    ///
    /// # Panics
    ///
    /// On float values, which state no matrix of their own.
    pub fn dimensions(&self) -> [Dimension; 2] {
        matrix_of(self).map(|(dimension, _)| dimension)
    }

    /// The tile its words are stored in, which a descriptor lands a stage of whole tiles of row
    /// by row. None in rows, and none for tiles laid block by block.
    pub fn stored_tile(&self) -> Option<MatmulStoredTile> {
        let StoredRepr::Packed(packed) = &self.repr else {
            return None;
        };
        let order = packed.tiles?.order;
        let (columns, rows) = order.tile();
        (order.words() == TileWords::RowByRow).then_some(MatmulStoredTile { rows, columns })
    }

    /// What `dimension` of the matrix measures.
    ///
    /// # Panics
    ///
    /// On a dimension the matrix does not have, and on float values.
    pub fn matrix_extent(&self, dimension: Dimension) -> usize {
        matrix_of(self)
            .iter()
            .find(|&&(own, _)| own == dimension)
            .map(|&(_, extent)| extent)
            .unwrap_or_else(|| {
                panic!("{dimension:?} is not one of the quantized matrix's dimensions")
            })
    }

    /// Whether a matrix over `dimensions` stored as `scheme` says is read as 8-bit floats under
    /// scales constant along the contraction ([`StoredRead::ScalesAlong`]).
    pub fn reads_scales_along(scheme: &QuantScheme, dimensions: [Dimension; 2]) -> bool {
        scaled::reads(scheme, dimensions)
    }

    /// The 8-bit float a matrix over `dimensions` stored as `scheme` says is read as, where it is
    /// read under scales constant along the contraction.
    pub fn scales_along_element(
        scheme: &QuantScheme,
        dimensions: [Dimension; 2],
    ) -> Option<ElemType> {
        scaled::element(scheme).filter(|_| scaled::reads(scheme, dimensions))
    }

    /// The order a packed matrix's tiles lie in on `hw` ([`TileWords`]).
    pub fn tile_words(hw: &Hardware) -> TileWords {
        crate::tiled::storage::tile_words(hw)
    }

    /// The tile order a writer lays a matrix of `(k, rows)` values packed under `scheme` in on
    /// `hw`, in `tile`.
    pub fn tile_order(
        hw: &Hardware,
        scheme: &QuantScheme,
        tile: (usize, usize),
        (k, rows): (usize, usize),
    ) -> Option<TileOrder> {
        crate::tiled::storage::tile_order_on(hw, scheme, tile, (k, rows))
    }

    /// The storage tile shape recommended for matmul input `input` on `hw`.
    pub fn recommended_stored_tile(
        hw: &Hardware,
        input: MatmulOperand,
        values: StoredValues,
        contracted: ElemType,
    ) -> Option<Space> {
        crate::tiled::storage::stored_tile(hw, input, values, contracted)
    }

    /// The storage tile shape recommended for matmul input `input` of `k_extent` contracted values
    /// on `hw`: [`recommended_stored_tile`](Self::recommended_stored_tile) where it divides
    /// `k_extent`, or, for packed codes stored [`TileWords::RowByRow`], the largest power-of-two
    /// halving of its contraction edge that divides `k_extent`, stays whole scale blocks, and
    /// holds a whole number of device `u32` loads within one row.
    ///
    /// # Guarantees
    ///
    /// - Returns `None` whenever [`recommended_stored_tile`](Self::recommended_stored_tile)
    ///   returns `None`.
    /// - Returns [`recommended_stored_tile`](Self::recommended_stored_tile) unchanged for float
    ///   elements, for [`TileWords::BlockByBlock`] devices, whenever its contraction edge already
    ///   divides `k_extent`, or when no valid halving divides `k_extent`.
    /// - When a halved contraction edge is returned, it divides `k_extent`, is a multiple of the
    ///   scheme's contraction scale block size, and holds a whole number of device `u32` loads
    ///   within a single row of the tile.
    pub fn recommended_stored_tile_for_k(
        hw: &Hardware,
        input: MatmulOperand,
        values: StoredValues,
        contracted: ElemType,
        k_extent: usize,
    ) -> Option<Space> {
        stored_tile_for_k(hw, input, values, contracted, k_extent)
    }

    /// How a matrix of `element` is stored on `client`'s device in `tile`.
    pub fn matrix_storage(
        client: &Client,
        element: ElemType,
        [(rows, tile_rows), (columns, tile_columns)]: [(Dimension, usize); 2],
    ) -> StoragePartitioning {
        crate::tiled::storage::matrix_storage(
            client,
            element,
            [(rows, tile_rows), (columns, tile_columns)],
        )
    }
}

impl StoredTensor {
    /// This operand with its values bound as `values`, under the same scales.
    pub(crate) fn with_values(self, values: PlainTensor) -> Self {
        let repr = match self.repr {
            StoredRepr::Float(_) => StoredRepr::Float(values),
            StoredRepr::Scaled(mut scaled) => {
                scaled.values = values;
                StoredRepr::Scaled(scaled)
            }
            StoredRepr::Packed(mut packed) => {
                packed.words = values;
                StoredRepr::Packed(packed)
            }
        };
        Self { repr }
    }

    /// The length a scale groups its rows into, none where no scale groups them.
    pub(crate) fn row_grouping(&self) -> Option<usize> {
        let rows = view::rows_dimension(self);
        self.operand().grouping(rows, self.matrix_extent(rows))
    }
}

impl StoredTensor {
    fn tensors(&self) -> impl Iterator<Item = &PlainTensor> {
        core::iter::once(self.values()).chain(self.scales())
    }
}

pub fn packed_ref(tensor: &StoredTensor) -> &PackedMatrix {
    match &tensor.repr {
        StoredRepr::Packed(packed) => packed,
        StoredRepr::Float(_) | StoredRepr::Scaled(_) => {
            panic!("expected a packed stored tensor")
        }
    }
}

pub fn matrix_of(tensor: &StoredTensor) -> [(Dimension, usize); 2] {
    match &tensor.repr {
        StoredRepr::Float(_) => {
            panic!("a quantized operand should state the matrix it forms")
        }
        StoredRepr::Scaled(scaled) => scaled.matrix,
        StoredRepr::Packed(packed) => packed.matrix,
    }
}

pub fn block_scale_tensor(tensor: &StoredTensor) -> &PlainTensor {
    match &tensor.repr {
        StoredRepr::Float(_) => {
            panic!("a quantized operand should hold its innermost level's scales")
        }
        StoredRepr::Scaled(scaled) => &scaled.scales,
        StoredRepr::Packed(packed) => &packed.block_scales,
    }
}

pub fn block_scales_meta(packed: &PackedMatrix) -> BlockScale {
    packed
        .scheme
        .levels()
        .next()
        .expect("a packed tensor's scheme should state its block scales")
}

/// Bytes the union of `ranges` covers, each `(allocation, start, end)`.
pub fn union_bytes<Allocation: Ord + Copy>(
    ranges: impl IntoIterator<Item = (Allocation, u64, u64)>,
) -> u64 {
    let mut ranges: SmallVec<[(Allocation, u64, u64); 4]> = ranges.into_iter().collect();
    ranges.sort_unstable();
    let mut bytes = 0;
    let mut covered: Option<(Allocation, u64)> = None;
    for (allocation, start, end) in ranges {
        let reached = match covered {
            Some((same, reached)) if same == allocation => reached,
            _ => start,
        };
        bytes += end.saturating_sub(start.max(reached));
        covered = Some((allocation, reached.max(end)));
    }
    bytes
}

/// Halving divisor applied to a `RowByRow` packed tile's contraction edge when the preferred
/// tile does not divide the matrix's contraction extent.
const TILE_K_HALVING_FACTOR: usize = 2;

/// Delegates [`StoredTensor::recommended_stored_tile_for_k`].
fn stored_tile_for_k(
    hw: &Hardware,
    input: MatmulOperand,
    values: StoredValues,
    contracted: ElemType,
    k_extent: usize,
) -> Option<Space> {
    let preferred = StoredTensor::recommended_stored_tile(hw, input, values, contracted)?;
    let StoredValues::Packed(scheme) = values else {
        return Some(preferred);
    };
    Some(fit_packed_tile_to_k(
        hw, input, &scheme, preferred, k_extent,
    ))
}

/// Fits a packed operand's preferred storage tile to contraction extent `k_extent` by halving its
/// `K` edge under [`TileWords::RowByRow`] when the preferred edge does not divide `k_extent`.
fn fit_packed_tile_to_k(
    hw: &Hardware,
    input: MatmulOperand,
    scheme: &QuantScheme,
    preferred: Space,
    k_extent: usize,
) -> Space {
    let preferred_k = preferred.extent(K);
    let fitted_k = (!k_extent.is_multiple_of(preferred_k)
        && StoredTensor::tile_words(hw) == TileWords::RowByRow)
        .then(|| packed_k_block(scheme, input))
        .flatten()
        .and_then(|block| {
            let values_per_load = hw.load_values(WORD) * scheme.num_quants();
            halved_row_by_row_tile_k(preferred_k, k_extent, block, values_per_load)
        });
    match fitted_k {
        Some(tile_k) => tile_with_k(input, &preferred, tile_k),
        None => preferred,
    }
}

/// Scale block extent of `scheme` along `K` when `input` packs down `K`.
fn packed_k_block(scheme: &QuantScheme, input: MatmulOperand) -> Option<usize> {
    Operand::of_scheme(scheme, K, input.dimensions())?.scale(K)
}

/// Largest power-of-two halving of `preferred_k` that divides `k_extent`, stays a multiple of
/// `block`, and is a whole multiple of `values_per_load`; `None` if none fits.
///
/// Assumes `block > 0` and `values_per_load > 0`.
fn halved_row_by_row_tile_k(
    preferred_k: usize,
    k_extent: usize,
    block: usize,
    values_per_load: usize,
) -> Option<usize> {
    let min_k = block.max(values_per_load);
    let mut tile_k = preferred_k;
    while tile_k > 0 && tile_k.is_multiple_of(TILE_K_HALVING_FACTOR) {
        tile_k /= TILE_K_HALVING_FACTOR;
        if tile_k < min_k
            || !tile_k.is_multiple_of(block)
            || !tile_k.is_multiple_of(values_per_load)
        {
            return None;
        }
        if k_extent.is_multiple_of(tile_k) {
            return Some(tile_k);
        }
    }
    None
}

/// Copies `tile` over `input`'s dimensions with its `K` edge replaced by `tile_k`.
fn tile_with_k(input: MatmulOperand, tile: &Space, tile_k: usize) -> Space {
    Space::new(&input.dimensions().map(|dimension| {
        let extent = match dimension == K {
            true => tile_k,
            false => tile.extent(dimension),
        };
        (dimension, extent)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::IntKind;
    use cubek_test_utils::client;

    #[test]
    fn views_of_one_allocation_count_once() {
        assert_eq!(
            union_bytes([(0, 0, 1000), (0, 800, 990), (0, 990, 994)]),
            1000
        );
    }

    #[test]
    fn disjoint_ranges_each_count() {
        assert_eq!(union_bytes([(0, 0, 100), (0, 200, 300), (1, 0, 50)]), 250);
    }

    #[test]
    fn overlapping_ranges_count_their_union() {
        assert_eq!(union_bytes([(0, 50, 150), (0, 0, 100)]), 150);
    }

    #[test]
    fn plain_i32_carries_no_fake_quant_scheme() {
        let tensor = StoredTensor::plain(PlainTensor::zeros(
            &client(),
            &[4, 8],
            [8, 1],
            ElemType::Int(IntKind::I32),
        ));
        assert_eq!(tensor.read(), StoredRead::Float);
        assert_eq!(tensor.scheme(), None);
        assert_eq!(tensor.kind(), OperandKind::Float);
    }

    #[test]
    fn a_plain_tensor_binds_its_region_not_the_buffer_it_lies_in() {
        use cubecl::std::tensor::TensorHandle;
        use cubecl::zspace::Shape;

        let client = client();
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let (rows, columns) = (2, 4);
        let bytes = rows * columns * u32_elem.size();
        let total = 4 * bytes;
        let handle = client
            .empty(total)
            .offset_start(bytes as u64)
            .offset_end((total - 2 * bytes) as u64);
        let plain = PlainTensor::from_handle(TensorHandle::new_contiguous(
            Shape::from(vec![rows, columns]),
            handle,
            u32_elem,
        ));

        assert_eq!(plain.bytes(), bytes);
    }

    #[test]
    fn a_packed_tensor_binds_its_parts_not_the_buffer_they_share() {
        use cubecl::std::tensor::TensorHandle;
        use cubecl::zspace::Shape;
        use cubek_std::layout::tile_order::nvfp4_row_scheme;
        use cubek_std::matmul_dimensions::N;

        let client = client();
        let scheme = nvfp4_row_scheme();
        let (rows, k) = (16, 64);
        let word = ElemType::UInt(UIntKind::U32).size();
        let words = rows * k / scheme.num_quants();
        let scale_words = rows * k / cubek_std::NVFP4_BLOCK / word;
        let total = (words + scale_words + 1) * word;
        let buffer = client.empty(total);
        let part = |from: usize, count: usize, shape: [usize; 2], elem: ElemType| {
            let handle = buffer
                .clone()
                .offset_start(from as u64)
                .offset_end((total - from - count * word) as u64);
            PlainTensor::from_handle(TensorHandle::new_contiguous(
                Shape::from(shape.to_vec()),
                handle,
                elem,
            ))
        };
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let packed = StoredTensor::new(
            part(0, words, [rows, words / rows], u32_elem),
            part(
                words * word,
                scale_words,
                [rows, scale_words / rows],
                u32_elem,
            ),
            Some(part((words + scale_words) * word, 1, [1, 1], u32_elem)),
            scheme,
            K,
            None,
            [(N, rows), (K, k)],
        );

        assert_eq!(packed.bytes(), total);
    }

    #[test]
    fn a_packed_stack_whose_slabs_split_a_scale_block_is_refused() {
        use cubecl::quant::scheme::{BlockScale, QuantStore, QuantValue, ScaleDtype};
        use cubek_std::layout::tile_order::nvfp4_row_scheme;
        use cubek_std::matmul_dimensions::N;

        let client = client();
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let f32_elem = ElemType::Float(cubecl::ir::FloatKind::F32);
        let (rows, k) = (8, 128);

        let q8_scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_levels([BlockScale::per_block([32], ScaleDtype::F32)])
            .with_store(QuantStore::PackedU32(0));
        let q8 = StoredTensor::new(
            PlainTensor::zeros(&client, &[rows, k / 4], [k / 4, 1], u32_elem),
            PlainTensor::zeros(&client, &[rows, k / 32], [k / 32, 1], f32_elem),
            None,
            q8_scheme,
            K,
            None,
            [(N, rows), (K, k)],
        );
        // 32-value blocks: 4 slabs hold whole blocks, 8 hold half of one.
        assert_eq!(q8.clone().stacked(4, K).err(), None);
        assert_eq!(q8.stacked(8, K).err(), Some(PACKED_STACK_UNREAD));

        let nvfp4_scheme = nvfp4_row_scheme();
        let nvfp4 = StoredTensor::new(
            PlainTensor::zeros(&client, &[rows, k / 8], [k / 8, 1], u32_elem),
            PlainTensor::zeros(
                &client,
                &[rows, k / 16],
                [k / 16, 1],
                ElemType::from_scale_dtype(ScaleDtype::UE4M3),
            ),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], f32_elem)),
            nvfp4_scheme,
            K,
            None,
            [(N, rows), (K, k)],
        );
        // NVFP4: four 16-value blocks per word of scales, so 4 slabs split a word.
        assert_eq!(nvfp4.clone().stacked(2, K).err(), None);
        assert_eq!(nvfp4.stacked(4, K).err(), Some(PACKED_STACK_UNREAD));
    }

    /// An NVFP4 matrix in rows under one `f32` outer scale per row.
    fn scaled_by_row() -> StoredTensor {
        use cubecl::ir::FloatKind;
        use cubecl::quant::scheme::{BlockScale, BlockSize, ScaleDtype};
        use cubek_std::layout::tile_order::nvfp4_row_scheme;
        use cubek_std::matmul_dimensions::N;

        let client = client();
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let (rows, depth) = (24, 128);
        let base = nvfp4_row_scheme();
        let scheme = base.with_levels([
            base.levels[0].expect("block scales"),
            BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32),
        ]);
        StoredTensor::new(
            PlainTensor::zeros(&client, &[rows, depth / 8], [depth / 8, 1], u32_elem),
            PlainTensor::zeros(
                &client,
                &[rows, depth / 16],
                [depth / 16, 1],
                ElemType::from_scale_dtype(ScaleDtype::UE4M3),
            ),
            Some(PlainTensor::zeros(&client, &[rows, 1], [1, 1], f32_elem)),
            scheme,
            K,
            None,
            [(N, rows), (K, depth)],
        )
    }

    #[test]
    fn a_stack_scaled_by_row_has_outer_scales_per_slab_row() {
        use cubek_std::matmul_dimensions::N;
        let stack = scaled_by_row().stacked(3, N).expect("whole slabs");
        assert_eq!(stack.outer_spread(), OuterScaleSpread::PerSlabRow);
    }

    #[test]
    fn one_matrix_scaled_by_row_has_outer_scales_per_row() {
        assert_eq!(scaled_by_row().outer_spread(), OuterScaleSpread::PerRow);
    }

    #[test]
    fn rows_scaled_apiece_are_read_as_no_batch_of_one() {
        use cubek_std::matmul_dimensions::EXPERT;
        let declined = scaled_by_row().batched(1, EXPERT).err();
        assert_eq!(declined, Some(PACKED_BATCH_UNREAD));
    }

    #[test]
    fn a_stack_under_one_outer_scale_has_it_whole() {
        use cubecl::ir::FloatKind;
        use cubecl::quant::scheme::ScaleDtype;
        use cubek_std::layout::tile_order::nvfp4_row_scheme;
        use cubek_std::matmul_dimensions::N;

        let client = client();
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let (rows, depth) = (24, 128);
        let matrix = StoredTensor::new(
            PlainTensor::zeros(&client, &[rows, depth / 8], [depth / 8, 1], u32_elem),
            PlainTensor::zeros(
                &client,
                &[rows, depth / 16],
                [depth / 16, 1],
                ElemType::from_scale_dtype(ScaleDtype::UE4M3),
            ),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], f32_elem)),
            nvfp4_row_scheme(),
            K,
            None,
            [(N, rows), (K, depth)],
        );
        let stack = matrix.stacked(3, N).expect("whole slabs");
        assert_eq!(stack.outer_spread(), OuterScaleSpread::Whole);
    }

    #[test]
    fn a_stack_along_the_words_shares_its_row_scales() {
        let stack = scaled_by_row().stacked(2, K).expect("whole slabs");
        assert_eq!(stack.outer_spread(), OuterScaleSpread::PerRow);
    }

    fn mxfp8_rhs_scheme() -> QuantScheme {
        use cubecl::quant::scheme::{QuantStore, QuantValue, ScaleDtype};
        QuantScheme::new(QuantValue::E4M3, QuantStore::PackedU32(1))
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)])
    }

    fn mxfp4_rhs_scheme() -> QuantScheme {
        use cubecl::quant::scheme::{QuantStore, QuantValue, ScaleDtype};
        QuantScheme::new(QuantValue::E2M1, QuantStore::PackedU32(1))
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)])
    }

    fn rhs_tile_kn(hw: &Hardware, values: StoredValues, k: usize) -> Option<(usize, usize)> {
        use cubecl::ir::FloatKind;
        use cubek_std::matmul_dimensions::N;
        StoredTensor::recommended_stored_tile_for_k(
            hw,
            MatmulOperand::Rhs,
            values,
            ElemType::Float(FloatKind::BF16),
            k,
        )
        .map(|tile| (tile.extent(K), tile.extent(N)))
    }

    #[test]
    fn recommended_stored_tile_for_k_keeps_preferred_when_k_divides_it() {
        let rdna4 = cubek_std::devices::rdna4();
        let nvfp4 = cubek_std::layout::tile_order::nvfp4_scheme();
        assert_eq!(
            rhs_tile_kn(&rdna4, StoredValues::Packed(mxfp8_rhs_scheme()), 2816),
            Some((128, 16))
        );
        assert_eq!(
            rhs_tile_kn(&rdna4, StoredValues::Packed(nvfp4), 704),
            Some((64, 16))
        );
    }

    #[test]
    fn recommended_stored_tile_for_k_halves_row_by_row_mxfp8_on_rdna4() {
        let rdna4 = cubek_std::devices::rdna4();
        let mxfp8 = StoredValues::Packed(mxfp8_rhs_scheme());
        assert_eq!(rhs_tile_kn(&rdna4, mxfp8, 2112), Some((64, 16)));
        assert_eq!(rhs_tile_kn(&rdna4, mxfp8, 704), Some((64, 16)));
        assert_eq!(rhs_tile_kn(&rdna4, mxfp8, 192), Some((64, 16)));
        assert_eq!(rhs_tile_kn(&rdna4, mxfp8, 96), Some((32, 16)));
    }

    #[test]
    fn recommended_stored_tile_for_k_halves_row_by_row_mxfp4_and_nvfp4_on_rdna4() {
        let rdna4 = cubek_std::devices::rdna4();
        let mxfp4 = StoredValues::Packed(mxfp4_rhs_scheme());
        let nvfp4 = StoredValues::Packed(cubek_std::layout::tile_order::nvfp4_scheme());
        assert_eq!(rhs_tile_kn(&rdna4, mxfp4, 704), Some((64, 16)));
        assert_eq!(rhs_tile_kn(&rdna4, mxfp4, 96), Some((32, 16)));
        assert_eq!(rhs_tile_kn(&rdna4, nvfp4, 96), Some((32, 16)));
    }

    #[test]
    fn recommended_stored_tile_for_k_halves_row_by_row_packed_tiles_on_blackwell() {
        let blackwell =
            cubek_std::devices::offering_block_scaled(cubek_std::devices::rtx_pro_6000());
        let mxfp8 = StoredValues::Packed(mxfp8_rhs_scheme());
        let nvfp4 = StoredValues::Packed(cubek_std::layout::tile_order::nvfp4_scheme());
        assert_eq!(rhs_tile_kn(&blackwell, mxfp8, 704), Some((64, 8)));
        assert_eq!(rhs_tile_kn(&blackwell, nvfp4, 704), Some((64, 8)));
        assert_eq!(rhs_tile_kn(&blackwell, nvfp4, 96), Some((32, 8)));
    }

    #[test]
    fn recommended_stored_tile_for_k_keeps_preferred_when_no_halving_fits() {
        let rdna4 = cubek_std::devices::rdna4();
        let blackwell =
            cubek_std::devices::offering_block_scaled(cubek_std::devices::rtx_pro_6000());
        let nvfp4 = StoredValues::Packed(cubek_std::layout::tile_order::nvfp4_scheme());
        assert_eq!(
            rhs_tile_kn(&rdna4, StoredValues::Packed(mxfp8_rhs_scheme()), 48),
            Some((128, 16))
        );
        assert_eq!(rhs_tile_kn(&rdna4, nvfp4, 48), Some((64, 16)));
        assert_eq!(rhs_tile_kn(&blackwell, nvfp4, 48), Some((128, 8)));
    }

    #[test]
    fn recommended_stored_tile_for_k_never_halves_float_inputs() {
        use cubecl::ir::FloatKind;
        use cubek_std::matmul_dimensions::N;
        let rdna4 = cubek_std::devices::rdna4();
        let bf16 = ElemType::Float(FloatKind::BF16);
        let preferred = StoredTensor::recommended_stored_tile(
            &rdna4,
            MatmulOperand::Rhs,
            StoredValues::Elements(bf16),
            bf16,
        )
        .map(|tile| (tile.extent(K), tile.extent(N)));
        assert_eq!(
            rhs_tile_kn(&rdna4, StoredValues::Elements(bf16), 16),
            preferred
        );
    }

    #[test]
    fn recommended_stored_tile_for_k_never_halves_on_block_by_block_devices() {
        use cubecl::ir::FloatKind;
        use cubek_std::matmul_dimensions::N;
        let bf16 = ElemType::Float(FloatKind::BF16);
        let mxfp8 = StoredValues::Packed(mxfp8_rhs_scheme());
        for hw in [
            cubek_std::devices::strix_halo(),
            cubek_std::devices::rdna3(),
            cubek_std::devices::m2_pro(),
        ] {
            let preferred =
                StoredTensor::recommended_stored_tile(&hw, MatmulOperand::Rhs, mxfp8, bf16)
                    .map(|tile| (tile.extent(K), tile.extent(N)));
            assert_eq!(rhs_tile_kn(&hw, mxfp8, 704), preferred);
        }
    }

    #[test]
    fn recommended_stored_tile_for_k_returns_none_without_matrix_instructions() {
        assert_eq!(
            rhs_tile_kn(
                &cubek_std::devices::cpu_12(),
                StoredValues::Packed(mxfp8_rhs_scheme()),
                704,
            ),
            None
        );
    }

    #[test]
    fn recommended_stored_tile_for_k_returns_none_for_output_operand() {
        use cubecl::ir::FloatKind;
        let rdna4 = cubek_std::devices::rdna4();
        let bf16 = ElemType::Float(FloatKind::BF16);
        assert_eq!(
            StoredTensor::recommended_stored_tile_for_k(
                &rdna4,
                MatmulOperand::Out,
                StoredValues::Packed(mxfp8_rhs_scheme()),
                bf16,
                704,
            ),
            None
        );
    }

    #[test]
    fn recommended_stored_tile_for_k_keeps_preferred_for_zero_k_extent() {
        let rdna4 = cubek_std::devices::rdna4();
        assert_eq!(
            rhs_tile_kn(&rdna4, StoredValues::Packed(mxfp8_rhs_scheme()), 0),
            Some((128, 16))
        );
    }

    #[test]
    fn recommended_stored_tile_for_k_handles_lhs_operand_for_float_and_packed() {
        use cubecl::ir::FloatKind;
        use cubecl::quant::scheme::{QuantStore, QuantValue, ScaleDtype};

        let rdna4 = cubek_std::devices::rdna4();
        let bf16 = ElemType::Float(FloatKind::BF16);
        let float_preferred = StoredTensor::recommended_stored_tile(
            &rdna4,
            MatmulOperand::Lhs,
            StoredValues::Elements(bf16),
            bf16,
        );
        assert!(float_preferred.is_some());
        assert_eq!(
            StoredTensor::recommended_stored_tile_for_k(
                &rdna4,
                MatmulOperand::Lhs,
                StoredValues::Elements(bf16),
                bf16,
                16,
            ),
            float_preferred
        );

        let mxfp8_lhs = QuantScheme::new(QuantValue::E4M3, QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)]);
        assert_eq!(
            StoredTensor::recommended_stored_tile_for_k(
                &rdna4,
                MatmulOperand::Lhs,
                StoredValues::Packed(mxfp8_lhs),
                bf16,
                704,
            ),
            None
        );
        assert_eq!(
            StoredTensor::recommended_stored_tile_for_k(
                &rdna4,
                MatmulOperand::Lhs,
                StoredValues::Packed(mxfp8_rhs_scheme()),
                bf16,
                704,
            ),
            None
        );
    }

    #[test]
    fn halved_row_by_row_tile_k_rejects_halving_not_multiple_of_values_per_load() {
        assert_eq!(halved_row_by_row_tile_k(96, 48, 16, 32), None);
        assert_eq!(halved_row_by_row_tile_k(0, 64, 32, 16), None);
    }
}
