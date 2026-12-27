//! Unified, idempotent autotune key ([`MatmulKey`]) and operand descriptors for tiled matmul.

use crate::elements::MatmulElements;
use crate::kernels::tensor::{StoredRead, StoredTensor};
use crate::kernels::{
    FLOAT_FEW_ROWS, GroupedLhs, MatmulIndex, MatmulLanding, MatmulReading, MatmulRoutineProblem,
    MatmulTensors, MatmulWorkspaceCapacity, QUANTIZED_FEW_ROWS, SlabRows,
};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore};
use cubecl::tile::Dimension;
use cubecl::tile::layout::{ElemAlignment, Stagger};
use cubecl::zspace::metadata::Metadata;
use cubecl::{self as cubecl, AutotuneKey};
use cubek_microkernel::matmul::{
    MatmulDestination, MatmulDimensions, MatmulLayout, MatmulOperand, MatmulOperands,
    MatmulStoredTile,
};
use cubek_std::Hardware;
use cubek_std::layout::stored::{Operand, Packing, StoredInput};
use cubek_std::layout::tile_order::{TileOrder, TileWords};
use cubek_std::layout::{self, ColumnRoles, contiguous};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::tune_key::{KeyedExtent, LineAlignment};
use serde::{Deserialize, Serialize};

/// What an operand holds: float values or quantized codes under a [`QuantScheme`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OperandKind {
    Float,
    Quantized(QuantScheme),
}

/// Byte start-offset alignment class of a buffer view, in `{1, 2, 4, 8, 16}` bytes.
///
/// Covers 16-byte TMA and 128-bit vector alignment down to 4-byte packed words and unaligned
/// sub-slices so misaligned slices never share a tune key with aligned ones.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StartAlignment {
    bytes: u8,
}

impl StartAlignment {
    /// Maximal start alignment distinguished by a tune key (16 bytes: TMA and 128-bit vector).
    pub const MAX_BYTES: u8 = 16;
    /// Fully 16-byte aligned start offset.
    pub const MAX: Self = Self {
        bytes: Self::MAX_BYTES,
    };
    /// Unaligned (1-byte) start offset.
    pub const ONE: Self = Self { bytes: 1 };

    /// Classifies `start_bytes` by its largest power-of-two byte divisor up to [`MAX_BYTES`](Self::MAX_BYTES).
    pub const fn of(start_bytes: u64) -> Self {
        if start_bytes == 0 {
            return Self::MAX;
        }
        let tz = start_bytes.trailing_zeros();
        let bytes = if tz >= 4 { 16 } else { 1u8 << tz };
        Self { bytes }
    }

    /// Byte alignment in `{1, 2, 4, 8, 16}`.
    pub const fn bytes(self) -> u8 {
        self.bytes
    }

    /// Whether this start offset is maximally 16-byte aligned.
    pub const fn is_max(&self) -> bool {
        self.bytes == Self::MAX_BYTES
    }

    /// Representative start offset in bytes for problem reconstruction (`0` when [`MAX`](Self::MAX),
    /// else `self.bytes as u64`).
    pub const fn to_start_bytes(self) -> u64 {
        match self.is_max() {
            true => 0,
            false => self.bytes as u64,
        }
    }
}

impl Default for StartAlignment {
    fn default() -> Self {
        Self::MAX
    }
}

/// How an operand's strips of tiles lie in its buffer ([`TileOrder::stagger`]).
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, Serialize, Deserialize)]
pub enum TileStrips {
    /// Each strip immediately follows the previous one.
    BackToBack,
    /// Each strip sits an odd number of memory transactions of `transaction_bits` after the
    /// previous one.
    Staggered {
        /// Bits moved by one memory transaction.
        transaction_bits: usize,
    },
}

impl TileStrips {
    /// Reads strip staggering from `order`.
    pub fn of(order: TileOrder) -> Self {
        order
            .stagger()
            .map_or(Self::BackToBack, |stagger| Self::Staggered {
                transaction_bits: stagger.transaction_bits(),
            })
    }

    /// Applies this strip staggering to `order`, or returns `None` if a transaction holds no whole
    /// number of values.
    pub fn laid(self, order: TileOrder) -> Option<TileOrder> {
        match self {
            Self::BackToBack => Some(order),
            Self::Staggered { transaction_bits } => {
                Some(order.staggered(Stagger::new(transaction_bits, u8::BITS as usize)?))
            }
        }
    }
}

/// How an operand lies in memory.
#[derive(Hash, Eq, PartialEq, Clone, Copy, Serialize, Deserialize)]
pub enum OperandLayout {
    /// Contiguous along this logical dimension (row or column view).
    Along(Dimension),
    /// Contiguous along neither matrix dimension (strided or broadcast view).
    Strided,
    /// Contiguous along this dimension inside storage tiles `(first, second)` laid in `TileWords`
    /// and `TileStrips`.
    Tiles(Dimension, (usize, usize), TileWords, TileStrips),
}

impl OperandLayout {
    /// Contiguous along `dimension`, or [`Strided`](Self::Strided) where `None`.
    pub fn along(dimension: Option<Dimension>) -> Self {
        dimension.map_or(Self::Strided, Self::Along)
    }

    /// Reads the layout of an operand over `dimensions` from `meta` and `kind`.
    pub fn of(meta: &Metadata, kind: OperandKind, dimensions: [Dimension; 2]) -> Self {
        Self::in_order(meta, tile_order_of(meta, kind), dimensions)
    }

    /// Logical dimension the operand is contiguous along, or `None` for [`Strided`](Self::Strided).
    pub fn dimension(self) -> Option<Dimension> {
        match self {
            Self::Along(dimension) | Self::Tiles(dimension, ..) => Some(dimension),
            Self::Strided => None,
        }
    }
}

impl OperandLayout {
    fn in_order(meta: &Metadata, order: Option<TileOrder>, dimensions: [Dimension; 2]) -> Self {
        let words = order.map_or(TileWords::RowByRow, TileOrder::words);
        let strips = order.map_or(TileStrips::BackToBack, TileStrips::of);
        match (contiguous(meta, dimensions), layout::tile(meta)) {
            (None, _) => Self::Strided,
            (Some(dimension), (1, 1)) => Self::Along(dimension),
            (Some(dimension), tile) => Self::Tiles(dimension, tile, words, strips),
        }
    }
}

impl core::fmt::Debug for OperandLayout {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Along(dimension) => {
                f.write_str(cubek_std::matmul_dimensions::dimension_name(*dimension))
            }
            Self::Strided => f.write_str("strided"),
            Self::Tiles(dimension, (first, second), words, strips) => {
                write!(
                    f,
                    "{} in {first}x{second} tiles",
                    cubek_std::matmul_dimensions::dimension_name(*dimension)
                )?;
                match words {
                    TileWords::RowByRow => Ok(()),
                    TileWords::BlockByBlock => f.write_str(" block by block"),
                }?;
                match strips {
                    TileStrips::BackToBack => Ok(()),
                    TileStrips::Staggered { transaction_bits } => {
                        write!(f, " staggered by {}B", transaction_bits / 8)
                    }
                }
            }
        }
    }
}

/// Whether an operand's batches all read one shared matrix or distinct matrices per batch.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, Serialize, Deserialize)]
pub enum MatmulBatching {
    /// Every batch reads one matrix (unbatched, size-1 batch dims, or zero-stride broadcast).
    Shared,
    /// Distinct matrices across batches.
    Batched,
}

impl MatmulBatching {
    /// Classifies leading batch dimensions assuming non-zero strides.
    pub fn new(batch_dims: &[usize]) -> Self {
        match batch_dims.iter().all(|&dim| dim <= 1) {
            true => Self::Shared,
            false => Self::Batched,
        }
    }

    /// Classifies an operand's leading batch dimensions from its full [`Metadata`], treating
    /// zero-stride broadcast dimensions as [`Shared`](Self::Shared) even when their logical extent
    /// is greater than `1`.
    pub fn from_metadata(meta: &Metadata) -> Self {
        let shape = meta.shape();
        let strides = meta.strides();
        let logical = meta
            .logical_shape()
            .expect("a tensor's tiling describes its own rank");
        let batch_rank = logical.rank().saturating_sub(2);
        let shared = shape[..batch_rank]
            .iter()
            .zip(&strides[..batch_rank])
            .all(|(&extent, &stride)| extent <= 1 || stride == 0);
        match shared {
            true => Self::Shared,
            false => Self::Batched,
        }
    }
}

/// Index-table topology distinguished by [`MatmulKey`].
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, Serialize, Deserialize)]
pub enum MatmulIndexKey {
    /// Indexed stack of slabs, optionally with grouped row runs.
    Slab { slab_count: usize, grouped: bool },
    /// Per-batch variable reduction runs along `k`.
    RunOfK,
}

/// One input as [`MatmulKey`] distinguishes it.
#[derive(Hash, Eq, PartialEq, Clone, Copy, Serialize, Deserialize)]
pub struct OperandKey {
    pub kind: OperandKind,
    pub layout: OperandLayout,
    pub batching: MatmulBatching,
    #[serde(default, skip_serializing_if = "OperandKey::is_single")]
    pub roles: ColumnRoles,
    #[serde(default, skip_serializing_if = "LineAlignment::is_max")]
    pub line_alignment: LineAlignment,
    #[serde(default, skip_serializing_if = "StartAlignment::is_max")]
    pub start_alignment: StartAlignment,
}

fn debug_optional_field(
    key: &mut core::fmt::DebugStruct<'_, '_>,
    name: &str,
    value: &dyn core::fmt::Debug,
    include: bool,
) {
    if include {
        key.field(name, value);
    }
}

impl core::fmt::Debug for OperandKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut key = f.debug_struct("OperandKey");
        key.field("kind", &self.kind)
            .field("layout", &self.layout)
            .field("batching", &self.batching);
        debug_optional_field(
            &mut key,
            "roles",
            &self.roles,
            !Self::is_single(&self.roles),
        );
        debug_optional_field(
            &mut key,
            "line_alignment",
            &self.line_alignment,
            !self.line_alignment.is_max(),
        );
        debug_optional_field(
            &mut key,
            "start_alignment",
            &self.start_alignment,
            !self.start_alignment.is_max(),
        );
        key.finish()
    }
}

impl OperandKey {
    /// Constructs an [`OperandKey`] from `meta`, `kind`, `dimensions`, and `batching` with zero
    /// start offset.
    pub fn of(
        meta: &Metadata,
        kind: OperandKind,
        dimensions: [Dimension; 2],
        batching: MatmulBatching,
    ) -> Self {
        let key = Self::with_start(
            meta,
            kind,
            ElemType::UInt(UIntKind::U8),
            dimensions,
            batching,
            0,
        );
        let extent = contiguous_extent_in_meta(meta, key.layout, dimensions);
        normalize_operand_alignment(key, extent)
    }

    /// Constructs an [`OperandKey`] including buffer start-offset alignment.
    pub fn with_start(
        meta: &Metadata,
        kind: OperandKind,
        elem: ElemType,
        dimensions: [Dimension; 2],
        batching: MatmulBatching,
        start_bytes: u64,
    ) -> Self {
        let order = tile_order_of(meta, kind);
        let layout = OperandLayout::in_order(meta, order, dimensions);
        let line_alignment =
            operand_line_alignment(meta, kind, layout, elem, dimensions, start_bytes);
        Self {
            kind,
            layout,
            batching,
            roles: order.map_or(ColumnRoles::Single, TileOrder::roles),
            line_alignment,
            start_alignment: StartAlignment::of(start_bytes),
        }
    }

    /// Reconstructs the [`Packing`] over `dimensions` on `hw`: `Some(None)` for float or
    /// scales-along-8-bit inputs, `None` for an invalid packed layout.
    pub fn packing(self, dimensions: [Dimension; 2], hw: &Hardware) -> Option<Option<Packing>> {
        let OperandKind::Quantized(scheme) = self.kind else {
            return Some(None);
        };
        if StoredTensor::reads_scales_along(&scheme, dimensions) {
            return Some(None);
        }
        let along = Operand::dimension_of(&scheme, dimensions)?;
        let operand = Operand::of_scheme(&scheme, along, dimensions)?;
        let operand = match self.layout {
            OperandLayout::Tiles(_, tile, words, strips) => {
                let (tile, across, laid_scheme) = match dimensions {
                    [K, across] => (tile, across, scheme),
                    [across, _] => {
                        let mut down_k = scheme;
                        down_k.swap_block_dims(2, 0, 1);
                        down_k.store = QuantStore::PackedU32(1);
                        ((tile.1, tile.0), across, down_k)
                    }
                };
                let order = strips
                    .laid(TileOrder::laid(&laid_scheme, words, tile)?)?
                    .in_roles(self.roles);
                let word = ElemType::UInt(UIntKind::U32);
                operand.in_tile_order(order, across, hw.load_values(word))?
            }
            OperandLayout::Along(_) | OperandLayout::Strided => operand,
        };
        Some(Some(Packing { operand, scheme }))
    }

    /// Dense float layout along `input`'s dimensions, or `None` for storage-tiled operands.
    pub fn float_layout(self, input: MatmulOperand) -> Option<MatmulLayout> {
        let [first, second] = input.dims().map(|dim| MatmulDimensions::MNK.of(dim));
        match self.layout {
            OperandLayout::Along(dimension) if dimension == second => Some(MatmulLayout::Row),
            OperandLayout::Along(dimension) if dimension == first => Some(MatmulLayout::Col),
            OperandLayout::Along(_) | OperandLayout::Tiles(..) => None,
            OperandLayout::Strided => Some(MatmulLayout::Strided),
        }
    }

    /// A maximally aligned float operand contiguous along `dimension` (or strided if `None`).
    pub fn float(dimension: Option<Dimension>, batching: MatmulBatching) -> Self {
        Self {
            kind: OperandKind::Float,
            layout: OperandLayout::along(dimension),
            batching,
            roles: ColumnRoles::Single,
            line_alignment: LineAlignment::MAX,
            start_alignment: StartAlignment::MAX,
        }
    }
}

impl OperandKey {
    fn is_single(roles: &ColumnRoles) -> bool {
        *roles == ColumnRoles::Single
    }

    pub(crate) fn scales_along_element(self, dimensions: [Dimension; 2]) -> Option<ElemType> {
        let OperandKind::Quantized(scheme) = self.kind else {
            return None;
        };
        StoredTensor::scales_along_element(&scheme, dimensions)
    }

    pub(crate) fn stored_piece(self, dimensions: [Dimension; 2]) -> Option<ElemAlignment> {
        let OperandLayout::Tiles(along, (first, second), ..) = self.layout else {
            return None;
        };
        let run = match along == dimensions[0] {
            true => first,
            false => second,
        };
        Some(ElemAlignment::stored_piece(run))
    }

    /// Storage tile metadata for a tiled float input, if any.
    pub(crate) fn float_stored_tile(self) -> Option<MatmulStoredTile> {
        match (self.kind, self.layout) {
            (
                OperandKind::Float,
                OperandLayout::Tiles(_, (rows, columns), TileWords::RowByRow, _),
            ) => Some(MatmulStoredTile { rows, columns }),
            _ => None,
        }
    }
}

fn default_out_layout() -> OperandLayout {
    OperandLayout::Along(N)
}

fn is_default_out_layout(layout: &OperandLayout) -> bool {
    *layout == OperandLayout::Along(N)
}

fn default_destination() -> MatmulDestination {
    MatmulDestination::Buffer
}

fn is_buffer_destination(destination: &MatmulDestination) -> bool {
    *destination == MatmulDestination::Buffer
}

fn is_false(value: &bool) -> bool {
    !*value
}

mod destination_serde {
    use cubek_microkernel::matmul::MatmulDestination;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    enum Repr {
        Buffer,
        Sink,
    }

    pub fn serialize<S: Serializer>(
        destination: &MatmulDestination,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let repr = match destination {
            MatmulDestination::Buffer => Repr::Buffer,
            MatmulDestination::Sink => Repr::Sink,
        };
        repr.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<MatmulDestination, D::Error> {
        Ok(match Repr::deserialize(deserializer)? {
            Repr::Buffer => MatmulDestination::Buffer,
            Repr::Sink => MatmulDestination::Sink,
        })
    }
}

/// Unified autotune key for tiled matrix multiplication. [`from_metadata`](Self::from_metadata),
/// and [`from_tensors`](Self::from_tensors) through it, bucket a launch's extents into one;
/// [`dense`](Self::dense) and a struct literal take them as given.
#[derive(Hash, Eq, PartialEq, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct MatmulKey {
    pub elements: MatmulElements,
    pub m_count: usize,
    pub n_count: usize,
    pub k_count: usize,
    pub batch_count: usize,
    pub lhs: OperandKey,
    pub rhs: OperandKey,
    #[serde(
        default = "default_out_layout",
        skip_serializing_if = "is_default_out_layout"
    )]
    pub out_layout: OperandLayout,
    #[serde(default, skip_serializing_if = "LineAlignment::is_max")]
    pub out_alignment: LineAlignment,
    #[serde(default, skip_serializing_if = "StartAlignment::is_max")]
    pub out_start_alignment: StartAlignment,
    #[serde(
        default = "default_destination",
        skip_serializing_if = "is_buffer_destination",
        with = "destination_serde"
    )]
    pub destination: MatmulDestination,
    #[serde(default, skip_serializing_if = "MatmulReading::is_as_stored")]
    pub reading: MatmulReading,
    #[serde(default, skip_serializing_if = "is_false")]
    pub has_workspace: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<MatmulIndexKey>,
}

impl core::fmt::Debug for MatmulKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut key = f.debug_struct("MatmulKey");
        key.field("elements", &self.elements)
            .field("m_count", &self.m_count)
            .field("n_count", &self.n_count)
            .field("k_count", &self.k_count)
            .field("batch_count", &self.batch_count)
            .field("lhs", &self.lhs)
            .field("rhs", &self.rhs);
        debug_optional_field(
            &mut key,
            "out_layout",
            &self.out_layout,
            !is_default_out_layout(&self.out_layout),
        );
        debug_optional_field(
            &mut key,
            "out_alignment",
            &self.out_alignment,
            !self.out_alignment.is_max(),
        );
        debug_optional_field(
            &mut key,
            "out_start_alignment",
            &self.out_start_alignment,
            !self.out_start_alignment.is_max(),
        );
        debug_optional_field(
            &mut key,
            "destination",
            &self.destination,
            !is_buffer_destination(&self.destination),
        );
        debug_optional_field(
            &mut key,
            "reading",
            &self.reading,
            !self.reading.is_as_stored(),
        );
        debug_optional_field(
            &mut key,
            "has_workspace",
            &self.has_workspace,
            self.has_workspace,
        );
        debug_optional_field(&mut key, "index", &self.index, self.index.is_some());
        key.finish()
    }
}

/// What one cube of a prepared kernel covers along `m`, `n`, and `k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CubeBlock {
    pub m_count: usize,
    pub n_count: usize,
    /// Reduction elements contracted in one step of the cube's walk (or full `k` for one pass).
    pub k_count: usize,
}

/// How a grid of cubes covers a matmul's output dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridCoverage {
    /// One cube covers the entire output matrix per batch.
    Whole,
    /// Cubes overhang at least one output dimension and mask the edge.
    Masked,
    /// Cubes tile both output dimensions cleanly with no overhang.
    Tiled,
}

/// Input descriptor tuple for [`MatmulKey::from_metadata`].
#[derive(Clone, Copy, Debug)]
pub struct OperandMetadata<'a> {
    pub meta: &'a Metadata,
    pub kind: OperandKind,
    pub elem: ElemType,
    pub start_bytes: u64,
}

impl MatmulKey {
    /// Constructs a [`MatmulKey`] directly from validated [`MatmulTensors`].
    ///
    /// # Guarantees
    ///
    /// - Those of [`from_metadata`](Self::from_metadata), on the metadata and options `tensors`
    ///   states.
    pub fn from_tensors<Out: MatmulLanding>(tensors: &MatmulTensors<Out>) -> Self {
        let problem = tensors.problem();
        let lhs_meta = match problem.index {
            Some(MatmulIndex::Slab { rows, .. }) if !matches!(rows, SlabRows::PerBatch) => {
                let base = tensors.lhs().logical_meta([M, K]);
                let groups = problem.batches.first().copied().unwrap_or(1);
                let row_stride = base.strides.first().copied().unwrap_or(problem.k);
                Metadata::new(
                    [groups, problem.stated_rows, problem.k],
                    [problem.stated_rows * row_stride, row_stride, 1],
                )
            }
            _ => tensors.lhs().logical_meta([M, K]),
        };
        let rhs_meta = match problem.index {
            Some(MatmulIndex::Slab { .. }) if tensors.rhs().read() == StoredRead::Float => {
                strip_leading_slab(&tensors.rhs().logical_meta([K, N]))
            }
            _ => tensors.rhs().logical_meta([K, N]),
        };
        let lhs_input = OperandMetadata {
            meta: &lhs_meta,
            kind: tensors.lhs().kind(),
            elem: tensors.lhs().logical_elem(),
            start_bytes: problem.start_bytes.lhs,
        };
        let rhs_input = OperandMetadata {
            meta: &rhs_meta,
            kind: tensors.rhs().kind(),
            elem: tensors.rhs().logical_elem(),
            start_bytes: problem.start_bytes.rhs,
        };
        let out_layout = match problem.layouts.out {
            MatmulLayout::Row => OperandLayout::Along(N),
            MatmulLayout::Col => OperandLayout::Along(M),
            MatmulLayout::Strided => OperandLayout::Strided,
        };
        let out_align = LineAlignment::of(
            problem.elem_alignments.out,
            ElemAlignment::at_start(problem.start_bytes.out, problem.elements.out.size()),
        );
        let index = problem.index.map(|idx| match idx {
            MatmulIndex::Slab { slabs, rows } => MatmulIndexKey::Slab {
                slab_count: slabs,
                grouped: !matches!(rows, SlabRows::PerBatch),
            },
            MatmulIndex::RunOfK => MatmulIndexKey::RunOfK,
        });
        Self::from_metadata(
            problem.elements.out,
            lhs_input,
            rhs_input,
            out_layout,
            Some(out_align),
            problem.start_bytes.out,
            problem.destination,
            tensors.reading(),
            tensors.workspace().is_some(),
            index,
        )
    }

    /// Constructs a launch's [`MatmulKey`] from its operand metadata and options, bucketing its
    /// extents.
    ///
    /// # Assumptions
    ///
    /// - Both `lhs_in.meta` and `rhs_in.meta` have logical rank `>= 2` and valid storage tiling.
    ///
    /// # Guarantees
    ///
    /// - Idempotent: re-keying any representative produces the identical key, across row, col,
    ///   pitched and tiled layouts.
    /// - A zero extent keys as zero, never clamped to `1`.
    /// - Each of `m`, `n`, `k` and the batch count takes `O(log N)` distinct values over extents
    ///   up to `N`: a nonzero extent no larger than the largest power of two a `usize` holds keys
    ///   to a value in its power-of-two bucket, fixed by the bucket and the divisibility it keeps,
    ///   with `m`'s bucket capped at `MAX_M_BUCKET_COUNT` (8192) and the batch count's at
    ///   `MAX_BATCH_BUCKET_COUNT` (64), but for the few `m` and batch counts the next bullet keeps
    ///   as given.
    /// - Where the rhs is shared, more than one batch streams and `m * batches` lies between one
    ///   and the larger of [`FLOAT_FEW_ROWS`] and [`QUANTIZED_FEW_ROWS`], `m` and the batch count
    ///   are kept as given.
    /// - Power-of-two divisibility along `k`, `n` and col-major `m` is kept up to each extent's
    ///   alignment ceiling: [`LineAlignment::MAX_LANE_COUNT`] along a float product's `k` and `n`
    ///   and along col-major `m`, and `MAX_PACKED_K_ALIGN_COUNT` (8192) and
    ///   `MAX_PACKED_N_ALIGN_COUNT` (4096) along a packed product's `k` and `n`.
    /// - Where the rhs is shared, [`streamed_rows`](Self::streamed_rows) is at most
    ///   [`FLOAT_FEW_ROWS`], and at most [`QUANTIZED_FEW_ROWS`], exactly where the launch's
    ///   `m * batches` is.
    /// - Launches that differ in their elements, output layout, destination, requested
    ///   `MatmulReading`, whether a workspace is bound, the index table as [`MatmulIndexKey`]
    ///   classes it, or an output or operand start alignment classed up to
    ///   [`StartAlignment::MAX_BYTES`], key differently.
    ///
    /// # Panics
    ///
    /// If either operand has logical rank `< 2` or invalid tiling metadata.
    #[expect(
        clippy::too_many_arguments,
        reason = "pure key constructor capturing every independent launch fact"
    )]
    pub fn from_metadata(
        out_elem: ElemType,
        lhs_in: OperandMetadata<'_>,
        rhs_in: OperandMetadata<'_>,
        out_layout: OperandLayout,
        out_alignment: Option<LineAlignment>,
        out_start_bytes: u64,
        destination: MatmulDestination,
        reading: MatmulReading,
        has_workspace: bool,
        index: Option<MatmulIndexKey>,
    ) -> Self {
        let lhs_shape = lhs_in
            .meta
            .logical_shape()
            .expect("a tensor's tiling describes its own rank");
        let rhs_shape = rhs_in
            .meta
            .logical_shape()
            .expect("a tensor's tiling describes its own rank");
        let lhs_rank = lhs_shape.rank();
        let rhs_rank = rhs_shape.rank();
        debug_assert!(
            lhs_rank >= 2 && rhs_rank >= 2,
            "matmul operands are rank >= 2"
        );
        let m = lhs_shape[lhs_rank - 2];
        let k = lhs_shape[lhs_rank - 1];
        let n = rhs_shape[rhs_rank - 1];
        let batch_rank = lhs_rank.max(rhs_rank) - 2;
        let batches: usize = (0..batch_rank)
            .map(|i| {
                let l_idx = i.checked_sub(batch_rank - (lhs_rank - 2));
                let r_idx = i.checked_sub(batch_rank - (rhs_rank - 2));
                let l = l_idx.map_or(1, |idx| lhs_shape[idx]);
                let r = r_idx.map_or(1, |idx| rhs_shape[idx]);
                if l == 0 || r == 0 { 0 } else { l.max(r) }
            })
            .product();

        let lhs_batching = MatmulBatching::from_metadata(lhs_in.meta);
        let rhs_batching = MatmulBatching::from_metadata(rhs_in.meta);
        let lhs_raw = OperandKey::with_start(
            lhs_in.meta,
            lhs_in.kind,
            lhs_in.elem,
            MatmulOperand::Lhs.dimensions(),
            lhs_batching,
            lhs_in.start_bytes,
        );
        let rhs_raw = OperandKey::with_start(
            rhs_in.meta,
            rhs_in.kind,
            rhs_in.elem,
            MatmulOperand::Rhs.dimensions(),
            rhs_batching,
            rhs_in.start_bytes,
        );

        let is_packed = matches!(lhs_in.kind, OperandKind::Quantized(_))
            || matches!(rhs_in.kind, OperandKind::Quantized(_));
        let max_k_align = match is_packed {
            true => Self::MAX_PACKED_K_ALIGN_COUNT,
            false => LineAlignment::MAX_LANE_COUNT,
        };
        let max_n_align = match is_packed {
            true => Self::MAX_PACKED_N_ALIGN_COUNT,
            false => LineAlignment::MAX_LANE_COUNT,
        };

        let k_count = match k {
            0 => 0,
            k => KeyedExtent::ceil_pow2(k, max_k_align).extent_count(),
        };
        let n_count = match n {
            0 => 0,
            n => KeyedExtent::ceil_pow2(n, max_n_align).extent_count(),
        };

        // Preserve exact `(m, batches)` when `rhs` is shared and `m * batches` is at most
        // `MAX_EXACT_STREAMED_ROW_COUNT`, so the few-rows admission thresholds
        // (`FLOAT_FEW_ROWS`, `QUANTIZED_FEW_ROWS`) are never crossed by independent anchoring;
        // otherwise anchor `m` preserving divisibility along `M` for col-major LHS idempotency.
        let m_align = match lhs_raw.layout == OperandLayout::Along(M) {
            true => LineAlignment::MAX_LANE_COUNT,
            false => 1,
        };
        let preserve_streamed_product = rhs_batching == MatmulBatching::Shared
            && m > 0
            && batches > 1
            && m.saturating_mul(batches) <= Self::MAX_EXACT_STREAMED_ROW_COUNT;
        let (m_count, batch_count) = if preserve_streamed_product {
            (m, batches)
        } else {
            let m_key = match m {
                0 => 0,
                m => KeyedExtent::ceil_pow2_capped(m, Self::MAX_M_BUCKET_COUNT, m_align)
                    .extent_count(),
            };
            let b_key = match batches {
                0 => 0,
                b => {
                    KeyedExtent::ceil_pow2_capped(b, Self::MAX_BATCH_BUCKET_COUNT, 1).extent_count()
                }
            };
            (m_key, b_key)
        };

        let lhs = normalize_operand_alignment(
            lhs_raw,
            extent_along(lhs_raw.layout, m_count, n_count, k_count),
        );
        let rhs = normalize_operand_alignment(
            rhs_raw,
            extent_along(rhs_raw.layout, m_count, n_count, k_count),
        );
        let out_extent = extent_along(out_layout, m_count, n_count, k_count).unwrap_or(n_count);
        let out_align = match out_alignment {
            Some(align) if align < LineAlignment::within_extent_count(out_extent) => align,
            _ => LineAlignment::MAX,
        };

        Self {
            elements: MatmulElements::new(lhs_in.elem, rhs_in.elem, out_elem),
            m_count,
            n_count,
            k_count,
            batch_count,
            lhs,
            rhs,
            out_layout,
            out_alignment: out_align,
            out_start_alignment: StartAlignment::of(out_start_bytes),
            destination,
            reading,
            has_workspace,
            index,
        }
    }

    /// Convenience constructor for a dense float key with default row-major output, maximal
    /// alignment, `MatmulDestination::Buffer`, `MatmulReading::AsStored`, and no workspace.
    pub fn dense(
        elem: ElemType,
        m_count: usize,
        n_count: usize,
        k_count: usize,
        batch_count: usize,
        lhs: OperandKey,
        rhs: OperandKey,
    ) -> Self {
        Self {
            elements: MatmulElements::uniform(elem),
            m_count,
            n_count,
            k_count,
            batch_count,
            lhs,
            rhs,
            out_layout: OperandLayout::Along(N),
            out_alignment: LineAlignment::MAX,
            out_start_alignment: StartAlignment::MAX,
            destination: MatmulDestination::Buffer,
            reading: MatmulReading::AsStored,
            has_workspace: false,
            index: None,
        }
    }

    /// Anchors an extent to a power-of-two bucket capped at `max`, preserving `0`.
    pub fn anchored(extent: usize, max: usize) -> usize {
        match extent {
            0 => 0,
            extent => KeyedExtent::ceil_pow2_capped(extent, max, 1).extent_count(),
        }
    }

    /// Whether either input is quantized.
    pub fn is_packed(&self) -> bool {
        matches!(self.lhs.kind, OperandKind::Quantized(_))
            || matches!(self.rhs.kind, OperandKind::Quantized(_))
    }

    /// Streamed rows seen by few-rows routines when `rhs` is shared (`m_count * batch_count`), or
    /// `None` when `rhs` is batched.
    pub fn streamed_rows(&self) -> Option<usize> {
        match self.rhs.batching {
            MatmulBatching::Shared => Some(self.m_count.saturating_mul(self.batch_count)),
            MatmulBatching::Batched => None,
        }
    }

    /// Total output elements covered by this key.
    pub fn work(&self) -> usize {
        self.m_count
            .saturating_mul(self.n_count)
            .saturating_mul(self.batch_count)
    }

    /// Cube count for a grid of `block` cubes over this key.
    pub fn cubes(&self, block: CubeBlock) -> usize {
        self.m_count.div_ceil(block.m_count.max(1))
            * self.n_count.div_ceil(block.n_count.max(1))
            * self.batch_count
    }

    /// Total output elements covered by a grid of `block` cubes (including overhang).
    pub fn covered(&self, block: CubeBlock) -> usize {
        self.cubes(block) * block.m_count.max(1) * block.n_count.max(1)
    }

    /// How a grid of `block` cubes covers this key's output dimensions.
    pub fn coverage(&self, block: CubeBlock) -> GridCoverage {
        let (bm, bn) = (block.m_count.max(1), block.n_count.max(1));
        if bm >= self.m_count && bn >= self.n_count {
            return GridCoverage::Whole;
        }
        match self.m_count.is_multiple_of(bm) && self.n_count.is_multiple_of(bn) {
            true => GridCoverage::Tiled,
            false => GridCoverage::Masked,
        }
    }

    /// Reconstructs the [`MatmulRoutineProblem`] this key describes on `hw` (both float and packed).
    pub fn to_problem(&self, hw: &Hardware) -> Option<MatmulRoutineProblem> {
        let mut problem = if self.is_packed() {
            self.to_packed_problem(hw)?
        } else {
            self.to_float_problem()
        };
        problem.destination = self.destination;
        problem.reading = self.reading;
        problem.start_bytes = MatmulOperands {
            lhs: self.lhs.start_alignment.to_start_bytes(),
            rhs: self.rhs.start_alignment.to_start_bytes(),
            out: self.out_start_alignment.to_start_bytes(),
        };
        let out_matmul_layout =
            MatmulLayout::along(self.out_layout.dimension(), MatmulOperand::Out);
        problem = problem.laid(MatmulOperand::Out, out_matmul_layout);
        apply_out_alignment(&mut problem, self.out_alignment);
        if self.has_workspace {
            problem.workspace = Some(MatmulWorkspaceCapacity::UNBOUNDED);
        }
        if let Some(index_key) = self.index {
            problem.index = Some(match index_key {
                MatmulIndexKey::Slab {
                    slab_count,
                    grouped: false,
                } => MatmulIndex::Slab {
                    slabs: slab_count,
                    rows: SlabRows::PerBatch,
                },
                MatmulIndexKey::Slab {
                    slab_count,
                    grouped: true,
                } => MatmulIndex::Slab {
                    slabs: slab_count,
                    rows: SlabRows::Grouped {
                        lhs: GroupedLhs::Runs,
                    },
                },
                MatmulIndexKey::RunOfK => MatmulIndex::RunOfK,
            });
            if problem.batches.is_empty() {
                problem.batches = vec![self.batch_count];
                problem.batches_held = MatmulOperands {
                    lhs: self.batch_count,
                    rhs: 1,
                    out: self.batch_count,
                };
            }
        }
        Some(problem)
    }

    /// Reconstructs a [`MatmulRoutineProblem`] for region-handoff launches in `roles` (e.g.,
    /// [`ColumnRoles::Pairs`]), returning `None` if `roles` does not divide `n_count`.
    pub fn to_region_problem(
        &self,
        hw: &Hardware,
        roles: ColumnRoles,
    ) -> Option<MatmulRoutineProblem> {
        let problem = self.to_problem(hw)?;
        let n = roles.role_width(problem.n)?;
        Some(MatmulRoutineProblem {
            n,
            roles,
            ..problem
        })
    }
}

// The key anchors `batches` to its power-of-two bucket, capped at `MAX_BATCH_BUCKET_COUNT`, and
// `m` to a representative in `(bucket / 2, bucket]` of its own bucket, capped at
// `MAX_M_BUCKET_COUNT`. With one batch, the anchored product is `m`'s representative, which lies
// on `m`'s side of every power of two up to half the `m` cap: up to the cap it shares `m`'s
// bucket, and past it, it passes half the cap as `m` does. Past `MAX_EXACT_STREAMED_ROW_COUNT`
// rows, the anchored product lies past every power of two `m * batches` lies past that is below
// the batch cap and at most half the `m` cap: a capped `batches` alone makes the product at least
// the batch cap, and a capped `m` alone passes half the `m` cap. It keeps the side of a few-rows
// boundary only where the boundary is such a power of two.
const _: () = {
    assert!(
        FLOAT_FEW_ROWS.is_power_of_two() && QUANTIZED_FEW_ROWS.is_power_of_two(),
        "the key keeps the few-rows boundaries only where they are powers of two"
    );
    assert!(
        MatmulKey::MAX_EXACT_STREAMED_ROW_COUNT < MatmulKey::MAX_BATCH_BUCKET_COUNT,
        "a capped batch count keeps the product past a few-rows boundary only below the batch cap"
    );
    assert!(
        2 * MatmulKey::MAX_EXACT_STREAMED_ROW_COUNT <= MatmulKey::MAX_M_BUCKET_COUNT,
        "a capped m keeps the product past a few-rows boundary only up to half the m cap"
    );
};

impl MatmulKey {
    const MAX_M_BUCKET_COUNT: usize = 8192;
    const MAX_BATCH_BUCKET_COUNT: usize = 64;
    /// Divisibility ceiling along `k` for packed products, covering every packed routine's stage
    /// depth, block-scale grouping, and plane/cube shuffle unit distribution.
    const MAX_PACKED_K_ALIGN_COUNT: usize = 8192;
    /// Divisibility ceiling along `n` for packed products, covering every packed routine's read
    /// width, paired-role stage columns, and plane shuffle column grouping.
    const MAX_PACKED_N_ALIGN_COUNT: usize = 4096;
    /// Maximum streamed rows (`m * batches`) whose exact product is preserved so the few-rows
    /// admission boundaries ([`FLOAT_FEW_ROWS`], [`QUANTIZED_FEW_ROWS`]) never cross when
    /// anchoring `m` and `batches`: the larger of the two.
    const MAX_EXACT_STREAMED_ROW_COUNT: usize = if FLOAT_FEW_ROWS > QUANTIZED_FEW_ROWS {
        FLOAT_FEW_ROWS
    } else {
        QUANTIZED_FEW_ROWS
    };

    pub(crate) fn to_float_problem(&self) -> MatmulRoutineProblem {
        let held = |batching| match batching {
            MatmulBatching::Shared => 1,
            MatmulBatching::Batched => self.batch_count,
        };
        let mut problem = MatmulRoutineProblem {
            batches: (self.batch_count != 1)
                .then_some(self.batch_count)
                .into_iter()
                .collect(),
            batches_held: MatmulOperands {
                lhs: held(self.lhs.batching),
                rhs: held(self.rhs.batching),
                out: self.batch_count,
            },
            elements: MatmulOperands {
                lhs: self.elements.lhs,
                rhs: self.elements.rhs,
                out: self.elements.out,
            },
            inputs: MatmulOperands {
                lhs: StoredInput::plain(self.elements.lhs),
                rhs: StoredInput::plain(self.elements.rhs),
                out: StoredInput::plain(self.elements.out),
            },
            stored_tiles: MatmulOperands {
                lhs: self.lhs.float_stored_tile(),
                rhs: self.rhs.float_stored_tile(),
                out: None,
            },
            ..MatmulRoutineProblem::dense(
                self.m_count,
                self.n_count,
                self.k_count,
                self.elements.out,
            )
            .laid(
                MatmulOperand::Lhs,
                MatmulLayout::along(self.lhs.layout.dimension(), MatmulOperand::Lhs),
            )
            .laid(
                MatmulOperand::Rhs,
                MatmulLayout::along(self.rhs.layout.dimension(), MatmulOperand::Rhs),
            )
        };
        apply_line_alignment(&mut problem, MatmulOperand::Lhs, self.lhs);
        apply_line_alignment(&mut problem, MatmulOperand::Rhs, self.rhs);
        problem
    }

    fn to_packed_problem(&self, hw: &Hardware) -> Option<MatmulRoutineProblem> {
        let packings = MatmulOperands {
            lhs: self.lhs.packing([M, K], hw)?,
            rhs: self.rhs.packing([K, N], hw)?,
            out: None,
        };
        let scaled = MatmulOperands {
            lhs: self.lhs.scales_along_element([M, K]),
            rhs: self.rhs.scales_along_element([K, N]),
            out: None,
        };
        let stored_tile = |packing: Option<Packing>, op: OperandKey| {
            if let Some(order) = packing.and_then(|p| p.operand.tile_order()) {
                let (columns, rows) = order.tile();
                return (order.words() == TileWords::RowByRow)
                    .then_some(MatmulStoredTile { rows, columns });
            }
            op.float_stored_tile()
        };
        let element = |packing: Option<Packing>, scaled: Option<ElemType>, fallback: ElemType| {
            match packing {
                Some(_) => MatmulRoutineProblem::PACKED,
                None => scaled.unwrap_or(fallback),
            }
        };
        let input = |packing: Option<Packing>,
                     scaled: Option<ElemType>,
                     fallback: ElemType,
                     stated: StoredInput| match (packing, scaled) {
            (Some(_), _) => stated,
            (None, Some(elem)) => StoredInput::plain(elem),
            (None, None) => StoredInput::plain(fallback),
        };
        let lay = |problem: MatmulRoutineProblem, op: MatmulOperand, key: OperandKey| match (
            packings.get(op),
            scaled.get(op),
        ) {
            (None, None) => Some(problem.laid(op, key.float_layout(op)?)),
            _ => Some(problem),
        };
        let alignment = |key: OperandKey, dimensions, scaled: Option<ElemType>, dense| match scaled
        {
            Some(_) => key.stored_piece(dimensions).unwrap_or(dense),
            None => dense,
        };
        let packed = MatmulRoutineProblem::packed(
            self.m_count.saturating_mul(self.batch_count),
            self.n_count,
            self.k_count,
            self.elements.out,
            packings,
        );
        let alignments = MatmulOperands {
            lhs: alignment(self.lhs, [M, K], scaled.lhs, packed.elem_alignments.lhs),
            rhs: alignment(self.rhs, [K, N], scaled.rhs, packed.elem_alignments.rhs),
            out: packed.elem_alignments.out,
        };
        let problem = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: stored_tile(packings.lhs, self.lhs),
                rhs: stored_tile(packings.rhs, self.rhs),
                out: None,
            },
            elements: MatmulOperands {
                lhs: element(packings.lhs, scaled.lhs, self.elements.lhs),
                rhs: element(packings.rhs, scaled.rhs, self.elements.rhs),
                out: self.elements.out,
            },
            inputs: MatmulOperands {
                lhs: input(
                    packings.lhs,
                    scaled.lhs,
                    self.elements.lhs,
                    packed.inputs.lhs,
                ),
                rhs: input(
                    packings.rhs,
                    scaled.rhs,
                    self.elements.rhs,
                    packed.inputs.rhs,
                ),
                out: packed.inputs.out,
            },
            elem_alignments: alignments,
            buffer_alignments: alignments,
            ..packed
        };
        let problem = lay(problem, MatmulOperand::Lhs, self.lhs)?;
        let mut problem = lay(problem, MatmulOperand::Rhs, self.rhs)?;
        apply_line_alignment(&mut problem, MatmulOperand::Lhs, self.lhs);
        apply_line_alignment(&mut problem, MatmulOperand::Rhs, self.rhs);
        Some(problem)
    }
}

fn tile_order_of(meta: &Metadata, kind: OperandKind) -> Option<TileOrder> {
    match kind {
        OperandKind::Quantized(scheme) => TileOrder::of_matrix(&scheme, meta),
        OperandKind::Float => None,
    }
}

fn elem_bytes_of(kind: OperandKind, elem: ElemType, dimensions: [Dimension; 2]) -> Option<usize> {
    match kind {
        OperandKind::Float => Some(elem.size()),
        OperandKind::Quantized(scheme) => {
            StoredTensor::scales_along_element(&scheme, dimensions).map(|scaled| scaled.size())
        }
    }
}

fn along_line_alignment(
    meta: &Metadata,
    dim: Dimension,
    dimensions: [Dimension; 2],
    start: ElemAlignment,
) -> LineAlignment {
    let matmul_layout = match dim == dimensions[0] {
        true => MatmulLayout::Col,
        false => MatmulLayout::Row,
    };
    let buf = matmul_layout.buffer_alignment(meta.shape(), meta.strides());
    LineAlignment::of(buf, start)
}

fn tiles_line_alignment(
    along: Dimension,
    (first, second): (usize, usize),
    dimensions: [Dimension; 2],
    start_bytes: u64,
    start: ElemAlignment,
) -> LineAlignment {
    if start_bytes == 0 {
        return LineAlignment::MAX;
    }
    let run = match along == dimensions[0] {
        true => first,
        false => second,
    };
    match start.admits(run) {
        true => LineAlignment::MAX,
        false => LineAlignment::ONE,
    }
}

fn operand_line_alignment(
    meta: &Metadata,
    kind: OperandKind,
    layout: OperandLayout,
    elem: ElemType,
    dimensions: [Dimension; 2],
    start_bytes: u64,
) -> LineAlignment {
    let Some(elem_bytes) = elem_bytes_of(kind, elem, dimensions) else {
        return LineAlignment::MAX;
    };
    let start = ElemAlignment::at_start(start_bytes, elem_bytes);
    match layout {
        OperandLayout::Along(dim) => along_line_alignment(meta, dim, dimensions, start),
        OperandLayout::Tiles(along, tile, ..) => {
            tiles_line_alignment(along, tile, dimensions, start_bytes, start)
        }
        OperandLayout::Strided => LineAlignment::MAX,
    }
}

fn strip_leading_slab(meta: &Metadata) -> Metadata {
    if meta.shape().len() <= 2 || meta.tiling.is_tiled() {
        return meta.clone();
    }
    Metadata::new(meta.shape()[1..].to_vec(), meta.strides()[1..].to_vec())
}

fn extent_along(layout: OperandLayout, m: usize, n: usize, k: usize) -> Option<usize> {
    let OperandLayout::Along(dim) = layout else {
        return None;
    };
    if dim == M {
        return Some(m);
    }
    if dim == N {
        return Some(n);
    }
    if dim == K {
        return Some(k);
    }
    None
}

fn contiguous_extent_in_meta(
    meta: &Metadata,
    layout: OperandLayout,
    dimensions: [Dimension; 2],
) -> Option<usize> {
    let OperandLayout::Along(dim) = layout else {
        return None;
    };
    let shape = meta.shape();
    let rank = shape.len();
    match dim == dimensions[0] {
        true => Some(shape[rank - 2]),
        false => Some(shape[rank - 1]),
    }
}

fn normalize_operand_alignment(mut key: OperandKey, extent_along_dim: Option<usize>) -> OperandKey {
    if let Some(extent) = extent_along_dim
        && key.line_alignment >= LineAlignment::within_extent_count(extent)
    {
        key.line_alignment = LineAlignment::MAX;
    }
    key
}

fn apply_line_alignment(problem: &mut MatmulRoutineProblem, input: MatmulOperand, key: OperandKey) {
    if key.line_alignment.is_max() || problem.packings().get(input).is_some() {
        return;
    }
    let align = match key.layout {
        OperandLayout::Along(_) => key.line_alignment.to_elem_alignment(),
        OperandLayout::Tiles(..) => ElemAlignment::stored_piece(1),
        OperandLayout::Strided => return,
    };
    problem.buffer_alignments = problem.buffer_alignments.with(input, align);
    if problem.layouts.get(input) == MatmulLayout::Row
        || problem.elem_alignments.get(input) != ElemAlignment::ONE
    {
        problem.elem_alignments = problem.elem_alignments.with(input, align);
    }
}

fn apply_out_alignment(problem: &mut MatmulRoutineProblem, out_alignment: LineAlignment) {
    if out_alignment.is_max() {
        return;
    }
    let align = out_alignment.to_elem_alignment();
    problem.elem_alignments = problem.elem_alignments.with(MatmulOperand::Out, align);
    problem.buffer_alignments = problem.buffer_alignments.with(MatmulOperand::Out, align);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        MatmulCandidate, MatmulPrepared, MatmulRoutineSettings, MatmulWorkspaceCapacity,
    };
    use cubecl::ir::FloatKind;
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn float_key(
        lhs: &Metadata,
        rhs: &Metadata,
        elem: ElemType,
        start: u64,
        out_align: Option<LineAlignment>,
    ) -> MatmulKey {
        MatmulKey::from_metadata(
            elem,
            OperandMetadata {
                meta: lhs,
                kind: OperandKind::Float,
                elem,
                start_bytes: start,
            },
            OperandMetadata {
                meta: rhs,
                kind: OperandKind::Float,
                elem,
                start_bytes: start,
            },
            OperandLayout::Along(N),
            out_align,
            0,
            MatmulDestination::Buffer,
            MatmulReading::AsStored,
            false,
            None,
        )
    }

    #[test]
    fn key_is_idempotent_across_row_and_col_lhs_layouts() {
        let cases = [
            (3, 513, 769, false, false, 0u64, None),
            (4, 1020, 640, false, true, 0u64, None),
            (7, 256, 1, true, false, 0u64, None),
            (5, 128, 2, true, true, 4u64, Some(LineAlignment::ONE)),
            (65, 3072, 5120, true, true, 16u64, Some(LineAlignment::MAX)),
        ];
        for (m, k, n, lhs_col, rhs_col, start, out_align) in cases {
            let lhs = Metadata::new([m, k], if lhs_col { vec![1, m] } else { vec![k, 1] });
            let rhs = Metadata::new([k, n], if rhs_col { vec![1, k] } else { vec![n, 1] });
            let key = float_key(&lhs, &rhs, F16, start, out_align);
            let rep_lhs = Metadata::new(
                [key.m_count, key.k_count],
                if lhs_col {
                    vec![1, key.m_count]
                } else {
                    vec![key.k_count, 1]
                },
            );
            let rep_rhs = Metadata::new(
                [key.k_count, key.n_count],
                if rhs_col {
                    vec![1, key.k_count]
                } else {
                    vec![key.n_count, 1]
                },
            );
            let rekeyed = float_key(&rep_lhs, &rep_rhs, F16, start, out_align);
            assert_eq!(
                rekeyed, key,
                "full key must be idempotent even for col-major LHS ({m}, {k}, {n}, lhs_col={lhs_col})"
            );
        }
    }

    #[test]
    fn zero_extents_are_preserved_not_clamped_to_one() {
        let lhs = Metadata::new([0, 64], [64, 1]);
        let rhs = Metadata::new([64, 128], [128, 1]);
        let key = float_key(&lhs, &rhs, F16, 0, None);
        assert_eq!(key.m_count, 0);
        assert_ne!(key.m_count, 1);
    }

    #[test]
    fn zero_stride_broadcast_is_classified_as_shared() {
        let broadcasted = Metadata::new([4, 64, 128], [0, 128, 1]);
        let distinct = Metadata::new([4, 64, 128], [64 * 128, 128, 1]);
        assert_eq!(
            MatmulBatching::from_metadata(&broadcasted),
            MatmulBatching::Shared
        );
        assert_eq!(
            MatmulBatching::from_metadata(&distinct),
            MatmulBatching::Batched
        );
    }

    /// The races route a float product of at most eight streamed rows and a packed one of at most
    /// thirty-two to the few-rows candidates, and the key keeps every streamed product up to
    /// thirty-two exact.
    #[test]
    fn few_rows_boundaries_keep_their_values() {
        assert_eq!(FLOAT_FEW_ROWS, 8);
        assert_eq!(QUANTIZED_FEW_ROWS, 32);
        assert_eq!(MatmulKey::MAX_EXACT_STREAMED_ROW_COUNT, 32);
    }

    #[test]
    fn streamed_product_preserves_few_rows_boundaries() {
        // 3 * 5 = 15 <= 16 (previously 4 * 8 = 32 > 16!)
        let lhs = Metadata::new([5, 3, 64], [3 * 64, 64, 1]);
        let rhs = Metadata::new([1, 64, 128], [64 * 128, 128, 1]);
        let key = float_key(&lhs, &rhs, F16, 0, None);
        assert_eq!(key.m_count * key.batch_count, 15);
        assert_eq!(key.streamed_rows(), Some(15));
    }

    /// Where the key anchors `m` and `batches` rather than keeping them, the anchored streamed
    /// rows keep the launch's side of both few-rows boundaries: past the exact ceiling, with one
    /// batch under either lhs layout, with the batch count past its cap, and with `m` past its.
    #[test]
    fn anchored_streamed_rows_keep_their_side_of_the_few_rows_boundaries() {
        let rhs = Metadata::new([1, 64, 128], [64 * 128, 128, 1]);
        let lhs = |m: usize, batches: usize, col_major: bool| {
            let strides = match col_major {
                true => [m * 64, 1, m],
                false => [m * 64, 64, 1],
            };
            Metadata::new([batches, m, 64], strides)
        };
        for (m, batches, col_major) in [
            (1, 17, false),
            (1, 33, false),
            (9, 1, false),
            (9, 1, true),
            (17, 1, false),
            (1, 65, false),
            (8193, 1, false),
        ] {
            let key = float_key(&lhs(m, batches, col_major), &rhs, F16, 0, None);
            let rows = key.streamed_rows().expect("the rhs is shared");
            for boundary in [FLOAT_FEW_ROWS, QUANTIZED_FEW_ROWS] {
                assert_eq!(
                    rows <= boundary,
                    m * batches <= boundary,
                    "{m} rows by {batches} batches (col-major: {col_major}) anchor to {} by {} = \
                     {rows}, on the other side of {boundary}",
                    key.m_count,
                    key.batch_count,
                );
            }
        }
    }

    #[test]
    fn distinct_elements_reading_workspace_and_out_layout_separate_keys() {
        let lhs = Metadata::new([32, 64], [64, 1]);
        let rhs = Metadata::new([64, 32], [32, 1]);
        let base = float_key(&lhs, &rhs, F16, 0, None);

        let mixed = MatmulKey::from_metadata(
            F32,
            OperandMetadata {
                meta: &lhs,
                kind: OperandKind::Float,
                elem: F16,
                start_bytes: 0,
            },
            OperandMetadata {
                meta: &rhs,
                kind: OperandKind::Float,
                elem: F16,
                start_bytes: 0,
            },
            OperandLayout::Along(N),
            None,
            0,
            MatmulDestination::Buffer,
            MatmulReading::AsStored,
            false,
            None,
        );
        assert_ne!(base, mixed);

        let tf32 = MatmulKey {
            reading: MatmulReading::RoundedTf32,
            ..base.clone()
        };
        assert_ne!(base, tf32);
        let hw = devices::h100();
        assert_eq!(
            tf32.to_problem(&hw).unwrap().reading,
            MatmulReading::RoundedTf32
        );

        let ws = MatmulKey {
            has_workspace: true,
            ..base.clone()
        };
        assert!(ws.to_problem(&hw).unwrap().workspace.is_some());
        assert!(base.to_problem(&hw).unwrap().workspace.is_none());

        let col_out = MatmulKey {
            out_layout: OperandLayout::Along(M),
            ..base.clone()
        };
        assert_eq!(
            col_out.to_problem(&hw).unwrap().layouts.out,
            MatmulLayout::Col
        );
    }

    #[test]
    fn packed_start_alignment_propagates_to_problem() {
        let lhs = Metadata::new([64, 256], [256, 1]);
        let rhs = Metadata::new([256, 64], [1, 32]);
        let scheme = tile_order::nvfp4_scheme();
        let key = MatmulKey::from_metadata(
            F16,
            OperandMetadata {
                meta: &lhs,
                kind: OperandKind::Float,
                elem: F16,
                start_bytes: 0,
            },
            OperandMetadata {
                meta: &rhs,
                kind: OperandKind::Quantized(scheme),
                elem: F16,
                start_bytes: 4,
            },
            OperandLayout::Along(N),
            None,
            0,
            MatmulDestination::Buffer,
            MatmulReading::AsStored,
            false,
            None,
        );
        assert_eq!(key.rhs.start_alignment.bytes(), 4);
        let problem = key
            .to_problem(&devices::rtx_pro_6000())
            .expect("packed key converts to problem");
        assert_eq!(problem.start_bytes.rhs, 4);
    }

    #[test]
    fn indexed_key_reconstructs_index_and_rejects_unindexed_routines() {
        use crate::kernels::{
            CandidateGroup, MatmulCandidate, MatmulRoutineSettings,
            UnitRegistersMatmulRoutineSettings,
        };
        let hw = devices::rtx_pro_6000();
        let indexed = MatmulKey {
            index: Some(MatmulIndexKey::Slab {
                slab_count: 4,
                grouped: true,
            }),
            ..MatmulKey::dense(
                F16,
                4,
                96,
                128,
                6,
                OperandKey::float(Some(K), MatmulBatching::Batched),
                OperandKey::float(Some(N), MatmulBatching::Shared),
            )
        };
        let problem = indexed
            .to_problem(&hw)
            .expect("indexed key converts to problem");
        assert!(matches!(
            problem.index,
            Some(MatmulIndex::Slab {
                slabs: 4,
                rows: SlabRows::Grouped { .. }
            })
        ));
        let unit = MatmulCandidate::from_settings(
            hw,
            MatmulRoutineSettings::UnitRegisters(UnitRegistersMatmulRoutineSettings::DEFAULT),
            CandidateGroup::Float,
        );
        assert!(
            unit.prepare(&indexed).is_none(),
            "unindexed UnitRegisters must decline an indexed MatmulKey"
        );
    }

    #[test]
    fn to_float_problem_preserves_input_element_bytes_when_output_differs() {
        let lhs = Metadata::new([32, 64], [64, 1]);
        let rhs = Metadata::new([64, 32], [32, 1]);
        let key = MatmulKey::from_metadata(
            F32,
            OperandMetadata {
                meta: &lhs,
                kind: OperandKind::Float,
                elem: F16,
                start_bytes: 0,
            },
            OperandMetadata {
                meta: &rhs,
                kind: OperandKind::Float,
                elem: F16,
                start_bytes: 0,
            },
            OperandLayout::Along(N),
            None,
            0,
            MatmulDestination::Sink,
            MatmulReading::AsStored,
            false,
            None,
        );
        let problem = key.to_float_problem();
        assert_eq!(problem.inputs.lhs, StoredInput::plain(F16));
        assert_eq!(problem.inputs.rhs, StoredInput::plain(F16));
        assert_eq!(problem.inputs.out, StoredInput::plain(F32));
    }

    #[test]
    fn to_packed_problem_preserves_float_input_element_bytes_when_output_differs() {
        let lhs = Metadata::new([64, 256], [256, 1]);
        let rhs = Metadata::new([256, 64], [1, 32]);
        let scheme = tile_order::nvfp4_scheme();
        let key = MatmulKey::from_metadata(
            F32,
            OperandMetadata {
                meta: &lhs,
                kind: OperandKind::Float,
                elem: F16,
                start_bytes: 0,
            },
            OperandMetadata {
                meta: &rhs,
                kind: OperandKind::Quantized(scheme),
                elem: F16,
                start_bytes: 0,
            },
            OperandLayout::Along(N),
            None,
            0,
            MatmulDestination::Sink,
            MatmulReading::AsStored,
            false,
            None,
        );
        let problem = key
            .to_problem(&devices::rtx_pro_6000())
            .expect("packed key converts to problem");
        assert_eq!(problem.inputs.lhs, StoredInput::plain(F16));
        assert_eq!(problem.inputs.out, StoredInput::plain(F32));
    }

    /// The exponent of the highest power of two a swept extent is aligned to.
    const MAX_SWEPT_EXPONENT: usize = 16;

    /// The extent of the dimension a sweep holds: a multiple of every power of two it reaches.
    const ALIGNED_EXTENT_COUNT: usize = 1 << MAX_SWEPT_EXPONENT;

    /// The odd factor of every swept extent, so that `ODD_FACTOR << power` is aligned to exactly
    /// `2^power`.
    const ODD_FACTOR: usize = 3;

    /// A product swept along one dimension: the dimension's name, the key's ceiling for it, and
    /// the product at `ODD_FACTOR << power` for every power up to `MAX_SWEPT_EXPONENT`, where
    /// that product holds whole scale blocks.
    type Sweep = (&'static str, usize, Vec<Option<MatmulRoutineProblem>>);

    /// Every listed setting that serves a packed product at some swept `k` serves one aligned to
    /// a power of two the key keeps, and likewise along `n`, on every device: two products the
    /// key gives one key share every power of two up to the ceilings, so every routine serves
    /// both or neither only while the alignment it needs lies within them.
    ///
    /// A case is one setting on one device, at one row count and one format pairing with a packed
    /// input, swept along one dimension. It is exercised where the setting serves the product
    /// aligned to the key's ceiling or one aligned past it, and skipped where it serves neither,
    /// so that no ceiling decides what it serves; a swept product that is not whole scale blocks
    /// counts as one it does not serve.
    #[test]
    fn every_setting_serves_packed_products_at_an_alignment_the_key_keeps() {
        // Each device sweeps on a thread of its own: one after another, they take about a minute.
        let sweeps: Vec<(usize, usize, Vec<String>)> = std::thread::scope(|scope| {
            let sweeping: Vec<_> = swept_devices()
                .into_iter()
                .map(|(device, hw)| scope.spawn(move || sweep_device(device, &hw)))
                .collect();
            sweeping
                .into_iter()
                .map(|sweep| {
                    sweep
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect()
        });
        let exercised_count: usize = sweeps.iter().map(|(exercised, ..)| exercised).sum();
        let skipped_count: usize = sweeps.iter().map(|(_, skipped, _)| skipped).sum();
        let past_ceiling: Vec<&str> = sweeps
            .iter()
            .flat_map(|(.., past)| past)
            .map(String::as_str)
            .collect();
        assert!(
            exercised_count > 0,
            "no case was exercised: all {skipped_count} skipped, serving neither the swept \
             packed product aligned to the key's ceiling nor one aligned past it"
        );
        assert!(
            past_ceiling.is_empty(),
            "{} cases serve a packed product only aligned past the key's ceilings \
             (k {}, n {}):\n{}",
            past_ceiling.len(),
            MatmulKey::MAX_PACKED_K_ALIGN_COUNT,
            MatmulKey::MAX_PACKED_N_ALIGN_COUNT,
            past_ceiling.join("\n")
        );
    }

    #[derive(Clone, Copy)]
    enum SweepFormat {
        Float(ElemType),
        Codes(&'static str, QuantValue, u8, ScaleDtype, bool),
    }

    impl SweepFormat {
        fn to_name(self) -> String {
            match self {
                Self::Float(element) => format!("{element}"),
                Self::Codes(name, ..) => name.to_string(),
            }
        }

        fn scheme(self, input: MatmulOperand) -> Option<QuantScheme> {
            let Self::Codes(_, value, block, scale, global) = self else {
                return None;
            };
            let (block, store) = match input {
                MatmulOperand::Lhs => (vec![1, block], QuantStore::PackedU32(0)),
                _ => (vec![block, 1], QuantStore::PackedU32(1)),
            };
            let scheme = QuantScheme::new(value, store);
            let blocks = BlockScale::per_block(block, scale);
            Some(match global {
                true => scheme.with_levels([blocks, BlockScale::per_tensor(ScaleDtype::F32)]),
                false => scheme.with_levels([blocks]),
            })
        }
    }

    const SWEEP_ROWS: [usize; 2] = [1, 512];

    fn sweep_pairings() -> Vec<(SweepFormat, SweepFormat)> {
        let codes = [
            SweepFormat::Codes("q8", QuantValue::Q8S, 32, ScaleDtype::F32, false),
            SweepFormat::Codes("q4", QuantValue::Q4S, 32, ScaleDtype::F32, false),
            SweepFormat::Codes("nvfp4", QuantValue::E2M1, 16, ScaleDtype::UE4M3, true),
            SweepFormat::Codes("mxfp4", QuantValue::E2M1, 32, ScaleDtype::UE8M0, false),
            SweepFormat::Codes("mxfp8", QuantValue::E4M3, 32, ScaleDtype::UE8M0, false),
        ];
        let mut pairs = Vec::new();
        for element in [F16, ElemType::Float(FloatKind::BF16)] {
            let float = SweepFormat::Float(element);
            pairs.extend(codes.map(|weight| (float, weight)));
        }
        for activation in codes {
            pairs.extend(codes.map(|weight| (activation, weight)));
        }
        pairs
    }

    fn sweep_product(
        rows: usize,
        activation: SweepFormat,
        weight: SweepFormat,
        k: usize,
        n: usize,
    ) -> MatmulRoutineProblem {
        let element = match activation {
            SweepFormat::Float(e) => e,
            SweepFormat::Codes(..) => F16,
        };
        let pack = |fmt: SweepFormat, operand: MatmulOperand| -> Option<Packing> {
            let scheme = fmt.scheme(operand)?;
            let op = Operand::of_scheme(&scheme, K, operand.dimensions())?;
            Some(Packing {
                operand: op,
                scheme,
            })
        };
        MatmulRoutineProblem::packed(
            rows,
            n,
            k,
            element,
            MatmulOperands {
                lhs: pack(activation, MatmulOperand::Lhs),
                rhs: pack(weight, MatmulOperand::Rhs),
                out: None,
            },
        )
        .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED)
    }

    /// The cases on `hw`, which `device` names: how many are exercised, how many are skipped, and
    /// a line for each exercised case whose setting serves only past the key's ceiling.
    fn sweep_device(device: &str, hw: &Hardware) -> (usize, usize, Vec<String>) {
        let settings: Vec<MatmulRoutineSettings> = MatmulCandidate::list(hw)
            .into_iter()
            .map(|c| c.settings())
            .collect();
        let mut within_count = 0;
        let mut skipped_count = 0;
        let mut past_ceiling = Vec::new();
        for rows in SWEEP_ROWS {
            for (activation, weight) in sweep_pairings() {
                let Some(sweeps) = sweeps(rows, activation, weight) else {
                    continue;
                };
                for &setting in &settings {
                    for (dimension, ceiling, sweep) in &sweeps {
                        match served_alignment(hw, setting, sweep, *ceiling) {
                            None => skipped_count += 1,
                            Some(None) => within_count += 1,
                            Some(Some(power)) => past_ceiling.push(format!(
                                "{device} · {rows} rows · {} × {}: {setting} \
                                 first serves {dimension} = {ODD_FACTOR} × 2^{power}",
                                activation.to_name(),
                                weight.to_name()
                            )),
                        }
                    }
                }
            }
        }
        (
            within_count + past_ceiling.len(),
            skipped_count,
            past_ceiling,
        )
    }

    /// Every device fixture as it stands, plus Blackwell offering the block-scaled and NVFP4
    /// instructions.
    fn swept_devices() -> Vec<(&'static str, Hardware)> {
        vec![
            ("strix_halo()", devices::strix_halo()),
            ("wgpu_no_subgroups()", devices::wgpu_no_subgroups()),
            ("rdna_range()", devices::rdna_range()),
            ("cdna_wave64()", devices::cdna_wave64()),
            ("m2_pro()", devices::m2_pro()),
            ("h100()", devices::h100()),
            ("rtx_pro_6000()", devices::rtx_pro_6000()),
            ("cpu_12()", devices::cpu_12()),
            (
                "offering_block_scaled(rtx_pro_6000())",
                devices::offering_block_scaled(devices::without_matrix_instructions(
                    devices::rtx_pro_6000(),
                )),
            ),
            (
                "offering_nvfp4(rtx_pro_6000())",
                devices::offering_nvfp4(devices::without_matrix_instructions(
                    devices::rtx_pro_6000(),
                )),
            ),
        ]
    }

    /// `rows` rows of `activation` against `weight`, swept along `k` and along `n`, the
    /// other dimension at `ALIGNED_EXTENT_COUNT`. `None` for a product with no packed input, which
    /// the ceilings do not cover.
    fn sweeps(rows: usize, activation: SweepFormat, weight: SweepFormat) -> Option<[Sweep; 2]> {
        let aligned = sweep_product(
            rows,
            activation,
            weight,
            ALIGNED_EXTENT_COUNT,
            ALIGNED_EXTENT_COUNT,
        );
        if aligned.packings() == MatmulOperands::all(None) {
            return None;
        }
        let sweep = |extents: fn(usize) -> (usize, usize)| -> Vec<Option<MatmulRoutineProblem>> {
            (0..=MAX_SWEPT_EXPONENT)
                .map(|power| {
                    let (k, n) = extents(ODD_FACTOR << power);
                    let problem = sweep_product(rows, activation, weight, k, n);
                    holds_whole_blocks(&problem, [(K, k), (N, n)]).then_some(problem)
                })
                .collect()
        };
        Some([
            (
                "k",
                MatmulKey::MAX_PACKED_K_ALIGN_COUNT,
                sweep(|k| (k, ALIGNED_EXTENT_COUNT)),
            ),
            (
                "n",
                MatmulKey::MAX_PACKED_N_ALIGN_COUNT,
                sweep(|n| (ALIGNED_EXTENT_COUNT, n)),
            ),
        ])
    }

    /// Whether each of `extents` is a whole number of the blocks every packed input of `problem`
    /// is scaled in along it, as a packed tensor's extents are and as the routines assume.
    fn holds_whole_blocks(
        problem: &MatmulRoutineProblem,
        extents: [(Dimension, usize); 2],
    ) -> bool {
        let packings = problem.packings();
        [packings.lhs, packings.rhs]
            .into_iter()
            .flatten()
            .all(|packing| {
                extents.iter().all(|&(dimension, extent)| {
                    packing
                        .operand
                        .scale(dimension)
                        .is_none_or(|block| extent.is_multiple_of(block))
                })
            })
    }

    /// What `setting` makes of `sweep`: `Some(None)` where it serves a product aligned to at most
    /// `ceiling`, `Some(Some(power))` where it serves one only past it, the first aligned to
    /// `2^power`, and `None` where it serves neither the product aligned to `ceiling` nor one
    /// aligned past it, so that no ceiling decides what it serves.
    fn served_alignment(
        hw: &Hardware,
        setting: MatmulRoutineSettings,
        sweep: &[Option<MatmulRoutineProblem>],
        ceiling: usize,
    ) -> Option<Option<usize>> {
        let serves = |power: &usize| {
            sweep
                .get(*power)
                .and_then(Option::as_ref)
                .is_some_and(|problem| MatmulPrepared::prepare(hw, problem, setting).is_ok())
        };
        let highest_within = ceiling.ilog2() as usize;
        if serves(&highest_within) {
            return Some(None);
        }
        let first_past = (highest_within + 1..sweep.len()).find(serves)?;
        // The products below the ceiling decide only a setting that serves one past it.
        let within = (0..highest_within).any(|power| serves(&power));
        Some((!within).then_some(first_past))
    }

    #[test]
    fn tiled_row_packed_lhs_reconstructs_tile_order_packing() {
        use cubek_std::devices;
        use cubek_std::layout::tile_order::nvfp4_row_scheme;

        let hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
        let lhs = OperandKey {
            kind: OperandKind::Quantized(nvfp4_row_scheme()),
            layout: OperandLayout::Tiles(
                K,
                (16, 128),
                TileWords::RowByRow,
                TileStrips::Staggered {
                    transaction_bits: hw.transaction_bytes() * 8,
                },
            ),
            ..OperandKey::float(Some(K), MatmulBatching::Shared)
        };
        let packing = lhs
            .packing([M, K], &hw)
            .expect("tiled row-packed NVFP4 lhs must reconstruct packing")
            .expect("NVFP4 lhs is packed");
        assert!(packing.operand.tile_order().is_some());
    }
}
