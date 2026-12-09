//! How a product is told apart from another, for a caller that measures the routines — and what
//! the key states of a product that a caller's candidate list is ordered against.
//!
//! The key is a description of the *problem* — what the operands are, how big they are, how they
//! are laid out — so it lives beside the plans rather than beside the autotunes that consume it. A
//! caller builds the autotunes; it is the kernels that know what makes two products the same
//! product, and the fused matmul reads the unfused autotune's election under this key too.
//!
//! [`MatmulShape`] is the second half: the key read as extents, and how a cube's output block
//! covers them ([`GridCoverage`]). It reads the key alone because the key is the whole of what
//! cubecl hands a priority function.

use crate::kernels::MatmulRoutineProblem;
use crate::kernels::select::problem::{MatmulProblem, OperandKind};
use crate::kernels::tensor::StoredTensor;
use cubecl::ir::ElemType;
use cubecl::tile::Dimension;
use cubecl::tile::layout::ElemAlignment;
use cubecl::{self as cubecl, AutotuneKey};
use cubek_microkernel::matmul::{
    MatmulDimensions, MatmulLayout, MatmulOperand, MatmulOperands, MatmulStoredTile,
};
use cubek_std::layout::stored::StoredInput;
use serde::{Deserialize, Serialize};

use cubecl::zspace::metadata::Metadata;

use cubek_std::layout::contiguous;

use cubecl::ir::UIntKind;
use cubecl::tile::layout::Stagger;
use cubek_std::Hardware;
use cubek_std::layout;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::layout::tile_order::{TileOrder, TileWords};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::tune_key::{KeyedExtent, LineAlignment};

/// One input as the key tells problems apart: what it is, how it lies, and whether its batches
/// read one matrix.
///
/// The scheme is part of the identity because it decides what each candidate actually reads: a
/// q4 and a q8 input of the same shape are different problems with different winners. So is the
/// layout: two problems of identical shape whose operands are laid out differently are different
/// problems, and sharing a record between them would hand one of them the other's winner. The
/// production rhs is `[n, k]` behind a `[k, n]` view — contiguous along `K` — and its artifact
/// form is contiguous along `N`; the plane shuffle reads the two in opposite orders. The
/// backward's products arrive with the left-hand side transposed, which the engine serves by its
/// strides, and a strided or broadcast view is a third thing again: one the kernels stage through
/// a copy or decline.
#[derive(Hash, Eq, PartialEq, Clone, Copy, Serialize, Deserialize)]
pub struct OperandKey {
    pub kind: OperandKind,
    pub layout: OperandLayout,
    pub batching: MatmulBatching,
    /// The roles a packed weight's columns are read in ([`TileOrder::roles`]): a weight laid in
    /// pairs lies apart from one laid as one matrix, and a kernel that reads one may decline the
    /// other. Stored only where the columns are read in pairs, so a key stored before the roles
    /// were reads as one matrix.
    #[serde(default, skip_serializing_if = "OperandKey::is_single")]
    pub roles: ColumnRoles,
    /// Widest power-of-two vector width admitted by the operand's buffer layout and start offset,
    /// capped at [`LineAlignment::MAX_LANE_COUNT`]. Stored only when narrower than
    /// [`LineAlignment::MAX`], so an aligned operand prints and serializes without it.
    #[serde(default, skip_serializing_if = "LineAlignment::is_max")]
    pub line_alignment: LineAlignment,
}

/// Formats an optional `OperandKey` field only when `include` is true.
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

/// An autotune record is named by the key's [`Debug`]: single-matrix roles and maximal line
/// alignment are omitted so aligned single-role operands format concisely.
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
        key.finish()
    }
}

/// What makes two products want the same kernel.
///
/// Every extent (`m`, `n`, `k`, `batches`) is bucketed logarithmically into power-of-two octaves so
/// variable-length workloads take `O(log N)` distinct keys rather than one per length. Along `k`
/// and `n`, each representative also encodes exact power-of-two divisibility up to the alignment
/// ceiling every routine's vector widths and admission predicates read (`KeyedExtent::ceil_pow2`),
/// so calls sharing a key bind at the same vector widths and admit the same routines. Along `m`
/// and `batches`, buckets are capped at `8192` and `64`; any narrower alignment of a column-major
/// lhs, a pitched buffer, or an unaligned start offset is carried by [`OperandKey::line_alignment`]
/// or `out_alignment`.
///
/// **The family anchors, not the derive.** cubecl's anchor attribute scales its base by the
/// autotune level, and that level is set for how close to the roofline a round may stop; under it
/// a 64-row product would key as 87. A caller's candidate list prioritizes its candidates and
/// proves its duplicates from the launch each prepares for the key's shape, so the bucket's
/// representative has to be a shape the derivation tiles the way it tiles the shapes inside the
/// bucket — deterministic at every level.
#[derive(Hash, Eq, PartialEq, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct MatmulTuneKey {
    /// The element the product is written in, the lhs's or the one a packed lhs
    /// stands for: it decides the vector widths, whether a staged routine can reach a tensor-core
    /// leaf, and what the memory-bound kernels accumulate from.
    elem: ElemType,
    /// Reduction length, bucketed logarithmically while preserving alignment.
    k: usize,
    /// Output width, bucketed logarithmically while preserving alignment.
    pub n: usize,
    /// Rows, anchored to the power of two above them — see [`anchored`](Self::anchored).
    pub m: usize,
    /// Broadcast batches, anchored the same way. Whether each input's batches read one matrix
    /// is its own ([`OperandKey`]): two products of one shape differ there in what they move and
    /// in which kernels serve them, a shared input read once for every batch, a batched one once
    /// per batch.
    batches: usize,
    lhs: OperandKey,
    rhs: OperandKey,
    /// Output buffer alignment when a caller-supplied destination is aligned more narrowly than
    /// `n`'s own power-of-two divisibility; [`LineAlignment::MAX`] otherwise.
    #[serde(default, skip_serializing_if = "LineAlignment::is_max")]
    out_alignment: LineAlignment,
}

impl core::fmt::Debug for MatmulTuneKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut key = f.debug_struct("MatmulTuneKey");
        key.field("elem", &self.elem)
            .field("k", &self.k)
            .field("n", &self.n)
            .field("m", &self.m)
            .field("batches", &self.batches)
            .field("lhs", &self.lhs)
            .field("rhs", &self.rhs);
        debug_optional_field(
            &mut key,
            "out_alignment",
            &self.out_alignment,
            !self.out_alignment.is_max(),
        );
        key.finish()
    }
}

/// How an operand lies in its buffer, as a key tells two products apart: two of one shape laid
/// out differently are read differently, and want different winners.
///
/// An autotune record is named by the key's [`Debug`], and `Dimension`'s own prints the index it
/// wraps, `Dimension(0)` where a reader wants `M`. So a layout prints the same letter
/// [`dimension_name`](cubek_std::matmul_dimensions::dimension_name) gives the printed space.
#[derive(Hash, Eq, PartialEq, Clone, Copy, Serialize, Deserialize)]
pub enum OperandLayout {
    /// Contiguous along this dimension: a row or a col view.
    Along(Dimension),
    /// Contiguous along neither dimension: a strided or broadcast view, read one element at a time.
    Strided,
    /// Contiguous along this dimension inside tiles of these extents over the operand's two
    /// dimensions, the tiles' words lying as the order says and their strips as the strips say: a
    /// buffer stored a tile at a time. One of one value a tile is [`Along`](Self::Along). A float
    /// buffer's tiles, and a packed one's laid row by row, are a row's run a tile row; a packed
    /// one's laid block by block are not, and a kernel may decline one where it reads the other.
    Tiles(Dimension, (usize, usize), TileWords, TileStrips),
}

/// How a packed operand's strips of tiles lie in its buffer ([`TileOrder::stagger`]): what a key
/// holds of the order beyond its tile and its words, so the problem a packed key describes is the
/// one its tensors state ([`MatmulTuneKey::packed_problem`]).
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, Serialize, Deserialize)]
pub enum TileStrips {
    /// Each strip right after the one before it.
    BackToBack,
    /// Each strip an odd number of memory transactions of `transaction_bits` after the one
    /// before it.
    Staggered {
        /// Bits one memory transaction moves.
        transaction_bits: usize,
    },
}

impl TileStrips {
    /// How the strips of a matrix stored in `order` lie.
    pub fn of(order: TileOrder) -> Self {
        order
            .stagger()
            .map_or(Self::BackToBack, |stagger| Self::Staggered {
                transaction_bits: stagger.transaction_bits(),
            })
    }

    /// `order` with its strips laid as these are, or `None` where a transaction holds no whole
    /// number of the order's values.
    pub fn laid(self, order: TileOrder) -> Option<TileOrder> {
        match self {
            Self::BackToBack => Some(order),
            Self::Staggered { transaction_bits } => {
                Some(order.staggered(Stagger::new(transaction_bits, u8::BITS as usize)?))
            }
        }
    }
}

impl OperandLayout {
    /// Contiguous along `dimension`, or strided where there is none.
    pub fn along(dimension: Option<Dimension>) -> Self {
        dimension.map_or(Self::Strided, Self::Along)
    }

    /// How an operand over `dimensions` lies, `meta` its metadata and `kind` what it is: the
    /// dimension it is contiguous along, the tile it is stored in, the order the tile's words lie
    /// in and how its strips are laid, so a winner elected on one layout is never served to
    /// another, which its kernel may decline.
    pub fn of(meta: &Metadata, kind: OperandKind, dimensions: [Dimension; 2]) -> Self {
        Self::in_order(meta, tile_order_of(meta, kind), dimensions)
    }

    /// As [`of`](Self::of), the order the operand's tiles lie in, where they do, read off already.
    fn in_order(meta: &Metadata, order: Option<TileOrder>, dimensions: [Dimension; 2]) -> Self {
        let words = order.map_or(TileWords::RowByRow, TileOrder::words);
        let strips = order.map_or(TileStrips::BackToBack, TileStrips::of);
        match (contiguous(meta, dimensions), layout::tile(meta)) {
            (None, _) => Self::Strided,
            (Some(dimension), (1, 1)) => Self::Along(dimension),
            (Some(dimension), tile) => Self::Tiles(dimension, tile, words, strips),
        }
    }

    /// The dimension the operand is read along: the one it is contiguous along, or the one its
    /// stored pieces run along; `None` for a strided one.
    pub fn dimension(self) -> Option<Dimension> {
        match self {
            Self::Along(dimension) | Self::Tiles(dimension, ..) => Some(dimension),
            Self::Strided => None,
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
                // Row by row and back to back are the tiles every key named before the order and
                // the strips did.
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

impl MatmulTuneKey {
    /// Maximum anchored bucket for `m`.
    const MAX_M_BUCKET_COUNT: usize = 8192;
    /// Maximum anchored bucket for `batches`.
    const MAX_BATCH_BUCKET_COUNT: usize = 64;
    /// Divisibility ceiling along `k` for packed products, covering every packed routine's stage
    /// depth, block-scale grouping, and plane/cube shuffle unit distribution.
    const MAX_PACKED_K_ALIGN_COUNT: usize = 8192;
    /// Divisibility ceiling along `n` for packed products, covering every packed routine's read
    /// width, paired-role stage columns, and plane shuffle column grouping.
    const MAX_PACKED_N_ALIGN_COUNT: usize = 4096;

    /// Constructs the logarithmic, admission-preserving key of `lhs · rhs` written in `out_elem`,
    /// where each input carries `(metadata, kind, element, start_bytes)` and `out_alignment`
    /// records any caller-supplied destination alignment.
    ///
    /// # Assumptions
    ///
    /// - Both operands have valid logical shapes of matching rank `>= 2`.
    ///
    /// # Guarantees
    ///
    /// - Every extent (`m`, `n`, `k`, `batches`) takes `O(log N)` distinct values.
    /// - `out_alignment` and each operand's `line_alignment` normalize to [`LineAlignment::MAX`]
    ///   whenever no narrower than the alignment already implied by the bucketed extent.
    ///
    /// # Panics
    ///
    /// - If either operand's tiling does not describe its rank, or (in debug builds) if operand
    ///   ranks differ.
    pub fn of(
        out_elem: ElemType,
        (lhs_meta, lhs_kind, lhs_elem, lhs_start_bytes): (&Metadata, OperandKind, ElemType, u64),
        (rhs_meta, rhs_kind, rhs_elem, rhs_start_bytes): (&Metadata, OperandKind, ElemType, u64),
        out_alignment: Option<LineAlignment>,
    ) -> Self {
        let logical = |meta: &Metadata| {
            meta.logical_shape()
                .expect("a tensor's tiling describes its own rank")
        };
        let (lhs_shape, rhs_shape) = (logical(lhs_meta), logical(rhs_meta));
        debug_assert_eq!(
            lhs_shape.rank(),
            rhs_shape.rank(),
            "the batch dims are read pairwise off operands of one rank"
        );
        let MatmulProblem {
            m, k, n, batches, ..
        } = MatmulProblem::new((&lhs_shape, lhs_kind), (&rhs_shape, rhs_kind));
        let lhs_raw = OperandKey::with_start(
            lhs_meta,
            lhs_kind,
            lhs_elem,
            MatmulOperand::Lhs.dimensions(),
            MatmulBatching::new(&lhs_shape.as_slice()[..lhs_shape.rank() - 2]),
            lhs_start_bytes,
        );
        let rhs_raw = OperandKey::with_start(
            rhs_meta,
            rhs_kind,
            rhs_elem,
            MatmulOperand::Rhs.dimensions(),
            MatmulBatching::new(&rhs_shape.as_slice()[..rhs_shape.rank() - 2]),
            rhs_start_bytes,
        );
        let is_packed = matches!(lhs_kind, OperandKind::Quantized(_))
            || matches!(rhs_kind, OperandKind::Quantized(_));
        let has_pairs = lhs_raw.roles == ColumnRoles::Pairs || rhs_raw.roles == ColumnRoles::Pairs;
        let max_k_align = match is_packed {
            true => Self::MAX_PACKED_K_ALIGN_COUNT,
            false => LineAlignment::MAX_LANE_COUNT,
        };
        let max_n_align = match (is_packed, has_pairs) {
            (true, _) => Self::MAX_PACKED_N_ALIGN_COUNT,
            (false, true) => 2 * LineAlignment::MAX_LANE_COUNT,
            (false, false) => LineAlignment::MAX_LANE_COUNT,
        };
        let k_key = KeyedExtent::ceil_pow2(k, max_k_align).extent_count();
        let n_key = KeyedExtent::ceil_pow2(n, max_n_align).extent_count();
        let m_key = Self::anchored(m, Self::MAX_M_BUCKET_COUNT);
        let batches_key = Self::anchored(batches, Self::MAX_BATCH_BUCKET_COUNT);
        let lhs =
            normalize_operand_alignment(lhs_raw, extent_along(lhs_raw.layout, m_key, n_key, k_key));
        let rhs =
            normalize_operand_alignment(rhs_raw, extent_along(rhs_raw.layout, m_key, n_key, k_key));
        let out_align = match out_alignment {
            Some(align) if align < LineAlignment::within_extent_count(n_key) => align,
            _ => LineAlignment::MAX,
        };
        Self::new(
            out_elem,
            k_key,
            n_key,
            m_key,
            batches_key,
            lhs,
            rhs,
            out_align,
        )
    }

    /// Whether either input is packed: what a candidate that reads packed inputs as stored serves,
    /// and one that reads float inputs declines, since a shape alone does not say how an input is
    /// stored.
    pub fn is_packed(&self) -> bool {
        [self.lhs.kind, self.rhs.kind]
            .iter()
            .any(|kind| matches!(kind, OperandKind::Quantized(_)))
    }

    /// The problem a packed key describes on `hw`: the one the tensors it was read off state
    /// ([`MatmulTensors::problem`](crate::kernels::MatmulTensors::problem)), each packed input
    /// read as its scheme, its layout and its strips say, an input of 8-bit floats under scales
    /// constant along the contraction read as those floats, aligned to the piece it is stored in
    /// ([`OperandKey::stored_piece`]), a float input dense in the key's element and laid as the
    /// key says, the batches merged into the rows. `None` for a key with no packed input, a packed
    /// input no read takes as stated, or a float input stored in tiles
    /// ([`OperandKey::float_layout`]).
    pub fn packed_problem(&self, hw: &Hardware) -> Option<MatmulRoutineProblem> {
        if !self.is_packed() {
            return None;
        }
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
        let stored_tile = |packing: Option<Packing>| {
            let order = packing?.operand.tile_order()?;
            let (columns, rows) = order.tile();
            (order.words() == TileWords::RowByRow).then_some(MatmulStoredTile { rows, columns })
        };
        let element = |packing: Option<Packing>, scaled: Option<ElemType>| match packing {
            Some(_) => MatmulRoutineProblem::PACKED,
            None => scaled.unwrap_or(self.elem),
        };
        let input = |scaled: Option<ElemType>, stated: StoredInput| {
            scaled.map_or(stated, StoredInput::plain)
        };
        let lay = |problem: MatmulRoutineProblem, input: MatmulOperand, key: OperandKey| match (
            packings.get(input),
            scaled.get(input),
        ) {
            (None, None) => Some(problem.laid(input, key.float_layout(input)?)),
            _ => Some(problem),
        };
        let alignment = |key: OperandKey, dimensions, scaled: Option<ElemType>, dense| match scaled
        {
            Some(_) => key.stored_piece(dimensions).unwrap_or(dense),
            None => dense,
        };
        let packed = MatmulRoutineProblem::packed(
            self.m * self.batches.max(1),
            self.n,
            self.k,
            self.elem,
            packings,
        );
        let alignments = MatmulOperands {
            lhs: alignment(self.lhs, [M, K], scaled.lhs, packed.elem_alignments.lhs),
            rhs: alignment(self.rhs, [K, N], scaled.rhs, packed.elem_alignments.rhs),
            out: packed.elem_alignments.out,
        };
        let problem = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: stored_tile(packings.lhs),
                rhs: stored_tile(packings.rhs),
                out: None,
            },
            elements: MatmulOperands {
                lhs: element(packings.lhs, scaled.lhs),
                rhs: element(packings.rhs, scaled.rhs),
                out: self.elem,
            },
            inputs: MatmulOperands {
                lhs: input(scaled.lhs, packed.inputs.lhs),
                rhs: input(scaled.rhs, packed.inputs.rhs),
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
        apply_out_alignment(&mut problem, self.out_alignment);
        Some(problem)
    }

    /// The problem this key describes, as a candidate list prioritizes against it.
    pub fn shape(&self) -> MatmulShape {
        MatmulShape {
            m: self.m,
            n: self.n,
            k: self.k,
            batch: self.batches.max(1),
            elem: self.elem,
            lhs: self.lhs,
            rhs: self.rhs,
            out_alignment: self.out_alignment,
        }
    }

    /// The power of two at or above `extent`, capped at `max`: the bucket a free
    /// dimension is keyed by, so a record stands for the range under its representative
    /// and the representative is a shape every block tiles.
    pub fn anchored(extent: usize, max: usize) -> usize {
        KeyedExtent::ceil_pow2_capped(extent, max, 1).extent_count()
    }
}

/// The problem as a candidate list prioritizes a candidate against it: the
/// extents, the element, and each input as the key states it.
///
/// Read off the key and nothing else, because two problems sharing a key share
/// a tuning record — a priority that separated them would plan one round and
/// persist it for both. So `m` and `batch` are the key's *anchored* values, one
/// bucket standing for the range around it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatmulShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    /// Broadcast batches, `1` when unbatched. Work the grid carries **whole**:
    /// a batch dimension is never spent on planes, so it multiplies the cubes a
    /// block leaves rather than changing their shape.
    pub batch: usize,
    pub elem: ElemType,
    pub lhs: OperandKey,
    /// The rhs, the dimension it is contiguous along deciding which dimension a memory-bound
    /// kernel's instances follow.
    pub rhs: OperandKey,
    /// Output buffer alignment when narrower than `n`'s own divisibility.
    pub out_alignment: LineAlignment,
}

/// The tile order a packed operand of `kind`, stated by `meta`, is stored in, where it is.
fn tile_order_of(meta: &Metadata, kind: OperandKind) -> Option<TileOrder> {
    match kind {
        OperandKind::Quantized(scheme) => TileOrder::of_matrix(&scheme, meta),
        _ => None,
    }
}

impl OperandKey {
    /// The key of an operand of `kind` stated by `meta` over `dimensions`, batched as `batching`
    /// says, assuming a zero start offset and normalizing [`line_alignment`](Self::line_alignment)
    /// against `meta`'s own contiguous extent.
    ///
    /// # Assumptions
    ///
    /// - `meta` has rank `>= 2`.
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

    /// As [`of`](Self::of), also accounting for `start_bytes` in `elem` without normalizing
    /// [`line_alignment`](Self::line_alignment) against a bucketed extent.
    ///
    /// # Assumptions
    ///
    /// - `meta` has rank `>= 2` and `elem` matches the operand's stored float element when `kind`
    ///   is [`OperandKind::Float`].
    ///
    /// # Guarantees
    ///
    /// - Records the exact buffer + start [`LineAlignment`] for float and scaled-8-bit operands,
    ///   and [`LineAlignment::MAX`] for packed and strided operands.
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
        }
    }

    /// How this input is stored, over `dimensions` as the product names them (`[M, K]` for the
    /// lhs, `[K, N]` for the rhs), read `hw`'s loads at a time: `Some(None)` for a float input
    /// and for one read as its 8-bit floats ([`scales_along_element`](Self::scales_along_element)),
    /// `None` for a packed one no read takes as the key states it.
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
                // Tile order states a matrix `[k, rows]`: an `[m, k]` input states its tile
                // swapped, as it states its metadata.
                let (tile, across) = match dimensions {
                    [K, across] => (tile, across),
                    [across, _] => ((tile.1, tile.0), across),
                };
                let order = strips
                    .laid(TileOrder::laid(&scheme, words, tile)?)?
                    .in_roles(self.roles);
                let word = ElemType::UInt(UIntKind::U32);
                operand.in_tile_order(order, across, hw.load_values(word))?
            }
            OperandLayout::Along(_) | OperandLayout::Strided => operand,
        };
        Some(Some(Packing { operand, scheme }))
    }

    /// How this key lays `input`, a float input: in rows where it is contiguous along the second
    /// of the dimensions the product names it by, in columns along the first, strided along
    /// neither. `None` for one stored in tiles, which no dense layout states.
    pub fn float_layout(self, input: MatmulOperand) -> Option<MatmulLayout> {
        let [first, second] = input.dims().map(|dim| MatmulDimensions::MNK.of(dim));
        match self.layout {
            OperandLayout::Along(dimension) if dimension == second => Some(MatmulLayout::Row),
            OperandLayout::Along(dimension) if dimension == first => Some(MatmulLayout::Col),
            OperandLayout::Along(_) | OperandLayout::Tiles(..) => None,
            OperandLayout::Strided => Some(MatmulLayout::Strided),
        }
    }

    /// A float input contiguous along `dimension`, strided where it names none, batched as
    /// `batching` says, at maximal line alignment.
    pub fn float(dimension: Option<Dimension>, batching: MatmulBatching) -> Self {
        Self {
            kind: OperandKind::Float,
            layout: OperandLayout::along(dimension),
            batching,
            roles: ColumnRoles::Single,
            line_alignment: LineAlignment::MAX,
        }
    }
}

impl OperandKey {
    /// Whether `roles` are one matrix's, which a key does not store.
    fn is_single(roles: &ColumnRoles) -> bool {
        *roles == ColumnRoles::Single
    }

    /// The 8-bit float this input is read as, over `dimensions` as the product names them, where
    /// it is one under scales constant along the contraction: read as its values, as a float
    /// input is, never as packed words ([`StoredTensor::scales_along_element`]).
    ///
    /// # Assumptions
    ///
    /// `dimensions` is the order the key states the input in: `[M, K]` for the lhs, `[K, N]` for
    /// the rhs.
    pub(crate) fn scales_along_element(self, dimensions: [Dimension; 2]) -> Option<ElemType> {
        let OperandKind::Quantized(scheme) = self.kind else {
            return None;
        };
        StoredTensor::scales_along_element(&scheme, dimensions)
    }

    /// The pieces a reader takes this input's values in, over `dimensions` as the product names
    /// them, where it is stored in tiles: a tile's run along the dimension it is contiguous along.
    /// `None` where it lies in rows.
    ///
    /// # Assumptions
    ///
    /// `dimensions` is the order the key states the input in: `[M, K]` for the lhs, `[K, N]` for
    /// the rhs. Each tile is stored whole along that dimension, in one piece: the key holds a tile's
    /// extents, not how its values are nested inside it, and a reader takes a tile nested finer in
    /// finer pieces. A key that breaks this states a coarser alignment than its launch reads, so a
    /// prediction misplaces a candidate; nothing it computes changes.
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
}

/// Element byte size used to measure `start_bytes` alignment for `kind`, or `None` for packed
/// word operands whose buffer alignment is governed by their packing scheme.
fn elem_bytes_of(kind: OperandKind, elem: ElemType, dimensions: [Dimension; 2]) -> Option<usize> {
    match kind {
        OperandKind::Float => Some(elem.size()),
        OperandKind::Quantized(scheme) => {
            StoredTensor::scales_along_element(&scheme, dimensions).map(|scaled| scaled.size())
        }
    }
}

/// Line alignment of a contiguous operand laid along `dim` over `dimensions`.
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

/// Line alignment of a storage-tiled operand: [`LineAlignment::MAX`] when `start` admits its
/// stored piece run (preserving `Widths::Exactly`), [`LineAlignment::ONE`] otherwise.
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

/// Computes an operand's [`LineAlignment`] from its metadata, kind, layout, and start offset.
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

/// Bucketed extent along the dimension `layout` is contiguous along, if any.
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

/// Logical extent of `meta` along the dimension `layout` is contiguous along, if any.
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

/// Normalizes `key.line_alignment` to [`LineAlignment::MAX`] when it is no narrower than the
/// divisibility already implied by `extent_along_dim`.
fn normalize_operand_alignment(mut key: OperandKey, extent_along_dim: Option<usize>) -> OperandKey {
    if let Some(extent) = extent_along_dim
        && key.line_alignment >= LineAlignment::within_extent_count(extent)
    {
        key.line_alignment = LineAlignment::MAX;
    }
    key
}

/// Applies `key.line_alignment` onto `problem` when narrower than [`LineAlignment::MAX`],
/// preserving `Widths::Exactly` stored-piece alignments when downgraded to [`LineAlignment::ONE`].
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

/// Applies `out_alignment` onto `problem`'s output alignments when narrower than
/// [`LineAlignment::MAX`].
fn apply_out_alignment(problem: &mut MatmulRoutineProblem, out_alignment: LineAlignment) {
    if out_alignment.is_max() {
        return;
    }
    let align = out_alignment.to_elem_alignment();
    problem.elem_alignments = problem.elem_alignments.with(MatmulOperand::Out, align);
    problem.buffer_alignments = problem.buffer_alignments.with(MatmulOperand::Out, align);
}

/// Whether an operand's batches read one matrix. A batch count alone does not say: a projection
/// of a batched lhs and a product of batched operands count the same batches, and only the
/// first can merge them into rows against one rhs.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, Serialize, Deserialize)]
pub enum MatmulBatching {
    /// Every batch reads its one matrix, so the batches are more rows against it.
    Shared,
    /// It holds a matrix per batch.
    Batched,
}

impl MatmulBatching {
    /// The batching of an operand whose leading dims are `batch_dims`: shared where they hold one
    /// matrix, as an operand broadcast along them does.
    pub fn new(batch_dims: &[usize]) -> Self {
        match batch_dims.iter().product::<usize>() {
            1 => Self::Shared,
            _ => Self::Batched,
        }
    }
}

/// What one cube of a candidate covers: its output block, and how deep one
/// step of its `K` walk runs. The currency every priority statement is arithmetic
/// over, and the one thing a candidate has to say about itself before a problem
/// arrives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CubeBlock {
    pub m: usize,
    pub n: usize,
    /// Elements of the reduction one step of the walk contracts. The whole of
    /// `k` where the walk is one pass.
    pub k: usize,
}

/// How a grid of one candidate's cubes covers a product: whether a **candidate's
/// cuts are cuts this problem affords**.
///
/// Not a property of the problem alone — a block that tiles one product masks
/// another — and every arm is arithmetic over the extents and the block. How
/// much a masked cube or a lone one *costs* is a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridCoverage {
    /// One cube covers the whole product: the grid is the batch and nothing
    /// else, so no device spreads this candidate over more than one worker per
    /// batch.
    Whole,
    /// The block hangs off an output dimension, and the grid pays for the share of
    /// every cube that falls outside the problem.
    Masked,
    /// The block tiles both output dimensions: every cube it distributes is full.
    Tiled,
}

impl MatmulShape {
    /// Output elements the product covers — the work a grid is cut from.
    pub fn work(&self) -> usize {
        self.m * self.n * self.batch
    }

    /// Cubes a grid of `block` holds: whole blocks along each output dimension,
    /// partial ones counted, and the batch riding on top.
    pub fn cubes(&self, block: CubeBlock) -> usize {
        self.m.div_ceil(block.m.max(1)) * self.n.div_ceil(block.n.max(1)) * self.batch
    }

    /// Output elements that grid **covers**, masking included — what the
    /// device pays for, against [`work`](Self::work), which is what it gets.
    pub fn covered(&self, block: CubeBlock) -> usize {
        self.cubes(block) * block.m.max(1) * block.n.max(1)
    }

    /// How a grid of `block` cubes covers this product. The arms are
    /// ordered by how much they take away and the first that holds is the coverage:
    /// a block covering the product has no second cube to be masked against.
    pub fn coverage(&self, block: CubeBlock) -> GridCoverage {
        let (block_m, block_n) = (block.m.max(1), block.n.max(1));
        if block_m >= self.m && block_n >= self.n {
            return GridCoverage::Whole;
        }
        match self.m.is_multiple_of(block_m) && self.n.is_multiple_of(block_n) {
            true => GridCoverage::Tiled,
            false => GridCoverage::Masked,
        }
    }
}

/// The problem a tuning **key** describes: dense operands of the key's element, the batch held by
/// the output, and by each input unless the key says it is shared, the output row-major and each
/// input contiguous along the dimension the key names. A col input, its buffer the view's
/// transpose, is read where it lies ([`MatmulTensors`](crate::kernels::MatmulTensors)), so its
/// widths are its own; an input the key names no dimension for, a strided view, is aligned to one
/// element.
impl From<&MatmulShape> for MatmulRoutineProblem {
    fn from(shape: &MatmulShape) -> Self {
        let held = |batching| match batching {
            MatmulBatching::Shared => 1,
            MatmulBatching::Batched => shape.batch,
        };
        let mut problem = Self {
            batches: (shape.batch > 1)
                .then_some(shape.batch)
                .into_iter()
                .collect(),
            batches_held: MatmulOperands {
                lhs: held(shape.lhs.batching),
                rhs: held(shape.rhs.batching),
                out: shape.batch,
            },
            ..Self::dense(shape.m, shape.n, shape.k, shape.elem)
                .laid(
                    MatmulOperand::Lhs,
                    MatmulLayout::along(shape.lhs.layout.dimension(), MatmulOperand::Lhs),
                )
                .laid(
                    MatmulOperand::Rhs,
                    MatmulLayout::along(shape.rhs.layout.dimension(), MatmulOperand::Rhs),
                )
        };
        apply_line_alignment(&mut problem, MatmulOperand::Lhs, shape.lhs);
        apply_line_alignment(&mut problem, MatmulOperand::Rhs, shape.rhs);
        apply_out_alignment(&mut problem, shape.out_alignment);
        problem
    }
}

/// The key of `lhs · rhs` in `elem`, each input its metadata, read as its logical shape, and what
/// it is.
pub fn create_key(
    elem: ElemType,
    (lhs_meta, lhs_kind): (&Metadata, OperandKind),
    (rhs_meta, rhs_kind): (&Metadata, OperandKind),
) -> MatmulTuneKey {
    MatmulTuneKey::of(
        elem,
        (lhs_meta, lhs_kind, elem, 0),
        (rhs_meta, rhs_kind, elem, 0),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;
    use cubecl::quant::scheme::QuantScheme;
    use cubek_std::layout::tile_order;
    use cubek_std::matmul_dimensions::{K, N};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// A free dimension keys by the power of two above it, whatever the autotune
    /// level: the priority and the plan-time proof read the key's `m`, and a
    /// bucket represented by 87 rows would derive blocks nothing at 64 rows
    /// runs.
    #[test]
    fn a_free_dimension_keys_by_the_power_of_two_above_it() {
        assert_eq!(MatmulTuneKey::anchored(1, 8192), 1);
        assert_eq!(MatmulTuneKey::anchored(64, 8192), 64);
        assert_eq!(MatmulTuneKey::anchored(65, 8192), 128);
        assert_eq!(MatmulTuneKey::anchored(100_000, 8192), 8192);
        assert_eq!(MatmulTuneKey::anchored(0, 64), 1);
    }

    /// A float input is laid as its key says: in rows along the second of its dimensions, in
    /// columns along the first, strided along neither, and stated by no dense layout in tiles.
    #[test]
    fn a_float_input_is_laid_as_its_key_says() {
        let laid = |layout, input| {
            OperandKey {
                layout,
                ..OperandKey::float(None, MatmulBatching::Shared)
            }
            .float_layout(input)
        };
        let (lhs, rhs) = (MatmulOperand::Lhs, MatmulOperand::Rhs);
        assert_eq!(laid(OperandLayout::Along(K), lhs), Some(MatmulLayout::Row));
        assert_eq!(laid(OperandLayout::Along(M), lhs), Some(MatmulLayout::Col));
        assert_eq!(laid(OperandLayout::Along(N), rhs), Some(MatmulLayout::Row));
        assert_eq!(laid(OperandLayout::Along(K), rhs), Some(MatmulLayout::Col));
        assert_eq!(
            laid(OperandLayout::Strided, lhs),
            Some(MatmulLayout::Strided)
        );
        let tiles = OperandLayout::Tiles(K, (8, 8), TileWords::RowByRow, TileStrips::BackToBack);
        assert_eq!(laid(tiles, rhs), None);
    }

    /// An input broadcast along the batch dims is shared, however many batches the other one
    /// holds; one holding a matrix per batch is batched.
    #[test]
    fn an_input_is_shared_where_its_batch_dims_hold_one_matrix() {
        assert_eq!(MatmulBatching::new(&[]), MatmulBatching::Shared);
        assert_eq!(MatmulBatching::new(&[1, 1]), MatmulBatching::Shared);
        assert_eq!(MatmulBatching::new(&[4]), MatmulBatching::Batched);
        assert_eq!(MatmulBatching::new(&[1, 8]), MatmulBatching::Batched);
    }

    /// The keys of a decode projection against a float col rhs and against a q4 rhs
    /// packed along `k`, as they stand: a key is what a saved autotune is looked up by, so a change
    /// that moves one re-tunes every machine, and is made on purpose or not at all.
    #[test]
    fn a_projections_keys_are_pinned() {
        use cubecl::quant::scheme::{BlockScale, QuantStore, QuantValue, ScaleDtype};
        let (m, k, n) = (4, 256, 64);
        let lhs = Metadata::new([m, k], vec![k, 1]);
        let col = Metadata::new([k, n], vec![1, k]);
        let q4 = QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_levels([BlockScale::per_block(vec![32, 1], ScaleDtype::F16)])
            .with_store(QuantStore::PackedU32(1));
        let packed = Metadata::new([k, n], vec![1, k / 8]);
        let key = |rhs: &Metadata, kind| {
            format!(
                "{:?}",
                create_key(F16, (&lhs, OperandKind::Float), (rhs, kind))
            )
        };
        assert_eq!(
            key(&col, OperandKind::Float),
            "MatmulTuneKey { elem: Float(F16), k: 256, n: 64, m: 4, batches: 1, lhs: OperandKey { kind: Float, layout: K, batching: Shared }, rhs: OperandKey { kind: Float, layout: K, batching: Shared } }"
        );
        assert_eq!(
            key(&packed, OperandKind::Quantized(q4)),
            "MatmulTuneKey { elem: Float(F16), k: 256, n: 64, m: 4, batches: 1, lhs: OperandKey { kind: Float, layout: K, batching: Shared }, rhs: OperandKey { kind: Quantized(QuantScheme { value: Q4S, store: PackedU32(1), levels: [Some(BlockScale { size: BlockSize { extents: [Values(1), Values(32), Values(1), Values(1), Values(1)], rest: Values(1) }, dtype: F16 }), None, None, None] }), layout: K, batching: Shared } }"
        );
    }

    /// An NVFP4 weight laid in pairs keys apart from one laid as one matrix, so a winner elected on
    /// one is never served the other, and its problem reads it in pairs.
    #[test]
    fn a_weight_laid_in_pairs_keys_by_its_roles() {
        let scheme = tile_order::nvfp4_scheme();
        let order = TileOrder::laid(&scheme, TileWords::RowByRow, (64, 8))
            .expect("NVFP4 is tile order")
            .for_matrix(256, 48);
        let key = |roles: ColumnRoles| {
            let laid = order.in_roles(roles);
            let matrix = tile_order::matrix_values(&laid.kernel_values_read(256, (N, 48), 4));
            OperandKey::of(
                &matrix,
                OperandKind::Quantized(scheme),
                [K, N],
                MatmulBatching::Shared,
            )
        };
        let (single, pairs) = (key(ColumnRoles::Single), key(ColumnRoles::Pairs));
        assert_eq!(single.layout, pairs.layout);
        assert_eq!(pairs.roles, ColumnRoles::Pairs);
        assert_ne!(single, pairs);
        assert!(!format!("{single:?}").contains("roles"));
        assert!(format!("{pairs:?}").contains("roles: Pairs"));
        let read = |key: OperandKey| {
            let packing = key.packing([K, N], &cubek_std::devices::rtx_pro_6000());
            packing
                .flatten()
                .and_then(|packing| packing.operand.tile_order())
        };
        assert_eq!(read(pairs).map(TileOrder::roles), Some(ColumnRoles::Pairs));
        assert_eq!(
            read(single).map(TileOrder::roles),
            Some(ColumnRoles::Single)
        );
    }

    /// A key of `m` rows of an E4M3 lhs under a scale a row, laid as `layout`, against a q4 rhs
    /// packed along `k`.
    fn fp8_lhs_key(layout: OperandLayout) -> MatmulTuneKey {
        use cubecl::quant::scheme::{BlockScale, QuantStore, QuantValue, ScaleDtype};
        let q4 = QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_levels([BlockScale::per_block(vec![32, 1], ScaleDtype::F16)])
            .with_store(QuantStore::PackedU32(1));
        MatmulTuneKey {
            elem: F16,
            k: 256,
            n: 64,
            m: 64,
            batches: 1,
            lhs: OperandKey {
                kind: OperandKind::Quantized(QuantScheme::fp8_per_row()),
                layout,
                batching: MatmulBatching::Shared,
                roles: ColumnRoles::Single,
                line_alignment: LineAlignment::MAX,
            },
            rhs: OperandKey {
                kind: OperandKind::Quantized(q4),
                layout: OperandLayout::Along(K),
                batching: MatmulBatching::Shared,
                roles: ColumnRoles::Single,
                line_alignment: LineAlignment::MAX,
            },
            out_alignment: LineAlignment::MAX,
        }
    }

    /// An lhs of 8-bit floats under a scale a row, in rows, is read as those floats in dense
    /// rows, as the launch states it, never as packed words.
    #[test]
    fn an_8_bit_float_lhs_in_rows_is_read_as_its_floats() {
        let key = fp8_lhs_key(OperandLayout::Along(K));
        let problem = key
            .packed_problem(&cubek_std::devices::strix_halo())
            .expect("an fp8 lhs in rows states a problem");
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        assert_eq!(problem.elements.lhs, e4m3);
        assert_eq!(problem.inputs.lhs, StoredInput::plain(e4m3));
        assert_eq!(
            problem.elem_alignments.lhs,
            ElemAlignment::dense_rows(key.k)
        );
    }

    /// An lhs of 8-bit floats stored in tiles is read as those floats, aligned to its tile's run
    /// along `k`, as the launch reads a storage-tiled buffer.
    #[test]
    fn an_8_bit_float_lhs_in_tiles_is_aligned_to_its_tile_run() {
        let tiles = OperandLayout::Tiles(K, (16, 32), TileWords::RowByRow, TileStrips::BackToBack);
        let problem = fp8_lhs_key(tiles)
            .packed_problem(&cubek_std::devices::strix_halo())
            .expect("a tiled fp8 lhs states a problem");
        assert_eq!(problem.elem_alignments.lhs, ElemAlignment::stored_piece(32));
    }

    /// NVFP4 of 256 by 24 in tiles whose words lie as `words` says, its layout as a key reads it.
    fn in_tiles(words: TileWords) -> OperandLayout {
        let scheme = tile_order::nvfp4_scheme();
        let order = TileOrder::laid(&scheme, words, (64, 8)).expect("NVFP4 is tile order");
        let matrix = tile_order::matrix_values(&order.kernel_values_read(256, (N, 24), 4));
        OperandLayout::of(&matrix, OperandKind::Quantized(scheme), [K, N])
    }

    /// A packed matrix in tiles keys by its tile and the order of its words.
    #[test]
    fn a_packed_matrix_laid_row_by_row_keys_by_its_tile() {
        assert_eq!(
            in_tiles(TileWords::RowByRow),
            OperandLayout::Tiles(K, (64, 8), TileWords::RowByRow, TileStrips::BackToBack)
        );
    }

    /// A winner elected on tiles laid row by row is never served block by block ones.
    #[test]
    fn a_packed_matrix_laid_block_by_block_keys_by_its_words() {
        assert_eq!(
            in_tiles(TileWords::BlockByBlock),
            OperandLayout::Tiles(K, (64, 8), TileWords::BlockByBlock, TileStrips::BackToBack)
        );
    }

    /// The layout of a float `[256, 24]` at `strides`.
    fn float(strides: [usize; 2]) -> OperandLayout {
        OperandLayout::of(
            &Metadata::new([256, 24], strides),
            OperandKind::Float,
            [K, N],
        )
    }

    #[test]
    fn a_col_matrix_keys_by_the_dimension_it_is_contiguous_along() {
        assert_eq!(float([1, 256]), OperandLayout::Along(K));
    }

    #[test]
    fn a_matrix_contiguous_along_no_dimension_keys_as_strided() {
        assert_eq!(float([48, 2]), OperandLayout::Strided);
    }

    /// Sweeping `k` and `n` over thousands of lengths produces `O(log N)` distinct keys for both
    /// float and packed products.
    #[test]
    fn k_and_n_take_logarithmic_distinct_keys() {
        use std::collections::HashSet;

        let mut float_k = HashSet::new();
        let mut float_n = HashSet::new();
        for extent in 1..=4096 {
            let lhs = Metadata::new([4, extent], vec![extent, 1]);
            let rhs = Metadata::new([extent, 128], vec![128, 1]);
            float_k.insert(create_key(
                F16,
                (&lhs, OperandKind::Float),
                (&rhs, OperandKind::Float),
            ));

            let lhs = Metadata::new([4, 128], vec![128, 1]);
            let rhs = Metadata::new([128, extent], vec![extent, 1]);
            float_n.insert(create_key(
                F16,
                (&lhs, OperandKind::Float),
                (&rhs, OperandKind::Float),
            ));
        }
        assert!(
            float_k.len() <= 100,
            "float k keys should be O(log N), got {}",
            float_k.len()
        );
        assert!(
            float_n.len() <= 100,
            "float n keys should be O(log N), got {}",
            float_n.len()
        );

        let scheme = tile_order::nvfp4_scheme();
        let mut packed_k = HashSet::new();
        for k in (32..=4096).step_by(32) {
            let lhs = Metadata::new([4, k], vec![k, 1]);
            let rhs = Metadata::new([k, 512], vec![1, k / 8]);
            packed_k.insert(create_key(
                F16,
                (&lhs, OperandKind::Float),
                (&rhs, OperandKind::Quantized(scheme)),
            ));
        }
        assert!(
            packed_k.len() <= 80,
            "packed k keys should be O(log N), got {}",
            packed_k.len()
        );
    }

    /// Keying a product's representative shape produces the same key again, for row, col,
    /// pitched, unaligned-start, and destination-aligned float products.
    #[test]
    fn matmul_tune_key_is_idempotent_across_layouts() {
        let cases = [
            (3, 513, 769, false, false, 0u64, None),
            (4, 1020, 640, false, true, 0u64, None),
            (7, 256, 1, true, false, 0u64, None),
            (5, 128, 2, true, true, 4u64, Some(LineAlignment::ONE)),
            (65, 3072, 5120, false, true, 16u64, Some(LineAlignment::MAX)),
        ];
        for (m, k, n, lhs_col, rhs_col, start, out_align) in cases {
            let lhs_strides = match lhs_col {
                true => vec![1, m],
                false => vec![k, 1],
            };
            let rhs_strides = match rhs_col {
                true => vec![1, k],
                false => vec![n, 1],
            };
            let lhs = Metadata::new([m, k], lhs_strides);
            let rhs = Metadata::new([k, n], rhs_strides);
            let key = MatmulTuneKey::of(
                F16,
                (&lhs, OperandKind::Float, F16, start),
                (&rhs, OperandKind::Float, F16, start),
                out_align,
            );
            let shape = key.shape();
            let rep_lhs_strides = match lhs_col {
                true => vec![1, shape.m],
                false => vec![shape.k, 1],
            };
            let rep_rhs_strides = match rhs_col {
                true => vec![1, shape.k],
                false => vec![shape.n, 1],
            };
            let rep_lhs = Metadata::new([shape.m, shape.k], rep_lhs_strides);
            let rep_rhs = Metadata::new([shape.k, shape.n], rep_rhs_strides);
            let rekeyed = MatmulTuneKey::of(
                shape.elem,
                (&rep_lhs, OperandKind::Float, shape.elem, start),
                (&rep_rhs, OperandKind::Float, shape.elem, start),
                out_align,
            );
            assert_eq!(rekeyed.k, key.k, "k not idempotent for ({m}, {k}, {n})");
            assert_eq!(rekeyed.n, key.n, "n not idempotent for ({m}, {k}, {n})");
            assert_eq!(rekeyed.m, key.m, "m not idempotent for ({m}, {k}, {n})");
            assert_eq!(
                rekeyed.batches, key.batches,
                "batches not idempotent for ({m}, {k}, {n})"
            );
            assert_eq!(
                rekeyed.out_alignment, key.out_alignment,
                "out_alignment not idempotent for ({m}, {k}, {n})"
            );
            if !lhs_col {
                assert_eq!(rekeyed, key, "full key not idempotent for ({m}, {k}, {n})");
            }
        }
    }

    /// Dense unpitched float operands normalize their line alignment to `MAX` even when their
    /// contiguous extent is smaller than 64, matching `OperandKey::float` and omitting
    /// `line_alignment` from `Debug`; a pitched or unaligned operand prints `line_alignment`.
    #[test]
    fn dense_operand_normalizes_line_alignment_and_pitched_prints_it() {
        let dense = OperandKey::of(
            &Metadata::new([64, 48], [48, 1]),
            OperandKind::Float,
            [K, N],
            MatmulBatching::Shared,
        );
        assert_eq!(dense, OperandKey::float(Some(N), MatmulBatching::Shared));
        assert!(!format!("{dense:?}").contains("line_alignment"));

        let pitched = OperandKey::of(
            &Metadata::new([64, 64], [68, 1]),
            OperandKind::Float,
            [K, N],
            MatmulBatching::Shared,
        );
        assert_eq!(pitched.line_alignment.lane_count(), 4);
        assert!(format!("{pitched:?}").contains("line_alignment"));
    }

    /// Tiled 8-bit `scales_along_element` operands keep their `Widths::Exactly` stored-piece
    /// alignment when `start_bytes` admits the tile run, and downgrade to `ONE` when it does not.
    #[test]
    fn tiled_fp8_start_bytes_preserves_or_downgrades_stored_piece() {
        let tiles = OperandLayout::Tiles(K, (16, 32), TileWords::RowByRow, TileStrips::BackToBack);
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let aligned_start = tiles_line_alignment(
            K,
            (16, 128),
            [M, K],
            128,
            ElemAlignment::at_start(128, e4m3.size()),
        );
        assert_eq!(aligned_start, LineAlignment::MAX);

        let unaligned_start = tiles_line_alignment(
            K,
            (16, 32),
            [M, K],
            1,
            ElemAlignment::at_start(1, e4m3.size()),
        );
        assert_eq!(unaligned_start, LineAlignment::ONE);

        let mut key = fp8_lhs_key(tiles);
        key.lhs.line_alignment = unaligned_start;
        let problem = key
            .packed_problem(&cubek_std::devices::strix_halo())
            .expect("a tiled fp8 lhs states a problem");
        assert_eq!(problem.elem_alignments.lhs, ElemAlignment::stored_piece(1));
    }

    /// A narrowed destination alignment applies only to the output, leaving `n` and `rhs`
    /// alignments intact for both float and packed products.
    #[test]
    fn out_alignment_narrows_only_output() {
        let lhs = Metadata::new([64, 256], vec![256, 1]);
        let rhs = Metadata::new([256, 64], vec![64, 1]);
        let key = MatmulTuneKey::of(
            F16,
            (&lhs, OperandKind::Float, F16, 0),
            (&rhs, OperandKind::Float, F16, 0),
            Some(LineAlignment::ONE),
        );
        assert_eq!(key.n, 64);
        let problem = MatmulRoutineProblem::from(&key.shape());
        assert_eq!(problem.elem_alignments.rhs, ElemAlignment::dense_rows(64));
        assert_eq!(problem.elem_alignments.out, ElemAlignment::ONE);
        assert!(format!("{key:?}").contains("out_alignment"));
    }
}
