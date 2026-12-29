//! Zero-allocation 128-bit structural digest encoder ([`DigestEncoder`]) for
//! [`Composable::describe`](super::Composable::describe).

use cubecl::ir::{ComplexKind, ElemType, FloatKind, IntKind, UIntKind};
use cubecl::quant::scheme::{
    BlockExtent, BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype,
};
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Monoid, Semiring};
use cubek_std::algebra::Algebra;
use cubek_std::band::{BandAnchor, BandVisibility};
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::OuterScaleSpread;
use cubek_std::operand::{
    NearestResampleMode, OperandBindingSpec, ProjectionKind, ResampleAxis, ResampleMode, TensorId,
    WindowDirection,
};
use cubek_std::tensor::Placement;

use crate::digest::DigestHasher;
use crate::problem::{DomainTransformKind, MapOp};

const TAG_DIM: u64 = 1;
const TAG_DYNAMIC: u64 = 2;
const TAG_INPUT: u64 = 3;
const TAG_ROLES: u64 = 4;
const TAG_PROJ_DIRECT: u64 = 5;
const TAG_PROJ_SHIFTED: u64 = 6;
const TAG_PROJ_INDEXED: u64 = 7;
const TAG_PROJ_SLABBED: u64 = 8;
const TAG_PROJ_PAGED: u64 = 9;
const TAG_PROJ_WINDOWED: u64 = 10;
const TAG_PROJ_RESAMPLED: u64 = 11;
const TAG_MAP_COMPACT: u64 = 12;
const TAG_MAP: u64 = 13;
const TAG_MAP_INTO: u64 = 14;
const TAG_REDUCE: u64 = 15;
const TAG_REDUCE_INTO: u64 = 16;
const TAG_REDUCE_INDEXED: u64 = 17;
const TAG_CONTRACT: u64 = 18;
const TAG_OUTPUT: u64 = 19;
const TAG_BINDING_PLAIN: u64 = 20;
const TAG_BINDING_FULL: u64 = 21;
const TAG_DOMAIN_TRANSFORM: u64 = 22;
const TAG_DOMAIN_TRANSFORM_PAIR: u64 = 23;
const TAG_PROJ_RUN_DELIMITED: u64 = 24;

const MAP_OP_QUANTIZE_TO: u64 = 14;
const NO_START_OFFSET: u64 = 0;
const UNIT_ELEMENT_BYTES: usize = 1;

/// Completed zero-allocation 128-bit structural encoding of a [`Composable`](super::Composable)
/// call.
pub struct EncodedDigest {
    /// Lower 64-bit streaming lane of the problem's canonical token stream.
    pub state_lo: u64,
    /// Upper 64-bit streaming lane of the problem's canonical token stream.
    pub state_hi: u64,
    /// Number of canonical tokens streamed into the digest.
    pub word_count: u32,
    /// `true` when the description contained an uncacheable semiring outside inline encoding.
    pub uncacheable: bool,
    /// Early decline recorded directly during [`Composable::describe`](super::Composable::describe).
    pub early_decline: Option<Decline>,
}

/// Streams a [`Composable::describe`](super::Composable::describe) invocation directly into a
/// compact 128-bit register-resident [`DigestHasher`] with zero heap allocations.
pub struct DigestEncoder {
    hasher: DigestHasher,
    word_count: u32,
    next_tensor_id: u16,
    uncacheable: bool,
    early_decline: Option<Decline>,
}

impl DigestEncoder {
    /// Creates an empty register-sized digest encoder.
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            hasher: DigestHasher::new(),
            word_count: 0,
            next_tensor_id: 0,
            uncacheable: false,
            early_decline: None,
        }
    }

    /// Consumes this encoder and returns its raw streaming lane state, word count, cacheability
    /// flag, and any early decline.
    #[inline(always)]
    pub fn encode_finish(self) -> EncodedDigest {
        let (state_lo, state_hi) = self.hasher.into_state();
        EncodedDigest {
            state_lo,
            state_hi,
            word_count: self.word_count,
            uncacheable: self.uncacheable,
            early_decline: self.early_decline,
        }
    }

    /// Records a coordinate-space dimension and its extent.
    #[inline(always)]
    pub fn record_dim(&mut self, dim: Dimension, extent: usize) {
        self.push_word(pack_tag_u16(TAG_DIM, u16::from(dim.0)));
        self.push_word(extent as u64);
    }

    /// Records dimensions whose extents vary at runtime.
    #[inline(always)]
    pub fn record_dynamic(&mut self, dims: &[Dimension]) {
        self.push_dims(TAG_DYNAMIC, dims);
    }

    /// Allocates and encodes an external input operand over `dims`.
    #[inline(always)]
    pub fn record_input(&mut self, dims: &[Dimension]) -> TensorId {
        self.push_dims(TAG_INPUT, dims);
        self.alloc_id()
    }

    /// Records column roles for operand `id`.
    #[inline(always)]
    pub fn record_roles(&mut self, id: TensorId, roles: ColumnRoles) {
        self.push_tag_pair(TAG_ROLES, id.index() as u16, roles as u16);
    }

    /// Records a [`ProjectionKind`] for operand `id`.
    #[inline]
    pub fn record_projection(&mut self, id: TensorId, projection: &ProjectionKind) {
        let tid = id.index() as u16;
        match projection {
            ProjectionKind::Direct => self.push_word(pack_tag_u16(TAG_PROJ_DIRECT, tid)),
            ProjectionKind::Shifted { offset_input } => {
                self.push_tag_id_pair(TAG_PROJ_SHIFTED, id, *offset_input);
            }
            ProjectionKind::Indexed { table_input } => {
                self.push_tag_id_pair(TAG_PROJ_INDEXED, id, *table_input);
            }
            ProjectionKind::Slabbed {
                table_input,
                slab_dim,
            } => self.push_tag_id_pair_word(
                TAG_PROJ_SLABBED,
                id,
                *table_input,
                u64::from(slab_dim.0),
            ),
            ProjectionKind::RunDelimited {
                ends_input,
                run_dim,
                // `total_extent_count` sizes the launch grid (never the compiled blueprint), so
                // the host stage cache distinguishes different total run counts while sharing one
                // compiled blueprint across dynamic extents.
                total_extent_count,
            } => {
                self.push_tag_id_pair_word(
                    TAG_PROJ_RUN_DELIMITED,
                    id,
                    *ends_input,
                    u64::from(run_dim.0),
                );
                self.push_word(total_extent_count.map_or(0u64, |count| (count as u64) + 1));
            }
            ProjectionKind::Paged {
                page_table_input,
                page_size_count,
            } => self.push_tag_id_pair_word(
                TAG_PROJ_PAGED,
                id,
                *page_table_input,
                *page_size_count as u64,
            ),
            ProjectionKind::Windowed {
                stride_counts,
                dilation_counts,
                padding_counts,
                direction,
                is_phased,
            } => self.record_windowed_projection(
                id,
                stride_counts,
                dilation_counts,
                padding_counts,
                *direction,
                *is_phased,
            ),
            ProjectionKind::Resampled { mode, axes } => {
                self.record_resampled_projection(id, *mode, axes)
            }
        }
    }

    /// Records a 2-D or N-D windowed projection without allocating a `Vec`.
    #[inline(always)]
    pub fn record_windowed_projection(
        &mut self,
        id: TensorId,
        stride_counts: &[usize],
        dilation_counts: &[usize],
        padding_counts: &[usize],
        direction: WindowDirection,
        is_phased: bool,
    ) {
        let dir_bit = match direction {
            WindowDirection::Forward => 0u64,
            WindowDirection::Gradient => 1u64,
        };
        let flags = dir_bit | (u64::from(is_phased) << 1);
        self.push_word(
            pack_tag_u16_u16(
                TAG_PROJ_WINDOWED,
                id.index() as u16,
                stride_counts.len() as u16,
            ) | ((dilation_counts.len() as u64) << 40)
                | ((padding_counts.len() as u64) << 50)
                | (flags << 60),
        );
        for &value in stride_counts
            .iter()
            .chain(dilation_counts)
            .chain(padding_counts)
        {
            self.push_word(value as u64);
        }
    }

    /// Records a resampled projection without allocating a `Vec`.
    #[inline(always)]
    pub fn record_resampled_projection(
        &mut self,
        id: TensorId,
        mode: ResampleMode,
        axes: &[ResampleAxis],
    ) {
        let mode_code = encode_resample_mode(mode);
        self.push_word(
            pack_tag_u16_u16(TAG_PROJ_RESAMPLED, id.index() as u16, axes.len() as u16)
                | (mode_code << 40),
        );
        for axis in axes {
            self.push_word(axis.rational.scale as u64);
            self.push_word(axis.rational.offset as u64);
            self.push_word(axis.rational.divisor as u64);
            self.push_word(axis.source_extent_count as u64);
        }
    }

    /// Records a pointwise [`MapOp`] node and allocates its output id.
    #[inline(always)]
    pub fn record_map(&mut self, op: MapOp, inputs: &[TensorId]) -> TensorId {
        if let Some(code) = compact_map_op(op)
            && inputs.len() <= 2
        {
            let in0 = inputs.first().map_or(0u64, |id| id.index() as u64);
            let in1 = inputs.get(1).map_or(0u64, |id| id.index() as u64);
            self.push_word(
                TAG_MAP_COMPACT
                    | (code << 8)
                    | ((inputs.len() as u64) << 16)
                    | (in0 << 24)
                    | (in1 << 40),
            );
            return self.alloc_id();
        }
        self.push_word(pack_tag_u16(TAG_MAP, inputs.len() as u16));
        self.push_map_tail(op, inputs);
        self.alloc_id()
    }

    /// Records a pointwise [`MapOp`] node with explicit output dimensions and allocates its output
    /// id.
    #[inline(always)]
    pub fn record_map_into(
        &mut self,
        op: MapOp,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> TensorId {
        self.push_tag_pair(TAG_MAP_INTO, inputs.len() as u16, out_dims.len() as u16);
        self.push_map_tail(op, inputs);
        self.push_packed_u16(out_dims, |dim| u64::from(dim.0));
        self.alloc_id()
    }

    /// Records a reduction node and allocates its output id.
    #[inline(always)]
    pub fn record_reduce(
        &mut self,
        input: TensorId,
        algebra: Algebra,
        dims: &[Dimension],
    ) -> TensorId {
        let header = pack_tag_u16_u16(TAG_REDUCE, input.index() as u16, dims.len() as u16)
            | (encode_algebra(algebra) << 40);
        match *dims {
            [single] => self.push_word(header | (u64::from(single.0) << 48)),
            _ => self.push_header_and_dims(header, dims),
        }
        self.alloc_id()
    }

    /// Records a reduction node with explicit output dimensions and optional runtime `k`.
    #[inline(always)]
    pub fn record_reduce_into(
        &mut self,
        input: TensorId,
        algebra: Algebra,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) -> TensorId {
        self.push_reduce_with_out_dims(TAG_REDUCE_INTO, input, algebra, dims, out_dims, runtime_k);
        self.alloc_id()
    }

    /// Records a two-output `(values, indices)` reduction node and allocates both output ids.
    #[inline(always)]
    pub fn record_reduce_indexed(
        &mut self,
        input: TensorId,
        algebra: Algebra,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) -> (TensorId, TensorId) {
        self.push_reduce_with_out_dims(
            TAG_REDUCE_INDEXED,
            input,
            algebra,
            dims,
            out_dims,
            runtime_k,
        );
        (self.alloc_id(), self.alloc_id())
    }

    /// Records a contraction node and allocates its output id.
    #[inline(always)]
    pub fn record_contract(
        &mut self,
        lhs: TensorId,
        rhs: TensorId,
        semiring: Semiring,
        dims: &[Dimension],
    ) -> TensorId {
        self.push_tag_id_pair(TAG_CONTRACT, lhs, rhs);
        let semiring_code = match semiring {
            Semiring::SumProd => 0u64,
            _ => self.mark_uncacheable_code(),
        };
        self.push_word(semiring_code | ((dims.len() as u64) << 16));
        self.push_packed_u16(dims, |dim| u64::from(dim.0));
        self.alloc_id()
    }

    /// Records a single-output irreducible domain transform node and allocates its output id.
    #[inline(always)]
    pub fn record_domain_transform(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> TensorId {
        self.push_domain_transform(TAG_DOMAIN_TRANSFORM, kind, inputs, out_dims);
        self.alloc_id()
    }

    /// Records a two-output irreducible domain transform node and allocates both output ids.
    #[inline(always)]
    pub fn record_domain_transform_pair(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> (TensorId, TensorId) {
        self.push_domain_transform(TAG_DOMAIN_TRANSFORM_PAIR, kind, inputs, out_dims);
        (self.alloc_id(), self.alloc_id())
    }

    /// Records an external output tensor id.
    #[inline(always)]
    pub fn record_output(&mut self, id: TensorId) {
        self.push_word(pack_tag_u16(TAG_OUTPUT, id.index() as u16));
    }

    /// Records a plain unquantized binding with default placement directly without constructing an
    /// [`OperandBindingSpec`].
    #[inline(always)]
    pub fn record_plain_binding(&mut self, id: TensorId, storage_elem: ElemType) {
        let (elem_code, qv) = encode_elem_and_native_qv(storage_elem);
        self.push_word(
            pack_tag_u16_u16(TAG_BINDING_PLAIN, id.index() as u16, elem_code as u16) | (qv << 40),
        );
    }

    /// Records a plain unquantized binding with explicit [`Placement`] directly without
    /// constructing an [`OperandBindingSpec`].
    #[inline(always)]
    pub fn record_placed_binding(
        &mut self,
        id: TensorId,
        storage_elem: ElemType,
        placement: Placement,
    ) {
        let (elem_code, qv) = encode_elem_and_native_qv(storage_elem);
        self.push_plain_binding(id, elem_code, qv, placement);
    }

    /// Records physical binding metadata for one operand.
    #[inline(always)]
    pub fn record_binding(&mut self, binding: &OperandBindingSpec) {
        let elem_code = encode_elem_and_native_qv(binding.storage_elem).0;
        if is_plain_native_binding(binding) {
            self.push_plain_binding(
                binding.id,
                elem_code,
                encode_quant_value(binding.scheme.value),
                binding.placement,
            );
            return;
        }
        self.push_full_binding(binding, elem_code);
    }

    /// Records an early decline raised while describing the problem.
    #[inline(always)]
    pub fn record_decline(&mut self, decline: Decline) {
        if self.early_decline.is_none() {
            self.early_decline = Some(decline);
        }
    }
}

impl DigestEncoder {
    #[inline(always)]
    fn alloc_id(&mut self) -> TensorId {
        let id = TensorId::new(self.next_tensor_id);
        self.next_tensor_id = self
            .next_tensor_id
            .checked_add(1)
            .expect("composition operand count exceeds u16::MAX");
        id
    }

    #[inline(always)]
    fn push_word(&mut self, word: u64) {
        self.hasher.hash_u64(word);
        self.word_count = self.word_count.wrapping_add(1);
    }

    #[inline(always)]
    fn push_tag_pair(&mut self, tag: u64, a: u16, b: u16) {
        self.push_word(pack_tag_u16_u16(tag, a, b));
    }

    #[inline(always)]
    fn push_tag_id_pair(&mut self, tag: u64, a: TensorId, b: TensorId) {
        self.push_tag_pair(tag, a.index() as u16, b.index() as u16);
    }

    #[inline(always)]
    fn push_tag_id_pair_word(&mut self, tag: u64, a: TensorId, b: TensorId, word: u64) {
        self.push_tag_id_pair(tag, a, b);
        self.push_word(word);
    }

    #[inline(always)]
    fn push_header_and_dims(&mut self, header: u64, dims: &[Dimension]) {
        self.push_word(header);
        self.push_packed_u16(dims, |dim| u64::from(dim.0));
    }

    #[inline(always)]
    fn mark_uncacheable_code(&mut self) -> u64 {
        self.uncacheable = true;
        u64::from(u16::MAX)
    }

    #[inline(always)]
    fn push_domain_transform(
        &mut self,
        tag: u64,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) {
        self.push_tag_pair(tag, inputs.len() as u16, out_dims.len() as u16);
        match kind {
            DomainTransformKind::Fft {
                inverse,
                real,
                stage,
                layout,
                dim,
            } => {
                let word = 1u64
                    | (u64::from(inverse) << 8)
                    | (u64::from(real) << 9)
                    | ((stage as u64) << 16)
                    | ((layout as u64) << 24)
                    | (u64::from(dim.0) << 32);
                self.push_word(word);
            }
        }
        self.push_packed_u16(inputs, |id| id.index() as u64);
        self.push_packed_u16(out_dims, |dim| u64::from(dim.0));
    }

    #[inline(always)]
    fn push_map_tail(&mut self, op: MapOp, inputs: &[TensorId]) {
        match op {
            MapOp::QuantizeTo { target_scheme } => self.push_quantize_op(&target_scheme),
            other => self.push_non_quant_map_op(other),
        }
        self.push_packed_u16(inputs, |id| id.index() as u64);
    }

    #[inline]
    fn push_quantize_op(&mut self, scheme: &QuantScheme) {
        self.push_word(MAP_OP_QUANTIZE_TO);
        self.push_scheme(scheme);
    }

    #[inline(always)]
    fn push_non_quant_map_op(&mut self, op: MapOp) {
        let (code, extra0, extra1) = encode_non_quant_map_op(op);
        self.push_word(code | (extra0 << 8));
        if let Some(word) = extra1 {
            self.push_word(word);
        }
    }

    #[inline]
    fn push_scheme(&mut self, scheme: &QuantScheme) {
        let value = encode_quant_value(scheme.value);
        let (store_tag, store_dim) = encode_quant_store(scheme.store);
        let level_count = scheme.levels().count() as u64;
        self.push_word(value | (store_tag << 8) | (level_count << 16));
        self.push_word(store_dim);
        for level in scheme.levels() {
            self.push_word(encode_block_scale(level));
        }
    }

    #[inline(always)]
    fn push_reduce_with_out_dims(
        &mut self,
        tag: u64,
        input: TensorId,
        algebra: Algebra,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) {
        self.push_tag_pair(tag, input.index() as u16, dims.len() as u16);
        self.push_word(
            encode_algebra(algebra)
                | ((out_dims.len() as u64) << 16)
                | (encode_opt_tensor(runtime_k) << 32),
        );
        self.push_packed_u16(dims, |dim| u64::from(dim.0));
        self.push_packed_u16(out_dims, |dim| u64::from(dim.0));
    }

    #[inline(always)]
    fn push_plain_binding(&mut self, id: TensorId, elem_code: u64, qv: u64, placement: Placement) {
        let base =
            pack_tag_u16_u16(TAG_BINDING_PLAIN, id.index() as u16, elem_code as u16) | (qv << 40);
        if placement.start_bytes == NO_START_OFFSET
            && placement.elem_alignment
                == ElemAlignment::at_start(NO_START_OFFSET, UNIT_ELEMENT_BYTES)
        {
            self.push_word(base);
            return;
        }
        self.push_word(base | (1u64 << 48));
        self.hasher.hash_value(&placement.elem_alignment);
        self.push_word(placement.start_bytes);
    }

    #[inline]
    fn push_full_binding(&mut self, binding: &OperandBindingSpec, elem_code: u64) {
        let acc_code = binding
            .accumulator_elem
            .map_or(0u64, |elem| encode_elem_and_native_qv(elem).0 + 1);
        let spread_code = binding.outer_scale_spread as u64;
        let inner_dim_code = binding.inner_dim.map_or(0u64, |d| u64::from(d.0) + 1);
        self.push_tag_pair(
            TAG_BINDING_FULL,
            binding.id.index() as u16,
            elem_code as u16,
        );
        self.push_word(
            u64::from(binding.alignment_bytes)
                | (acc_code << 32)
                | (spread_code << 48)
                | (u64::from(binding.is_tiled) << 56)
                | (u64::from(binding.rounded_tf32) << 57)
                | (u64::from(binding.tile_order.is_some()) << 58)
                | (u64::from(binding.codebook.is_some()) << 59)
                | (u64::from(binding.buffer_alignment.is_some()) << 60)
                | (u64::from(binding.stored_tile.is_some()) << 61),
        );
        self.push_word(inner_dim_code | ((binding.static_dims.len() as u64) << 16));
        if !binding.static_dims.is_empty() {
            self.push_packed_u16(binding.static_dims.as_slice(), |dim| u64::from(dim.0));
        }
        self.push_scheme(&binding.scheme);
        self.hasher.hash_value(&binding.placement.elem_alignment);
        self.push_word(binding.placement.start_bytes);
        if let Some(tile_order) = binding.tile_order {
            self.hasher.hash_value(&tile_order);
        }
        if let Some(codebook) = binding.codebook {
            self.hasher.hash_value(&codebook);
        }
        if let Some(buffer_alignment) = binding.buffer_alignment {
            self.hasher.hash_value(&buffer_alignment);
        }
        if let Some(stored_tile) = binding.stored_tile {
            self.push_word(
                u64::from(stored_tile.tile_row_count)
                    | (u64::from(stored_tile.tile_col_count) << 32),
            );
        }
    }

    #[inline(always)]
    fn push_dims(&mut self, tag: u64, dims: &[Dimension]) {
        let header = pack_tag_u16(tag, dims.len() as u16);
        match *dims {
            [] => self.push_word(header),
            [d0] => self.push_word(header | (u64::from(d0.0) << 24)),
            [d0, d1] => self.push_word(header | (u64::from(d0.0) << 24) | (u64::from(d1.0) << 36)),
            [d0, d1, d2] => self.push_word(
                header
                    | (u64::from(d0.0) << 24)
                    | (u64::from(d1.0) << 36)
                    | (u64::from(d2.0) << 48),
            ),
            _ => self.push_header_and_dims(header, dims),
        }
    }

    #[inline(always)]
    fn push_packed_u16<T: Copy>(&mut self, items: &[T], to_u64: impl Fn(T) -> u64) {
        let (chunks, rem) = items.as_chunks::<4>();
        for chunk in chunks {
            let word = to_u64(chunk[0])
                | (to_u64(chunk[1]) << 16)
                | (to_u64(chunk[2]) << 32)
                | (to_u64(chunk[3]) << 48);
            self.push_word(word);
        }
        if !rem.is_empty() {
            self.push_word(pack_u16_tail(rem, to_u64));
        }
    }
}

#[inline(always)]
fn pack_u16_tail<T: Copy>(rem: &[T], to_u64: impl Fn(T) -> u64) -> u64 {
    rem.iter()
        .enumerate()
        .fold(0u64, |acc, (idx, &item)| acc | (to_u64(item) << (idx * 16)))
}

#[inline(always)]
fn is_plain_native_binding(binding: &OperandBindingSpec) -> bool {
    binding.alignment_bytes == 0
        && binding.codebook.is_none()
        && binding.tile_order.is_none()
        && binding.buffer_alignment.is_none()
        && binding.stored_tile.is_none()
        && binding.accumulator_elem.is_none()
        && !binding.is_tiled
        && binding.inner_dim.is_none()
        && !binding.rounded_tf32
        && binding.static_dims.is_empty()
        && matches!(binding.outer_scale_spread, OuterScaleSpread::Absent)
        && binding.scheme.store == QuantStore::Native
        && binding.scheme.levels().next().is_none()
}

#[inline(always)]
const fn encode_resample_mode(mode: ResampleMode) -> u64 {
    match mode {
        ResampleMode::Nearest(NearestResampleMode::Exact) => 1,
        ResampleMode::Nearest(NearestResampleMode::Floor) => 2,
        ResampleMode::Bilinear => 3,
        ResampleMode::Bicubic => 4,
        ResampleMode::Lanczos3 => 5,
    }
}

#[inline(always)]
const fn compact_map_op(op: MapOp) -> Option<u64> {
    match op {
        MapOp::Identity => Some(0),
        MapOp::Cast => Some(1),
        MapOp::Add => Some(2),
        MapOp::Sub => Some(3),
        MapOp::Mul => Some(4),
        MapOp::Div => Some(5),
        MapOp::RsqrtEps => Some(7),
        MapOp::Silu => Some(8),
        MapOp::Exp2 => Some(11),
        MapOp::ReluMul => Some(17),
        MapOp::Zero => Some(18),
        MapOp::RoundScaleUp => Some(19),
        _ => None,
    }
}

#[inline(always)]
fn encode_non_quant_map_op(op: MapOp) -> (u64, u64, Option<u64>) {
    if let Some(code) = compact_map_op(op) {
        return (code, 0, None);
    }
    match op {
        MapOp::Restrict { dim, index } => (9, u64::from(dim.0), Some(index as u64)),
        MapOp::DivExtent { dim } => (10, u64::from(dim.0), None),
        MapOp::BandMask {
            visibility,
            has_external_mask,
            has_lengths,
        } => {
            let (vis_tag, window_word) = encode_band_visibility(visibility);
            let flags =
                vis_tag | (u64::from(has_external_mask) << 4) | (u64::from(has_lengths) << 5);
            (13, flags, window_word)
        }
        MapOp::ComposePageIndex { block_size_count } => (21, 0, Some(block_size_count as u64)),
        MapOp::QuantizeTo { .. } => (MAP_OP_QUANTIZE_TO, 0, None),
        MapOp::Generate(dist) => (20, dist as u64, None),
        _ => (0, 0, None),
    }
}

#[inline(always)]
const fn encode_band_visibility(visibility: BandVisibility) -> (u64, Option<u64>) {
    match visibility {
        BandVisibility::All => (0, None),
        BandVisibility::Causal {
            anchor: BandAnchor::First,
        } => (1, None),
        BandVisibility::Causal {
            anchor: BandAnchor::Last,
        } => (2, None),
        BandVisibility::Window {
            window_count,
            anchor: BandAnchor::First,
        } => (3, Some(window_count.get() as u64)),
        BandVisibility::Window {
            window_count,
            anchor: BandAnchor::Last,
        } => (4, Some(window_count.get() as u64)),
        BandVisibility::Trailing { window_count } => (5, Some(window_count.get() as u64)),
    }
}

#[inline(always)]
const fn pack_tag_u16(tag: u64, a: u16) -> u64 {
    tag | ((a as u64) << 8)
}

#[inline(always)]
const fn pack_tag_u16_u16(tag: u64, a: u16, b: u16) -> u64 {
    tag | ((a as u64) << 8) | ((b as u64) << 24)
}

#[inline(always)]
fn encode_opt_tensor(opt: Option<TensorId>) -> u64 {
    opt.map_or(0, |id| (id.index() as u64) + 1)
}

#[inline(always)]
const fn encode_algebra(algebra: Algebra) -> u64 {
    match algebra {
        Algebra::Monoid(Monoid::Sum) => 1,
        Algebra::Monoid(Monoid::Prod) => 2,
        Algebra::Monoid(Monoid::Max) => 3,
        Algebra::Monoid(Monoid::Min) => 4,
        Algebra::MaxAbs => 5,
        Algebra::Or => 6,
        Algebra::And => 7,
        Algebra::ArgMax => 8,
        Algebra::ArgMin => 9,
        Algebra::TopK => 10,
        Algebra::ArgTopK => 11,
        Algebra::OnlineSoftmax => 12,
        Algebra::LinearRecurrence(rule) => 13 + (rule as u64),
    }
}

#[inline(always)]
const fn encode_elem_and_native_qv(elem: ElemType) -> (u64, u64) {
    match elem {
        ElemType::Float(FloatKind::F16) => (1, 11),
        ElemType::Float(FloatKind::BF16) => (2, 12),
        ElemType::Float(FloatKind::Flex32) => (3, 10),
        ElemType::Float(FloatKind::F32) => (4, 10),
        ElemType::Float(FloatKind::TF32) => (5, 10),
        ElemType::Float(FloatKind::F64) => (6, 10),
        ElemType::Float(FloatKind::E2M1) => (7, 7),
        ElemType::Float(FloatKind::E2M1x2) => (8, 10),
        ElemType::Float(FloatKind::E2M3) => (9, 10),
        ElemType::Float(FloatKind::E3M2) => (10, 10),
        ElemType::Float(FloatKind::E4M3) => (11, 8),
        ElemType::Float(FloatKind::E5M2) => (12, 9),
        ElemType::Float(FloatKind::UE8M0) => (13, 10),
        ElemType::Int(IntKind::I8) => (14, 10),
        ElemType::Int(IntKind::I16) => (15, 10),
        ElemType::Int(IntKind::I32) => (16, 10),
        ElemType::Int(IntKind::I64) => (17, 10),
        ElemType::UInt(UIntKind::U8) => (18, 10),
        ElemType::UInt(UIntKind::U16) => (19, 10),
        ElemType::UInt(UIntKind::U32) => (20, 10),
        ElemType::UInt(UIntKind::U64) => (21, 10),
        ElemType::Bool => (22, 10),
        ElemType::Index => (23, 10),
        ElemType::Complex(ComplexKind::C32) => (24, 10),
        ElemType::Complex(ComplexKind::C64) => (25, 10),
    }
}

#[inline(always)]
const fn encode_quant_value(value: QuantValue) -> u64 {
    match value {
        QuantValue::Q8F => 1u64,
        QuantValue::Q8S => 2,
        QuantValue::Q4F => 3,
        QuantValue::Q4S => 4,
        QuantValue::Q2F => 5,
        QuantValue::Q2S => 6,
        QuantValue::E2M1 => 7,
        QuantValue::E4M3 => 8,
        QuantValue::E5M2 => 9,
        QuantValue::F32 => 10,
        QuantValue::F16 => 11,
        QuantValue::BF16 => 12,
        QuantValue::Index8 => 13,
        QuantValue::Index4 => 14,
        QuantValue::Index2 => 15,
    }
}

#[inline(always)]
const fn encode_quant_store(store: QuantStore) -> (u64, u64) {
    match store {
        QuantStore::Native => (0, 0),
        QuantStore::PackedU32(dim) => (1, dim as u64),
        QuantStore::PackedNative(dim) => (2, dim as u64),
    }
}

#[inline(always)]
const fn encode_block_extent(extent: BlockExtent) -> u64 {
    match extent {
        BlockExtent::WholeAxis => 0,
        BlockExtent::Values(v) => v.get() as u64,
    }
}

#[inline(always)]
const fn encode_block_scale(level: BlockScale) -> u64 {
    let dtype = match level.dtype {
        ScaleDtype::F32 => 1u64,
        ScaleDtype::F16 => 2,
        ScaleDtype::BF16 => 3,
        ScaleDtype::UE4M3 => 4,
        ScaleDtype::UE8M0 => 5,
    };
    let exts = level.size.extents;
    dtype
        | (encode_block_extent(exts[0]) << 8)
        | (encode_block_extent(exts[1]) << 16)
        | (encode_block_extent(exts[2]) << 24)
        | (encode_block_extent(exts[3]) << 32)
        | (encode_block_extent(exts[4]) << 40)
        | (encode_block_extent(level.size.rest) << 48)
}

#[cfg(test)]
mod tests {
    use super::DigestEncoder;
    use crate::digest::DigestHasher;
    use crate::problem::MapOp;
    use cubecl::ir::{ComplexKind, ElemType, UIntKind};
    use cubecl::quant::scheme::{
        BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
    };
    use cubecl::tile::Dimension;
    use cubek_std::operand::OperandBindingSpec;

    const U32: ElemType = ElemType::UInt(UIntKind::U32);
    const R: Dimension = Dimension(0);
    const D: Dimension = Dimension(1);

    fn digest_for_binding(binding: OperandBindingSpec) -> u128 {
        let mut enc = DigestEncoder::new();
        enc.record_dim(R, 8);
        enc.record_dim(D, 256);
        let id = enc.record_input(&[R, D]);
        enc.record_output(id);
        enc.record_binding(&binding);
        let encoded = enc.encode_finish();
        DigestHasher::from_state(encoded.state_lo, encoded.state_hi).finish_u128()
    }

    #[test]
    fn quant_schemes_distinguish_nvfp4_row_factored_2d_blocks_and_store_dims() {
        let nvfp4 = QuantScheme::nvfp4();
        let nvfp4_row = QuantScheme::nvfp4().with_levels([
            BlockScale::per_block([16], ScaleDtype::UE4M3),
            BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32),
        ]);
        let id = cubek_std::operand::TensorId::new(0);
        assert_ne!(
            digest_for_binding(OperandBindingSpec::stored(id, U32, nvfp4)),
            digest_for_binding(OperandBindingSpec::stored(id, U32, nvfp4_row)),
        );

        let block_1d = QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)]);
        let block_2d = QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
            .with_levels([BlockScale::per_block([32, 32], ScaleDtype::UE8M0)]);
        assert_ne!(
            digest_for_binding(OperandBindingSpec::stored(id, U32, block_1d)),
            digest_for_binding(OperandBindingSpec::stored(id, U32, block_2d)),
        );

        let packed_u32_15 = QuantScheme::new(QuantValue::E4M3, QuantStore::PackedU32(15));
        let packed_native_0 = QuantScheme::new(QuantValue::E4M3, QuantStore::PackedNative(0));
        assert_ne!(
            digest_for_binding(OperandBindingSpec::stored(id, U32, packed_u32_15)),
            digest_for_binding(OperandBindingSpec::stored(id, U32, packed_native_0)),
        );

        let digest_quant_map = |scheme: QuantScheme| {
            let mut enc = DigestEncoder::new();
            enc.record_dim(R, 8);
            enc.record_dim(D, 256);
            let x = enc.record_input(&[R, D]);
            let q = enc.record_map(
                MapOp::QuantizeTo {
                    target_scheme: scheme,
                },
                &[x],
            );
            enc.record_output(q);
            let encoded = enc.encode_finish();
            DigestHasher::from_state(encoded.state_lo, encoded.state_hi).finish_u128()
        };
        assert_ne!(digest_quant_map(nvfp4), digest_quant_map(nvfp4_row));
    }

    #[test]
    fn complex_kinds_produce_distinct_digests() {
        let id = cubek_std::operand::TensorId::new(0);
        let c32 = digest_for_binding(OperandBindingSpec::plain(
            id,
            ElemType::Complex(ComplexKind::C32),
        ));
        let c64 = digest_for_binding(OperandBindingSpec::plain(
            id,
            ElemType::Complex(ComplexKind::C64),
        ));
        assert_ne!(c32, c64);
    }

    #[test]
    fn resampled_windowed_generate_domain_and_binding_metadata_encode_cacheably() {
        use crate::problem::DomainTransformKind;
        use cubek_std::operand::{
            FftLayout, FftStageKind, PrngDistribution, ResampleAxis, ResampleMode,
            ResampleRational, WindowDirection,
        };

        let finish_cacheable = |enc: DigestEncoder| -> u128 {
            let encoded = enc.encode_finish();
            assert!(!encoded.uncacheable, "expected cacheable encoding");
            DigestHasher::from_state(encoded.state_lo, encoded.state_hi).finish_u128()
        };

        // Resampled projections are cacheable and distinguish mode, rational, and source extent.
        let axis_a = ResampleAxis {
            rational: ResampleRational {
                scale: 1,
                offset: 0,
                divisor: 2,
            },
            source_extent_count: 16,
        };
        let axis_b = ResampleAxis {
            rational: ResampleRational {
                scale: 1,
                offset: 1,
                divisor: 2,
            },
            source_extent_count: 16,
        };
        let resampled_digest = |mode: ResampleMode, axis: ResampleAxis| {
            let mut enc = DigestEncoder::new();
            enc.record_dim(R, 32);
            let x = enc.record_input(&[R]);
            enc.record_resampled_projection(x, mode, &[axis]);
            enc.record_output(x);
            finish_cacheable(enc)
        };
        assert_ne!(
            resampled_digest(ResampleMode::Bilinear, axis_a),
            resampled_digest(ResampleMode::Bicubic, axis_a),
        );
        assert_ne!(
            resampled_digest(ResampleMode::Bilinear, axis_a),
            resampled_digest(ResampleMode::Bilinear, axis_b),
        );

        // Windowed projections distinguish direction and is_phased.
        let windowed_digest = |direction: WindowDirection, is_phased: bool| {
            let mut enc = DigestEncoder::new();
            enc.record_dim(R, 16);
            let x = enc.record_input(&[R]);
            enc.record_windowed_projection(x, &[2, 2], &[1, 1], &[0, 0], direction, is_phased);
            enc.record_output(x);
            finish_cacheable(enc)
        };
        let fwd = windowed_digest(WindowDirection::Forward, false);
        let grad = windowed_digest(WindowDirection::Gradient, false);
        let phased = windowed_digest(WindowDirection::Gradient, true);
        assert_ne!(fwd, grad);
        assert_ne!(grad, phased);

        // Generate and RoundScaleUp map ops encode distinctly and cacheably.
        let gen_digest = |op: MapOp| {
            let mut enc = DigestEncoder::new();
            enc.record_dim(R, 64);
            let out = enc.record_map_into(op, &[], &[R]);
            enc.record_output(out);
            finish_cacheable(enc)
        };
        assert_ne!(
            gen_digest(MapOp::Generate(PrngDistribution::Uniform)),
            gen_digest(MapOp::Generate(PrngDistribution::Normal)),
        );
        assert_ne!(
            gen_digest(MapOp::Generate(PrngDistribution::Bernoulli)),
            gen_digest(MapOp::RoundScaleUp),
        );

        // DomainTransform(Fft) distinguishes stage, layout, inverse, and single vs pair output.
        let fft_digest = |stage: FftStageKind, layout: FftLayout, pair: bool| {
            let mut enc = DigestEncoder::new();
            enc.record_dim(R, 128);
            let x = enc.record_input(&[R]);
            let kind = DomainTransformKind::Fft {
                inverse: false,
                real: false,
                stage,
                layout,
                dim: R,
            };
            if pair {
                let (re, im) = enc.record_domain_transform_pair(kind, &[x], &[R]);
                enc.record_output(re);
                enc.record_output(im);
            } else {
                let out = enc.record_domain_transform(kind, &[x], &[R]);
                enc.record_output(out);
            }
            finish_cacheable(enc)
        };
        assert_ne!(
            fft_digest(FftStageKind::Direct, FftLayout::Planar, true),
            fft_digest(FftStageKind::FourStepRadix1, FftLayout::Planar, true),
        );
        assert_ne!(
            fft_digest(FftStageKind::Direct, FftLayout::Planar, false),
            fft_digest(FftStageKind::Direct, FftLayout::Interleaved, false),
        );
        assert_ne!(
            fft_digest(FftStageKind::Direct, FftLayout::Planar, false),
            fft_digest(FftStageKind::Direct, FftLayout::Planar, true),
        );

        // Binding inner_dim, rounded_tf32, static_dims, tile_order, codebook, buffer_alignment,
        // stored_tile, and RunDelimited projection are cacheable and distinct.
        let id = cubek_std::operand::TensorId::new(0);
        let binding_digest = |binding: OperandBindingSpec| {
            let mut enc = DigestEncoder::new();
            enc.record_dim(R, 8);
            enc.record_dim(D, 16);
            let x = enc.record_input(&[R, D]);
            enc.record_output(x);
            enc.record_binding(&binding);
            finish_cacheable(enc)
        };
        let plain = binding_digest(OperandBindingSpec::plain(id, U32));
        let with_inner = binding_digest(OperandBindingSpec::plain(id, U32).with_inner_dim(D));
        let with_tf32 = binding_digest(OperandBindingSpec::plain(id, U32).with_rounded_tf32(true));
        let with_static = binding_digest(
            OperandBindingSpec::plain(id, U32)
                .with_static_dims(cubek_std::operand::InlineDims::from_slice(&[D])),
        );
        let order_a = cubek_std::layout::tile_order::TileOrder::laid(
            &cubek_std::layout::tile_order::nvfp4_scheme(),
            cubek_std::layout::tile_order::TileWords::RowByRow,
            (128, 8),
        )
        .expect("NVFP4 lays a 128 x 8 tile");
        let order_b = order_a.in_roles(cubek_std::layout::ColumnRoles::Pairs);
        let with_order_a =
            binding_digest(OperandBindingSpec::plain(id, U32).with_tile_order(order_a));
        let with_order_b =
            binding_digest(OperandBindingSpec::plain(id, U32).with_tile_order(order_b));
        let with_codebook_a = binding_digest(OperandBindingSpec::plain(id, U32).with_codebook(
            cubek_std::operand::CodebookSpec {
                value_bits: 4,
                codebook_entry_count: 16,
                has_qjl_residual: false,
                qjl_coord_dim: None,
            },
        ));
        let with_codebook_b = binding_digest(OperandBindingSpec::plain(id, U32).with_codebook(
            cubek_std::operand::CodebookSpec {
                value_bits: 4,
                codebook_entry_count: 16,
                has_qjl_residual: true,
                qjl_coord_dim: Some(D),
            },
        ));
        let with_buf_align = binding_digest(
            OperandBindingSpec::plain(id, U32)
                .with_buffer_alignment(cubecl::tile::layout::ElemAlignment::dense_rows(32)),
        );
        let with_stored_tile_a =
            binding_digest(OperandBindingSpec::plain(id, U32).with_stored_tile(
                cubek_std::operand::StoredTileSpec {
                    tile_row_count: 8,
                    tile_col_count: 128,
                },
            ));
        let with_stored_tile_b =
            binding_digest(OperandBindingSpec::plain(id, U32).with_stored_tile(
                cubek_std::operand::StoredTileSpec {
                    tile_row_count: 16,
                    tile_col_count: 128,
                },
            ));
        assert_ne!(plain, with_inner);
        assert_ne!(plain, with_tf32);
        assert_ne!(plain, with_static);
        assert_ne!(with_inner, with_static);
        assert_ne!(plain, with_order_a);
        assert_ne!(with_order_a, with_order_b);
        assert_ne!(plain, with_codebook_a);
        assert_ne!(with_codebook_a, with_codebook_b);
        assert_ne!(plain, with_buf_align);
        assert_ne!(plain, with_stored_tile_a);
        assert_ne!(with_stored_tile_a, with_stored_tile_b);

        let run_delim_digest = |run_dim: Dimension, total_extent_count: Option<usize>| {
            let mut enc = DigestEncoder::new();
            enc.record_dim(R, 8);
            enc.record_dim(D, 16);
            let x = enc.record_input(&[R, D]);
            let ends = enc.record_input(&[R]);
            enc.record_projection(
                x,
                &cubek_std::operand::ProjectionKind::RunDelimited {
                    ends_input: ends,
                    run_dim,
                    total_extent_count,
                },
            );
            enc.record_output(x);
            finish_cacheable(enc)
        };
        assert_ne!(run_delim_digest(R, None), run_delim_digest(D, None));
        // `total_extent_count` sizes the cached launch `Grid` (while `CompositionBlueprint` omits
        // it), so distinct totals produce distinct host-cache digests.
        assert_ne!(run_delim_digest(R, None), run_delim_digest(R, Some(64)));
        assert_ne!(
            run_delim_digest(R, Some(64)),
            run_delim_digest(R, Some(512))
        );
    }
}
