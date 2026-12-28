//! Public problem-recording facade ([`CompositionRecorder`]) passed to
//! [`Composable::describe`](super::Composable::describe).

use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Semiring};
use cubek_std::algebra::Algebra;
use cubek_std::layout::ColumnRoles;
use cubek_std::operand::{
    OperandBindingSpec, ProjectionKind, ResampleAxis, ResampleMode, TensorId, WindowDirection,
};
use cubek_std::tensor::Placement;

use super::digest_encoder::EncodedDigest;
use super::writer::CompositionWriter;
use super::{DomainTransformKind, MapOp, ProblemComposition};

/// Single-source recorder capturing a problem's [`ProblemComposition`] graph and its physical
/// [`OperandBindingSpec`]s in one pass.
///
/// # Assumptions
///
/// - Every [`dim`](Self::dim) declaration precedes the first operand or node call.
/// - Every [`TensorId`] passed to a method was returned by an earlier call on the same recorder.
///
/// # Guarantees
///
/// - On a cache hit, recording streams directly into a register-resident 128-bit digest and token
///   counter with zero heap allocations.
/// - On a cache miss, the exact same calls materialize the full [`ProblemComposition`] graph and
///   binding table.
pub struct CompositionRecorder {
    writer: CompositionWriter,
}

impl CompositionRecorder {
    /// Declares one coordinate-space dimension and its extent.
    #[inline]
    pub fn dim(&mut self, dim: Dimension, extent: usize) -> &mut Self {
        self.writer.dim(dim, extent);
        self
    }

    /// Declares every `(dim, extent)` pair in `dims`.
    #[inline]
    pub fn dims(&mut self, dims: &[(Dimension, usize)]) -> &mut Self {
        for &(dim, extent) in dims {
            self.writer.dim(dim, extent);
        }
        self
    }

    /// Marks `dims` as runtime-dynamic dimensions.
    #[inline]
    pub fn dynamic(&mut self, dims: &[Dimension]) -> &mut Self {
        self.writer.dynamic(dims);
        self
    }

    /// Declares an external input tensor over `dims`.
    #[inline]
    pub fn input(&mut self, dims: &[Dimension]) -> TensorId {
        self.writer.input(dims)
    }

    /// Declares a scalar external input leaf.
    #[inline]
    pub fn scalar(&mut self) -> TensorId {
        self.writer.input(&[])
    }

    /// Sets the [`ColumnRoles`] carried by operand `id`.
    #[inline]
    pub fn set_roles(&mut self, id: TensorId, roles: ColumnRoles) -> &mut Self {
        self.writer.set_roles(id, roles);
        self
    }

    /// Sets the coordinate-to-buffer [`ProjectionKind`] of operand `id`.
    #[inline]
    pub fn set_projection(&mut self, id: TensorId, projection: ProjectionKind) -> &mut Self {
        self.writer.set_projection(id, projection);
        self
    }

    /// Sets a forward, unphased windowed coordinate-to-buffer projection on operand `id` without
    /// allocating on cache hits.
    #[inline]
    pub fn set_windowed_projection(
        &mut self,
        id: TensorId,
        stride_counts: &[usize],
        dilation_counts: &[usize],
        padding_counts: &[usize],
    ) -> &mut Self {
        self.set_windowed_projection_with(
            id,
            stride_counts,
            dilation_counts,
            padding_counts,
            WindowDirection::Forward,
            false,
        )
    }

    /// Sets a windowed coordinate-to-buffer projection with explicit `direction` and phase flag on
    /// operand `id` without allocating on cache hits.
    #[inline]
    pub fn set_windowed_projection_with(
        &mut self,
        id: TensorId,
        stride_counts: &[usize],
        dilation_counts: &[usize],
        padding_counts: &[usize],
        direction: WindowDirection,
        is_phased: bool,
    ) -> &mut Self {
        self.writer.set_windowed_projection_with(
            id,
            stride_counts,
            dilation_counts,
            padding_counts,
            direction,
            is_phased,
        );
        self
    }

    /// Sets a resampled coordinate-to-buffer projection on operand `id` without allocating on cache
    /// hits.
    #[inline]
    pub fn set_resampled_projection(
        &mut self,
        id: TensorId,
        mode: ResampleMode,
        axes: &[ResampleAxis],
    ) -> &mut Self {
        self.writer.set_resampled_projection(id, mode, axes);
        self
    }

    /// Appends a pointwise [`MapOp`] node over the union of `inputs`' dimensions.
    #[inline]
    pub fn map(&mut self, op: MapOp, inputs: &[TensorId]) -> TensorId {
        self.writer.map(op, inputs)
    }

    /// Appends a pointwise [`MapOp`] node with explicit output dimensions.
    #[inline]
    pub fn map_into(&mut self, op: MapOp, inputs: &[TensorId], out_dims: &[Dimension]) -> TensorId {
        self.writer.map_into(op, inputs, out_dims)
    }

    /// Appends a [`MapOp::Restrict`] node fixing `dim` at `index` on `input`.
    #[inline]
    pub fn restrict(&mut self, input: TensorId, dim: Dimension, index: usize) -> TensorId {
        self.writer.map(MapOp::Restrict { dim, index }, &[input])
    }

    /// Appends a reduction of `input` along `dims` under `algebra`.
    #[inline]
    pub fn reduce(
        &mut self,
        input: TensorId,
        algebra: impl Into<Algebra>,
        dims: &[Dimension],
    ) -> TensorId {
        self.writer.reduce(input, algebra.into(), dims)
    }

    /// Appends a reduction of `input` along `dims` with explicit output dimensions and optional
    /// runtime `k`.
    #[inline]
    pub fn reduce_into(
        &mut self,
        input: TensorId,
        algebra: impl Into<Algebra>,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) -> TensorId {
        self.writer
            .reduce_into(input, algebra.into(), dims, out_dims, runtime_k)
    }

    /// Appends a two-output `(values, indices)` reduction of `input` along `dims`.
    #[inline]
    pub fn reduce_indexed(
        &mut self,
        input: TensorId,
        algebra: impl Into<Algebra>,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) -> (TensorId, TensorId) {
        self.writer
            .reduce_indexed(input, algebra.into(), dims, out_dims, runtime_k)
    }

    /// Appends a contraction of `lhs` and `rhs` along `dims` under `semiring`.
    #[inline]
    pub fn contract(
        &mut self,
        lhs: TensorId,
        rhs: TensorId,
        semiring: Semiring,
        dims: &[Dimension],
    ) -> TensorId {
        self.writer.contract(lhs, rhs, semiring, dims)
    }

    /// Appends a single-output irreducible domain transform node over `out_dims`.
    #[inline]
    pub fn domain_transform(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> TensorId {
        self.writer.domain_transform(kind, inputs, out_dims)
    }

    /// Appends a two-output irreducible domain transform node over `out_dims`.
    #[inline]
    pub fn domain_transform_pair(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> (TensorId, TensorId) {
        self.writer.domain_transform_pair(kind, inputs, out_dims)
    }

    /// Marks `id` as an external output of this composition.
    #[inline]
    pub fn output(&mut self, id: TensorId) -> &mut Self {
        self.writer.output(id);
        self
    }

    /// Records physical [`OperandBindingSpec`] metadata for one operand.
    #[inline(always)]
    pub fn bind(&mut self, binding: OperandBindingSpec) -> &mut Self {
        self.writer.bind(binding);
        self
    }

    /// Records a plain unquantized binding for `id` stored as `storage_elem` with default
    /// placement.
    #[inline(always)]
    pub fn bind_plain(&mut self, id: TensorId, storage_elem: ElemType) -> &mut Self {
        self.writer.bind_plain(id, storage_elem);
        self
    }

    /// Records a plain unquantized binding for `id` stored as `storage_elem` at `placement`.
    #[inline(always)]
    pub fn bind_placed(
        &mut self,
        id: TensorId,
        storage_elem: ElemType,
        placement: Placement,
    ) -> &mut Self {
        self.writer.bind_placed(id, storage_elem, placement);
        self
    }

    /// Records an early [`Decline`] when an operand binding cannot be represented for planning.
    #[inline]
    pub fn decline(&mut self, decline: Decline) -> &mut Self {
        self.writer.decline(decline);
        self
    }
}

impl CompositionRecorder {
    #[inline(always)]
    pub(crate) const fn new_encoder() -> Self {
        Self {
            writer: CompositionWriter::new_encoder(),
        }
    }

    pub(crate) fn new_materializer() -> Self {
        Self {
            writer: CompositionWriter::new_materializer(),
        }
    }

    #[inline(always)]
    pub(crate) fn finish_encoded(self) -> EncodedDigest {
        self.writer.write_encoded()
    }

    pub(crate) fn into_materialized(
        self,
    ) -> Result<(ProblemComposition, Vec<OperandBindingSpec>), Decline> {
        let (composition, bindings, early_decline) = self.writer.write_materialized();
        match early_decline {
            Some(decline) => Err(decline),
            None => Ok((composition, bindings)),
        }
    }

    pub(crate) fn into_composition(self) -> ProblemComposition {
        self.writer.write_materialized().0
    }
}
