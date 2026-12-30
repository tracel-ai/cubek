//! Dual-mode composition writer ([`CompositionWriter`]) switching privately between zero-alloc
//! digest encoding and full graph materialization.

use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Semiring};
use cubek_std::algebra::Algebra;
use cubek_std::layout::ColumnRoles;
use cubek_std::operand::{
    OperandBindingSpec, ProjectionKind, ResampleAxis, ResampleMode, TensorId, WindowDirection,
};
use cubek_std::tensor::Placement;

use super::digest_encoder::{DigestEncoder, EncodedDigest};
use super::graph_materializer::GraphMaterializer;
use super::{DomainTransformKind, MapOp, ProblemComposition};

/// Private dispatch backing [`CompositionWriter`].
///
/// [`GraphMaterializer`] is boxed because materialization runs only on cache misses and already
/// allocates the full graph, keeping [`CompositionWriter`] register-sized on the hot encoding path.
enum CompositionWriterDispatch {
    Encode(DigestEncoder),
    Materialize(Box<GraphMaterializer>),
}

/// Writes recorded problem-graph operations and physical bindings either into a zero-allocation
/// register-resident 128-bit digest or into a full materialized [`ProblemComposition`].
pub struct CompositionWriter {
    dispatch: CompositionWriterDispatch,
}

impl CompositionWriter {
    /// Creates a writer in zero-allocation digest-encoding mode.
    #[inline(always)]
    pub const fn new_encoder() -> Self {
        Self {
            dispatch: CompositionWriterDispatch::Encode(DigestEncoder::new()),
        }
    }

    /// Creates a writer in full graph-materialization mode.
    pub fn new_materializer() -> Self {
        Self {
            dispatch: CompositionWriterDispatch::Materialize(Box::new(GraphMaterializer::new())),
        }
    }

    /// Finishes encoding mode and returns the compact 128-bit streaming digest.
    ///
    /// # Panics
    ///
    /// Panics if this writer was not created with [`new_encoder`](Self::new_encoder).
    #[inline(always)]
    pub fn write_encoded(self) -> EncodedDigest {
        match self.dispatch {
            CompositionWriterDispatch::Encode(encoder) => encoder.encode_finish(),
            CompositionWriterDispatch::Materialize(_) => {
                unreachable!("write_encoded called on a materializing writer")
            }
        }
    }

    /// Finishes materialization mode and returns `(ProblemComposition, Vec<OperandBindingSpec>,
    /// Option<Decline>)`.
    ///
    /// # Panics
    ///
    /// Panics if this writer was not created with [`new_materializer`](Self::new_materializer).
    pub fn write_materialized(
        self,
    ) -> (ProblemComposition, Vec<OperandBindingSpec>, Option<Decline>) {
        match self.dispatch {
            CompositionWriterDispatch::Materialize(materializer) => materializer.materialize(),
            CompositionWriterDispatch::Encode(_) => {
                unreachable!("write_materialized called on an encoding writer")
            }
        }
    }

    /// Records a coordinate-space dimension and its extent.
    #[inline]
    pub fn dim(&mut self, dim: Dimension, extent: usize) {
        self.dispatch(|e| e.record_dim(dim, extent), |m| m.record_dim(dim, extent));
    }

    /// Marks `dims` as runtime-dynamic dimensions.
    #[inline]
    pub fn dynamic(&mut self, dims: &[Dimension]) {
        self.dispatch(|e| e.record_dynamic(dims), |m| m.record_dynamic(dims));
    }

    /// Declares an external input tensor over `dims`.
    #[inline]
    pub fn input(&mut self, dims: &[Dimension]) -> TensorId {
        self.dispatch(|e| e.record_input(dims), |m| m.record_input(dims))
    }

    /// Sets the [`ColumnRoles`] carried by operand `id`.
    #[inline]
    pub fn set_roles(&mut self, id: TensorId, roles: ColumnRoles) {
        self.dispatch(|e| e.record_roles(id, roles), |m| m.record_roles(id, roles));
    }

    /// Sets the coordinate-to-buffer [`ProjectionKind`] of operand `id`.
    #[inline]
    pub fn set_projection(&mut self, id: TensorId, projection: ProjectionKind) {
        self.dispatch_with(
            projection,
            |e, projection| e.record_projection(id, &projection),
            |m, projection| m.record_projection(id, projection),
        );
    }

    /// Sets a windowed projection with explicit `direction` and `is_phased` on operand `id`
    /// without allocating in encoding mode.
    #[inline]
    pub fn set_windowed_projection_with(
        &mut self,
        id: TensorId,
        stride_counts: &[usize],
        dilation_counts: &[usize],
        padding_counts: &[usize],
        direction: WindowDirection,
        is_phased: bool,
    ) {
        self.dispatch(
            |e| {
                e.record_windowed_projection(
                    id,
                    stride_counts,
                    dilation_counts,
                    padding_counts,
                    direction,
                    is_phased,
                );
            },
            |m| {
                m.record_windowed_projection(
                    id,
                    stride_counts,
                    dilation_counts,
                    padding_counts,
                    direction,
                    is_phased,
                );
            },
        );
    }

    /// Sets a resampled projection on operand `id` without allocating in encoding mode.
    #[inline]
    pub fn set_resampled_projection(
        &mut self,
        id: TensorId,
        mode: ResampleMode,
        axes: &[ResampleAxis],
    ) {
        self.dispatch(
            |e| e.record_resampled_projection(id, mode, axes),
            |m| m.record_resampled_projection(id, mode, axes),
        );
    }

    /// Appends a pointwise [`MapOp`] node.
    #[inline]
    pub fn map(&mut self, op: MapOp, inputs: &[TensorId]) -> TensorId {
        self.dispatch(|e| e.record_map(op, inputs), |m| m.record_map(op, inputs))
    }

    /// Appends a pointwise [`MapOp`] node with explicit output dimensions.
    #[inline]
    pub fn map_into(&mut self, op: MapOp, inputs: &[TensorId], out_dims: &[Dimension]) -> TensorId {
        self.dispatch(
            |e| e.record_map_into(op, inputs, out_dims),
            |m| m.record_map_into(op, inputs, out_dims),
        )
    }

    /// Appends a reduction of `input` along `dims` under `algebra`.
    #[inline]
    pub fn reduce(&mut self, input: TensorId, algebra: Algebra, dims: &[Dimension]) -> TensorId {
        self.dispatch(
            |e| e.record_reduce(input, algebra, dims),
            |m| m.record_reduce(input, algebra, dims),
        )
    }

    /// Appends a reduction of `input` along `dims` with explicit output dimensions and optional
    /// runtime `k`.
    #[inline]
    pub fn reduce_into(
        &mut self,
        input: TensorId,
        algebra: Algebra,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) -> TensorId {
        self.dispatch(
            |e| e.record_reduce_into(input, algebra, dims, out_dims, runtime_k),
            |m| m.record_reduce_into(input, algebra, dims, out_dims, runtime_k),
        )
    }

    /// Appends a two-output `(values, indices)` reduction of `input` along `dims`.
    #[inline]
    pub fn reduce_indexed(
        &mut self,
        input: TensorId,
        algebra: Algebra,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) -> (TensorId, TensorId) {
        self.dispatch(
            |e| e.record_reduce_indexed(input, algebra, dims, out_dims, runtime_k),
            |m| m.record_reduce_indexed(input, algebra, dims, out_dims, runtime_k),
        )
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
        self.dispatch(
            |e| e.record_contract(lhs, rhs, semiring, dims),
            |m| m.record_contract(lhs, rhs, semiring, dims),
        )
    }

    /// Appends a single-output irreducible domain transform node.
    #[inline]
    pub fn domain_transform(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> TensorId {
        self.dispatch(
            |e| e.record_domain_transform(kind, inputs, out_dims),
            |m| m.record_domain_transform(kind, inputs, out_dims),
        )
    }

    /// Appends a two-output irreducible domain transform node.
    #[inline]
    pub fn domain_transform_pair(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> (TensorId, TensorId) {
        self.dispatch(
            |e| e.record_domain_transform_pair(kind, inputs, out_dims),
            |m| m.record_domain_transform_pair(kind, inputs, out_dims),
        )
    }

    /// Marks `id` as an external output of this composition.
    #[inline]
    pub fn output(&mut self, id: TensorId) {
        self.dispatch(|e| e.record_output(id), |m| m.record_output(id));
    }

    /// Records physical binding metadata for an operand.
    #[inline(always)]
    pub fn bind(&mut self, binding: OperandBindingSpec) {
        self.dispatch(
            |e| e.record_binding(&binding),
            |m| m.record_binding(binding),
        );
    }

    /// Records a plain unquantized binding with default placement directly.
    #[inline(always)]
    pub fn bind_plain(&mut self, id: TensorId, storage_elem: ElemType) {
        self.dispatch(
            |e| e.record_plain_binding(id, storage_elem),
            |m| m.record_binding(OperandBindingSpec::plain(id, storage_elem)),
        );
    }

    /// Records a plain unquantized binding with explicit [`Placement`] directly.
    #[inline(always)]
    pub fn bind_placed(&mut self, id: TensorId, storage_elem: ElemType, placement: Placement) {
        self.dispatch(
            |e| e.record_placed_binding(id, storage_elem, placement),
            |m| {
                m.record_binding(
                    OperandBindingSpec::plain(id, storage_elem).with_placement(placement),
                );
            },
        );
    }

    /// Records an early decline raised while describing the problem.
    #[inline]
    pub fn decline(&mut self, decline: Decline) {
        self.dispatch_with(
            decline,
            DigestEncoder::record_decline,
            GraphMaterializer::record_decline,
        );
    }
}

impl CompositionWriter {
    #[inline(always)]
    fn dispatch<R>(
        &mut self,
        encode: impl FnOnce(&mut DigestEncoder) -> R,
        materialize: impl FnOnce(&mut GraphMaterializer) -> R,
    ) -> R {
        self.dispatch_with((), |e, ()| encode(e), |m, ()| materialize(m))
    }

    #[inline(always)]
    fn dispatch_with<T, R>(
        &mut self,
        arg: T,
        encode: impl FnOnce(&mut DigestEncoder, T) -> R,
        materialize: impl FnOnce(&mut GraphMaterializer, T) -> R,
    ) -> R {
        match &mut self.dispatch {
            CompositionWriterDispatch::Encode(encoder) => encode(encoder, arg),
            CompositionWriterDispatch::Materialize(materializer) => materialize(materializer, arg),
        }
    }
}
