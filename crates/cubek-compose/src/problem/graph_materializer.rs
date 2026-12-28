//! Full graph and binding materializer ([`GraphMaterializer`]) backing
//! [`Composable::describe`](super::Composable::describe) on cache misses and explicit
//! [`ExecutionPlan`](crate::ExecutionPlan) calls.

use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Semiring, Space};
use cubek_std::algebra::Algebra;
use cubek_std::layout::ColumnRoles;
use cubek_std::operand::{
    OperandBindingSpec, ProjectionKind, ResampleAxis, ResampleMode, TensorId, WindowDirection,
};

use super::{DomainTransformKind, MapOp, ProblemComposition};

/// Materializes a [`ProblemComposition`] and its paired [`OperandBindingSpec`] list from a single
/// [`Composable::describe`](super::Composable::describe) pass.
pub struct GraphMaterializer {
    /// Declared coordinate space dimensions and extents. Arrival Usage.
    space_dims: Vec<(Dimension, usize)>,
    /// Lazy-built composition once the first operand or node is recorded.
    composition: Option<ProblemComposition>,
    /// Physical binding metadata recorded alongside the graph. Arrival Usage.
    bindings: Vec<OperandBindingSpec>,
    /// First early decline recorded during description, if any.
    early_decline: Option<Decline>,
}

impl GraphMaterializer {
    /// Creates an empty materializer.
    pub const fn new() -> Self {
        Self {
            space_dims: Vec::new(),
            composition: None,
            bindings: Vec::new(),
            early_decline: None,
        }
    }

    /// Consumes this materializer, yielding its composition, bindings, and any early decline.
    pub fn materialize(self) -> (ProblemComposition, Vec<OperandBindingSpec>, Option<Decline>) {
        let composition = self
            .composition
            .unwrap_or_else(|| ProblemComposition::new(Space::new(&self.space_dims)));
        (composition, self.bindings, self.early_decline)
    }

    /// Declares a coordinate-space dimension and its extent.
    ///
    /// # Panics
    ///
    /// Panics if called after operand or node declarations have finalized the space.
    pub fn record_dim(&mut self, dim: Dimension, extent: usize) {
        assert!(
            self.composition.is_none(),
            "space dimensions must be declared before operands and nodes"
        );
        self.space_dims.push((dim, extent));
    }

    /// Marks `dims` as runtime-dynamic dimensions.
    pub fn record_dynamic(&mut self, dims: &[Dimension]) {
        self.composition_mut().dynamic(dims);
    }

    /// Declares an external input tensor over `dims`.
    pub fn record_input(&mut self, dims: &[Dimension]) -> TensorId {
        self.composition_mut().input(dims)
    }

    /// Records column roles for operand `id`.
    pub fn record_roles(&mut self, id: TensorId, roles: ColumnRoles) {
        self.composition_mut().set_roles(id, roles);
    }

    /// Records a [`ProjectionKind`] for operand `id`.
    pub fn record_projection(&mut self, id: TensorId, projection: ProjectionKind) {
        self.composition_mut().set_projection(id, projection);
    }

    /// Records a windowed projection for operand `id` from slice parameters.
    pub fn record_windowed_projection(
        &mut self,
        id: TensorId,
        stride_counts: &[usize],
        dilation_counts: &[usize],
        padding_counts: &[usize],
        direction: WindowDirection,
        is_phased: bool,
    ) {
        self.composition_mut().set_projection(
            id,
            ProjectionKind::Windowed {
                stride_counts: stride_counts.to_vec(),
                dilation_counts: dilation_counts.to_vec(),
                padding_counts: padding_counts.to_vec(),
                direction,
                is_phased,
            },
        );
    }

    /// Records a resampled projection for operand `id` from slice parameters.
    pub fn record_resampled_projection(
        &mut self,
        id: TensorId,
        mode: ResampleMode,
        axes: &[ResampleAxis],
    ) {
        self.composition_mut().set_projection(
            id,
            ProjectionKind::Resampled {
                mode,
                axes: axes.to_vec(),
            },
        );
    }

    /// Appends a pointwise [`MapOp`] node.
    pub fn record_map(&mut self, op: MapOp, inputs: &[TensorId]) -> TensorId {
        self.composition_mut().map(op, inputs)
    }

    /// Appends a pointwise [`MapOp`] node with explicit output dimensions.
    pub fn record_map_into(
        &mut self,
        op: MapOp,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> TensorId {
        self.composition_mut().map_into(op, inputs, out_dims)
    }

    /// Appends a reduction node.
    pub fn record_reduce(
        &mut self,
        input: TensorId,
        algebra: Algebra,
        dims: &[Dimension],
    ) -> TensorId {
        self.composition_mut().reduce(input, algebra, dims)
    }

    /// Appends a reduction node with explicit output dimensions and optional runtime `k`.
    pub fn record_reduce_into(
        &mut self,
        input: TensorId,
        algebra: Algebra,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) -> TensorId {
        self.composition_mut()
            .reduce_into(input, algebra, dims, out_dims, runtime_k)
    }

    /// Appends a two-output `(values, indices)` reduction node.
    pub fn record_reduce_indexed(
        &mut self,
        input: TensorId,
        algebra: Algebra,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) -> (TensorId, TensorId) {
        self.composition_mut()
            .reduce_indexed(input, algebra, dims, out_dims, runtime_k)
    }

    /// Appends a contraction node.
    pub fn record_contract(
        &mut self,
        lhs: TensorId,
        rhs: TensorId,
        semiring: Semiring,
        dims: &[Dimension],
    ) -> TensorId {
        self.composition_mut().contract(lhs, rhs, semiring, dims)
    }

    /// Appends a single-output irreducible domain transform node.
    pub fn record_domain_transform(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> TensorId {
        self.composition_mut()
            .domain_transform(kind, inputs, out_dims)
    }

    /// Appends a two-output irreducible domain transform node.
    pub fn record_domain_transform_pair(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> (TensorId, TensorId) {
        self.composition_mut()
            .domain_transform_pair(kind, inputs, out_dims)
    }

    /// Marks `id` as an external output.
    pub fn record_output(&mut self, id: TensorId) {
        self.composition_mut().output(id);
    }

    /// Records a physical [`OperandBindingSpec`].
    pub fn record_binding(&mut self, binding: OperandBindingSpec) {
        self.bindings.push(binding);
    }

    /// Records an early decline raised while describing the problem.
    pub fn record_decline(&mut self, decline: Decline) {
        if self.early_decline.is_none() {
            self.early_decline = Some(decline);
        }
    }
}

impl GraphMaterializer {
    fn composition_mut(&mut self) -> &mut ProblemComposition {
        let dims = &self.space_dims;
        self.composition
            .get_or_insert_with(|| ProblemComposition::new(Space::new(dims)))
    }
}
