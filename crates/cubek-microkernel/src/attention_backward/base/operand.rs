use crate::attention::{B, D, DV, G, KV, Q, S};
use cubecl::tile::Dimension;
use cubecl::tile::launch::{VectorRequirement, Vectorization};

/// One of the tensors of attention's backward pass: the forward's operands and its output, the
/// output's gradient, what each query's softmax leaves, and the three gradients it computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionBackwardOperand {
    /// `[b, kv, g, q, d]`.
    Query,
    /// `[b, kv, s, d]`.
    Key,
    /// `[b, kv, s, dv]`.
    Value,
    /// `[b, kv, g, q, dv]`: the forward's output.
    Out,
    /// `[b, kv, g, q, dv]`: the loss's gradient against the output.
    OutGradient,
    /// `[b, kv, g, q]`: each query's logsumexp of its scaled scores, which the forward leaves.
    Logsumexp,
    /// `[b, kv, g, q]`: each query's `Σ_dv out_gradient · out`, which the query gradient's walk
    /// writes and the key gradient's reads.
    Delta,
    /// `[b, kv, g, q, d]`.
    QueryGradient,
    /// `[b, kv, s, d]`.
    KeyGradient,
    /// `[b, kv, s, dv]`.
    ValueGradient,
}

impl AttentionBackwardOperand {
    /// Every operand, in the order this kind names them.
    pub const ALL: [Self; 10] = [
        Self::Query,
        Self::Key,
        Self::Value,
        Self::Out,
        Self::OutGradient,
        Self::Logsumexp,
        Self::Delta,
        Self::QueryGradient,
        Self::KeyGradient,
        Self::ValueGradient,
    ];

    /// The dimensions this operand is bound along, outermost first, as each variant states them.
    pub fn dimensions(self) -> &'static [Dimension] {
        match self {
            Self::Query | Self::QueryGradient => &[B, KV, G, Q, D],
            Self::Key | Self::KeyGradient => &[B, KV, S, D],
            Self::Value | Self::ValueGradient => &[B, KV, S, DV],
            Self::Out | Self::OutGradient => &[B, KV, G, Q, DV],
            Self::Logsumexp | Self::Delta => &[B, KV, G, Q],
        }
    }

    /// The dimension this operand is bound innermost along: the one its lines run along.
    pub fn innermost(self) -> Dimension {
        let dimensions = self.dimensions();
        dimensions[dimensions.len() - 1]
    }
}

impl AttentionBackwardOperand {
    /// What a walk owned by queries asks of the operands it reads a row at a time: the output and
    /// its gradient read a line of each at a time for the dot product, so they share a width, and
    /// the logsumexp and the dot products read and written a value a query.
    pub(crate) fn query_rows() -> Vectorization<Self> {
        let mut rows = Self::key_rows();
        rows.require(VectorRequirement::Together {
            operand: Self::Out,
            with: Self::OutGradient,
        });
        rows
    }

    /// What a walk owned by keys asks of the queries' logsumexp and dot products: a value a
    /// query.
    pub(crate) fn key_rows() -> Vectorization<Self> {
        let mut rows = Vectorization::new();
        for operand in [Self::Logsumexp, Self::Delta] {
            rows.require(VectorRequirement::Elementwise { operand });
        }
        rows
    }
}

/// One value per operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionBackwardOperands<T> {
    pub query: T,
    pub key: T,
    pub value: T,
    pub out: T,
    pub out_gradient: T,
    pub logsumexp: T,
    pub delta: T,
    pub query_gradient: T,
    pub key_gradient: T,
    pub value_gradient: T,
}

impl<T: Copy> AttentionBackwardOperands<T> {
    /// The value `operand` holds.
    pub fn get(&self, operand: AttentionBackwardOperand) -> T {
        match operand {
            AttentionBackwardOperand::Query => self.query,
            AttentionBackwardOperand::Key => self.key,
            AttentionBackwardOperand::Value => self.value,
            AttentionBackwardOperand::Out => self.out,
            AttentionBackwardOperand::OutGradient => self.out_gradient,
            AttentionBackwardOperand::Logsumexp => self.logsumexp,
            AttentionBackwardOperand::Delta => self.delta,
            AttentionBackwardOperand::QueryGradient => self.query_gradient,
            AttentionBackwardOperand::KeyGradient => self.key_gradient,
            AttentionBackwardOperand::ValueGradient => self.value_gradient,
        }
    }
}

impl<T> AttentionBackwardOperands<T> {
    /// The value `f` gives each operand.
    pub fn from_fn(f: impl Fn(AttentionBackwardOperand) -> T) -> Self {
        use AttentionBackwardOperand as Operand;
        Self {
            query: f(Operand::Query),
            key: f(Operand::Key),
            value: f(Operand::Value),
            out: f(Operand::Out),
            out_gradient: f(Operand::OutGradient),
            logsumexp: f(Operand::Logsumexp),
            delta: f(Operand::Delta),
            query_gradient: f(Operand::QueryGradient),
            key_gradient: f(Operand::KeyGradient),
            value_gradient: f(Operand::ValueGradient),
        }
    }

    /// A value per operand, computed from each operand and its value here.
    pub fn map<U>(
        &self,
        f: impl Fn(AttentionBackwardOperand, &T) -> U,
    ) -> AttentionBackwardOperands<U> {
        let Ok(mapped) =
            self.try_map(|operand, value| Ok::<_, core::convert::Infallible>(f(operand, value)));
        mapped
    }

    /// A value per operand, computed from each operand and its value here, or the first error `f`
    /// gives.
    ///
    /// # Errors
    ///
    /// What `f` errs with.
    pub fn try_map<U, E>(
        &self,
        f: impl Fn(AttentionBackwardOperand, &T) -> Result<U, E>,
    ) -> Result<AttentionBackwardOperands<U>, E> {
        use AttentionBackwardOperand as Operand;
        Ok(AttentionBackwardOperands {
            query: f(Operand::Query, &self.query)?,
            key: f(Operand::Key, &self.key)?,
            value: f(Operand::Value, &self.value)?,
            out: f(Operand::Out, &self.out)?,
            out_gradient: f(Operand::OutGradient, &self.out_gradient)?,
            logsumexp: f(Operand::Logsumexp, &self.logsumexp)?,
            delta: f(Operand::Delta, &self.delta)?,
            query_gradient: f(Operand::QueryGradient, &self.query_gradient)?,
            key_gradient: f(Operand::KeyGradient, &self.key_gradient)?,
            value_gradient: f(Operand::ValueGradient, &self.value_gradient)?,
        })
    }
}
