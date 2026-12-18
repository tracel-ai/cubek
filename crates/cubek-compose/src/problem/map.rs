//! Pointwise map operations ([`MapOp`]) and pseudorandom distribution kinds ([`DistributionKind`]).

use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::Dimension;
use cubek_std::operand::TensorId;

/// Probability distribution drawn by a pointwise pseudorandom generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum DistributionKind {
    /// Continuous uniform distribution.
    Uniform,
    /// Gaussian (normal) distribution.
    Normal,
    /// Bernoulli indicator distribution.
    Bernoulli,
}

/// Pointwise operation whose output at each point depends only on input values at that point and
/// its coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapOp {
    /// Passes the input through unchanged.
    Identity,
    /// Converts values to the output operand's element type.
    Cast,
    /// Elementwise addition.
    Add,
    /// Elementwise subtraction.
    Sub,
    /// Elementwise multiplication.
    Mul,
    /// Elementwise division.
    Div,
    /// Elementwise division by the extent of `dim` in the composition's space, cast to float.
    DivExtent {
        /// Dimension whose extent divides each element of the input operand.
        dim: Dimension,
    },
    /// Affine scale-and-bias transform.
    ScaleBias,
    /// Reciprocal square root with additive epsilon (`1 / sqrt(x + eps)`), reading `x` from its
    /// first input operand and `eps` from its second input operand.
    RsqrtEps,
    /// Sigmoid-weighted linear unit (`x * sigmoid(x)`).
    Silu,
    /// Selects coordinate `index` along role dimension `dim`, dropping `dim` from the output
    /// subspace.
    Restrict {
        /// Dimension whose indices distinguish distinct roles.
        dim: Dimension,
        /// Coordinate index selected along `dim`.
        index: usize,
    },
    /// Base-2 exponential.
    Exp2,
    /// Rotary position embedding over paired halves selected by projection or role restriction.
    Rotary {
        /// Optional device-side position tensor indexing the rotation table.
        device_pos_input: Option<TensorId>,
    },
    /// Additive or causal attention score mask.
    AttentionMask {
        /// Whether future key positions are masked out.
        causal: bool,
        /// Optional scalar or tensor specifying a sliding-window size.
        window_input: Option<TensorId>,
        /// Whether ALiBi linear position biases are added.
        alibi: bool,
    },
    /// Quantizes values into `target_scheme`.
    QuantizeTo {
        /// Destination quantization scheme.
        target_scheme: QuantScheme,
    },
    /// Generates pseudorandom samples from the given distribution.
    Prng(DistributionKind),
    /// Linear combination of input operands.
    LinearCombine,
    /// Rectified linear unit multiplied by a second operand (`relu(x) * y`).
    ReluMul,
    /// Writes zero to every coordinate of the output operand.
    Zero,
}
