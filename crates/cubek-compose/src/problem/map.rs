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
    /// Affine scale-and-bias transform.
    ScaleBias,
    /// Reciprocal square root with additive epsilon read from a scalar operand.
    RsqrtEps {
        /// Scalar tensor providing epsilon.
        eps_input: TensorId,
    },
    /// Sigmoid-weighted linear unit (`x * sigmoid(x)`).
    Silu,
    /// Gated SiLU (`silu(gate) * up`) reading gate and up along `role_dim`.
    GatedSilu {
        /// Dimension whose two indices distinguish the gate and up roles.
        role_dim: Dimension,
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
