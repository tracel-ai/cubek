//! Pseudorandom distribution descriptors ([`PrngDistribution`]).

/// Probability distribution sampled by a coordinate-seeded pseudorandom map operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PrngDistribution {
    /// Uniform distribution over a half-open interval `[lower, upper)`.
    Uniform,
    /// Normal distribution parameterized by mean and standard deviation.
    Normal,
    /// Bernoulli distribution parameterized by success probability `p`.
    Bernoulli,
}

impl PrngDistribution {
    /// Number of output vector lines produced by a single draw of this distribution.
    pub const fn lines_per_draw_count(self) -> usize {
        match self {
            Self::Uniform | Self::Bernoulli => 1,
            Self::Normal => 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PrngDistribution;

    #[test]
    fn distributions_report_lines_per_draw() {
        assert_eq!(PrngDistribution::Uniform.lines_per_draw_count(), 1);
        assert_eq!(PrngDistribution::Normal.lines_per_draw_count(), 2);
        assert_eq!(PrngDistribution::Bernoulli.lines_per_draw_count(), 1);
    }
}
