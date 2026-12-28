use cubek_std::band::BandVisibility as AttentionVisibility;
use serde::{Deserialize, Serialize};

/// How a query scores the keys: which of them it sees, and the scale its dot products take
/// before the softmax.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionScoring {
    pub visibility: AttentionVisibility,
    pub scale: ScoreScale,
}

impl AttentionScoring {
    /// `visibility` at the standard scale, `1 / sqrt(head_dim)`.
    pub fn standard(visibility: AttentionVisibility) -> Self {
        Self {
            visibility,
            scale: ScoreScale::Standard,
        }
    }
}

/// The scale an attention's scores take before the softmax: the standard `1 / sqrt(head_dim)`
/// or a custom scale. Two custom scales are equal where their bits are.
///
/// # Guarantees
///
/// A launch takes the standard scale over the keys' head dim: a query read wider than its keys,
/// as one followed by its QJL projection is, scores at its keys' scale.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum ScoreScale {
    /// `1 / sqrt(head_dim)`, read off the head the scores are taken over.
    Standard,
    /// A custom scale set by the model.
    Custom(f32),
}

impl ScoreScale {
    /// The scale of scores taken over heads of `head_dim` features.
    pub fn value_for_head_dim(self, head_dim: usize) -> f32 {
        match self {
            Self::Standard => 1.0 / (head_dim as f32).sqrt(),
            Self::Custom(scale) => scale,
        }
    }
}

impl ScoreScale {
    /// The bits of a custom scale, none for the standard one: what equality and hashing compare.
    fn identity(self) -> Option<u32> {
        match self {
            Self::Standard => None,
            Self::Custom(scale) => Some(scale.to_bits()),
        }
    }
}

impl PartialEq for ScoreScale {
    fn eq(&self, other: &Self) -> bool {
        self.identity() == other.identity()
    }
}

impl Eq for ScoreScale {}

impl core::hash::Hash for ScoreScale {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.identity().hash(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard scale over a head of 128 features is `1 / √128`.
    #[test]
    fn the_standard_scale_is_the_inverse_root_of_the_head_dim() {
        let scale = ScoreScale::Standard.value_for_head_dim(128);

        assert_eq!(scale, 1.0 / 128f32.sqrt());
    }

    /// A custom scale is taken whatever the head dim.
    #[test]
    fn a_custom_scale_ignores_the_head_dim() {
        let scale = ScoreScale::Custom(0.25).value_for_head_dim(128);

        assert_eq!(scale, 0.25);
    }
}
