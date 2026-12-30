//! How a strategy's walk owned by the keys takes the heads of a group, which all read the same
//! keys ([`KeyHeads`]), and the stages it launches for it ([`KeyHeadsBlueprint`]).

use cubek_compose::PreparedLaunch;

/// How the key walk's cubes take the heads of a group, which all read the same keys: which
/// stages a strategy launches for its keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyHeads {
    /// Each cube walks every head of the group in turn and writes its keys' gradients.
    Together,
    /// Each cube walks one head and adds its part of the keys' gradients into sums every cube of
    /// the group adds into, which a second stage casts once they are done. Under a causal mask
    /// the cube with the first keys walks every query of every head; apart, its heads run side by
    /// side.
    Apart,
}

impl KeyHeads {
    /// Returns whether group heads run on separate cubes.
    pub(crate) const fn is_apart(self) -> bool {
        matches!(self, Self::Apart)
    }
}

/// Nothing for heads together, so the settings that hold it keep their names.
impl core::fmt::Display for KeyHeads {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Together => Ok(()),
            Self::Apart => write!(f, " key_heads=apart"),
        }
    }
}

/// What a strategy launches for its keys' and values' gradients, as its [`KeyHeads`] says: the
/// walk owned by the keys alone with the heads together, or the walk adding into sums then the
/// copy-cast out of them with the heads apart.
#[derive(Debug, Clone)]
pub enum KeyHeadsBlueprint<W = PreparedLaunch> {
    /// The walk, which writes the gradients directly.
    Together(W),
    /// The walk, which adds into the [`KeyGradientSums`](crate::kernels::KeyGradientSums), then
    /// the plane copy-cast out of those sums.
    Apart { sums: W, cast: PreparedLaunch },
}
