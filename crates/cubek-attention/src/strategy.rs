//! How an [`Attention`](crate::Attention) chooses its kernel ([`AttentionStrategy`]).

use crate::kernels::{AttentionKernel, AttentionRoutineSettings};

/// How an attention chooses its kernel: by rule, one kernel at its lead, or one kernel at one
/// setting.
///
/// # Guarantees
///
/// - [`Heuristic`](Self::Heuristic) runs the kernels its race names in rule order, each at its
///   lead, and falls back to the next only where one declines as unsupported. Over a float cache
///   the chain ends on the unit routine. Over a packed cache it runs only the kernels that read
///   one, and returns the last decline where none serves.
/// - [`Specific`](Self::Specific) and [`Configured`](Self::Configured) run their kernel alone, with
///   no fallback, and decline a kernel that reads no packed cache over a packed cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttentionStrategy {
    #[default]
    Heuristic,
    Specific(AttentionKernel),
    Configured(AttentionRoutineSettings),
}
