//! Unified matmul strategy ([`MatmulStrategy`]).

use core::fmt::{Display, Formatter};

#[cfg(feature = "multi-level")]
use crate::multi_level;
#[cfg(feature = "tiled")]
use cubek_compose::{PlanSettings, Strategy as ComposeStrategy};

/// Compatibility alias for [`MatmulStrategy`].
pub type Strategy = MatmulStrategy;

/// How [`Matmul`](crate::Matmul) selects and configures its kernel.
#[derive(Clone, Default)]
pub enum MatmulStrategy {
    /// Heuristic selection through `cubek-compose` (with multi-level fallback for legacy bindings).
    #[default]
    Heuristic,
    /// Run a pinned `cubek-compose` [`PlanSettings`] configuration (e.g. an autotune winner).
    #[cfg(feature = "tiled")]
    Configured(PlanSettings),
    /// Run a legacy multi-level (batch/global/stage/tile) matmul strategy.
    #[cfg(feature = "multi-level")]
    MultiLevel(multi_level::Strategy),
}

#[cfg(feature = "tiled")]
impl MatmulStrategy {
    /// Translate this strategy into a `cubek-compose` [`Strategy`](ComposeStrategy).
    pub fn as_compose_strategy(&self) -> ComposeStrategy {
        match self {
            Self::Configured(settings) => ComposeStrategy::Configured(settings.clone()),
            _ => ComposeStrategy::Heuristic,
        }
    }
}

#[cfg(feature = "tiled")]
impl From<PlanSettings> for MatmulStrategy {
    fn from(settings: PlanSettings) -> Self {
        Self::Configured(settings)
    }
}

#[cfg(feature = "multi-level")]
impl From<multi_level::Strategy> for MatmulStrategy {
    fn from(strategy: multi_level::Strategy) -> Self {
        Self::MultiLevel(strategy)
    }
}

impl Display for MatmulStrategy {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Heuristic => f.write_str("matmul_heuristic"),
            #[cfg(feature = "tiled")]
            Self::Configured(_) => f.write_str("matmul_configured"),
            #[cfg(feature = "multi-level")]
            Self::MultiLevel(strategy) => Display::fmt(strategy, f),
        }
    }
}
