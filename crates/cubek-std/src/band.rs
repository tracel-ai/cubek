//! Diagonal and sliding-window band visibility descriptors ([`BandVisibility`], [`BandAnchor`]).

use core::num::NonZeroUsize;
use serde::{Deserialize, Serialize};

/// Where a causal band's rows align along the step axis, placing the band diagonal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BandAnchor {
    /// Rows align with the last positions of the step axis: the last row sees every step and each
    /// row before it one fewer.
    Last,
    /// Rows align with the first positions of the step axis: row `r` sees steps up to `r`.
    First,
}

/// Which steps along the step axis each row sees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BandVisibility {
    /// Every step along the step axis.
    All,
    /// No step past the row's own position, aligned as `anchor` states.
    Causal {
        /// Alignment of rows along the step axis.
        anchor: BandAnchor,
    },
    /// No step past the row's own position and none `window_count` or more before it: each row
    /// sees itself and the `window_count - 1` positions before it.
    Window {
        /// Number of visible positions in each row's sliding window.
        window_count: NonZeroUsize,
        /// Alignment of rows along the step axis.
        anchor: BandAnchor,
    },
    /// The last `window_count` steps regardless of row position.
    Trailing {
        /// Number of visible positions at the tail of the step axis.
        window_count: NonZeroUsize,
    },
}

impl BandVisibility {
    /// Constructs a visibility from a causality flag, an optional window size, and an anchor.
    ///
    /// # Guarantees
    ///
    /// - Returns [`All`](Self::All) when `!causal` and `window_count` is `None`.
    /// - Returns [`Causal`](Self::Causal) when `causal` and `window_count` is `None`.
    /// - Returns [`Window`](Self::Window) when `causal` and `window_count` is `Some`.
    /// - Returns [`Trailing`](Self::Trailing) when `!causal` and `window_count` is `Some`.
    pub const fn new(causal: bool, window_count: Option<NonZeroUsize>, anchor: BandAnchor) -> Self {
        match (causal, window_count) {
            (false, None) => Self::All,
            (true, None) => Self::Causal { anchor },
            (true, Some(window_count)) => Self::Window {
                window_count,
                anchor,
            },
            (false, Some(window_count)) => Self::Trailing { window_count },
        }
    }

    /// Returns whether rows see no step past their own position.
    pub const fn is_causal(self) -> bool {
        self.anchor().is_some()
    }

    /// Returns the row-to-step alignment when this visibility is causal.
    pub const fn anchor(self) -> Option<BandAnchor> {
        match self {
            Self::Causal { anchor } | Self::Window { anchor, .. } => Some(anchor),
            Self::All | Self::Trailing { .. } => None,
        }
    }

    /// Returns the sliding window span when a lower bound restricts visible steps.
    pub const fn window_count(self) -> Option<NonZeroUsize> {
        match self {
            Self::All | Self::Causal { .. } => None,
            Self::Window { window_count, .. } | Self::Trailing { window_count } => {
                Some(window_count)
            }
        }
    }

    /// Specializes this visibility for a single row placed at the last step position:
    /// [`Causal`](Self::Causal) becomes [`All`](Self::All) and [`Window`](Self::Window) becomes
    /// [`Trailing`](Self::Trailing).
    pub const fn of_last_position(self) -> Self {
        Self::new(false, self.window_count(), BandAnchor::Last)
    }
}

#[cfg(test)]
mod tests {
    use super::{BandAnchor, BandVisibility};
    use core::num::NonZeroUsize;

    #[test]
    fn constructor_maps_all_four_combinations() {
        let w = NonZeroUsize::new(8).expect("non-zero");
        assert_eq!(
            BandVisibility::new(false, None, BandAnchor::Last),
            BandVisibility::All
        );
        assert_eq!(
            BandVisibility::new(true, None, BandAnchor::First),
            BandVisibility::Causal {
                anchor: BandAnchor::First
            }
        );
        assert_eq!(
            BandVisibility::new(true, Some(w), BandAnchor::Last),
            BandVisibility::Window {
                window_count: w,
                anchor: BandAnchor::Last
            }
        );
        assert_eq!(
            BandVisibility::new(false, Some(w), BandAnchor::First),
            BandVisibility::Trailing { window_count: w }
        );
    }

    #[test]
    fn queries_match_each_variant() {
        let w = NonZeroUsize::new(4).expect("non-zero");

        assert!(!BandVisibility::All.is_causal());
        assert_eq!(BandVisibility::All.anchor(), None);
        assert_eq!(BandVisibility::All.window_count(), None);

        let causal = BandVisibility::Causal {
            anchor: BandAnchor::First,
        };
        assert!(causal.is_causal());
        assert_eq!(causal.anchor(), Some(BandAnchor::First));
        assert_eq!(causal.window_count(), None);

        let window = BandVisibility::Window {
            window_count: w,
            anchor: BandAnchor::Last,
        };
        assert!(window.is_causal());
        assert_eq!(window.anchor(), Some(BandAnchor::Last));
        assert_eq!(window.window_count(), Some(w));

        let trailing = BandVisibility::Trailing { window_count: w };
        assert!(!trailing.is_causal());
        assert_eq!(trailing.anchor(), None);
        assert_eq!(trailing.window_count(), Some(w));
    }

    #[test]
    fn of_last_position_drops_causality_and_keeps_window() {
        let w = NonZeroUsize::new(16).expect("non-zero");
        assert_eq!(
            BandVisibility::Causal {
                anchor: BandAnchor::First
            }
            .of_last_position(),
            BandVisibility::All
        );
        assert_eq!(
            BandVisibility::Window {
                window_count: w,
                anchor: BandAnchor::Last
            }
            .of_last_position(),
            BandVisibility::Trailing { window_count: w }
        );
        assert_eq!(BandVisibility::All.of_last_position(), BandVisibility::All);
        assert_eq!(
            BandVisibility::Trailing { window_count: w }.of_last_position(),
            BandVisibility::Trailing { window_count: w }
        );
    }
}
