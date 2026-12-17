use super::{B, ConvDimension, ConvProblem};
use cubecl::tile::Dimension;

/// A contraction cut into `piece_count` equal parts along one contracted dimension, each a sum of its
/// own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvSplit {
    pub along: Dimension,
    pub piece_count: usize,
}

impl ConvSplit {
    /// The split of `problem`, not split yet, into the most pieces up to `ceiling` that divide the
    /// batch or the first spatial dim exactly, the batch where both give as many, or `None` where
    /// neither divides. An uneven piece would read into the next one unchecked.
    pub fn of(problem: &ConvProblem, ceiling: usize) -> Option<Self> {
        let pieces_along = |along: Dimension| {
            let extent = problem.extent(along);
            let pieces = (2..=ceiling.min(extent))
                .rev()
                .find(|pieces| extent.is_multiple_of(*pieces))?;
            Some(Self {
                along,
                piece_count: pieces,
            })
        };
        let spatial = pieces_along(ConvDimension::Out(0).as_dimension());
        match (pieces_along(B), spatial) {
            (Some(batch), Some(spatial)) if spatial.piece_count > batch.piece_count => {
                Some(spatial)
            }
            (batch, spatial) => batch.or(spatial),
        }
    }
}
