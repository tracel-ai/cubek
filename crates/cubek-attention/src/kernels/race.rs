//! Which kernels race a call ([`AttentionRace`]).

use crate::kernels::{
    AttentionKernel, AttentionKey, AttentionRoutineProblem, QueryDimension, QueryLayout,
};

/// The kind of call a measurement races, and the kernels it races: a single query of dense
/// queries, or any other call. Queries lying end to end race as many, whatever their count.
///
/// # Guarantees
///
/// A problem and its key race alike: [`from_key`](Self::from_key) of the key
/// [`AttentionKey::at_depth`] builds from a problem is [`from_problem`](Self::from_problem) of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionRace {
    /// One query a sequence, dense: a decode step.
    OneQuery,
    /// Several queries a sequence, or queries end to end.
    ManyQueries,
}

impl AttentionRace {
    /// The race of the call `key` describes.
    pub fn from_key(key: &AttentionKey) -> Self {
        match (key.query_layout, key.query_count) {
            (QueryLayout::Dense { .. }, 1) => Self::OneQuery,
            _ => Self::ManyQueries,
        }
    }

    /// The race of `problem`'s call: a group's heads read along the queries are one query.
    pub fn from_problem(problem: &AttentionRoutineProblem) -> Self {
        match (problem.queries, problem.query_count) {
            (
                QueryLayout::Dense {
                    dimension: QueryDimension::GroupHeads,
                },
                _,
            )
            | (
                QueryLayout::Dense {
                    dimension: QueryDimension::Positions,
                },
                1,
            ) => Self::OneQuery,
            _ => Self::ManyQueries,
        }
    }

    /// The kernel a rule runs first in this race.
    pub fn lead(self) -> AttentionKernel {
        match self {
            Self::OneQuery => AttentionKernel::HypercubeLastArrivalShuffle,
            Self::ManyQueries => AttentionKernel::CubeStaged,
        }
    }

    /// The kernels this race measures, the unit routine first.
    pub fn kernels(self) -> &'static [AttentionKernel] {
        match self {
            Self::OneQuery => &[
                AttentionKernel::Unit,
                AttentionKernel::CubeStaged,
                AttentionKernel::CubeShuffle,
                AttentionKernel::HypercubeLastArrivalShuffle,
                AttentionKernel::HypercubeShufflePartial,
                AttentionKernel::HypercubeLastArrivalFragment,
                AttentionKernel::HypercubeFragmentPartial,
            ],
            Self::ManyQueries => &[
                AttentionKernel::Unit,
                AttentionKernel::CubeStaged,
                AttentionKernel::CubeShuffle,
                AttentionKernel::HypercubeLastArrivalFragment,
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{AttentionScoring, AttentionVisibility, ScoreScale};
    use cubecl::ir::{ElemType, FloatKind};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn scoring() -> AttentionScoring {
        AttentionScoring {
            visibility: AttentionVisibility::All,
            scale: ScoreScale::Standard,
        }
    }

    /// Queries end to end race as many, one a sequence or not, read off the key or the problem.
    #[test]
    fn end_to_end_queries_race_many_queries() {
        let problem = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 4 },
            ..AttentionRoutineProblem::dense((4, 8, 2), (1, 256), (64, 64), F16)
        };
        assert_eq!(
            AttentionRace::from_problem(&problem),
            AttentionRace::ManyQueries
        );
        let key = AttentionKey::at_depth(&problem, scoring(), false, 256);
        assert_eq!(AttentionRace::from_key(&key), AttentionRace::ManyQueries);
    }

    /// A dense single query races one query, its group read along the queries or not.
    #[test]
    fn a_dense_single_query_races_one_query() {
        let positions = AttentionRoutineProblem::dense((1, 8, 2), (1, 256), (64, 64), F16);
        let group_heads = AttentionRoutineProblem {
            group_count: 1,
            query_count: 4,
            queries: QueryLayout::Dense {
                dimension: QueryDimension::GroupHeads,
            },
            ..positions.clone()
        };
        for problem in [positions, group_heads] {
            assert_eq!(
                AttentionRace::from_problem(&problem),
                AttentionRace::OneQuery
            );
            let key = AttentionKey::at_depth(&problem, scoring(), false, 256);
            assert_eq!(AttentionRace::from_key(&key), AttentionRace::OneQuery);
        }
    }
}
