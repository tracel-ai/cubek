use cubecl::frontend::OwnedTensor;
use cubecl::{self as cubecl, cube, prelude::*};

/// How many keys past its own position each query of one sequence also sees.
///
/// # Assumptions
///
/// `counts` is `[b, q]`, or `[1, Σ q_b]` for queries lying end to end, and holds an entry.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct QueryLookahead {
    pub counts: OwnedTensor<u32>,
    pub sequence: usize,
    /// Where the sequence's queries start among those lying end to end, zero otherwise.
    pub first_query: u32,
}

#[cube]
impl QueryLookahead {
    /// The count of the sequence's query `query`, at most `attended`; a sequence past the rows
    /// reads the last.
    ///
    /// # Guarantees
    ///
    /// A query past the columns, as a padded box holds, reads the last.
    pub fn at(&self, query: u32, attended: u32) -> u32 {
        QueryLookahead::entry(
            &self.counts,
            self.sequence,
            (self.first_query + query) as usize,
        )
        .min(attended)
    }

    /// The exclusive reach, a query's position sum plus its count, of the keys some query of
    /// `[q_origin, q_origin + query_count)` sees, or, with `intersect`, of those every one sees.
    ///
    /// # Assumptions
    ///
    /// `q_origin + query_count + queries_end + attended <= usize::MAX`.
    pub fn box_reach(
        &self,
        q_origin: usize,
        query_count: usize,
        queries_end: usize,
        attended: usize,
        #[comptime] intersect: bool,
    ) -> usize {
        let cap = attended as u32;
        let mut reach = self.reach(q_origin, queries_end, cap);
        for j in 1..query_count {
            let next = self.reach(q_origin + j, queries_end, cap);
            if comptime!(intersect) {
                reach = reach.min(next);
            } else {
                reach = reach.max(next);
            }
        }
        reach
    }
}

#[cube]
impl QueryLookahead {
    /// The exclusive reach of query `query` alone.
    fn reach(&self, query: usize, queries_end: usize, attended: u32) -> usize {
        query + 1usize + queries_end + self.at(query as u32, attended) as usize
    }

    /// Entry `[row, column]` of `counts`, each capped to the last there is.
    fn entry(counts: &Tensor<u32>, row: usize, column: usize) -> u32 {
        let row = row.min(counts.shape(0) - 1);
        let column = column.min(counts.shape(1) - 1);
        counts[row * counts.stride(0) + column * counts.stride(1)]
    }
}
