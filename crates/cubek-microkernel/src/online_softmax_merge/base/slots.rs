use cubecl::{self as cubecl, cube, prelude::*};

/// A box of queries of one head as the slots hold them: the first query's position as the
/// output's `(b, kv, g, q)`, its index in the slots' order, and how many of the box's queries the
/// problem holds.
///
/// Query `q` of head `g` of key head `kv` in batch `b` is one row of the slots, and each of the
/// `splits` cubes sharing its box holds a slot of it, `t`: the slots' max and sum lie at
/// `(((b · kv_heads + kv) · group + g) · queries + q) · splits + t`, shaped `[b, kv, g, q,
/// splits]`, and the slots' output holds the row's lines there as
/// [`PlaneOnlineSoftmaxMergeMicrokernel`](crate::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel) lays them out.
#[derive(CubeType, Clone)]
pub struct SplitStateBox {
    pub batch: usize,
    pub kv: usize,
    pub head: usize,
    pub first_query: usize,
    /// First query index along the output's query axis: equals [`first_query`](Self::first_query)
    /// for dense outputs, or the sequence's packed run start plus `first_query` when sequences lie
    /// end to end.
    pub out_first_query: usize,
    /// The head's index in the slots' order, `(b · kv_heads + kv) · group + g`.
    pub head_index: usize,
    /// The first query's row of the slots.
    pub first_row: usize,
    /// Queries of the box the problem holds, from the first: none for a head past the group,
    /// which a cube holding several heads overhangs where they do not divide it.
    pub seq_q: usize,
}

#[cube]
impl SplitStateBox {
    /// The box of `queries` queries of head `head` of key head `kv` in batch `batch` from query
    /// position `first_query`, in slots shaped as `slot_max`.
    pub fn new<EA: Float>(
        // Read only, taken as the kernel holds it: cube code passes no `&mut` where a `&` is asked.
        slot_max: &mut Tensor<EA>,
        batch: usize,
        kv: usize,
        head: usize,
        first_query: usize,
        #[comptime] queries: usize,
    ) -> SplitStateBox {
        let (kv_heads, group, held_queries) =
            (slot_max.shape(1), slot_max.shape(2), slot_max.shape(3));

        let mut held = 0usize;
        if head < group && held_queries > first_query {
            held = held_queries - first_query;
        }

        let head_index = (batch * kv_heads + kv) * group + head;
        SplitStateBox {
            batch,
            kv,
            head,
            first_query,
            out_first_query: first_query,
            head_index,
            first_row: head_index * held_queries + first_query,
            seq_q: held.min(queries),
        }
    }

    /// Relocates this box's output rows into a packed sequence run starting at `run_start` with
    /// `run_queries` queries, clamping [`seq_q`](Self::seq_q) to the sequence's remaining rows so
    /// padding queries past the sequence's end are never written.
    pub fn in_output_run(&self, run_start: usize, run_queries: usize) -> SplitStateBox {
        let mut remaining = 0usize;
        if run_queries > self.first_query {
            remaining = run_queries - self.first_query;
        }
        SplitStateBox {
            batch: self.batch,
            kv: self.kv,
            head: self.head,
            first_query: self.first_query,
            out_first_query: run_start + self.first_query,
            head_index: self.head_index,
            first_row: self.first_row,
            seq_q: self.seq_q.min(remaining),
        }
    }
}

/// What divides a row by its probabilities' `sum`, zero where `sum <= 0` (no key was seen).
#[cube]
pub fn row_normalizer<EA: Float>(sum: EA) -> EA {
    select(
        sum > EA::from_int(0),
        EA::from_int(1) / sum,
        EA::from_int(0),
    )
}

/// Merged row logsumexp `max + ln(sum)`, or `EA::min_value()` when `sum <= 0` (no key was seen).
#[cube]
pub fn merged_logsumexp<EA: Float>(max: EA, sum: EA) -> EA {
    select(sum > EA::from_int(0), max + sum.ln(), EA::min_value())
}
