//! What every split-keys merge computes alone: each query's slots, left by workers that each
//! walked a part of the keys, merged into its output and logsumexp. With `M` the slots' largest
//! max and `w_t = exp(max_t − M)`, the output is `Σ w_t · out_t / Σ w_t · sum_t` and the logsumexp
//! `M + ln Σ w_t · sum_t`; a query whose every slot saw nothing writes zeros and the minimum value.
//! Where there are sinks, each query's logit is one more score with a value of zero: it joins the
//! max and the sum, and a query that saw nothing writes zeros and its logit.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::zspace::shape;
use cubek_test_utils::{HostData, HostDataVec};

pub(crate) const F16: ElemType = ElemType::Float(FloatKind::F16);
pub(crate) const F32: ElemType = ElemType::Float(FloatKind::F32);

/// Whether a merge is handed sinks.
#[derive(Debug, Clone, Copy)]
pub(crate) enum MergeSinks {
    Absent,
    /// One logit with no value a query.
    PerQuery,
}

impl MergeSinks {
    /// Query `query`'s logit, where the merge is handed sinks.
    pub(crate) fn logit(self, query: usize) -> Option<f32> {
        match self {
            Self::Absent => None,
            Self::PerQuery => Some(cubek_test_utils::HostAttention::sink_ramp([1, 0, query])),
        }
    }

    /// The logits of `queries` queries, where the merge is handed sinks.
    pub(crate) fn logits(self, queries: usize) -> Option<Vec<f32>> {
        (0..queries).map(|query| self.logit(query)).collect()
    }
}

/// Slots on the host: every query's, the last query's empty, and what they merge to.
pub(crate) struct HostSlots {
    pub out: Vec<f32>,
    pub max: Vec<f32>,
    pub sum: Vec<f32>,
    queries: usize,
    splits: usize,
    val_dim: usize,
}

impl HostSlots {
    /// The slots of `queries` queries, `splits` each, `val_dim` wide. One slot of the first query
    /// saw nothing; every slot of the last did.
    pub(crate) fn new(queries: usize, splits: usize, val_dim: usize) -> Self {
        let slots = queries * splits;
        let mut max: Vec<f32> = (0..slots)
            .map(|i| ((i * 7) % 11) as f32 / 4.0 - 1.0)
            .collect();
        let mut sum: Vec<f32> = (0..slots)
            .map(|i| ((i * 5) % 9) as f32 / 2.0 + 1.0)
            .collect();
        let out = (0..slots * val_dim)
            .map(|i| ((i * 13) % 17) as f32 / 8.0 - 1.0)
            .collect();
        let empty = |slot: usize, max: &mut Vec<f32>, sum: &mut Vec<f32>| {
            max[slot] = f32::MIN;
            sum[slot] = 0.0;
        };
        empty(splits - 1, &mut max, &mut sum);
        for t in 0..splits {
            empty((queries - 1) * splits + t, &mut max, &mut sum);
        }
        Self {
            out,
            max,
            sum,
            queries,
            splits,
            val_dim,
        }
    }

    /// The merged output `[1, 1, 1, queries, val_dim]`, then the logsumexp `[1, 1, 1, queries]`,
    /// each query taking in its logit of `sinks` once.
    pub(crate) fn merged(&self, sinks: MergeSinks) -> [HostData; 2] {
        let (splits, val_dim) = (self.splits, self.val_dim);
        let mut out = Vec::with_capacity(self.queries * val_dim);
        let mut logsumexp = Vec::with_capacity(self.queries);
        for q in 0..self.queries {
            let slots = q * splits..(q + 1) * splits;
            let sink = sinks.logit(q);
            let merged = self.max[slots.clone()]
                .iter()
                .copied()
                .chain(sink)
                .fold(f32::MIN, f32::max);
            let weights: Vec<f32> = slots
                .clone()
                .map(|t| (self.max[t] - merged).exp())
                .collect();
            let total: f32 = slots
                .clone()
                .zip(&weights)
                .map(|(t, w)| self.sum[t] * w)
                .sum::<f32>()
                + sink.map_or(0.0, |sink| (sink - merged).exp());
            logsumexp.push(match total > 0.0 {
                true => merged + total.ln(),
                false => f32::MIN,
            });
            for d in 0..val_dim {
                let value: f32 = slots
                    .clone()
                    .zip(&weights)
                    .map(|(t, w)| self.out[t * val_dim + d] * w)
                    .sum();
                out.push(match total > 0.0 {
                    true => value / total,
                    false => 0.0,
                });
            }
        }
        [
            HostData::row_major(
                HostDataVec::F32(out),
                shape![1, 1, 1, self.queries, val_dim],
            ),
            HostData::row_major(HostDataVec::F32(logsumexp), shape![1, 1, 1, self.queries]),
        ]
    }

    /// The rows merged but left undivided: `Σ w_t · out_t` `[1, 1, 1, queries, val_dim]`, then
    /// the merged max `M` and `Σ w_t · sum_t`, each `[1, 1, 1, queries]`. A query whose every slot
    /// saw nothing weighs each slot by one, its max the minimum value.
    pub(crate) fn merged_partial(&self) -> [HostData; 3] {
        let (splits, val_dim) = (self.splits, self.val_dim);
        let mut out = Vec::with_capacity(self.queries * val_dim);
        let mut maxima = Vec::with_capacity(self.queries);
        let mut sums = Vec::with_capacity(self.queries);
        for q in 0..self.queries {
            let slots = q * splits..(q + 1) * splits;
            let merged = self.max[slots.clone()]
                .iter()
                .copied()
                .fold(f32::MIN, f32::max);
            let weights: Vec<f32> = slots
                .clone()
                .map(|t| (self.max[t] - merged).exp())
                .collect();
            maxima.push(merged);
            sums.push(
                slots
                    .clone()
                    .zip(&weights)
                    .map(|(t, w)| self.sum[t] * w)
                    .sum(),
            );
            for d in 0..val_dim {
                out.push(
                    slots
                        .clone()
                        .zip(&weights)
                        .map(|(t, w)| self.out[t * val_dim + d] * w)
                        .sum(),
                );
            }
        }
        let rows =
            |values| HostData::row_major(HostDataVec::F32(values), shape![1, 1, 1, self.queries]);
        [
            HostData::row_major(
                HostDataVec::F32(out),
                shape![1, 1, 1, self.queries, val_dim],
            ),
            rows(maxima),
            rows(sums),
        ]
    }
}
