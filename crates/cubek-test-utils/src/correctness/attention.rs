//! Forward attention on the host: the reference both float and packed caches are checked against.

/// Vectors as a packed cache stores them, read on the host: vector `v`'s `coords` coordinates lie
/// low first in its words as `bits`-wide indices into `codebook`, and the vector is scaled by
/// `norms[v]`.
pub struct PackedVectors<'a> {
    /// Every vector's words, one vector's after another's.
    pub words: &'a [u32],
    pub norms: &'a [f32],
    pub codebook: &'a [f32],
    pub bits: u32,
    pub coords: usize,
}

impl PackedVectors<'_> {
    /// Coordinate `coord` of vector `vector`, decoded.
    pub fn decoded(&self, vector: usize, coord: usize) -> f64 {
        let per_word = 32 / self.bits as usize;
        let word = self.words[vector * self.coords.div_ceil(per_word) + coord / per_word];
        let index = (word >> ((coord % per_word) as u32 * self.bits)) & ((1 << self.bits) - 1);
        self.codebook[index as usize] as f64 * self.norms[vector] as f64
    }
}

/// One query's attention on the host, in `f64`: the softmax of its dot products with the keys it
/// sees, each times `scale`, weighting their values. The one reference forward attention is
/// checked against, over a float cache or a packed one, its keys and values read through the
/// closures a caller passes: scales, pages and listed blocks are the caller's to apply there, and
/// which keys a query sees, under a visibility or a mask, is the caller's `seen`.
pub struct HostAttention {
    pub scale: f64,
}

/// What one query's attention writes: its output and the logsumexp of its scores.
#[derive(Debug, Clone, PartialEq)]
pub struct HostAttended {
    /// The output, a value's width.
    pub out: Vec<f64>,
    /// `ln Σ exp(score)` over the keys the query sees, `-∞` where it sees none.
    pub logsumexp: f64,
}

impl HostAttention {
    /// The dot products of `query` with the keys `seen` names, each times the scale, in the order
    /// `seen` names them: key `j`'s coordinate `d` is `key(j, d)`.
    pub fn scores(
        &self,
        query: &[f64],
        seen: &[usize],
        key: impl Fn(usize, usize) -> f64,
    ) -> Vec<f64> {
        seen.iter()
            .map(|&j| {
                let dot: f64 = query.iter().enumerate().map(|(d, q)| q * key(j, d)).sum();
                dot * self.scale
            })
            .collect()
    }

    /// The attention of `query` over the keys `seen` names, its output `val_dim` wide: key `j`'s
    /// coordinate `d` is `key(j, d)`, and its value's coordinate `c` is `value(j, c)`. A query that
    /// sees no key outputs zeros.
    pub fn attend(
        &self,
        query: &[f64],
        seen: &[usize],
        key: impl Fn(usize, usize) -> f64,
        value: impl Fn(usize, usize) -> f64,
        val_dim: usize,
    ) -> HostAttended {
        self.attend_biased(query, seen, key, |_| 0.0, value, val_dim)
    }

    /// [`attend`](Self::attend) with `bias(j)` added to key `j`'s score.
    pub fn attend_biased(
        &self,
        query: &[f64],
        seen: &[usize],
        key: impl Fn(usize, usize) -> f64,
        bias: impl Fn(usize) -> f64,
        value: impl Fn(usize, usize) -> f64,
        val_dim: usize,
    ) -> HostAttended {
        let scores: Vec<f64> = self
            .scores(query, seen, key)
            .into_iter()
            .zip(seen)
            .map(|(score, &j)| score + bias(j))
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|score| (score - max).exp()).collect();
        let total: f64 = weights.iter().sum();
        let out = (0..val_dim)
            .map(|c| {
                seen.iter()
                    .zip(&weights)
                    .map(|(&j, weight)| weight / total * value(j, c))
                    .sum()
            })
            .collect();
        HostAttended {
            out,
            logsumexp: max + total.ln(),
        }
    }
}
