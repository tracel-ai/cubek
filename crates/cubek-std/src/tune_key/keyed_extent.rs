use serde::{Deserialize, Serialize};

/// Canonical `O(log N)` representative of an operand extent for an autotune key.
///
/// # Guarantees
///
/// - [`extent_count`](Self::extent_count) is always at least `1` (`0` maps to `1`).
/// - Every constructor is idempotent on the [`extent_count`](Self::extent_count) it returns for
///   fixed cap/alignment/cutoff parameters.
/// - For extents in `1..=N`, every constructor produces `O(log N)` distinct values.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, PartialOrd, Ord, Serialize, Deserialize)]
pub struct KeyedExtent {
    count: usize,
}

impl KeyedExtent {
    /// Highest power of two representable in `usize`.
    const MAX_POW2_COUNT: usize = 1usize << (usize::BITS - 1);

    /// Ceiling power-of-two bucket for `extent_count`, preserving exact power-of-two divisibility
    /// up to `max_alignment_count`. Extents above `2^(BITS - 1)` saturate at `2^(BITS - 1)` while
    /// keeping their encoded divisibility.
    ///
    /// # Assumptions
    ///
    /// - `max_alignment_count` is a power of two (`>= 1`) and `<= 2^(BITS - 2)`.
    ///
    /// # Guarantees
    ///
    /// - Preserves the unit boundary: `extent_count == 1` if and only if `self.extent_count() == 1`
    ///   (for `extent_count >= 1`).
    /// - Preserves power-of-two divisibility up to `max_alignment_count`.
    ///
    /// # Panics
    ///
    /// - If `max_alignment_count` is not a power of two or exceeds `2^(BITS - 2)`.
    pub fn ceil_pow2(extent_count: usize, max_alignment_count: usize) -> Self {
        assert!(
            max_alignment_count.is_power_of_two()
                && max_alignment_count <= Self::MAX_POW2_COUNT / 2,
            "max_alignment_count must be a power of two <= 2^(BITS - 2)"
        );
        let extent = extent_count.max(1);
        let bucket = extent
            .checked_next_power_of_two()
            .unwrap_or(Self::MAX_POW2_COUNT);
        let align = pow2_factor(extent).min(max_alignment_count);
        Self {
            count: encode_ceil(bucket, align, max_alignment_count),
        }
    }

    /// As [`ceil_pow2`](Self::ceil_pow2), capping the bucket ceiling at `max_extent_count`.
    ///
    /// # Assumptions
    ///
    /// - `max_extent_count` and `max_alignment_count` are powers of two (`>= 1`).
    /// - Either `max_alignment_count == 1` or `max_extent_count >= 2 * max_alignment_count`.
    ///
    /// # Guarantees
    ///
    /// - `self.extent_count() <= max_extent_count`.
    /// - Preserves power-of-two divisibility up to `max_alignment_count`.
    ///
    /// # Panics
    ///
    /// - If its Assumptions on `max_extent_count` or `max_alignment_count` are broken.
    pub fn ceil_pow2_capped(
        extent_count: usize,
        max_extent_count: usize,
        max_alignment_count: usize,
    ) -> Self {
        assert!(
            max_extent_count.is_power_of_two() && max_alignment_count.is_power_of_two(),
            "bucket ceiling and alignment ceiling must be powers of two"
        );
        assert!(
            max_alignment_count == 1 || max_alignment_count <= max_extent_count / 2,
            "capped ceiling must hold every encoded alignment"
        );
        let extent = extent_count.max(1);
        let bucket = extent.min(max_extent_count).next_power_of_two();
        let align = pow2_factor(extent).min(max_alignment_count);
        Self {
            count: encode_ceil(bucket, align, max_alignment_count),
        }
    }

    /// Floor power-of-two bucket for `extent_count`, preserving exact power-of-two divisibility
    /// up to `max_alignment_count`.
    ///
    /// Because every `width = 2^w` dividing `extent_count` satisfies
    /// `floor_pow2(extent_count / width) == floor_pow2(rep / width)`, routines that snap unit
    /// counts to a power of two below `extent_count / width` select the same count on every call
    /// sharing this representative.
    ///
    /// # Assumptions
    ///
    /// - `max_alignment_count` is a power of two (`>= 1`).
    ///
    /// # Guarantees
    ///
    /// - Preserves power-of-two divisibility up to `max_alignment_count` and
    ///   `(extent_count / width).ilog2()` for every power-of-two `width <= max_alignment_count`
    ///   dividing `extent_count`.
    ///
    /// # Panics
    ///
    /// - If `max_alignment_count` is not a power of two.
    pub fn floor_pow2(extent_count: usize, max_alignment_count: usize) -> Self {
        assert!(
            max_alignment_count.is_power_of_two(),
            "max_alignment_count must be a power of two"
        );
        let extent = extent_count.max(1);
        let floor = 1usize << extent.ilog2();
        let align = pow2_factor(extent).min(max_alignment_count);
        let count = match align < max_alignment_count && align < floor {
            true => floor + align,
            false => floor,
        };
        Self { count }
    }

    /// Ceiling power-of-two bucket refined by upper-bound admission `cutoffs`.
    ///
    /// # Assumptions
    ///
    /// - For cutoff side preservation, `extent_count >= 1` and each `cutoff >= 1`.
    ///
    /// # Guarantees
    ///
    /// - For every `cutoff` in `cutoffs` with `cutoff >= 1` and `extent_count >= 1`,
    ///   `extent_count <= cutoff` holds if and only if `self.extent_count() <= cutoff`.
    /// - Takes at most `ceil(log2(N)) + 1 + cutoffs.len()` distinct values for `extent_count` in
    ///   `1..=N`.
    pub fn ceil_pow2_with_cutoffs(extent_count: usize, cutoffs: &[usize]) -> Self {
        let extent = extent_count.max(1);
        let bucket = extent.checked_next_power_of_two().unwrap_or(usize::MAX);
        let count = cutoffs
            .iter()
            .copied()
            .filter(|&cutoff| cutoff >= extent)
            .min()
            .map_or(bucket, |cutoff| bucket.min(cutoff));
        Self { count }
    }

    pub const fn extent_count(self) -> usize {
        self.count
    }
}

/// Largest power of two dividing `value`, or `1` when `value == 0`.
pub(super) const fn pow2_factor(value: usize) -> usize {
    match value {
        0 => 1,
        _ => 1usize << value.trailing_zeros(),
    }
}

/// Encodes `(bucket, align)` into a representative in `(bucket / 2, bucket]` whose
/// `next_power_of_two()` equals `bucket` and whose `pow2_factor()` equals `align` whenever
/// `align < max_align && align < bucket`.
const fn encode_ceil(bucket: usize, align: usize, max_align: usize) -> usize {
    match align < max_align && align < bucket {
        true => bucket / 2 + align,
        false => bucket,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    const SAMPLE_EXTENTS: [usize; 33] = [
        1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 32, 48, 64, 65, 96, 128, 192, 255, 256, 513, 768, 1023,
        1024, 3072, 4096, 5120, 5184, 6144, 8192, 12_288, 16_384, 65_535,
    ];

    #[test]
    fn ceil_pow2_is_idempotent() {
        for max_align in [1, 8, 64, 1024, 8192] {
            for extent in SAMPLE_EXTENTS {
                let keyed = KeyedExtent::ceil_pow2(extent, max_align);
                assert_eq!(
                    KeyedExtent::ceil_pow2(keyed.extent_count(), max_align),
                    keyed
                );
            }
        }
    }

    #[test]
    fn ceil_pow2_preserves_divisibility_and_unit_boundary() {
        assert_eq!(KeyedExtent::ceil_pow2(0, 64).extent_count(), 1);
        for max_align in [1, 8, 64, 1024, 8192] {
            for extent in SAMPLE_EXTENTS {
                let rep = KeyedExtent::ceil_pow2(extent, max_align).extent_count();
                assert_eq!(rep == 1, extent == 1);
                assert_eq!(
                    pow2_factor(rep).min(max_align),
                    pow2_factor(extent).min(max_align)
                );
            }
        }
    }

    #[test]
    fn ceil_pow2_is_logarithmic_in_extent() {
        let distinct: BTreeSet<usize> = (1..=65_536)
            .map(|extent| KeyedExtent::ceil_pow2(extent, 64).extent_count())
            .collect();
        assert!(
            distinct.len() <= 119,
            "too many buckets: {}",
            distinct.len()
        );
    }

    #[test]
    fn ceil_pow2_capped_preserves_alignment_above_cap() {
        for (extent, expected_align) in [(100_000, 32), (100_001, 1), (100_004, 4), (usize::MAX, 1)]
        {
            let keyed = KeyedExtent::ceil_pow2_capped(extent, 8192, 64);
            let rep = keyed.extent_count();
            assert!((1..=8192).contains(&rep));
            assert_eq!(pow2_factor(rep).min(64), expected_align);
            assert_eq!(KeyedExtent::ceil_pow2_capped(rep, 8192, 64), keyed);
        }
    }

    #[test]
    fn ceil_pow2_handles_extreme_extents_without_overflow() {
        let max_pow2 = 1usize << (usize::BITS - 1);
        let keyed = KeyedExtent::ceil_pow2(usize::MAX, 64);
        assert_eq!(keyed.extent_count(), max_pow2 / 2 + 1);
        assert_eq!(KeyedExtent::ceil_pow2(keyed.extent_count(), 64), keyed);

        let cutoff = KeyedExtent::ceil_pow2_with_cutoffs(usize::MAX, &[32, max_pow2]);
        assert_eq!(cutoff.extent_count(), usize::MAX);
        assert_eq!(
            KeyedExtent::ceil_pow2_with_cutoffs(cutoff.extent_count(), &[32, max_pow2]),
            cutoff
        );
    }

    #[test]
    fn floor_pow2_preserves_shifted_line_floor_and_idempotence() {
        for extent in 1..=4096 {
            let keyed = KeyedExtent::floor_pow2(extent, 64);
            let rep = keyed.extent_count();
            assert_eq!(KeyedExtent::floor_pow2(rep, 64), keyed);
            assert_eq!(pow2_factor(rep).min(64), pow2_factor(extent).min(64));
            let width = pow2_factor(extent).min(64);
            assert_eq!((extent / width).ilog2(), (rep / width).ilog2());
        }
    }

    #[test]
    fn ceil_pow2_with_cutoffs_preserves_every_cutoff_side() {
        let cutoffs = [32, 1700, 65_535];
        for extent in [
            1, 16, 31, 32, 33, 64, 1024, 1699, 1700, 1701, 65_535, 65_536,
        ] {
            let keyed = KeyedExtent::ceil_pow2_with_cutoffs(extent, &cutoffs);
            let rep = keyed.extent_count();
            assert_eq!(KeyedExtent::ceil_pow2_with_cutoffs(rep, &cutoffs), keyed);
            for cutoff in cutoffs {
                assert_eq!(rep <= cutoff, extent <= cutoff);
            }
        }
    }
}
