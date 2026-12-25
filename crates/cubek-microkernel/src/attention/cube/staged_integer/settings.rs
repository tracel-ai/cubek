use core::num::NonZeroUsize;

/// The knobs of a
/// [`CubeStagedIntegerAttentionMicrokernel`](crate::attention::cube::CubeStagedIntegerAttentionMicrokernel):
/// the planes a cube holds, what each unit sums, and the keys a stage holds. Each is a power of two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerAttentionMicrokernelSettings {
    /// The most planes one cube holds, which read the keys it stages: fewer where the device's cubes
    /// hold no more. They lie over the heads of the group, then along the queries of each.
    pub planes: NonZeroUsize,
    /// The most rows of the output a unit sums a part of.
    pub summed_rows: NonZeroUsize,
    /// Values of each of them it sums.
    pub summed_values: NonZeroUsize,
    /// The most keys it scores at once.
    pub scored_keys: NonZeroUsize,
    /// The most keys whose values it sums at once.
    pub summed_keys: NonZeroUsize,
    /// Keys one stage holds.
    pub stage_keys: NonZeroUsize,
}

impl CubeStagedIntegerAttentionMicrokernelSettings {
    /// Four planes, whose units sum 8 values of 8 rows over stages of 32 keys.
    pub const DEFAULT: Self = Self {
        planes: NonZeroUsize::new(4).unwrap(),
        summed_rows: NonZeroUsize::new(8).unwrap(),
        summed_values: NonZeroUsize::new(8).unwrap(),
        scored_keys: NonZeroUsize::new(4).unwrap(),
        summed_keys: NonZeroUsize::new(4).unwrap(),
        stage_keys: NonZeroUsize::new(32).unwrap(),
    };

    /// Units that sum half as many values, so planes of half as many rows: smaller cubes, more of
    /// which a device holds at once where a narrow head and many queries give it enough of them.
    pub const NARROW_PARTS: Self = Self {
        summed_values: NonZeroUsize::new(4).unwrap(),
        ..Self::DEFAULT
    };

    /// The default, then the narrower parts.
    pub const RACED: [Self; 2] = [Self::DEFAULT, Self::NARROW_PARTS];
}

impl core::fmt::Display for CubeStagedIntegerAttentionMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "planes={} summed_rows={} summed_values={} scored_keys={} summed_keys={} stage_keys={}",
            self.planes,
            self.summed_rows,
            self.summed_values,
            self.scored_keys,
            self.summed_keys,
            self.stage_keys,
        )
    }
}
