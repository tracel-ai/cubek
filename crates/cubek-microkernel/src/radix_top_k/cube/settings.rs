/// Tunable settings for [`CubeRadixTopKMicrokernel`](super::CubeRadixTopKMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRadixTopKMicrokernelSettings {
    /// Requested units per cube, clamped down to the largest power of two fitting the device and
    /// `<= 256`.
    pub units_per_cube_count: u32,
    /// Maximum `k` ranked in shared memory under [`TopKOrder::Score`](cubek_std::algebra::TopKOrder::Score)
    /// before switching to the in-place global-memory fallback sort.
    pub shared_rank_cap_count: usize,
}

impl CubeRadixTopKMicrokernelSettings {
    /// Baseline settings: `256` units per cube and a `256`-element shared-memory rank cap.
    pub const DEFAULT: Self = Self {
        units_per_cube_count: 256,
        shared_rank_cap_count: 256,
    };
}

impl Default for CubeRadixTopKMicrokernelSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl core::fmt::Display for CubeRadixTopKMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "units={} shared_rank_cap={}",
            self.units_per_cube_count, self.shared_rank_cap_count
        )
    }
}
