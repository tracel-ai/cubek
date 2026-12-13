/// How many values a lane writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRandomMicrokernelSettings {
    pub values_per_lane: usize,
}

impl core::fmt::Display for PlaneRandomMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "values-per-lane={}", self.values_per_lane)
    }
}
