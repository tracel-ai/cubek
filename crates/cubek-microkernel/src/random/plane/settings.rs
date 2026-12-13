use crate::random::TranscendentalForm;

/// What a measurement settles of a plane's draws: how many values each lane writes, and how they
/// evaluate their transcendentals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRandomMicrokernelSettings {
    /// Values one lane writes over the plane's run.
    pub values_per_lane: usize,
    pub form: TranscendentalForm,
}

impl core::fmt::Display for PlaneRandomMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "values-per-lane={} transcendentals={}",
            self.values_per_lane, self.form
        )
    }
}
