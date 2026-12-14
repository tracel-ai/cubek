/// The plane dot product's settings: it has no knob, its queries being the device's plane width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneDeltaMicrokernelSettings;

impl PlaneDeltaMicrokernelSettings {
    pub const DEFAULT: Self = Self;
}

impl core::fmt::Display for PlaneDeltaMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "queries=plane")
    }
}
