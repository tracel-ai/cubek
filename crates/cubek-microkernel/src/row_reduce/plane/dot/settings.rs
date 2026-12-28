/// Settings for [`PlaneRowDotMicrokernel`](super::PlaneRowDotMicrokernel): no tunable knobs, as
/// each plane owns as many rows as the device's committed plane width.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PlaneRowDotMicrokernelSettings;

impl PlaneRowDotMicrokernelSettings {
    /// Default (sole) setting.
    pub const DEFAULT: Self = Self;
}

impl core::fmt::Display for PlaneRowDotMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "rows=plane")
    }
}
