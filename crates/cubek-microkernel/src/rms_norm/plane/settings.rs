/// A plane's microkernel has nothing a measurement settles: its lanes are the device's and its
/// run is the row's, or its cube's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRmsNormMicrokernelSettings;

impl core::fmt::Display for PlaneRmsNormMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("whole-plane")
    }
}
