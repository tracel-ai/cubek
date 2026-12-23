/// A plane row-reduce microkernel has no tunable knob: its lanes come from the device and its run
/// comes from the row or its cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRowReduceMicrokernelSettings;

impl core::fmt::Display for PlaneRowReduceMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("whole-plane")
    }
}
