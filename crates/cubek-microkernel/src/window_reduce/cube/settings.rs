/// A windowed reduction block microkernel has no hardware-measured knobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeWindowReduceMicrokernelSettings;

impl core::fmt::Display for CubeWindowReduceMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("reduce")
    }
}
