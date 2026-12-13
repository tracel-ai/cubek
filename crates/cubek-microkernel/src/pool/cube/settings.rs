/// A block's microkernel has nothing a measurement settles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeMaxPoolMicrokernelSettings;

impl core::fmt::Display for CubeMaxPoolMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("reduce")
    }
}
