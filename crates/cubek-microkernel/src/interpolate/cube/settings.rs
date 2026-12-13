/// A block's microkernel has nothing a measurement settles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeInterpolateMicrokernelSettings;

impl core::fmt::Display for CubeInterpolateMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("registers")
    }
}
