/// A cube windowed reduction microkernel has no tunable knob: its monoid comes from the work item
/// and its block geometry comes from the partitioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeWindowReduceMicrokernelSettings;

impl core::fmt::Display for CubeWindowReduceMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("cube-window-reduce")
    }
}
