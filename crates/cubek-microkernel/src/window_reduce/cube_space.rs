/// Part of a cube's box read by a windowed reduction microkernel: the channels one unit holds of
/// an output position at each step of the cube's walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WindowReduceCubeSpace {
    /// Channels of one output position a unit holds at each step: its run along the contiguous
    /// axis, which the operands' lines divide.
    pub channel_count: usize,
}
