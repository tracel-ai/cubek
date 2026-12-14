/// How a device's planes decode a packed rhs as their fragments load it: what its lane map holds
/// of each cell of the decoding instruction's `B`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneFragmentDecoding {
    /// One unit holds each cell, so a plane decodes each code once: NVIDIA's `m16n8k16` and
    /// RDNA4's `16 × 16`.
    EachCodeOnce,
    /// Several units hold each cell, so a plane decodes each code more than once: RDNA3's
    /// `16 × 16`, held in both halves of the plane.
    EachCodeRepeated,
    /// The device runs no decoding plane: it offers no decoding instruction for a 16-bit lhs,
    /// lays out no lane runs, or commits to no plane of the lane map's width.
    Unoffered,
}
