//! Buffer alignment and start-offset placement ([`Placement`]) and unsupported-element decline
//! ([`ELEMENT_NOT_ON_DEVICE`]).

use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;

use super::PlainTensor;

/// Where a tensor lies, as a problem reads it: the alignment its layout gives a line, and the bytes
/// it starts past its buffer's own start, which together bound the width a launch binds it at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Placement {
    pub elem_alignment: ElemAlignment,
    pub start_bytes: u64,
}

impl Placement {
    /// Dense rows of `row_value_count` elements starting where their buffer does: an output a
    /// launch lays out itself, as a sink's or a cube's stage.
    pub fn dense_rows_of_value_count(row_value_count: usize) -> Self {
        Self {
            elem_alignment: ElemAlignment::dense_rows(row_value_count),
            start_bytes: 0,
        }
    }
}

impl From<&PlainTensor> for Placement {
    fn from(tensor: &PlainTensor) -> Self {
        Self {
            elem_alignment: tensor.elem_alignment(),
            start_bytes: tensor.start_bytes(),
        }
    }
}

/// What a launch declines on a device whose runtime does not compute in the operands' element and
/// store it in a buffer, as WGSL does not bf16: the kernel would fail to compile there.
pub const ELEMENT_NOT_ON_DEVICE: Decline = Decline::Unserved {
    why: "the device's runtime does not compute in this element and store it in a buffer",
};
