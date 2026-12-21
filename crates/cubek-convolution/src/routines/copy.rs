use crate::components::ConvSetupError;
use cubecl::zspace::Strides;

/// A layout a copy of a strided operand may take.
///
/// `Client::create_tensor` leaves a tensor dense or pads its rows to a multiple of at least 16
/// bytes, the widest load, so any padding answers the widths the loads reach as 16 does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyLayout {
    Dense,
    Padded16,
}

impl CopyLayout {
    pub const ALL: [Self; 2] = [Self::Dense, Self::Padded16];

    /// The strides of a contiguous copy of a tensor of `shape` in this layout.
    ///
    /// # Assumptions
    ///
    /// `shape` has at least one dim.
    pub fn strides(self, shape: &[usize], element_bytes: usize) -> Strides {
        let rank = shape.len();
        let row_bytes = shape[rank - 1] * element_bytes;
        let padding_bytes = match self {
            Self::Dense => 1,
            Self::Padded16 => 16,
        };
        let pitch = row_bytes.next_multiple_of(padding_bytes) / element_bytes;
        let mut strides = vec![1; rank];
        for axis in (0..rank - 1).rev() {
            strides[axis] = match axis + 2 == rank {
                true => pitch,
                false => strides[axis + 1] * shape[axis + 1],
            };
        }
        Strides::new(&strides)
    }
}

/// A [`ConvSetupError`] behind a box, so a selection that only reads metadata returns a small
/// error.
#[derive(Debug)]
pub struct Refusal(pub Box<ConvSetupError>);

impl<E: Into<ConvSetupError>> From<E> for Refusal {
    fn from(error: E) -> Self {
        Self(Box::new(error.into()))
    }
}

impl Refusal {
    pub fn into_error(self) -> ConvSetupError {
        *self.0
    }
}
