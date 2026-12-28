#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Whether running a forward or inverse FFT.
pub enum FftMode {
    Forward,
    Inverse,
}

impl FftMode {
    pub fn sign(&self) -> f32 {
        match self {
            FftMode::Forward => -1.,
            FftMode::Inverse => 1.,
        }
    }
}

impl FftMode {
    pub(crate) const fn is_inverse(self) -> bool {
        matches!(self, Self::Inverse)
    }
}
