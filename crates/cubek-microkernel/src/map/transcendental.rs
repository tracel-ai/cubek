//! Transcendental evaluation form ([`TranscendentalForm`]) for map microkernels.

use cubek_std::{Hardware, UnitDispatch};

/// How a pointwise draw evaluates transcendentals: the device's instructions, or fused
/// multiply-add polynomials on targets without vector transcendental math.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum TranscendentalForm {
    /// Evaluates `ln`, `cos`, and `sin` with the device's native instructions.
    #[default]
    Instructions,
    /// Evaluates `ln`, `cos`, and `sin` with fused multiply-add polynomials.
    Polynomial,
}

impl TranscendentalForm {
    /// Returns both forms with `hw`'s expected faster form first: polynomials on sweeping CPU
    /// cores and native instructions on spread GPU cubes.
    pub fn from_hardware(hw: &Hardware) -> [Self; 2] {
        match hw.unit_dispatch() {
            UnitDispatch::Sweeping { .. } => [Self::Polynomial, Self::Instructions],
            UnitDispatch::Spread => [Self::Instructions, Self::Polynomial],
        }
    }

    /// Returns the preferred transcendental evaluation form for `hw`.
    pub fn preferred(hw: &Hardware) -> Self {
        Self::from_hardware(hw)[0]
    }
}

impl core::fmt::Display for TranscendentalForm {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Instructions => f.write_str("instructions"),
            Self::Polynomial => f.write_str("polynomial"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TranscendentalForm;
    use cubek_std::devices;

    #[test]
    fn cpu_prefers_polynomials_and_gpu_prefers_instructions() {
        assert_eq!(
            TranscendentalForm::from_hardware(&devices::cpu_12()),
            [
                TranscendentalForm::Polynomial,
                TranscendentalForm::Instructions,
            ]
        );
        assert_eq!(
            TranscendentalForm::from_hardware(&devices::m2_pro()),
            [
                TranscendentalForm::Instructions,
                TranscendentalForm::Polynomial,
            ]
        );
    }
}
