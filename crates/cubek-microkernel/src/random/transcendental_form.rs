use cubek_std::{Hardware, UnitDispatch};

/// How a draw evaluates the transcendentals a distribution needs: the device's instructions, or
/// polynomials where the device has no vector math to issue them as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TranscendentalForm {
    /// `ln`, `cos` and `sin` as the device's instructions.
    Instructions,
    /// Polynomials of fused multiply-adds: what a CPU runtime runs fastest, whose JIT turns each
    /// transcendental instruction into a library call per component.
    Polynomial,
}

impl TranscendentalForm {
    /// Both forms, the one `hw` is expected to run faster first: polynomials where a core sweeps
    /// the units, as on a CPU runtime, the instructions where cubes spread over workers.
    pub(crate) fn from_hardware(hw: &Hardware) -> [Self; 2] {
        match hw.unit_dispatch() {
            UnitDispatch::Sweeping { .. } => [Self::Polynomial, Self::Instructions],
            UnitDispatch::Spread => [Self::Instructions, Self::Polynomial],
        }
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
    use super::*;
    use cubek_std::devices;

    #[test]
    fn a_cpu_runtime_prefers_polynomials() {
        let forms = TranscendentalForm::from_hardware(&devices::cpu_12());
        assert_eq!(
            forms,
            [
                TranscendentalForm::Polynomial,
                TranscendentalForm::Instructions
            ]
        );
    }

    #[test]
    fn a_gpu_prefers_its_instructions() {
        let forms = TranscendentalForm::from_hardware(&devices::m2_pro());
        assert_eq!(
            forms,
            [
                TranscendentalForm::Instructions,
                TranscendentalForm::Polynomial
            ]
        );
    }
}
