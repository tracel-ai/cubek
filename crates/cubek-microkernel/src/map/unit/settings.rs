use crate::map::TranscendentalForm;

/// Tunable transcendental evaluation setting for [`UnitMapMicrokernel`](super::UnitMapMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct UnitMapMicrokernelSettings {
    /// Evaluation form for transcendentals used by Box-Muller draws.
    pub form: TranscendentalForm,
}

impl core::fmt::Display for UnitMapMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "transcendentals={}", self.form)
    }
}

#[cfg(test)]
mod tests {
    use super::UnitMapMicrokernelSettings;
    use crate::map::TranscendentalForm;

    #[test]
    fn displays_transcendental_form() {
        let settings = UnitMapMicrokernelSettings {
            form: TranscendentalForm::Polynomial,
        };
        assert_eq!(settings.to_string(), "transcendentals=polynomial");
    }
}
