use crate::map::TranscendentalForm;

/// Tunable transcendental evaluation setting for
/// [`PlaneMapMicrokernel`](super::PlaneMapMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PlaneMapMicrokernelSettings {
    /// Evaluation form for transcendentals used by Box-Muller draws.
    pub form: TranscendentalForm,
}

impl core::fmt::Display for PlaneMapMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "transcendentals={}", self.form)
    }
}

#[cfg(test)]
mod tests {
    use super::PlaneMapMicrokernelSettings;
    use crate::map::TranscendentalForm;

    #[test]
    fn displays_transcendental_form() {
        let settings = PlaneMapMicrokernelSettings {
            form: TranscendentalForm::Instructions,
        };
        assert_eq!(settings.to_string(), "transcendentals=instructions");
    }
}
