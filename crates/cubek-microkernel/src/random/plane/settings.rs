use crate::random::TranscendentalForm;

/// What a measurement settles of a plane's draws: how they evaluate their transcendentals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRandomMicrokernelSettings {
    pub form: TranscendentalForm,
}

impl core::fmt::Display for PlaneRandomMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "transcendentals={}", self.form)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_names_its_form() {
        let settings = PlaneRandomMicrokernelSettings {
            form: TranscendentalForm::Instructions,
        };
        assert_eq!(settings.to_string(), "transcendentals=instructions");
    }
}
