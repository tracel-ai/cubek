use crate::random::TranscendentalForm;

/// What a measurement settles of a unit's draws: how they evaluate their transcendentals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRandomMicrokernelSettings {
    pub form: TranscendentalForm,
}

impl core::fmt::Display for UnitRandomMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "transcendentals={}", self.form)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_names_its_form() {
        let settings = UnitRandomMicrokernelSettings {
            form: TranscendentalForm::Polynomial,
        };
        assert_eq!(settings.to_string(), "transcendentals=polynomial");
    }
}
