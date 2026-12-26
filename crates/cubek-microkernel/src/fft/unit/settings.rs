/// Settings for [`UnitFftMicrokernel`](super::UnitFftMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct UnitFftMicrokernelSettings {}

impl core::fmt::Display for UnitFftMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("unit-fft")
    }
}

#[cfg(test)]
mod tests {
    use super::UnitFftMicrokernelSettings;

    #[test]
    fn displays_unit_fft() {
        assert_eq!(
            UnitFftMicrokernelSettings::default().to_string(),
            "unit-fft"
        );
    }
}
