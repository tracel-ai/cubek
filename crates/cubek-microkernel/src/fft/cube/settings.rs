/// Settings for [`CubeFftMicrokernel`](super::CubeFftMicrokernel).
///
/// The shared-memory radix-2 butterfly requires no tunable knobs beyond the device's unit and
/// shared-memory limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CubeFftMicrokernelSettings {}

impl core::fmt::Display for CubeFftMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("shared-radix2")
    }
}

#[cfg(test)]
mod tests {
    use super::CubeFftMicrokernelSettings;

    #[test]
    fn displays_shared_radix2() {
        assert_eq!(
            CubeFftMicrokernelSettings::default().to_string(),
            "shared-radix2"
        );
    }
}
