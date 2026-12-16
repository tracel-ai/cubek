//! Tile backing residency constraints ([`Residency`]).

/// Where a tile's values reside when entering or leaving a microkernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Residency {
    /// Accepts any tile backing (registers, shared memory, or global memory).
    #[default]
    Any,
    /// Tile resides in unit registers or plane MMA fragments.
    Registers,
    /// Tile resides in shared memory.
    SharedMemory,
    /// Tile resides in global memory.
    GlobalMemory,
}

impl Residency {
    /// Whether a tile residing at `actual` satisfies this constraint.
    pub const fn accepts(self, actual: Self) -> bool {
        matches!(
            (self, actual),
            (Self::Any, _)
                | (_, Self::Any)
                | (Self::Registers, Self::Registers)
                | (Self::SharedMemory, Self::SharedMemory)
                | (Self::GlobalMemory, Self::GlobalMemory)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_residency_accepts_every_backing() {
        assert!(Residency::Any.accepts(Residency::Registers));
        assert!(Residency::Any.accepts(Residency::SharedMemory));
        assert!(Residency::Any.accepts(Residency::GlobalMemory));
        assert!(Residency::Registers.accepts(Residency::Registers));
        assert!(!Residency::Registers.accepts(Residency::SharedMemory));
    }
}
