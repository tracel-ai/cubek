//! Execution scope hierarchy ([`Scope`]), ordered from a single unit up to the whole launch grid.

/// The hardware unit owning one task in a launch, ordered inner to outer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Scope {
    /// One thread of a launch.
    Unit,
    /// A fixed number of cooperating units within a plane.
    UnitGroup(u32),
    /// One plane (warp / subgroup / simdgroup) executing in lockstep.
    Plane,
    /// A fixed number of consecutive cooperating planes (e.g. 4 planes for WGMMA).
    PlaneGroup(u32),
    /// One cube (threadblock / workgroup) sharing one shared memory and one barrier.
    Cube,
    /// A fixed number of cooperating cubes (cluster).
    CubeGroup(u32),
    /// All cubes declared by a launch.
    Hypercube,
}

impl Scope {
    /// Whether `self` runs inside or equals `enclosing`.
    pub const fn fits_within(self, enclosing: Self) -> bool {
        self.rank() <= enclosing.rank()
    }

    const fn rank(self) -> u8 {
        match self {
            Self::Unit => 0,
            Self::UnitGroup(_) => 1,
            Self::Plane => 2,
            Self::PlaneGroup(_) => 3,
            Self::Cube => 4,
            Self::CubeGroup(_) => 5,
            Self::Hypercube => 6,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_hierarchy_is_monotone() {
        assert!(Scope::Unit.fits_within(Scope::Plane));
        assert!(Scope::Plane.fits_within(Scope::Cube));
        assert!(Scope::PlaneGroup(4).fits_within(Scope::Cube));
        assert!(Scope::Cube.fits_within(Scope::Hypercube));
        assert!(!Scope::Cube.fits_within(Scope::Plane));
        assert!(!Scope::Hypercube.fits_within(Scope::Cube));
    }
}
