use crate::matmul::MatmulDimensions;
use core::num::NonZeroUsize;
use cubecl::tile::Dimension;
use cubek_std::matmul_dimensions::{M, N, S};

/// How a cube's planes are laid out over its box of the output: `along_m` planes along `m` by
/// `along_n` along `n`, each plane owning its own share.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatmulPlaneLayout {
    pub along_m: NonZeroUsize,
    pub along_n: NonZeroUsize,
}

impl MatmulPlaneLayout {
    /// `along_m × along_n` planes.
    ///
    /// # Assumptions
    ///
    /// - `along_m` and `along_n` are each at least one.
    ///
    /// # Panics
    ///
    /// Where `along_m` or `along_n` is zero.
    pub const fn new(along_m: usize, along_n: usize) -> Self {
        Self {
            along_m: NonZeroUsize::new(along_m).expect("a layout holds at least one plane along m"),
            along_n: NonZeroUsize::new(along_n).expect("a layout holds at least one plane along n"),
        }
    }

    /// The planes one cube holds.
    pub fn count(&self) -> usize {
        self.along_m.get() * self.along_n.get()
    }

    /// The counts a partitioning's plane level distributes.
    pub fn counts(&self) -> [(Dimension, usize); 2] {
        [(M, self.along_m.get()), (N, self.along_n.get())]
    }

    /// The counts a plane level distributes over a box holding `roles` roles of a weight whose
    /// columns hold several matrices ([`S`]): the planes along the columns cut the roles first, so
    /// each plane holds one, then the columns of its role. Under one role, [`counts`](Self::counts)
    /// with `m` and `n` named as `dimensions` names them.
    ///
    /// # Assumptions
    ///
    /// `along_n` is a multiple of `roles`, which a routine checks before it places its cubes
    /// ([`CubeStagedBoxDecline::of_planes`](super::CubeStagedBoxDecline::of_planes)).
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn counts_in(&self, roles: usize, dimensions: MatmulDimensions) -> Vec<(Dimension, usize)> {
        assert!(
            self.along_n.get().is_multiple_of(roles),
            "the planes along n should be a whole number of the box's {roles} roles"
        );
        let held = (roles > 1).then_some((S, roles));
        [(dimensions.m, self.along_m.get())]
            .into_iter()
            .chain(held)
            .chain([(dimensions.n, self.along_n.get() / roles)])
            .collect()
    }
}

impl core::fmt::Display for MatmulPlaneLayout {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "planes={}x{}", self.along_m, self.along_n)
    }
}
