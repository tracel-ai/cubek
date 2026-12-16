//! Plane- and cube-distributed shuffle contraction microkernel, including walked `K`-cooperative
//! `Tile::register_accumulator` GEMV (automatic `plane_sum` reduction across `K`-lanes).

use cubecl::tile::{Dimension, Region, Semiring, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::contract::strided::contract_strided;

/// Compile-time configuration and facade for the `PlaneShuffle` contraction microkernel.
#[derive(CubeType, Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlaneShuffleContractMicrokernel {
    #[cube(comptime)]
    pub semiring: Semiring,
    #[cube(comptime)]
    pub contracted: Vec<Dimension>,
}

impl PlaneShuffleContractMicrokernel {
    /// Construct a [`PlaneShuffleContractMicrokernel`] facade.
    pub fn new(semiring: Semiring, contracted: Vec<Dimension>) -> Self {
        Self {
            semiring,
            contracted,
        }
    }
}

/// Execute a single-task flat `PlaneShuffle` contraction on `lhs` and `rhs` into `out`.
///
/// Distributes output lines across every active unit of the enclosing cube (`UNIT_POS` /
/// `CUBE_DIM`), which equals `(UNIT_POS_PLANE, PLANE_DIM)` on a single-plane launch and avoids
/// inter-plane write races on multi-plane cube launches.
///
/// # Assumptions
///
/// - Every dimension in `contracted` belongs to `lhs.space()` and `rhs.space()` with matching
///   extent and is absent from `out.space()`.
///
/// # Guarantees
///
/// Writes `out = sum_{k in contracted} mul(lhs, rhs)` accumulated in `f32` under `semiring` with
/// every unit owning disjoint output lines.
#[cube]
pub fn plane_shuffle_contract_microkernel(
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
) {
    contract_strided(
        lhs,
        rhs,
        out,
        semiring,
        contracted,
        UNIT_POS as usize,
        CUBE_DIM as usize,
    );
}

/// Execute a `K`-walked plane-shuffle GEMV contraction using `cubecl-tile`'s
/// `Tile::register_accumulator` with `SoftwareMatmul::partials()`, automatically reducing
/// partials across `K`-lanes via hardware `plane_sum` on drain.
///
/// # Assumptions
///
/// - `region` is a `Partitioning` region whose child walk steps over `K` with a `units(...)`
///   level distributing `K` across lanes of each plane (`Levels::units(...).interleaved(K)`).
///
/// # Guarantees
///
/// Accumulates `lhs @ rhs` across `region.walk()` in `f32` registers, applies operand scales via
/// `Tile::factor()`, plane-reduces along `K`, and drains into `out`.
#[cube]
pub fn plane_shuffle_walked_contract_microkernel(
    region: &Region,
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] multi_plane: bool,
) {
    let (a, a_scale) = lhs.factor();
    let (b, b_scale) = rhs.factor();
    let mut sum = out.register_accumulator::<f32>(
        &a,
        &b,
        comptime!(SoftwareMatmul::with_register_budget(64).partials()),
        semiring,
    );
    sum.zero();
    if comptime!(multi_plane) {
        for plane in region {
            let sum_p = sum.at(&plane);
            let a_p = a.at(&plane);
            let b_p = b.at(&plane);
            for k_step in plane.walk() {
                for unit in k_step {
                    sum_p.at(&unit).mma(&a_p.at(&unit), &b_p.at(&unit));
                }
            }
            let dst = out.at(&plane);
            sum_p.mul(&a_scale).mul(&b_scale).drained_into(&dst);
        }
    } else {
        for k_step in region.walk() {
            for unit in k_step {
                sum.at(&unit).mma(&a.at(&unit), &b.at(&unit));
            }
        }
        let dst = out.clone();
        sum.mul(&a_scale).mul(&b_scale).drained_into(&dst);
    }
}

#[cube]
impl PlaneShuffleContractMicrokernel {
    /// Construct a device-side facade handle from comptime configuration.
    pub fn from_comptime(
        #[comptime] semiring: Semiring,
        #[comptime] contracted: Vec<Dimension>,
    ) -> Self {
        PlaneShuffleContractMicrokernel {
            semiring,
            contracted,
        }
    }

    /// Invoke the flat `PlaneShuffle` contraction microkernel via its Facade Struct.
    pub fn contract(&self, lhs: &Tile, rhs: &Tile, out: &mut Tile) {
        plane_shuffle_contract_microkernel(
            lhs,
            rhs,
            out,
            comptime!(self.semiring),
            comptime!(self.contracted.clone()),
        );
    }

    /// Invoke the `K`-walked `PlaneShuffle` GEMV microkernel via its Facade Struct.
    pub fn contract_walked(
        &self,
        region: &Region,
        lhs: &Tile,
        rhs: &Tile,
        out: &mut Tile,
        #[comptime] multi_plane: bool,
    ) {
        plane_shuffle_walked_contract_microkernel(
            region,
            lhs,
            rhs,
            out,
            comptime!(self.semiring),
            multi_plane,
        );
    }
}
