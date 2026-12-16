//! Multi-plane `CubeStaged` contraction microkernel built directly on `cubecl-tile`'s
//! `Stages::smem_factors`, `Pipelining`, `Tile::accumulator` (hardware MMA / CMMA / WGMMA), and
//! `Tile::register_accumulator` (software tiled register blocking).

use cubecl::ir::ElemType;
use cubecl::tile::stage::{Pipelining, StagedOperands};
use cubecl::tile::{
    Dimension, Region, Scratch, Semiring, SoftwareMatmul, StageStorage, Stages, Tile,
};
use cubecl::{self as cubecl, cube, prelude::*};

/// Compile-time configuration and facade for the cube-scoped `K`-walked staged contraction
/// microkernel.
///
/// Streams `(lhs, rhs)` tiles along `k_dim` into shared memory via `Stages::smem_factors` under
/// `pipelining`, accumulating into hardware matrix fragments (`Tile::accumulator`) when
/// `use_hardware_mma` is true or software register blocks (`Tile::register_accumulator`)
/// otherwise. Quantized/scaled operands are decoded automatically through `Tile::factor()`.
#[derive(CubeType, Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeStagedContractMicrokernel {
    #[cube(comptime)]
    pub semiring: Semiring,
    #[cube(comptime)]
    pub k_dim: Dimension,
    #[cube(comptime)]
    pub pipelining: Pipelining,
    #[cube(comptime)]
    pub storage: StageStorage,
    #[cube(comptime)]
    pub scratch: Scratch,
    #[cube(comptime)]
    pub decoded: Option<ElemType>,
    #[cube(comptime)]
    pub use_hardware_mma: bool,
}

impl CubeStagedContractMicrokernel {
    /// Construct a [`CubeStagedContractMicrokernel`] facade.
    pub fn new(
        semiring: Semiring,
        k_dim: Dimension,
        pipelining: Pipelining,
        storage: StageStorage,
        scratch: Scratch,
        decoded: Option<ElemType>,
        use_hardware_mma: bool,
    ) -> Self {
        Self {
            semiring,
            k_dim,
            pipelining,
            storage,
            scratch,
            decoded,
            use_hardware_mma,
        }
    }
}

/// Execute a cube-scoped `K`-walked staged contraction over `cube`, accumulating `lhs @ rhs`
/// across `cube.walk()` into `out`.
///
/// # Assumptions
///
/// - `cube` comes from a `Partitioning` whose immediate child level is `walk_every(&[k_dim])`,
///   followed by `planes(...)`, followed by `walk(&[(k_dim, k_steps)])` (hardware MMA) or
///   `walk(&[(k_dim, bk)])` + `units(...)` (software register blocking).
/// - When `config.use_hardware_mma` is `true`, Kernel Selection has verified that hardware MMA
///   supports the operand element types and leaf dimensions.
///
/// # Guarantees
///
/// Streams every `k_dim` tile through `Stages::smem_factors`, accumulates in `f32`, applies
/// operand scales via `Tile::factor()`, and drains into `out`.
#[cube]
pub fn cube_staged_contract_microkernel(
    cube: &Region,
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] config: CubeStagedContractMicrokernel,
) {
    let semiring = comptime!(config.semiring);
    let k_dim = comptime!(config.k_dim);
    let pipelining = comptime!(config.pipelining);
    let storage = comptime!(config.storage.clone());
    let scratch = comptime!(config.scratch);
    let decoded = comptime!(config.decoded);
    let use_hardware_mma = comptime!(config.use_hardware_mma);

    let (a, a_scale) = lhs.factor();
    let (b, b_scale) = rhs.factor();
    let walk = cube.walk();

    if comptime!(use_hardware_mma) {
        let mut sum = out.accumulator::<f32>(&a, &b, semiring);
        sum.zero();
        let mut stages = Stages::smem_factors(
            &walk,
            &a,
            &b,
            StagedOperands::Both,
            k_dim,
            storage,
            pipelining,
            None,
            decoded,
        );
        stages.walk(walk, |slot, stage| {
            slot.consume(|a_stage, b_stage| {
                for plane in stage {
                    let sum_p = sum.at(&plane);
                    let a_p = a_stage.at(&plane);
                    let b_p = b_stage.at(&plane);
                    for step in plane.walk() {
                        sum_p.at(&step).mma(&a_p.at(&step), &b_p.at(&step));
                    }
                }
            });
        });
        stages.free();
        if comptime!(scratch != Scratch::None) {
            sync_cube();
        }
        let dst = out.clone();
        sum.with_scratch(scratch)
            .mul(&a_scale)
            .mul(&b_scale)
            .drained_into(&dst);
    } else {
        let mut sum = out.register_accumulator::<f32>(
            &a,
            &b,
            comptime!(SoftwareMatmul::with_register_budget(64)),
            semiring,
        );
        sum.zero();
        let mut stages = Stages::smem_factors(
            &walk,
            &a,
            &b,
            StagedOperands::Both,
            k_dim,
            storage,
            pipelining,
            None,
            decoded,
        );
        stages.walk(walk, |slot, stage| {
            slot.consume(|a_stage, b_stage| {
                for plane in stage {
                    let sum_p = sum.at(&plane);
                    let a_p = a_stage.at(&plane);
                    let b_p = b_stage.at(&plane);
                    for k_step in plane.walk() {
                        for unit in k_step {
                            sum_p.at(&unit).mma(&a_p.at(&unit), &b_p.at(&unit));
                        }
                    }
                }
            });
        });
        stages.free();
        let dst = out.clone();
        sum.mul(&a_scale).mul(&b_scale).drained_into(&dst);
    }
}

#[cube]
impl CubeStagedContractMicrokernel {
    /// Construct a device-side facade handle from comptime configuration `config`.
    pub fn from_comptime(#[comptime] config: CubeStagedContractMicrokernel) -> Self {
        CubeStagedContractMicrokernel {
            semiring: comptime!(config.semiring),
            k_dim: comptime!(config.k_dim),
            pipelining: comptime!(config.pipelining),
            storage: comptime!(config.storage.clone()),
            scratch: comptime!(config.scratch),
            decoded: comptime!(config.decoded),
            use_hardware_mma: comptime!(config.use_hardware_mma),
        }
    }

    /// Invoke the cube-scoped staged contraction microkernel via its Facade Struct.
    pub fn contract(&self, cube: &Region, lhs: &Tile, rhs: &Tile, out: &mut Tile) {
        let cfg = comptime!(CubeStagedContractMicrokernel {
            semiring: self.semiring,
            k_dim: self.k_dim,
            pipelining: self.pipelining,
            storage: self.storage.clone(),
            scratch: self.scratch,
            decoded: self.decoded,
            use_hardware_mma: self.use_hardware_mma,
        });
        cube_staged_contract_microkernel(cube, lhs, rhs, out, cfg);
    }
}
