//! The gated product's routine ([`CubeStagedGatedProductRoutine`]).

use crate::kernels::{
    GatedProductCall, GatedProductProblem, GatedSwigluDestination, GatedSwigluOperand,
};
use core::fmt::{Display, Formatter};
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_matmul::kernels::{
    CubeStagedMatmulRoutineBlueprint, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedTmaStoredMatmulRoutineSettings, MatmulPartitioning,
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::cube::CubeStagedMicrokernel;
use cubek_microkernel::swiglu::cube::CubeRegionSwigluMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, Routine};

/// `silu(lhs · gate) ⊙ (lhs · up)` in one launch: the TMA-stored staged matmul over a weight in
/// pairs, each cube's box, every role of its columns, drained whole into shared memory and gated
/// there into the half ([`GatedSwigluDestination`]).
///
/// # Assumptions
///
/// The call's weight is laid in pairs (its tile order's roles are
/// [`Pairs`](cubek_std::layout::ColumnRoles::Pairs)), and the half is `[rows, n / 2]` of the
/// product's element.
///
/// # Guarantees
///
/// It writes what the plain product into a buffer, then SwiGLU over that buffer, writes: each
/// factor rounded to the product's element as the drain rounds it into the box, then gated in
/// `f32`. It allocates nothing, and the gate|up product never reaches global memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedGatedProductRoutine;

/// The knobs of the matmul it runs: the gating has none, its units being the cube's and its
/// width the half's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedGatedProductRoutineSettings {
    pub product: CubeStagedTmaStoredMatmulRoutineSettings,
}

/// Every decision of one launch: the matmul's, the output width the half's, and the gating.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeStagedGatedProductRoutineBlueprint {
    pub product: CubeStagedMatmulRoutineBlueprint,
    pub sink: CubeRegionSwigluMicrokernel,
}

impl Display for CubeStagedGatedProductRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-staged-gated-product {}", self.product)
    }
}

impl CubeStagedGatedProductRoutine {
    /// The one launch of `call` as `blueprint` and `grid` prepared it.
    ///
    /// # Assumptions
    ///
    /// `blueprint` and `grid` come from [`prepare`](Routine::prepare) on `call`'s problem.
    ///
    /// # Guarantees
    ///
    /// It launches once and allocates nothing.
    ///
    /// # Errors
    ///
    /// A [`Broken`](Decline::Broken) decline before anything launches where the half is not the
    /// product's rows by one role's columns
    /// ([`GATED_HALF_MISSHAPEN`](cubek_matmul::kernels::GATED_HALF_MISSHAPEN)) or the blueprint
    /// was not prepared for the call's roles; as
    /// [`MatmulTensors::for_region`](cubek_matmul::kernels::MatmulTensors::for_region) for the
    /// inputs.
    pub fn launch(
        &self,
        call: &GatedProductCall,
        blueprint: CubeStagedGatedProductRoutineBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let tensors = call.tensors()?;
        let microkernel = blueprint.sink;
        CubeStagedTmaStoredMatmulRoutine.dispatch_into_region::<GatedSwigluDestination>(
            &tensors,
            blueprint.product,
            grid,
            |region| GatedSwigluOperand {
                half: region.half,
                product: region.product,
                microkernel,
            },
        )
    }
}

impl Routine for CubeStagedGatedProductRoutine {
    type Problem = GatedProductProblem;
    type Microkernel = CubeStagedMicrokernel;
    type Settings = CubeStagedGatedProductRoutineSettings;
    type Blueprint = CubeStagedGatedProductRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// The TMA-stored matmul's settings, then the ones it races on a block-scaled product read as
    /// stored: each declines the other kind of product before compiling anything.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        <CubeStagedTmaStoredMatmulRoutine as Routine>::settings(hw)
            .into_iter()
            .chain(CubeStagedTmaStoredMatmulRoutine.block_scaled_settings(hw))
            .map(|product| CubeStagedGatedProductRoutineSettings { product })
            .collect()
    }

    fn vectorize(
        microkernel: &CubeStagedMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        <CubeStagedTmaStoredMatmulRoutine as Routine>::vectorize(
            microkernel,
            partitioning,
            vectorization,
        );
    }

    /// The matmul with its box taken by the gating
    /// ([`prepare_for_region`](CubeStagedTmaStoredMatmulRoutine::prepare_for_region)), its output
    /// written at the widest line the half admits, and the gating dealt over every unit of the
    /// cube.
    fn prepare(
        hw: &Hardware,
        problem: &GatedProductProblem,
        settings: &CubeStagedGatedProductRoutineSettings,
    ) -> Result<(CubeStagedGatedProductRoutineBlueprint, Grid), Decline> {
        let (mut product, grid) = CubeStagedTmaStoredMatmulRoutine::prepare_for_region(
            hw,
            &problem.product,
            &settings.product,
        )?;
        let element = problem.product.elements.out;
        product.widths.out = problem.half_width(hw.load_values(element));
        let units = grid.launch.units_per_cube() as usize;
        let sink = CubeRegionSwigluMicrokernel::new(units, element);
        Ok((
            CubeStagedGatedProductRoutineBlueprint { product, sink },
            grid,
        ))
    }

    /// The matmul's estimate, over one role's columns.
    fn estimate(
        problem: &GatedProductProblem,
        blueprint: &CubeStagedGatedProductRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        <CubeStagedTmaStoredMatmulRoutine as Routine>::estimate(
            &problem.product,
            &blueprint.product,
            grid,
            estimate,
        );
    }
}
