//! The gated product's routine ([`CubeStagedGatedProductRoutine`]).

use crate::kernels::{
    GatedProductCall, GatedProductProblem, GatedSwigluDestination, GatedSwigluOperand,
};
use core::fmt::{Display, Formatter};
use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubek_matmul::kernels::{
    CubeStagedMatmulRoutineBlueprint, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedTmaStoredMatmulRoutineSettings, MatmulPartitioning,
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::cube::CubeStagedMicrokernel;
use cubek_microkernel::swiglu::cube::CubeRegionSwigluMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::{GlobalStream, KernelEstimate};
use cubek_std::routine::{Breakable, Grid, Routine};

/// What should hold of the call a gated launch is handed, and it is
/// [`Broken`](Decline::Broken) without.
const GATED_CALL_PREPARED: &str =
    "the call a gated launch is handed is the one whose problem its blueprint was prepared on";

/// `silu(lhs · gate) ⊙ (lhs · up)` in one launch: the TMA-stored staged matmul over a weight in
/// pairs, each cube's box, every role of its columns, drained whole into shared memory and gated
/// there into the half.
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
    pub read_width: usize,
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
    /// A [`Broken`](Decline::Broken) decline before anything launches where the call does not
    /// state the problem the blueprint was prepared on: its weight not laid in pairs, or its half
    /// not the product's rows by one role's columns
    /// ([`GATED_HALF_MISSHAPEN`](cubek_matmul::kernels::GATED_HALF_MISSHAPEN)); where the
    /// blueprint was not prepared for the call's roles; and where a descriptor finds false what
    /// the preparation claimed.
    pub fn launch(
        &self,
        call: &GatedProductCall,
        blueprint: CubeStagedGatedProductRoutineBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let tensors = call.tensors().or_broken(GATED_CALL_PREPARED)?;
        let read_width = blueprint.read_width;
        let microkernel = blueprint.sink;
        CubeStagedTmaStoredMatmulRoutine.dispatch_into_region::<GatedSwigluDestination>(
            &tensors,
            blueprint.product,
            grid,
            |region| GatedSwigluOperand {
                half: region
                    .half
                    .expect("GatedProductCall::tensors binds the half"),
                product: region.product,
                read_width,
                microkernel,
            },
        )
    }
}

impl CubeStagedGatedProductRoutine {
    /// The width the half is written at: the widest line the device loads at once that the half's
    /// alignment and start admit, dividing the columns of one role a cube's Region holds, so no
    /// line of the half crosses into another cube's.
    fn half_width(
        hw: &Hardware,
        problem: &GatedProductProblem,
        product: &CubeStagedMatmulRoutineBlueprint,
    ) -> usize {
        let out = MatmulOperand::Out;
        let element = problem.product.elements.out;
        let start = ElemAlignment::at_start(problem.half_start_bytes, element.size());
        let mut vectorization = Vectorization::new();
        for alignment in [problem.half_alignment, start] {
            vectorization.require(VectorRequirement::Aligned {
                operand: out,
                alignment,
            });
        }
        vectorization.require(VectorRequirement::Access {
            operand: out,
            elements: product.partitioning.columns() as usize,
        });
        vectorization.width(out, |_| hw.load_values(element))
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
    /// written at the width the half admits, and the gating in the product's element.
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
        product.widths.out = Self::half_width(hw, problem, &product);
        let box_n_role = product.partitioning.columns() as usize;
        let read_width = smem_read_width(hw, problem.product.elements.out, box_n_role);
        let sink = CubeRegionSwigluMicrokernel::new(problem.product.elements.out);
        Ok((
            CubeStagedGatedProductRoutineBlueprint {
                product,
                read_width,
                sink,
            },
            grid,
        ))
    }

    /// The matmul's estimate, which counts a cube's box over one role's columns, restated over
    /// every role a cube computes and reads the weight's columns of; its write the half's, one
    /// role's columns of the cube's rows, where the matmul would store its box.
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
        let Some(staging) = estimate.staging.as_mut() else {
            return;
        };
        let roles = problem.product.roles.count();
        let partitioning = &blueprint.product.partitioning;
        let (rows, columns) = (partitioning.rows(), partitioning.columns() as usize);
        let size = problem.product.elements.out.size();
        staging.operations *= roles as f64;
        // The matmul's reads are the lhs's, then the rhs's.
        if let [_, rhs] = staging.reads.as_mut_slice() {
            rhs.bytes *= roles as u64;
        }
        staging.writes = vec![GlobalStream {
            bytes: rows * (columns * size) as u64,
            run_bytes: columns * size,
        }];
    }
}

/// Widest power-of-two vector width (up to 8 and within `hw.register_values(element)`) dividing
/// `box_n_role`, used to revectorize dense shared-memory box reads (e.g., 8 for 16-bit floats on
/// 128-bit load hardware).
pub(super) fn smem_read_width(hw: &Hardware, element: ElemType, box_n_role: usize) -> usize {
    let target = hw.register_values(element).min(8);
    let mut width = 1usize;
    while width * 2 <= target && box_n_role.is_multiple_of(width * 2) {
        width *= 2;
    }
    width
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_matmul::kernels::MatmulRoutineProblem;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;

    /// A device with no TMA engine declines every setting a device with one lists, as an
    /// Unsupported, before it plans anything.
    #[test]
    fn a_device_without_a_tma_engine_is_unsupported() {
        let f16 = ElemType::Float(FloatKind::F16);
        let roles = ColumnRoles::Pairs;
        let problem = GatedProductProblem {
            product: MatmulRoutineProblem::dense(37, 2 * 96, 256, f16).in_roles(roles),
            half_alignment: ElemAlignment::dense_rows(96),
            half_start_bytes: 0,
        };
        let hw = devices::strix_halo();
        let settings = CubeStagedGatedProductRoutine::settings(&devices::rtx_pro_6000());

        assert!(!settings.is_empty());
        for settings in settings {
            let decline = CubeStagedGatedProductRoutine::prepare(&hw, &problem, &settings)
                .expect_err("a device without a TMA engine should decline");
            assert!(!decline.is_broken(), "{settings}: {decline:?}");
        }
    }
}
