//! The gated product's routine ([`CubeStagedGatedProductRoutine`]).

use crate::kernels::{
    GATED_NVFP4_BOX_N_UNALIGNED, GATED_NVFP4_LAYOUT_UNSERVED, GATED_NVFP4_NEEDS_PLANES,
    GatedOutput, GatedProductCall, GatedProductProblem, GatedSink, GatedSwigluDestination,
    GatedSwigluOperand, GatedSwigluSinkOperand,
};
use core::fmt::{Display, Formatter};
use cubecl::features::{AtomicUsage, Plane, TypeUsage};
use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubek_matmul::kernels::{
    CubeStagedMatmulRoutineBlueprint, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedTmaStoredMatmulRoutineSettings, MatmulPartitioning,
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::cube::CubeStagedMicrokernel;
use cubek_microkernel::swiglu::cube::{
    CubeRegionSwigluMicrokernel, CubeRegionSwigluNvfp4Microkernel,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{GlobalStream, KernelEstimate};
use cubek_std::routine::{Breakable, Grid, Routine};

/// What should hold of the call a gated launch is handed, and it is
/// [`Broken`](Decline::Broken) without.
const GATED_CALL_PREPARED: &str =
    "the call a gated launch is handed is the one whose problem its blueprint was prepared on";

/// Shared memory reserved for the 1-word cube-local `Atomic<u32>` reduction plus alignment.
const AMAX_SHARED_BYTES: usize = 16;

/// Declined when `GatedSink::SwigluAmax` is requested on a device without shared/global `Atomic<u32>` max.
const GATED_AMAX_ATOMIC_UNSUPPORTED: Decline = Decline::Unserved {
    why: "fused SwiGLU amax requires shared and global u32 atomic max",
};

/// `silu(lhs · gate) ⊙ (lhs · up)` in one launch: the TMA-stored staged matmul over a weight in
/// pairs, each cube's box, every role of its columns, drained whole into shared memory and gated
/// there into either a float half (optionally recording `amax` under `GatedSink::SwigluAmax`) or
/// packed NVFP4 buffers directly in registers (`GatedSink::SwigluNvfp4*`).
///
/// # Assumptions
///
/// - The call's weight is laid in pairs (its tile order's roles are
///   [`Pairs`](cubek_std::layout::ColumnRoles::Pairs)).
/// - Under [`GatedOutput::Half`], `half` is `[rows, n / 2]` of the product's element, and when
///   `amax` is `Some`, it holds at least one 4-byte aligned `f32`/`u32` word initialized to the
///   bit-pattern of a non-negative `f32` (typically `0`) and is disjoint from `half`.
/// - Under [`GatedOutput::Nvfp4`], the output buffers match `layout`, `bound` holds one finite
///   float element on the call's device, and `out_words`, `out_scales`, `out_global_scale`, and
///   `bound` are pairwise disjoint.
///
/// # Guarantees
///
/// It writes what the plain product into a buffer, then SwiGLU (and NVFP4 quantization under
/// `GatedOutput::Nvfp4`), writes. It allocates nothing, and the gate|up product never reaches
/// global memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedGatedProductRoutine;

/// The knobs of the matmul it runs: the gating has none, its units being the cube's and its
/// width derived from the device and output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedGatedProductRoutineSettings {
    pub product: CubeStagedTmaStoredMatmulRoutineSettings,
}

/// Selected gating microkernel for [`CubeStagedGatedProductRoutineBlueprint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GatedSinkMicrokernel {
    /// Float-half gating (with optional `amax` reduction).
    Half(CubeRegionSwigluMicrokernel),
    /// Direct in-register SwiGLU + NVFP4 quantization.
    Nvfp4(CubeRegionSwigluNvfp4Microkernel),
}

/// Every decision of one launch: the matmul's, the gating microkernel, and the sink mode.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeStagedGatedProductRoutineBlueprint {
    pub product: CubeStagedMatmulRoutineBlueprint,
    pub sink: GatedSinkMicrokernel,
    pub mode: GatedSink,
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
    /// - `blueprint` and `grid` come from [`prepare`](Routine::prepare) on `call`'s problem.
    /// - Under [`GatedOutput::Half`], when `amax` is `Some`, `amax[0]` is initialized to a
    ///   non-negative `f32` bit-pattern and disjoint from `half`.
    ///
    /// # Guarantees
    ///
    /// It launches once and allocates nothing.
    ///
    /// # Errors
    ///
    /// A [`Broken`](Decline::Broken) decline before anything launches where the call does not
    /// state the problem the blueprint was prepared on: sink mismatch
    /// (`call.sink() != blueprint.mode`), invalid `amax`
    /// ([`GATED_AMAX_MISSTATED`](crate::kernels::GATED_AMAX_MISSTATED)), weight not laid in pairs,
    /// output shape mismatch
    /// ([`GATED_HALF_MISSHAPEN`](cubek_matmul::kernels::GATED_HALF_MISSHAPEN)); where the
    /// blueprint was not prepared for the call's roles; and where a descriptor finds false what
    /// the preparation claimed.
    pub fn launch(
        &self,
        call: &GatedProductCall,
        blueprint: CubeStagedGatedProductRoutineBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let sink_matches = matches!(
            (&call.output, blueprint.sink),
            (GatedOutput::Half { .. }, GatedSinkMicrokernel::Half(_))
                | (GatedOutput::Nvfp4(_), GatedSinkMicrokernel::Nvfp4(_))
        );
        if call.sink() != blueprint.mode || !sink_matches {
            return Result::broken(GATED_CALL_PREPARED);
        }
        let tensors = call.tensors().or_broken(GATED_CALL_PREPARED)?;
        let sink_microkernel = blueprint.sink;
        let box_rows = blueprint.product.partitioning.rows() as usize;
        let box_cols = blueprint.product.partitioning.columns() as usize;
        let [rows, cols] = call.output_shape();
        let (Ok(half_rows), Ok(half_cols)) = (u32::try_from(rows), u32::try_from(cols)) else {
            return Result::broken(GATED_CALL_PREPARED);
        };
        let roles = tensors.out().roles.count();
        if !virtual_product_fits_u32(rows, roles, cols) {
            return Result::broken(GATED_CALL_PREPARED);
        }
        CubeStagedTmaStoredMatmulRoutine.dispatch_into_region::<GatedSwigluDestination>(
            &tensors,
            blueprint.product,
            grid,
            |region| {
                let sink = match (&call.output, sink_microkernel) {
                    (GatedOutput::Half { amax, .. }, GatedSinkMicrokernel::Half(microkernel)) => {
                        half_sink_operand(
                            region
                                .half
                                .expect("GatedOutput::Half binds the half tensor"),
                            amax.as_ref(),
                            microkernel,
                        )
                    }
                    (GatedOutput::Nvfp4(nvfp4), GatedSinkMicrokernel::Nvfp4(microkernel)) => {
                        GatedSwigluSinkOperand::Nvfp4 {
                            output: nvfp4.clone(),
                            microkernel,
                        }
                    }
                    _ => unreachable!("sink_matches checked above"),
                };
                GatedSwigluOperand {
                    sink,
                    half_rows,
                    half_cols,
                    product: region.product,
                    box_rows,
                    box_cols,
                }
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
        vectorization.require(VectorRequirement::Access {
            operand: out,
            elements: problem.product.n,
        });
        vectorization.width(out, |_| hw.load_values(element))
    }

    /// Checks hardware and layout prerequisites for `problem.sink` before preparing the matmul.
    fn check_sink_support(hw: &Hardware, problem: &GatedProductProblem) -> Result<(), Decline> {
        let rows = problem.product.stated_rows;
        let cols = problem.product.n;
        let roles = problem.product.roles.count();
        if !virtual_product_fits_u32(rows, roles, cols) {
            return Err(GATED_NVFP4_LAYOUT_UNSERVED);
        }
        match problem.sink {
            GatedSink::Swiglu => Ok(()),
            GatedSink::SwigluAmax => Self::check_amax_support(hw),
            GatedSink::SwigluNvfp4Rows => Self::check_nvfp4_support(hw, problem, None),
            GatedSink::SwigluNvfp4TileOrder { tile_k, tile_rows } => {
                Self::check_nvfp4_support(hw, problem, Some((tile_k, tile_rows)))
            }
        }
    }

    fn check_amax_support(hw: &Hardware) -> Result<(), Decline> {
        Self::check_amax_plane_ops(hw)?;
        Self::check_amax_atomics(hw)
    }

    fn check_nvfp4_support(
        hw: &Hardware,
        problem: &GatedProductProblem,
        tile: Option<(usize, usize)>,
    ) -> Result<(), Decline> {
        let valid_out = matches!(
            problem.product.elements.out,
            ElemType::Float(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)
        );
        if !valid_out {
            return Err(GATED_NVFP4_LAYOUT_UNSERVED);
        }
        let has_planes = hw.properties.features.plane.contains(Plane::Ops);
        let has_e2m1 = hw
            .properties
            .features
            .type_usage(ElemType::Float(FloatKind::E2M1x2))
            .contains(TypeUsage::Conversion);
        let has_e4m3 = hw
            .properties
            .features
            .type_usage(ElemType::Float(FloatKind::E4M3))
            .contains(TypeUsage::Conversion);
        if !has_planes || !has_e2m1 || !has_e4m3 {
            return Err(GATED_NVFP4_NEEDS_PLANES);
        }
        let n_half = problem.product.n;
        if n_half == 0 || !n_half.is_multiple_of(64) {
            return Err(GATED_NVFP4_LAYOUT_UNSERVED);
        }
        let Some((tile_k, tile_rows)) = tile else {
            return Ok(());
        };
        super::nvfp4::validate_tile_order_dims(
            problem.product.stated_rows,
            n_half,
            tile_k,
            tile_rows,
        )
    }

    fn check_nvfp4_prepared(
        sink: GatedSink,
        box_n_role: usize,
        grid: &Grid,
    ) -> Result<(), Decline> {
        if !sink.is_nvfp4() {
            return Ok(());
        }
        if !box_n_role.is_multiple_of(64) {
            return Err(GATED_NVFP4_BOX_N_UNALIGNED);
        }
        let plane_width = grid.planes().width;
        if plane_width < 8 || !plane_width.is_multiple_of(8) {
            return Err(GATED_NVFP4_NEEDS_PLANES);
        }
        Ok(())
    }

    fn check_amax_plane_ops(hw: &Hardware) -> Result<(), Decline> {
        if !hw.properties.features.plane.contains(Plane::Ops) {
            return Err(Decline::PlanesUnavailable);
        }
        Ok(())
    }

    fn check_amax_atomics(hw: &Hardware) -> Result<(), Decline> {
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        let has_global_max = hw
            .properties
            .atomic_type_usage(u32_atomic)
            .contains(AtomicUsage::MinMax);
        let has_shared_max = hw
            .properties
            .shared_atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::LoadStore | AtomicUsage::MinMax);
        if !has_global_max || !has_shared_max {
            return Err(GATED_AMAX_ATOMIC_UNSUPPORTED);
        }
        Ok(())
    }

    /// Reserves shared memory for `GatedSink::SwigluAmax`'s cube-local `Atomic<u32>` reduction.
    fn reserve_amax_shared_memory(
        hw: &Hardware,
        sink: GatedSink,
        grid: &mut Grid,
    ) -> Result<(), Decline> {
        if sink != GatedSink::SwigluAmax {
            return Ok(());
        }
        let needed = grid.shared_memory.saturating_add(AMAX_SHARED_BYTES);
        let available = hw.shared_memory_budget();
        if needed > available {
            return Err(Decline::SharedMemoryPastDevice {
                bytes: needed,
                most: available,
            });
        }
        grid.shared_memory = needed;
        Ok(())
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
    /// ([`prepare_for_region`](CubeStagedTmaStoredMatmulRoutine::prepare_for_region)), and its
    /// sink prepared for `problem.sink`.
    fn prepare(
        hw: &Hardware,
        problem: &GatedProductProblem,
        settings: &CubeStagedGatedProductRoutineSettings,
    ) -> Result<(CubeStagedGatedProductRoutineBlueprint, Grid), Decline> {
        Self::check_sink_support(hw, problem)?;
        let (mut product, mut grid) = CubeStagedTmaStoredMatmulRoutine::prepare_for_region(
            hw,
            &problem.product,
            &settings.product,
        )?;
        let box_n_role = product.partitioning.columns() as usize;
        Self::check_nvfp4_prepared(problem.sink, box_n_role, &grid)?;
        Self::reserve_amax_shared_memory(hw, problem.sink, &mut grid)?;
        let element = problem.product.elements.out;
        let (out_width, sink) = match problem.sink.is_nvfp4() {
            true => (
                1,
                GatedSinkMicrokernel::Nvfp4(CubeRegionSwigluNvfp4Microkernel::new(element)),
            ),
            false => (
                Self::half_width(hw, problem, &product),
                GatedSinkMicrokernel::Half(CubeRegionSwigluMicrokernel::new(element)),
            ),
        };
        product.widths.out = out_width;
        Ok((
            CubeStagedGatedProductRoutineBlueprint {
                product,
                sink,
                mode: problem.sink,
            },
            grid,
        ))
    }

    /// The matmul's estimate, which counts a cube's box over one role's columns, restated over
    /// every role a cube computes and reads the weight's columns of; its write the half's (or
    /// packed NVFP4 bytes under NVFP4 sinks).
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
        staging.operations *= roles as f64;
        // The matmul's reads are the lhs's, then the rhs's.
        if let [_, rhs] = staging.reads.as_mut_slice() {
            rhs.bytes *= roles as u64;
        }
        let run_bytes = output_run_bytes(problem.sink, columns, problem.product.elements.out);
        staging.writes = vec![GlobalStream {
            bytes: rows * run_bytes as u64,
            run_bytes,
        }];
    }
}

fn virtual_product_fits_u32(rows: usize, roles: usize, cols: usize) -> bool {
    let elements = rows.checked_mul(roles).and_then(|v| v.checked_mul(cols));
    elements.and_then(|v| u32::try_from(v).ok()).is_some()
}

fn half_sink_operand(
    half: cubecl::tile::TileTensorLaunch,
    amax: Option<&cubecl::std::tensor::TensorHandle>,
    microkernel: CubeRegionSwigluMicrokernel,
) -> GatedSwigluSinkOperand {
    let amax = amax.map(|handle| {
        // SAFETY: `call.tensors()` ran `validate_amax_handle()`, verifying `handle` is 4-byte
        // aligned and holds at least one 32-bit word.
        unsafe { cubecl::prelude::BufferArg::from_raw_parts(handle.handle.clone(), 1) }
    });
    GatedSwigluSinkOperand::Half {
        half,
        amax,
        microkernel,
    }
}

fn output_run_bytes(sink: GatedSink, columns: usize, out_elem: ElemType) -> usize {
    match sink.is_nvfp4() {
        true => columns / 2 + columns / 16,
        false => columns * out_elem.size(),
    }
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
            sink: GatedSink::Swiglu,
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

    fn gated_problem(hw: &Hardware, sink: GatedSink) -> GatedProductProblem {
        gated_problem_with_cols(hw, 37, 96, sink)
    }

    fn gated_problem_with_cols(
        hw: &Hardware,
        rows: usize,
        n_half: usize,
        sink: GatedSink,
    ) -> GatedProductProblem {
        use cubecl::tile::Dimension;
        use cubek_matmul::kernels::select::packed::nvfp4_scheme;
        use cubek_microkernel::matmul::{MatmulOperands, MatmulStoredTile};
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
        use cubek_std::matmul_dimensions::{K, M, N};

        let f16 = ElemType::Float(FloatKind::F16);
        let order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
            .expect("NVFP4 lays a 128 x 8 tile");
        let packing = |scheme: cubecl::quant::scheme::QuantScheme,
                       dimensions: [Dimension; 2],
                       order: TileOrder,
                       across| Packing {
            operand: Operand::of_scheme(&scheme, K, dimensions)
                .and_then(|operand| {
                    operand.in_tile_order(
                        order,
                        across,
                        hw.load_values(ElemType::UInt(UIntKind::U32)),
                    )
                })
                .expect("NVFP4 reads in tile order"),
            scheme,
        };
        let tile = Some(MatmulStoredTile {
            rows: 8,
            columns: 128,
        });
        let product = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: tile,
                rhs: tile,
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                rows,
                2 * n_half,
                512,
                f16,
                MatmulOperands {
                    lhs: Some(packing(nvfp4_scheme(), [M, K], order, M)),
                    rhs: Some(packing(
                        tile_order::nvfp4_scheme(),
                        [K, N],
                        order.in_roles(ColumnRoles::Pairs),
                        N,
                    )),
                    out: None,
                },
            )
        }
        .in_roles(ColumnRoles::Pairs);
        GatedProductProblem {
            product,
            half_alignment: ElemAlignment::dense_rows(n_half),
            half_start_bytes: 0,
            sink,
        }
    }

    fn rtx_pro_6000_for_amax() -> Hardware {
        let mut hw = devices::offering_nvfp4(devices::rtx_pro_6000());
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        let props = std::sync::Arc::make_mut(&mut hw.properties);
        props.register_atomic_type_usage(u32_atomic, AtomicUsage::LoadStore | AtomicUsage::MinMax);
        props.register_shared_atomic_type_usage(
            u32_atomic,
            AtomicUsage::LoadStore | AtomicUsage::MinMax,
        );
        props.register_type_usage(
            ElemType::Float(FloatKind::E2M1x2),
            TypeUsage::Conversion | TypeUsage::Buffer,
        );
        props.register_type_usage(
            ElemType::Float(FloatKind::E4M3),
            TypeUsage::Conversion | TypeUsage::Buffer,
        );
        hw
    }

    /// A device without plane ops declines `GatedSink::SwigluAmax` with `PlanesUnavailable`.
    #[test]
    fn fused_amax_declines_without_plane_ops() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem(&hw, GatedSink::SwigluAmax);
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty());
        std::sync::Arc::make_mut(&mut hw.properties)
            .features
            .plane
            .remove(Plane::Ops);
        for settings in settings {
            let decline = CubeStagedGatedProductRoutine::prepare(&hw, &problem, &settings)
                .expect_err("a device without plane ops should decline SwigluAmax");
            assert_eq!(decline, Decline::PlanesUnavailable, "{settings}");
        }
    }

    /// A device without global `Atomic<u32>` max declines `GatedSink::SwigluAmax` as `Unserved`.
    #[test]
    fn fused_amax_declines_without_global_u32_atomic_max() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem(&hw, GatedSink::SwigluAmax);
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty());
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        if let Some(usage) = std::sync::Arc::make_mut(&mut hw.properties)
            .features
            .types
            .atomic
            .get_mut(&u32_atomic)
        {
            usage.remove(AtomicUsage::MinMax);
        }
        for settings in settings {
            let decline = CubeStagedGatedProductRoutine::prepare(&hw, &problem, &settings)
                .expect_err("missing global u32 atomic max should decline SwigluAmax");
            assert_eq!(decline, GATED_AMAX_ATOMIC_UNSUPPORTED, "{settings}");
        }
    }

    /// A device without shared `Atomic<u32>` max declines `GatedSink::SwigluAmax` as `Unserved`.
    #[test]
    fn fused_amax_declines_without_shared_u32_atomic_max() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem(&hw, GatedSink::SwigluAmax);
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty());
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        if let Some(usage) = std::sync::Arc::make_mut(&mut hw.properties)
            .features
            .types
            .shared_atomic
            .get_mut(&u32_atomic)
        {
            usage.remove(AtomicUsage::MinMax);
        }
        for settings in settings {
            let decline = CubeStagedGatedProductRoutine::prepare(&hw, &problem, &settings)
                .expect_err("missing shared u32 atomic max should decline SwigluAmax");
            assert_eq!(decline, GATED_AMAX_ATOMIC_UNSUPPORTED, "{settings}");
        }
    }

    /// `prepare` accounts for `AMAX_SHARED_BYTES` in `grid.shared_memory` and declines with
    /// `SharedMemoryPastDevice` when that addition exceeds the device budget.
    #[test]
    fn fused_amax_reserves_shared_memory_and_declines_past_budget() {
        let hw = rtx_pro_6000_for_amax();
        let plain_problem = gated_problem(&hw, GatedSink::Swiglu);
        let amax_problem = gated_problem(&hw, GatedSink::SwigluAmax);
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        let (setting, plain_grid) = settings
            .into_iter()
            .find_map(|s| {
                CubeStagedGatedProductRoutine::prepare(&hw, &plain_problem, &s)
                    .ok()
                    .map(|(_, g)| (s, g))
            })
            .expect("RTX PRO 6000 admits at least one gated setting");

        let (_, amax_grid) = CubeStagedGatedProductRoutine::prepare(&hw, &amax_problem, &setting)
            .expect("SwigluAmax should prepare on RTX PRO 6000");
        assert_eq!(
            amax_grid.shared_memory,
            plain_grid.shared_memory + AMAX_SHARED_BYTES
        );

        let mut tight_hw = hw.clone();
        std::sync::Arc::make_mut(&mut tight_hw.properties)
            .hardware
            .max_shared_memory_size = plain_grid.shared_memory;
        let decline = CubeStagedGatedProductRoutine::prepare(&tight_hw, &amax_problem, &setting)
            .expect_err("budget equal to plain shared_memory should decline SwigluAmax");
        assert!(
            matches!(decline, Decline::SharedMemoryPastDevice { .. }),
            "{decline:?}"
        );
    }

    /// NVFP4 sinks admit settings whose cube role width is divisible by 64 and decline others
    /// with `GATED_NVFP4_BOX_N_UNALIGNED` (or hardware unserved declines).
    #[test]
    fn fused_nvfp4_admits_64_aligned_box_n_settings() {
        let hw = rtx_pro_6000_for_amax();
        let aligned = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let mut admitted = 0usize;
        for setting in CubeStagedGatedProductRoutine::settings(&hw) {
            match CubeStagedGatedProductRoutine::prepare(&hw, &aligned, &setting) {
                Ok((bp, _)) => {
                    assert!(
                        (bp.product.partitioning.columns() as usize).is_multiple_of(64),
                        "accepted setting must have box_n_role % 64 == 0"
                    );
                    admitted += 1;
                }
                Err(decline) => assert!(!decline.is_broken(), "{setting}: {decline:?}"),
            }
        }
        assert!(
            admitted > 0,
            "RTX PRO 6000 should admit at least one NVFP4 gated setting"
        );
    }

    /// NVFP4 sinks decline `n_half` not divisible by 64 with `GATED_NVFP4_LAYOUT_UNSERVED`.
    #[test]
    fn fused_nvfp4_declines_unaligned_n_half() {
        let hw = rtx_pro_6000_for_amax();
        let unaligned = gated_problem_with_cols(&hw, 64, 96, GatedSink::SwigluNvfp4Rows);
        for setting in CubeStagedGatedProductRoutine::settings(&hw) {
            let err = CubeStagedGatedProductRoutine::prepare(&hw, &unaligned, &setting)
                .expect_err("n_half=96 is not divisible by 64");
            assert_eq!(err, GATED_NVFP4_LAYOUT_UNSERVED);
        }
    }

    /// `SwigluNvfp4TileOrder` declines rows or columns not divisible by `tile_rows` / `tile_k`.
    #[test]
    fn fused_nvfp4_tile_order_declines_unaligned_tile_extents() {
        let hw = rtx_pro_6000_for_amax();
        let bad_rows = gated_problem_with_cols(
            &hw,
            37,
            256,
            GatedSink::SwigluNvfp4TileOrder {
                tile_k: 128,
                tile_rows: 16,
            },
        );
        for setting in CubeStagedGatedProductRoutine::settings(&hw) {
            let err = CubeStagedGatedProductRoutine::prepare(&hw, &bad_rows, &setting)
                .expect_err("rows=37 is not divisible by tile_rows=16");
            assert_eq!(err, GATED_NVFP4_LAYOUT_UNSERVED);
        }
    }

    /// NVFP4 sinks decline cleanly when `Plane::Ops` is absent.
    #[test]
    fn fused_nvfp4_declines_without_plane_ops() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty());
        std::sync::Arc::make_mut(&mut hw.properties)
            .features
            .plane
            .remove(Plane::Ops);
        for setting in settings {
            let err = CubeStagedGatedProductRoutine::prepare(&hw, &problem, &setting)
                .expect_err("missing Plane::Ops should decline NVFP4 sink");
            assert_eq!(err, GATED_NVFP4_NEEDS_PLANES);
        }
    }

    /// NVFP4 sinks decline cleanly when the device lacks `e2m1x2` or `e4m3` conversions.
    #[test]
    fn fused_nvfp4_declines_without_fp4_or_fp8_conversions() {
        for missing in [FloatKind::E2M1x2, FloatKind::E4M3] {
            let mut hw = rtx_pro_6000_for_amax();
            let problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
            let settings = CubeStagedGatedProductRoutine::settings(&hw);
            assert!(!settings.is_empty());
            std::sync::Arc::make_mut(&mut hw.properties)
                .features
                .types
                .elem
                .remove(&ElemType::Float(missing));
            for setting in settings {
                let err = CubeStagedGatedProductRoutine::prepare(&hw, &problem, &setting)
                    .expect_err("missing conversion type should decline NVFP4 sink");
                assert_eq!(err, GATED_NVFP4_NEEDS_PLANES, "{missing:?} at {setting}");
            }
        }
    }

    /// NVFP4 sinks decline cleanly when the device's plane width is narrower than 8 lanes.
    #[test]
    fn fused_nvfp4_declines_when_plane_width_narrower_than_eight() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty());
        let topology = devices::topology(&mut hw);
        topology.plane_size_min = 4;
        topology.plane_size_max = 4;
        for setting in settings {
            let err = CubeStagedGatedProductRoutine::prepare(&hw, &problem, &setting)
                .expect_err("4-lane planes cannot run 8-lane NVFP4 microkernel groups");
            assert!(!err.is_broken(), "{setting}: {err:?}");
        }
    }

    /// `launch` declines with `Broken` when `call.sink()` does not match `blueprint.mode`.
    #[test]
    fn launch_declines_sink_mismatch_as_broken() {
        use cubecl::CubeTuneId;
        use cubecl::std::tensor::TensorHandle;
        use cubecl::zspace::metadata::Metadata;
        use cubecl::zspace::{Shape, Strides};
        use cubek_matmul::kernels::plan::{MatmulCall, MatmulCallInput};
        use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};

        let hw = rtx_pro_6000_for_amax();
        let amax_problem = gated_problem(&hw, GatedSink::SwigluAmax);
        let (blueprint, grid) = CubeStagedGatedProductRoutine::settings(&hw)
            .into_iter()
            .find_map(|s| CubeStagedGatedProductRoutine::prepare(&hw, &amax_problem, &s).ok())
            .expect("RTX PRO 6000 admits SwigluAmax");

        let client = cubecl::test_device().client();
        let dummy = |shape: [usize; 2]| {
            let handle = client.empty(shape[0] * shape[1] * 2);
            TensorHandle::new(
                handle,
                Shape::from(shape),
                Strides::from([shape[1], 1]),
                ElemType::Float(FloatKind::F16),
            )
        };
        let lhs_handle = dummy([37, 256]);
        let rhs_handle = dummy([256, 192]);
        let half_handle = dummy([37, 96]);
        let call = GatedProductCall {
            product: MatmulCall {
                hw: Hardware::from_client(&client),
                client: client.clone(),
                tune_id: CubeTuneId::new(&client, &cubecl::test_device()),
                lhs: MatmulCallInput {
                    tensor: StoredTensor::plain(PlainTensor::of_handle(lhs_handle)),
                    meta: Metadata::new(Shape::from([37, 256]), Strides::from([256, 1])),
                    framework_dequantize: None,
                },
                rhs: MatmulCallInput {
                    tensor: StoredTensor::plain(PlainTensor::of_handle(rhs_handle)),
                    meta: Metadata::new(Shape::from([256, 192]), Strides::from([192, 1])),
                    framework_dequantize: None,
                },
                out: ElemType::Float(FloatKind::F16),
                destination: None,
            },
            output: GatedOutput::Half {
                half: half_handle,
                amax: None, // Swiglu call vs SwigluAmax blueprint!
            },
        };
        let decline = CubeStagedGatedProductRoutine
            .launch(&call, blueprint, grid)
            .expect_err("sink mismatch should decline");
        assert!(decline.is_broken(), "{decline:?}");
    }
}
