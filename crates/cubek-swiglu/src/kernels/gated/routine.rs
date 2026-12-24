//! The gated product's routine ([`CubeStagedGatedProductRoutine`]).

use crate::kernels::{
    GatedProductCall, GatedProductProblem, GatedSink, GatedSinkMicrokernel, GatedSwigluDestination,
};
use core::fmt::{Display, Formatter};
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_compose::{ExecutionPlan, StageProblem};
use cubek_matmul::kernels::{
    CubeStagedRegionMatmulRoutine, CubeStagedRegionMatmulRoutineSettings, CubeStagedRegionProblem,
    MatmulPartitioning, MatmulRegion, MatmulRegionPrepared, MatmulRegionStrategy,
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernel;
use cubek_microkernel::swiglu::cube::{
    CubeRegionNvfp4SwigluMicrokernel, CubeRegionSwigluMicrokernel,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{GlobalStream, KernelEstimate};
use cubek_std::routine::{Grid, Routine};

/// Declined when a compiled gated-product execution plan does not match the expected contraction
/// and optional amax reduction stages.
const GATED_PLAN_UNSERVED: Decline = Decline::Unserved {
    why: "gated product requires a fused contraction stage with an optional amax reduction stage",
};

/// Whether `stage` represents a single (non-dual) contraction.
fn is_single_contraction(stage: &StageProblem) -> bool {
    stage.has_contraction() && !stage.has_dual_contraction()
}

/// `silu(lhs · gate) ⊙ (lhs · up)` in one launch: the TMA-stored staged matmul over a weight in
/// pairs, each cube's box, every role of its columns, drained whole into shared memory and gated
/// there into either a float half (optionally recording `amax`) or, quantized under NVFP4
/// directly in registers, packed words and block scales.
///
/// # Assumptions
///
/// - The call's weight is laid in pairs (its tile order's roles are
///   [`Pairs`](cubek_std::layout::ColumnRoles::Pairs)).
/// - Under [`GatedOutput::Half`](crate::kernels::GatedOutput::Half), `half` is `[rows, n / 2]` of the product's element, and when
///   `amax` is `Some`, it holds at least one 4-byte aligned `f32`/`u32` word initialized to the
///   bit-pattern of a non-negative `f32` (typically `0`) and is disjoint from `half`.
/// - Under [`GatedOutput::Quantized`](crate::kernels::GatedOutput::Quantized), the output buffers match `layout`, `bound` holds one finite
///   float element on the call's device, and `out_words`, `out_scales`, `out_global_scale`, and
///   `bound` are pairwise disjoint.
///
/// # Guarantees
///
/// It writes what the plain product into a buffer, then SwiGLU (and NVFP4 quantization under
/// `GatedOutput::Quantized`), writes. It allocates nothing, and the gate|up product never reaches
/// global memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedGatedProductRoutine;

/// The knobs of the region-handoff matmul it runs: the gating has none, its units being the
/// cube's and its width derived from the device and output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedGatedProductRoutineSettings {
    pub product: CubeStagedRegionMatmulRoutineSettings,
}

/// Every decision of one launch: the prepared region matmul, the gating microkernel, and the sink
/// mode.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeStagedGatedProductRoutineBlueprint {
    pub product: MatmulRegionPrepared,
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
    /// - Under [`GatedOutput::Half`](crate::kernels::GatedOutput::Half), when `amax` is `Some`, `amax[0]` is initialized to a
    ///   non-negative `f32` bit-pattern and disjoint from `half`.
    ///
    /// # Guarantees
    ///
    /// It launches once and allocates nothing.
    ///
    /// # Errors
    ///
    /// A [`Broken`](Decline::Broken) decline before anything launches where the call does not
    /// state the problem the blueprint was prepared on: no sink (`call.sink()` declines, with
    /// [`GATED_SCHEME_UNSERVED`](crate::kernels::GATED_SCHEME_UNSERVED) as its cause) or another
    /// than the blueprint's (`call.sink() != blueprint.mode`), invalid `amax`
    /// ([`GATED_AMAX_MISSTATED`](crate::kernels::GATED_AMAX_MISSTATED)), NVFP4 buffers misstated
    /// ([`GATED_NVFP4_BUFFER_MISSTATED`](crate::kernels::GATED_NVFP4_BUFFER_MISSTATED)), weight
    /// not laid in pairs, output shape mismatch
    /// ([`GATED_HALF_MISSHAPEN`](cubek_matmul::kernels::GATED_HALF_MISSHAPEN)); where the
    /// blueprint was not prepared for the call's roles; and where a descriptor finds false what
    /// the preparation claimed.
    pub fn launch(
        &self,
        call: &GatedProductCall,
        blueprint: CubeStagedGatedProductRoutineBlueprint,
        _grid: Grid,
    ) -> Result<(), Decline> {
        let (tensors, half_rows, half_cols) =
            blueprint.sink.validate_launch(call, blueprint.mode)?;
        let sink_microkernel = blueprint.sink;
        let box_rows = blueprint.product.cube_box_row_count();
        let box_cols = blueprint.product.cube_box_col_count();
        blueprint
            .product
            .dispatch::<GatedSwigluDestination>(&tensors, |region| {
                sink_microkernel
                    .build_operand(call, region, half_rows, half_cols, box_rows, box_cols)
            })
    }
}

impl Routine for CubeStagedGatedProductRoutine {
    type Problem = GatedProductProblem;
    type Microkernel = CubeStagedMatmulMicrokernel;
    type Settings = CubeStagedGatedProductRoutineSettings;
    type Blueprint = CubeStagedGatedProductRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// The region-handoff matmul's settings (float and block-scaled): each declines the other
    /// kind of product before compiling anything.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        MatmulRegion::settings(hw)
            .into_iter()
            .map(|product| CubeStagedGatedProductRoutineSettings { product })
            .collect()
    }

    fn vectorize(
        microkernel: &CubeStagedMatmulMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        <CubeStagedRegionMatmulRoutine as Routine>::vectorize(
            microkernel,
            partitioning,
            vectorization,
        );
    }

    /// Prepares the region-handoff matmul with the output alignment and any `amax` shared-memory
    /// reservation validated upfront inside [`MatmulRegion::prepare`], and prepares the sink
    /// microkernel for the problem's output.
    fn prepare(
        hw: &Hardware,
        problem: &GatedProductProblem,
        settings: &CubeStagedGatedProductRoutineSettings,
    ) -> Result<(CubeStagedGatedProductRoutineBlueprint, Grid), Decline> {
        let mode = GatedSinkMicrokernel::check_support(hw, problem)?;
        let plan = ExecutionPlan::plan_composable(hw, problem)?;
        let (contraction, has_amax_stage) = match plan.stages() {
            [contraction] if is_single_contraction(&contraction.problem) => (contraction, false),
            [contraction, reduction]
                if is_single_contraction(&contraction.problem)
                    && reduction.problem.has_reduction() =>
            {
                (contraction, true)
            }
            _ => return Err(GATED_PLAN_UNSERVED),
        };
        if has_amax_stage != problem.epilogue.amax {
            return Err(GATED_PLAN_UNSERVED);
        }
        let has_quantize = contraction.problem.has_quantize();
        let region = MatmulRegion::new(MatmulRegionStrategy::Specific(settings.product));
        let prepared = region.prepare(
            hw,
            &problem.product,
            GatedSinkMicrokernel::region_spec(problem),
        )?;
        let grid = prepared.grid().clone();
        GatedSinkMicrokernel::check_nvfp4_prepared(
            &problem.epilogue.output,
            prepared.cube_box_col_count(),
            &grid,
        )?;
        let element = problem.product.elements.out;
        let sink = match has_quantize {
            false => GatedSinkMicrokernel::Half(CubeRegionSwigluMicrokernel::new(element)),
            true => GatedSinkMicrokernel::Nvfp4(CubeRegionNvfp4SwigluMicrokernel::new(element)),
        };
        Ok((
            CubeStagedGatedProductRoutineBlueprint {
                product: prepared,
                sink,
                mode,
            },
            grid,
        ))
    }

    /// The matmul's estimate, which counts a cube's box over one role's columns, restated over
    /// every role a cube computes and reads the weight's columns of; its write the half's (or
    /// the packed NVFP4 bytes of a quantized output). A quantized output under a scheme no
    /// setting serves, which `prepare` declines, leaves the matmul's estimate as it is.
    fn estimate(
        problem: &GatedProductProblem,
        blueprint: &CubeStagedGatedProductRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let region_problem = CubeStagedRegionProblem {
            product: problem.product.clone(),
            spec: GatedSinkMicrokernel::region_spec(problem),
        };
        <CubeStagedRegionMatmulRoutine as Routine>::estimate(
            &region_problem,
            blueprint.product.blueprint(),
            grid,
            estimate,
        );
        let Some(staging) = estimate.staging.as_mut() else {
            return;
        };
        let roles = problem.product.roles.count();
        let rows = blueprint.product.cube_box_row_count() as u64;
        let columns = blueprint.product.cube_box_col_count();
        let element = problem.product.elements.out;
        let Some(run_bytes) =
            GatedSinkMicrokernel::output_run_bytes(&problem.epilogue.output, columns, element)
        else {
            return;
        };
        staging.operations *= roles as f64;
        // The matmul's reads are the lhs's, then the rhs's.
        if let [_, rhs] = staging.reads.as_mut_slice() {
            *rhs = GatedSinkMicrokernel::scaled_stream(*rhs, roles as u64);
        }
        let out_operand_bytes = GatedSinkMicrokernel::output_run_bytes(
            &problem.epilogue.output,
            problem.product.n,
            element,
        )
        .map(|row_bytes| {
            (problem.product.batches_held.out as u64)
                .saturating_mul(problem.product.stated_rows as u64)
                .saturating_mul(row_bytes as u64)
        });
        staging.writes = vec![GlobalStream {
            bytes: rows * run_bytes as u64,
            run_bytes,
            operand_bytes: out_operand_bytes,
        }];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        BoundElement, GATED_NVFP4_LAYOUT_UNSERVED, GATED_NVFP4_NEEDS_E2M1_CONVERSION,
        GATED_NVFP4_NEEDS_E4M3_CONVERSION, GATED_NVFP4_OUT_ELEMENT_UNSERVED,
        GATED_NVFP4_PLANE_WIDTH_UNALIGNED, GATED_PRODUCT_PAST_32_BITS,
        GATED_QUANTIZED_AMAX_UNSERVED, GATED_SCHEME_UNSERVED, GateActivation, GatedEpilogue,
        GatedOutput, GatedOutputFormat, GatedQuantizedLayout,
    };
    use cubecl::features::{AtomicUsage, Plane, TypeUsage};
    use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
    use cubecl::quant::scheme::QuantScheme;
    use cubecl::tile::layout::ElemAlignment;
    use cubek_matmul::kernels::{MatmulRegionSpec, MatmulRoutineProblem};
    use cubek_microkernel::swiglu::cube::CubeRegionSwigluMicrokernel;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::layout::tile_order;

    /// The epilogue that drains a product of `n_half` columns a role into `sink`, its half dense.
    fn epilogue_of(sink: GatedSink, n_half: usize) -> GatedEpilogue {
        let float = GatedOutputFormat::Float {
            alignment: ElemAlignment::dense_rows(n_half),
            start_bytes: 0,
        };
        let nvfp4 = |layout| GatedOutputFormat::Quantized {
            scheme: QuantScheme::nvfp4(),
            layout,
        };
        let (amax, output) = match sink {
            GatedSink::Swiglu => (false, float),
            GatedSink::SwigluAmax => (true, float),
            GatedSink::SwigluNvfp4Rows => (false, nvfp4(GatedQuantizedLayout::Rows)),
            GatedSink::SwigluNvfp4TileOrder { tile_k, tile_rows } => (
                false,
                nvfp4(GatedQuantizedLayout::TileOrder { tile_k, tile_rows }),
            ),
        };
        GatedEpilogue {
            activation: GateActivation::Silu,
            amax,
            output,
        }
    }

    /// A device with no TMA engine declines every setting a device with one lists, as an
    /// Unsupported, before it plans anything.
    #[test]
    fn a_device_without_a_tma_engine_is_unsupported() {
        let f16 = ElemType::Float(FloatKind::F16);
        let roles = ColumnRoles::Pairs;
        let problem = GatedProductProblem {
            product: MatmulRoutineProblem::dense(37, 2 * 96, 256, f16).in_roles(roles),
            epilogue: epilogue_of(GatedSink::Swiglu, 96),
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

    /// On a non-TMA device offering matrix instructions (RDNA4), the routine lists settings and
    /// prepares a float-by-packed gated product laid in pairs using unit fill.
    #[test]
    fn rdna4_lists_and_prepares_paired_packed_gated_product() {
        let hw = devices::rdna4();
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty(), "RDNA4 should list gated settings");

        let problem = gated_problem_with_lhs(&hw, 256, 128, GatedSink::Swiglu, false);
        let mut prepared = 0usize;
        for setting in &settings {
            match CubeStagedGatedProductRoutine::prepare(&hw, &problem, setting) {
                Ok((bp, _)) => {
                    assert_eq!(
                        bp.product.blueprint().microkernel.fill().engine,
                        cubecl::tile::launch::CopyEngine::Units
                    );
                    prepared += 1;
                }
                Err(decline) if !decline.is_broken() => {}
                Err(decline) => panic!("{setting} is broken on RDNA4: {decline:?}"),
            }
        }
        assert!(
            prepared > 0,
            "at least one non-TMA setting should prepare F16 x NVFP4 on RDNA4"
        );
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
        gated_problem_with_lhs(hw, rows, n_half, sink, true)
    }

    fn gated_problem_with_lhs(
        hw: &Hardware,
        rows: usize,
        n_half: usize,
        sink: GatedSink,
        packed_lhs: bool,
    ) -> GatedProductProblem {
        use cubecl::tile::Dimension;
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
                lhs: tile.filter(|_| packed_lhs),
                rhs: tile,
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                rows,
                2 * n_half,
                512,
                f16,
                MatmulOperands {
                    lhs: packed_lhs
                        .then(|| packing(tile_order::nvfp4_row_scheme(), [M, K], order, M)),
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
            epilogue: epilogue_of(sink, n_half),
        }
    }

    fn rtx_pro_6000_for_amax() -> Hardware {
        let mut hw =
            devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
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
            assert_eq!(
                decline,
                GatedSinkMicrokernel::AMAX_ATOMIC_UNSUPPORTED,
                "{settings}"
            );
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
            assert_eq!(
                decline,
                GatedSinkMicrokernel::AMAX_ATOMIC_UNSUPPORTED,
                "{settings}"
            );
        }
    }

    /// `prepare` accounts for the amax reduction's shared memory
    /// ([`CubeRegionSwigluMicrokernel::AMAX_SHARED_BYTES`]) in `grid.shared_memory` and declines
    /// with `SharedMemoryPastDevice` when that addition exceeds the device budget.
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
            plain_grid.shared_memory + CubeRegionSwigluMicrokernel::AMAX_SHARED_BYTES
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
                        bp.product.cube_box_col_count().is_multiple_of(64),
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
            assert_eq!(err, Decline::PlanesUnavailable, "{setting}");
        }
    }

    /// NVFP4 sinks decline a device that lacks the `e2m1x2` or the `e4m3` conversion, each
    /// naming the one it lacks.
    #[test]
    fn fused_nvfp4_declines_without_fp4_or_fp8_conversions() {
        for (missing, cause) in [
            (FloatKind::E2M1x2, GATED_NVFP4_NEEDS_E2M1_CONVERSION),
            (FloatKind::E4M3, GATED_NVFP4_NEEDS_E4M3_CONVERSION),
        ] {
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
                assert_eq!(err, cause, "{missing:?} at {setting}");
            }
        }
    }

    /// NVFP4 sinks decline cleanly when the device's plane width is narrower than 8 lanes, with
    /// `GATED_NVFP4_PLANE_WIDTH_UNALIGNED` where the product itself prepares.
    #[test]
    fn fused_nvfp4_declines_when_plane_width_narrower_than_eight() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty());
        let topology = devices::topology(&mut hw);
        topology.plane_size_min = 4;
        topology.plane_size_max = 4;
        let mut narrow = 0usize;
        for setting in settings {
            let err = CubeStagedGatedProductRoutine::prepare(&hw, &problem, &setting)
                .expect_err("4-lane planes cannot run 8-lane NVFP4 microkernel groups");
            assert!(!err.is_broken(), "{setting}: {err:?}");
            narrow += usize::from(err == GATED_NVFP4_PLANE_WIDTH_UNALIGNED);
        }
        assert!(
            narrow > 0,
            "a setting the product prepares declines its planes"
        );
    }

    /// Every epilogue declines a product whose rows, by its roles, by one role's columns, count
    /// past `u32`, those no sink serves too: the product's size is read first.
    #[test]
    fn a_product_past_32_bits_is_declined_whatever_the_epilogue() {
        let f16 = ElemType::Float(FloatKind::F16);
        let (rows, n_half) = (1 << 16, 1 << 15);
        let sinks = [
            GatedSink::Swiglu,
            GatedSink::SwigluAmax,
            GatedSink::SwigluNvfp4Rows,
            GatedSink::SwigluNvfp4TileOrder {
                tile_k: 128,
                tile_rows: 16,
            },
        ];
        let unserved = [another_scheme(), quantized_amax()];
        let epilogues = sinks
            .map(|sink| epilogue_of(sink, n_half))
            .into_iter()
            .chain(unserved);
        let hw = devices::rtx_pro_6000();
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty());
        for epilogue in epilogues {
            let problem = GatedProductProblem {
                product: MatmulRoutineProblem::dense(rows, 2 * n_half, 256, f16)
                    .in_roles(ColumnRoles::Pairs),
                epilogue,
            };
            for setting in &settings {
                let decline = CubeStagedGatedProductRoutine::prepare(&hw, &problem, setting)
                    .expect_err("2^16 rows by 2 roles of 2^15 columns count past u32");
                assert_eq!(
                    decline, GATED_PRODUCT_PAST_32_BITS,
                    "{epilogue:?} {setting}"
                );
            }
        }
    }

    /// The Rows output under the tile order's row scheme: the same bytes in `u32` words, under
    /// another scheme than NVFP4.
    fn another_scheme() -> GatedEpilogue {
        GatedEpilogue {
            output: GatedOutputFormat::Quantized {
                scheme: tile_order::nvfp4_row_scheme(),
                layout: GatedQuantizedLayout::Rows,
            },
            ..epilogue_of(GatedSink::SwigluNvfp4Rows, 256)
        }
    }

    /// The NVFP4 Rows output, also recording `amax`.
    fn quantized_amax() -> GatedEpilogue {
        GatedEpilogue {
            amax: true,
            ..epilogue_of(GatedSink::SwigluNvfp4Rows, 256)
        }
    }

    /// An epilogue no sink serves is declined, as Unserved and naming its cause, before the
    /// device is read: a device without plane operations declines every NVFP4 setting with
    /// `PlanesUnavailable`, and these with their own causes.
    #[test]
    fn an_epilogue_no_sink_serves_is_declined_before_the_device_is_read() {
        let mut hw = rtx_pro_6000_for_amax();
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty());
        std::sync::Arc::make_mut(&mut hw.properties)
            .features
            .plane
            .remove(Plane::Ops);
        for (epilogue, cause) in [
            (another_scheme(), GATED_SCHEME_UNSERVED),
            (quantized_amax(), GATED_QUANTIZED_AMAX_UNSERVED),
        ] {
            let problem = GatedProductProblem {
                epilogue,
                ..gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows)
            };
            for setting in &settings {
                let decline = CubeStagedGatedProductRoutine::prepare(&hw, &problem, setting)
                    .expect_err("no sink serves the epilogue");
                assert_eq!(decline, cause, "{epilogue:?} {setting}");
            }
        }
    }

    /// The blueprint's mode is the sink the problem's epilogue drains into, and its gating
    /// microkernel the one its output's kind calls for.
    #[test]
    fn the_blueprint_names_the_sink_its_epilogue_drains_into() {
        let hw = rtx_pro_6000_for_amax();
        let tile_order = GatedSink::SwigluNvfp4TileOrder {
            tile_k: 128,
            tile_rows: 16,
        };
        for (sink, quantized) in [
            (GatedSink::Swiglu, false),
            (GatedSink::SwigluAmax, false),
            (GatedSink::SwigluNvfp4Rows, true),
            (tile_order, true),
        ] {
            let problem = gated_problem_with_cols(&hw, 64, 256, sink);
            let (blueprint, _) = CubeStagedGatedProductRoutine::settings(&hw)
                .into_iter()
                .find_map(|s| CubeStagedGatedProductRoutine::prepare(&hw, &problem, &s).ok())
                .expect("RTX PRO 6000 admits every sink");
            let gates_into_nvfp4 = matches!(blueprint.sink, GatedSinkMicrokernel::Nvfp4(_));
            assert_eq!((blueprint.mode, gates_into_nvfp4), (sink, quantized));
        }
    }

    /// The NVFP4 Rows blueprint the RTX PRO 6000 prepares first for 64 rows of 256 columns a
    /// role, with its problem and its grid.
    fn nvfp4_rows_prepared() -> (
        GatedProductProblem,
        CubeStagedGatedProductRoutineBlueprint,
        Grid,
    ) {
        let hw = rtx_pro_6000_for_amax();
        let problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let (blueprint, grid) = CubeStagedGatedProductRoutine::settings(&hw)
            .into_iter()
            .find_map(|s| CubeStagedGatedProductRoutine::prepare(&hw, &problem, &s).ok())
            .expect("RTX PRO 6000 admits NVFP4 Rows");
        (problem, blueprint, grid)
    }

    /// The estimate writes each row of a cube's box once, its run the box's columns as NVFP4
    /// stores them: half a byte a value and a block scale a byte.
    #[test]
    fn the_estimate_writes_a_quantized_output_as_its_scheme_stores_it() {
        let (problem, blueprint, grid) = nvfp4_rows_prepared();
        let mut estimate = KernelEstimate::from(&grid);
        CubeStagedGatedProductRoutine::estimate(&problem, &blueprint, &grid, &mut estimate);
        let columns = blueprint.product.cube_box_col_count();
        let run_bytes = columns / 2 + columns / 16;
        let rows = blueprint.product.cube_box_row_count() as u64;
        let staging = estimate.staging.expect("the matmul stages its operands");
        let total_rows = (problem.product.batches_held.out * problem.product.stated_rows) as u64;
        let total_row_bytes = (problem.product.n / 2 + problem.product.n / 16) as u64;
        assert_eq!(
            staging.writes,
            vec![GlobalStream {
                bytes: rows * run_bytes as u64,
                run_bytes,
                operand_bytes: Some(total_rows * total_row_bytes),
            }]
        );
    }

    /// Under a scheme no setting serves, the estimate leaves the matmul's as it is: nothing here
    /// counts what that scheme stores.
    #[test]
    fn the_estimate_under_a_scheme_no_setting_serves_is_the_matmul_estimate() {
        let (problem, blueprint, grid) = nvfp4_rows_prepared();
        let unserved = GatedProductProblem {
            epilogue: another_scheme(),
            ..problem
        };
        let mut estimate = KernelEstimate::from(&grid);
        CubeStagedGatedProductRoutine::estimate(&unserved, &blueprint, &grid, &mut estimate);
        let region_problem = CubeStagedRegionProblem {
            product: unserved.product.clone(),
            spec: GatedSinkMicrokernel::region_spec(&unserved),
        };
        let mut matmul = KernelEstimate::from(&grid);
        <CubeStagedRegionMatmulRoutine as Routine>::estimate(
            &region_problem,
            blueprint.product.blueprint(),
            &grid,
            &mut matmul,
        );
        assert_eq!(estimate, matmul);
    }

    /// A quantized output binds no half and states the narrowest width, which is the width the
    /// call stated as a dense row of one element.
    #[test]
    fn a_quantized_output_states_the_narrowest_width() {
        let hw = rtx_pro_6000_for_amax();
        let problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        assert_eq!(ElemAlignment::dense_rows(1), ElemAlignment::ONE);
        assert_eq!(
            GatedSinkMicrokernel::region_spec(&problem),
            MatmulRegionSpec {
                output_alignment: ElemAlignment::dense_rows(1),
                output_start_bytes: 0,
                extra_shared_memory_bytes: 0,
            }
        );
    }

    /// NVFP4 sinks decline a product written in an element they do not gate.
    #[test]
    fn fused_nvfp4_declines_a_product_not_written_in_a_float_it_gates() {
        let hw = rtx_pro_6000_for_amax();
        let mut problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        problem.product.elements.out = ElemType::Int(cubecl::ir::IntKind::I32);
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty());
        for setting in settings {
            let decline = CubeStagedGatedProductRoutine::prepare(&hw, &problem, &setting)
                .expect_err("an i32 product is not one the NVFP4 sink gates");
            assert_eq!(decline, GATED_NVFP4_OUT_ELEMENT_UNSERVED, "{setting}");
        }
    }

    /// `launch` declines with `Broken` when `call.sink()` does not match `blueprint.mode`.
    #[test]
    fn launch_declines_sink_mismatch_as_broken() {
        use cubecl::std::tensor::TensorHandle;
        use cubecl::zspace::{Shape, Strides};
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
            hw: Hardware::from_client(&client),
            client: client.clone(),
            lhs: StoredTensor::plain(PlainTensor::from_handle(lhs_handle)),
            rhs: StoredTensor::plain(PlainTensor::from_handle(rhs_handle)),
            out: ElemType::Float(FloatKind::F16),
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

    /// `launch` declines a call quantized under another scheme than NVFP4 as `Broken`, the
    /// scheme's decline its cause, before anything launches.
    #[test]
    fn launch_declines_a_call_quantized_under_another_scheme_as_broken() {
        use crate::kernels::{GATED_SCHEME_UNSERVED, GatedQuantizedOutput, Nvfp4LayoutSpec};
        use cubecl::std::tensor::TensorHandle;
        use cubecl::zspace::{Shape, Strides};
        use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
        use cubek_std::layout::tile_order;

        let hw = rtx_pro_6000_for_amax();
        let rows_problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let (blueprint, grid) = CubeStagedGatedProductRoutine::settings(&hw)
            .into_iter()
            .find_map(|s| CubeStagedGatedProductRoutine::prepare(&hw, &rows_problem, &s).ok())
            .expect("RTX PRO 6000 admits SwigluNvfp4Rows");

        let client = cubecl::test_device().client();
        let f16 = ElemType::Float(FloatKind::F16);
        let plain = |shape: [usize; 2]| {
            let handle = client.empty(shape[0] * shape[1] * f16.size());
            let strides = Strides::from([shape[1], 1]);
            let tensor = TensorHandle::new(handle, Shape::from(shape), strides, f16);
            StoredTensor::plain(PlainTensor::from_handle(tensor))
        };
        let layout = Nvfp4LayoutSpec::dense_rows(64, 256);
        let words = layout.min_words().expect("the layout counts its words");
        let scales = layout
            .min_scale_words()
            .expect("the layout counts its scales");
        let call = GatedProductCall {
            hw: Hardware::from_client(&client),
            client: client.clone(),
            lhs: plain([64, 512]),
            rhs: plain([512, 512]),
            out: f16,
            output: GatedOutput::Quantized(GatedQuantizedOutput {
                scheme: tile_order::nvfp4_row_scheme(),
                out_words: client.empty(words * 4),
                out_words_len: words,
                out_scales: client.empty(scales * 4),
                out_scales_len: scales,
                out_global_scale: client.empty(4),
                bound: client.empty(4),
                bound_elem: BoundElement::F32,
                layout,
            }),
        };
        let decline = CubeStagedGatedProductRoutine
            .launch(&call, blueprint, grid)
            .expect_err("a call under another scheme states no sink");
        assert_eq!(
            decline,
            Decline::Broken {
                condition: GatedSinkMicrokernel::CALL_PREPARED,
                cause: Some(Box::new(GATED_SCHEME_UNSERVED)),
            }
        );
    }

    /// On RTX PRO 6000 over Devstral paired NVFP4 shapes (`n_half = 32768`, `k = 5120`, W4A16 and
    /// W4A4), every `CubeStagedGatedProductRoutine` setting either prepares cleanly or declines
    /// with `Decline::Unserved`, never `Decline::Broken`.
    #[test]
    fn paired_nvfp4_gated_settings_prepare_or_decline_unserved_on_rtx_pro_6000() {
        use cubecl::quant::scheme::{BlockScale, QuantStore, QuantValue, ScaleDtype};
        use cubek_microkernel::matmul::{MatmulOperands, MatmulStoredTile};
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order::{TileOrder, TileWords};
        use cubek_std::matmul_dimensions::{K, M, N};

        let hw = devices::rtx_pro_6000();
        let bf16 = ElemType::Float(FloatKind::BF16);
        let scheme = tile_order::nvfp4_scheme();
        let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
            .expect("NVFP4 128x8")
            .in_roles(ColumnRoles::Pairs);
        let rhs_operand = Operand::of_scheme(&scheme, K, [K, N])
            .expect("NVFP4 blocks K")
            .in_tile_order(order, N, hw.load_values(ElemType::UInt(UIntKind::U32)))
            .expect("tile order reads");
        let rhs_packing = Packing {
            operand: rhs_operand,
            scheme,
        };
        let lhs_scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([
                BlockScale::per_block([1, 16], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ])
            .with_store(QuantStore::PackedU32(1));
        let lhs_packing = Packing {
            operand: Operand::of_scheme(&lhs_scheme, K, [M, K]).expect("NVFP4 blocks K"),
            scheme: lhs_scheme,
        };
        let settings = CubeStagedGatedProductRoutine::settings(&hw);
        assert!(!settings.is_empty());

        for (w4a4, rows) in [(false, 8usize), (false, 32), (true, 64)] {
            let packings = MatmulOperands {
                lhs: w4a4.then_some(lhs_packing),
                rhs: Some(rhs_packing),
                out: None,
            };
            let product = MatmulRoutineProblem {
                stored_tiles: MatmulOperands {
                    lhs: None,
                    rhs: Some(MatmulStoredTile {
                        rows: 8,
                        columns: 128,
                    }),
                    out: None,
                },
                ..MatmulRoutineProblem::packed(rows, 2 * 32768, 5120, bf16, packings)
            }
            .in_roles(ColumnRoles::Pairs);
            let problem = GatedProductProblem {
                product,
                epilogue: epilogue_of(GatedSink::Swiglu, 32768),
            };
            let mut prepared = 0usize;
            for setting in &settings {
                match CubeStagedGatedProductRoutine::prepare(&hw, &problem, setting) {
                    Ok(_) => prepared += 1,
                    Err(decline) => assert!(
                        !decline.is_broken(),
                        "w4a4={w4a4} rows={rows} {setting}: {decline:?}"
                    ),
                }
            }
            assert!(
                prepared > 0,
                "w4a4={w4a4} rows={rows}: at least one staged gated setting must prepare"
            );
        }
    }
}
