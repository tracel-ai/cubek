//! The cube-shuffle gated product routine ([`CubeShuffleGatedProductRoutine`]).

use crate::kernels::{
    GatedProductCall, GatedProductProblem, GatedSink, GatedSinkMicrokernel, GatedSwigluDestination,
};
use core::fmt::{Display, Formatter};
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_matmul::kernels::{
    CubeShuffleRegionMatmulRoutine, CubeShuffleRegionMatmulRoutineBlueprint,
    CubeShuffleRegionMatmulRoutineSettings, CubeShuffleRegionProblem, MatmulPartitioning,
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::{GlobalStream, KernelEstimate};
use cubek_std::routine::{Grid, Routine};

/// `silu(lhs · gate) ⊙ (lhs · up)` in one launch over a packed weight in pairs using
/// [`CubeShuffleRegionMatmulRoutine`]: each cube owns every row of its column run, its planes
/// split `K`, each role computes in turn reusing one shared accumulator, and the completed
/// shared-memory box is gated whole before writing the output.
///
/// # Assumptions
///
/// - The call's weight is packed in tile order in pairs (its tile order's roles are
///   [`Pairs`](cubek_std::layout::ColumnRoles::Pairs) with block scales stored in tiles).
/// - Under [`GatedOutput::Half`](crate::kernels::GatedOutput::Half), `half` is `[rows, n / 2]` of
///   the product's element, and when `amax` is `Some`, it holds at least one 4-byte aligned
///   `f32`/`u32` word initialized to the bit-pattern of a non-negative `f32` and is disjoint from
///   `half`.
/// - Under [`GatedOutput::Quantized`](crate::kernels::GatedOutput::Quantized), the output buffers
///   match `layout`, `bound` holds one finite float element on the call's device, and `out_words`,
///   `out_scales`, `out_global_scale`, and `bound` are pairwise disjoint.
///
/// # Guarantees
///
/// Writes what the plain product into a buffer, then SwiGLU (and NVFP4 quantization when
/// quantized), writes. Allocates nothing, and the gate|up product never reaches global memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeShuffleGatedProductRoutine;

/// Settings of [`CubeShuffleGatedProductRoutine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleGatedProductRoutineSettings {
    pub product: CubeShuffleRegionMatmulRoutineSettings,
}

/// Every decision of one [`CubeShuffleGatedProductRoutine`] launch: the prepared region matmul,
/// the gating microkernel, and the sink mode.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeShuffleGatedProductRoutineBlueprint {
    pub product: CubeShuffleRegionMatmulRoutineBlueprint,
    pub sink: GatedSinkMicrokernel,
    pub mode: GatedSink,
}

impl Display for CubeShuffleGatedProductRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-shuffle-gated-product {}", self.product)
    }
}

impl CubeShuffleGatedProductRoutine {
    /// Launches `call` as `blueprint` and `grid` prepared it.
    ///
    /// # Assumptions
    ///
    /// - `blueprint` and `grid` come from [`prepare`](Routine::prepare) on `call`'s problem.
    /// - Under [`GatedOutput::Half`](crate::kernels::GatedOutput::Half), when `amax` is `Some`,
    ///   `amax[0]` is initialized to a non-negative `f32` bit-pattern and disjoint from `half`.
    ///
    /// # Guarantees
    ///
    /// Launches once and allocates nothing.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] before launching if `call` does not match `blueprint`, fails tensor
    /// validation, or was prepared for different column roles.
    pub fn launch(
        &self,
        call: &GatedProductCall,
        blueprint: CubeShuffleGatedProductRoutineBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let (tensors, half_rows, half_cols) =
            blueprint.sink.validate_launch(call, blueprint.mode)?;
        let sink_microkernel = blueprint.sink;
        let box_rows = blueprint.product.partitioning.rows() as usize;
        let box_cols = blueprint.product.partitioning.columns() as usize;
        CubeShuffleRegionMatmulRoutine::dispatch::<GatedSwigluDestination>(
            &tensors,
            blueprint.product,
            grid,
            |region| {
                sink_microkernel
                    .build_operand(call, region, half_rows, half_cols, box_rows, box_cols)
            },
        )
    }
}

impl Routine for CubeShuffleGatedProductRoutine {
    type Problem = GatedProductProblem;
    type Microkernel = CubeShuffleMatmulMicrokernel;
    type Settings = CubeShuffleGatedProductRoutineSettings;
    type Blueprint = CubeShuffleGatedProductRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeShuffleRegionMatmulRoutine::settings(hw)
            .into_iter()
            .map(|product| Self::Settings { product })
            .collect()
    }

    fn vectorize(
        microkernel: &CubeShuffleMatmulMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        <CubeShuffleRegionMatmulRoutine as Routine>::vectorize(
            microkernel,
            partitioning,
            vectorization,
        );
    }

    fn prepare(
        hw: &Hardware,
        problem: &GatedProductProblem,
        settings: &CubeShuffleGatedProductRoutineSettings,
    ) -> Result<(CubeShuffleGatedProductRoutineBlueprint, Grid), Decline> {
        let mode = GatedSinkMicrokernel::check_support(hw, problem)?;
        let region_problem = CubeShuffleRegionProblem {
            product: problem.product.clone(),
            spec: GatedSinkMicrokernel::region_spec(problem),
        };
        let (product, grid) =
            CubeShuffleRegionMatmulRoutine::prepare(hw, &region_problem, &settings.product)?;
        GatedSinkMicrokernel::check_nvfp4_prepared(
            &problem.epilogue.output,
            product.partitioning.columns() as usize,
            &grid,
        )?;
        let sink = GatedSinkMicrokernel::for_output(
            &problem.epilogue.output,
            problem.product.elements.out,
        );
        Ok((
            CubeShuffleGatedProductRoutineBlueprint {
                product,
                sink,
                mode,
            },
            grid,
        ))
    }

    /// Delegates to [`CubeShuffleRegionMatmulRoutine::estimate`] (which already accounts for all
    /// roles' compute and reads) and replaces `writes` with the gated output stream.
    fn estimate(
        problem: &GatedProductProblem,
        blueprint: &CubeShuffleGatedProductRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let region_problem = CubeShuffleRegionProblem {
            product: problem.product.clone(),
            spec: GatedSinkMicrokernel::region_spec(problem),
        };
        <CubeShuffleRegionMatmulRoutine as Routine>::estimate(
            &region_problem,
            &blueprint.product,
            grid,
            estimate,
        );
        let Some(staging) = estimate.staging.as_mut() else {
            return;
        };
        let box_columns = blueprint.product.partitioning.columns() as usize;
        let rows = blueprint.product.partitioning.rows();
        let element = problem.product.elements.out;
        let Some(run_bytes) =
            GatedSinkMicrokernel::output_run_bytes(&problem.epilogue.output, box_columns, element)
        else {
            return;
        };
        let cubes = grid.cubes().expect("a static grid").max(1);
        let walks = (problem.product.n as u64)
            .div_ceil(box_columns.max(1) as u64)
            .div_ceil(cubes);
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
            bytes: rows * walks * run_bytes as u64,
            run_bytes,
            operand_bytes: out_operand_bytes,
        }];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{GateActivation, GatedEpilogue, GatedOutputFormat};
    use cubecl::features::{AtomicUsage, MmaConfig, Plane};
    use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
    use cubecl::tile::layout::ElemAlignment;
    use cubek_matmul::kernels::MatmulRoutineProblem;
    use cubek_microkernel::matmul::{MatmulOperands, MatmulStoredTile};
    use cubek_microkernel::swiglu::cube::CubeRegionSwigluMicrokernel;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
    use cubek_std::matmul_dimensions::{K, N};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn rtx_pro_6000_decoding() -> Hardware {
        let shape = MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 16,
        };
        let mut hw = devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [shape],
        );
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        let props = std::sync::Arc::make_mut(&mut hw.properties);
        props.register_atomic_type_usage(u32_atomic, AtomicUsage::LoadStore | AtomicUsage::MinMax);
        props.register_shared_atomic_type_usage(
            u32_atomic,
            AtomicUsage::LoadStore | AtomicUsage::MinMax,
        );
        hw
    }

    fn paired_nvfp4_problem(
        hw: &Hardware,
        rows: usize,
        n_half: usize,
        k: usize,
        amax: bool,
    ) -> GatedProductProblem {
        let scheme = tile_order::nvfp4_scheme();
        let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
            .expect("NVFP4 lays a 128 x 8 tile")
            .in_roles(ColumnRoles::Pairs);
        let operand = Operand::of_scheme(&scheme, K, [K, N])
            .expect("NVFP4 blocks K")
            .in_tile_order(order, N, hw.load_values(ElemType::UInt(UIntKind::U32)))
            .expect("tile order reads");
        let packing = Packing { operand, scheme };
        let product = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: None,
                rhs: Some(MatmulStoredTile {
                    rows: 8,
                    columns: 128,
                }),
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                rows,
                2 * n_half,
                k,
                F16,
                MatmulOperands {
                    rhs: Some(packing),
                    ..MatmulOperands::all(None)
                },
            )
        }
        .in_roles(ColumnRoles::Pairs);
        GatedProductProblem {
            product,
            epilogue: GatedEpilogue {
                activation: GateActivation::Silu,
                amax,
                output: GatedOutputFormat::Float {
                    alignment: ElemAlignment::dense_rows(n_half),
                    start_bytes: 0,
                },
            },
        }
    }

    #[test]
    fn feature_stripped_device_declines_every_setting_for_what_it_lacks() {
        let full = rtx_pro_6000_decoding();
        let lacking = devices::lacking_every_feature(full.clone());
        let problem = paired_nvfp4_problem(&full, 8, 256, 2048, false);
        let settings = CubeShuffleGatedProductRoutine::settings(&full);
        assert!(!settings.is_empty());
        assert!(CubeShuffleGatedProductRoutine::settings(&lacking).is_empty());
        for setting in &settings {
            let decline = CubeShuffleGatedProductRoutine::prepare(&lacking, &problem, setting)
                .expect_err("feature-stripped device must decline");
            assert!(
                matches!(decline, Decline::DeviceLacks { .. }),
                "{setting}: {decline:?}"
            );
        }
    }

    #[test]
    fn small_m_prepares_on_rtx_pro_6000_and_strix_halo_and_m64_declines() {
        use cubek_microkernel::matmul::plane::{
            PlaneFragmentMatmulMicrokernel, PlaneShuffleMatmulMicrokernel,
        };

        for (name, hw, max_m) in [
            (
                "RTX PRO 6000",
                rtx_pro_6000_decoding(),
                PlaneFragmentMatmulMicrokernel::MAX_PACKED_ROW_COUNT,
            ),
            (
                "Strix Halo",
                devices::strix_halo(),
                PlaneShuffleMatmulMicrokernel::MAX_ROWS,
            ),
        ] {
            let settings = CubeShuffleGatedProductRoutine::settings(&hw);
            assert!(!settings.is_empty(), "{name} should list shuffle settings");
            for m in 1..=max_m {
                let problem = paired_nvfp4_problem(&hw, m, 256, 2048, false);
                let prepared = settings
                    .iter()
                    .filter(|s| CubeShuffleGatedProductRoutine::prepare(&hw, &problem, s).is_ok())
                    .count();
                assert!(prepared > 0, "{name} should prepare at M={m}");
            }
            let too_many = paired_nvfp4_problem(&hw, 64, 256, 2048, false);
            for setting in &settings {
                let decline = CubeShuffleGatedProductRoutine::prepare(&hw, &too_many, setting)
                    .expect_err("M=64 exceeds shuffle row limit");
                assert!(
                    !decline.is_broken(),
                    "{name} {setting} at M=64: {decline:?}"
                );
            }
        }
    }

    #[test]
    fn float_rhs_declines_as_unserved() {
        let hw = rtx_pro_6000_decoding();
        let problem = GatedProductProblem {
            product: MatmulRoutineProblem::dense(8, 512, 2048, F16).in_roles(ColumnRoles::Pairs),
            epilogue: GatedEpilogue {
                activation: GateActivation::Silu,
                amax: false,
                output: GatedOutputFormat::Float {
                    alignment: ElemAlignment::dense_rows(256),
                    start_bytes: 0,
                },
            },
        };
        for setting in CubeShuffleGatedProductRoutine::settings(&hw) {
            let decline = CubeShuffleGatedProductRoutine::prepare(&hw, &problem, &setting)
                .expect_err("float rhs should decline");
            assert_eq!(decline, CubeShuffleRegionMatmulRoutine::PACKED_RHS_ONLY);
        }
    }

    #[test]
    fn swiglu_amax_reserves_shared_memory_and_declines_without_features_or_budget() {
        let hw = rtx_pro_6000_decoding();
        let plain = paired_nvfp4_problem(&hw, 8, 256, 2048, false);
        let amax = paired_nvfp4_problem(&hw, 8, 256, 2048, true);
        let (setting, plain_grid) = CubeShuffleGatedProductRoutine::settings(&hw)
            .into_iter()
            .find_map(|s| {
                CubeShuffleGatedProductRoutine::prepare(&hw, &plain, &s)
                    .ok()
                    .map(|(_, g)| (s, g))
            })
            .expect("RTX PRO 6000 prepares plain shuffle gated product");
        let (bp, amax_grid) = CubeShuffleGatedProductRoutine::prepare(&hw, &amax, &setting)
            .expect("RTX PRO 6000 prepares SwigluAmax shuffle gated product");
        assert_eq!(bp.mode, GatedSink::SwigluAmax);
        assert_eq!(
            amax_grid.shared_memory,
            plain_grid.shared_memory + CubeRegionSwigluMicrokernel::AMAX_SHARED_BYTES
        );

        let mut tight = hw.clone();
        std::sync::Arc::make_mut(&mut tight.properties)
            .hardware
            .max_shared_memory_size = plain_grid.shared_memory;
        assert!(matches!(
            CubeShuffleGatedProductRoutine::prepare(&tight, &amax, &setting),
            Err(Decline::SharedMemoryPastDevice { .. })
        ));

        let mut no_plane_ops = hw.clone();
        std::sync::Arc::make_mut(&mut no_plane_ops.properties)
            .features
            .plane
            .remove(Plane::Ops);
        assert_eq!(
            CubeShuffleGatedProductRoutine::prepare(&no_plane_ops, &amax, &setting).err(),
            Some(Decline::PlanesUnavailable)
        );

        let mut no_atomics = hw.clone();
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        std::sync::Arc::make_mut(&mut no_atomics.properties)
            .features
            .types
            .atomic
            .remove(&u32_atomic);
        assert_eq!(
            CubeShuffleGatedProductRoutine::prepare(&no_atomics, &amax, &setting).err(),
            Some(GatedSinkMicrokernel::AMAX_ATOMIC_UNSUPPORTED)
        );
    }

    #[test]
    fn estimate_replaces_writes_without_double_scaling_reads_or_operations() {
        let hw = rtx_pro_6000_decoding();
        let problem = paired_nvfp4_problem(&hw, 8, 256, 2048, false);
        let (blueprint, grid) = CubeShuffleGatedProductRoutine::settings(&hw)
            .into_iter()
            .find_map(|s| CubeShuffleGatedProductRoutine::prepare(&hw, &problem, &s).ok())
            .expect("RTX PRO 6000 prepares shuffle gated product");

        let mut gated = KernelEstimate::from(&grid);
        CubeShuffleGatedProductRoutine::estimate(&problem, &blueprint, &grid, &mut gated);
        let gated_staging = gated.staging.expect("gated estimate populates staging");

        let region_problem = CubeShuffleRegionProblem {
            product: problem.product.clone(),
            spec: GatedSinkMicrokernel::region_spec(&problem),
        };
        let mut region = KernelEstimate::from(&grid);
        CubeShuffleRegionMatmulRoutine::estimate(
            &region_problem,
            &blueprint.product,
            &grid,
            &mut region,
        );
        let region_staging = region.staging.expect("region estimate populates staging");

        assert_eq!(gated_staging.operations, region_staging.operations);
        assert_eq!(gated_staging.reads, region_staging.reads);
        assert_eq!(
            gated_staging.writes[0].operand_bytes,
            Some((8 * 256 * F16.size()) as u64)
        );
    }

    /// `CubeShuffleGatedProductRoutine::prepare` declines `fragments_through_stage` settings when
    /// the packed weight's block scales are not `ue4m3` or `ue8m0` (such as `ScaleDtype::F16`) or
    /// when a fragment depth splits a scale block, while cleanly preparing paired NVFP4 shapes on
    /// RTX PRO 6000.
    #[test]
    fn paired_nvfp4_and_invalid_scale_shuffle_gated_settings_prepare_or_decline_cleanly() {
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
        use cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernelSettings;
        use cubek_microkernel::matmul::plane::PlaneFragmentRowsAlong;

        let hw = devices::rtx_pro_6000();
        let valid = paired_nvfp4_problem(&hw, 8, 32768, 5120, false);
        let mut prepared = 0usize;
        for setting in CubeShuffleGatedProductRoutine::settings(&hw) {
            match CubeShuffleGatedProductRoutine::prepare(&hw, &valid, &setting) {
                Ok(_) => prepared += 1,
                Err(decline) => assert!(!decline.is_broken(), "{setting}: {decline:?}"),
            }
        }
        assert!(prepared > 0);

        let f16_scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([BlockScale::per_block([16, 1], ScaleDtype::F16)])
            .with_store(QuantStore::PackedU32(1));
        let f16_packing = Packing {
            operand: Operand::of_scheme(&f16_scheme, K, [K, N]).expect("E2M1 F16 blocks K"),
            scheme: f16_scheme,
        };
        let invalid = GatedProductProblem {
            product: MatmulRoutineProblem::packed(
                8,
                2 * 32768,
                5120,
                F16,
                MatmulOperands {
                    rhs: Some(f16_packing),
                    ..MatmulOperands::all(None)
                },
            )
            .in_roles(ColumnRoles::Pairs),
            epilogue: valid.epilogue,
        };
        for rows_along in [PlaneFragmentRowsAlong::M, PlaneFragmentRowsAlong::N] {
            let setting = CubeShuffleGatedProductRoutineSettings {
                product: CubeShuffleRegionMatmulRoutineSettings {
                    microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(2, 8, rows_along),
                    cubes_per_worker: None,
                },
            };
            assert!(
                matches!(
                    CubeShuffleGatedProductRoutine::prepare(&hw, &invalid, &setting),
                    Err(Decline::Unserved { .. }
                        | Decline::DeviceLacks { .. }
                        | Decline::FormatUnserved { .. }
                        | Decline::ShapeUnserved { .. }
                        | Decline::InputUnserved { .. })
                ),
                "{setting} must decline E2M1 with F16 block scales"
            );
        }
    }
}
