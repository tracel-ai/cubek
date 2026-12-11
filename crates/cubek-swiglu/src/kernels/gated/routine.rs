//! The gated product's routine ([`CubeStagedGatedProductRoutine`]).

use crate::kernels::{
    GatedProductCall, GatedProductProblem, GatedSink, GatedSwigluDestination, GatedSwigluOperand,
};
use core::fmt::{Display, Formatter};
use cubecl::features::{AtomicUsage, Plane};
use cubecl::ir::{ElemType, Type, UIntKind};
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_matmul::kernels::{
    CubeStagedRegionMatmulRoutine, CubeStagedRegionMatmulRoutineSettings, CubeStagedRegionProblem,
    MatmulPartitioning, MatmulRegion, MatmulRegionPrepared, MatmulRegionSpec, MatmulRegionStrategy,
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

/// Shared memory reserved for the 1-word cube-local `Atomic<u32>` reduction plus alignment.
const AMAX_SHARED_BYTES: usize = 16;

/// Declined when `GatedSink::SwigluAmax` is requested on a device without shared/global `Atomic<u32>` max.
const GATED_AMAX_ATOMIC_UNSUPPORTED: Decline = Decline::Unserved {
    why: "fused SwiGLU amax requires shared and global u32 atomic max",
};

/// `silu(lhs · gate) ⊙ (lhs · up)` in one launch: the TMA-stored staged matmul over a weight in
/// pairs, each cube's box, every role of its columns, drained whole into shared memory and gated
/// there into the half. When the call binds `amax` (`GatedSink::SwigluAmax`), each cube also
/// atomically raises `amax[0]` to the largest finite magnitude written to `half`.
///
/// # Assumptions
///
/// - The call's weight is laid in pairs (its tile order's roles are
///   [`Pairs`](cubek_std::layout::ColumnRoles::Pairs)), and the half is `[rows, n / 2]` of the
///   product's element.
/// - When `call.amax` is `Some`, it holds at least one 4-byte aligned `f32`/`u32` word initialized
///   to the bit-pattern of a non-negative `f32` (typically `0`) and is disjoint from `half`.
///
/// # Guarantees
///
/// It writes what the plain product into a buffer, then SwiGLU over that buffer, writes: each
/// factor rounded to the product's element as the drain rounds it into the box, then gated in
/// `f32`. When `call.amax` is `Some`, `amax[0]` is atomically raised to at least the largest finite
/// magnitude written inside `half`. It allocates nothing, and the gate|up product never reaches
/// global memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedGatedProductRoutine;

/// The knobs of the region-handoff matmul it runs: the gating has none, its units being the
/// cube's and its width the half's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedGatedProductRoutineSettings {
    pub product: CubeStagedRegionMatmulRoutineSettings,
}

/// Every decision of one launch: the prepared region matmul, the gating microkernel, and whether
/// the sink records `amax`.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeStagedGatedProductRoutineBlueprint {
    pub product: MatmulRegionPrepared,
    pub sink: CubeRegionSwigluMicrokernel,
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
    /// - When `call.amax` is `Some`, `amax[0]` is initialized to a non-negative `f32` bit-pattern
    ///   and disjoint from `half`.
    ///
    /// # Guarantees
    ///
    /// It launches once and allocates nothing. When `call.amax` is `Some`, `amax[0]` is atomically
    /// raised to the largest finite magnitude written into `half`.
    ///
    /// # Errors
    ///
    /// A [`Broken`](Decline::Broken) decline before anything launches where the call does not
    /// state the problem the blueprint was prepared on: sink mismatch (`call.sink() != blueprint.mode`),
    /// invalid `amax` ([`GATED_AMAX_MISSTATED`](crate::kernels::GATED_AMAX_MISSTATED)), weight not
    /// laid in pairs, half not the product's rows by one role's columns
    /// ([`GATED_HALF_MISSHAPEN`](cubek_matmul::kernels::GATED_HALF_MISSHAPEN)); where the
    /// blueprint was not prepared for the call's roles; and where a descriptor finds false what
    /// the preparation claimed.
    pub fn launch(
        &self,
        call: &GatedProductCall,
        blueprint: CubeStagedGatedProductRoutineBlueprint,
        _grid: Grid,
    ) -> Result<(), Decline> {
        if call.sink() != blueprint.mode {
            return Result::broken(GATED_CALL_PREPARED);
        }
        let tensors = call.tensors().or_broken(GATED_CALL_PREPARED)?;
        let microkernel = blueprint.sink;
        let box_rows = blueprint.product.cube_box_row_count();
        let box_cols = blueprint.product.cube_box_col_count();
        let half_rows = call.half.shape()[0] as u32;
        let half_cols = call.half.shape()[1] as u32;
        let amax = call.amax.as_ref().map(|handle| {
            // SAFETY: `call.tensors()` ran `validate_amax()`, verifying `handle` is 4-byte
            // aligned and holds at least one 32-bit word (`f32`/`u32`).
            unsafe { cubecl::prelude::BufferArg::from_raw_parts(handle.handle.clone(), 1) }
        });
        blueprint
            .product
            .dispatch::<GatedSwigluDestination>(&tensors, |region| GatedSwigluOperand {
                half: region.half,
                amax,
                half_rows,
                half_cols,
                product: region.product,
                microkernel,
                box_rows,
                box_cols,
            })
    }
}

impl CubeStagedGatedProductRoutine {
    /// Region specification passed into [`MatmulRegion::prepare`] so output alignment and any
    /// extra shared memory for `amax` are validated during preparation with zero post-prepare
    /// mutation.
    fn region_spec(problem: &GatedProductProblem) -> MatmulRegionSpec {
        MatmulRegionSpec {
            output_alignment: problem.half_alignment,
            output_start_bytes: problem.half_start_bytes,
            extra_shared_memory_bytes: match problem.sink {
                GatedSink::Swiglu => 0,
                GatedSink::SwigluAmax => AMAX_SHARED_BYTES,
            },
        }
    }

    /// Checks hardware support required by `GatedSink::SwigluAmax`.
    fn check_amax_support(hw: &Hardware, sink: GatedSink) -> Result<(), Decline> {
        if sink != GatedSink::SwigluAmax {
            return Ok(());
        }
        Self::check_amax_plane_ops(hw)?;
        Self::check_amax_atomics(hw)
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
}

impl Routine for CubeStagedGatedProductRoutine {
    type Problem = GatedProductProblem;
    type Microkernel = CubeStagedMicrokernel;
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
        microkernel: &CubeStagedMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        <CubeStagedRegionMatmulRoutine as Routine>::vectorize(
            microkernel,
            partitioning,
            vectorization,
        );
    }

    /// Prepares the region-handoff matmul with the half's alignment and any `amax` shared-memory
    /// reservation validated upfront inside [`MatmulRegion::prepare`].
    fn prepare(
        hw: &Hardware,
        problem: &GatedProductProblem,
        settings: &CubeStagedGatedProductRoutineSettings,
    ) -> Result<(CubeStagedGatedProductRoutineBlueprint, Grid), Decline> {
        Self::check_amax_support(hw, problem.sink)?;
        let region = MatmulRegion::new(MatmulRegionStrategy::Specific(settings.product));
        let prepared = region.prepare(hw, &problem.product, Self::region_spec(problem))?;
        let grid = prepared.grid().clone();
        let sink = CubeRegionSwigluMicrokernel::new(problem.product.elements.out);
        Ok((
            CubeStagedGatedProductRoutineBlueprint {
                product: prepared,
                sink,
                mode: problem.sink,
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
        let region_problem = CubeStagedRegionProblem {
            product: problem.product.clone(),
            spec: Self::region_spec(problem),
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

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::layout::ElemAlignment;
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
                lhs: tile,
                rhs: tile,
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                37,
                2 * 96,
                512,
                f16,
                MatmulOperands {
                    lhs: Some(packing(tile_order::nvfp4_row_scheme(), [M, K], order, M)),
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
            half_alignment: ElemAlignment::dense_rows(96),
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
            half: half_handle,
            amax: None, // Swiglu call vs SwigluAmax blueprint!
        };
        let decline = CubeStagedGatedProductRoutine
            .launch(&call, blueprint, grid)
            .expect_err("sink mismatch should decline");
        assert!(decline.is_broken(), "{decline:?}");
    }
}
