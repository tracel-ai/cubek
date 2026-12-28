//! Non-generic fused gated-product candidate ([`GatedCandidate`]) backed by `cubek-compose`'s
//! canonical cube routine and structural planner cache.

use core::fmt::{Display, Formatter};

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::BufferArg;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Bound, Buffered, Decline, StoredTileOperand};
use cubecl::tile::layout::ElemAlignment;
use cubek_compose::settings::ScopeSettings;
use cubek_compose::{
    ContractMicrokernel, KernelOperandsLaunch, LaunchOperands, MicrokernelNode,
    Nvfp4OutputLayoutKind, PartitioningArg, PreparedLaunch, PreparedSink, RawOutputsLaunch,
    RegionEpilogue, SinkOperands, VoidDestination, WorkspacePolicy,
};
use cubek_matmul::kernels::MatmulTensors;
use cubek_matmul::kernels::tensor::StoredTensor;
use cubek_microkernel::row_store::BoundScalarArgs;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::routine::{Breakable, EstimatedProblem};
use cubek_std::sink::SinkContract;

use crate::kernels::{
    BoundElement, GateActivation, GatedEpilogue, GatedOutput, GatedOutputFormat, GatedPrepared,
    GatedProductCall, GatedProductProblem, GatedProductSink, GatedQuantizedOutput,
    GatedRoutineSettings, Nvfp4LayoutSpec,
};

/// Condition message reported in [`Decline::Broken`] when a runtime call disagrees with the
/// prepared gated launch.
const CALL_PREPARED: &str =
    "the call a gated launch is handed is the one whose problem its blueprint was prepared on";

/// Composable fused gated-product candidate (`silu(lhs · gate) ⊙ (lhs · up)`) bound to target
/// [`Hardware`] and a [`GatedRoutineSettings`] schedule.
///
/// # Assumptions
///
/// - The call's weight is laid in pairs ([`ColumnRoles::Pairs`]).
/// - Under [`GatedOutput::Half`], `half` is `[rows, n / 2]` of the product's element, and when
///   `amax` is `Some`, it holds at least one 4-byte aligned `f32`/`u32` word initialized to the
///   bit-pattern of a non-negative `f32` and is disjoint from `half`.
/// - Under [`GatedOutput::Quantized`], the output buffers match `layout`, `bound` holds one finite
///   float element on the call's device, and `out_words`, `out_scales`, `out_global_scale`, and
///   `bound` are pairwise disjoint.
///
/// # Guarantees
///
/// - Preparation routes through `cubek-compose`'s zero-allocation structural planner cache.
/// - Execution launches once without materializing the gate|up product in global memory.
#[derive(Debug, Clone)]
pub struct GatedCandidate {
    hw: Hardware,
    settings: GatedRoutineSettings,
}

impl GatedCandidate {
    /// Creates a candidate for `settings` on `hw`.
    pub fn new(settings: GatedRoutineSettings, hw: &Hardware) -> Self {
        Self {
            hw: hw.clone(),
            settings,
        }
    }

    /// Lists all cube-staged gated-product candidates worth racing on `hw`.
    pub fn staged_list(hw: &Hardware) -> Vec<Self> {
        GatedRoutineSettings::staged_list(hw)
            .into_iter()
            .map(|settings| Self::new(settings, hw))
            .collect()
    }

    /// Lists all cube-shuffle gated-product candidates worth racing on `hw`.
    pub fn shuffle_list(hw: &Hardware) -> Vec<Self> {
        GatedRoutineSettings::shuffle_list(hw)
            .into_iter()
            .map(|settings| Self::new(settings, hw))
            .collect()
    }

    /// Lists all gated-product candidates (staged followed by shuffle) worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        GatedRoutineSettings::list(hw)
            .into_iter()
            .map(|settings| Self::new(settings, hw))
            .collect()
    }

    /// Returns the schedule setting represented by this candidate.
    pub fn settings(&self) -> GatedRoutineSettings {
        self.settings
    }

    /// Returns the canonical `cubek-compose` [`ScopeSettings`] for this candidate.
    pub fn scope_settings(&self) -> ScopeSettings {
        self.settings.scope_settings()
    }

    /// Purely prepares `problem` through `cubek-compose`'s cached structural planner.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when this device cannot serve `problem` at this candidate's setting.
    pub fn prepare(&self, problem: &GatedProductProblem) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable(&self.hw, problem, &self.settings.scope_settings())
    }

    /// Purely prepares `problem` through `cubek-compose`'s cached structural planner with an
    /// optional [`SinkContract`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when preparation or sink-contract validation declines on this device.
    pub fn prepare_with_contract(
        &self,
        problem: &GatedProductProblem,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable_with_contract(
            &self.hw,
            problem,
            &self.settings.scope_settings(),
            WorkspacePolicy::Absent,
            contract,
        )
    }

    /// Prepares `problem` with its analytical [`KernelEstimate`](cubek_std::microkernel::KernelEstimate)
    /// and demand populated for autotuning deduplication and priority ranking.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when this device cannot serve `problem` at this candidate's setting.
    pub fn prepared(&self, problem: &GatedProductProblem) -> Result<GatedPrepared, Decline> {
        prepare_gated_estimated(&self.hw, self.settings, problem)
    }

    /// Prepares and launches `call` through `cubek-compose`'s cached cube routine.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `call` is invalid, preparation declines, or binding fails.
    pub fn launch(&self, call: &GatedProductCall) -> Result<(), Decline> {
        let problem = call.problem()?;
        let prepared = self.prepare(&problem)?;
        self.launch_prepared(call, &prepared)
    }

    /// Launches `call` using a previously prepared [`PreparedLaunch`].
    ///
    /// # Assumptions
    ///
    /// - `prepared` comes from [`prepare`](Self::prepare) or [`prepared`](Self::prepared) on
    ///   `call`'s problem.
    ///
    /// # Guarantees
    ///
    /// - Launches once without materializing the gate|up product in global memory.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] before launching if `call` disagrees with `prepared`'s epilogue,
    /// fails tensor/handle validation, overflows `u32` indexing, or fails descriptor or operand
    /// binding.
    pub fn launch_prepared(
        &self,
        call: &GatedProductCall,
        prepared: &PreparedLaunch,
    ) -> Result<(), Decline> {
        launch_gated_prepared(call, prepared)
    }

    /// Prepares a [`GatedProductSink`] for `call` validated against `contract`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `call` is invalid, `call`'s epilogue cannot serve an external sink
    /// (for example `amax` or NVFP4), preparation declines, or `contract` is violated on this
    /// device.
    pub fn prepare_sink(
        &self,
        call: &GatedProductCall,
        contract: SinkContract,
    ) -> Result<GatedProductSink, Decline> {
        let problem = call.problem()?;
        let prepared = self.prepare_with_contract(&problem, Some(&contract))?;
        let tensors = call.served_tensors().or_broken(CALL_PREPARED)?;
        build_gated_sink(&self.hw, &tensors, &prepared, contract)
    }

    /// Prepares a [`GatedProductSink`] directly from `lhs`, `rhs`, and output element `out`
    /// without allocating an intermediate `half` buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if operand admission, preparation, or `contract` validation declines.
    pub fn prepare_sink_unbound(
        &self,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: ElemType,
        contract: SinkContract,
    ) -> Result<GatedProductSink, Decline> {
        prepare_gated_sink_unbound(&self.hw, self.settings, client, lhs, rhs, out, contract)
    }
}

impl Display for GatedCandidate {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        self.settings.fmt(f)
    }
}

fn prepare_gated_estimated(
    hw: &Hardware,
    settings: GatedRoutineSettings,
    problem: &GatedProductProblem,
) -> Result<GatedPrepared, Decline> {
    let prepared = PreparedLaunch::prepare_composable_estimated(
        hw,
        problem,
        &settings.scope_settings(),
        WorkspacePolicy::Absent,
        None,
    )?;
    let mut estimate = prepared
        .estimate()
        .cloned()
        .expect("prepare_composable_estimated populates estimate");
    estimate.demand = Some(problem.demand());
    Ok(GatedPrepared::new(prepared, estimate))
}

fn prepare_gated_sink_unbound(
    hw: &Hardware,
    settings: GatedRoutineSettings,
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
    out: ElemType,
    contract: SinkContract,
) -> Result<GatedProductSink, Decline> {
    let tensors = MatmulTensors::for_region_unbound(client, lhs, rhs, ColumnRoles::Pairs, out)?;
    let product = tensors.problem();
    let problem = GatedProductProblem {
        epilogue: GatedEpilogue {
            activation: GateActivation::Silu,
            amax: false,
            output: GatedOutputFormat::Float {
                alignment: ElemAlignment::dense_rows(product.n),
                start_bytes: 0,
            },
        },
        product,
    };
    let prepared = PreparedLaunch::prepare_composable_with_contract(
        hw,
        &problem,
        &settings.scope_settings(),
        WorkspacePolicy::Absent,
        Some(&contract),
    )?;
    build_gated_sink(hw, &tensors, &prepared, contract)
}

fn build_gated_sink(
    hw: &Hardware,
    tensors: &MatmulTensors<cubek_matmul::kernels::MatmulRegionOutput>,
    prepared: &PreparedLaunch,
    contract: SinkContract,
) -> Result<GatedProductSink, Decline> {
    let [rows, cols] = tensors.out().shape;
    let (half_rows, half_cols) = checked_half_dims(rows, cols, tensors.out().roles.count())?;
    let Some(meta) = prepared.contract_meta() else {
        return Result::broken(CALL_PREPARED);
    };
    let (launcher, lhs, rhs, unbound) = tensors.bind_region_sink_prepared(prepared)?;
    let operands = SinkOperands {
        client: tensors.client().clone(),
        partitioning: launcher.partitioning_arg(),
        operands: KernelOperandsLaunch::two_inputs_with_two_u32_scalars(
            lhs, rhs, half_rows, half_cols, None,
        ),
        unbound,
        hypercube: None,
        elements: meta.kernel_elements,
    };
    let sink = PreparedSink::from_prepared(hw, prepared, contract, operands)?;
    Ok(GatedProductSink::new(sink))
}

struct GatedLaunchContext {
    partitioning: PartitioningArg,
    lhs: TileTensorLaunch,
    rhs: TileTensorLaunch,
    half: Option<Bound>,
    half_rows: u32,
    half_cols: u32,
    elements: [ElemType; 4],
    output_width_count: usize,
}

fn launch_gated_prepared(
    call: &GatedProductCall,
    prepared: &PreparedLaunch,
) -> Result<(), Decline> {
    call.sink().or_broken(CALL_PREPARED)?;
    check_call_matches_blueprint(call, prepared)?;
    let tensors = call.served_tensors().or_broken(CALL_PREPARED)?;
    let [rows, cols] = call.output_shape();
    let (half_rows, half_cols) = checked_half_dims(rows, cols, tensors.out().roles.count())?;
    let Some(meta) = prepared.contract_meta() else {
        return Result::broken(CALL_PREPARED);
    };
    let (launcher, lhs, rhs, half) = tensors.bind_region_prepared(prepared)?;
    let ctx = GatedLaunchContext {
        partitioning: launcher.partitioning_arg(),
        lhs,
        rhs,
        half,
        half_rows,
        half_cols,
        elements: meta.kernel_elements,
        output_width_count: prepared.width(),
    };
    match &call.output {
        GatedOutput::Half { amax: None, .. } => launch_float(&call.client, prepared, ctx),
        GatedOutput::Half {
            amax: Some(amax_handle),
            ..
        } => launch_float_amax(&call.client, prepared, ctx, amax_handle),
        GatedOutput::Quantized(quantized) => launch_nvfp4(&call.client, prepared, ctx, quantized),
    }
}

fn launch_float(
    client: &Client,
    prepared: &PreparedLaunch,
    ctx: GatedLaunchContext,
) -> Result<(), Decline> {
    let half_bound = ctx.half.expect("GatedOutput::Half binds the half tensor");
    let operands = KernelOperandsLaunch::two_inputs_with_two_u32_scalars(
        ctx.lhs,
        ctx.rhs,
        ctx.half_rows,
        ctx.half_cols,
        None,
    );
    prepared.execute::<Buffered>(
        client,
        LaunchOperands {
            partitioning: ctx.partitioning,
            operands,
            elements: ctx.elements,
            output_width_count: ctx.output_width_count,
        },
        (half_bound, Write::Replace),
        None,
    )
}

fn launch_float_amax(
    client: &Client,
    prepared: &PreparedLaunch,
    ctx: GatedLaunchContext,
    amax_handle: &TensorHandle,
) -> Result<(), Decline> {
    let half_bound = ctx.half.expect("GatedOutput::Half binds the half tensor");
    let operands = KernelOperandsLaunch::two_inputs_with_two_u32_scalars(
        ctx.lhs,
        ctx.rhs,
        ctx.half_rows,
        ctx.half_cols,
        None,
    );
    // SAFETY: `call.served_tensors()` validated `amax_handle` is 4-byte aligned and
    // holds at least one 32-bit word.
    let amax_buf = unsafe { BufferArg::from_raw_parts(amax_handle.handle.clone(), 1) };
    prepared.execute_raw::<Buffered, StoredTileOperand>(
        client,
        LaunchOperands {
            partitioning: ctx.partitioning,
            operands,
            elements: ctx.elements,
            output_width_count: ctx.output_width_count,
        },
        None,
        (half_bound, Write::Replace),
        None,
        Some(RawOutputsLaunch::atomic_u32(amax_buf)),
        None,
    )
}

fn launch_nvfp4(
    client: &Client,
    prepared: &PreparedLaunch,
    ctx: GatedLaunchContext,
    quantized: &GatedQuantizedOutput,
) -> Result<(), Decline> {
    let (stride_words, stride_scale_words) = quantized.layout.stride_words_pair();
    let bound = nvfp4_bound_arg(quantized);
    let operands = KernelOperandsLaunch::two_inputs_with_nvfp4_bound(
        ctx.lhs,
        ctx.rhs,
        bound,
        &[
            ctx.half_rows,
            ctx.half_cols,
            stride_words,
            stride_scale_words,
        ],
        None,
    );
    let raw_outputs = nvfp4_raw_outputs(quantized);
    prepared.execute_raw::<VoidDestination, StoredTileOperand>(
        client,
        LaunchOperands {
            partitioning: ctx.partitioning,
            operands,
            elements: ctx.elements,
            output_width_count: ctx.output_width_count,
        },
        None,
        (),
        None,
        Some(raw_outputs),
        None,
    )
}

fn check_call_matches_blueprint(
    call: &GatedProductCall,
    prepared: &PreparedLaunch,
) -> Result<(), Decline> {
    let Some(MicrokernelNode::Contract(ContractMicrokernel::CubeRegionContract(node))) =
        prepared.blueprint().node_at(0)
    else {
        return Result::broken(CALL_PREPARED);
    };
    let matches = match (&call.output, &node.epilogue) {
        (
            GatedOutput::Half { amax: None, .. },
            RegionEpilogue::Float {
                with_amax: false, ..
            },
        )
        | (
            GatedOutput::Half { amax: Some(_), .. },
            RegionEpilogue::Float {
                with_amax: true, ..
            },
        ) => true,
        (
            GatedOutput::Quantized(quantized),
            RegionEpilogue::Nvfp4 {
                layout: Nvfp4OutputLayoutKind::Rows,
                ..
            },
        ) => matches!(quantized.layout, Nvfp4LayoutSpec::Rows { .. }),
        (
            GatedOutput::Quantized(quantized),
            RegionEpilogue::Nvfp4 {
                layout:
                    Nvfp4OutputLayoutKind::TileOrder {
                        tile_k_count,
                        tile_row_count,
                    },
                ..
            },
        ) => matches!(
            quantized.layout,
            Nvfp4LayoutSpec::TileOrder {
                tile_k,
                tile_rows,
                ..
            } if tile_k == *tile_k_count && tile_rows == *tile_row_count
        ),
        _ => false,
    };
    match matches {
        true => Ok(()),
        false => Result::broken(CALL_PREPARED),
    }
}

fn checked_half_dims(rows: usize, cols: usize, roles: usize) -> Result<(u32, u32), Decline> {
    let fits = rows
        .checked_mul(roles)
        .and_then(|v| v.checked_mul(cols))
        .and_then(|v| u32::try_from(v).ok())
        .is_some();
    match (u32::try_from(rows), u32::try_from(cols), fits) {
        (Ok(half_rows), Ok(half_cols), true) => Ok((half_rows, half_cols)),
        _ => Result::broken(CALL_PREPARED),
    }
}

fn nvfp4_bound_arg(quantized: &GatedQuantizedOutput) -> BoundScalarArgs {
    // SAFETY: `GatedProductCall::served_tensors()` ran `validate_handles()`, verifying alignment
    // and usable byte capacity of `quantized.bound` for one element of `quantized.bound_elem`.
    let arg = unsafe { BufferArg::from_raw_parts(quantized.bound.clone(), 1) };
    match quantized.bound_elem {
        BoundElement::F32 => BoundScalarArgs::F32(arg),
        BoundElement::F16 => BoundScalarArgs::F16(arg),
        BoundElement::Bf16 => BoundScalarArgs::Bf16(arg),
    }
}

fn nvfp4_raw_outputs(quantized: &GatedQuantizedOutput) -> RawOutputsLaunch {
    // SAFETY: `GatedProductCall::served_tensors()` ran `validate_handles()`, verifying alignment
    // and usable byte capacity for `out_words`, `out_scales`, and `out_global_scale`.
    let (out_words, out_scales, out_global_scale) = unsafe {
        (
            BufferArg::from_raw_parts(quantized.out_words.clone(), quantized.out_words_len),
            BufferArg::from_raw_parts(quantized.out_scales.clone(), quantized.out_scales_len),
            BufferArg::from_raw_parts(quantized.out_global_scale.clone(), 1),
        )
    };
    RawOutputsLaunch::nvfp4_buffers(out_words, out_scales, out_global_scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        GATED_AMAX_ATOMIC_UNSUPPORTED, GATED_NVFP4_LAYOUT_UNSERVED,
        GATED_NVFP4_NEEDS_E2M1_CONVERSION, GATED_NVFP4_NEEDS_E4M3_CONVERSION,
        GATED_NVFP4_OUT_ELEMENT_UNSERVED, GATED_NVFP4_PLANE_WIDTH_UNALIGNED,
        GATED_PRODUCT_PAST_32_BITS, GATED_QUANTIZED_AMAX_UNSERVED, GATED_SCHEME_UNSERVED,
        GatedQuantizedLayout, GatedSink,
    };
    use cubecl::features::{AtomicUsage, MmaConfig, Plane, TypeUsage};
    use cubecl::ir::{FloatKind, IntKind, Type, UIntKind};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubecl::tile::Dimension;
    use cubecl::tile::launch::CopyEngine;
    use cubek_compose::CUBE_SHUFFLE_REGION_PACKED_RHS_ONLY;
    use cubek_matmul::kernels::MatmulRoutineProblem;
    use cubek_microkernel::map::cube::CubeRegionMapMicrokernel;
    use cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernelSettings;
    use cubek_microkernel::matmul::plane::{
        PlaneFragmentMatmulMicrokernel, PlaneFragmentRowsAlong, PlaneShuffleMatmulMicrokernel,
    };
    use cubek_microkernel::matmul::{MatmulOperands, MatmulStoredTile};
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
    use cubek_std::matmul_dimensions::{K, M, N};
    use cubek_std::microkernel::GlobalStream;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    #[derive(Clone, Copy)]
    enum LhsInput {
        Float,
        PackedRows,
        PackedTiled,
    }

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
        let lhs = match packed_lhs {
            true => LhsInput::PackedTiled,
            false => LhsInput::Float,
        };
        gated_problem_shaped(hw, rows, n_half, 512, F16, sink, lhs)
    }

    fn gated_problem_shaped(
        hw: &Hardware,
        rows: usize,
        n_half: usize,
        k: usize,
        element: ElemType,
        sink: GatedSink,
        lhs: LhsInput,
    ) -> GatedProductProblem {
        let order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
            .expect("NVFP4 lays a 128 x 8 tile");
        let tiled_packing =
            |scheme: QuantScheme, dimensions: [Dimension; 2], order: TileOrder, across| Packing {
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
        let (lhs_packing, lhs_tile) = match lhs {
            LhsInput::Float => (None, None),
            LhsInput::PackedRows => (
                Some(Packing {
                    operand: Operand::of_scheme(&tile_order::nvfp4_row_scheme(), K, [M, K])
                        .expect("NVFP4 blocks K"),
                    scheme: tile_order::nvfp4_row_scheme(),
                }),
                None,
            ),
            LhsInput::PackedTiled => (
                Some(tiled_packing(
                    tile_order::nvfp4_row_scheme(),
                    [M, K],
                    order,
                    M,
                )),
                tile,
            ),
        };
        let product = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: lhs_tile,
                rhs: tile,
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                rows,
                2 * n_half,
                k,
                element,
                MatmulOperands {
                    lhs: lhs_packing,
                    rhs: Some(tiled_packing(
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

    fn another_scheme() -> GatedEpilogue {
        GatedEpilogue {
            output: GatedOutputFormat::Quantized {
                scheme: tile_order::nvfp4_row_scheme(),
                layout: GatedQuantizedLayout::Rows,
            },
            ..epilogue_of(GatedSink::SwigluNvfp4Rows, 256)
        }
    }

    fn quantized_amax() -> GatedEpilogue {
        GatedEpilogue {
            amax: true,
            ..epilogue_of(GatedSink::SwigluNvfp4Rows, 256)
        }
    }

    #[test]
    fn a_device_without_a_tma_engine_is_unsupported() {
        let problem = GatedProductProblem {
            product: MatmulRoutineProblem::dense(37, 2 * 96, 256, F16).in_roles(ColumnRoles::Pairs),
            epilogue: epilogue_of(GatedSink::Swiglu, 96),
        };
        let hw = devices::strix_halo();
        let settings = GatedRoutineSettings::staged_list(&devices::rtx_pro_6000());
        assert!(!settings.is_empty());
        for setting in settings {
            let decline = GatedCandidate::new(setting, &hw)
                .prepare(&problem)
                .expect_err("a device without a TMA engine should decline");
            assert!(!decline.is_broken(), "{setting}: {decline:?}");
        }
    }

    #[test]
    fn rdna4_lists_and_prepares_paired_packed_gated_product() {
        let hw = devices::rdna4();
        let candidates = GatedCandidate::staged_list(&hw);
        assert!(!candidates.is_empty(), "RDNA4 should list gated settings");

        let problem = gated_problem_with_lhs(&hw, 256, 128, GatedSink::Swiglu, false);
        let mut prepared = 0usize;
        for candidate in &candidates {
            match candidate.prepare(&problem) {
                Ok(launch) => {
                    assert_eq!(
                        launch
                            .contract_meta()
                            .expect("staged contraction has contract meta")
                            .fill_engine,
                        CopyEngine::Units
                    );
                    prepared += 1;
                }
                Err(decline) if !decline.is_broken() => {}
                Err(decline) => panic!("{candidate} is broken on RDNA4: {decline:?}"),
            }
        }
        assert!(
            prepared > 0,
            "at least one non-TMA setting should prepare F16 x NVFP4 on RDNA4"
        );
    }

    #[test]
    fn fused_amax_declines_without_plane_ops() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem(&hw, GatedSink::SwigluAmax);
        let settings = GatedRoutineSettings::staged_list(&hw);
        assert!(!settings.is_empty());
        std::sync::Arc::make_mut(&mut hw.properties)
            .features
            .plane
            .remove(Plane::Ops);
        for setting in settings {
            let decline = GatedCandidate::new(setting, &hw)
                .prepare(&problem)
                .expect_err("a device without plane ops should decline SwigluAmax");
            assert_eq!(decline, Decline::PlanesUnavailable, "{setting}");
        }
    }

    #[test]
    fn fused_amax_declines_without_global_u32_atomic_max() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem(&hw, GatedSink::SwigluAmax);
        let settings = GatedRoutineSettings::staged_list(&hw);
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
        for setting in settings {
            let decline = GatedCandidate::new(setting, &hw)
                .prepare(&problem)
                .expect_err("missing global u32 atomic max should decline SwigluAmax");
            assert_eq!(decline, GATED_AMAX_ATOMIC_UNSUPPORTED, "{setting}");
        }
    }

    #[test]
    fn fused_amax_declines_without_shared_u32_atomic_max() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem(&hw, GatedSink::SwigluAmax);
        let settings = GatedRoutineSettings::staged_list(&hw);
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
        for setting in settings {
            let decline = GatedCandidate::new(setting, &hw)
                .prepare(&problem)
                .expect_err("missing shared u32 atomic max should decline SwigluAmax");
            assert_eq!(decline, GATED_AMAX_ATOMIC_UNSUPPORTED, "{setting}");
        }
    }

    #[test]
    fn fused_amax_reserves_shared_memory_and_declines_past_budget() {
        let hw = rtx_pro_6000_for_amax();
        let plain_problem = gated_problem(&hw, GatedSink::Swiglu);
        let amax_problem = gated_problem(&hw, GatedSink::SwigluAmax);
        let (setting, plain_launch) = GatedCandidate::staged_list(&hw)
            .into_iter()
            .find_map(|c| c.prepare(&plain_problem).ok().map(|p| (c.settings(), p)))
            .expect("RTX PRO 6000 admits at least one gated setting");

        let amax_launch = GatedCandidate::new(setting, &hw)
            .prepare(&amax_problem)
            .expect("SwigluAmax should prepare on RTX PRO 6000");
        assert_eq!(
            amax_launch.grid().shared_memory,
            plain_launch.grid().shared_memory + CubeRegionMapMicrokernel::AMAX_SHARED_BYTES
        );

        let mut tight_hw = hw.clone();
        std::sync::Arc::make_mut(&mut tight_hw.properties)
            .hardware
            .max_shared_memory_size = plain_launch.grid().shared_memory;
        let decline = GatedCandidate::new(setting, &tight_hw)
            .prepare(&amax_problem)
            .expect_err("budget equal to plain shared_memory should decline SwigluAmax");
        assert!(
            matches!(decline, Decline::SharedMemoryPastDevice { .. }),
            "{decline:?}"
        );
    }

    #[test]
    fn fused_nvfp4_admits_64_aligned_box_n_settings() {
        let hw = rtx_pro_6000_for_amax();
        let aligned = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let mut admitted = 0usize;
        for candidate in GatedCandidate::staged_list(&hw) {
            match candidate.prepared(&aligned) {
                Ok(prepared) => {
                    assert!(
                        prepared.cube_box_col_count().is_multiple_of(64),
                        "accepted setting must have box_n_role % 64 == 0"
                    );
                    admitted += 1;
                }
                Err(decline) => assert!(!decline.is_broken(), "{candidate}: {decline:?}"),
            }
        }
        assert!(
            admitted > 0,
            "RTX PRO 6000 should admit at least one NVFP4 gated setting"
        );
    }

    #[test]
    fn fused_nvfp4_declines_unaligned_n_half() {
        let hw = rtx_pro_6000_for_amax();
        let unaligned = gated_problem_with_cols(&hw, 64, 96, GatedSink::SwigluNvfp4Rows);
        for candidate in GatedCandidate::staged_list(&hw) {
            let err = candidate
                .prepare(&unaligned)
                .expect_err("n_half=96 is not divisible by 64");
            assert_eq!(err, GATED_NVFP4_LAYOUT_UNSERVED);
        }
    }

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
        for candidate in GatedCandidate::staged_list(&hw) {
            let err = candidate
                .prepare(&bad_rows)
                .expect_err("rows=37 is not divisible by tile_rows=16");
            assert_eq!(err, GATED_NVFP4_LAYOUT_UNSERVED);
        }
    }

    #[test]
    fn fused_nvfp4_declines_without_plane_ops() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let settings = GatedRoutineSettings::staged_list(&hw);
        assert!(!settings.is_empty());
        std::sync::Arc::make_mut(&mut hw.properties)
            .features
            .plane
            .remove(Plane::Ops);
        for setting in settings {
            let err = GatedCandidate::new(setting, &hw)
                .prepare(&problem)
                .expect_err("missing Plane::Ops should decline NVFP4 sink");
            assert_eq!(err, Decline::PlanesUnavailable, "{setting}");
        }
    }

    #[test]
    fn fused_nvfp4_declines_without_fp4_or_fp8_conversions() {
        for (missing, cause) in [
            (FloatKind::E2M1x2, GATED_NVFP4_NEEDS_E2M1_CONVERSION),
            (FloatKind::E4M3, GATED_NVFP4_NEEDS_E4M3_CONVERSION),
        ] {
            let mut hw = rtx_pro_6000_for_amax();
            let problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
            let settings = GatedRoutineSettings::staged_list(&hw);
            assert!(!settings.is_empty());
            std::sync::Arc::make_mut(&mut hw.properties)
                .features
                .types
                .elem
                .remove(&ElemType::Float(missing));
            for setting in settings {
                let err = GatedCandidate::new(setting, &hw)
                    .prepare(&problem)
                    .expect_err("missing conversion type should decline NVFP4 sink");
                assert_eq!(err, cause, "{missing:?} at {setting}");
            }
        }
    }

    #[test]
    fn fused_nvfp4_declines_when_plane_width_narrower_than_eight() {
        let mut hw = rtx_pro_6000_for_amax();
        let problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let settings = GatedRoutineSettings::staged_list(&hw);
        assert!(!settings.is_empty());
        let topology = devices::topology(&mut hw);
        topology.plane_size_min = 4;
        topology.plane_size_max = 4;
        let mut narrow = 0usize;
        for setting in settings {
            let err = GatedCandidate::new(setting, &hw)
                .prepare(&problem)
                .expect_err("4-lane planes cannot run 8-lane NVFP4 microkernel groups");
            assert!(!err.is_broken(), "{setting}: {err:?}");
            narrow += usize::from(err == GATED_NVFP4_PLANE_WIDTH_UNALIGNED);
        }
        assert!(
            narrow > 0,
            "a setting the product prepares declines its planes"
        );
    }

    #[test]
    fn a_product_past_32_bits_is_declined_whatever_the_epilogue() {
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
        let epilogues = sinks
            .map(|sink| epilogue_of(sink, n_half))
            .into_iter()
            .chain([another_scheme(), quantized_amax()]);
        let hw = devices::rtx_pro_6000();
        let candidates = GatedCandidate::staged_list(&hw);
        assert!(!candidates.is_empty());
        for epilogue in epilogues {
            let problem = GatedProductProblem {
                product: MatmulRoutineProblem::dense(rows, 2 * n_half, 256, F16)
                    .in_roles(ColumnRoles::Pairs),
                epilogue,
            };
            for candidate in &candidates {
                let decline = candidate
                    .prepare(&problem)
                    .expect_err("2^16 rows by 2 roles of 2^15 columns count past u32");
                assert_eq!(
                    decline, GATED_PRODUCT_PAST_32_BITS,
                    "{epilogue:?} {candidate}"
                );
            }
        }
    }

    #[test]
    fn an_epilogue_no_sink_serves_is_declined_before_the_device_is_read() {
        let mut hw = rtx_pro_6000_for_amax();
        let settings = GatedRoutineSettings::staged_list(&hw);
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
                let decline = GatedCandidate::new(*setting, &hw)
                    .prepare(&problem)
                    .expect_err("no sink serves the epilogue");
                assert_eq!(decline, cause, "{epilogue:?} {setting}");
            }
        }
    }

    #[test]
    fn the_blueprint_matches_the_epilogue_and_sink_support() {
        let hw = rtx_pro_6000_for_amax();
        let tile_order = GatedSink::SwigluNvfp4TileOrder {
            tile_k: 128,
            tile_rows: 16,
        };
        for (sink, expected_supports_sink, quantized) in [
            (GatedSink::Swiglu, true, false),
            (GatedSink::SwigluAmax, false, false),
            (GatedSink::SwigluNvfp4Rows, false, true),
            (tile_order, false, true),
        ] {
            let problem = gated_problem_with_cols(&hw, 64, 256, sink);
            let (candidate, launch) = GatedCandidate::staged_list(&hw)
                .into_iter()
                .find_map(|c| c.prepare(&problem).ok().map(|p| (c, p)))
                .expect("RTX PRO 6000 admits every sink");
            let Some(MicrokernelNode::Contract(ContractMicrokernel::CubeRegionContract(node))) =
                launch.blueprint().node_at(0)
            else {
                panic!("expected CubeRegionContract node");
            };
            let is_nvfp4 = matches!(node.epilogue, RegionEpilogue::Nvfp4 { .. });
            assert_eq!(is_nvfp4, quantized, "{sink:?}");
            assert_eq!(launch.supports_sink(), expected_supports_sink, "{sink:?}");
            let with_contract =
                candidate.prepare_with_contract(&problem, Some(&SinkContract::default()));
            assert_eq!(with_contract.is_ok(), expected_supports_sink, "{sink:?}");
        }
    }

    #[test]
    fn the_estimate_writes_a_quantized_output_as_its_scheme_stores_it() {
        let hw = rtx_pro_6000_for_amax();
        let problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let prepared = GatedCandidate::staged_list(&hw)
            .into_iter()
            .find_map(|c| c.prepared(&problem).ok())
            .expect("RTX PRO 6000 admits NVFP4 Rows");
        let columns = prepared.cube_box_col_count();
        let run_bytes = columns / 2 + columns / 16;
        let rows = prepared.cube_box_row_count() as u64;
        let staging = prepared
            .estimate()
            .staging
            .as_ref()
            .expect("the matmul stages its operands");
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
        assert!(prepared.estimate().demand.is_some());
        assert!(prepared.is_block_scaled());
    }

    #[test]
    fn fused_nvfp4_declines_a_product_not_written_in_a_float_it_gates() {
        let hw = rtx_pro_6000_for_amax();
        let mut problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        problem.product.elements.out = ElemType::Int(IntKind::I32);
        let candidates = GatedCandidate::staged_list(&hw);
        assert!(!candidates.is_empty());
        for candidate in candidates {
            let decline = candidate
                .prepare(&problem)
                .expect_err("an i32 product is not one the NVFP4 sink gates");
            assert_eq!(decline, GATED_NVFP4_OUT_ELEMENT_UNSERVED, "{candidate}");
        }
    }

    #[test]
    fn launch_declines_sink_mismatch_as_broken() {
        use cubecl::std::tensor::TensorHandle;
        use cubecl::zspace::{Shape, Strides};
        use cubek_matmul::kernels::tensor::PlainTensor;

        let hw = rtx_pro_6000_for_amax();
        let amax_problem = gated_problem(&hw, GatedSink::SwigluAmax);
        let (candidate, prepared) = GatedCandidate::staged_list(&hw)
            .into_iter()
            .find_map(|c| c.prepare(&amax_problem).ok().map(|p| (c, p)))
            .expect("RTX PRO 6000 admits SwigluAmax");

        let client = cubecl::test_device().client();
        let dummy = |shape: [usize; 2]| {
            let handle = client.empty(shape[0] * shape[1] * 2);
            TensorHandle::new(
                handle,
                Shape::from(shape),
                Strides::from([shape[1], 1]),
                F16,
            )
        };
        let call = GatedProductCall {
            hw: Hardware::from_client(&client),
            client: client.clone(),
            lhs: StoredTensor::plain(PlainTensor::from_handle(dummy([37, 256]))),
            rhs: StoredTensor::plain(PlainTensor::from_handle(dummy([256, 192]))),
            out: F16,
            output: GatedOutput::Half {
                half: dummy([37, 96]),
                amax: None,
            },
        };
        let decline = candidate
            .launch_prepared(&call, &prepared)
            .expect_err("sink mismatch should decline");
        assert!(decline.is_broken(), "{decline:?}");
    }

    #[test]
    fn launch_declines_a_call_quantized_under_another_scheme_as_broken() {
        use cubecl::std::tensor::TensorHandle;
        use cubecl::zspace::{Shape, Strides};
        use cubek_matmul::kernels::tensor::PlainTensor;

        let hw = rtx_pro_6000_for_amax();
        let rows_problem = gated_problem_with_cols(&hw, 64, 256, GatedSink::SwigluNvfp4Rows);
        let (candidate, prepared) = GatedCandidate::staged_list(&hw)
            .into_iter()
            .find_map(|c| c.prepare(&rows_problem).ok().map(|p| (c, p)))
            .expect("RTX PRO 6000 admits SwigluNvfp4Rows");

        let client = cubecl::test_device().client();
        let plain = |shape: [usize; 2]| {
            let handle = client.empty(shape[0] * shape[1] * F16.size());
            let strides = Strides::from([shape[1], 1]);
            let tensor = TensorHandle::new(handle, Shape::from(shape), strides, F16);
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
            out: F16,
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
        let decline = candidate
            .launch_prepared(&call, &prepared)
            .expect_err("a call under another scheme states no sink");
        assert_eq!(
            decline,
            Decline::Broken {
                condition: CALL_PREPARED,
                cause: Some(Box::new(GATED_SCHEME_UNSERVED)),
            }
        );
    }

    #[test]
    fn paired_nvfp4_gated_settings_prepare_or_decline_unserved_on_rtx_pro_6000() {
        let hw = devices::rtx_pro_6000();
        let bf16 = ElemType::Float(FloatKind::BF16);
        let candidates = GatedCandidate::staged_list(&hw);
        assert!(!candidates.is_empty());

        for (lhs, rows) in [
            (LhsInput::Float, 8usize),
            (LhsInput::Float, 32),
            (LhsInput::PackedRows, 64),
        ] {
            let problem =
                gated_problem_shaped(&hw, rows, 32768, 5120, bf16, GatedSink::Swiglu, lhs);
            let mut prepared = 0usize;
            for candidate in &candidates {
                match candidate.prepare(&problem) {
                    Ok(_) => prepared += 1,
                    Err(decline) => {
                        assert!(!decline.is_broken(), "rows={rows} {candidate}: {decline:?}")
                    }
                }
            }
            assert!(
                prepared > 0,
                "rows={rows}: at least one staged gated setting must prepare"
            );
        }
    }

    fn paired_nvfp4_shuffle_problem(
        hw: &Hardware,
        rows: usize,
        n_half: usize,
        k: usize,
        amax: bool,
    ) -> GatedProductProblem {
        let sink = match amax {
            false => GatedSink::Swiglu,
            true => GatedSink::SwigluAmax,
        };
        gated_problem_shaped(hw, rows, n_half, k, F16, sink, LhsInput::Float)
    }

    #[test]
    fn shuffle_feature_stripped_device_declines_every_setting_as_unserved() {
        let full = rtx_pro_6000_decoding();
        let lacking = devices::lacking_every_feature(full.clone());
        let problem = paired_nvfp4_shuffle_problem(&full, 8, 256, 2048, false);
        let settings = GatedRoutineSettings::shuffle_list(&full);
        assert!(!settings.is_empty());
        assert!(GatedRoutineSettings::shuffle_list(&lacking).is_empty());
        for setting in &settings {
            let decline = GatedCandidate::new(*setting, &lacking)
                .prepare(&problem)
                .expect_err("feature-stripped device must decline");
            assert!(
                matches!(decline, Decline::Unserved { .. }),
                "{setting}: {decline:?}"
            );
        }
    }

    #[test]
    fn shuffle_small_m_prepares_on_rtx_pro_6000_and_strix_halo_and_m64_declines() {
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
            let candidates = GatedCandidate::shuffle_list(&hw);
            assert!(
                !candidates.is_empty(),
                "{name} should list shuffle settings"
            );
            for m in 1..=max_m {
                let problem = paired_nvfp4_shuffle_problem(&hw, m, 256, 2048, false);
                let mut prepared = 0usize;
                for candidate in &candidates {
                    match candidate.prepare(&problem) {
                        Ok(_) => prepared += 1,
                        Err(decline) => {
                            assert!(
                                !decline.is_broken(),
                                "{name} {candidate} at M={m}: {decline:?}"
                            )
                        }
                    }
                }
                assert!(prepared > 0, "{name} should prepare at M={m}");
            }
            let too_many = paired_nvfp4_shuffle_problem(&hw, 64, 256, 2048, false);
            for candidate in &candidates {
                let decline = candidate
                    .prepare(&too_many)
                    .expect_err("M=64 exceeds shuffle row limit");
                assert!(
                    !decline.is_broken(),
                    "{name} {candidate} at M=64: {decline:?}"
                );
            }
        }
    }

    #[test]
    fn shuffle_float_rhs_declines_as_unserved() {
        let hw = rtx_pro_6000_decoding();
        let problem = GatedProductProblem {
            product: MatmulRoutineProblem::dense(8, 512, 2048, F16).in_roles(ColumnRoles::Pairs),
            epilogue: epilogue_of(GatedSink::Swiglu, 256),
        };
        for candidate in GatedCandidate::shuffle_list(&hw) {
            let decline = candidate
                .prepare(&problem)
                .expect_err("float rhs should decline");
            assert_eq!(decline, CUBE_SHUFFLE_REGION_PACKED_RHS_ONLY);
        }
    }

    #[test]
    fn shuffle_swiglu_amax_reserves_shared_memory_and_declines_without_features_or_budget() {
        let hw = rtx_pro_6000_decoding();
        let plain = paired_nvfp4_shuffle_problem(&hw, 8, 256, 2048, false);
        let amax = paired_nvfp4_shuffle_problem(&hw, 8, 256, 2048, true);
        let (setting, plain_launch) = GatedCandidate::shuffle_list(&hw)
            .into_iter()
            .find_map(|c| c.prepare(&plain).ok().map(|p| (c.settings(), p)))
            .expect("RTX PRO 6000 prepares plain shuffle gated product");
        let amax_launch = GatedCandidate::new(setting, &hw)
            .prepare(&amax)
            .expect("RTX PRO 6000 prepares SwigluAmax shuffle gated product");
        assert_eq!(
            amax_launch.grid().shared_memory,
            plain_launch.grid().shared_memory + CubeRegionMapMicrokernel::AMAX_SHARED_BYTES
        );

        let mut tight = hw.clone();
        std::sync::Arc::make_mut(&mut tight.properties)
            .hardware
            .max_shared_memory_size = plain_launch.grid().shared_memory;
        assert!(matches!(
            GatedCandidate::new(setting, &tight).prepare(&amax),
            Err(Decline::SharedMemoryPastDevice { .. })
        ));

        let mut no_plane_ops = hw.clone();
        std::sync::Arc::make_mut(&mut no_plane_ops.properties)
            .features
            .plane
            .remove(Plane::Ops);
        assert_eq!(
            GatedCandidate::new(setting, &no_plane_ops)
                .prepare(&amax)
                .err(),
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
            GatedCandidate::new(setting, &no_atomics)
                .prepare(&amax)
                .err(),
            Some(GATED_AMAX_ATOMIC_UNSUPPORTED)
        );
    }

    #[test]
    fn shuffle_estimate_populates_gated_write_bytes() {
        let hw = rtx_pro_6000_decoding();
        let problem = paired_nvfp4_shuffle_problem(&hw, 8, 256, 2048, false);
        let prepared = GatedCandidate::shuffle_list(&hw)
            .into_iter()
            .find_map(|c| c.prepared(&problem).ok())
            .expect("RTX PRO 6000 prepares shuffle gated product");
        let staging = prepared
            .estimate()
            .staging
            .as_ref()
            .expect("gated estimate populates staging");
        assert_eq!(
            staging.writes[0].operand_bytes,
            Some((8 * 256 * F16.size()) as u64)
        );
        assert!(!prepared.is_block_scaled());
    }

    #[test]
    fn shuffle_fragments_decline_e2m1_with_f16_block_scales() {
        let hw = devices::rtx_pro_6000();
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
            epilogue: epilogue_of(GatedSink::Swiglu, 32768),
        };
        for rows_along in [PlaneFragmentRowsAlong::M, PlaneFragmentRowsAlong::N] {
            let setting = GatedRoutineSettings::shuffle(
                CubeShuffleMatmulMicrokernelSettings::fragments(2, 8, rows_along),
                None,
            );
            assert!(
                matches!(
                    GatedCandidate::new(setting, &hw).prepare(&invalid),
                    Err(Decline::Unserved { .. })
                ),
                "{setting} must decline E2M1 with F16 block scales"
            );
        }
    }
}
