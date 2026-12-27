//! Structural extraction and hardware validation of fused region epilogues following a tiled
//! contraction (`Contract -> Map* [+ Reduce(MaxAbs) | MapOp::QuantizeTo]`).

use cubecl::features::{AtomicUsage, Plane, TypeUsage};
use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::map::cube::{CubeRegionMapMicrokernel, CubeRegionNvfp4MapMicrokernel};
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
};
use cubek_microkernel::row_store::Nvfp4Packing;
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{CubeStaging, GlobalStream};
use cubek_std::operand::{OperandBindingSpec, TensorId};
use cubek_std::routine::Grid;

use crate::planning::{Nvfp4OutputLayoutKind, RegionEpilogue, StagePlan};
use crate::prepare::extract::StageExtractor;
use crate::prepare::row_store::RowStorePreparer;
use crate::problem::{ElementaryProblem, MapOp};

/// Declined when a region-epilogue graph does not match `Contract -> Map* [+ MaxAbs | QuantizeTo]`.
pub const REGION_EPILOGUE_UNSUPPORTED: Decline = Decline::Unserved {
    why: "unsupported fused contraction region epilogue graph",
};

/// Declined when a region epilogue requests both quantized NVFP4 output and `amax` reduction.
pub const REGION_QUANTIZED_AMAX_UNSERVED: Decline = Decline::Unserved {
    why: "a quantized region epilogue does not also record amax",
};

/// Declined when the region product's `rows * roles * cols` overflows `u32` indexing.
pub const REGION_PRODUCT_PAST_32_BITS: Decline = Decline::Unserved {
    why: "the region epilogue indexes its rows by every role's columns in u32, and this product holds more",
};

/// Declined when a float region epilogue records `amax` on a device lacking shared/global `u32`
/// atomic max.
pub const REGION_AMAX_ATOMIC_UNSUPPORTED: Decline = Decline::Unserved {
    why: "fused region amax requires shared and global u32 atomic max",
};

/// Declined when a quantized region epilogue requests a scheme not served by NVFP4 packing.
pub const REGION_SCHEME_UNSERVED: Decline = Decline::Unserved {
    why: "fused region quantization serves NVFP4 schemes only",
};

/// Declined when a quantized NVFP4 region epilogue's product element is not `f32`, `f16`, or `bf16`.
pub const REGION_NVFP4_OUT_ELEMENT_UNSERVED: Decline = Decline::Unserved {
    why: "fused region NVFP4 epilogue gates a product written in f32, f16 or bf16",
};

/// Declined when a device cannot convert to `e2m1x2` for fused NVFP4 quantization.
pub const REGION_NVFP4_NEEDS_E2M1_CONVERSION: Decline = Decline::Unserved {
    why: "fused region NVFP4 converts values to e2m1x2, and this device has no such conversion",
};

/// Declined when a device cannot convert to `e4m3` for fused NVFP4 block scales.
pub const REGION_NVFP4_NEEDS_E4M3_CONVERSION: Decline = Decline::Unserved {
    why: "fused region NVFP4 converts block scales to e4m3, and this device has no such conversion",
};

/// Declined when an NVFP4 region epilogue's output width or tile dimensions are unaligned to 64.
pub const REGION_NVFP4_LAYOUT_UNSERVED: Decline = Decline::Unserved {
    why: "fused region NVFP4 requires columns to be a multiple of 64 and aligned output tiles",
};

/// Declined when a prepared cube's role column extent is not a multiple of 64 for NVFP4 output.
pub const REGION_NVFP4_BOX_N_UNALIGNED: Decline = Decline::Unserved {
    why: "fused region NVFP4 requires each cube's role width to be a multiple of 64",
};

/// Declined when a prepared launch's plane width is not a positive multiple of 8 for NVFP4 output.
pub const REGION_NVFP4_PLANE_WIDTH_UNALIGNED: Decline = Decline::Unserved {
    why: "fused region NVFP4 quantizes each 64-value group across 8 lanes of one plane, so its plane width is a positive multiple of 8",
};

const TOO_MANY_EPILOGUE_INPUTS: &str = "region epilogue exceeds maximum map input views";
const TOO_MANY_EPILOGUE_STEPS: &str = "region epilogue exceeds maximum map program steps";
const UNSUPPORTED_EPILOGUE_OP: &str = "unsupported map operation in fused region epilogue";

/// Output representation selected structurally from the trailing region-epilogue nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionEpilogueOutput {
    /// Float region output written through the served destination, with optional `amax` reduction.
    Float {
        /// Row-stride alignment of the destination buffer, in elements.
        alignment: ElemAlignment,
        /// Byte offset where the destination view starts past its allocation start.
        start_bytes: u64,
        /// Whether a scalar `Reduce(Algebra::MaxAbs)` accompanies the float output.
        with_amax: bool,
    },
    /// Quantized in-register NVFP4 output written to raw output buffers.
    Nvfp4 {
        /// Target quantization scheme from `MapOp::QuantizeTo`.
        scheme: QuantScheme,
        /// Physical layout (`Rows` or `TileOrder`) derived from the output binding.
        layout: Nvfp4OutputLayoutKind,
        /// Whether a scalar `Reduce(Algebra::MaxAbs)` also appeared alongside quantization
        /// (declined in [`RegionEpilogueSpec::check_support`] with
        /// [`REGION_QUANTIZED_AMAX_UNSERVED`]).
        with_amax: bool,
    },
}

/// Shape parameters passed when adjusting a region-epilogue [`CubeStaging`] estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionEstimateShape {
    /// Number of column roles contracted per cube.
    pub roles: usize,
    /// Rows covered by one cube's output box.
    pub box_row_count: u64,
    /// Per-role columns covered by one cube's output box.
    pub box_col_count: usize,
    /// Output batch product held by the output buffer.
    pub out_batches_held: usize,
    /// Stated logical row count (`M`).
    pub stated_rows: usize,
    /// Per-role logical column count (`N`).
    pub n_role: usize,
    /// Float element type produced by the contraction box.
    pub out_elem: ElemType,
}

/// Structurally extracted region epilogue attached to a tiled contraction stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionEpilogueSpec {
    /// Compiled pointwise program reading input operand `0` (the drained contraction box).
    pub program: MapProgram,
    /// Primary stage output tensor id (float map output or quantized output).
    pub primary_out_id: TensorId,
    /// Output representation and layout metadata.
    pub output: RegionEpilogueOutput,
}

impl RegionEpilogueSpec {
    /// Returns the alignment, start offset, and extra cube shared memory reserved by this epilogue.
    pub const fn region_requirements(&self) -> (ElemAlignment, u64, usize) {
        match self.output {
            RegionEpilogueOutput::Float {
                alignment,
                start_bytes,
                with_amax,
            } => (
                alignment,
                start_bytes,
                match with_amax {
                    false => 0,
                    true => CubeRegionMapMicrokernel::AMAX_SHARED_BYTES,
                },
            ),
            RegionEpilogueOutput::Nvfp4 { .. } => (ElemAlignment::ONE, 0, 0),
        }
    }

    /// Whether this epilogue writes float outputs through the served destination without side-band
    /// raw outputs (so an external sink can consume its output).
    pub const fn supports_served_sink(&self) -> bool {
        matches!(
            self.output,
            RegionEpilogueOutput::Float {
                with_amax: false,
                ..
            }
        )
    }

    /// Validates hardware capabilities and problem geometry before preparing the underlying
    /// contraction.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] or [`Decline::PlanesUnavailable`] when the product overflows
    /// `u32` indexing or `hw` lacks required plane, atomic, or conversion features.
    pub fn check_support(
        &self,
        hw: &Hardware,
        rows: usize,
        roles: usize,
        cols: usize,
        out_elem: ElemType,
    ) -> Result<(), Decline> {
        if !virtual_product_fits_u32(rows, roles, cols) {
            return Err(REGION_PRODUCT_PAST_32_BITS);
        }
        match self.output {
            RegionEpilogueOutput::Float {
                with_amax: false, ..
            } => Ok(()),
            RegionEpilogueOutput::Float {
                with_amax: true, ..
            } => check_amax_support(hw),
            RegionEpilogueOutput::Nvfp4 {
                scheme,
                layout,
                with_amax,
            } => {
                let packing =
                    Nvfp4Packing::try_from_scheme(&scheme).ok_or(REGION_SCHEME_UNSERVED)?;
                if with_amax {
                    return Err(REGION_QUANTIZED_AMAX_UNSERVED);
                }
                check_nvfp4_support(hw, rows, cols, out_elem, packing, layout)
            }
        }
    }

    /// Validates post-prepare cube box column width and plane width constraints for NVFP4 outputs.
    ///
    /// # Errors
    ///
    /// Returns [`REGION_NVFP4_BOX_N_UNALIGNED`] or [`REGION_NVFP4_PLANE_WIDTH_UNALIGNED`] when
    /// the prepared geometry violates NVFP4 64-value / 8-lane grouping.
    pub fn check_prepared(&self, box_col_count: usize, grid: &Grid) -> Result<(), Decline> {
        let RegionEpilogueOutput::Nvfp4 { scheme, .. } = self.output else {
            return Ok(());
        };
        let packing = Nvfp4Packing::try_from_scheme(&scheme).ok_or(REGION_SCHEME_UNSERVED)?;
        if !box_col_count.is_multiple_of(packing.group_value_count()) {
            return Err(REGION_NVFP4_BOX_N_UNALIGNED);
        }
        let plane_width = grid.planes().width;
        let group_lanes = packing.group_lane_count();
        if plane_width < group_lanes || !plane_width.is_multiple_of(group_lanes) {
            return Err(REGION_NVFP4_PLANE_WIDTH_UNALIGNED);
        }
        Ok(())
    }

    /// Builds the compile-time [`RegionEpilogue`] IR node for `out_elem`.
    pub const fn build_ir(&self, out_elem: ElemType) -> RegionEpilogue {
        match self.output {
            RegionEpilogueOutput::Float { with_amax, .. } => RegionEpilogue::Float {
                map: CubeRegionMapMicrokernel::new(out_elem, self.program),
                with_amax,
            },
            RegionEpilogueOutput::Nvfp4 { layout, .. } => RegionEpilogue::Nvfp4 {
                map: CubeRegionNvfp4MapMicrokernel::new(out_elem, self.program),
                layout,
            },
        }
    }

    /// Restates a single-role staged contraction `staging` estimate across `shape.roles` and
    /// replaces its write stream with the fused epilogue output bytes.
    pub fn adjust_staged_estimate(&self, staging: &mut CubeStaging, shape: RegionEstimateShape) {
        let Some(run_bytes) = self.output_run_bytes(shape.box_col_count, shape.out_elem) else {
            return;
        };
        staging.operations *= shape.roles as f64;
        if let [_, rhs] = staging.reads.as_mut_slice() {
            *rhs = scale_stream(*rhs, shape.roles as u64);
        }
        let out_operand_bytes =
            self.output_run_bytes(shape.n_role, shape.out_elem)
                .map(|row_bytes| {
                    (shape.out_batches_held as u64)
                        .saturating_mul(shape.stated_rows as u64)
                        .saturating_mul(row_bytes as u64)
                });
        staging.writes = vec![GlobalStream {
            bytes: shape.box_row_count * run_bytes as u64,
            run_bytes,
            operand_bytes: out_operand_bytes,
        }];
    }

    /// Adjusts a cube-shuffle region `staging` estimate's write stream for the fused epilogue
    /// output bytes (after multi-role read/operation scaling).
    pub fn adjust_shuffle_write_estimate(
        &self,
        staging: &mut CubeStaging,
        shape: RegionEstimateShape,
    ) {
        let Some(run_bytes) = self.output_run_bytes(shape.box_col_count, shape.out_elem) else {
            return;
        };
        let out_operand_bytes =
            self.output_run_bytes(shape.n_role, shape.out_elem)
                .map(|row_bytes| {
                    (shape.out_batches_held as u64)
                        .saturating_mul(shape.stated_rows as u64)
                        .saturating_mul(row_bytes as u64)
                });
        staging.writes = vec![GlobalStream {
            bytes: shape.box_row_count * run_bytes as u64,
            run_bytes,
            operand_bytes: out_operand_bytes,
        }];
    }
}

impl RegionEpilogueSpec {
    fn output_run_bytes(&self, columns: usize, out_elem: ElemType) -> Option<usize> {
        match self.output {
            RegionEpilogueOutput::Float { .. } => Some(columns * out_elem.size()),
            RegionEpilogueOutput::Nvfp4 { scheme, .. } => Nvfp4Packing::try_from_scheme(&scheme)
                .map(|packing| packing.stored_bytes_of_value_count(columns)),
        }
    }
}

/// Structural extractor compiling trailing `Map* [+ Reduce(MaxAbs) | MapOp::QuantizeTo]` nodes of
/// a contraction [`StagePlan`] into a [`RegionEpilogueSpec`].
pub struct RegionEpilogueExtractor<'a> {
    stage: &'a StagePlan,
}

impl<'a> RegionEpilogueExtractor<'a> {
    /// Creates an extractor over `stage`.
    pub const fn new(stage: &'a StagePlan) -> Self {
        Self { stage }
    }

    /// Extracts and compiles the trailing region epilogue consuming contraction output `prod_id`.
    ///
    /// # Errors
    ///
    /// Returns [`REGION_EPILOGUE_UNSUPPORTED`] or [`REGION_QUANTIZED_AMAX_UNSERVED`] when the
    /// trailing nodes do not form a valid fused region epilogue.
    pub fn extract(&self, prod_id: TensorId) -> Result<RegionEpilogueSpec, Decline> {
        let trailing = &self.stage.problem.nodes()[1..];
        if trailing.is_empty() {
            return Err(REGION_EPILOGUE_UNSUPPORTED);
        }
        let mut compiler = EpilogueCompiler::new(prod_id);
        let mut map_out_id: Option<TensorId> = None;
        let mut quantize_out: Option<(TensorId, QuantScheme, TensorId)> = None;
        let mut amax_out: Option<(TensorId, TensorId)> = None;

        for node in trailing {
            match &node.problem {
                ElementaryProblem::Map(MapOp::QuantizeTo { target_scheme }) => {
                    let ([src], [dst]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
                        return Err(REGION_EPILOGUE_UNSUPPORTED);
                    };
                    if quantize_out.is_some() {
                        return Err(REGION_EPILOGUE_UNSUPPORTED);
                    }
                    quantize_out = Some((*dst, *target_scheme, *src));
                }
                ElementaryProblem::Map(op) => {
                    let [dst] = node.outputs.as_slice() else {
                        return Err(REGION_EPILOGUE_UNSUPPORTED);
                    };
                    compiler.compile_map(*op, &node.inputs, *dst)?;
                    map_out_id = Some(*dst);
                }
                ElementaryProblem::Reduce {
                    algebra: Algebra::MaxAbs,
                    ..
                } => {
                    let ([src], [dst]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
                        return Err(REGION_EPILOGUE_UNSUPPORTED);
                    };
                    if amax_out.is_some() {
                        return Err(REGION_EPILOGUE_UNSUPPORTED);
                    }
                    amax_out = Some((*dst, *src));
                }
                _ => return Err(REGION_EPILOGUE_UNSUPPORTED),
            }
        }

        let final_float_id = map_out_id.unwrap_or(prod_id);
        let target = compiler.resolve(final_float_id)?;
        let program = RowStorePreparer::finish_map_program(
            compiler.input_count,
            compiler.inputs,
            compiler.steps,
            compiler.step_count,
            target,
            false,
            TOO_MANY_EPILOGUE_STEPS,
            UNSUPPORTED_EPILOGUE_OP,
        )?;

        let outputs = self.stage.problem.outputs();
        let extractor = StageExtractor::new(self.stage);
        match (quantize_out, amax_out) {
            (Some((q_id, scheme, q_src)), None) => {
                if q_src != final_float_id || outputs != [q_id] {
                    return Err(REGION_EPILOGUE_UNSUPPORTED);
                }
                let layout = extractor
                    .binding(q_id)
                    .map_or(Nvfp4OutputLayoutKind::Rows, nvfp4_layout_from_binding);
                Ok(RegionEpilogueSpec {
                    program,
                    primary_out_id: q_id,
                    output: RegionEpilogueOutput::Nvfp4 {
                        scheme,
                        layout,
                        with_amax: false,
                    },
                })
            }
            (Some((q_id, scheme, q_src)), Some((a_id, a_src))) => {
                let matches_outputs = outputs == [q_id, a_id] || outputs == [a_id, q_id];
                if q_src != final_float_id || a_src != final_float_id || !matches_outputs {
                    return Err(REGION_EPILOGUE_UNSUPPORTED);
                }
                let layout = extractor
                    .binding(q_id)
                    .map_or(Nvfp4OutputLayoutKind::Rows, nvfp4_layout_from_binding);
                Ok(RegionEpilogueSpec {
                    program,
                    primary_out_id: q_id,
                    output: RegionEpilogueOutput::Nvfp4 {
                        scheme,
                        layout,
                        with_amax: true,
                    },
                })
            }
            (None, Some((a_id, a_src))) => {
                let matches_outputs =
                    outputs == [final_float_id, a_id] || outputs == [a_id, final_float_id];
                if a_src != final_float_id || !matches_outputs {
                    return Err(REGION_EPILOGUE_UNSUPPORTED);
                }
                let (alignment, start_bytes) = float_placement(extractor.binding(final_float_id));
                Ok(RegionEpilogueSpec {
                    program,
                    primary_out_id: final_float_id,
                    output: RegionEpilogueOutput::Float {
                        alignment,
                        start_bytes,
                        with_amax: true,
                    },
                })
            }
            (None, None) => {
                if outputs != [final_float_id] {
                    return Err(REGION_EPILOGUE_UNSUPPORTED);
                }
                let (alignment, start_bytes) = float_placement(extractor.binding(final_float_id));
                Ok(RegionEpilogueSpec {
                    program,
                    primary_out_id: final_float_id,
                    output: RegionEpilogueOutput::Float {
                        alignment,
                        start_bytes,
                        with_amax: false,
                    },
                })
            }
        }
    }
}

struct EpilogueCompiler {
    prod_id: TensorId,
    inputs: [MapInputView; MAX_MAP_INPUT_COUNT],
    input_count: usize,
    steps: [MapStep; MAX_MAP_STEP_COUNT],
    step_count: usize,
    values: Vec<(TensorId, MapOperand)>,
}

impl EpilogueCompiler {
    fn new(prod_id: TensorId) -> Self {
        Self {
            prod_id,
            inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
            input_count: 0,
            steps: [MapStep::UNUSED; MAX_MAP_STEP_COUNT],
            step_count: 0,
            values: Vec::new(),
        }
    }

    fn compile_map(
        &mut self,
        op: MapOp,
        node_inputs: &[TensorId],
        out_id: TensorId,
    ) -> Result<(), Decline> {
        if let MapOp::Restrict { dim, index } = op {
            let [src] = node_inputs else {
                return Err(REGION_EPILOGUE_UNSUPPORTED);
            };
            if *src != self.prod_id {
                return Err(REGION_EPILOGUE_UNSUPPORTED);
            }
            let view_idx = self.register_view(MapInputView {
                operand_index: 0,
                restricted_dim: Some((dim, index)),
            })?;
            self.values.push((out_id, MapOperand::Input(view_idx)));
            return Ok(());
        }
        let step =
            RowStorePreparer::compile_map_step(op, node_inputs, UNSUPPORTED_EPILOGUE_OP, |tid| {
                self.resolve(tid)
            })?;
        let idx = RowStorePreparer::push_map_step(
            &mut self.steps,
            &mut self.step_count,
            step,
            TOO_MANY_EPILOGUE_STEPS,
        )?;
        self.values.push((out_id, MapOperand::Step(idx)));
        Ok(())
    }

    fn resolve(&mut self, id: TensorId) -> Result<MapOperand, Decline> {
        if let Ok(existing) =
            RowStorePreparer::lookup_map_operand(&self.values, id, UNSUPPORTED_EPILOGUE_OP)
        {
            return Ok(existing);
        }
        if id != self.prod_id {
            return Err(REGION_EPILOGUE_UNSUPPORTED);
        }
        let view_idx = self.register_view(MapInputView {
            operand_index: 0,
            restricted_dim: None,
        })?;
        let operand = MapOperand::Input(view_idx);
        self.values.push((id, operand));
        Ok(operand)
    }

    fn register_view(&mut self, view: MapInputView) -> Result<u8, Decline> {
        if let Some(existing) = self.inputs[..self.input_count]
            .iter()
            .position(|&entry| entry == view)
        {
            return Ok(existing as u8);
        }
        if self.input_count >= MAX_MAP_INPUT_COUNT {
            return Err(Decline::Unserved {
                why: TOO_MANY_EPILOGUE_INPUTS,
            });
        }
        let idx = self.input_count as u8;
        self.inputs[self.input_count] = view;
        self.input_count += 1;
        Ok(idx)
    }
}

fn float_placement(binding: Option<&OperandBindingSpec>) -> (ElemAlignment, u64) {
    binding.map_or((ElemAlignment::ONE, 0), |spec| {
        (spec.placement.elem_alignment, spec.placement.start_bytes)
    })
}

fn nvfp4_layout_from_binding(binding: &OperandBindingSpec) -> Nvfp4OutputLayoutKind {
    if let Some(order) = binding.tile_order {
        let (tile_k_count, tile_row_count) = order.tile();
        return Nvfp4OutputLayoutKind::TileOrder {
            tile_k_count,
            tile_row_count,
        };
    }
    if let Some(tile) = binding.stored_tile {
        return Nvfp4OutputLayoutKind::TileOrder {
            tile_k_count: tile.tile_col_count as usize,
            tile_row_count: tile.tile_row_count as usize,
        };
    }
    Nvfp4OutputLayoutKind::Rows
}

fn virtual_product_fits_u32(rows: usize, roles: usize, cols: usize) -> bool {
    rows.checked_mul(roles)
        .and_then(|v| v.checked_mul(cols))
        .and_then(|v| u32::try_from(v).ok())
        .is_some()
}

fn check_plane_ops(hw: &Hardware) -> Result<(), Decline> {
    if !hw.properties.features.plane.contains(Plane::Ops) {
        return Err(Decline::PlanesUnavailable);
    }
    Ok(())
}

fn check_amax_support(hw: &Hardware) -> Result<(), Decline> {
    check_plane_ops(hw)?;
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
        return Err(REGION_AMAX_ATOMIC_UNSUPPORTED);
    }
    Ok(())
}

fn check_nvfp4_support(
    hw: &Hardware,
    rows: usize,
    n_half: usize,
    out_elem: ElemType,
    packing: Nvfp4Packing,
    layout: Nvfp4OutputLayoutKind,
) -> Result<(), Decline> {
    let valid_out = matches!(
        out_elem,
        ElemType::Float(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)
    );
    if !valid_out {
        return Err(REGION_NVFP4_OUT_ELEMENT_UNSERVED);
    }
    check_plane_ops(hw)?;
    let has_e2m1 = hw
        .properties
        .features
        .type_usage(ElemType::Float(FloatKind::E2M1x2))
        .contains(TypeUsage::Conversion);
    if !has_e2m1 {
        return Err(REGION_NVFP4_NEEDS_E2M1_CONVERSION);
    }
    let has_e4m3 = hw
        .properties
        .features
        .type_usage(ElemType::Float(FloatKind::E4M3))
        .contains(TypeUsage::Conversion);
    if !has_e4m3 {
        return Err(REGION_NVFP4_NEEDS_E4M3_CONVERSION);
    }
    let group = packing.group_value_count();
    if n_half == 0 || !n_half.is_multiple_of(group) {
        return Err(REGION_NVFP4_LAYOUT_UNSERVED);
    }
    match layout {
        Nvfp4OutputLayoutKind::Rows => Ok(()),
        Nvfp4OutputLayoutKind::TileOrder {
            tile_k_count,
            tile_row_count,
        } => {
            let valid = tile_k_count > 0
                && tile_k_count.is_multiple_of(group)
                && tile_row_count > 0
                && n_half.is_multiple_of(tile_k_count)
                && rows.is_multiple_of(tile_row_count);
            match valid {
                true => Ok(()),
                false => Err(REGION_NVFP4_LAYOUT_UNSERVED),
            }
        }
    }
}

fn scale_stream(stream: GlobalStream, factor: u64) -> GlobalStream {
    GlobalStream {
        bytes: stream.bytes * factor,
        run_bytes: stream.run_bytes,
        operand_bytes: stream
            .operand_bytes
            .map(|total| total.saturating_mul(factor)),
    }
}
