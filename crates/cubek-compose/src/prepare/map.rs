//! Pure structural extraction and cube-scope launch preparation for generic pointwise map stages.

use core::num::NonZeroUsize;

use cubecl::ir::{ElemType, UIntKind};
use cubecl::quant::scheme::{BlockSize, ScaleDtype};
use cubecl::tile::kind::Field;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder, UnitCube};
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubecl::tune::Work;
use cubek_microkernel::map::cube::{
    CubeMapMicrokernel, CubeMapMicrokernelSettings, CubeTileCastMicrokernel,
};
use cubek_microkernel::map::plane::{
    PlaneCopyCastMicrokernel, PlaneCopyCastMicrokernelSettings, PlaneCopyCastOperand,
    PlaneCopyCastWorkItem, PlaneMapMicrokernel, PlaneMapMicrokernelSettings, PlaneMapWorkItem,
};
use cubek_microkernel::map::unit::{
    UnitIndexComposeMicrokernel, UnitIndexComposeMicrokernelSettings, UnitMapMicrokernel,
    UnitMapMicrokernelSettings, UnitMapMode, UnitMapWorkItem, UnitStridedCastMicrokernel,
    UnitStridedCastMicrokernelSettings,
};
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_SCALAR_COUNT, MAX_MAP_STEP_COUNT, MAX_MAP_TILE_OPERAND_COUNT,
    MapInputView, MapOperand, MapProgram, MapStep, MapTileOperand, MapWorkItem, QuantCodecKind,
    TranscendentalForm,
};
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::matmul::{
    MatmulDestination, MatmulLayout, MatmulMicrokernel, MatmulOperands, MatmulReading,
    MatmulRowsKind,
};
use cubek_microkernel::row_store::{OwnerMemory, ROWS, RowStore};
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::{Operand, OuterScaleSpread, Packing, StoredInput};
use cubek_std::matmul_dimensions::{K, N};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::operand::{InlineDims, OperandBindingSpec, PrngDistribution, TensorId};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::planning::{MapMicrokernel, MicrokernelNode, ProblemNode, StagePlan};
use crate::prepare::contract::plane::PlaneShufflePackedPlacement;
use crate::prepare::contract::specs::{
    MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED, MATMUL_STREAMED_INPUT_FLOAT, PACKED_FLOAT_ELEM,
    PACKED_FLOAT_ELEMENTS, PACKED_WORD, TiledContractProblem,
};
use crate::prepare::contract::tiled_view::TiledView;
use crate::prepare::extract::{ExtractedOperand, StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::row_store::RowStorePreparer;
use crate::prepare::stage::PreparedStage;
use crate::problem::MapOp;
use crate::settings::{
    CubeCompositionSettings, PlaneCompositionSettings, PlaneCopyCastSettings, PlaneStageSettings,
    PlaneTileCastSettings, UnitCompositionSettings,
};

const DEFAULT_VALUES_PER_LANE_COUNT: usize = 128;
const DEFAULT_GENERATE_PLANE_COUNTS: [u32; 3] = [8, 4, 16];
const UNSUPPORTED_GENERATE: &str =
    "stage does not match a single-output 1-D coordinate-seeded generator map";
const UNSUPPORTED_UNIT_CODEC: &str =
    "stage does not match a 1-D symmetric quantization or dequantization codec map";
const UNSUPPORTED_TILE_CAST: &str =
    "stage does not match a 2-D native per-tensor f32-scaled byte tile cast";
const UNSUPPORTED_PLANE_TILE_CAST: &str =
    "stage does not match a 2-D packed block-scaled plane tile cast";
const TILE_CAST_WORD_PAST_LINE: &str =
    "tile cast reads a word of values as one line, wider than this device's lines";

const UNSUPPORTED_POINTWISE: &str =
    "stage does not match a float row-wise pointwise map program supported by CubeMapMicrokernel";
const NON_FLOAT_ELEMENT: &str = "pointwise map microkernel requires floating-point elements";
const INPUT_ELEMENT_MISMATCH: &str =
    "pointwise map inputs must share a single floating-point storage element";
const NON_FLOAT_OUTPUT: &str = "plain pointwise map output must be a native floating-point element";
const EMPTY_ROW_DIM: &str = "pointwise map requires a non-empty innermost dimension";
const TOO_MANY_INPUT_VIEWS: &str = "pointwise map exceeds CubeMapMicrokernel input view capacity";
const TOO_MANY_STEPS: &str = "pointwise map exceeds CubeMapMicrokernel step capacity";
const INVALID_RESTRICT: &str =
    "pointwise map restriction must index an external input role dimension omitted by the output";
const UNSUPPORTED_INDEX_COMPOSE: &str =
    "stage does not match a 2-D u32 MapOp::ComposePageIndex page-table composition";
/// Decline when page-index composition has zero sequences, listed blocks, or blocks per page.
pub const INDEX_COMPOSE_EMPTY: Decline = Decline::Unserved {
    why: "page-index composition requires non-zero sequence, listed, and block-per-page extents",
};
/// Decline when page-index composition entry count or blocks-per-page exceeds `u32::MAX`.
pub const INDEX_COMPOSE_UNCOUNTED: Decline = Decline::Unserved {
    why: "page-index composition entries and blocks-per-page must fit in u32",
};
const UNSUPPORTED_STRIDED_CAST: &str =
    "stage does not match a plain floating-point unit strided cast";
/// Decline when a unit strided cast has zero elements.
pub const STRIDED_CAST_EMPTY: Decline = Decline::Unserved {
    why: "strided cast requires a non-empty element count",
};
/// Decline when a unit strided cast element count exceeds `u32::MAX`.
pub const STRIDED_CAST_UNCOUNTED: Decline = Decline::Unserved {
    why: "strided cast element count must fit in u32",
};
const UNSUPPORTED_PLANE_COPY_CAST: &str =
    "stage does not match a 1- or 2-buffer rank >= 2 plain floating-point plane copy-cast";
const HELPER_1D_DIM: Dimension = Dimension(0);
const DEFAULT_HELPER_UNIT_COUNT: u32 = 256;

/// Extracted geometry, bytecode program, element types, and row storage format of a pointwise map
/// stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapSpecs {
    /// Compiled pointwise bytecode executed over each row run.
    pub program: MapProgram,
    /// Number of independent rows covered by the output.
    pub row_count: usize,
    /// Number of elements along the innermost output row dimension.
    pub dim_count: usize,
    /// Unique restricted role dimensions and their extents, preserved in first-seen order.
    /// Arrival Usage.
    pub restricted_dims: Vec<(Dimension, usize)>,
    /// Floating-point element type shared by all inputs.
    pub element: ElemType,
    /// Storage element type of the output binding.
    pub out_element: ElemType,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Output row storage layout.
    pub store: RowStore,
}

impl MapSpecs {
    /// Structurally extracts and compiles a pointwise `stage` into a [`MapProgram`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single-output float pointwise graph whose
    /// operations, input views, scalars, and step count fit [`CubeMapMicrokernel`].
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        if !stage.problem.is_pointwise() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            });
        }
        let extractor = StageExtractor::new(stage);
        let out_id = stage.problem.sole_output().ok_or(Decline::Unserved {
            why: UNSUPPORTED_POINTWISE,
        })?;
        let out_operand = extractor.extract_operand(out_id, UNSUPPORTED_POINTWISE)?;
        let out_dims = out_operand.non_scalar_dims(UNSUPPORTED_POINTWISE)?;
        let Some((&width_dim, leading_dims)) = out_dims.split_last() else {
            return Err(Decline::Unserved { why: EMPTY_ROW_DIM });
        };
        let space = stage.problem.space();
        let dim_count = space.extent(width_dim);
        let row_count = leading_dims
            .iter()
            .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d)));

        let out_binding = out_operand.binding_or(UNSUPPORTED_POINTWISE)?;
        let store = RowStorePreparer::row_store_of_scheme(&out_binding.scheme, dim_count)?;
        let (element, scalars) =
            extract_float_element(stage, &extractor, out_binding.storage_elem)?;
        if store == RowStore::Plain {
            out_operand.native_float_elem(NON_FLOAT_OUTPUT)?;
        }
        let (program, restricted_dims) =
            compile_program(stage, &extractor, out_dims, out_id, &scalars, store)?;

        Ok(Self {
            program,
            row_count,
            dim_count,
            restricted_dims,
            element,
            out_element: out_binding.storage_elem,
            out_elem_size_bytes: out_binding.storage_elem.size().max(1),
            store,
        })
    }

    /// Floating-point element written by the map: `self.out_element` under plain stores, or
    /// `self.element` when staging into shared memory for an encoded store.
    pub const fn write_element(&self) -> ElemType {
        match self.store {
            RowStore::Plain => self.out_element,
            RowStore::Scaled | RowStore::Packed { .. } => self.element,
        }
    }

    /// Builds the canonical row-wise space for these specs.
    pub fn work_space(&self) -> Space {
        let dims = [
            self.store.rows_dimensions(self.row_count),
            self.restricted_dims.clone(),
            self.store.width_dimensions(self.dim_count),
        ]
        .concat();
        Space::new(&dims)
    }

    /// Computes the widest vector width admitted by `hw` for this pointwise map.
    pub fn widest_width(&self, hw: &Hardware, stage: &StagePlan) -> MapWorkItem {
        let operand_count = self.program.distinct_operand_count();
        let lane_count = RowStorePreparer::widest_row_lane_count(
            hw,
            stage,
            self.element,
            self.write_element(),
            MapTileOperand::Out,
            MapTileOperand::along_run(operand_count, self.dim_count),
        );
        MapWorkItem {
            program: self.program,
            element: self.element,
            dim_count: self.dim_count,
            store: self.store,
            lane_count,
        }
    }

    /// Settles the vector width against `vectorize`, stage binding alignments, and overhang masks.
    pub fn settled_width(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        partitioning: &Partitioning,
        vectorize: impl FnOnce(&mut Vectorization<MapTileOperand>),
    ) -> usize {
        let count = self.program.distinct_operand_count();
        let operands = core::iter::once(MapTileOperand::Out)
            .chain((0..count).map(|idx| MapTileOperand::Input(idx as u8)));
        RowStorePreparer::settle_row_width(
            hw,
            stage,
            self.element,
            self.write_element(),
            self.store,
            partitioning,
            MapTileOperand::Out,
            operands,
            vectorize,
        )
    }

    /// Computes single-stage global memory traffic for one cube covering `cube_box`.
    pub fn cube_staging(&self, cube_box: &Space) -> CubeStaging {
        let rows = cube_box.extent(ROWS);
        let role_extent = self
            .restricted_dims
            .iter()
            .fold(1usize, |acc, &(_, ext)| acc.saturating_mul(ext));
        let run = cube_box.cells() / rows / role_extent;
        let in_size = self.element.size();
        let out_size = self.out_elem_size_bytes;
        let ops = self.program.operation_count();
        let read_stream = GlobalStream::new((rows * run * in_size) as u64, run * in_size);
        let write_stream = GlobalStream::new((rows * run * out_size) as u64, run * out_size);
        let reads = (0..self.program.input_count).map(|_| read_stream).collect();
        RowStorePreparer::cube_staging_plain((ops * rows * run) as f64, reads, vec![write_stream])
    }
}

/// Extracted distribution, dimension, value count, and output element of a coordinate-seeded
/// pseudorandom map stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerateSpecs {
    /// Probability distribution sampled by each draw.
    pub distribution: PrngDistribution,
    /// Sole output dimension over which streams are seeded.
    pub values_dim: Dimension,
    /// Total number of output values to draw.
    pub value_count: usize,
    /// Storage element type of the output tensor.
    pub element: ElemType,
    /// Output operand id.
    pub out_id: TensorId,
}

impl GenerateSpecs {
    /// Structurally extracts a single-node 1-D [`MapOp::Generate`] stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single nullary [`MapOp::Generate`] node
    /// writing one non-scalar 1-D output tensor.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_GENERATE)?;
        let distribution = match node.problem.as_map() {
            Some(MapOp::Generate(distribution)) => distribution,
            _ => {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_GENERATE,
                });
            }
        };
        let out_id = node
            .sole_output()
            .filter(|_| node.inputs.is_empty())
            .ok_or(Decline::Unserved {
                why: UNSUPPORTED_GENERATE,
            })?;
        let out_op = extractor.extract_operand(out_id, UNSUPPORTED_GENERATE)?;
        let out_binding = out_op.binding_or(UNSUPPORTED_GENERATE)?;
        let [values_dim] = require_rank_dims(&out_op, UNSUPPORTED_GENERATE)?;
        let value_count = stage.problem.space().extent(values_dim);
        Ok(Self {
            distribution,
            values_dim,
            value_count,
            element: out_binding.storage_elem,
            out_id,
        })
    }

    /// Lists hardware-admitted unit-scope settings for this generator stage.
    pub fn unit_settings(hw: &Hardware) -> Vec<UnitCompositionSettings> {
        let units_per_cube_count = UnitCompositionSettings::clamped_dispatch_plane(hw)
            .saturating_mul(hw.full_cube_planes().max(1) as u32)
            .min(hw.properties.hardware.max_units_per_cube.max(1))
            .max(1);
        let mk_settings = UnitMapMicrokernel::settings(hw);
        let mut out = Vec::with_capacity(mk_settings.len());
        for mk in mk_settings {
            out.push(UnitCompositionSettings {
                units_per_cube_count,
                draws_per_unit_count: None,
                transcendental_form: Some(mk.form),
                ..UnitCompositionSettings::DEFAULT
            });
        }
        out
    }

    /// Lists hardware-admitted plane-scope settings for this generator stage.
    pub fn plane_settings(hw: &Hardware) -> Vec<PlaneCompositionSettings> {
        let fit = hw.full_cube_planes().max(1) as u32;
        let mut counts: Vec<u32> = DEFAULT_GENERATE_PLANE_COUNTS
            .into_iter()
            .filter(|&planes| planes <= fit)
            .collect();
        if counts.is_empty() {
            counts.push(fit);
        }
        PlaneMapMicrokernel::settings(hw)
            .into_iter()
            .flat_map(|mk| {
                counts
                    .iter()
                    .map(move |&planes_per_cube_count| PlaneCompositionSettings {
                        planes_per_cube_count,
                        steps_per_plane_count: None,
                        transcendental_form: Some(mk.form),
                        ..PlaneCompositionSettings::DEFAULT
                    })
            })
            .collect()
    }
}

/// Extracted codec, work dimension, extent, and element metadata of a 1-D unit-scope symmetric
/// quantization or dequantization stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitCodecSpecs {
    /// Selected quantization or dequantization codec.
    pub codec: QuantCodecKind,
    /// Sole 1-D work dimension over which units iterate.
    pub work_dim: Dimension,
    /// Total logical work items along `work_dim`.
    pub work_items: usize,
    /// Primary floating-point element type of the stage.
    pub element: ElemType,
    /// Size in bytes of one primary output storage element.
    pub out_elem_size_bytes: usize,
}

impl UnitCodecSpecs {
    /// Structurally extracts a 1-D symmetric quantization (`QuantizeTo` + `RoundScaleUp` + optional
    /// coarser `Identity`) or dequantization (`Cast` from a stored quantized operand + scale +
    /// optional coarser scale) stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match either codec graph pattern.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        if !stage.problem.is_pointwise() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_UNIT_CODEC,
            });
        }
        extract_unit_quantize(stage).or_else(|_| extract_unit_dequantize(stage))
    }
}

/// Extracted 2-D matrix geometry, word packing width, and output element of a cube-scope
/// native byte per-tensor `f32`-scaled tile cast stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileCastSpecs {
    /// Outer row dimension of the 2-D matrix.
    pub row_dim: Dimension,
    /// Inner column dimension of the 2-D matrix.
    pub col_dim: Dimension,
    /// Matrix row count.
    pub rows: usize,
    /// Matrix column count.
    pub cols: usize,
    /// Number of 8-bit fields decoded per 32-bit word.
    pub per_word_count: usize,
    /// Output floating-point element type.
    pub out_elem: ElemType,
}

impl TileCastSpecs {
    /// Structurally extracts a 2-D `[ROW, COL]` `MapOp::Cast` stage whose single input is a
    /// natively stored 8-bit per-tensor `f32`-scaled quantized tensor.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match a supported 2-D tile cast.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_TILE_CAST)?;
        let (in_id, out_id) = require_cast_unary(node, UNSUPPORTED_TILE_CAST)?;
        if !stage.problem.has_only_output(out_id) {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_TILE_CAST,
            });
        }
        let in_op = extractor.extract_operand(in_id, UNSUPPORTED_TILE_CAST)?;
        let out_op = extractor.extract_operand(out_id, UNSUPPORTED_TILE_CAST)?;
        let [row_dim, col_dim] = require_rank_dims(&out_op, UNSUPPORTED_TILE_CAST)?;
        in_op.require_dims(&[row_dim, col_dim], UNSUPPORTED_TILE_CAST)?;
        let in_binding = in_op.native_binding(UNSUPPORTED_TILE_CAST)?;
        let out_binding = out_op.binding_or(UNSUPPORTED_TILE_CAST)?;
        let out_elem =
            RowStorePreparer::require_float(out_binding.storage_elem, UNSUPPORTED_TILE_CAST)?;
        let scheme = in_binding.scheme;
        let mut levels = scheme.levels();
        let level = levels.next().ok_or(Decline::Unserved {
            why: UNSUPPORTED_TILE_CAST,
        })?;
        let field = Field::Quant(scheme.value);
        if levels.next().is_some()
            || level.size != BlockSize::TENSOR
            || level.dtype != ScaleDtype::F32
            || field.size_bits() != 8
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_TILE_CAST,
            });
        }
        let per_word_count = field.per_word();
        let space = stage.problem.space();
        let rows = space.extent(row_dim);
        let cols = space.extent(col_dim);
        if rows == 0 || cols == 0 || !cols.is_multiple_of(per_word_count) {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_TILE_CAST,
            });
        }
        Ok(Self {
            row_dim,
            col_dim,
            rows,
            cols,
            per_word_count,
            out_elem,
        })
    }
}

/// Extracted geometry of a unit-scope `MapOp::ComposePageIndex` stage composing logical block
/// indices with per-sequence page tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitIndexComposeSpecs {
    /// Number of sequences (`blocks.shape(0)`).
    pub sequences_count: usize,
    /// Number of listed blocks per sequence (`blocks.shape(1)`).
    pub listed_count: usize,
    /// Number of logical blocks per cache page (`MapOp::ComposePageIndex::block_size_count`).
    pub blocks_per_page_count: usize,
}

impl UnitIndexComposeSpecs {
    /// Structurally extracts a single-node `MapOp::ComposePageIndex` stage over `[seq, slot]`
    /// `u32` tables.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match a `MapOp::ComposePageIndex` stage.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_INDEX_COMPOSE)?;
        let Some(MapOp::ComposePageIndex { block_size_count }) = node.problem.as_map() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_INDEX_COMPOSE,
            });
        };
        let (blocks_id, pages_id, out_id) = node.binary_io().ok_or(Decline::Unserved {
            why: UNSUPPORTED_INDEX_COMPOSE,
        })?;
        if !stage.problem.has_only_output(out_id) {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_INDEX_COMPOSE,
            });
        }
        let blocks = extractor.extract_operand(blocks_id, UNSUPPORTED_INDEX_COMPOSE)?;
        let pages = extractor.extract_operand(pages_id, UNSUPPORTED_INDEX_COMPOSE)?;
        let out = extractor.extract_operand(out_id, UNSUPPORTED_INDEX_COMPOSE)?;
        let [seq_dim, slot_dim] = require_rank_dims(&out, UNSUPPORTED_INDEX_COMPOSE)?;
        blocks.require_dims(&[seq_dim, slot_dim], UNSUPPORTED_INDEX_COMPOSE)?;
        let [pages_seq, _] = require_rank_dims(&pages, UNSUPPORTED_INDEX_COMPOSE)?;
        if pages_seq != seq_dim {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_INDEX_COMPOSE,
            });
        }
        let u32_elem = ElemType::UInt(UIntKind::U32);
        for op in [&blocks, &pages, &out] {
            op.native_elem_matching(u32_elem, UNSUPPORTED_INDEX_COMPOSE)?;
        }
        let space = stage.problem.space();
        Ok(Self {
            sequences_count: space.extent(seq_dim),
            listed_count: space.extent(slot_dim),
            blocks_per_page_count: block_size_count,
        })
    }

    /// Total composed table entries.
    pub fn entry_count(&self) -> usize {
        self.sequences_count.saturating_mul(self.listed_count)
    }

    /// Lists hardware-admitted unit-scope settings for page-index composition.
    pub fn unit_settings(_hw: &Hardware) -> Vec<UnitCompositionSettings> {
        default_helper_unit_settings()
    }
}

/// Extracted element count and floating-point elements of a unit-scope strided `MapOp::Cast` stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitStridedCastSpecs {
    /// Total number of elements cast.
    pub element_count: usize,
    /// Source floating-point element type.
    pub src_elem: ElemType,
    /// Destination floating-point element type.
    pub dst_elem: ElemType,
}

impl UnitStridedCastSpecs {
    /// Structurally extracts a single-node 1-D plain floating-point `MapOp::Cast` stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single-node 1-D plain float `MapOp::Cast`.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_STRIDED_CAST)?;
        let (src_id, dst_id) = require_cast_unary(node, UNSUPPORTED_STRIDED_CAST)?;
        if !stage.problem.has_only_output(dst_id) {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_STRIDED_CAST,
            });
        }
        let src = extractor.extract_operand(src_id, UNSUPPORTED_STRIDED_CAST)?;
        let dst = extractor.extract_operand(dst_id, UNSUPPORTED_STRIDED_CAST)?;
        let [dim] = <[Dimension; 1]>::try_from(src.non_scalar_dims(UNSUPPORTED_STRIDED_CAST)?)
            .map_err(|_| Decline::Unserved {
                why: UNSUPPORTED_STRIDED_CAST,
            })?;
        dst.non_scalar_dims(UNSUPPORTED_STRIDED_CAST)?;
        dst.require_dims(&[dim], UNSUPPORTED_STRIDED_CAST)?;
        let src_elem = src.native_float_elem(UNSUPPORTED_STRIDED_CAST)?;
        let dst_elem = dst.native_float_elem(UNSUPPORTED_STRIDED_CAST)?;
        Ok(Self {
            element_count: stage.problem.space().extent(dim),
            src_elem,
            dst_elem,
        })
    }

    /// Lists hardware-admitted unit-scope settings for strided cast.
    pub fn unit_settings(_hw: &Hardware) -> Vec<UnitCompositionSettings> {
        default_helper_unit_settings()
    }
}

/// One `(src, dst)` plain float buffer pair inside a [`PlaneCopyCastSpecs`] stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyCastBufferPair {
    /// Source operand id.
    pub src_id: TensorId,
    /// Destination operand id.
    pub dst_id: TensorId,
    /// Innermost column dimension of this pair.
    pub col_dim: Dimension,
    /// Extent along [`col_dim`](Self::col_dim).
    pub col_extent_count: usize,
    /// Source floating-point element type.
    pub src_elem: ElemType,
    /// Destination floating-point element type.
    pub dst_elem: ElemType,
}

/// Extracted geometry of a 1- or 2-buffer rank >= 2 plain floating-point `MapOp::Cast` stage
/// served by [`PlaneCopyCastMicrokernel`] (or by [`UnitStridedCastMicrokernel`] when single-buffer
/// at unit scope).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaneCopyCastSpecs {
    /// Leading outer dimensions shared by all cast buffers (omitting any unused group axis).
    /// Arrival Usage.
    pub outer_dims: Vec<(Dimension, usize)>,
    /// Row dimension partitioned across planes.
    pub row_dim: Dimension,
    /// Number of rows along [`row_dim`](Self::row_dim).
    pub row_count: usize,
    /// Primary `(src0, dst0)` cast buffer pair.
    pub primary: CopyCastBufferPair,
    /// Optional paired `(src1, dst1)` cast buffer pair sharing `outer_dims` and `row_dim`.
    pub paired: Option<CopyCastBufferPair>,
}

impl PlaneCopyCastSpecs {
    /// Structurally extracts a 1- or 2-node rank >= 2 plain floating-point `MapOp::Cast` stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not consist of 1 or 2 independent plain float
    /// `MapOp::Cast` nodes over rank >= 2 tensors sharing their outer and row dimensions.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let nodes = stage.problem.nodes();
        if nodes.is_empty() || nodes.len() > 2 || stage.problem.outputs().len() != nodes.len() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_PLANE_COPY_CAST,
            });
        }
        let extractor = StageExtractor::new(stage);
        let space = stage.problem.space();
        let (prefix0, primary) = extract_cast_pair(&extractor, space, &nodes[0])?;
        if !stage.problem.outputs().contains(&primary.dst_id) {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_PLANE_COPY_CAST,
            });
        }
        let paired = match nodes.get(1) {
            Some(node1) => {
                let (prefix1, pair1) = extract_cast_pair(&extractor, space, node1)?;
                if prefix1 != prefix0 || !stage.problem.outputs().contains(&pair1.dst_id) {
                    return Err(Decline::Unserved {
                        why: UNSUPPORTED_PLANE_COPY_CAST,
                    });
                }
                Some(pair1)
            }
            None => None,
        };
        let row_dim = *prefix0.last().ok_or(Decline::Unserved {
            why: UNSUPPORTED_PLANE_COPY_CAST,
        })?;
        let outer_dims = prefix0[..prefix0.len() - 1]
            .iter()
            .map(|&d| (d, space.extent(d)))
            .collect();
        Ok(Self {
            outer_dims,
            row_dim,
            row_count: space.extent(row_dim),
            primary,
            paired,
        })
    }

    /// Converts a single-buffer copy-cast stage into [`UnitStridedCastSpecs`] for unit-scope
    /// dispatch.
    pub fn as_unit_strided_cast(&self) -> Option<UnitStridedCastSpecs> {
        self.paired.is_none().then(|| UnitStridedCastSpecs {
            element_count: self
                .total_rows()
                .saturating_mul(self.primary.col_extent_count),
            src_elem: self.primary.src_elem,
            dst_elem: self.primary.dst_elem,
        })
    }

    /// Builds the coordinate space covering strictly the buffers being cast (omitting any unused
    /// head-group axis).
    pub fn work_space(&self) -> Space {
        let mut dims = self.outer_dims.clone();
        dims.push((self.row_dim, self.row_count));
        dims.push((self.primary.col_dim, self.primary.col_extent_count));
        if let Some(pair1) = self.paired
            && pair1.col_dim != self.primary.col_dim
        {
            dims.push((pair1.col_dim, pair1.col_extent_count));
        }
        Space::new(&dims)
    }

    /// Lists hardware-admitted plane-scope settings for copy-cast stages.
    pub fn plane_settings(hw: &Hardware) -> Vec<PlaneCompositionSettings> {
        let mk_settings = PlaneCopyCastMicrokernel::settings(hw);
        let mut out = Vec::with_capacity(mk_settings.len());
        for microkernel in mk_settings {
            out.push(PlaneCompositionSettings {
                planes_per_cube_count: 1,
                stage: Some(PlaneStageSettings::CopyCast(PlaneCopyCastSettings {
                    microkernel,
                })),
                ..PlaneCompositionSettings::DEFAULT
            });
        }
        out
    }

    /// Total rows across all outer dimensions.
    pub fn total_rows(&self) -> usize {
        self.outer_dims
            .iter()
            .fold(self.row_count, |acc, &(_, ext)| acc.saturating_mul(ext))
    }
}

fn default_helper_unit_settings() -> Vec<UnitCompositionSettings> {
    vec![UnitCompositionSettings {
        units_per_cube_count: DEFAULT_HELPER_UNIT_COUNT,
        ..UnitCompositionSettings::DEFAULT
    }]
}

fn require_rank_dims<const N: usize>(
    operand: &ExtractedOperand<'_>,
    why: &'static str,
) -> Result<[Dimension; N], Decline> {
    <[Dimension; N]>::try_from(operand.spec.dims.as_slice()).map_err(|_| Decline::Unserved { why })
}

fn require_cast_unary(
    node: &ProblemNode,
    why: &'static str,
) -> Result<(TensorId, TensorId), Decline> {
    node.problem
        .as_map()
        .filter(|&op| op == MapOp::Cast)
        .and_then(|_| node.unary_io())
        .ok_or(Decline::Unserved { why })
}

fn extract_cast_pair<'a>(
    extractor: &StageExtractor<'a>,
    space: &Space,
    node: &ProblemNode,
) -> Result<(&'a [Dimension], CopyCastBufferPair), Decline> {
    let (src_id, dst_id) = require_cast_unary(node, UNSUPPORTED_PLANE_COPY_CAST)?;
    let src = extractor.extract_operand(src_id, UNSUPPORTED_PLANE_COPY_CAST)?;
    let dst = extractor.extract_operand(dst_id, UNSUPPORTED_PLANE_COPY_CAST)?;
    let src_dims = src.non_scalar_dims(UNSUPPORTED_PLANE_COPY_CAST)?;
    dst.non_scalar_dims(UNSUPPORTED_PLANE_COPY_CAST)?;
    dst.require_dims(src_dims, UNSUPPORTED_PLANE_COPY_CAST)?;
    let (&col_dim, prefix) = src_dims.split_last().ok_or(Decline::Unserved {
        why: UNSUPPORTED_PLANE_COPY_CAST,
    })?;
    if prefix.is_empty() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_PLANE_COPY_CAST,
        });
    }
    let src_elem = src.native_float_elem(UNSUPPORTED_PLANE_COPY_CAST)?;
    let dst_elem = dst.native_float_elem(UNSUPPORTED_PLANE_COPY_CAST)?;
    Ok((
        prefix,
        CopyCastBufferPair {
            src_id,
            dst_id,
            col_dim,
            col_extent_count: space.extent(col_dim),
            src_elem,
            dst_elem,
        },
    ))
}

/// Pure launch preparer for pointwise map, codec, tile-cast, copy-cast, index-compose, strided
/// cast, and coordinate-seeded generator stages across unit, plane, and cube scopes.
pub struct MapPreparer;

impl MapPreparer {
    /// Prepares a coordinate-seeded generator `stage` on `hw` under unit `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when [`UnitMapMicrokernel`] declines the element or the launch grid or
    /// `contract` cannot fit on `hw`.
    pub fn prepare_unit(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &GenerateSpecs,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let form = settings
            .transcendental_form
            .unwrap_or_else(|| TranscendentalForm::preferred(hw));
        let item = UnitMapWorkItem {
            mode: UnitMapMode::Generate(specs.distribution),
            element: specs.element,
        };
        let microkernel =
            UnitMapMicrokernel::best(hw, &item, &UnitMapMicrokernelSettings { form })?;
        let extractor = StageExtractor::new(stage);
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let elem_bytes = specs.element.size().max(1);
        extractor.apply_optional_binding_alignment(
            &mut vectorization,
            (),
            specs.out_id,
            elem_bytes,
        );
        let widest = hw
            .vector_ceiling(ElemType::UInt(UIntKind::U32))
            .min(hw.vector_ceiling(specs.element))
            .max(1);
        let width = vectorization.width((), |_| widest);
        let lines_per_draw = microkernel.lines_per_draw_count();
        let run_bytes = hw.properties.hardware.max_shared_memory_size / 2;
        let default_draws = run_bytes
            .div_ceil(width * elem_bytes * lines_per_draw)
            .max(1);
        let draws = settings
            .draws_per_unit_count
            .map_or(default_draws, NonZeroUsize::get);
        let (plane_width, partitioning) = unit_1d_partitioning(
            hw,
            settings,
            specs.values_dim,
            specs.value_count,
            Some(draws * lines_per_draw * width),
        );
        extractor.finalize_stage(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Unit,
                partitioning,
                resources: CubeResources {
                    plane_width: plane_width as u32,
                    shared_memory: 0,
                },
                lane_count: width,
                output_element_count: specs.value_count,
                out_elem_size_bytes: elem_bytes,
                supports_sink: false,
                workspace_layout: None,
            },
            &[specs.values_dim],
            MicrokernelNode::Map(MapMicrokernel::Unit(Box::new(microkernel))),
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
            },
        )
    }

    /// Prepares a 1-D symmetric quantization or dequantization codec `stage` on `hw` under unit
    /// `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when [`UnitMapMicrokernel`] declines the work item or the launch grid
    /// or `contract` cannot fit on `hw`.
    pub fn prepare_unit_codec(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &UnitCodecSpecs,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let item = UnitMapWorkItem {
            mode: UnitMapMode::Codec(specs.codec),
            element: specs.element,
        };
        let microkernel =
            UnitMapMicrokernel::best(hw, &item, &UnitMapMicrokernelSettings::default())?;
        let extractor = StageExtractor::new(stage);
        let (plane_width, partitioning) =
            unit_1d_partitioning(hw, settings, specs.work_dim, specs.work_items, None);
        extractor.finalize_stage(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Unit,
                partitioning,
                resources: CubeResources {
                    plane_width: plane_width as u32,
                    shared_memory: 0,
                },
                lane_count: 1,
                output_element_count: specs.work_items,
                out_elem_size_bytes: specs.out_elem_size_bytes,
                supports_sink: false,
                workspace_layout: None,
            },
            &[specs.work_dim],
            MicrokernelNode::Map(MapMicrokernel::Unit(Box::new(microkernel))),
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
            },
        )
    }

    /// Prepares a 2-D native byte per-tensor `f32`-scaled tile cast `stage` on `hw` under cube
    /// `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the word packing width exceeds `hw`'s maximum vector size or the
    /// launch grid or `contract` cannot fit on `hw`.
    pub fn prepare_cube_tile_cast(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &TileCastSpecs,
        _settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.per_word_count > hw.properties.hardware.max_vector_size {
            return Err(Decline::Unserved {
                why: TILE_CAST_WORD_PAST_LINE,
            });
        }
        let extractor = StageExtractor::new(stage);
        let space = Space::new(&[(specs.row_dim, specs.rows), (specs.col_dim, specs.cols)]);
        // Static: `Tile::dequantize_from` reads through the values' dimensions at expansion time.
        let partitioning = Partitioning::new(space, vec![]);
        let limits = &hw.properties.hardware;
        let plane_width = limits
            .plane_size_max
            .min(limits.max_units_per_cube)
            .min(limits.max_cube_dim.0)
            .max(1);
        let microkernel = CubeTileCastMicrokernel::new();
        extractor.finalize_stage(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning,
                resources: CubeResources {
                    plane_width,
                    shared_memory: 0,
                },
                lane_count: specs.per_word_count,
                output_element_count: specs.rows.saturating_mul(specs.cols),
                out_elem_size_bytes: specs.out_elem.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &[],
            MicrokernelNode::Map(MapMicrokernel::CubeTileCast(microkernel)),
            |_grid, _estimate| {},
        )
    }

    /// Prepares a coordinate-seeded generator `stage` on `hw` under feature-free plane `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when [`PlaneMapMicrokernel`] declines the element or the launch grid or
    /// `contract` cannot fit on `hw`.
    pub fn prepare_plane(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &GenerateSpecs,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let form = settings
            .transcendental_form
            .unwrap_or_else(|| TranscendentalForm::preferred(hw));
        let item = PlaneMapWorkItem {
            distribution: specs.distribution,
            element: specs.element,
        };
        let microkernel =
            PlaneMapMicrokernel::best(hw, &item, &PlaneMapMicrokernelSettings { form })?;
        let extractor = StageExtractor::new(stage);
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let elem_bytes = specs.element.size().max(1);
        extractor.apply_optional_binding_alignment(
            &mut vectorization,
            (),
            specs.out_id,
            elem_bytes,
        );
        let width = vectorization.width((), |_| hw.vector_ceiling(specs.element));
        let lanes = hw.dispatch_plane_size().max(1) as usize;
        let lines_per_draw = microkernel.lines_per_draw_count();
        let default_steps = DEFAULT_VALUES_PER_LANE_COUNT
            .div_ceil(width * lines_per_draw)
            .max(1);
        let steps = settings
            .steps_per_plane_count
            .map_or(default_steps, NonZeroUsize::get);
        let planes = settings.planes_per_cube_count as usize;
        let partitioning = Partitioning::new(
            Space::new(&[(specs.values_dim, specs.value_count)]),
            Levels::leaf(&[(specs.values_dim, width)])
                .units(&[(specs.values_dim, lanes)])
                .walk(&[(specs.values_dim, lines_per_draw)])
                .walk(&[(specs.values_dim, steps)])
                .launch_planes(
                    &[specs.values_dim],
                    PlaneOrder::new(&[(specs.values_dim, planes)], CubeOrder::RowMajor),
                )
                .build(),
        );
        extractor.finalize_stage(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Plane,
                partitioning,
                resources: CubeResources {
                    plane_width: lanes as u32,
                    shared_memory: 0,
                },
                lane_count: width,
                output_element_count: specs.value_count,
                out_elem_size_bytes: elem_bytes,
                supports_sink: false,
                workspace_layout: None,
            },
            &[specs.values_dim],
            MicrokernelNode::Map(MapMicrokernel::Plane(Box::new(microkernel))),
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
            },
        )
    }

    /// Prepares a pointwise `stage` on `hw` under cube `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the stage does not match [`CubeMapMicrokernel`], the row store
    /// declines on `hw`, or the launch grid or `contract` cannot fit.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let specs = MapSpecs::extract(stage)?;
        let item = specs.widest_width(hw, stage);
        let max_cubes_x = hw.properties.hardware.max_cube_count.0.max(1) as usize;
        let groups_to_fit = specs.row_count.div_ceil(max_cubes_x).max(1);
        let max_units = hw.properties.hardware.max_units_per_cube as usize;
        let target_units = settings
            .units_per_group_count
            .unwrap_or(CubeMapMicrokernelSettings::DEFAULT.unit_count)
            .get();
        let capped_units = (max_units / groups_to_fit).max(1).min(target_units);
        let mk_settings = CubeMapMicrokernelSettings {
            unit_count: NonZeroUsize::new(capped_units).unwrap_or(NonZeroUsize::MIN),
            line_count: settings
                .lines_per_unit_count
                .unwrap_or(CubeMapMicrokernelSettings::DEFAULT.line_count),
        };
        let microkernel = CubeMapMicrokernel::best(hw, &item, &mk_settings)?;
        let store = specs.store;
        store.runs_on(hw)?;
        let run_elements = microkernel.run_element_count();
        let staged = store.owners_staged(
            hw,
            OwnerMemory {
                staged_elements: run_elements,
                element: specs.write_element(),
                scratch_bytes: 0,
            },
        );
        let groups = (settings.planes_per_cube_count as usize)
            .max(groups_to_fit)
            .min((max_units / microkernel.unit_count().max(1)).max(1))
            .min(staged)
            .max(1);
        let run_box = [
            vec![(ROWS, 1)],
            specs.restricted_dims.clone(),
            store.width_dimensions(run_elements),
        ]
        .concat();
        let levels = Levels::leaf(&run_box)
            .planes(&[(ROWS, groups)])
            .cubes(&[ROWS, store.cut()])
            .build();
        let partitioning = Partitioning::new(specs.work_space(), levels);
        let width = specs.settled_width(hw, stage, &partitioning, |v| {
            microkernel.vectorize(&(), v);
        });
        let settled_item = MapWorkItem {
            lane_count: width,
            ..item
        };
        let cube_box = partitioning.box_of(ComputeScope::Cube);
        let stage_bytes =
            store.stage_bytes(groups.saturating_mul(run_elements), specs.write_element());
        let element_count = specs.row_count.saturating_mul(specs.dim_count);
        RowStorePreparer::prepare_stage(
            hw,
            stage,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning,
                resources: CubeResources {
                    plane_width: microkernel.unit_count() as u32,
                    shared_memory: stage_bytes,
                },
                lane_count: width,
                output_element_count: element_count,
                out_elem_size_bytes: specs.out_elem_size_bytes,
                supports_sink: true,
                workspace_layout: None,
            },
            false,
            store,
            MicrokernelNode::Map(MapMicrokernel::Cube {
                microkernel: Box::new(microkernel),
                store,
            }),
            |grid, estimate| {
                estimate.staging = Some(specs.cube_staging(&cube_box));
                microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
            },
        )
    }

    /// Purely prepares a plane-scope packed tile-cast (dequantization) `stage` on `hw` under
    /// `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the output float element is unverified, outer scales are
    /// unsupported, the packed input cannot be placed on `hw`, or the grid, storage tiles, or
    /// `contract` decline.
    pub fn prepare_plane_tile_cast(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &PlaneTileCastSpecs,
        settings: &PlaneTileCastSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let out_elem = specs.out_binding.storage_elem;
        if !PACKED_FLOAT_ELEMENTS.contains(&out_elem) {
            return Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
        }
        let problem = specs.resolve_problem(hw)?;
        problem.check_outer_scales()?;
        let item = TiledView::new(&problem, MatmulRowsKind::Whole)?.work_item();
        let planning = PlaneShuffleMatmulMicrokernel::best(hw, &item, &settings.microkernel)?;
        let read = problem.read_as(planning.statement().planned_space);
        let problem: &TiledContractProblem = &read;
        let PlaneShufflePackedPlacement {
            microkernel,
            columns,
            planes,
        } = PlaneShufflePackedPlacement::new(
            hw,
            problem,
            &settings.microkernel,
            settings.plane_count,
        )?;
        let packing = problem
            .inputs
            .rhs
            .packing()
            .ok_or(MATMUL_STREAMED_INPUT_FLOAT)?;
        let partitioning = TiledView::new(problem, MatmulRowsKind::Whole)?.partitioning(
            microkernel.statement().tiling.planes(&[(columns, planes)]),
            &[columns],
            CubeOrder::RowMajor,
        );
        let widths = problem.resolve_packed_widths(hw, &packing, &partitioning);
        let resources = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: 0,
        };
        let grid =
            StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
        partitioning.check_field_storage_tiles(problem, None, widths, &grid.launch.cube_count)?;
        let compiled = partitioning.kernel_compiling(&[]);
        let est_columns = partitioning.columns();
        let launch = StageLaunch {
            scope: Scope::Plane,
            partitioning: partitioning.into_tile(),
            resources,
            lane_count: widths.out,
            output_element_count: specs.k.saturating_mul(specs.n),
            out_elem_size_bytes: out_elem.size(),
            supports_sink: true,
            workspace_layout: None,
        };
        let meta = StageBlueprintMeta {
            operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
            cube_order: CubeOrder::RowMajor,
            compiled_partitioning: Some(compiled),
            ..StageBlueprintMeta::default()
        };
        StageExtractor::new(stage).finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            launch,
            &[],
            MicrokernelNode::Map(MapMicrokernel::PlaneTileCast),
            meta,
            |_grid, estimate| {
                let k = specs.k as u64;
                let read_bytes = packing.bytes(specs.k * est_columns as usize) as u64;
                let total_read = packing.bytes(specs.k * specs.n) as u64;
                let out_elem_bytes = out_elem.size() as u64;
                let total_write = (specs.k * specs.n) as u64 * out_elem_bytes;
                estimate.staging = Some(RowStorePreparer::cube_staging_plain(
                    (est_columns * k) as f64,
                    vec![GlobalStream {
                        bytes: read_bytes,
                        run_bytes: (read_bytes / est_columns.max(1)) as usize,
                        operand_bytes: Some(total_read),
                    }],
                    vec![GlobalStream {
                        bytes: est_columns * k * out_elem_bytes,
                        run_bytes: (k * out_elem_bytes) as usize,
                        operand_bytes: Some(total_write),
                    }],
                ));
            },
        )
    }

    /// Prepares a unit-scope page-index composition `stage` on `hw` under unit `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when any extent is zero, entry/block counts overflow `u32`, or the
    /// launch grid or `contract` declines.
    pub fn prepare_unit_index_compose(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &UnitIndexComposeSpecs,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let entries = specs.entry_count();
        if entries == 0 || specs.blocks_per_page_count == 0 {
            return Err(INDEX_COMPOSE_EMPTY);
        }
        if u32::try_from(entries).is_err() || u32::try_from(specs.blocks_per_page_count).is_err() {
            return Err(INDEX_COMPOSE_UNCOUNTED);
        }
        let microkernel = UnitIndexComposeMicrokernel::best(
            hw,
            &(),
            &UnitIndexComposeMicrokernelSettings::DEFAULT,
        )?;
        finalize_unit_1d_helper(
            hw,
            stage,
            settings,
            contract,
            include_estimate,
            entries,
            size_of::<u32>(),
            MicrokernelNode::Map(MapMicrokernel::UnitIndexCompose(microkernel)),
            |grid, estimate| {
                microkernel.estimate(&(), &(), grid.planes(), estimate);
                estimate.demand = Some(Work {
                    bytes: 3 * entries * size_of::<u32>(),
                    compute_ops: 4 * entries,
                });
            },
        )
    }

    /// Prepares a unit-scope strided floating-point cast `stage` on `hw` under unit `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the element count is zero or overflows `u32`, or the launch grid
    /// or `contract` declines.
    pub fn prepare_unit_strided_cast(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &UnitStridedCastSpecs,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.element_count == 0 {
            return Err(STRIDED_CAST_EMPTY);
        }
        if u32::try_from(specs.element_count).is_err() {
            return Err(STRIDED_CAST_UNCOUNTED);
        }
        let microkernel = UnitStridedCastMicrokernel::best(
            hw,
            &(),
            &UnitStridedCastMicrokernelSettings::DEFAULT,
        )?;
        finalize_unit_1d_helper(
            hw,
            stage,
            settings,
            contract,
            include_estimate,
            specs.element_count,
            specs.dst_elem.size().max(1),
            MicrokernelNode::Map(MapMicrokernel::UnitStridedCast(microkernel)),
            |grid, estimate| {
                microkernel.estimate(&(), &(), grid.planes(), estimate);
                estimate.demand = Some(Work {
                    bytes: specs.element_count * (specs.src_elem.size() + specs.dst_elem.size()),
                    compute_ops: specs.element_count,
                });
            },
        )
    }

    /// Prepares a plane-scope 1- or 2-buffer copy-cast `stage` on `hw` under plane `settings`.
    ///
    /// Partitioning omits any unused head-group axis so every launched plane copies active rows
    /// with zero idle planes.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when any column extent is zero or the launch grid or `contract`
    /// declines.
    pub fn prepare_plane_copy_cast(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &PlaneCopyCastSpecs,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.total_rows() == 0 {
            return Err(cubek_microkernel::map::plane::COPY_CAST_NO_EXTENT);
        }
        let col1 = specs
            .paired
            .filter(|pair1| pair1.col_dim != specs.primary.col_dim)
            .map(|pair1| (pair1.col_dim, pair1.col_extent_count));
        let item = PlaneCopyCastWorkItem {
            row_dim: specs.row_dim,
            col0_dim: specs.primary.col_dim,
            col0_extent_count: specs.primary.col_extent_count,
            col1,
        };
        let mk_settings = settings
            .copy_cast()
            .map_or(PlaneCopyCastMicrokernelSettings::DEFAULT, |s| s.microkernel);
        let microkernel = PlaneCopyCastMicrokernel::best(hw, &item, &mk_settings)?;
        let planes_per_cube = (settings.planes_per_cube_count as usize).max(1);
        let partitioning = StageExtractor::row_plane_partitioning(
            specs.work_space(),
            microkernel.tiling(&item),
            specs.row_dim,
            &specs.outer_dims,
            planes_per_cube,
        );
        let extractor = StageExtractor::new(stage);
        let (w0, w1) = settle_copy_cast_widths(hw, &extractor, specs, &microkernel, &partitioning);
        let resources = CubeResources {
            plane_width: UnitCompositionSettings::clamped_dispatch_plane(hw),
            shared_memory: 0,
        };
        let grid = StageExtractor::grid_for_contract(hw, &partitioning, resources, contract)?;
        let total_rows = specs.total_rows();
        let out_elems0 = total_rows.saturating_mul(specs.primary.col_extent_count);
        let out_elems1 = specs
            .paired
            .map_or(0, |p| total_rows.saturating_mul(p.col_extent_count));
        let cube_rows = partitioning
            .box_of(ComputeScope::Plane)
            .extent(specs.row_dim)
            .saturating_mul(planes_per_cube) as u64;
        let dynamic_dims: Vec<Dimension> = stage
            .problem
            .dynamic_dims()
            .iter()
            .copied()
            .filter(|&dim| partitioning.space().contains(dim))
            .collect();
        let meta = StageBlueprintMeta {
            operand_widths: Some([w0, w1, w0]),
            ..StageBlueprintMeta::default()
        };
        extractor.finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            StageLaunch {
                scope: Scope::Plane,
                partitioning,
                resources,
                lane_count: w0,
                output_element_count: out_elems0.saturating_add(out_elems1),
                out_elem_size_bytes: specs.primary.dst_elem.size().max(1),
                supports_sink: true,
                workspace_layout: None,
            },
            &dynamic_dims,
            MicrokernelNode::Map(MapMicrokernel::PlaneCopyCast(microkernel)),
            meta,
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
                populate_copy_cast_estimate(specs, cube_rows, out_elems0, out_elems1, estimate);
            },
        )
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared 1-D unit helper finalizer"
)]
fn finalize_unit_1d_helper(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &UnitCompositionSettings,
    contract: Option<&SinkContract>,
    include_estimate: bool,
    count: usize,
    out_elem_size_bytes: usize,
    node: MicrokernelNode,
    estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
) -> Result<PreparedStage, Decline> {
    let (cube, resources) = capped_unit_cube(hw, settings.units_per_cube_count);
    let partitioning = StageExtractor::unit_partitioning(
        Space::new(&[(HELPER_1D_DIM, count)]),
        &[(HELPER_1D_DIM, 1)],
        &[HELPER_1D_DIM],
        cube,
    );
    let cubes = partitioning.cube_count_for(&hw.properties.hardware);
    let extra = contract.map_or(0, |c| c.extra_shared_memory_bytes);
    let grid = Grid::with_cube_count(
        hw,
        &partitioning,
        CubeResources {
            shared_memory: resources.shared_memory.saturating_add(extra),
            ..resources
        },
        cubes,
    )?;
    let compiled = partitioning.clone().all_dynamic();
    let meta = StageBlueprintMeta {
        compiled_partitioning: Some(compiled),
        ..StageBlueprintMeta::default()
    };
    StageExtractor::new(stage).finalize_prepared_grid(
        hw,
        contract,
        include_estimate,
        grid,
        StageLaunch {
            scope: Scope::Unit,
            partitioning,
            resources,
            lane_count: 1,
            output_element_count: count,
            out_elem_size_bytes,
            supports_sink: false,
            workspace_layout: None,
        },
        &[HELPER_1D_DIM],
        node,
        meta,
        estimate_fn,
    )
}

fn apply_copy_cast_pair_vectorization(
    extractor: &StageExtractor<'_>,
    vectorization: &mut Vectorization<PlaneCopyCastOperand>,
    partitioning: &Partitioning,
    pair: CopyCastBufferPair,
    src_op: PlaneCopyCastOperand,
    dst_op: PlaneCopyCastOperand,
) {
    extractor.apply_optional_binding_alignment(
        vectorization,
        src_op,
        pair.src_id,
        pair.src_elem.size(),
    );
    extractor.apply_optional_binding_alignment(
        vectorization,
        dst_op,
        pair.dst_id,
        pair.dst_elem.size(),
    );
    StageExtractor::apply_overhang_masks(
        vectorization,
        partitioning,
        pair.col_dim,
        &[src_op, dst_op],
    );
}

fn settle_copy_cast_widths(
    hw: &Hardware,
    extractor: &StageExtractor<'_>,
    specs: &PlaneCopyCastSpecs,
    microkernel: &PlaneCopyCastMicrokernel,
    partitioning: &Partitioning,
) -> (usize, usize) {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&(), &mut vectorization);
    apply_copy_cast_pair_vectorization(
        extractor,
        &mut vectorization,
        partitioning,
        specs.primary,
        PlaneCopyCastOperand::Src0,
        PlaneCopyCastOperand::Dst0,
    );
    if let Some(pair1) = specs.paired {
        apply_copy_cast_pair_vectorization(
            extractor,
            &mut vectorization,
            partitioning,
            pair1,
            PlaneCopyCastOperand::Src1,
            PlaneCopyCastOperand::Dst1,
        );
    }
    let w0 = copy_cast_pair_width(
        hw,
        &vectorization,
        specs.primary,
        PlaneCopyCastOperand::Src0,
        PlaneCopyCastOperand::Dst0,
    );
    let w1 = specs.paired.map_or(0, |pair1| {
        copy_cast_pair_width(
            hw,
            &vectorization,
            pair1,
            PlaneCopyCastOperand::Src1,
            PlaneCopyCastOperand::Dst1,
        )
    });
    (w0, w1)
}

fn copy_cast_pair_width(
    hw: &Hardware,
    vectorization: &Vectorization<PlaneCopyCastOperand>,
    pair: CopyCastBufferPair,
    src_op: PlaneCopyCastOperand,
    dst_op: PlaneCopyCastOperand,
) -> usize {
    let src_ceiling = hw.vector_ceiling(pair.src_elem);
    let dst_ceiling = hw.vector_ceiling(pair.dst_elem);
    vectorization.width(src_op, |op| match op == src_op {
        true => src_ceiling,
        false if op == dst_op => dst_ceiling,
        false => 1,
    })
}

fn copy_cast_pair_streams(
    pair: CopyCastBufferPair,
    cube_rows: u64,
) -> (GlobalStream, GlobalStream, u64) {
    let cols = pair.col_extent_count;
    let src_size = pair.src_elem.size();
    let dst_size = pair.dst_elem.size();
    (
        GlobalStream::new(cube_rows * cols as u64 * src_size as u64, cols * src_size),
        GlobalStream::new(cube_rows * cols as u64 * dst_size as u64, cols * dst_size),
        cube_rows * cols as u64,
    )
}

fn populate_copy_cast_estimate(
    specs: &PlaneCopyCastSpecs,
    cube_rows: u64,
    out_elems0: usize,
    out_elems1: usize,
    estimate: &mut KernelEstimate,
) {
    let (r0, w0, ops0) = copy_cast_pair_streams(specs.primary, cube_rows);
    let mut total_bytes =
        out_elems0 * (specs.primary.src_elem.size() + specs.primary.dst_elem.size());
    let mut reads = vec![r0];
    let mut writes = vec![w0];
    let mut cube_ops = ops0;
    if let Some(pair1) = specs.paired {
        let (r1, w1, ops1) = copy_cast_pair_streams(pair1, cube_rows);
        total_bytes += out_elems1 * (pair1.src_elem.size() + pair1.dst_elem.size());
        reads.push(r1);
        writes.push(w1);
        cube_ops += ops1;
    }
    estimate.demand = Some(Work {
        bytes: total_bytes,
        compute_ops: out_elems0.saturating_add(out_elems1),
    });
    estimate.staging = Some(RowStorePreparer::cube_staging_plain(
        cube_ops as f64,
        reads,
        writes,
    ));
}

/// Extracted geometry and bindings for a plane-scope packed block-scaled tile-cast (`MapOp::Cast`)
/// stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneTileCastSpecs {
    /// Contraction/inner dimension extent (`K`).
    pub k: usize,
    /// Column extent (`N`).
    pub n: usize,
    /// Packed source binding specification.
    pub in_binding: OperandBindingSpec,
    /// Decoded float output binding specification.
    pub out_binding: OperandBindingSpec,
}

impl PlaneTileCastSpecs {
    /// Structurally extracts a single-node 2-D packed `MapOp::Cast` stage over `(K, N)`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single-input, single-output packed
    /// `MapOp::Cast` stage over `(K, N)` writing a plain output.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_PLANE_TILE_CAST)?;
        let (in_id, out_id) = require_cast_unary(node, UNSUPPORTED_PLANE_TILE_CAST)?;
        let in_op = extractor.extract_operand(in_id, UNSUPPORTED_PLANE_TILE_CAST)?;
        let out_op = extractor.extract_operand(out_id, UNSUPPORTED_PLANE_TILE_CAST)?;
        if !in_op.is_direct_projection()
            || !out_op.is_direct_projection()
            || in_op.spec.roles != ColumnRoles::Single
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_PLANE_TILE_CAST,
            });
        }
        let in_binding = *in_op.binding_or(UNSUPPORTED_PLANE_TILE_CAST)?;
        if in_op.is_native_store() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_PLANE_TILE_CAST,
            });
        }
        let out_binding = *out_op.native_binding(UNSUPPORTED_PLANE_TILE_CAST)?;
        let space = stage.problem.space();
        if !space.contains(K)
            || !space.contains(N)
            || !in_op.spec.dims.contains(&K)
            || !in_op.spec.dims.contains(&N)
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_PLANE_TILE_CAST,
            });
        }
        Ok(Self {
            k: space.extent(K),
            n: space.extent(N),
            in_binding,
            out_binding,
        })
    }
}

impl PlaneTileCastSpecs {
    fn resolve_problem(&self, hw: &Hardware) -> Result<TiledContractProblem, Decline> {
        let out_elem = self.out_binding.storage_elem;
        let lined_dim = self
            .in_binding
            .inner_dim
            .or_else(|| Operand::dimension_of(&self.in_binding.scheme, [K, N]))
            .or_else(|| Operand::dimension_of(&self.in_binding.scheme, [N, K]))
            .unwrap_or(K);
        let operand = Operand::of_scheme(&self.in_binding.scheme, lined_dim, [K, N])
            .or_else(|| Operand::of_scheme(&self.in_binding.scheme, lined_dim, [N, K]))
            .ok_or(Decline::Unserved {
                why: UNSUPPORTED_PLANE_TILE_CAST,
            })?;
        let operand = self.in_binding.tile_order.map_or(Ok(operand), |order| {
            operand
                .in_tile_order(order, N, hw.load_values(PACKED_WORD))
                .ok_or(Decline::Unserved {
                    why: UNSUPPORTED_PLANE_TILE_CAST,
                })
        })?;
        let packing = Packing {
            operand,
            scheme: self.in_binding.scheme,
        };
        let mut rhs_input = StoredInput::packed(packing, out_elem);
        if self.in_binding.outer_scale_spread != OuterScaleSpread::Absent {
            rhs_input.outer_spread = self.in_binding.outer_scale_spread;
        }
        let lhs_align = ElemAlignment::dense_rows(self.k);
        let out_align = self.out_binding.placement.elem_alignment;
        let out_buffer_align = self.out_binding.buffer_alignment.unwrap_or(out_align);
        let elem_alignments = MatmulOperands {
            lhs: lhs_align,
            rhs: ElemAlignment::ONE,
            out: out_align,
        };
        let buffer_alignments = MatmulOperands {
            lhs: lhs_align,
            rhs: ElemAlignment::ONE,
            out: out_buffer_align,
        };
        let start_bytes = MatmulOperands {
            lhs: 0,
            rhs: 0,
            out: self.out_binding.placement.start_bytes,
        };
        Ok(TiledContractProblem {
            batches: Vec::new(),
            stated_rows: 1,
            n: self.n,
            k: self.k,
            elements: MatmulOperands {
                lhs: out_elem,
                rhs: PACKED_FLOAT_ELEM,
                out: out_elem,
            },
            sum_elem: cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32),
            batches_held: MatmulOperands::all(1),
            elem_alignments,
            buffer_alignments,
            start_bytes,
            layouts: MatmulOperands {
                lhs: MatmulLayout::Row,
                rhs: MatmulLayout::of_packing(
                    &packing,
                    cubek_microkernel::matmul::MatmulOperand::Rhs,
                ),
                out: MatmulLayout::Row,
            },
            stored_tiles: MatmulOperands::all(None),
            destination: MatmulDestination::Buffer,
            inputs: MatmulOperands {
                lhs: StoredInput::plain(out_elem),
                rhs: rhs_input,
                out: StoredInput::plain(out_elem),
            },
            index: None,
            roles: ColumnRoles::Single,
            reading: MatmulReading::AsStored,
            static_dims: InlineDims::default(),
            epilogue: None,
        })
    }
}

fn capped_unit_cube(hw: &Hardware, target_units: u32) -> (UnitCube, CubeResources) {
    let limits = &hw.properties.hardware;
    let plane_width = UnitCompositionSettings::clamped_dispatch_plane(hw);
    let max_planes = (limits.max_units_per_cube / plane_width)
        .min(limits.max_cube_dim.1)
        .max(1) as usize;
    let cube = UnitCube {
        plane_unit_count: plane_width as usize,
        plane_count: (target_units as usize)
            .max(1)
            .div_ceil(plane_width as usize)
            .min(max_planes),
    };
    let resources = CubeResources {
        plane_width,
        shared_memory: 0,
    };
    (cube, resources)
}

fn unit_1d_partitioning(
    hw: &Hardware,
    settings: &UnitCompositionSettings,
    dim: Dimension,
    extent: usize,
    explicit_leaf: Option<usize>,
) -> (usize, Partitioning) {
    let plane_width = UnitCompositionSettings::clamped_dispatch_plane(hw) as usize;
    let max_planes = hw.full_cube_planes().max(1);
    let plane_count = (settings.units_per_cube_count as usize)
        .div_ceil(plane_width)
        .clamp(1, max_planes);
    let leaf_len = explicit_leaf.unwrap_or_else(|| {
        let units_per_cube = plane_width.saturating_mul(plane_count).max(1);
        let max_cubes_x = hw.properties.hardware.max_cube_count.0.max(1) as usize;
        let max_units_x = max_cubes_x.saturating_mul(units_per_cube).max(1);
        extent.div_ceil(max_units_x).max(1)
    });
    let partitioning = StageExtractor::unit_partitioning(
        Space::new(&[(dim, extent)]),
        &[(dim, leaf_len)],
        &[dim],
        UnitCube {
            plane_unit_count: plane_width,
            plane_count,
        },
    );
    (plane_width, partitioning)
}

fn classify_quantize_nodes(
    nodes: &[ProblemNode],
) -> Result<
    (
        &ProblemNode,
        cubecl::quant::scheme::QuantScheme,
        &ProblemNode,
        Option<&ProblemNode>,
    ),
    Decline,
> {
    let mut quant_node = None;
    let mut scale_node = None;
    let mut coarser_node = None;
    for node in nodes {
        match node.problem.as_map() {
            Some(MapOp::QuantizeTo { target_scheme }) if quant_node.is_none() => {
                quant_node = Some((node, target_scheme));
            }
            Some(MapOp::RoundScaleUp) if scale_node.is_none() => {
                scale_node = Some(node);
            }
            Some(MapOp::Identity) if coarser_node.is_none() => {
                coarser_node = Some(node);
            }
            _ => {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_UNIT_CODEC,
                });
            }
        }
    }
    let (Some((q_node, scheme)), Some(s_node)) = (quant_node, scale_node) else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNIT_CODEC,
        });
    };
    Ok((q_node, scheme, s_node, coarser_node))
}

fn extract_unit_quantize(stage: &StagePlan) -> Result<UnitCodecSpecs, Decline> {
    let extractor = StageExtractor::new(stage);
    let nodes = stage.problem.nodes();
    if nodes.len() != 2 && nodes.len() != 3 {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNIT_CODEC,
        });
    }
    let (q_node, scheme, s_node, coarser_node) = classify_quantize_nodes(nodes)?;
    QuantCodecKind::admits_scheme(scheme)?;
    let level_count = scheme.levels().count();
    let has_coarser = level_count == 2;
    if (level_count != 1 && !has_coarser)
        || q_node.inputs.len() != usize::from(has_coarser) + 2
        || coarser_node.is_some() != has_coarser
        || stage.problem.outputs().len() != nodes.len()
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNIT_CODEC,
        });
    }
    let (q_out, (s_in, s_out)) =
        q_node
            .sole_output()
            .zip(s_node.unary_io())
            .ok_or(Decline::Unserved {
                why: UNSUPPORTED_UNIT_CODEC,
            })?;
    let (x_id, scale_in_id) = (q_node.inputs[0], q_node.inputs[1]);
    if s_in != scale_in_id {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNIT_CODEC,
        });
    }
    let q_op = extractor.extract_operand(q_out, UNSUPPORTED_UNIT_CODEC)?;
    let [work_dim] = require_rank_dims(&q_op, UNSUPPORTED_UNIT_CODEC)?;
    let q_binding = q_op.binding_or(UNSUPPORTED_UNIT_CODEC)?;
    if q_binding.scheme != scheme {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNIT_CODEC,
        });
    }
    let x_op = extractor.extract_operand(x_id, UNSUPPORTED_UNIT_CODEC)?;
    x_op.require_dims(&[work_dim], UNSUPPORTED_UNIT_CODEC)?;
    let x_binding = x_op.binding_or(UNSUPPORTED_UNIT_CODEC)?;
    let element = RowStorePreparer::require_float(x_binding.storage_elem, UNSUPPORTED_UNIT_CODEC)?;
    extractor.operand_with_dims(scale_in_id, &[work_dim], UNSUPPORTED_UNIT_CODEC)?;
    extractor.operand_with_dims(s_out, &[work_dim], UNSUPPORTED_UNIT_CODEC)?;
    if !stage.problem.outputs().contains(&q_out) || !stage.problem.outputs().contains(&s_out) {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNIT_CODEC,
        });
    }
    if let Some(c_node) = coarser_node {
        validate_coarser_node(stage, &extractor, c_node, q_node.inputs[2], work_dim)?;
    }
    Ok(UnitCodecSpecs {
        codec: QuantCodecKind::Quantize {
            scheme,
            has_coarser,
        },
        work_dim,
        work_items: stage.problem.space().extent(work_dim),
        element,
        out_elem_size_bytes: q_binding.storage_elem.size().max(1),
    })
}

fn validate_coarser_node(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    c_node: &ProblemNode,
    coarser_in_id: TensorId,
    work_dim: Dimension,
) -> Result<(), Decline> {
    let (c_in, c_out) = c_node.unary_io().ok_or(Decline::Unserved {
        why: UNSUPPORTED_UNIT_CODEC,
    })?;
    if c_in != coarser_in_id || !stage.problem.outputs().contains(&c_out) {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNIT_CODEC,
        });
    }
    extractor.operand_with_dims(coarser_in_id, &[work_dim], UNSUPPORTED_UNIT_CODEC)?;
    extractor.operand_with_dims(c_out, &[work_dim], UNSUPPORTED_UNIT_CODEC)?;
    Ok(())
}

fn extract_unit_dequantize(stage: &StagePlan) -> Result<UnitCodecSpecs, Decline> {
    let extractor = StageExtractor::new(stage);
    let node = extractor.single_node(UNSUPPORTED_UNIT_CODEC)?;
    let out_id = node
        .problem
        .as_map()
        .filter(|&op| op == MapOp::Cast)
        .and_then(|_| node.sole_output())
        .ok_or(Decline::Unserved {
            why: UNSUPPORTED_UNIT_CODEC,
        })?;
    if !stage.problem.has_only_output(out_id) || (node.inputs.len() != 2 && node.inputs.len() != 3)
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNIT_CODEC,
        });
    }
    let out_op = extractor.extract_operand(out_id, UNSUPPORTED_UNIT_CODEC)?;
    let [work_dim] = require_rank_dims(&out_op, UNSUPPORTED_UNIT_CODEC)?;
    let out_binding = out_op.binding_or(UNSUPPORTED_UNIT_CODEC)?;
    let element =
        RowStorePreparer::require_float(out_binding.storage_elem, UNSUPPORTED_UNIT_CODEC)?;
    let q_op = extractor.extract_operand(node.inputs[0], UNSUPPORTED_UNIT_CODEC)?;
    q_op.require_dims(&[work_dim], UNSUPPORTED_UNIT_CODEC)?;
    let q_binding = q_op.binding_or(UNSUPPORTED_UNIT_CODEC)?;
    QuantCodecKind::admits_scheme(q_binding.scheme)?;
    let expected_levels = node.inputs.len() - 1;
    if q_binding.scheme.levels().count() != expected_levels {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNIT_CODEC,
        });
    }
    for &scale_id in &node.inputs[1..] {
        let scale_op = extractor.extract_operand(scale_id, UNSUPPORTED_UNIT_CODEC)?;
        scale_op.require_dims(&[work_dim], UNSUPPORTED_UNIT_CODEC)?;
        scale_op.binding_or(UNSUPPORTED_UNIT_CODEC)?;
    }
    Ok(UnitCodecSpecs {
        codec: QuantCodecKind::Dequantize {
            scheme: q_binding.scheme,
            has_coarser: expected_levels == 2,
        },
        work_dim,
        work_items: stage.problem.space().extent(work_dim),
        element,
        out_elem_size_bytes: element.size().max(1),
    })
}

fn extract_float_element(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    out_elem: ElemType,
) -> Result<(ElemType, Vec<TensorId>), Decline> {
    let mut tensor_count = 0usize;
    let mut scalars: Vec<TensorId> = Vec::new();
    let mut shared: Option<ElemType> = None;
    for &id in stage.problem.inputs() {
        let operand = extractor.extract_operand(id, UNSUPPORTED_POINTWISE)?;
        if operand.non_scalar_dims(UNSUPPORTED_POINTWISE).is_err() {
            if scalars.len() >= MAX_MAP_SCALAR_COUNT {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_POINTWISE,
                });
            }
            scalars.push(id);
            continue;
        }
        tensor_count += 1;
        if tensor_count > MAX_MAP_TILE_OPERAND_COUNT {
            return Err(Decline::Unserved {
                why: TOO_MANY_INPUT_VIEWS,
            });
        }
        let binding = operand.binding_or(UNSUPPORTED_POINTWISE)?;
        let elem = RowStorePreparer::require_float(binding.storage_elem, NON_FLOAT_ELEMENT)?;
        if shared.is_some_and(|prev| prev != elem) {
            return Err(Decline::Unserved {
                why: INPUT_ELEMENT_MISMATCH,
            });
        }
        shared = Some(elem);
    }
    let elem = shared.map_or_else(
        || RowStorePreparer::require_float(out_elem, NON_FLOAT_ELEMENT),
        Ok,
    )?;
    scalars.sort_by_key(|id| id.index());
    Ok((elem, scalars))
}

struct ProgramCompiler<'a> {
    stage: &'a StagePlan,
    extractor: &'a StageExtractor<'a>,
    out_dims: &'a [Dimension],
    scalars: &'a [TensorId],
    store: RowStore,
    used_scalars: [bool; MAX_MAP_SCALAR_COUNT],
    inputs: [MapInputView; MAX_MAP_INPUT_COUNT],
    input_count: usize,
    steps: [MapStep; MAX_MAP_STEP_COUNT],
    step_count: usize,
    /// Unique restricted role dimensions and their extents, preserved in first-seen order.
    /// Arrival Usage and Membership Usage.
    restricted_dims: Vec<(Dimension, usize)>,
    /// Mapping from graph tensor ids to compiled map operands.
    /// Keyed Usage and Arrival Usage.
    values: Vec<(TensorId, MapOperand)>,
}

impl<'a> ProgramCompiler<'a> {
    fn compile_node(&mut self, node: &ProblemNode) -> Result<(), Decline> {
        let op = node.problem.as_map().ok_or(Decline::Unserved {
            why: UNSUPPORTED_POINTWISE,
        })?;
        let dst_id = node.sole_output().ok_or(Decline::Unserved {
            why: UNSUPPORTED_POINTWISE,
        })?;
        let dst_spec = self
            .extractor
            .extract_operand(dst_id, UNSUPPORTED_POINTWISE)?
            .spec;
        let dims_ok = match op {
            MapOp::ConstF32(_) => dst_spec.dims.is_empty() || dst_spec.dims == self.out_dims,
            _ => dst_spec.dims == self.out_dims,
        };
        if !dims_ok {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            });
        }
        if let MapOp::Restrict { dim, index } = op {
            return self.compile_restrict(node, dim, index, dst_id);
        }
        let step =
            RowStorePreparer::compile_map_step(op, &node.inputs, UNSUPPORTED_POINTWISE, |id| {
                self.resolve_operand(id)
            })?;
        let step_idx = RowStorePreparer::push_map_step(
            &mut self.steps,
            &mut self.step_count,
            step,
            TOO_MANY_STEPS,
        )?;
        self.values.push((dst_id, MapOperand::Step(step_idx)));
        Ok(())
    }

    fn compile_restrict(
        &mut self,
        node: &ProblemNode,
        dim: Dimension,
        index: usize,
        dst_id: TensorId,
    ) -> Result<(), Decline> {
        let [src_id] = *node.inputs.as_slice() else {
            return Err(Decline::Unserved {
                why: INVALID_RESTRICT,
            });
        };
        let operand_index = self.external_tensor_input_index(src_id)?;
        let src = self
            .extractor
            .extract_operand(src_id, INVALID_RESTRICT)?
            .spec;
        let extent = self.stage.problem.space().extent(dim);
        if !self.is_valid_restrict(&src.dims, dim, index, extent) {
            return Err(Decline::Unserved {
                why: INVALID_RESTRICT,
            });
        }
        if !self.restricted_dims.iter().any(|&(d, _)| d == dim) {
            self.restricted_dims.push((dim, extent));
        }
        let view_idx = self.register_view(MapInputView {
            operand_index,
            restricted_dim: Some((dim, index)),
        })?;
        self.values.push((dst_id, MapOperand::Input(view_idx)));
        Ok(())
    }

    fn is_valid_restrict(
        &self,
        src_dims: &[Dimension],
        dim: Dimension,
        index: usize,
        extent: usize,
    ) -> bool {
        let collides = self.store.rows_dimensions(1).iter().any(|&(d, _)| d == dim)
            || self
                .store
                .width_dimensions(self.store.owner_run_step())
                .iter()
                .any(|&(d, _)| d == dim);
        !self.out_dims.contains(&dim)
            && !collides
            && src_dims.contains(&dim)
            && index < extent
            && src_dims
                .iter()
                .copied()
                .filter(|&d| d != dim)
                .eq(self.out_dims.iter().copied())
    }

    fn resolve_operand(&mut self, id: TensorId) -> Result<MapOperand, Decline> {
        if let Ok(operand) =
            RowStorePreparer::lookup_map_operand(&self.values, id, UNSUPPORTED_POINTWISE)
        {
            return Ok(operand);
        }
        if let Some(s_idx) = self.scalars.iter().position(|&tid| tid == id) {
            self.used_scalars[s_idx] = true;
            return Ok(MapOperand::Scalar(s_idx as u8));
        }
        let operand_index = self.external_tensor_input_index(id)?;
        self.extractor
            .operand_with_dims(id, self.out_dims, UNSUPPORTED_POINTWISE)?;
        let view_idx = self.register_view(MapInputView {
            operand_index,
            restricted_dim: None,
        })?;
        let operand = MapOperand::Input(view_idx);
        self.values.push((id, operand));
        Ok(operand)
    }

    fn external_tensor_input_index(&self, id: TensorId) -> Result<u8, Decline> {
        self.stage
            .problem
            .inputs()
            .iter()
            .copied()
            .filter(|candidate| !self.scalars.contains(candidate))
            .position(|candidate| candidate == id)
            .and_then(|index| u8::try_from(index).ok())
            .ok_or(Decline::Unserved {
                why: UNSUPPORTED_POINTWISE,
            })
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
                why: TOO_MANY_INPUT_VIEWS,
            });
        }
        let idx = self.input_count as u8;
        self.inputs[self.input_count] = view;
        self.input_count += 1;
        Ok(idx)
    }
}

fn compile_program(
    stage: &StagePlan,
    extractor: &StageExtractor<'_>,
    out_dims: &[Dimension],
    out_id: TensorId,
    scalars: &[TensorId],
    store: RowStore,
) -> Result<(MapProgram, Vec<(Dimension, usize)>), Decline> {
    let mut compiler = ProgramCompiler {
        stage,
        extractor,
        out_dims,
        scalars,
        store,
        used_scalars: [false; MAX_MAP_SCALAR_COUNT],
        inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        input_count: 0,
        steps: [MapStep::UNUSED; MAX_MAP_STEP_COUNT],
        step_count: 0,
        restricted_dims: Vec::new(),
        values: Vec::new(),
    };
    for node in stage.problem.nodes() {
        compiler.compile_node(node)?;
    }
    let target = compiler.resolve_operand(out_id)?;
    if !compiler.used_scalars[..scalars.len()].iter().all(|&u| u) {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_POINTWISE,
        });
    }
    let program = RowStorePreparer::finish_map_program(
        compiler.input_count,
        compiler.inputs,
        compiler.steps,
        compiler.step_count,
        target,
        scalars.len(),
        TOO_MANY_STEPS,
        UNSUPPORTED_POINTWISE,
    )?;
    if !program.has_valid_bounds() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_POINTWISE,
        });
    }
    Ok((program, compiler.restricted_dims))
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Space;
    use cubek_microkernel::map::{MapOperand, MapStepOp};
    use cubek_microkernel::row_store::RowStore;
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_std::operand::OperandBindingSpec;

    use crate::plan::ExecutionPlan;
    use crate::planning::{MapMicrokernel, MicrokernelNode};
    use crate::prepare::StagePreparer;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::settings::{CubeCompositionSettings, ScopeSettings};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn non_swiglu_multi_op_pointwise_compiles_and_prepares_to_cube_map() {
        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 16), (K, 512)]));
        let a = pc.input(&[M, K]);
        let b = pc.input(&[M, K]);
        let sum = pc.map(MapOp::Add, &[a, b]);
        let act = pc.map(MapOp::Silu, &[sum]);
        let out = pc.map(MapOp::Mul, &[act, b]);
        pc.output(out).dynamic(&[M]);

        let bindings = [
            OperandBindingSpec::plain(a, F16),
            OperandBindingSpec::plain(b, F16),
            OperandBindingSpec::plain(out, F16),
        ];
        let plan = ExecutionPlan::plan(&h100, pc, &bindings).expect("multi-op map compiles");
        assert_eq!(plan.stages().len(), 1);
        let stage = &plan.stages()[0];
        assert!(stage.problem.is_pointwise());

        let preparer = StagePreparer::new();
        assert!(
            preparer
                .all_settings(&h100, stage)
                .iter()
                .any(|s| matches!(s, ScopeSettings::Cube(_)))
        );
        let prepared = preparer
            .prepare(
                &h100,
                stage,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("multi-op map prepares");

        let Some(MicrokernelNode::Map(MapMicrokernel::Cube { microkernel, store })) =
            prepared.blueprint.node_at(0)
        else {
            panic!("expected MapMicrokernel::Cube");
        };
        assert_eq!(*store, RowStore::Plain);
        let program = microkernel.program();
        assert_eq!(program.input_count, 2);
        assert_eq!(program.distinct_operand_count(), 2);
        assert_eq!(program.step_count, 3);
        assert_eq!(program.steps[0].op, MapStepOp::Add);
        assert_eq!(program.steps[1].op, MapStepOp::Silu);
        assert_eq!(program.steps[2].op, MapStepOp::Mul);
        assert_eq!(program.steps[2].lhs, MapOperand::Step(1));
        assert_eq!(program.steps[2].rhs, MapOperand::Input(1));
        assert_eq!(program.output_step_index, 2);
        assert!(
            prepared
                .estimate
                .as_ref()
                .is_some_and(|e| e.staging.is_some())
        );
    }

    #[test]
    fn relu_mul_pointwise_prepares_to_cube_map() {
        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 8), (K, 256)]));
        let x = pc.input(&[M, K]);
        let y = pc.input(&[M, K]);
        let out = pc.map(MapOp::ReluMul, &[x, y]);
        pc.output(out).dynamic(&[M]);

        let bindings = [
            OperandBindingSpec::plain(x, F32),
            OperandBindingSpec::plain(y, F32),
            OperandBindingSpec::plain(out, F32),
        ];
        let plan = ExecutionPlan::plan(&h100, pc, &bindings).expect("relu_mul compiles");
        let stage = &plan.stages()[0];
        let prepared = StagePreparer::new()
            .prepare(
                &h100,
                stage,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("relu_mul prepares");
        let Some(MicrokernelNode::Map(MapMicrokernel::Cube { microkernel, .. })) =
            prepared.blueprint.node_at(0)
        else {
            panic!("expected MapMicrokernel::Cube");
        };
        assert_eq!(microkernel.program().step_count, 1);
        assert_eq!(microkernel.program().steps[0].op, MapStepOp::ReluMul);
    }

    #[test]
    fn restricted_gated_pointwise_prepares_on_cube_and_declines_encoded_without_planes() {
        use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
        use cubek_std::matmul_dimensions::S;
        use cubek_std::operand::TensorId;

        let build = |rows: usize, dim: usize| {
            let mut pc = ProblemComposition::new(Space::new(&[(M, rows), (S, 2), (K, dim)]));
            let input = pc.input(&[M, S, K]);
            let gate = pc.restrict(input, S, 0);
            let up = pc.restrict(input, S, 1);
            let silu = pc.map(MapOp::Silu, &[gate]);
            let out = pc.map(MapOp::Mul, &[silu, up]);
            pc.output(out).dynamic(&[M]);
            pc
        };
        let bindings = |out_scheme: QuantScheme| {
            let out_elem = match out_scheme.store == QuantStore::Native {
                true => F16,
                false => ElemType::UInt(cubecl::ir::UIntKind::U32),
            };
            [
                OperandBindingSpec::plain(TensorId::new(0), F16),
                OperandBindingSpec::stored(TensorId::new(4), out_elem, out_scheme),
            ]
        };

        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let h100 = devices::h100();
        let plan = ExecutionPlan::plan(&h100, build(8, 512), &bindings(plain))
            .expect("restricted gated map compiles");
        assert_eq!(plan.stages().len(), 1);
        let stage = &plan.stages()[0];
        assert!(stage.problem.is_pointwise());

        let preparer = StagePreparer::new();
        let cube_default = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        assert!(
            preparer
                .all_settings(&h100, stage)
                .iter()
                .any(|s| matches!(s, ScopeSettings::Cube(_)))
        );
        let prepared = preparer
            .prepare(
                &h100,
                stage,
                &cube_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("cube restricted map prepares");
        assert!(matches!(
            prepared.blueprint.node_at(0),
            Some(MicrokernelNode::Map(MapMicrokernel::Cube {
                store: RowStore::Plain,
                ..
            }))
        ));
        assert!(
            prepared
                .estimate
                .as_ref()
                .is_some_and(|e| e.staging.is_some())
        );

        let no_sub = devices::wgpu_no_subgroups();
        let scaled = QuantScheme::fp8_per_row();
        let stage_scaled = ExecutionPlan::plan(&no_sub, build(8, 512), &bindings(scaled))
            .expect("compiles")
            .stages()[0]
            .clone();
        let err = preparer
            .prepare(
                &no_sub,
                &stage_scaled,
                &cube_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect_err("encoded map declines without plane ops");
        assert!(!err.is_broken());
    }

    #[test]
    fn mixed_float_plain_output_extracts_and_non_float_declines_unserved() {
        use cubecl::ir::UIntKind;

        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = pc.input(&[M, K]);
        let out = pc.map(MapOp::Silu, &[x]);
        pc.output(out);
        let stage = ExecutionPlan::plan(
            &h100,
            pc.clone(),
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(out, F32),
            ],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        let specs = super::MapSpecs::extract(&stage).expect("mixed F16 -> F32 map extracts");
        assert_eq!(specs.element, F16);
        assert_eq!(specs.out_element, F32);

        let non_float_stage = ExecutionPlan::plan(
            &h100,
            pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(out, ElemType::UInt(UIntKind::U32)),
            ],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        let err = super::MapSpecs::extract(&non_float_stage)
            .expect_err("non-float plain output declines");
        assert!(!err.is_broken());
    }

    #[test]
    fn restricted_dim_colliding_with_row_store_declines_unserved() {
        use cubecl::tile::Dimension;
        use cubek_microkernel::row_store::WIDTH;

        const R: Dimension = Dimension(0);
        const D: Dimension = Dimension(1);
        const H: Dimension = WIDTH;

        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(R, 4), (H, 2), (D, 128)]));
        let input = pc.input(&[R, H, D]);
        let gate = pc.restrict(input, H, 0);
        let up = pc.restrict(input, H, 1);
        let out = pc.map(MapOp::Mul, &[gate, up]);
        pc.output(out);
        let stage = ExecutionPlan::plan(
            &h100,
            pc,
            &[
                OperandBindingSpec::plain(input, F16),
                OperandBindingSpec::plain(out, F16),
            ],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        let err = super::MapSpecs::extract(&stage)
            .expect_err("restricted dim colliding with RowStore WIDTH must decline");
        assert!(!err.is_broken());
    }

    #[test]
    fn unit_codec_extract_declines_packed_native_and_unsupported_values() {
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
        use cubecl::tile::launch::Decline;

        let h100 = devices::h100();
        let one_level = |value, store| {
            QuantScheme::new(value, store).with_levels([BlockScale::per_tensor(ScaleDtype::F32)])
        };
        for scheme in [
            one_level(QuantValue::Q8S, QuantStore::PackedNative(0)),
            one_level(QuantValue::Q4S, QuantStore::Native),
            one_level(QuantValue::F32, QuantStore::PackedU32(0)),
        ] {
            let mut pc = ProblemComposition::new(Space::new(&[(M, 16)]));
            let x = pc.input(&[M]);
            let s = pc.input(&[M]);
            let q = pc.map(
                MapOp::QuantizeTo {
                    target_scheme: scheme,
                },
                &[x, s],
            );
            let so = pc.map(MapOp::RoundScaleUp, &[s]);
            pc.output(q).output(so);
            let stage = ExecutionPlan::plan(
                &h100,
                pc,
                &[
                    OperandBindingSpec::plain(x, F32),
                    OperandBindingSpec::plain(s, F32),
                    OperandBindingSpec::stored(q, F32, scheme),
                    OperandBindingSpec::plain(so, F32),
                ],
            )
            .expect("plans")
            .stages()[0]
                .clone();
            assert!(matches!(
                super::UnitCodecSpecs::extract(&stage),
                Err(Decline::Unserved { .. })
            ));

            let mut dpc = ProblemComposition::new(Space::new(&[(M, 16)]));
            let dq_in = dpc.input(&[M]);
            let ds = dpc.input(&[M]);
            let dq_out = dpc.map(MapOp::Cast, &[dq_in, ds]);
            dpc.output(dq_out);
            let dstage = ExecutionPlan::plan(
                &h100,
                dpc,
                &[
                    OperandBindingSpec::stored(dq_in, F32, scheme),
                    OperandBindingSpec::plain(ds, F32),
                    OperandBindingSpec::plain(dq_out, F32),
                ],
            )
            .expect("plans")
            .stages()[0]
                .clone();
            assert!(matches!(
                super::UnitCodecSpecs::extract(&dstage),
                Err(Decline::Unserved { .. })
            ));
        }
    }

    #[test]
    fn unit_index_compose_and_strided_cast_prepare_on_featureless_hardware() {
        use crate::settings::UnitCompositionSettings;
        use cubecl::ir::UIntKind;
        use cubecl::tile::Dimension;

        let u32_elem = ElemType::UInt(UIntKind::U32);
        let featureless = devices::lacking_every_feature(devices::m2_pro());
        let cpu_12 = devices::cpu_12();

        const SEQ: Dimension = Dimension(0);
        const SLOT: Dimension = Dimension(1);
        const PAGE: Dimension = Dimension(2);
        let mut pc = ProblemComposition::new(Space::new(&[(SEQ, 3), (SLOT, 5), (PAGE, 2)]));
        let blocks = pc.input(&[SEQ, SLOT]);
        let pages = pc.input(&[SEQ, PAGE]);
        let out = pc.map_into(
            MapOp::ComposePageIndex {
                block_size_count: 4,
            },
            &[blocks, pages],
            &[SEQ, SLOT],
        );
        pc.output(out);
        let stage = ExecutionPlan::plan(
            &featureless,
            pc,
            &[
                OperandBindingSpec::plain(blocks, u32_elem),
                OperandBindingSpec::plain(pages, u32_elem),
                OperandBindingSpec::plain(out, u32_elem),
            ],
        )
        .expect("index compose compiles")
        .stages()[0]
            .clone();
        let preparer = StagePreparer::new();
        let prepared = preparer
            .prepare(
                &cpu_12,
                &stage,
                &ScopeSettings::Unit(UnitCompositionSettings {
                    units_per_cube_count: 256,
                    ..UnitCompositionSettings::DEFAULT
                }),
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("index compose prepares on small cube CPU");
        assert_eq!(prepared.grid.launch.cube_dim.num_elems(), 12);
        assert!(matches!(
            prepared.blueprint.node_at(0),
            Some(MicrokernelNode::Map(MapMicrokernel::UnitIndexCompose(_)))
        ));

        const ELEM: Dimension = Dimension(0);
        let mut cast_pc = ProblemComposition::new(Space::new(&[(ELEM, 105)]));
        let src = cast_pc.input(&[ELEM]);
        let dst = cast_pc.map(MapOp::Cast, &[src]);
        cast_pc.output(dst);
        let cast_stage = ExecutionPlan::plan(
            &featureless,
            cast_pc,
            &[
                OperandBindingSpec::plain(src, F32),
                OperandBindingSpec::plain(dst, F16),
            ],
        )
        .expect("strided cast compiles")
        .stages()[0]
            .clone();
        let cast_prepared = preparer
            .prepare(
                &featureless,
                &cast_stage,
                &ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("strided cast prepares on featureless device");
        assert!(matches!(
            cast_prepared.blueprint.node_at(0),
            Some(MicrokernelNode::Map(MapMicrokernel::UnitStridedCast(_)))
        ));
    }

    #[test]
    fn plane_copy_cast_single_and_paired_omit_unused_group_dimension() {
        use crate::settings::PlaneCompositionSettings;
        use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S};

        let h100 = devices::h100();
        let preparer = StagePreparer::new();
        let plane_default = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);

        // 1-buffer cast: [B, KV, G, Q, D]
        let mut single_pc =
            ProblemComposition::new(Space::new(&[(B, 2), (KV, 4), (G, 2), (Q, 64), (D, 64)]));
        let s_in = single_pc.input(&[B, KV, G, Q, D]);
        let s_out = single_pc.map(MapOp::Cast, &[s_in]);
        single_pc.output(s_out);
        let single_stage = ExecutionPlan::plan(
            &h100,
            single_pc,
            &[
                OperandBindingSpec::plain(s_in, F32),
                OperandBindingSpec::plain(s_out, F16),
            ],
        )
        .expect("1-buffer cast compiles")
        .stages()[0]
            .clone();
        let single_prep = preparer
            .prepare(
                &h100,
                &single_stage,
                &plane_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("1-buffer PlaneCopyCast prepares");
        assert!(matches!(
            single_prep.blueprint.node_at(0),
            Some(MicrokernelNode::Map(MapMicrokernel::PlaneCopyCast(_)))
        ));

        // 2-buffer cast with an unused G dimension in the problem space: partitioning must omit G!
        let mut paired_pc = ProblemComposition::new(Space::new(&[
            (B, 2),
            (KV, 4),
            (G, 8),
            (S, 64),
            (D, 64),
            (DV, 128),
        ]));
        let k_in = paired_pc.input(&[B, KV, S, D]);
        let v_in = paired_pc.input(&[B, KV, S, DV]);
        let k_out = paired_pc.map(MapOp::Cast, &[k_in]);
        let v_out = paired_pc.map(MapOp::Cast, &[v_in]);
        paired_pc.output(k_out).output(v_out);
        let paired_stage = ExecutionPlan::plan(
            &h100,
            paired_pc,
            &[
                OperandBindingSpec::plain(k_in, F32),
                OperandBindingSpec::plain(v_in, F32),
                OperandBindingSpec::plain(k_out, F16),
                OperandBindingSpec::plain(v_out, F16),
            ],
        )
        .expect("2-buffer cast compiles")
        .stages()[0]
            .clone();
        let paired_prep = preparer
            .prepare(
                &h100,
                &paired_stage,
                &plane_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("2-buffer PlaneCopyCast prepares");
        assert!(
            !paired_prep.concrete_space.contains(G),
            "PlaneCopyCast partitioning must omit unused head-group axis G so zero idle planes run"
        );
        assert!(matches!(
            paired_prep.blueprint.node_at(0),
            Some(MicrokernelNode::Map(MapMicrokernel::PlaneCopyCast(_)))
        ));
    }

    #[test]
    fn map_specs_supports_multi_scalar_const_f32_six_tiles_and_mixed_float_ceiling() {
        let h100 = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let t0 = pc.input(&[M, K]);
        let t1 = pc.input(&[M, K]);
        let t2 = pc.input(&[M, K]);
        let t3 = pc.input(&[M, K]);
        let t4 = pc.input(&[M, K]);
        let t5 = pc.input(&[M, K]);
        let s0 = pc.scalar();
        let s1 = pc.scalar();
        let c = pc.map(MapOp::ConstF32(0.5f32.to_bits()), &[]);
        let a = pc.map(MapOp::Add, &[t0, t1]);
        let b = pc.map(MapOp::Add, &[t2, t3]);
        let d = pc.map(MapOp::Add, &[t4, t5]);
        let ab = pc.map(MapOp::Add, &[a, b]);
        let abd = pc.map(MapOp::Add, &[ab, d]);
        let scaled = pc.map(MapOp::Mul, &[abd, s0]);
        let shifted = pc.map(MapOp::Add, &[scaled, s1]);
        let out = pc.map(MapOp::Mul, &[shifted, c]);
        pc.output(out);

        let stage = ExecutionPlan::plan(
            &h100,
            pc,
            &[
                OperandBindingSpec::plain(t0, F16),
                OperandBindingSpec::plain(t1, F16),
                OperandBindingSpec::plain(t2, F16),
                OperandBindingSpec::plain(t3, F16),
                OperandBindingSpec::plain(t4, F16),
                OperandBindingSpec::plain(t5, F16),
                OperandBindingSpec::plain(out, F32),
            ],
        )
        .expect("plans")
        .stages()[0]
            .clone();
        let specs = super::MapSpecs::extract(&stage).expect("6 tiles + 2 scalars + ConstF32");
        assert_eq!(specs.program.input_count, 6);
        assert_eq!(specs.program.scalar_count, 2);
        assert_eq!(specs.element, F16);
        assert_eq!(specs.out_element, F32);
        assert_eq!(
            specs.widest_width(&h100, &stage).lane_count,
            h100.vector_ceiling(F32)
        );

        // 7 tiles -> decline
        let mut seven = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let inputs: [_; 7] = core::array::from_fn(|_| seven.input(&[M, K]));
        let mut acc = inputs[0];
        for &inp in &inputs[1..] {
            acc = seven.map(MapOp::Add, &[acc, inp]);
        }
        seven.output(acc);
        let mut bindings: Vec<_> = inputs
            .into_iter()
            .map(|id| OperandBindingSpec::plain(id, F32))
            .collect();
        bindings.push(OperandBindingSpec::plain(acc, F32));
        let seven_stage = ExecutionPlan::plan(&h100, seven, &bindings)
            .expect("plans")
            .stages()[0]
            .clone();
        assert!(matches!(
            super::MapSpecs::extract(&seven_stage),
            Err(cubecl::tile::launch::Decline::Unserved { .. })
        ));
    }
}
