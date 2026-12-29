//! Pure structural extraction and cube-/plane-scope launch preparation for windowed contractions
//! (such as tiled convolutions) with optional per-channel bias epilogue.

mod units;

use core::cmp::Reverse;
use core::num::NonZeroUsize;

use cubecl::cmma::MatrixLayout;
use cubecl::ir::ElemType;
use cubecl::tile::launch::{
    CopyEngine, Decline, MaskedExtent, MoveFill, VectorRequirement, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::ops::matmul::LhsVectorDimension;
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::stage::{Pipelining, StagedOperands};
use cubecl::tile::{Dimension, Level, Levels, Partitioning, Semiring, Space, StageStorage};
use cubek_microkernel::matmul::cube::{
    CubeStagedBox, CubeStagedDepth, CubeStagedFill, CubeStagedMatmulMicrokernel,
    CubeStagedMatmulMicrokernelSettings, CubeStagedNeighbours, MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentMatmulMicrokernel, PlaneFragmentMatmulMicrokernelSettings,
    PlaneWindowMatmulMicrokernel,
};
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{
    ContractEpilogue, MatmulDestination, MatmulDim, MatmulDimensions, MatmulLayout,
    MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulOutputWrite, MatmulRead, MatmulReading,
    MatmulRows, MatmulStage, MatmulWorkItem,
};
use cubek_std::microkernel::{CubeStaging, GlobalStream, Microkernel, OperandSource, StageLayout};
use cubek_std::operand::{ProjectionKind, WindowDirection};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;
use cubek_std::sink::SinkContract;
use cubek_std::{Hardware, Instructions, UnitDispatch, manual_mma};

use self::units::CubeUnitsPreparer;
use crate::planning::{
    ContractMicrokernel, CubeStagedContractNode, MicrokernelNode, PlaneWindowContractNode,
    StagePlan,
};
use crate::prepare::extract::{StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::problem::{ElementaryProblem, MapOp};
use crate::settings::{
    CubeCompositionSettings, CubeContractSettings, CubeWindowedContractSettings,
    PlaneCompositionSettings, PlaneContractSettings, PlaneStageSettings,
};

const UNSUPPORTED_CONTRACT: &str =
    "stage does not match a windowed contraction with optional bias epilogue";
const FLATTEN_ELSEWHERE: &str = "the setting flattens the batch and the output positions where the problem does not, or the reverse";
const DEPTHWISE_UNSERVED: &str = "a group of one input and one output channel is a depthwise convolution, which has no channels to contract and none for a bias to read along";
const NOTHING_ACROSS: &str =
    "the setting spreads planes across a dimension the problem does not have";
const STAGE_NOT_IN_TILES: &str = "the tiled convolution's stages lie in tiles of the instruction";
const WGMMA_UNSERVED: &str = "a warpgroup MMA reads its stages as the TMA engine lands them";
const INSTRUCTION_UNOFFERED: &str =
    "the device offers no instruction of this kind for the problem's elements";
const ROWS_NOT_PICKED: &str =
    "the tile picks an instruction of other rows than the setting's for this problem";
const SUM_WIDER_THAN_OUTPUT: &str = "the plane window sums in the output's element, which is narrower than the sum the problem asks for";

const DEFAULT_STAGE_STEPS: NonZeroUsize = NonZeroUsize::new(4).unwrap();
const DEFAULT_BLOCKS_PER_PLANE: NonZeroUsize = NonZeroUsize::new(32).unwrap();
const DEFAULT_CUBE_ORDER: CubeOrder = CubeOrder::SwizzleRow(4);

/// Structurally extracted windowed contraction specification with optional bias epilogue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractSpecs {
    /// Output dimensions in space order: `[outer.., across?, m, n]`. Arrival Usage.
    pub free_dims: Vec<Dimension>,
    /// Outer batch/group/phase output dimensions before `across`. Arrival Usage.
    pub outer: Vec<Dimension>,
    /// Optional free dimension laid across planes of a cube (immediately before `m`).
    pub across: Option<Dimension>,
    /// Contracted dimensions in walk order: `[contracted_outer.., beside?, k]`. Arrival Usage.
    pub contracted_dims: Vec<Dimension>,
    /// Secondary contracted dimension folded beside `k` when `k` is shorter than instruction depth.
    pub beside: Option<Dimension>,
    /// Contraction `m`, `n`, `k` dimension labels.
    pub dimensions: MatmulDimensions,
    /// Dimensions spanned by the `lhs` operand. Arrival Usage.
    pub lhs_dims: Vec<Dimension>,
    /// Dimensions spanned by the `rhs` operand. Arrival Usage.
    pub rhs_dims: Vec<Dimension>,
    /// Runtime-dynamic dimensions left free in the compiled blueprint partitioning. Arrival Usage.
    pub dynamic_dims: Vec<Dimension>,
    /// Dimension across where `rhs` also varies (e.g. groups in a flattened grouped contraction).
    pub rhs_across: Option<Dimension>,
    /// Whether `n` is present in `lhs` (elementwise-in-`n` / depthwise contraction).
    pub is_depthwise: bool,
    /// Whether batch and spatial output dimensions have been flattened into one combined axis.
    pub is_flattened: bool,
    /// Whether `lhs` reads can fall before the start of the gathered buffer (padding or gradient).
    pub underflows: bool,
    /// Whether stride phases are split into disjoint phase groups (`rhs`/`out` gathered).
    pub is_phased: bool,
    /// Storage element types for `[lhs, rhs, out]`.
    pub elements: MatmulOperands<ElemType>,
    /// Accumulation element type used during contraction.
    pub sum_elem: ElemType,
    /// Innermost contiguous physical dimension of `lhs`.
    pub inner_lhs: Dimension,
    /// Innermost contiguous physical dimension of `rhs`.
    pub inner_rhs: Dimension,
    /// Dimension the lines of `out` run along, contiguous as far as `out`'s alignment says.
    pub inner_out: Dimension,
    /// Whether the layout of `out` may let an instruction store a whole tile into it. It never does
    /// where the binding names no inner dimension: the lines may then be unevenly spaced.
    pub out_stores_whole_tiles: bool,
    /// Buffer element alignments for `[lhs, rhs, out]`.
    pub alignments: MatmulOperands<ElemAlignment>,
    /// Buffer view byte offsets for `[lhs, rhs, out]`.
    pub start_bytes: MatmulOperands<u64>,
    /// Whether `f32` inputs may round to `tf32` on tensor-core instructions.
    pub rounded_tf32: bool,
    /// Optional explicit stage-read conversion element requested on both inputs.
    pub forced_read_elem: Option<ElemType>,
    /// Optional fused post-contraction epilogue (such as per-channel bias addition).
    pub epilogue: ContractEpilogue,
    /// Dimensions spanned by the bias operand when [`epilogue`](Self::epilogue) is
    /// [`ContractEpilogue::BiasAdd`]. Arrival Usage.
    pub bias_dims: Vec<Dimension>,
}

impl ContractSpecs {
    /// Structurally extracts a windowed contraction specification from `stage`.
    ///
    /// Matches a single `Contract(lhs, rhs, Semiring::SumProd, contracted_dims)` node optionally
    /// followed by a `Map(MapOp::Add, &[prod, bias])` bias epilogue where `lhs` carries
    /// [`ProjectionKind::Windowed`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match that structure.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let (contract_node, bias_id, out_id) = extract_contract_nodes(stage)?;

        if stage.problem.outputs() != [out_id] {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACT,
            });
        }
        let ElementaryProblem::Contract {
            semiring: Semiring::SumProd,
            dims: contracted_dims,
            ..
        } = &contract_node.problem
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACT,
            });
        };
        let [lhs_id, rhs_id] = *contract_node.inputs.as_slice() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACT,
            });
        };

        let lhs_op = extractor.extract_operand(lhs_id, UNSUPPORTED_CONTRACT)?;
        let rhs_op = extractor.extract_operand(rhs_id, UNSUPPORTED_CONTRACT)?;
        let out_op = extractor.extract_operand(out_id, UNSUPPORTED_CONTRACT)?;
        let lhs_binding = lhs_op.binding_or(UNSUPPORTED_CONTRACT)?;
        let rhs_binding = rhs_op.binding_or(UNSUPPORTED_CONTRACT)?;
        let out_binding = out_op.binding_or(UNSUPPORTED_CONTRACT)?;

        let ProjectionKind::Windowed {
            stride_counts,
            dilation_counts,
            padding_counts,
            direction,
            is_phased,
        } = &lhs_op.spec.projection
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACT,
            });
        };
        if stride_counts.is_empty()
            || stride_counts.len() != dilation_counts.len()
            || stride_counts.len() != padding_counts.len()
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACT,
            });
        }

        let space = stage.problem.space();
        let free_dims: Vec<Dimension> = space
            .dimensions()
            .filter(|dim| !contracted_dims.contains(dim))
            .collect();
        let [before_free @ .., m, n] = free_dims.as_slice() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACT,
            });
        };
        let (outer, across) = match before_free {
            [outer @ .., across] => (outer.to_vec(), Some(*across)),
            [] => (Vec::new(), None),
        };
        let [before_contracted @ .., k] = contracted_dims.as_slice() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACT,
            });
        };
        let beside = before_contracted.last().copied();
        let dimensions = MatmulDimensions {
            m: *m,
            n: *n,
            k: *k,
        };

        let lhs_dims = lhs_op.spec.dims.clone();
        let rhs_dims = rhs_op.spec.dims.clone();
        let is_depthwise = lhs_dims.contains(&dimensions.n);
        let has_group_dim = free_dims
            .iter()
            .any(|&d| d != dimensions.n && lhs_dims.contains(&d) && rhs_dims.contains(&d));
        let is_flattened = lhs_dims.len() == stride_counts.len() + 2 + usize::from(has_group_dim);
        let underflows =
            *direction == WindowDirection::Gradient || padding_counts.iter().any(|&p| p > 0);
        let rhs_across = across.filter(|d| rhs_dims.contains(d));
        let (epilogue, bias_dims) = extract_bias_epilogue(
            &extractor,
            bias_id,
            dimensions,
            &free_dims,
            out_binding.storage_elem,
        )?;

        let inner_lhs = inner_dim_or_last(lhs_binding.inner_dim, &lhs_dims)?;
        let inner_rhs = inner_dim_or_last(rhs_binding.inner_dim, &rhs_dims)?;
        let inner_out = inner_dim_or_last(out_binding.inner_dim, &out_op.spec.dims)?;
        let out_stores_whole_tiles = out_binding.inner_dim.is_some();

        let elements = MatmulOperands {
            lhs: lhs_binding.storage_elem,
            rhs: rhs_binding.storage_elem,
            out: out_binding.storage_elem,
        };
        let sum_elem = out_binding.accumulator_elem.unwrap_or(elements.out);
        let alignments = MatmulOperands {
            lhs: lhs_binding.placement.elem_alignment,
            rhs: rhs_binding.placement.elem_alignment,
            out: out_binding.placement.elem_alignment,
        };
        let start_bytes = MatmulOperands {
            lhs: lhs_binding.placement.start_bytes,
            rhs: rhs_binding.placement.start_bytes,
            out: out_binding.placement.start_bytes,
        };
        let rounded_tf32 = lhs_binding.rounded_tf32 && rhs_binding.rounded_tf32;
        let forced_read_elem = match (lhs_binding.accumulator_elem, rhs_binding.accumulator_elem) {
            (Some(lhs_read), Some(rhs_read)) if lhs_read == rhs_read => Some(lhs_read),
            _ => None,
        };

        Ok(Self {
            free_dims,
            outer,
            across,
            contracted_dims: contracted_dims.clone(),
            beside,
            dimensions,
            lhs_dims,
            rhs_dims,
            dynamic_dims: stage.problem.dynamic_dims().to_vec(),
            rhs_across,
            is_depthwise,
            is_flattened,
            underflows,
            is_phased: *is_phased,
            elements,
            sum_elem,
            inner_lhs,
            inner_rhs,
            inner_out,
            out_stores_whole_tiles,
            alignments,
            start_bytes,
            rounded_tf32,
            forced_read_elem,
            epilogue,
            bias_dims,
        })
    }

    /// Default plane-scope settings (largest register block, then one-cell fallback) for `hw`.
    pub fn plane_settings(hw: &Hardware) -> Vec<PlaneCompositionSettings> {
        let planes = MatmulPlaneLayout::new(hw.full_cube_planes(), 1);
        [false, true]
            .into_iter()
            .map(|one_cell_block| PlaneCompositionSettings {
                planes_per_cube_count: planes.count() as u32,
                stage: Some(PlaneStageSettings::Contract(
                    default_plane_contract_settings(hw, one_cell_block),
                )),
                ..PlaneCompositionSettings::DEFAULT
            })
            .collect()
    }

    /// Baseline cube-scope settings for `hw` when `hw` commits to a plane width and offers a
    /// matrix instruction.
    pub fn cube_settings(hw: &Hardware) -> Vec<CubeCompositionSettings> {
        let Some(contract) = default_cube_contract_settings(hw) else {
            return Vec::new();
        };
        vec![CubeCompositionSettings {
            planes_per_cube_count: (contract.microkernel.planes.count()
                * contract.across_plane_count.get()) as u32,
            contract: Some(CubeWindowedContractSettings::Staged(contract)),
            ..CubeCompositionSettings::DEFAULT
        }]
    }
}

impl ContractSpecs {
    fn layouts(&self) -> MatmulOperands<MatmulLayout> {
        let layout_of = |operand: MatmulOperand| {
            let along = self.dimensions.dim(self.inner_of(operand));
            MatmulLayout::along(along.map(|d| MatmulDimensions::MNK.of(d)), operand)
        };
        MatmulOperands {
            lhs: layout_of(MatmulOperand::Lhs),
            rhs: layout_of(MatmulOperand::Rhs),
            out: match self.out_stores_whole_tiles {
                true => layout_of(MatmulOperand::Out),
                false => MatmulLayout::Strided,
            },
        }
    }

    fn sources(&self) -> MatmulOperands<OperandSource> {
        let phased = match self.is_phased {
            false => OperandSource::Direct,
            true => OperandSource::Gathered,
        };
        MatmulOperands {
            lhs: OperandSource::Gathered,
            rhs: phased,
            out: phased,
        }
    }

    fn work_item(&self) -> MatmulWorkItem {
        MatmulWorkItem {
            elements: self.elements,
            sum: self.sum_elem,
            layouts: self.layouts(),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: self.dimensions,
            reading: match self.rounded_tf32 {
                true => MatmulReading::Rounded,
                false => MatmulReading::AsStored,
            },
            sources: self.sources(),
        }
    }

    fn inner_of(&self, operand: MatmulOperand) -> Dimension {
        match operand {
            MatmulOperand::Lhs => self.inner_lhs,
            MatmulOperand::Rhs => self.inner_rhs,
            MatmulOperand::Out => self.inner_out,
        }
    }

    fn plane_dimensions(&self) -> Vec<Dimension> {
        [self.dimensions.m, self.dimensions.n]
            .into_iter()
            .chain(self.across)
            .chain(self.outer.iter().copied())
            .collect()
    }

    fn output_element_count(&self, space: &Space) -> usize {
        self.free_dims
            .iter()
            .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d)))
    }
}

/// Pure launch preparer lowering windowed contractions with optional bias epilogue into
/// [`CubeStagedContractNode`] (cube scope) or [`PlaneWindowContractNode`] (plane scope).
pub struct ContractPreparer;

impl ContractPreparer {
    /// Prepares a cube-scope staged contraction launch for `stage` on `hw` under `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when flattening, depthwise grouping, across-plane layout, stage layout,
    /// instruction availability, shared memory, grid limits, or `contract` refuse the launch, or,
    /// for a contraction in the units' registers, when [`CubeUnitsPreparer::prepare`] does.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &ContractSpecs,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let cube_settings = match settings.contract {
            Some(CubeWindowedContractSettings::Units(units)) => {
                return CubeUnitsPreparer::new(hw, specs, &units).prepare(
                    stage,
                    contract,
                    include_estimate,
                );
            }
            Some(CubeWindowedContractSettings::Staged(staged)) => staged,
            None => default_cube_contract_settings(hw).ok_or(Decline::Unserved {
                why: INSTRUCTION_UNOFFERED,
            })?,
        };
        if specs.is_flattened != cube_settings.flatten_spatial {
            return Err(Decline::Unserved {
                why: FLATTEN_ELSEWHERE,
            });
        }
        if specs.is_depthwise {
            return Err(Decline::Unserved {
                why: DEPTHWISE_UNSERVED,
            });
        }
        if cube_settings.across_plane_count.get() > 1 && specs.across.is_none() {
            return Err(Decline::Unserved {
                why: NOTHING_ACROSS,
            });
        }
        if matches!(
            cube_settings.microkernel.stage_layout,
            StageLayout::Strided | StageLayout::PaddedRows
        ) {
            return Err(Decline::Unserved {
                why: STAGE_NOT_IN_TILES,
            });
        }

        let (plane, reads) = pick_plane_instruction(hw, specs, &cube_settings)?;
        let space = stage.problem.space();
        let tiles = ContractTiles::new(space, specs, &plane, &cube_settings);
        let storage = tiles.storage(space);
        let (stage_walk, depth) = tiles.stage(hw, space, &storage, hw.shared_memory_budget());
        let block = tiles.block(depth);
        let partitioning = Partitioning::new(space.clone(), tiles.levels(stage_walk));
        debug_assert_eq!(
            tiles.storage_of(&partitioning.leaf()),
            storage,
            "the stage is sized with the storage the launch holds"
        );
        let runs = tiles.runs(&block);
        let contracted_cells = tiles.contracted(space);
        let rhs_block_count = tiles.rhs_block_count();
        let stage_count = contracted_cells.div_ceil(block.depth);
        let pipelined = cube_settings.microkernel.pipelined(pipelining_over(
            stage_count,
            cube_settings.microkernel.pipelining,
        ));
        let microkernel =
            CubeStagedMatmulMicrokernel::new(&pipelined, plane, CubeStagedDepth::Steps, reads)
                .with_fill(CubeStagedFill::on(hw));
        let item = microkernel.contracted(&specs.work_item());
        let output_write = match microkernel.bounces_masked_output() {
            true => MatmulOutputWrite::Masked,
            false => microkernel.output_write(item.layouts.out),
        };
        let masks_out = matches!(output_write, MatmulOutputWrite::Masked);
        let contracting_planes = cube_settings.microkernel.planes.count()
            * cube_settings.across_plane_count.get()
            * plane.instruction().planes();
        let placed = CubeStagedBox {
            stage: block.stage(specs),
            contracting_planes,
            output_write,
            storage: Some(storage.clone()),
            neighbours: CubeStagedNeighbours::NONE,
        };
        let resolved = microkernel.resolve_in(hw, &item, item.packings(), &placed)?;

        let mut vectorization = Vectorization::new();
        require_fill_runs(&runs, &mut vectorization);
        let out_layout = match !specs.is_phased
            && specs.epilogue == ContractEpilogue::None
            && specs.inner_out == specs.dimensions.n
        {
            true => MatrixLayout::RowMajor,
            false => MatrixLayout::Undefined,
        };
        vectorization.require(
            resolved
                .microkernel
                .plane()
                .cost()
                .line_requirement(MatmulOperand::Out, out_layout),
        );
        let widths = settle_widths(hw, specs, &partitioning, vectorization);

        let node = MicrokernelNode::Contract(ContractMicrokernel::CubeStagedEpilogue(Box::new(
            CubeStagedContractNode {
                walk: resolved.walk,
                epilogue: specs.epilogue,
                bias_dims: specs.bias_dims.clone(),
            },
        )));
        let tile_slot_count = resolved.microkernel.pipelining().stage_count() as u16;
        let output_element_count = specs.output_element_count(space);
        let boxes = values_walked(&block, contracted_cells, rhs_block_count);
        let stage_box = block.stage(specs);
        let resolved_mk = resolved.microkernel;

        StageExtractor::new(stage).finalize_stage_with(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning,
                resources: CubeResources {
                    plane_width: resolved.plane_width,
                    shared_memory: resolved.shared_memory_bytes,
                },
                lane_count: widths.out,
                output_element_count,
                out_elem_size_bytes: specs.elements.out.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &specs.dynamic_dims,
            node,
            storage,
            tile_slot_count,
            Some([widths.lhs, widths.rhs, widths.out]),
            masks_out,
            |grid, estimate| {
                estimate.staging = Some(CubeStaging {
                    slot_count: resolved_mk.estimated_ring(&item, &stage_box).slot_count as u32,
                    engine: resolved_mk.stage_engine(&item, &stage_box),
                    fill: resolved_mk.contraction_fill(&item, &stage_box),
                    ..cube_staging(
                        &block,
                        contracted_cells,
                        rhs_block_count,
                        &runs,
                        &specs.elements,
                        resolved_mk.pipelining(),
                    )
                });
                resolved_mk.count_shared(&item, boxes, estimate);
                resolved_mk
                    .plane()
                    .estimate(&item, &(), grid.planes(), estimate);
            },
        )
    }

    /// Prepares a plane-scope windowed contraction launch for `stage` on `hw` under `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when depthwise+bias or wide accumulation is requested, or when the
    /// microkernel, grid, or `contract` decline on `hw`.
    pub fn prepare_plane(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &ContractSpecs,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.is_depthwise && specs.epilogue != ContractEpilogue::None {
            return Err(Decline::Unserved {
                why: DEPTHWISE_UNSERVED,
            });
        }
        if specs.sum_elem.size() > specs.elements.out.size() {
            return Err(Decline::Unserved {
                why: SUM_WIDER_THAN_OUTPUT,
            });
        }
        let plane_settings = settings
            .contract()
            .unwrap_or_else(|| default_plane_contract_settings(hw, false));
        let space = stage.problem.space();
        let item = specs.work_item();
        let (rows, columns) = plane_block_size(
            item.layouts.lhs,
            plane_settings.one_cell_block,
            hw,
            specs.sum_elem,
        );
        let along = |count: usize| NonZeroUsize::new(count).unwrap_or(NonZeroUsize::MIN);
        let depth = plane_block_depth(hw, specs.sum_elem, specs.elements.lhs);
        let mk_settings = UnitRegistersMatmulMicrokernelSettings {
            rows: along(rows),
            columns: along(columns),
            depth: along(depth),
        };
        let microkernel = UnitRegistersMatmulMicrokernel::best(hw, &item, &mk_settings)?;
        let planes = plane_settings.planes;
        let plane_width = (hw.properties.hardware.max_units_per_cube / planes.count() as u32)
            .min(hw.dispatch_plane_size())
            .max(1);
        let n_extent = space.extent(specs.dimensions.n);
        let blocks = match plane_width == 1 && n_extent.is_multiple_of(mk_settings.columns.get()) {
            true => divisor_at_most(
                n_extent / mk_settings.columns,
                plane_settings.blocks_per_plane_count.get(),
            ),
            false => plane_settings.blocks_per_plane_count.get(),
        };
        let order = plane_order(
            hw,
            space,
            specs,
            &microkernel,
            blocks,
            planes,
            plane_settings.cube_order,
        );
        let bounded_dims = specs.plane_dimensions();
        let levels = microkernel
            .block_tiling()
            .units_distributed(specs.dimensions.n, blocks)
            .launch_planes(&bounded_dims, order)
            .build();
        let partitioning = Partitioning::new(space.clone(), levels);

        let block_dims = microkernel.block();
        let [b_rows, b_cols, b_depth] =
            [block_dims.rows, block_dims.columns, block_dims.depth].map(NonZeroUsize::get);
        let block = ContractBlock {
            rows: b_rows,
            across: 1,
            columns: b_cols,
            depth: b_depth,
        };
        let contracted_cells: usize = specs
            .contracted_dims
            .iter()
            .map(|&d| space.extent(d))
            .product();
        let along_dim = |dimension: Dimension| match specs.dimensions.dim(dimension) {
            Some(MatmulDim::K) => b_depth,
            Some(MatmulDim::M) => b_rows,
            Some(MatmulDim::N) => b_cols,
            None => 1,
        };
        let runs = MatmulOperands {
            lhs: along_dim(specs.inner_lhs),
            rhs: along_dim(specs.inner_rhs),
            out: along_dim(specs.inner_out),
        };

        let vectorization = plane_window_vectorization(space, specs, &microkernel, &runs);
        let initial = settle_widths(hw, specs, &partitioning, vectorization.clone());
        let widths = match LhsVectorDimension::of(
            &space.subspace(&specs.lhs_dims),
            &space.subspace(&specs.rhs_dims),
            &space.subspace(&specs.free_dims),
            initial.lhs,
        ) {
            Ok(_) => initial,
            Err(_) => {
                let mut narrowed = vectorization;
                narrowed.require(VectorRequirement::Elementwise {
                    operand: MatmulOperand::Lhs,
                });
                settle_widths(hw, specs, &partitioning, narrowed)
            }
        };

        let window_mk =
            PlaneWindowMatmulMicrokernel::from_block(microkernel.software_matmul().split_edge());
        let node = MicrokernelNode::Contract(ContractMicrokernel::PlaneWindow(Box::new(
            PlaneWindowContractNode {
                microkernel: window_mk,
                epilogue: specs.epilogue,
                bounded_dims,
                bias_dims: specs.bias_dims.clone(),
            },
        )));
        let output_element_count = specs.output_element_count(space);

        StageExtractor::new(stage).finalize_stage_with(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Plane,
                partitioning,
                resources: CubeResources {
                    plane_width,
                    shared_memory: 0,
                },
                lane_count: widths.out,
                output_element_count,
                out_elem_size_bytes: specs.elements.out.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &specs.dynamic_dims,
            node,
            StageStorage::STRIDED,
            1,
            Some([widths.lhs, widths.rhs, widths.out]),
            false,
            |grid, estimate| {
                estimate.staging = Some(cube_staging(
                    &block,
                    contracted_cells,
                    1,
                    &runs,
                    &specs.elements,
                    Pipelining::SINGLE,
                ));
                microkernel.estimate(&item, &(), grid.planes(), estimate);
            },
        )
    }
}

fn extract_contract_nodes(
    stage: &StagePlan,
) -> Result<
    (
        &crate::planning::ProblemNode,
        Option<cubek_std::operand::TensorId>,
        cubek_std::operand::TensorId,
    ),
    Decline,
> {
    let decline = || Decline::Unserved {
        why: UNSUPPORTED_CONTRACT,
    };
    match stage.problem.nodes() {
        [contract_node] => {
            let [out_id] = *contract_node.outputs.as_slice() else {
                return Err(decline());
            };
            Ok((contract_node, None, out_id))
        }
        [contract_node, add_node] => {
            if add_node.problem != ElementaryProblem::Map(MapOp::Add) {
                return Err(decline());
            }
            let ([prod_id], [a, b], [out_id]) = (
                contract_node.outputs.as_slice(),
                add_node.inputs.as_slice(),
                add_node.outputs.as_slice(),
            ) else {
                return Err(decline());
            };
            let bias_id = match (*a == *prod_id, *b == *prod_id) {
                (true, false) => *b,
                (false, true) => *a,
                _ => return Err(decline()),
            };
            if !stage.problem.inputs().contains(&bias_id) {
                return Err(decline());
            }
            Ok((contract_node, Some(bias_id), *out_id))
        }
        _ => Err(decline()),
    }
}

fn extract_bias_epilogue(
    extractor: &StageExtractor<'_>,
    bias_id: Option<cubek_std::operand::TensorId>,
    dimensions: MatmulDimensions,
    free_dims: &[Dimension],
    out_elem: ElemType,
) -> Result<(ContractEpilogue, Vec<Dimension>), Decline> {
    let Some(id) = bias_id else {
        return Ok((ContractEpilogue::None, Vec::new()));
    };
    let bias_op = extractor.extract_operand(id, UNSUPPORTED_CONTRACT)?;
    let bias_binding = bias_op.binding_or(UNSUPPORTED_CONTRACT)?;
    let Some(&channel_dim) = bias_op.spec.dims.last() else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_CONTRACT,
        });
    };
    if channel_dim != dimensions.n
        || !bias_op.spec.dims.iter().all(|dim| free_dims.contains(dim))
        || bias_binding.storage_elem != out_elem
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_CONTRACT,
        });
    }
    Ok((
        ContractEpilogue::BiasAdd { dim: channel_dim },
        bias_op.spec.dims.clone(),
    ))
}

fn inner_dim_or_last(inner: Option<Dimension>, dims: &[Dimension]) -> Result<Dimension, Decline> {
    inner
        .or_else(|| dims.last().copied())
        .ok_or(Decline::Unserved {
            why: UNSUPPORTED_CONTRACT,
        })
}

fn default_plane_contract_settings(hw: &Hardware, one_cell_block: bool) -> PlaneContractSettings {
    PlaneContractSettings {
        one_cell_block,
        planes: MatmulPlaneLayout::new(hw.full_cube_planes(), 1),
        blocks_per_plane_count: DEFAULT_BLOCKS_PER_PLANE,
        cube_order: DEFAULT_CUBE_ORDER,
    }
}

fn default_cube_contract_settings(hw: &Hardware) -> Option<CubeContractSettings> {
    hw.plane_dim().ok()?;
    let largest = hw
        .properties
        .features
        .matmul
        .cmma
        .iter()
        .copied()
        .chain(manual_mma(hw))
        .largest_first()
        .next()?;
    let rows = NonZeroUsize::new(largest.m as usize)?;
    Some(CubeContractSettings {
        microkernel: CubeStagedMatmulMicrokernelSettings::boxed(
            PlaneFragmentMatmulMicrokernelSettings::grid(2, 2, 1),
            MatmulPlaneLayout::new(2, 2),
        ),
        instruction_row_count: rows,
        across_plane_count: NonZeroUsize::MIN,
        stage_step_count: DEFAULT_STAGE_STEPS,
        vector_width_one: false,
        flatten_spatial: false,
    })
}

fn pick_plane_instruction(
    hw: &Hardware,
    specs: &ContractSpecs,
    settings: &CubeContractSettings,
) -> Result<(PlaneFragmentMatmulMicrokernel, MatmulOperands<MatmulRead>), Decline> {
    let grid = settings.microkernel.plane;
    if grid.holder != ComputeScope::Plane {
        return Err(Decline::Unserved {
            why: WGMMA_UNSERVED,
        });
    }
    if let Some(read_elem) = specs.forced_read_elem {
        let item = specs.work_item().read_as(read_elem);
        let plane = PlaneFragmentMatmulMicrokernel::candidates(hw, &item, &grid)
            .find(|plane| plane.instruction().shape()[0].1 == settings.instruction_row_count.get())
            .ok_or(Decline::Unserved {
                why: INSTRUCTION_UNOFFERED,
            })?;
        return Ok((plane, MatmulOperands::inputs_at(read_elem)));
    }
    let exact = specs.work_item();
    let rounded = exact
        .rounded()
        .map(|tf32| (exact.read_as(tf32), MatmulOperands::inputs_at(tf32)));
    let readings = [rounded, Some((exact, MatmulOperands::AS_BOUND))];
    let mut candidates = readings
        .iter()
        .flatten()
        .flat_map(|(item, reads)| {
            PlaneFragmentMatmulMicrokernel::candidates(hw, item, &grid)
                .map(move |plane| (plane, *reads))
        })
        .peekable();
    if candidates.peek().is_none() {
        return Err(Decline::Unserved {
            why: INSTRUCTION_UNOFFERED,
        });
    }
    candidates
        .find(|(plane, _)| {
            let [(_, rows), ..] = plane.instruction().shape();
            rows == settings.instruction_row_count.get()
        })
        .ok_or(Decline::Unserved {
            why: ROWS_NOT_PICKED,
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ContractBlock {
    rows: usize,
    across: usize,
    columns: usize,
    depth: usize,
}

impl ContractBlock {
    fn positions(&self) -> usize {
        self.rows * self.across
    }

    fn stage(&self, specs: &ContractSpecs) -> MatmulStage {
        let dimensions = specs.dimensions;
        match specs.rhs_across {
            Some(across) => MatmulStage::new(
                Space::new(&[
                    (dimensions.m, self.rows),
                    (across, self.across),
                    (dimensions.n, self.columns),
                    (dimensions.k, self.depth),
                ]),
                dimensions,
            ),
            None => MatmulStage::new(
                Space::new(&[
                    (dimensions.m, self.positions()),
                    (dimensions.n, self.columns),
                    (dimensions.k, self.depth),
                ]),
                dimensions,
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContractStep {
    Alone {
        k: usize,
    },
    Beside {
        dimension: Dimension,
        beside: usize,
        cells: usize,
    },
}

impl ContractStep {
    fn new(space: &Space, specs: &ContractSpecs, k: usize) -> Self {
        let cells = space.extent(specs.dimensions.k);
        match (specs.beside, (k / cells.next_power_of_two()).max(1)) {
            (Some(dimension), beside) if beside > 1 => Self::Beside {
                dimension,
                beside,
                cells: k / beside,
            },
            _ => Self::Alone { k },
        }
    }

    fn beside(self) -> usize {
        match self {
            Self::Alone { .. } => 1,
            Self::Beside { beside, .. } => beside,
        }
    }

    fn cells(self) -> usize {
        match self {
            Self::Alone { k } => k,
            Self::Beside { cells, .. } => cells,
        }
    }

    fn walk(self, specs: &ContractSpecs, space: &Space) -> (Dimension, usize) {
        let (dimension, step) = match self {
            Self::Alone { k } => (specs.dimensions.k, k),
            Self::Beside {
                dimension, beside, ..
            } => (dimension, beside),
        };
        (dimension, space.extent(dimension).div_ceil(step))
    }
}

struct ContractTiles<'a> {
    specs: &'a ContractSpecs,
    plane: PlaneFragmentMatmulMicrokernel,
    settings: CubeContractSettings,
    instruction: (usize, usize, usize),
    step: ContractStep,
    runs: MatmulOperands<usize>,
}

impl<'a> ContractTiles<'a> {
    fn new(
        space: &Space,
        specs: &'a ContractSpecs,
        plane: &PlaneFragmentMatmulMicrokernel,
        settings: &CubeContractSettings,
    ) -> Self {
        let [(_, row_cells), (_, column_cells), (_, depth_cells)] = plane.instruction().shape();
        let instruction = (row_cells, column_cells, depth_cells);
        let step = ContractStep::new(space, specs, depth_cells);
        let run = |operand| match specs.dimensions.dim(specs.inner_of(operand)) {
            Some(MatmulDim::M) => row_cells,
            Some(MatmulDim::N) => column_cells,
            Some(MatmulDim::K) => step.cells(),
            None => 1,
        };
        let cells = |operand| match settings.vector_width_one {
            true => 1,
            false => run(operand),
        };
        let runs = MatmulOperands {
            lhs: cells(MatmulOperand::Lhs),
            rhs: cells(MatmulOperand::Rhs),
            out: run(MatmulOperand::Out),
        };
        Self {
            specs,
            plane: *plane,
            settings: *settings,
            instruction,
            step,
            runs,
        }
    }

    fn rhs_block_count(&self) -> usize {
        self.specs
            .rhs_across
            .map_or(1, |_| self.settings.across_plane_count.get())
    }

    fn block(&self, depth: usize) -> ContractBlock {
        let (fragments, planes) = (
            self.settings.microkernel.plane,
            self.settings.microkernel.planes,
        );
        ContractBlock {
            rows: self.instruction.0 * fragments.along_m.get() * planes.along_m.get(),
            across: self.settings.across_plane_count.get(),
            columns: self.instruction.1 * fragments.along_n.get() * planes.along_n.get(),
            depth,
        }
    }

    fn storage_of(&self, leaf: &Space) -> StageStorage {
        let layout = match self.step {
            ContractStep::Alone { .. } => self.settings.microkernel.stage_layout,
            ContractStep::Beside { .. } => StageLayout::Blocks,
        };
        self.plane.read_by(
            layout.storage(leaf, leaf.extents().collect()),
            CopyEngine::Units,
        )
    }

    fn storage(&self, space: &Space) -> StageStorage {
        let (dimension, _) = self.step.walk(self.specs, space);
        let partitioning = Partitioning::new(space.clone(), self.levels((dimension, 1)));
        self.storage_of(&partitioning.leaf())
    }

    fn stage_bytes(
        &self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        storage: &StageStorage,
        steps: usize,
    ) -> usize {
        self.block(steps * self.instruction.2)
            .stage(self.specs)
            .bytes(
                hw,
                StagedOperands::Both,
                item,
                storage,
                self.plane.statement().orders,
                MatmulOperands::AS_BOUND,
                item.packings(),
                |_| CopyEngine::Units,
            )
    }

    fn stage(
        &self,
        hw: &Hardware,
        space: &Space,
        storage: &StageStorage,
        budget: usize,
    ) -> ((Dimension, usize), usize) {
        let (dimension, total) = self.step.walk(self.specs, space);
        let item = self.specs.work_item();
        let contracted = self.contracted(space);
        let depth = self.instruction.2;
        let fits = |steps: usize| {
            let stages = contracted.div_ceil(steps * depth);
            let pipelining = pipelining_over(stages, self.settings.microkernel.pipelining);
            pipelining.stage_count() * self.stage_bytes(hw, &item, storage, steps) <= budget
        };
        let divisor = (1..=self.settings.stage_step_count.get().min(total))
            .rev()
            .find(|&steps| total % steps == 0 && fits(steps))
            .unwrap_or(1);
        let whole = (divisor == 1 && total > 1)
            .then_some(total)
            .filter(|&steps| fits(steps));
        let steps = whole.unwrap_or(divisor);
        ((dimension, steps), steps * depth)
    }

    fn contracted(&self, space: &Space) -> usize {
        let (beside, k) = (self.specs.beside, self.specs.dimensions.k);
        self.specs
            .contracted_dims
            .iter()
            .map(|&dimension| {
                let extent = space.extent(dimension);
                match (Some(dimension) == beside, dimension == k) {
                    (true, _) => extent.next_multiple_of(self.step.beside()),
                    (_, true) => extent.next_multiple_of(self.step.cells()),
                    _ => extent,
                }
            })
            .product()
    }

    fn runs(&self, block: &ContractBlock) -> MatmulOperands<usize> {
        let out = match self.specs.dimensions.dim(self.specs.inner_out) {
            Some(MatmulDim::M) => block.rows,
            Some(MatmulDim::N) => block.columns,
            Some(MatmulDim::K) | None => 1,
        };
        MatmulOperands { out, ..self.runs }
    }

    fn levels(&self, stage: (Dimension, usize)) -> Vec<Level> {
        let dimensions = self.specs.dimensions;
        let planes = self.settings.microkernel.planes;
        let across = self.specs.across;
        let grid = match self.specs.is_flattened && self.specs.dynamic_dims.contains(&dimensions.m)
        {
            true => [dimensions.m, dimensions.n],
            false => [dimensions.n, dimensions.m],
        };
        let (plane_tiles, cubes) = match across {
            Some(a) => (
                [
                    (dimensions.m, planes.along_m.get()),
                    (dimensions.n, planes.along_n.get()),
                    (a, self.settings.across_plane_count.get()),
                ],
                [grid[0], grid[1], a],
            ),
            None => (
                [
                    (dimensions.m, planes.along_m.get()),
                    (dimensions.n, planes.along_n.get()),
                    (dimensions.m, 1),
                ],
                [grid[0], grid[1], dimensions.m],
            ),
        };
        let count = 2 + usize::from(across.is_some());
        self.leaf(stage)
            .planes(&plane_tiles[..count])
            .walk_every(&self.specs.contracted_dims)
            .cubes(&cubes[..count])
            .batches(&self.specs.outer)
            .build()
    }

    fn leaf(&self, stage: (Dimension, usize)) -> Levels {
        let dimensions = self.specs.dimensions;
        let fragments = self.settings.microkernel.plane;
        let leaf_levels = match self.specs.beside {
            Some(dim) => Levels::leaf(&[
                (dimensions.m, self.instruction.0),
                (dimensions.n, self.instruction.1),
                (dim, self.step.beside()),
                (dimensions.k, self.step.cells()),
            ]),
            None => Levels::leaf(&[
                (dimensions.m, self.instruction.0),
                (dimensions.n, self.instruction.1),
                (dimensions.k, self.step.cells()),
            ]),
        };
        leaf_levels
            .walk(&[
                (dimensions.m, fragments.along_m.get()),
                (dimensions.n, fragments.along_n.get()),
            ])
            .walk(&[stage])
    }
}

fn pipelining_over(stages: usize, wanted: Pipelining) -> Pipelining {
    match stages {
        0 | 1 => Pipelining::SINGLE,
        _ => wanted,
    }
}

fn require_fill_runs(
    runs: &MatmulOperands<usize>,
    vectorization: &mut Vectorization<MatmulOperand>,
) {
    for operand in [MatmulOperand::Lhs, MatmulOperand::Rhs] {
        vectorization.require(VectorRequirement::Access {
            operand,
            elements: runs.get(operand),
        });
    }
}

fn settle_widths(
    hw: &Hardware,
    specs: &ContractSpecs,
    partitioning: &Partitioning,
    mut vectorization: Vectorization<MatmulOperand>,
) -> MatmulOperands<usize> {
    let space = partitioning.space();
    for operand in MatmulOperand::ALL {
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: specs.alignments.get(operand),
        });
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: ElemAlignment::at_start(
                specs.start_bytes.get(operand),
                specs.elements.get(operand).size(),
            ),
        });
        let innermost = specs.inner_of(operand);
        if partitioning.overhangs(innermost) {
            vectorization.require(match (operand, specs.underflows) {
                (MatmulOperand::Lhs, true) => VectorRequirement::Masked {
                    operand,
                    extent: MaskedExtent::Unknown,
                },
                (MatmulOperand::Lhs, false) | (MatmulOperand::Rhs | MatmulOperand::Out, _) => {
                    VectorRequirement::masked(operand, space, innermost)
                }
            });
        }
    }
    let width = |operand| {
        vectorization.width(operand, |lined| {
            hw.vector_ceiling(specs.elements.get(lined))
        })
    };
    MatmulOperands {
        lhs: width(MatmulOperand::Lhs),
        rhs: width(MatmulOperand::Rhs),
        out: width(MatmulOperand::Out),
    }
}

fn values_walked(
    block: &ContractBlock,
    contracted_cells: usize,
    rhs_block_count: usize,
) -> MatmulOperands<u64> {
    let (rows, columns) = (block.positions() as u64, block.columns as u64);
    let contracted = contracted_cells as u64;
    MatmulOperands {
        lhs: rows * contracted,
        rhs: columns * contracted * rhs_block_count as u64,
        out: rows * columns,
    }
}

fn cube_staging(
    block: &ContractBlock,
    contracted_cells: usize,
    rhs_block_count: usize,
    runs: &MatmulOperands<usize>,
    elements: &MatmulOperands<ElemType>,
    pipelining: Pipelining,
) -> CubeStaging {
    let boxes = values_walked(block, contracted_cells, rhs_block_count);
    let stream = |operand: MatmulOperand| {
        let size = elements.get(operand).size();
        GlobalStream::new(boxes.get(operand) * size as u64, runs.get(operand) * size)
    };
    CubeStaging {
        shared_reads: 0,
        shared_writes: 0,
        operations: (2 * boxes.lhs * block.columns as u64) as f64,
        reads: vec![stream(MatmulOperand::Lhs), stream(MatmulOperand::Rhs)],
        writes: vec![stream(MatmulOperand::Out)],
        stages: contracted_cells.div_ceil(block.depth) as u64,
        slot_count: pipelining.stage_count() as u32,
        drain_atomics: 0,
        pipelining,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
    }
}

const MOST_ALONG_BLOCK_COUNT: usize = 4;
const RESERVED_REGISTER_COUNT: usize = 2;

fn plane_block_depth(hw: &Hardware, sum: ElemType, lhs_elem: ElemType) -> usize {
    match hw.properties.hardware.vector_register_count {
        Some(_) => hw.register_values(sum),
        None => hw.vector_ceiling(lhs_elem),
    }
}

fn plane_block_size(
    lhs_layout: MatmulLayout,
    one_cell: bool,
    hw: &Hardware,
    sum: ElemType,
) -> (usize, usize) {
    if one_cell {
        return (1, 1);
    }
    let registers = hw.vector_registers(sum);
    let budget = registers.count().saturating_sub(RESERVED_REGISTER_COUNT);
    let is_outer = matches!(lhs_layout, MatmulLayout::Col);
    let (rows, columns): (&[usize], Vec<usize>) = match is_outer {
        false => (&[1, 2, 3, 4], (1..=MOST_ALONG_BLOCK_COUNT).collect()),
        true => (
            &[1, 2, 4],
            (0..usize::BITS)
                .map(|power| 1_usize << power)
                .take_while(|&size| size <= budget)
                .collect(),
        ),
    };
    let cost = |r: usize, c: usize| match is_outer {
        false => r * c + r + c,
        true => {
            let hr = registers.registers_for(r);
            c * hr + hr + registers.registers_for(c)
        }
    };
    rows.iter()
        .flat_map(|&r| columns.iter().map(move |&c| (r, c)))
        .filter(|&(r, c)| cost(r, c) <= budget)
        .max_by_key(|&(r, c)| (r * c, r))
        .unwrap_or((1, 1))
}

fn plane_order(
    hw: &Hardware,
    space: &Space,
    specs: &ContractSpecs,
    microkernel: &UnitRegistersMatmulMicrokernel,
    blocks: usize,
    planes: MatmulPlaneLayout,
    cube_order: CubeOrder,
) -> PlaneOrder {
    let dimensions = specs.dimensions;
    let row_tiles = space
        .extent(dimensions.m)
        .div_ceil(microkernel.block().rows.get());
    let across_tiles = specs.across.map_or(1, |dim| space.extent(dim));
    let outer_extent: usize = specs.outer.iter().map(|&dim| space.extent(dim)).product();
    match hw.unit_dispatch() {
        UnitDispatch::Sweeping { cores } => {
            let columns = microkernel.block().columns.get() * blocks;
            let launch_tiles = row_tiles
                * across_tiles
                * space.extent(dimensions.n).div_ceil(columns)
                * outer_extent;
            let units = cores.min(planes.count()).min(launch_tiles).max(1);
            PlaneOrder::new(&[], CubeOrder::RowMajor).cubes_of(units)
        }
        UnitDispatch::Spread => {
            let plane_count = planes.along_m.get();
            let (row_count, across_count) = (1..=plane_count)
                .flat_map(|r| (1..=plane_count / r).map(move |a| (r, a)))
                .min_by_key(|&(r, a)| {
                    (
                        row_tiles.div_ceil(r) * across_tiles.div_ceil(a),
                        r * a,
                        Reverse(r),
                    )
                })
                .unwrap_or((1, 1));
            match specs.across {
                Some(across) => PlaneOrder::new(
                    &[
                        (dimensions.m, row_count),
                        (dimensions.n, planes.along_n.get()),
                        (across, across_count),
                    ],
                    cube_order,
                ),
                None => PlaneOrder::new(
                    &[
                        (dimensions.m, row_count),
                        (dimensions.n, planes.along_n.get()),
                    ],
                    cube_order,
                ),
            }
        }
    }
}

fn plane_window_vectorization(
    space: &Space,
    specs: &ContractSpecs,
    microkernel: &UnitRegistersMatmulMicrokernel,
    runs: &MatmulOperands<usize>,
) -> Vectorization<MatmulOperand> {
    let mut vectorization = Vectorization::new();
    require_fill_runs(runs, &mut vectorization);
    let dimensions = specs.dimensions;
    let lhs_dim = dimensions.dim(specs.inner_lhs);
    let rhs_dim = dimensions.dim(specs.inner_rhs);
    let out_dim = dimensions.dim(specs.inner_out);
    let out_beside_rhs =
        !specs.is_phased && rhs_dim == Some(MatmulDim::N) && out_dim == Some(MatmulDim::N);
    let requirements = [
        (lhs_dim == Some(MatmulDim::K)).then(|| VectorRequirement::Access {
            operand: MatmulOperand::Lhs,
            elements: space.extent(dimensions.k),
        }),
        out_beside_rhs.then(|| VectorRequirement::Access {
            operand: MatmulOperand::Out,
            elements: microkernel.block().columns.get(),
        }),
        out_beside_rhs.then_some(VectorRequirement::Together {
            operand: MatmulOperand::Rhs,
            with: MatmulOperand::Out,
        }),
        (!out_beside_rhs).then_some(VectorRequirement::Elementwise {
            operand: MatmulOperand::Out,
        }),
        (rhs_dim == Some(MatmulDim::K)).then_some(VectorRequirement::Together {
            operand: MatmulOperand::Rhs,
            with: MatmulOperand::Lhs,
        }),
        (lhs_dim == Some(MatmulDim::N)).then_some(VectorRequirement::Together {
            operand: MatmulOperand::Lhs,
            with: MatmulOperand::Out,
        }),
        (lhs_dim == Some(MatmulDim::N)).then_some(VectorRequirement::Together {
            operand: MatmulOperand::Rhs,
            with: MatmulOperand::Lhs,
        }),
    ];
    for requirement in requirements.into_iter().flatten() {
        vectorization.require(requirement);
    }
    vectorization
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::prepared::PreparedLaunch;
    use crate::problem::{Composable, CompositionRecorder};
    use crate::settings::ScopeSettings;
    use cubecl::ir::FloatKind;
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;
    use cubek_std::tensor::Placement;

    const B: Dimension = Dimension(0);
    const CO: Dimension = Dimension(1);
    const CI: Dimension = Dimension(2);
    const OH: Dimension = Dimension(5);
    const TH: Dimension = Dimension(6);
    const OW: Dimension = Dimension(8);
    const TW: Dimension = Dimension(9);
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F64: ElemType = ElemType::Float(FloatKind::F64);

    struct Conv2dFixture {
        elem: ElemType,
        sum: ElemType,
        batch: usize,
        oh: usize,
        ow: usize,
        kh: usize,
        kw: usize,
        ci: usize,
        co: usize,
        bias: bool,
    }

    impl Composable for Conv2dFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            recorder.dims(&[
                (B, self.batch),
                (OH, self.oh),
                (OW, self.ow),
                (CO, self.co),
                (TH, self.kh),
                (TW, self.kw),
                (CI, self.ci),
            ]);
            let lhs = recorder.input(&[B, OH, OW, TH, TW, CI]);
            recorder.set_windowed_projection_with(
                lhs,
                &[1, 1],
                &[1, 1],
                &[0, 0],
                WindowDirection::Forward,
                false,
            );
            let rhs = recorder.input(&[CO, TH, TW, CI]);
            let prod = recorder.contract(lhs, rhs, Semiring::SumProd, &[TH, TW, CI]);
            let out = if self.bias {
                let bias = recorder.input(&[CO]);
                recorder.bind_plain(bias, self.elem);
                recorder.map(MapOp::Add, &[prod, bias])
            } else {
                prod
            };
            recorder.output(out).dynamic(&[B]);
            recorder.bind(
                OperandBindingSpec::plain(lhs, self.elem)
                    .with_placement(Placement {
                        elem_alignment: ElemAlignment::dense_rows(self.ci),
                        start_bytes: 0,
                    })
                    .with_inner_dim(CI),
            );
            recorder.bind(
                OperandBindingSpec::plain(rhs, self.elem)
                    .with_placement(Placement {
                        elem_alignment: ElemAlignment::dense_rows(self.ci),
                        start_bytes: 0,
                    })
                    .with_inner_dim(CI),
            );
            recorder.bind(
                OperandBindingSpec::plain(out, self.elem)
                    .with_placement(Placement {
                        elem_alignment: ElemAlignment::dense_rows(self.co),
                        start_bytes: 0,
                    })
                    .with_inner_dim(CO)
                    .with_accumulator_elem(self.sum),
            );
        }
    }

    #[test]
    fn block_form_and_depth_respect_register_counts_and_element_widths() {
        let mut hw = devices::cpu_12();
        devices::topology(&mut hw).vector_register_count = Some(16);
        assert_eq!(plane_block_size(MatmulLayout::Row, false, &hw, F32), (4, 2));
        assert_eq!(plane_block_size(MatmulLayout::Col, false, &hw, F32), (4, 8));
        assert_eq!(plane_block_size(MatmulLayout::Row, false, &hw, F64), (4, 2));
        assert_eq!(plane_block_size(MatmulLayout::Col, false, &hw, F64), (4, 4));
        devices::topology(&mut hw).vector_register_count = Some(32);
        assert_eq!(plane_block_size(MatmulLayout::Row, false, &hw, F32), (4, 4));
        assert_eq!(
            plane_block_size(MatmulLayout::Col, false, &hw, F32),
            (4, 16)
        );

        for (load_width, f32_depth) in [(128, 4), (256, 8), (512, 16)] {
            devices::topology(&mut hw).load_width = load_width;
            assert_eq!(plane_block_depth(&hw, F32, F32), f32_depth);
            assert_eq!(plane_block_depth(&hw, F64, F64), f32_depth / 2);
        }
    }

    #[test]
    fn prepares_cube_staged_and_plane_window_with_and_without_bias() {
        let h100 = devices::h100();
        let cpu = devices::cpu_12();
        for bias in [false, true] {
            let f16_conv = Conv2dFixture {
                elem: F16,
                sum: F32,
                batch: 2,
                oh: 16,
                ow: 16,
                kh: 3,
                kw: 3,
                ci: 64,
                co: 64,
                bias,
            };
            let cube_launch = PreparedLaunch::prepare_composable(
                &h100,
                &f16_conv,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
            )
            .expect("h100 prepares cube staged conv");
            let widths = cube_launch.operand_widths().expect("widths populated");
            if bias {
                assert_eq!(widths[2], 1);
            } else {
                assert!(widths[2] > 1);
            }
            let Some(MicrokernelNode::Contract(ContractMicrokernel::CubeStagedEpilogue(node))) =
                cube_launch.blueprint().node_at(0)
            else {
                panic!("expected CubeStagedEpilogue");
            };
            assert_eq!(
                node.epilogue,
                match bias {
                    true => ContractEpilogue::BiasAdd { dim: CO },
                    false => ContractEpilogue::None,
                }
            );

            let f32_conv = Conv2dFixture {
                elem: F32,
                sum: F32,
                ..f16_conv
            };
            let plane_launch = PreparedLaunch::prepare_composable(
                &cpu,
                &f32_conv,
                &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
            )
            .expect("cpu prepares plane window conv");
            assert!(plane_launch.operand_widths().is_some());
            let Some(MicrokernelNode::Contract(ContractMicrokernel::PlaneWindow(pnode))) =
                plane_launch.blueprint().node_at(0)
            else {
                panic!("expected PlaneWindow");
            };
            assert_eq!(pnode.bounded_dims, vec![OW, CO, OH, B]);
        }
    }

    #[test]
    fn plane_window_depthwise_forward_nchw_settles_rhs_width_to_lhs_width_one() {
        struct DepthwiseNchwFixture;

        impl Composable for DepthwiseNchwFixture {
            fn describe(&self, recorder: &mut CompositionRecorder) {
                recorder.dims(&[(B, 1), (OH, 8), (OW, 8), (CO, 16), (TH, 3), (TW, 3)]);
                let lhs = recorder.input(&[B, OH, OW, TH, TW, CO]);
                recorder.set_windowed_projection_with(
                    lhs,
                    &[1, 1],
                    &[1, 1],
                    &[0, 0],
                    WindowDirection::Forward,
                    false,
                );
                let rhs = recorder.input(&[TH, TW, CO]);
                let out = recorder.contract(lhs, rhs, Semiring::SumProd, &[TH, TW]);
                recorder.output(out).dynamic(&[B]);
                let dense_co = Placement {
                    elem_alignment: ElemAlignment::dense_rows(16),
                    start_bytes: 0,
                };
                recorder.bind(
                    OperandBindingSpec::plain(lhs, F32)
                        .with_placement(dense_co)
                        .with_inner_dim(CO),
                );
                recorder.bind(
                    OperandBindingSpec::plain(rhs, F32)
                        .with_placement(dense_co)
                        .with_inner_dim(CO),
                );
                recorder.bind(
                    OperandBindingSpec::plain(out, F32)
                        .with_placement(Placement {
                            elem_alignment: ElemAlignment::dense_rows(8),
                            start_bytes: 0,
                        })
                        .with_inner_dim(OW)
                        .with_accumulator_elem(F32),
                );
            }
        }

        let cpu = devices::cpu_12();
        let launch = PreparedLaunch::prepare_composable(
            &cpu,
            &DepthwiseNchwFixture,
            &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
        )
        .expect("depthwise NCHW forward prepares on plane window");
        let [lhs_w, rhs_w, out_w] = launch.operand_widths().expect("widths populated");
        assert_eq!(lhs_w, 1);
        assert_eq!(rhs_w, 1);
        assert_eq!(out_w, 1);
    }

    #[test]
    fn extract_bias_epilogue_rejects_wrong_dim_non_free_dim_and_mismatched_elem() {
        struct BadBiasFixture {
            bias_dims: &'static [Dimension],
            bias_elem: ElemType,
        }

        impl Composable for BadBiasFixture {
            fn describe(&self, recorder: &mut CompositionRecorder) {
                recorder.dims(&[
                    (B, 1),
                    (OH, 8),
                    (OW, 8),
                    (CO, 16),
                    (TH, 3),
                    (TW, 3),
                    (CI, 16),
                ]);
                let lhs = recorder.input(&[B, OH, OW, TH, TW, CI]);
                recorder.set_windowed_projection_with(
                    lhs,
                    &[1, 1],
                    &[1, 1],
                    &[0, 0],
                    WindowDirection::Forward,
                    false,
                );
                let rhs = recorder.input(&[CO, TH, TW, CI]);
                let prod = recorder.contract(lhs, rhs, Semiring::SumProd, &[TH, TW, CI]);
                let bias = recorder.input(self.bias_dims);
                let out = recorder.map(MapOp::Add, &[prod, bias]);
                recorder.output(out);
                recorder.bind(OperandBindingSpec::plain(lhs, F32).with_inner_dim(CI));
                recorder.bind(OperandBindingSpec::plain(rhs, F32).with_inner_dim(CI));
                recorder.bind_plain(bias, self.bias_elem);
                recorder.bind(OperandBindingSpec::plain(out, F32).with_inner_dim(CO));
            }
        }

        let cpu = devices::cpu_12();
        for fixture in [
            BadBiasFixture {
                bias_dims: &[OW],
                bias_elem: F32,
            },
            BadBiasFixture {
                bias_dims: &[CI, CO],
                bias_elem: F32,
            },
            BadBiasFixture {
                bias_dims: &[CO],
                bias_elem: F16,
            },
        ] {
            let err = PreparedLaunch::prepare_composable(
                &cpu,
                &fixture,
                &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
            )
            .expect_err("invalid bias epilogue must decline");
            assert!(matches!(err, Decline::Unserved { .. }), "{err:?}");
        }
    }
}
