//! Pure launch extraction and preparation for cube- and hypercube-scope radix top-`k` selection
//! stages ([`RadixTopKPreparer`]).

use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubek_microkernel::radix_top_k::cube::{
    CubeRadixTopKMicrokernel, CubeRadixTopKMicrokernelSettings,
};
use cubek_microkernel::radix_top_k::hypercube::{
    HypercubeRadixTopKMicrokernel, HypercubeRadixTopKMicrokernelSettings,
};
use cubek_microkernel::radix_top_k::{RadixTopKWorkItem, SelectScan};
use cubek_microkernel::reduce::{BATCH, PARTIALS, REDUCED, ReduceWrites, SLOTS};
use cubek_std::Hardware;
use cubek_std::algebra::{Algebra, NanOrder, TopKOrder};
use cubek_std::microkernel::{CubeStaging, GlobalStream, Microkernel};
use cubek_std::operand::{OperandSpec, TensorId};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::planning::{MicrokernelNode, ReduceMicrokernel, StagePlan};
use crate::prepare::extract::{StageExtractor, StageLaunch};
use crate::prepare::row_store::RowStorePreparer;
use crate::prepare::stage::PreparedStage;
use crate::prepare::workspace::{WorkspaceLayout, WorkspacePolicy};
use crate::problem::ElementaryProblem;
use crate::settings::{CubeCompositionSettings, HypercubeCompositionSettings};

/// Largest static `k` served by register-resident top-`k` carriers before `Auto` routes to radix
/// histogram selection.
pub(crate) const MAX_REGISTER_TOP_K_COUNT: usize = 64;

const UNSUPPORTED_SELECTION: &str = "stage does not match a standalone single-axis top-k selection";
const TILED_OPERAND_UNSUPPORTED: &str = "radix top-k kernels do not serve storage-tiled operands";
const NON_NUMERIC_OPERAND: &str =
    "radix top-k operands must be numeric elements (not bool or complex)";
const NO_BUFFER_USAGE: &str = "the device does not support this operand element in buffers";
const NO_ARITHMETIC_USAGE: &str = "the device does not support arithmetic on this element";
const INVALID_RUNTIME_K: &str = "top-k runtime_k_input must reference a scalar integer operand";
const EMPTY_TOP_K: &str = "top-k selection requires a slot extent of at least one";
const INDEXED_PAST_32_BITS: &str =
    "radix top-k selection cannot address more than u32::MAX elements along one row";
const INDEX_OUTPUT_OVERFLOW: &str =
    "the reduced axis length exceeds the maximum value representable by the index output type";
const ZERO_UNIT_LINES: &str = "hypercube radix top-k unit_line_count must be at least one";
const WRITES_NO_PARTIALS: &str =
    "the problem writes no partials, which hypercube radix top-k slices meet through";
const PARTIALS_TOO_SHORT: &str =
    "the partials buffers hold fewer cells than the slices the rows are split into";

/// Extracted dimensions, element types, and runtime-`k` metadata of a standalone top-`k` selection
/// stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RadixTopKSpecs {
    /// Number of independent rows selected.
    pub row_count: usize,
    /// Nominal number of elements along the reduced dimension.
    pub reduced_count: usize,
    /// Output slot capacity (`SLOTS` extent) per row.
    pub slot_count: usize,
    /// Whether values, indices, or both are written.
    pub writes: ReduceWrites,
    /// Primary input storage element type.
    pub input_elem: ElemType,
    /// Primary output storage element type.
    pub out_elem: ElemType,
    /// Index storage element type (`out_elem` for `Indices`, auxiliary index elem for `Both`,
    /// `U32` for `Values`).
    pub index_elem: ElemType,
    /// Whether the stage declares a runtime `k` scalar input.
    pub has_runtime_k: bool,
    /// Whether any operand buffer uses hardware storage tiling.
    pub has_tiled_operand: bool,
}

impl RadixTopKSpecs {
    /// Returns whether `stage` declares a standalone selection node with `runtime_k_input`.
    pub(crate) fn has_runtime_k(stage: &StagePlan) -> bool {
        matches!(
            stage.problem.nodes(),
            [node]
                if matches!(
                    node.problem,
                    ElementaryProblem::Reduce {
                        algebra: Algebra::TopK | Algebra::ArgTopK,
                        runtime_k_input: Some(_),
                        ..
                    }
                )
        )
    }

    /// Extracts a standalone single-axis top-`k` selection specification from `stage`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single `TopK` or `ArgTopK` reduction node,
    /// its outputs or optional `runtime_k_input` are invalid, or its slot capacity is zero.
    pub(crate) fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_SELECTION)?;
        let ElementaryProblem::Reduce {
            algebra,
            dims,
            runtime_k_input,
        } = &node.problem
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SELECTION,
            });
        };
        if !matches!(algebra, Algebra::TopK | Algebra::ArgTopK) {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SELECTION,
            });
        }
        let [reduce_dim] = *dims.as_slice() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SELECTION,
            });
        };
        let Some(&input_id) = node.inputs.first() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SELECTION,
            });
        };
        if stage.problem.outputs() != node.outputs.as_slice() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SELECTION,
            });
        }
        validate_runtime_k(extractor, *runtime_k_input)?;

        let input_op = extractor.extract_operand(input_id, UNSUPPORTED_SELECTION)?;
        let input_binding = input_op.binding_or(UNSUPPORTED_SELECTION)?;
        let (out_id, maybe_idx_id) = match *node.outputs.as_slice() {
            [out_id] => (out_id, None),
            [val_id, idx_id] => (val_id, Some(idx_id)),
            _ => {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_SELECTION,
                });
            }
        };
        let out_op = extractor.extract_operand(out_id, UNSUPPORTED_SELECTION)?;
        let out_binding = out_op.binding_or(UNSUPPORTED_SELECTION)?;
        let (writes, index_elem, idx_tiled) = match (algebra, maybe_idx_id) {
            (_, Some(idx_id)) => {
                let idx_binding = extractor
                    .extract_operand(idx_id, UNSUPPORTED_SELECTION)?
                    .binding_or(UNSUPPORTED_SELECTION)?;
                (
                    ReduceWrites::Both,
                    idx_binding.storage_elem,
                    idx_binding.is_tiled,
                )
            }
            (Algebra::TopK, None) => (ReduceWrites::Values, ElemType::UInt(UIntKind::U32), false),
            (Algebra::ArgTopK, None) => (ReduceWrites::Indices, out_binding.storage_elem, false),
            _ => unreachable!("algebra checked above"),
        };

        let space = stage.problem.space();
        let slot_count = extract_slot_count(space, &input_op.spec.dims, out_op.spec, reduce_dim)?;
        let row_count = input_op
            .spec
            .dims
            .iter()
            .filter(|&&d| d != reduce_dim)
            .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d)));
        let reduced_count = space.extent(reduce_dim);

        Ok(Self {
            row_count,
            reduced_count,
            slot_count,
            writes,
            input_elem: input_binding.storage_elem,
            out_elem: out_binding.storage_elem,
            index_elem,
            has_runtime_k: runtime_k_input.is_some(),
            has_tiled_operand: input_binding.is_tiled || out_binding.is_tiled || idx_tiled,
        })
    }

    fn work_item(&self, order: TopKOrder, nan_order: NanOrder) -> RadixTopKWorkItem {
        RadixTopKWorkItem {
            input_elem: self.input_elem,
            out_elem: self.out_elem,
            index_elem: self.index_elem,
            writes: self.writes,
            order,
            nan_order,
            row_len_count: self.reduced_count,
        }
    }

    fn output_element_count(&self) -> usize {
        self.row_count.saturating_mul(self.slot_count)
    }
}

/// Crate-private Behavior Struct preparing cube- and hypercube-scope radix top-`k` selection
/// stages directly from graph structure.
pub(crate) struct RadixTopKPreparer;

impl RadixTopKPreparer {
    /// Returns whether `stage` can be served by [`CubeRadixTopKMicrokernel`] on `hw` with default
    /// cube settings.
    pub(crate) fn supports_cube(hw: &Hardware, stage: &StagePlan) -> bool {
        let Ok(specs) = RadixTopKSpecs::extract(stage) else {
            return false;
        };
        if check_admission(hw, &specs).is_err() {
            return false;
        }
        let item = specs.work_item(TopKOrder::Score, NanOrder::Highest);
        CubeRadixTopKMicrokernel::best(hw, &item, &CubeRadixTopKMicrokernelSettings::DEFAULT)
            .is_ok()
    }

    /// Returns whether `stage` can be served by [`HypercubeRadixTopKMicrokernel`] on `hw` with
    /// default hypercube settings.
    pub(crate) fn supports_hypercube(hw: &Hardware, stage: &StagePlan) -> bool {
        let Ok(specs) = RadixTopKSpecs::extract(stage) else {
            return false;
        };
        if check_admission(hw, &specs).is_err() {
            return false;
        }
        let item = specs.work_item(TopKOrder::Score, NanOrder::Highest);
        HypercubeRadixTopKMicrokernel::best(
            hw,
            &item,
            &HypercubeRadixTopKMicrokernelSettings::DEFAULT,
        )
        .is_ok()
    }

    /// Prepares a cube-scope 256-bin radix-histogram top-`k` stage on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when operand admission fails, `hw` lacks shared `u32` atomics or
    /// sufficient shared memory, or the launch grid or `contract` is declined.
    pub(crate) fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &RadixTopKSpecs,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        check_admission(hw, specs)?;
        let item = specs.work_item(settings.top_k_order, settings.top_k_nan_order);
        let mk_settings = CubeRadixTopKMicrokernelSettings {
            units_per_cube_count: settings.units_per_group_count.map_or(
                CubeRadixTopKMicrokernelSettings::DEFAULT.units_per_cube_count,
                |n| n.get().min(256) as u32,
            ),
            ..CubeRadixTopKMicrokernelSettings::DEFAULT
        };
        let microkernel = CubeRadixTopKMicrokernel::best(hw, &item, &mk_settings)?;
        let space = Space::new(&[
            (BATCH, specs.row_count),
            (REDUCED, specs.reduced_count),
            (SLOTS, specs.slot_count),
        ]);
        let levels = Levels::leaf(&[(BATCH, 1)]).cubes(&[BATCH]).build();
        let shared_memory = microkernel.shared_memory_bytes();
        let scan = microkernel.scan();
        StageExtractor::new(stage).finalize_stage(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning: Partitioning::new(space, levels),
                resources: CubeResources {
                    plane_width: microkernel.units_count(),
                    shared_memory,
                },
                lane_count: 1,
                output_element_count: specs.output_element_count(),
                out_elem_size_bytes: specs.out_elem.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &[BATCH, REDUCED, SLOTS],
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeRadixTopK(Box::new(microkernel))),
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
                estimate.staging = Some(cube_radix_staging(
                    specs,
                    shared_memory as u64,
                    scan,
                    microkernel.units_count() as usize,
                ));
            },
        )
    }

    /// Prepares a hypercube-scope multi-cube split radix-histogram top-`k` stage on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `unit_line_count == 0`, operand admission fails, `hw` lacks
    /// shared/global `u32` atomics or cube-meeting scope, `workspace` is absent or too small, or
    /// the launch grid or `contract` is declined.
    pub(crate) fn prepare_hypercube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &RadixTopKSpecs,
        settings: &HypercubeCompositionSettings,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if settings.unit_line_count == 0 {
            return Err(Decline::Unserved {
                why: ZERO_UNIT_LINES,
            });
        }
        check_admission(hw, specs)?;
        let item = specs.work_item(settings.top_k_order, settings.top_k_nan_order);
        let mk_settings = HypercubeRadixTopKMicrokernelSettings::DEFAULT;
        let microkernel = HypercubeRadixTopKMicrokernel::best(hw, &item, &mk_settings)?;
        let units_count = microkernel.units_count();
        let part = (units_count as usize)
            .saturating_mul(settings.unit_line_count)
            .max(1);
        let part_count = specs.reduced_count.div_ceil(part).max(1);
        let partial_count = part_count.saturating_mul(specs.slot_count);
        let space = Space::new(&[
            (BATCH, specs.row_count),
            (REDUCED, specs.reduced_count),
            (SLOTS, specs.slot_count),
            (PARTIALS, partial_count),
        ]);
        let levels = Levels::leaf(&[(BATCH, 1), (REDUCED, part)])
            .cubes(&[REDUCED, BATCH])
            .build();

        let value_count = specs.row_count.saturating_mul(partial_count);
        let index_count = value_count;
        let layout = WorkspaceLayout {
            value_count,
            index_count,
            arrival_count: specs.row_count,
            partials_bytes: value_count.saturating_mul(specs.input_elem.size().max(1)),
            partial_indices_bytes: index_count.saturating_mul(size_of::<u32>()),
            arrivals_bytes: specs.row_count.saturating_mul(size_of::<u32>()),
        };
        let shared_memory = microkernel.shared_memory_bytes();
        let prepared = StageExtractor::new(stage).finalize_stage(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Hypercube,
                partitioning: Partitioning::new(space, levels),
                resources: CubeResources {
                    plane_width: units_count,
                    shared_memory,
                },
                lane_count: 1,
                output_element_count: specs.output_element_count(),
                out_elem_size_bytes: specs.out_elem.size().max(1),
                supports_sink: false,
                workspace_layout: Some(layout),
            },
            &[BATCH, REDUCED, SLOTS, PARTIALS],
            MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeRadixTopK(Box::new(microkernel))),
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
                estimate.staging = Some(hypercube_radix_staging(
                    specs,
                    part,
                    part_count,
                    shared_memory as u64,
                    units_count as usize,
                ));
            },
        )?;
        check_workspace_policy(workspace, &layout)?;
        Ok(prepared)
    }
}

fn validate_runtime_k(
    extractor: StageExtractor<'_>,
    runtime_k_input: Option<TensorId>,
) -> Result<(), Decline> {
    let Some(k_id) = runtime_k_input else {
        return Ok(());
    };
    let k_op = extractor.extract_operand(k_id, UNSUPPORTED_SELECTION)?;
    let k_binding = k_op.binding_or(INVALID_RUNTIME_K)?;
    let elem = k_binding.storage_elem;
    let is_int = !(elem.is_float() || elem.is_bool() || elem.is_complex());
    if !k_op.spec.is_scalar || !is_int {
        return Err(Decline::Unserved {
            why: INVALID_RUNTIME_K,
        });
    }
    Ok(())
}

fn extract_slot_count(
    space: &Space,
    input_dims: &[Dimension],
    out: &OperandSpec,
    reduce_dim: Dimension,
) -> Result<usize, Decline> {
    let k = out
        .dims
        .iter()
        .find(|&&d| d == reduce_dim || !input_dims.contains(&d))
        .map_or(1, |&d| space.extent(d));
    if k == 0 {
        return Err(Decline::Unserved { why: EMPTY_TOP_K });
    }
    Ok(k)
}

fn check_admission(hw: &Hardware, specs: &RadixTopKSpecs) -> Result<(), Decline> {
    if specs.has_tiled_operand {
        return Err(Decline::Unserved {
            why: TILED_OPERAND_UNSUPPORTED,
        });
    }
    check_numeric_usage(hw, specs.input_elem, TypeUsage::Buffer, NO_BUFFER_USAGE)?;
    check_numeric_usage(hw, specs.out_elem, TypeUsage::Buffer, NO_BUFFER_USAGE)?;
    if specs.writes == ReduceWrites::Both {
        check_numeric_usage(hw, specs.index_elem, TypeUsage::Buffer, NO_BUFFER_USAGE)?;
    }
    check_numeric_usage(
        hw,
        ElemType::UInt(UIntKind::U32),
        TypeUsage::Arithmetic,
        NO_ARITHMETIC_USAGE,
    )?;
    if u32::try_from(specs.reduced_count).is_err() {
        return Err(Decline::Unserved {
            why: INDEXED_PAST_32_BITS,
        });
    }
    if matches!(specs.writes, ReduceWrites::Indices | ReduceWrites::Both) {
        let last_index = specs.reduced_count.saturating_sub(1) as u128;
        if let Some(max_index) = ReduceMicrokernel::integer_max_value(specs.index_elem)
            && last_index > max_index
        {
            return Err(Decline::Unserved {
                why: INDEX_OUTPUT_OVERFLOW,
            });
        }
    }
    Ok(())
}

fn check_numeric_usage(
    hw: &Hardware,
    elem: ElemType,
    usage: TypeUsage,
    why: &'static str,
) -> Result<(), Decline> {
    if elem.is_bool() || elem.is_complex() {
        return Err(Decline::Unserved {
            why: NON_NUMERIC_OPERAND,
        });
    }
    if !hw.properties.features.type_usage(elem).contains(usage) {
        return Err(Decline::Unserved { why });
    }
    Ok(())
}

fn check_workspace_policy(
    workspace: WorkspacePolicy,
    layout: &WorkspaceLayout,
) -> Result<(), Decline> {
    match workspace {
        WorkspacePolicy::Absent => Err(Decline::Unserved {
            why: WRITES_NO_PARTIALS,
        }),
        WorkspacePolicy::Unbounded => Ok(()),
        WorkspacePolicy::Bounded(budget) if budget.holds(layout) => Ok(()),
        WorkspacePolicy::Bounded(_) => Err(Decline::Unserved {
            why: PARTIALS_TOO_SHORT,
        }),
    }
}

fn cube_radix_staging(
    specs: &RadixTopKSpecs,
    shared_bytes: u64,
    _scan: SelectScan,
    units_count: usize,
) -> CubeStaging {
    let passes = cubek_microkernel::radix_top_k::OrderKey::pass_count(specs.input_elem) as usize;
    let input_size = specs.input_elem.size().max(1);
    let out_size = specs.out_elem.size().max(1);
    // Radix passes + gather pass read the row `(passes + 1)` times.
    let read_elems = specs.reduced_count.saturating_mul(passes + 1);
    let run = units_count.min(specs.reduced_count.max(1)).max(1);
    let mut writes = vec![GlobalStream::new(
        (specs.slot_count * out_size) as u64,
        specs.slot_count.min(units_count).max(1) * out_size,
    )];
    if specs.writes == ReduceWrites::Both {
        let idx_size = specs.index_elem.size().max(1);
        writes.push(GlobalStream::new(
            (specs.slot_count * idx_size) as u64,
            specs.slot_count.min(units_count).max(1) * idx_size,
        ));
    }
    RowStorePreparer::cube_staging(
        read_elems as f64,
        vec![GlobalStream::new(
            (read_elems * input_size) as u64,
            run * input_size,
        )],
        writes,
        shared_bytes,
        0,
    )
}

fn hypercube_radix_staging(
    specs: &RadixTopKSpecs,
    part: usize,
    part_count: usize,
    shared_bytes: u64,
    units_count: usize,
) -> CubeStaging {
    let passes = cubek_microkernel::radix_top_k::OrderKey::pass_count(specs.input_elem) as usize;
    let input_size = specs.input_elem.size().max(1);
    let out_size = specs.out_elem.size().max(1);
    let slice_elems = part.min(specs.reduced_count);
    let read_elems = slice_elems.saturating_mul(passes + 1);
    let run = units_count.min(slice_elems.max(1)).max(1);
    let partial_elems = specs.slot_count;
    let reads = vec![
        GlobalStream::new((read_elems * input_size) as u64, run * input_size),
        GlobalStream::new(
            (partial_elems * input_size) as u64,
            partial_elems.min(units_count).max(1) * input_size,
        ),
        GlobalStream::new(
            (partial_elems * size_of::<u32>()) as u64,
            partial_elems.min(units_count).max(1) * size_of::<u32>(),
        ),
    ];
    let mut writes = vec![
        GlobalStream::new(
            (partial_elems * input_size) as u64,
            partial_elems.min(units_count).max(1) * input_size,
        ),
        GlobalStream::new(
            (partial_elems * size_of::<u32>()) as u64,
            partial_elems.min(units_count).max(1) * size_of::<u32>(),
        ),
        GlobalStream::new(
            ((specs.slot_count * out_size) / part_count.max(1)).max(1) as u64,
            specs.slot_count.min(units_count).max(1) * out_size,
        ),
    ];
    if specs.writes == ReduceWrites::Both {
        let idx_size = specs.index_elem.size().max(1);
        writes.push(GlobalStream::new(
            ((specs.slot_count * idx_size) / part_count.max(1)).max(1) as u64,
            specs.slot_count.min(units_count).max(1) * idx_size,
        ));
    }
    RowStorePreparer::cube_staging(
        (read_elems + partial_elems) as f64,
        reads,
        writes,
        shared_bytes,
        1,
    )
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
    use cubecl::prelude::CubeElement;
    use cubecl::std::tensor::TensorHandle;
    use cubecl::tile::kind::{Boundary, Write};
    use cubecl::tile::launch::{BoundaryPolicy, Buffered, StoredTileOperand};
    use cubek_microkernel::radix_top_k::OrderKey;
    use cubek_microkernel::reduce::{BATCH, PARTIALS, REDUCED, ReduceWrites, SLOTS};
    use cubek_std::algebra::{Algebra, NanOrder, TopKOrder};
    use cubek_std::{Hardware, devices};

    use crate::launch::operands::KernelOperandsLaunch;
    use crate::launch::prepared::{HypercubeMergeArgs, LaunchOperands, PreparedLaunch};
    use crate::planning::{MicrokernelNode, ReduceMicrokernel};
    use crate::prepare::workspace::{WorkspaceBudget, WorkspacePolicy};
    use crate::problem::{Composable, CompositionRecorder};
    use crate::settings::{
        CubeCompositionSettings, CubeTopKMethod, HypercubeCompositionSettings, ScopeSettings,
    };

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const I32: ElemType = ElemType::Int(IntKind::I32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    struct TopKFixture {
        rows: usize,
        cols: usize,
        slots: usize,
        elem: ElemType,
        writes: ReduceWrites,
        runtime_k: bool,
    }

    impl Composable for TopKFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            recorder.dims(&[
                (BATCH, self.rows),
                (REDUCED, self.cols),
                (SLOTS, self.slots),
            ]);
            let input = recorder.input(&[BATCH, REDUCED]);
            let k_scalar = self.runtime_k.then(|| recorder.scalar());
            if let Some(k_id) = k_scalar {
                recorder.bind_plain(k_id, U32);
            }
            recorder.bind_plain(input, self.elem);
            match self.writes {
                ReduceWrites::Values => {
                    let out = recorder.reduce_into(
                        input,
                        Algebra::TopK,
                        &[REDUCED],
                        &[BATCH, SLOTS],
                        k_scalar,
                    );
                    recorder.output(out).dynamic(&[BATCH, REDUCED, SLOTS]);
                    recorder.bind_plain(out, self.elem);
                }
                ReduceWrites::Indices => {
                    let out = recorder.reduce_into(
                        input,
                        Algebra::ArgTopK,
                        &[REDUCED],
                        &[BATCH, SLOTS],
                        k_scalar,
                    );
                    recorder.output(out).dynamic(&[BATCH, REDUCED, SLOTS]);
                    recorder.bind_plain(out, U32);
                }
                ReduceWrites::Both => {
                    let (vals, idxs) = recorder.reduce_indexed(
                        input,
                        Algebra::TopK,
                        &[REDUCED],
                        &[BATCH, SLOTS],
                        k_scalar,
                    );
                    recorder
                        .output(vals)
                        .output(idxs)
                        .dynamic(&[BATCH, REDUCED, SLOTS]);
                    recorder.bind_plain(vals, self.elem);
                    recorder.bind_plain(idxs, U32);
                }
            }
        }
    }

    fn host_reference_f32(
        row: &[f32],
        k: usize,
        slot_cap: usize,
        order: TopKOrder,
        nan_order: NanOrder,
    ) -> (Vec<f32>, Vec<u32>) {
        let mut items: Vec<(u32, usize, f32)> = row
            .iter()
            .enumerate()
            .map(|(i, &v)| (OrderKey::encode_f32(v, nan_order), i, v))
            .collect();
        items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let k_eff = k.min(slot_cap).min(row.len());
        items.truncate(k_eff);
        if order == TopKOrder::Index {
            items.sort_by_key(|item| item.1);
        }
        let mut vals: Vec<f32> = items.iter().map(|item| item.2).collect();
        let mut idxs: Vec<u32> = items.iter().map(|item| item.1 as u32).collect();
        if k > row.len() {
            while vals.len() < slot_cap {
                vals.push(f32::NEG_INFINITY);
                idxs.push(u32::MAX);
            }
        }
        (vals, idxs)
    }

    fn assert_f32_bits_or_nan(actual: f32, expected: f32, ctx: &str) {
        if expected.is_nan() {
            assert!(actual.is_nan(), "{ctx}: expected NaN, got {actual}");
        } else if expected == 0.0 {
            assert!(actual == 0.0, "{ctx}: expected zero, got {actual}");
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{ctx}: actual={actual} expected={expected}"
            );
        }
    }

    #[test]
    fn routing_selects_radix_or_register_cleanly_across_policies() {
        let h100 = devices::h100();
        let wgpu = devices::wgpu_no_subgroups();
        let bare = devices::lacking_every_feature(devices::h100());

        let small_static = TopKFixture {
            rows: 4,
            cols: 256,
            slots: 8,
            elem: F32,
            writes: ReduceWrites::Both,
            runtime_k: false,
        };
        let large_static = TopKFixture {
            slots: 80,
            ..small_static
        };
        let runtime_k = TopKFixture {
            runtime_k: true,
            ..small_static
        };

        // Auto + small static on h100 -> register CubeStaged.
        let p_reg = PreparedLaunch::prepare_composable(
            &h100,
            &small_static,
            &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
        )
        .expect("small static on h100");
        assert!(matches!(
            p_reg.blueprint().node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeStaged(_)))
        ));

        // Auto + large static (> 64) on h100 -> CubeRadixTopK.
        let p_large = PreparedLaunch::prepare_composable(
            &h100,
            &large_static,
            &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
        )
        .expect("large static on h100");
        assert!(matches!(
            p_large.blueprint().node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeRadixTopK(_)))
        ));

        // Auto + runtime_k -> CubeRadixTopK.
        let p_rt = PreparedLaunch::prepare_composable(
            &h100,
            &runtime_k,
            &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
        )
        .expect("runtime_k on h100");
        assert!(matches!(
            p_rt.blueprint().node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeRadixTopK(_)))
        ));

        // Register + runtime_k -> declines cleanly.
        let err_reg_rt = PreparedLaunch::prepare_composable(
            &h100,
            &runtime_k,
            &ScopeSettings::Cube(CubeCompositionSettings {
                top_k_method: CubeTopKMethod::Register,
                ..CubeCompositionSettings::DEFAULT
            }),
        )
        .expect_err("register declines runtime_k");
        assert!(!err_reg_rt.is_broken());

        // Auto + TopKOrder::Index or NanOrder::Lowest -> CubeRadixTopK.
        for settings in [
            CubeCompositionSettings {
                top_k_order: TopKOrder::Index,
                ..CubeCompositionSettings::DEFAULT
            },
            CubeCompositionSettings {
                top_k_nan_order: NanOrder::Lowest,
                ..CubeCompositionSettings::DEFAULT
            },
            CubeCompositionSettings {
                top_k_method: CubeTopKMethod::Radix,
                ..CubeCompositionSettings::DEFAULT
            },
        ] {
            let p = PreparedLaunch::prepare_composable(
                &h100,
                &small_static,
                &ScopeSettings::Cube(settings),
            )
            .expect("radix policy prepares");
            assert!(matches!(
                p.blueprint().node_at(0),
                Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeRadixTopK(_)))
            ));
        }

        // Auto + small static on wgpu_no_subgroups -> falls back to CubeRadixTopK.
        let p_wgpu = PreparedLaunch::prepare_composable(
            &wgpu,
            &small_static,
            &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
        )
        .expect("wgpu falls back to radix top-k");
        assert!(matches!(
            p_wgpu.blueprint().node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeRadixTopK(_)))
        ));

        // Bare device without shared atomics declines cleanly.
        let err_bare = PreparedLaunch::prepare_composable(
            &bare,
            &runtime_k,
            &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
        )
        .expect_err("bare declines radix top-k");
        assert!(!err_bare.is_broken());

        // Hypercube workspace checks.
        let hc_settings = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            top_k_method: CubeTopKMethod::Radix,
            ..HypercubeCompositionSettings::DEFAULT
        });
        assert!(
            PreparedLaunch::prepare_composable_with_workspace(
                &h100,
                &runtime_k,
                &hc_settings,
                WorkspacePolicy::Absent,
            )
            .is_err()
        );
        let p_hc = PreparedLaunch::prepare_composable_with_workspace(
            &h100,
            &runtime_k,
            &hc_settings,
            WorkspacePolicy::Unbounded,
        )
        .expect("hypercube radix prepares with unbounded workspace");
        assert!(matches!(
            p_hc.blueprint().node_at(0),
            Some(MicrokernelNode::Reduce(
                ReduceMicrokernel::HypercubeRadixTopK(_)
            ))
        ));
        let layout = p_hc.workspace_layout().expect("workspace layout present");
        let tight = WorkspaceBudget {
            value_count: layout.value_count,
            index_count: layout.index_count,
            arrival_count: layout.arrival_count,
            partials_start_bytes: 0,
            partial_indices_start_bytes: 0,
            arrivals_start_bytes: 0,
        };
        assert!(
            PreparedLaunch::prepare_composable_with_workspace(
                &h100,
                &runtime_k,
                &hc_settings,
                WorkspacePolicy::Bounded(tight),
            )
            .is_ok()
        );
        let too_small = WorkspaceBudget {
            value_count: layout.value_count.saturating_sub(1),
            ..tight
        };
        assert!(
            PreparedLaunch::prepare_composable_with_workspace(
                &h100,
                &runtime_k,
                &hc_settings,
                WorkspacePolicy::Bounded(too_small),
            )
            .is_err()
        );
    }

    fn execute_cube_f32_both(
        client: &cubecl::client::Client,
        prepared: &PreparedLaunch,
        rows: usize,
        cols: usize,
        slot_cap: usize,
        input_data: &[f32],
        init_vals: &[f32],
        init_idxs: &[u32],
        k: u32,
    ) -> (Vec<f32>, Vec<u32>) {
        let in_handle = client.create_from_slice(f32::as_bytes(input_data));
        let out_handle = client.create_from_slice(f32::as_bytes(init_vals));
        let idx_handle = client.create_from_slice(u32::as_bytes(init_idxs));

        let in_tensor = TensorHandle::new_contiguous([rows, cols], in_handle, F32);
        let out_tensor = TensorHandle::new_contiguous([rows, slot_cap], out_handle.clone(), F32);
        let idx_tensor = TensorHandle::new_contiguous([rows, slot_cap], idx_handle.clone(), U32);

        let launcher = prepared.launcher(client).expect("launcher builds");
        let in_bound = launcher
            .arg(in_tensor.binding(), F32)
            .dimensions(&[BATCH, REDUCED])
            .boundary(BoundaryPolicy::Overhanging(Boundary::Zero))
            .vectorize(1)
            .build()
            .expect("input binds");
        let out_bound = launcher
            .arg(out_tensor.binding(), F32)
            .dimensions(&[BATCH, SLOTS])
            .vectorize(1)
            .build()
            .expect("out binds");
        let idx_bound = launcher
            .arg(idx_tensor.binding(), U32)
            .dimensions(&[BATCH, SLOTS])
            .vectorize(1)
            .build()
            .expect("idx binds");

        prepared
            .execute_with_input::<Buffered, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands: KernelOperandsLaunch::one_input_with_u32_scalar(in_bound.arg(), k),
                    elements: [F32, F32, U32, F32],
                    output_width_count: prepared.width(),
                },
                None,
                (out_bound, Write::Replace),
                Some(idx_bound.arg()),
                None,
            )
            .expect("cube radix top-k executes");

        let vals = f32::from_bytes(&client.read_one(out_handle).expect("read out")).to_vec();
        let idxs = u32::from_bytes(&client.read_one(idx_handle).expect("read idx")).to_vec();
        (vals, idxs)
    }

    #[test]
    fn cube_radix_top_k_runtime_k_varying_on_one_cached_blueprint_cpu() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let rows = 3usize;
        let cols = 300usize;
        let slot_cap = 320usize;

        let fixture = TopKFixture {
            rows,
            cols,
            slots: slot_cap,
            elem: F32,
            writes: ReduceWrites::Both,
            runtime_k: true,
        };
        let settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        let prepared =
            PreparedLaunch::prepare_composable(&hw, &fixture, &settings).expect("prepares on cpu");
        assert!(matches!(
            prepared.blueprint().node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeRadixTopK(_)))
        ));

        // Deterministic input with ties, negatives, fractional values, and distinct per-row ranges.
        let mut input = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let raw = ((c * 37 + r * 113) % 97) as i32 - 48;
                input[r * cols + c] = (raw as f32) * 0.25;
            }
        }

        // k = 0 writes nothing (canary values stay untouched).
        let canary_vals = vec![1234.5f32; rows * slot_cap];
        let canary_idxs = vec![777u32; rows * slot_cap];
        let (vals0, idxs0) = execute_cube_f32_both(
            &client,
            &prepared,
            rows,
            cols,
            slot_cap,
            &input,
            &canary_vals,
            &canary_idxs,
            0,
        );
        assert_eq!(vals0, canary_vals);
        assert_eq!(idxs0, canary_idxs);

        // Varying runtime k: 1, 5, 32, 280 (> shared_rank_cap_count = 256 global sort fallback!),
        // and 320 (> row_len = 300 sentinel fill!).
        for k in [1u32, 5, 32, 280, 320] {
            let (vals, idxs) = execute_cube_f32_both(
                &client,
                &prepared,
                rows,
                cols,
                slot_cap,
                &input,
                &canary_vals,
                &canary_idxs,
                k,
            );
            for r in 0..rows {
                let row = &input[r * cols..(r + 1) * cols];
                let (exp_vals, exp_idxs) = host_reference_f32(
                    row,
                    k as usize,
                    slot_cap,
                    TopKOrder::Score,
                    NanOrder::Highest,
                );
                let check_len = exp_vals.len();
                let got_vals = &vals[r * slot_cap..r * slot_cap + check_len];
                let got_idxs = &idxs[r * slot_cap..r * slot_cap + check_len];
                for s in 0..check_len {
                    assert_f32_bits_or_nan(got_vals[s], exp_vals[s], &format!("k={k} r={r} s={s}"));
                    assert_eq!(got_idxs[s], exp_idxs[s], "index mismatch k={k} r={r} s={s}");
                }
            }
        }
    }

    #[test]
    fn cube_radix_top_k_ties_signed_zero_nan_orders_and_writes_cpu() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);

        let row = vec![
            -0.0f32,
            1.0,
            f32::NAN,
            0.0,
            1.0,
            f32::NEG_INFINITY,
            -0.0,
            f32::INFINITY,
            1.0,
            f32::NAN,
            -5.5,
            0.0,
            2.5,
            2.5,
            -0.0,
            0.0,
        ];
        let cols = row.len();
        let slot_cap = 20usize;

        for order in [TopKOrder::Score, TopKOrder::Index] {
            for nan_order in [NanOrder::Highest, NanOrder::Lowest] {
                for writes in [
                    ReduceWrites::Values,
                    ReduceWrites::Indices,
                    ReduceWrites::Both,
                ] {
                    let fixture = TopKFixture {
                        rows: 1,
                        cols,
                        slots: slot_cap,
                        elem: F32,
                        writes,
                        runtime_k: true,
                    };
                    let settings = ScopeSettings::Cube(CubeCompositionSettings {
                        top_k_method: CubeTopKMethod::Radix,
                        top_k_order: order,
                        top_k_nan_order: nan_order,
                        ..CubeCompositionSettings::DEFAULT
                    });
                    let prepared = PreparedLaunch::prepare_composable(&hw, &fixture, &settings)
                        .expect("prepares");
                    let launcher = prepared.launcher(&client).expect("launcher");

                    for k in [6u32, 12, 20] {
                        let (exp_vals, exp_idxs) =
                            host_reference_f32(&row, k as usize, slot_cap, order, nan_order);
                        let in_handle = client.create_from_slice(f32::as_bytes(&row));
                        let in_tensor = TensorHandle::new_contiguous([1, cols], in_handle, F32);
                        let in_bound = launcher
                            .arg(in_tensor.binding(), F32)
                            .dimensions(&[BATCH, REDUCED])
                            .boundary(BoundaryPolicy::Overhanging(Boundary::Zero))
                            .vectorize(1)
                            .build()
                            .expect("in binds");

                        match writes {
                            ReduceWrites::Values => {
                                let out_h =
                                    client.create_from_slice(f32::as_bytes(&vec![99.0; slot_cap]));
                                let out_t =
                                    TensorHandle::new_contiguous([1, slot_cap], out_h.clone(), F32);
                                let out_b = launcher
                                    .arg(out_t.binding(), F32)
                                    .dimensions(&[BATCH, SLOTS])
                                    .vectorize(1)
                                    .build()
                                    .expect("out binds");
                                prepared
                                    .execute_with_input::<Buffered, StoredTileOperand>(
                                        &client,
                                        LaunchOperands {
                                            partitioning: launcher.partitioning_arg(),
                                            operands:
                                                KernelOperandsLaunch::one_input_with_u32_scalar(
                                                    in_bound.arg(),
                                                    k,
                                                ),
                                            elements: [F32, F32, U32, F32],
                                            output_width_count: prepared.width(),
                                        },
                                        None,
                                        (out_b, Write::Replace),
                                        None,
                                        None,
                                    )
                                    .expect("executes");
                                let got = f32::from_bytes(&client.read_one(out_h).expect("read"))
                                    .to_vec();
                                for s in 0..exp_vals.len() {
                                    assert_f32_bits_or_nan(
                                        got[s],
                                        exp_vals[s],
                                        &format!("Values {order:?} {nan_order:?} k={k} s={s}"),
                                    );
                                }
                            }
                            ReduceWrites::Indices => {
                                let out_h =
                                    client.create_from_slice(u32::as_bytes(&vec![99; slot_cap]));
                                let out_t =
                                    TensorHandle::new_contiguous([1, slot_cap], out_h.clone(), U32);
                                let out_b = launcher
                                    .arg(out_t.binding(), U32)
                                    .dimensions(&[BATCH, SLOTS])
                                    .vectorize(1)
                                    .build()
                                    .expect("out binds");
                                prepared
                                    .execute_with_input::<Buffered, StoredTileOperand>(
                                        &client,
                                        LaunchOperands {
                                            partitioning: launcher.partitioning_arg(),
                                            operands:
                                                KernelOperandsLaunch::one_input_with_u32_scalar(
                                                    in_bound.arg(),
                                                    k,
                                                ),
                                            elements: [F32, F32, U32, U32],
                                            output_width_count: prepared.width(),
                                        },
                                        None,
                                        (out_b, Write::Replace),
                                        None,
                                        None,
                                    )
                                    .expect("executes");
                                let got = u32::from_bytes(&client.read_one(out_h).expect("read"))
                                    .to_vec();
                                assert_eq!(
                                    &got[..exp_idxs.len()],
                                    exp_idxs.as_slice(),
                                    "Indices {order:?} {nan_order:?} k={k}"
                                );
                            }
                            ReduceWrites::Both => {
                                let (got_v, got_i) = execute_cube_f32_both(
                                    &client,
                                    &prepared,
                                    1,
                                    cols,
                                    slot_cap,
                                    &row,
                                    &vec![99.0; slot_cap],
                                    &vec![99; slot_cap],
                                    k,
                                );
                                for s in 0..exp_vals.len() {
                                    assert_f32_bits_or_nan(
                                        got_v[s],
                                        exp_vals[s],
                                        &format!("Both val {order:?} {nan_order:?} k={k} s={s}"),
                                    );
                                    assert_eq!(
                                        got_i[s], exp_idxs[s],
                                        "Both idx {order:?} {nan_order:?} k={k} s={s}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // Verify signed integer sentinel (`i32::MIN`) when k > row_len.
        let int_row = vec![-10i32, 42, -10, 7, 42];
        let int_slots = 8usize;
        let int_fixture = TopKFixture {
            rows: 1,
            cols: int_row.len(),
            slots: int_slots,
            elem: I32,
            writes: ReduceWrites::Both,
            runtime_k: true,
        };
        let int_prepared = PreparedLaunch::prepare_composable(
            &hw,
            &int_fixture,
            &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
        )
        .expect("i32 prepares");
        let launcher = int_prepared.launcher(&client).expect("launcher");
        let in_h = client.create_from_slice(i32::as_bytes(&int_row));
        let out_h = client.create_from_slice(i32::as_bytes(&[0i32; 8]));
        let idx_h = client.create_from_slice(u32::as_bytes(&[0u32; 8]));
        let in_b = launcher
            .arg(
                TensorHandle::new_contiguous([1, int_row.len()], in_h, I32).binding(),
                I32,
            )
            .dimensions(&[BATCH, REDUCED])
            .boundary(BoundaryPolicy::Overhanging(Boundary::Zero))
            .vectorize(1)
            .build()
            .expect("in binds");
        let out_b = launcher
            .arg(
                TensorHandle::new_contiguous([1, int_slots], out_h.clone(), I32).binding(),
                I32,
            )
            .dimensions(&[BATCH, SLOTS])
            .vectorize(1)
            .build()
            .expect("out binds");
        let idx_b = launcher
            .arg(
                TensorHandle::new_contiguous([1, int_slots], idx_h.clone(), U32).binding(),
                U32,
            )
            .dimensions(&[BATCH, SLOTS])
            .vectorize(1)
            .build()
            .expect("idx binds");
        int_prepared
            .execute_with_input::<Buffered, StoredTileOperand>(
                &client,
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands: KernelOperandsLaunch::one_input_with_u32_scalar(in_b.arg(), 8),
                    elements: [I32, I32, U32, I32],
                    output_width_count: int_prepared.width(),
                },
                None,
                (out_b, Write::Replace),
                Some(idx_b.arg()),
                None,
            )
            .expect("i32 executes");
        let got_v = i32::from_bytes(&client.read_one(out_h).expect("read")).to_vec();
        let got_i = u32::from_bytes(&client.read_one(idx_h).expect("read")).to_vec();
        assert_eq!(
            got_v,
            vec![42, 42, 7, -10, -10, i32::MIN, i32::MIN, i32::MIN]
        );
        assert_eq!(got_i, vec![1, 4, 3, 0, 2, u32::MAX, u32::MAX, u32::MAX]);
    }

    #[test]
    fn hypercube_radix_top_k_multi_cube_matches_reference_and_resets_arrivals_cpu() {
        let client = cubecl::test_device().client();
        let mut hw = Hardware::from_client(&client);
        // CpuRuntime sets device_memory_scope = false by default; enable it on this cloned
        // Hardware so multi-cube HypercubeRadixTopK executes end-to-end on CPU.
        devices::features(&mut hw).device_memory_scope = true;

        let rows = 2usize;
        let cols = 600usize;
        let slot_cap = 288usize;

        for order in [TopKOrder::Score, TopKOrder::Index] {
            let fixture = TopKFixture {
                rows,
                cols,
                slots: slot_cap,
                elem: F32,
                writes: ReduceWrites::Both,
                runtime_k: true,
            };
            let settings = ScopeSettings::Hypercube(HypercubeCompositionSettings {
                unit_line_count: 1,
                top_k_method: CubeTopKMethod::Radix,
                top_k_order: order,
                ..HypercubeCompositionSettings::DEFAULT
            });
            let prepared = PreparedLaunch::prepare_composable_with_workspace(
                &hw,
                &fixture,
                &settings,
                WorkspacePolicy::Unbounded,
            )
            .expect("hypercube radix prepares");
            assert!(matches!(
                prepared.blueprint().node_at(0),
                Some(MicrokernelNode::Reduce(
                    ReduceMicrokernel::HypercubeRadixTopK(_)
                ))
            ));
            let layout = prepared.workspace_layout().expect("workspace layout");
            let partial_count = prepared.concrete_space().extent(PARTIALS);
            let part_count = (partial_count / slot_cap) as u32;
            assert!(
                part_count >= 2,
                "expected multi-cube split along REDUCED, got part_count={part_count}"
            );

            // Allocate one shared arrival buffer zeroed ONCE and reused across two launches!
            let arrivals_h =
                client.create_from_slice(u32::as_bytes(&vec![0u32; layout.arrival_count]));
            let partials_h = client.empty(layout.partials_bytes);
            let partial_idxs_h = client.empty(layout.partial_indices_bytes);

            let launcher = prepared.launcher(&client).expect("launcher");

            for (run_idx, k) in [(0usize, 17u32), (1usize, 280u32)] {
                let mut input = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        // Deliberate ties spanning across slice boundaries!
                        let bucket = ((c * 13 + r * 29 + run_idx * 7) % 41) as i32 - 20;
                        input[r * cols + c] = (bucket as f32) * 0.5;
                    }
                }
                let in_h = client.create_from_slice(f32::as_bytes(&input));
                let out_h = client.create_from_slice(f32::as_bytes(&vec![-999.0; rows * slot_cap]));
                let idx_h = client.create_from_slice(u32::as_bytes(&vec![999u32; rows * slot_cap]));

                let in_b = launcher
                    .arg(
                        TensorHandle::new_contiguous([rows, cols], in_h, F32).binding(),
                        F32,
                    )
                    .dimensions(&[BATCH, REDUCED])
                    .boundary(BoundaryPolicy::Overhanging(Boundary::Zero))
                    .vectorize(1)
                    .build()
                    .expect("in binds");
                let out_b = launcher
                    .arg(
                        TensorHandle::new_contiguous([rows, slot_cap], out_h.clone(), F32)
                            .binding(),
                        F32,
                    )
                    .dimensions(&[BATCH, SLOTS])
                    .vectorize(1)
                    .build()
                    .expect("out binds");
                let idx_b = launcher
                    .arg(
                        TensorHandle::new_contiguous([rows, slot_cap], idx_h.clone(), U32)
                            .binding(),
                        U32,
                    )
                    .dimensions(&[BATCH, SLOTS])
                    .vectorize(1)
                    .build()
                    .expect("idx binds");
                let p_b = launcher
                    .arg(
                        TensorHandle::new_contiguous(
                            [rows, partial_count],
                            partials_h.clone(),
                            F32,
                        )
                        .binding(),
                        F32,
                    )
                    .dimensions(&[BATCH, PARTIALS])
                    .vectorize(1)
                    .build()
                    .expect("partials bind");
                let pi_b = launcher
                    .arg(
                        TensorHandle::new_contiguous(
                            [rows, partial_count],
                            partial_idxs_h.clone(),
                            U32,
                        )
                        .binding(),
                        U32,
                    )
                    .dimensions(&[BATCH, PARTIALS])
                    .vectorize(1)
                    .build()
                    .expect("partial_indices bind");
                let arrivals_arg =
                    TensorHandle::new_contiguous([layout.arrival_count], arrivals_h.clone(), U32)
                        .binding()
                        .into_tensor_arg()
                        .into_buffer_arg();

                prepared
                    .execute_hypercube::<Buffered, StoredTileOperand>(
                        &client,
                        LaunchOperands {
                            partitioning: launcher.partitioning_arg(),
                            operands: KernelOperandsLaunch::one_input_with_two_u32_scalars(
                                in_b.arg(),
                                part_count,
                                k,
                            ),
                            elements: [F32, F32, U32, F32],
                            output_width_count: prepared.width(),
                        },
                        None,
                        (out_b, Write::Replace),
                        HypercubeMergeArgs {
                            aux_out0: Some(idx_b.arg()),
                            aux_out1: Some(pi_b.arg()),
                            slots: Some(p_b.arg()),
                            arrivals: Some(arrivals_arg),
                        },
                        None,
                    )
                    .expect("hypercube radix top-k executes");

                // Arrivals counter MUST be reset to 0 after each launch.
                let arrivals_after =
                    u32::from_bytes(&client.read_one(arrivals_h.clone()).expect("read arrivals"))
                        .to_vec();
                assert_eq!(
                    arrivals_after,
                    vec![0u32; layout.arrival_count],
                    "arrivals must reset to 0 after run {run_idx} ({order:?}, k={k})"
                );

                let got_vals =
                    f32::from_bytes(&client.read_one(out_h).expect("read vals")).to_vec();
                let got_idxs =
                    u32::from_bytes(&client.read_one(idx_h).expect("read idxs")).to_vec();
                for r in 0..rows {
                    let row = &input[r * cols..(r + 1) * cols];
                    let (exp_vals, exp_idxs) =
                        host_reference_f32(row, k as usize, slot_cap, order, NanOrder::Highest);
                    for s in 0..exp_vals.len() {
                        assert_f32_bits_or_nan(
                            got_vals[r * slot_cap + s],
                            exp_vals[s],
                            &format!("hc {order:?} run={run_idx} k={k} r={r} s={s}"),
                        );
                        assert_eq!(
                            got_idxs[r * slot_cap + s],
                            exp_idxs[s],
                            "hc idx {order:?} run={run_idx} k={k} r={r} s={s}"
                        );
                    }
                }
            }
        }
    }
}
