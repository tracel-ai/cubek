//! Structural extraction and per-scope launch preparation helpers for
//! [`Pattern::AttentionDiamond`](crate::compile::Pattern::AttentionDiamond) stages.

use core::num::NonZeroUsize;

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::space::{ComputeScope, CubeOrder, UnitCube};
use cubecl::tile::{Dimension, Level, Levels, Partitioning, Space};
use cubek_microkernel::arrival::HypercubeArrivalGate;
use cubek_microkernel::attention::cube::{
    CubeStagedAttentionMicrokernel, CubeStagedAttentionMicrokernelSettings,
    CubeUnstagedAttentionMicrokernel, CubeUnstagedAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::hypercube::{
    HypercubeUnstagedAttentionMicrokernel, HypercubeUnstagedAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::unit::{
    UnitAttentionMicrokernel, UnitAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::{
    AttentionCacheKind, AttentionOperands, AttentionReading, AttentionVisibility,
    AttentionWorkItem, B, D, DV, G, KV, Q, QueryPlacement, S,
};
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::operand::{OperandSpec, ProjectionKind, TensorId};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::compile::StagePlan;
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};
use crate::prepare::contraction::total_workspace_bytes;
use crate::prepare::preparer::PreparedStage;
use crate::problem::{ElementaryProblem, MapOp};
use crate::settings::{
    CubeCompositionSettings, HypercubeCompositionSettings, UnitCompositionSettings,
};

const NOT_ATTENTION_DIAMOND: &str =
    "attention launch preparer expects Contract -> OnlineSoftmax -> Contract stages";
const EMPTY_ATTENTION_EXTENT: &str =
    "attention requires non-zero batch, head, query, head_dim, and value_dim extents";
const PACKED_REQUIRES_HYPERCUBE_OR_STAGED: &str = "packed codebook KV caches require hypercube shuffle or cube staged (without QJL residual) attention";
const ARRIVAL_SHARED_MEMORY_BYTES: usize = size_of::<u32>();

/// Extracted structural dimensions, element types, cache layout, and visibility of an attention
/// diamond stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionSpecs {
    /// Batch extent.
    pub batch_count: usize,
    /// Number of key/value heads.
    pub kv_head_count: usize,
    /// Number of query heads per key/value head.
    pub group_count: usize,
    /// Number of query positions per sequence.
    pub query_count: usize,
    /// Number of key/value positions per sequence.
    pub key_count: usize,
    /// Key/query head dimension extent.
    pub head_dim_count: usize,
    /// Value/output head dimension extent.
    pub value_dim_count: usize,
    /// Per-operand logical storage element types (`query`, `key`, `value`, `out`).
    pub elements: AttentionOperands<ElemType>,
    /// Accumulation element type.
    pub accum_elem: ElemType,
    /// Cache storage layout (`Sequences`, `Pages`, or `Packed`).
    pub cache_kind: AttentionCacheKind,
    /// Whether a packed codebook cache carries a QJL residual sign fix-up.
    pub has_qjl_residual: bool,
    /// Key codebook bit width when packed (`0` when unquantized).
    pub key_bits: u8,
    /// Value codebook bit width when packed (`0` when unquantized).
    pub value_bits: u8,
    /// Visibility mask derived from any `AttentionMask` map node.
    pub visibility: AttentionVisibility,
    /// Size in bytes of one output element.
    pub out_elem_size_bytes: usize,
}

impl AttentionSpecs {
    /// Builds the [`AttentionWorkItem`] passed to `cubek-microkernel` attention microkernels.
    pub fn work_item(&self) -> AttentionWorkItem {
        AttentionWorkItem {
            elements: self.elements,
            sum: self.accum_elem,
            reading: match self.cache_kind {
                AttentionCacheKind::Pages { .. } => AttentionReading::AsStored,
                AttentionCacheKind::Sequences | AttentionCacheKind::Packed => {
                    AttentionReading::Rounded
                }
            },
            cache: self.cache_kind,
            group: self.group_count,
            head_dim: self.head_dim_count,
            val_dim: self.value_dim_count,
        }
    }

    /// Builds the canonical 7-axis attention [`Space`].
    pub fn space(&self) -> Space {
        Space::new(&[
            (B, self.batch_count),
            (KV, self.kv_head_count),
            (G, self.group_count),
            (Q, self.query_count),
            (S, self.key_count),
            (D, self.head_dim_count),
            (DV, self.value_dim_count),
        ])
    }

    fn output_element_count(&self) -> usize {
        self.batch_count
            .saturating_mul(self.kv_head_count)
            .saturating_mul(self.group_count)
            .saturating_mul(self.query_count)
            .saturating_mul(self.value_dim_count)
    }

    fn admit_extents(&self) -> Result<(), Decline> {
        if [
            self.batch_count,
            self.kv_head_count,
            self.group_count,
            self.query_count,
            self.head_dim_count,
            self.value_dim_count,
        ]
        .contains(&0)
        {
            return Err(Decline::Unserved {
                why: EMPTY_ATTENTION_EXTENT,
            });
        }
        Ok(())
    }
}

/// Structurally extracts [`AttentionSpecs`] from a [`StagePlan`] classified as
/// `Pattern::AttentionDiamond`.
///
/// # Errors
///
/// Returns [`Decline::Unserved`] if `stage` does not match `Contract -> [Map] ->
/// Reduce(OnlineSoftmax) -> Contract` or has invalid extents/dimensions.
pub fn extract_attention(stage: &StagePlan) -> Result<AttentionSpecs, Decline> {
    let nodes = &stage.problem.nodes;
    let softmax_idx = nodes
        .iter()
        .position(|node| {
            matches!(
                node.problem,
                ElementaryProblem::Reduce {
                    algebra: Algebra::OnlineSoftmax,
                    ..
                }
            )
        })
        .ok_or(Decline::Unserved {
            why: NOT_ATTENTION_DIAMOND,
        })?;

    let s_dim = match &nodes[softmax_idx].problem {
        ElementaryProblem::Reduce { dims, .. } if dims.len() == 1 => dims[0],
        _ => {
            return Err(Decline::Unserved {
                why: NOT_ATTENTION_DIAMOND,
            });
        }
    };

    let qk_node = nodes[..softmax_idx]
        .iter()
        .find(|n| matches!(n.problem, ElementaryProblem::Contract { .. }))
        .ok_or(Decline::Unserved {
            why: NOT_ATTENTION_DIAMOND,
        })?;
    let pv_node = nodes[softmax_idx + 1..]
        .iter()
        .find(|n| matches!(n.problem, ElementaryProblem::Contract { .. }))
        .ok_or(Decline::Unserved {
            why: NOT_ATTENTION_DIAMOND,
        })?;

    let (d_dim, accum_elem) = match &qk_node.problem {
        ElementaryProblem::Contract {
            dims, accum_elem, ..
        } if dims.len() == 1 => (dims[0], *accum_elem),
        _ => {
            return Err(Decline::Unserved {
                why: NOT_ATTENTION_DIAMOND,
            });
        }
    };
    let ElementaryProblem::Contract { dims: pv_dims, .. } = &pv_node.problem else {
        return Err(Decline::Unserved {
            why: NOT_ATTENTION_DIAMOND,
        });
    };
    if pv_dims.as_slice() != [s_dim] {
        return Err(Decline::Unserved {
            why: NOT_ATTENTION_DIAMOND,
        });
    }

    if qk_node.inputs.len() != 2 || pv_node.inputs.len() != 2 || pv_node.outputs.is_empty() {
        return Err(Decline::Unserved {
            why: NOT_ATTENTION_DIAMOND,
        });
    }
    let q_spec = find_operand(&stage.problem.operands, qk_node.inputs[0])?;
    let k_spec = find_operand(&stage.problem.operands, qk_node.inputs[1])?;
    let v_spec = find_operand(&stage.problem.operands, pv_node.inputs[1])?;
    let out_id = stage
        .problem
        .outputs
        .first()
        .copied()
        .ok_or(Decline::Unserved {
            why: NOT_ATTENTION_DIAMOND,
        })?;
    let out_spec = find_operand(&stage.problem.operands, out_id)?;

    let space = &stage.problem.space;
    let q_dim = q_spec
        .dims
        .iter()
        .rev()
        .copied()
        .find(|&dim| dim != d_dim && !k_spec.dims.contains(&dim))
        .unwrap_or(Q);
    let dv_dim = v_spec
        .dims
        .iter()
        .rev()
        .copied()
        .find(|&dim| dim != s_dim && out_spec.dims.contains(&dim))
        .ok_or(Decline::Unserved {
            why: NOT_ATTENTION_DIAMOND,
        })?;

    let (batch_count, kv_head_count, group_count) =
        extract_batch_and_heads(space, q_spec, k_spec, q_dim, d_dim, s_dim);

    let (cache_kind, has_qjl_residual, key_bits, value_bits) =
        extract_cache_kind(k_spec, v_spec, space);

    let visibility = extract_visibility(nodes, space);
    let elements = AttentionOperands {
        query: q_spec.storage_elem,
        key: k_spec.storage_elem,
        value: v_spec.storage_elem,
        out: out_spec.storage_elem,
    };
    let accum = match accum_elem {
        ElemType::Float(_) => accum_elem,
        _ => ElemType::Float(FloatKind::F32),
    };

    let specs = AttentionSpecs {
        batch_count,
        kv_head_count,
        group_count,
        query_count: space.extent(q_dim),
        key_count: space.extent(s_dim),
        head_dim_count: space.extent(d_dim),
        value_dim_count: space.extent(dv_dim),
        elements,
        accum_elem: accum,
        cache_kind,
        has_qjl_residual,
        key_bits,
        value_bits,
        visibility,
        out_elem_size_bytes: out_spec.storage_elem.size().max(1),
    };
    specs.admit_extents()?;
    Ok(specs)
}

/// Prepares a unit-scope attention stage (feature-less fallback floor).
///
/// # Errors
///
/// Returns [`Decline::Unserved`] when the hardware or cache layout is unsupported.
pub fn prepare_unit_attention(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &UnitCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    let specs = extract_attention(stage)?;
    if matches!(specs.cache_kind, AttentionCacheKind::Packed) {
        return Err(Decline::Unserved {
            why: PACKED_REQUIRES_HYPERCUBE_OR_STAGED,
        });
    }
    let item = specs.work_item();
    let microkernel =
        UnitAttentionMicrokernel::best(hw, &item, &UnitAttentionMicrokernelSettings::DEFAULT)?;
    let dispatch_plane = hw.dispatch_plane_size().max(1);
    let max_units = hw.properties.hardware.max_units_per_cube.max(1);
    let target_units = settings.units_per_cube_count.clamp(1, max_units);
    let plane_width = target_units.min(dispatch_plane).max(1);
    let planes = (target_units / plane_width).max(1) as usize;
    let unit_cube = UnitCube {
        plane_unit_count: plane_width as usize,
        plane_count: planes,
    };
    let levels = microkernel
        .tiling()
        .launch_units(&[Q, G, B, KV], unit_cube)
        .build();
    let partitioning = Partitioning::new(specs.space(), levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width,
            shared_memory: 0,
        },
    )?;
    let output_shape = validate_attention_sink(hw, &grid, &specs, Scope::Unit, contract)?;
    let mut estimate = KernelEstimate::from(&grid);
    let instance = partitioning.box_of(ComputeScope::Unit);
    let cube_space = Space::new(
        &instance
            .extents()
            .map(|(dimension, extent)| match dimension == Q {
                true => (dimension, extent * unit_cube.units()),
                false => (dimension, extent),
            })
            .collect::<Vec<_>>(),
    );
    microkernel.estimate(&item, &cube_space, grid.planes(), &mut estimate);
    let kernel_partitioning = with_dynamic_attention_dims(&partitioning);
    let blueprint = CompositionBlueprint::for_unit_attention(
        kernel_partitioning,
        microkernel,
        specs.visibility,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: total_workspace_bytes(&stage.scratch),
        estimate: Some(estimate),
    })
}

/// Prepares a cube-scope attention stage, preferring staged fragment MMA and falling back to
/// unstaged shuffle planes.
///
/// # Errors
///
/// Returns [`Decline::Unserved`] when the hardware lacks a committed plane width or required
/// features, or when a packed QJL cache is passed.
pub fn prepare_cube_attention(
    hw: &Hardware,
    stage: &StagePlan,
    _settings: &CubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    let specs = extract_attention(stage)?;
    if specs.has_qjl_residual {
        return Err(Decline::Unserved {
            why: PACKED_REQUIRES_HYPERCUBE_OR_STAGED,
        });
    }
    let plane_width = hw.plane_dim()?;
    let item = specs.work_item();

    if let Ok(microkernel) = CubeStagedAttentionMicrokernel::best(
        hw,
        &item,
        &CubeStagedAttentionMicrokernelSettings::DEFAULT,
    ) {
        let levels = cube_walk_levels(microkernel.tiling(), None);
        let partitioning = Partitioning::new(specs.space(), levels);
        let cube_box = partitioning.box_of(ComputeScope::Cube);
        let stage_space = Space::new(
            &cube_box
                .extents()
                .map(|(dimension, extent)| match dimension == S {
                    true => (dimension, microkernel.seq_kv()),
                    false => (dimension, extent),
                })
                .collect::<Vec<_>>(),
        );
        let storage = microkernel.stage_storage(&stage_space);
        let shared_memory = microkernel.shared_memory(hw, &item, &storage);
        if let Ok(grid) = Grid::new(
            hw,
            &partitioning,
            CubeResources {
                plane_width,
                shared_memory,
            },
        ) {
            let output_shape = validate_attention_sink(hw, &grid, &specs, Scope::Cube, contract)?;
            let mut estimate = KernelEstimate::from(&grid);
            let cube_space = partitioning.box_of(ComputeScope::Cube);
            microkernel.estimate(&item, &cube_space, grid.planes(), &mut estimate);
            let blueprint = CompositionBlueprint::for_cube_staged_attention(
                with_dynamic_attention_dims(&partitioning),
                microkernel,
                storage,
                specs.visibility,
                false,
            );
            return Ok(PreparedStage {
                blueprint,
                grid,
                output_shape,
                workspace_bytes: total_workspace_bytes(&stage.scratch),
                estimate: Some(estimate),
            });
        }
    }

    if matches!(specs.cache_kind, AttentionCacheKind::Packed) {
        return Err(Decline::Unserved {
            why: PACKED_REQUIRES_HYPERCUBE_OR_STAGED,
        });
    }

    let microkernel = CubeUnstagedAttentionMicrokernel::best(
        hw,
        &item,
        &CubeUnstagedAttentionMicrokernelSettings::DEFAULT,
    )?;
    let levels = cube_walk_levels(microkernel.tiling(), microkernel.page_steps());
    let partitioning = Partitioning::new(specs.space(), levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width,
            shared_memory: microkernel.shared_memory(&item),
        },
    )?;
    let output_shape = validate_attention_sink(hw, &grid, &specs, Scope::Cube, contract)?;
    let mut estimate = KernelEstimate::from(&grid);
    let cube_space = partitioning.box_of(ComputeScope::Cube);
    microkernel.estimate(&item, &cube_space, grid.planes(), &mut estimate);
    let blueprint = CompositionBlueprint::for_cube_shuffle_attention(
        with_dynamic_attention_dims(&partitioning),
        microkernel,
        specs.value_dim_count,
        specs.visibility,
        false,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: total_workspace_bytes(&stage.scratch),
        estimate: Some(estimate),
    })
}

/// Prepares a hypercube-scope split-keys last-arrival shuffle attention stage (serving float,
/// `e4m3`, paged, and packed+QJL KV caches).
///
/// # Errors
///
/// Returns [`Decline::Unserved`] when cross-cube arrival or plane features are absent.
pub fn prepare_hypercube_attention(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &HypercubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    let specs = extract_attention(stage)?;
    HypercubeArrivalGate::runs_on(hw)?;
    let plane_width = hw.plane_dim()?;
    let splits =
        NonZeroUsize::new((settings.split_count as usize).max(2)).expect("max(2) is non-zero");
    let item = specs.work_item();
    let microkernel = HypercubeUnstagedAttentionMicrokernel::best(
        hw,
        &item,
        &HypercubeUnstagedAttentionMicrokernelSettings::DEFAULT,
    )?;
    let merge = microkernel.cubes_merge(
        &item,
        splits,
        NonZeroUsize::new(microkernel.cube().seq_q().max(1)).expect("max(1) is non-zero"),
    );
    let walked = match microkernel.cube().page_steps() {
        Some(steps) => microkernel.cube().tiling().walk(&[(S, steps.get())]),
        None => microkernel.cube().tiling(),
    };
    let levels = walked
        .cubes(&[Q, G, S])
        .across(S, splits.get())
        .interleaved(S)
        .batches(&[B, KV])
        .build();
    let partitioning = Partitioning::new(specs.space(), levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width,
            shared_memory: microkernel.shared_memory(&item) + ARRIVAL_SHARED_MEMORY_BYTES,
        },
    )?;
    let output_shape = validate_attention_sink(hw, &grid, &specs, Scope::Hypercube, contract)?;
    let mut estimate = KernelEstimate::from(&grid);
    let cube_space = partitioning.box_of(ComputeScope::Cube);
    microkernel.estimate(&item, &cube_space, grid.planes(), &mut estimate);
    let packed = matches!(specs.cache_kind, AttentionCacheKind::Packed);
    let blueprint = CompositionBlueprint::for_hypercube_last_arrival_shuffle_attention(
        with_dynamic_attention_dims(&partitioning),
        microkernel,
        merge,
        specs.visibility,
        packed,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: total_workspace_bytes(&stage.scratch),
        estimate: Some(estimate),
    })
}

fn cube_walk_levels(step: Levels, page_steps: Option<NonZeroUsize>) -> Vec<Level> {
    let walked = match page_steps {
        Some(steps) => step.walk(&[(S, steps.get())]),
        None => step,
    };
    walked
        .walk_every(&[S])
        .cubes(&[Q, G])
        .cubes(&[B, KV])
        .build()
}

fn with_dynamic_attention_dims(partitioning: &Partitioning) -> Partitioning {
    Partitioning::new(
        partitioning.space().clone().with_dynamic(&[B, Q, S]),
        partitioning.levels().to_vec(),
    )
}

fn validate_attention_sink(
    hw: &Hardware,
    grid: &Grid,
    specs: &AttentionSpecs,
    scope: Scope,
    contract: Option<&SinkContract>,
) -> Result<SinkOutputShape, Decline> {
    let output_shape = SinkOutputShape {
        width_count: 1,
        element_count: specs.output_element_count(),
        elem_size_bytes: specs.out_elem_size_bytes,
        cube_dim: grid.launch.cube_dim,
        cube_count: grid.launch.cube_count.clone(),
        cube_order: CubeOrder::RowMajor,
    };
    if let Some(sink_contract) = contract {
        let validation = SinkValidationInput {
            contract: *sink_contract,
            output_shape: output_shape.clone(),
            base_shared_memory_bytes: grid.shared_memory,
            scope,
            supports_sink: !matches!(scope, Scope::Hypercube),
            has_uniform_control_flow: true,
            supports_region_handoff: false,
        };
        SinkValidator::new()
            .validate(hw, &validation)
            .map_err(SinkError::into_decline)?;
    }
    Ok(output_shape)
}

fn find_operand(operands: &[OperandSpec], id: TensorId) -> Result<&OperandSpec, Decline> {
    operands
        .iter()
        .find(|spec| spec.id == id)
        .ok_or(Decline::Unserved {
            why: NOT_ATTENTION_DIAMOND,
        })
}

fn extract_batch_and_heads(
    space: &Space,
    q_spec: &OperandSpec,
    k_spec: &OperandSpec,
    q_dim: Dimension,
    d_dim: Dimension,
    s_dim: Dimension,
) -> (usize, usize, usize) {
    let shared: Vec<Dimension> = k_spec
        .dims
        .iter()
        .copied()
        .filter(|&dim| dim != s_dim && dim != d_dim && q_spec.dims.contains(&dim))
        .collect();
    let group_dims: Vec<Dimension> = q_spec
        .dims
        .iter()
        .copied()
        .filter(|&dim| dim != q_dim && dim != d_dim && !shared.contains(&dim))
        .collect();
    let (batch_count, kv_head_count) = match shared.as_slice() {
        [] => (1, 1),
        [kv] => (1, space.extent(*kv)),
        [rest @ .., kv] => (
            rest.iter().fold(1usize, |acc, &d| acc * space.extent(d)),
            space.extent(*kv),
        ),
    };
    let group_count = group_dims
        .iter()
        .fold(1usize, |acc, &d| acc * space.extent(d));
    (batch_count, kv_head_count, group_count)
}

fn extract_cache_kind(
    k_spec: &OperandSpec,
    v_spec: &OperandSpec,
    _space: &Space,
) -> (AttentionCacheKind, bool, u8, u8) {
    if let Some(cb) = &k_spec.codebook {
        let value_bits = v_spec
            .codebook
            .as_ref()
            .map_or(cb.value_bits, |v| v.value_bits);
        return (
            AttentionCacheKind::Packed,
            cb.has_qjl_residual,
            cb.value_bits,
            value_bits,
        );
    }
    if let ProjectionKind::Paged {
        page_size_count, ..
    } = k_spec.projection
    {
        return (
            AttentionCacheKind::Pages {
                page_size: page_size_count as usize,
            },
            false,
            0,
            0,
        );
    }
    (AttentionCacheKind::Sequences, false, 0, 0)
}

fn extract_visibility(
    nodes: &[crate::problem::ProblemNode],
    _space: &Space,
) -> AttentionVisibility {
    for node in nodes {
        if let ElementaryProblem::Map(MapOp::AttentionMask { causal, .. }) = node.problem {
            return if causal {
                AttentionVisibility::Causal {
                    queries: QueryPlacement::Last,
                }
            } else {
                AttentionVisibility::Attended
            };
        }
    }
    AttentionVisibility::Attended
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{FloatKind, UIntKind};
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubek_std::algebra::Semiring;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::{CodebookSpec, NodeId};

    use crate::compile::Pattern;
    use crate::plan::ExecutionPlan;
    use crate::prepare::cube::CubeLaunchPreparer;
    use crate::prepare::hypercube::HypercubeLaunchPreparer;
    use crate::prepare::preparer::LaunchPreparer;
    use crate::prepare::unit::UnitLaunchPreparer;
    use crate::problem::{ProblemComposition, ProblemNode};
    use crate::settings::ScopeSettings;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    fn spec(id: u16, dims: &[Dimension], elem: ElemType) -> OperandSpec {
        let value = match elem {
            ElemType::Float(FloatKind::F16) => QuantValue::F16,
            ElemType::Float(FloatKind::BF16) => QuantValue::BF16,
            ElemType::Float(FloatKind::F32) => QuantValue::F32,
            ElemType::Float(FloatKind::E4M3) => QuantValue::E4M3,
            _ => QuantValue::F32,
        };
        OperandSpec {
            id: TensorId::new(id),
            scheme: QuantScheme::new(value, QuantStore::Native),
            storage_elem: elem,
            dims: dims.to_vec(),
            codebook: None,
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test fixture builder covering dtype, shape, mask, paging, and packed+QJL combinations"
    )]
    fn attention_composition(
        q_elem: ElemType,
        k_elem: ElemType,
        v_elem: ElemType,
        out_elem: ElemType,
        queries: usize,
        keys: usize,
        causal: bool,
        page_size: Option<u32>,
        packed_qjl: bool,
    ) -> ProblemComposition {
        let mut operands = vec![
            spec(0, &[B, KV, G, Q, D], q_elem),
            spec(1, &[B, KV, S, D], k_elem),
            spec(2, &[B, KV, S, DV], v_elem),
            spec(3, &[B, KV, G, Q, S], F32),
            spec(4, &[B, KV, G, Q, S], F32),
            spec(5, &[B, KV, G, Q, out_dim()], out_elem),
        ];
        if let Some(ps) = page_size {
            operands.push(spec(6, &[B], U32));
            operands[1].projection = ProjectionKind::Paged {
                page_table_input: TensorId::new(6),
                page_size_count: ps,
            };
            operands[2].projection = ProjectionKind::Paged {
                page_table_input: TensorId::new(6),
                page_size_count: ps,
            };
        }
        if packed_qjl {
            operands[1].codebook = Some(CodebookSpec {
                value_bits: 4,
                codebook_entry_count: 16,
                has_qjl_residual: true,
                qjl_coord_dim: Some(D),
            });
            operands[2].codebook = Some(CodebookSpec {
                value_bits: 4,
                codebook_entry_count: 16,
                has_qjl_residual: false,
                qjl_coord_dim: None,
            });
        }
        let mut nodes = vec![ProblemNode {
            id: NodeId::new(0),
            problem: ElementaryProblem::Contract {
                semiring: Semiring::AddMul,
                dims: vec![D],
                accum_elem: F32,
            },
            inputs: vec![TensorId::new(0), TensorId::new(1)],
            outputs: vec![TensorId::new(3)],
            subspace_dims: vec![B, KV, G, Q, S, D],
        }];
        let softmax_in = if causal {
            operands.push(spec(7, &[B, KV, G, Q, S], F32));
            nodes.push(ProblemNode {
                id: NodeId::new(1),
                problem: ElementaryProblem::Map(MapOp::AttentionMask {
                    causal: true,
                    window_input: None,
                    alibi: false,
                }),
                inputs: vec![TensorId::new(3)],
                outputs: vec![TensorId::new(7)],
                subspace_dims: vec![B, KV, G, Q, S],
            });
            TensorId::new(7)
        } else {
            TensorId::new(3)
        };
        nodes.push(ProblemNode {
            id: NodeId::new(2),
            problem: ElementaryProblem::Reduce {
                algebra: Algebra::OnlineSoftmax,
                dims: vec![S],
                runtime_k_input: None,
            },
            inputs: vec![softmax_in],
            outputs: vec![TensorId::new(4)],
            subspace_dims: vec![B, KV, G, Q, S],
        });
        nodes.push(ProblemNode {
            id: NodeId::new(3),
            problem: ElementaryProblem::Contract {
                semiring: Semiring::AddMul,
                dims: vec![S],
                accum_elem: F32,
            },
            inputs: vec![TensorId::new(4), TensorId::new(2)],
            outputs: vec![TensorId::new(5)],
            subspace_dims: vec![B, KV, G, Q, S, DV],
        });
        let mut inputs = vec![TensorId::new(0), TensorId::new(1), TensorId::new(2)];
        if page_size.is_some() {
            inputs.push(TensorId::new(6));
        }
        ProblemComposition {
            space: Space::new(&[
                (B, 1),
                (KV, 4),
                (G, 2),
                (Q, queries),
                (S, keys),
                (D, 64),
                (DV, 64),
            ]),
            operands,
            nodes,
            inputs,
            outputs: vec![TensorId::new(5)],
            dynamic_dims: vec![B, Q, S],
        }
    }

    const fn out_dim() -> Dimension {
        DV
    }

    #[test]
    fn extracts_and_prepares_float_dtypes_across_scopes() {
        let hw = devices::h100();
        for elem in [F16, BF16, F32] {
            let plan = ExecutionPlan::compile(
                &hw,
                attention_composition(elem, elem, elem, elem, 16, 128, true, None, false),
                &[],
            )
            .expect("attention compiles");
            assert_eq!(plan.stages().len(), 1);
            let stage = &plan.stages()[0];
            assert_eq!(stage.problem.pattern, Pattern::AttentionDiamond);
            let specs = extract_attention(stage).expect("extracts specs");
            assert_eq!(specs.elements.query, elem);
            assert!(specs.visibility.is_causal());

            let unit = UnitLaunchPreparer::new()
                .prepare(
                    &hw,
                    stage,
                    &ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
                    None,
                )
                .expect("unit prepares");
            assert!(unit.blueprint.unit_attention_at(0).is_some());

            let cube = CubeLaunchPreparer::new()
                .prepare(
                    &hw,
                    stage,
                    &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                    None,
                )
                .expect("cube prepares");
            assert!(
                cube.blueprint.cube_staged_attention_at(0).is_some()
                    || cube.blueprint.cube_shuffle_attention_at(0).is_some()
            );

            let hc = HypercubeLaunchPreparer::new()
                .prepare(
                    &hw,
                    stage,
                    &ScopeSettings::Hypercube(HypercubeCompositionSettings::DEFAULT),
                    None,
                )
                .expect("hypercube prepares");
            assert!(
                hc.blueprint
                    .hypercube_last_arrival_shuffle_attention_at(0)
                    .is_some()
            );
        }
    }

    #[test]
    fn extracts_e4m3_paged_and_packed_qjl_caches() {
        let hw = devices::h100();
        let e4m3_stage = ExecutionPlan::compile(
            &hw,
            attention_composition(F16, E4M3, E4M3, F16, 1, 256, false, None, false),
            &[],
        )
        .expect("e4m3 compiles")
        .stages()[0]
            .clone();
        let e4m3_specs = extract_attention(&e4m3_stage).expect("e4m3 extracts");
        assert_eq!(e4m3_specs.elements.key, E4M3);
        assert_eq!(e4m3_specs.elements.value, E4M3);

        let paged_stage = ExecutionPlan::compile(
            &hw,
            attention_composition(F16, F16, F16, F16, 1, 256, false, Some(64), false),
            &[],
        )
        .expect("paged compiles")
        .stages()[0]
            .clone();
        let paged_specs = extract_attention(&paged_stage).expect("paged extracts");
        assert_eq!(
            paged_specs.cache_kind,
            AttentionCacheKind::Pages { page_size: 64 }
        );

        let packed_stage = ExecutionPlan::compile(
            &hw,
            attention_composition(F16, F16, F16, F16, 1, 256, false, None, true),
            &[],
        )
        .expect("packed compiles")
        .stages()[0]
            .clone();
        let packed_specs = extract_attention(&packed_stage).expect("packed extracts");
        assert_eq!(packed_specs.cache_kind, AttentionCacheKind::Packed);
        assert!(packed_specs.has_qjl_residual);
        assert!(
            UnitLaunchPreparer::new()
                .prepare(
                    &hw,
                    &packed_stage,
                    &ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
                    None,
                )
                .is_err()
        );
        assert!(
            CubeLaunchPreparer::new()
                .prepare(
                    &hw,
                    &packed_stage,
                    &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                    None,
                )
                .is_err()
        );
    }

    #[test]
    fn declines_on_featureless_hardware_except_unit_floor() {
        let hw = devices::wgpu_no_subgroups();
        let stage = ExecutionPlan::compile(
            &hw,
            attention_composition(F32, F32, F32, F32, 8, 64, false, None, false),
            &[],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        assert!(
            UnitLaunchPreparer::new()
                .prepare(
                    &hw,
                    &stage,
                    &ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
                    None,
                )
                .is_ok()
        );
        let cube_err = CubeLaunchPreparer::new()
            .prepare(
                &hw,
                &stage,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                None,
            )
            .expect_err("cube declines without subgroups");
        assert!(!cube_err.is_broken());
        let hc_err = HypercubeLaunchPreparer::new()
            .prepare(
                &hw,
                &stage,
                &ScopeSettings::Hypercube(HypercubeCompositionSettings::DEFAULT),
                None,
            )
            .expect_err("hypercube declines without subgroups");
        assert!(!hc_err.is_broken());
    }
}
