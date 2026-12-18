//! Structural extraction and per-scope launch preparation helpers for
//! dual-contraction (streaming-bridge) stages.

use core::num::NonZeroUsize;

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, Level, Levels, Partitioning, Space, StageStorage};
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
use cubek_std::operand::{OperandBindingSpec, OperandSpec, ProjectionKind};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::blueprint::CompositionBlueprint;
use crate::planning::{AttentionMicrokernel, MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageExtractor, StageSinkCheck};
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
    /// Structurally extracts [`AttentionSpecs`] from a dual-contraction [`StagePlan`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match `Contract -> [Map] ->
    /// Reduce(OnlineSoftmax) -> Contract` or has invalid extents/dimensions.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let nodes = stage.problem.nodes();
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
        let q_spec = extractor.operand(qk_node.inputs[0], NOT_ATTENTION_DIAMOND)?;
        let k_spec = extractor.operand(qk_node.inputs[1], NOT_ATTENTION_DIAMOND)?;
        let v_spec = extractor.operand(pv_node.inputs[1], NOT_ATTENTION_DIAMOND)?;
        let out_id = stage
            .problem
            .outputs()
            .first()
            .copied()
            .ok_or(Decline::Unserved {
                why: NOT_ATTENTION_DIAMOND,
            })?;
        let out_spec = extractor.operand(out_id, NOT_ATTENTION_DIAMOND)?;
        let q_binding = extractor
            .binding(qk_node.inputs[0])
            .ok_or(Decline::Unserved {
                why: NOT_ATTENTION_DIAMOND,
            })?;
        let k_binding = extractor
            .binding(qk_node.inputs[1])
            .ok_or(Decline::Unserved {
                why: NOT_ATTENTION_DIAMOND,
            })?;
        let v_binding = extractor
            .binding(pv_node.inputs[1])
            .ok_or(Decline::Unserved {
                why: NOT_ATTENTION_DIAMOND,
            })?;
        let out_binding = extractor.binding(out_id).ok_or(Decline::Unserved {
            why: NOT_ATTENTION_DIAMOND,
        })?;

        let space = stage.problem.space();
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
            extract_cache_kind(k_spec, k_binding, v_binding);

        let visibility = extract_visibility(nodes);
        let elements = AttentionOperands {
            query: q_binding.storage_elem,
            key: k_binding.storage_elem,
            value: v_binding.storage_elem,
            out: out_binding.storage_elem,
        };
        let accum = match accum_elem {
            ElemType::Float(_) => accum_elem,
            _ => ElemType::Float(FloatKind::F32),
        };

        let specs = Self {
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
            out_elem_size_bytes: out_binding.storage_elem.size().max(1),
        };
        specs.admit_extents()?;
        Ok(specs)
    }
}

/// Pure launch preparer for attention diamond stages across unit, cube, and hypercube scopes.
pub struct AttentionPreparer;

impl AttentionPreparer {
    /// Prepares a unit-scope attention stage (feature-less fallback floor).
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when the hardware or cache layout is unsupported.
    pub fn prepare_unit(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        let specs = AttentionSpecs::extract(stage)?;
        if matches!(specs.cache_kind, AttentionCacheKind::Packed) {
            return Err(Decline::Unserved {
                why: PACKED_REQUIRES_HYPERCUBE_OR_STAGED,
            });
        }
        let item = specs.work_item();
        let microkernel =
            UnitAttentionMicrokernel::best(hw, &item, &UnitAttentionMicrokernelSettings::DEFAULT)?;
        let max_units = hw.properties.hardware.max_units_per_cube.max(1);
        let target_units = settings.units_per_cube_count.clamp(1, max_units);
        let (plane_width, unit_cube) = StageExtractor::unit_cube(hw, target_units);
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
        finalize_attention(
            hw,
            stage,
            contract,
            AttentionLaunch {
                specs: &specs,
                scope: Scope::Unit,
                partitioning: &partitioning,
                grid,
                storage: None,
            },
            AttentionMicrokernel::Unit {
                microkernel,
                visibility: specs.visibility,
            },
            |grid, estimate| microkernel.estimate(&item, &cube_space, grid.planes(), estimate),
        )
    }

    /// Prepares a cube-scope attention stage, preferring staged fragment MMA and falling back to
    /// unstaged shuffle planes.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when the hardware lacks a committed plane width or required
    /// features, or when a packed QJL cache is passed.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        _settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        let specs = AttentionSpecs::extract(stage)?;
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
                return finalize_attention(
                    hw,
                    stage,
                    contract,
                    AttentionLaunch {
                        specs: &specs,
                        scope: Scope::Cube,
                        partitioning: &partitioning,
                        grid,
                        storage: Some(storage),
                    },
                    AttentionMicrokernel::CubeStaged {
                        microkernel,
                        visibility: specs.visibility,
                        compact: false,
                    },
                    |grid, estimate| {
                        microkernel.estimate(&item, &cube_box, grid.planes(), estimate);
                    },
                );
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
        let cube_space = partitioning.box_of(ComputeScope::Cube);
        finalize_attention(
            hw,
            stage,
            contract,
            AttentionLaunch {
                specs: &specs,
                scope: Scope::Cube,
                partitioning: &partitioning,
                grid,
                storage: None,
            },
            AttentionMicrokernel::CubeShuffle {
                microkernel,
                value_dim_count: specs.value_dim_count,
                visibility: specs.visibility,
                compact: false,
            },
            |grid, estimate| microkernel.estimate(&item, &cube_space, grid.planes(), estimate),
        )
    }

    /// Prepares a hypercube-scope split-keys last-arrival shuffle attention stage (serving float,
    /// `e4m3`, paged, and packed+QJL KV caches).
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when cross-cube arrival or plane features are absent.
    pub fn prepare_hypercube(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &HypercubeCompositionSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        let specs = AttentionSpecs::extract(stage)?;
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
        let levels = walk_pages(microkernel.cube().tiling(), microkernel.cube().page_steps())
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
        let cube_space = partitioning.box_of(ComputeScope::Cube);
        let packed = matches!(specs.cache_kind, AttentionCacheKind::Packed);
        finalize_attention(
            hw,
            stage,
            contract,
            AttentionLaunch {
                specs: &specs,
                scope: Scope::Hypercube,
                partitioning: &partitioning,
                grid,
                storage: None,
            },
            AttentionMicrokernel::HypercubeLastArrivalShuffle {
                microkernel,
                merge,
                visibility: specs.visibility,
                packed,
            },
            |grid, estimate| microkernel.estimate(&item, &cube_space, grid.planes(), estimate),
        )
    }
}

struct AttentionLaunch<'a> {
    specs: &'a AttentionSpecs,
    scope: Scope,
    partitioning: &'a Partitioning,
    grid: Grid,
    storage: Option<StageStorage>,
}

fn finalize_attention(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    launch: AttentionLaunch<'_>,
    microkernel: AttentionMicrokernel,
    estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
) -> Result<PreparedStage, Decline> {
    let output_shape = StageSinkCheck::row_major(
        launch.scope,
        1,
        launch.specs.output_element_count(),
        launch.specs.out_elem_size_bytes,
        !matches!(launch.scope, Scope::Hypercube),
    )
    .validate(hw, &launch.grid, contract)?;
    let mut estimate = KernelEstimate::from(&launch.grid);
    estimate_fn(&launch.grid, &mut estimate);
    let kernel_partitioning = StageExtractor::with_dynamic_dims(launch.partitioning, &[B, Q, S]);
    let node = MicrokernelNode::Attention(microkernel);
    let blueprint = match launch.storage {
        Some(storage) => CompositionBlueprint::single_with(
            launch.scope,
            kernel_partitioning,
            node,
            storage,
            1,
            1,
        ),
        None => CompositionBlueprint::single(launch.scope, kernel_partitioning, node),
    };
    Ok(PreparedStage {
        blueprint,
        grid: launch.grid,
        output_shape,
        workspace_bytes: StageExtractor::new(stage).workspace_bytes(),
        estimate: Some(estimate),
    })
}

fn walk_pages(step: Levels, page_steps: Option<NonZeroUsize>) -> Levels {
    match page_steps {
        Some(steps) => step.walk(&[(S, steps.get())]),
        None => step,
    }
}

fn cube_walk_levels(step: Levels, page_steps: Option<NonZeroUsize>) -> Vec<Level> {
    walk_pages(step, page_steps)
        .walk_every(&[S])
        .cubes(&[Q, G])
        .cubes(&[B, KV])
        .build()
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
    k_binding: &OperandBindingSpec,
    v_binding: &OperandBindingSpec,
) -> (AttentionCacheKind, bool, u8, u8) {
    if let Some(cb) = &k_binding.codebook {
        let value_bits = v_binding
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

fn extract_visibility(nodes: &[crate::planning::ProblemNode]) -> AttentionVisibility {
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
    use cubecl::tile::Semiring;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::{CodebookSpec, NodeId, TensorId};

    use crate::plan::ExecutionPlan;
    use crate::planning::{ProblemCompositionParts, ProblemNode};
    use crate::prepare::cube::CubeLaunchPreparer;
    use crate::prepare::hypercube::HypercubeLaunchPreparer;
    use crate::prepare::preparer::LaunchPreparer;
    use crate::prepare::unit::UnitLaunchPreparer;
    use crate::problem::ProblemComposition;
    use crate::settings::ScopeSettings;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    fn spec(id: u16, dims: &[Dimension]) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            dims: dims.to_vec(),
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
    ) -> (ProblemComposition, Vec<OperandBindingSpec>) {
        let mut operands = vec![
            spec(0, &[B, KV, G, Q, D]),
            spec(1, &[B, KV, S, D]),
            spec(2, &[B, KV, S, DV]),
            spec(3, &[B, KV, G, Q, S]),
            spec(4, &[B, KV, G, Q, S]),
            spec(5, &[B, KV, G, Q, out_dim()]),
        ];
        let mut k_binding = OperandBindingSpec::plain(TensorId::new(1), k_elem);
        let mut v_binding = OperandBindingSpec::plain(TensorId::new(2), v_elem);
        if let Some(ps) = page_size {
            operands.push(spec(6, &[B]));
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
            k_binding = k_binding.with_codebook(CodebookSpec {
                value_bits: 4,
                codebook_entry_count: 16,
                has_qjl_residual: true,
                qjl_coord_dim: Some(D),
            });
            v_binding = v_binding.with_codebook(CodebookSpec {
                value_bits: 4,
                codebook_entry_count: 16,
                has_qjl_residual: false,
                qjl_coord_dim: None,
            });
        }
        let mut bindings = vec![
            OperandBindingSpec::plain(TensorId::new(0), q_elem),
            k_binding,
            v_binding,
            OperandBindingSpec::plain(TensorId::new(5), out_elem),
        ];
        if page_size.is_some() {
            bindings.push(OperandBindingSpec::plain(TensorId::new(6), U32));
        }
        let mut nodes = vec![ProblemNode {
            id: NodeId::new(0),
            problem: ElementaryProblem::Contract {
                semiring: Semiring::SumProd,
                dims: vec![D],
                accum_elem: F32,
            },
            inputs: vec![TensorId::new(0), TensorId::new(1)],
            outputs: vec![TensorId::new(3)],
            subspace_dims: vec![B, KV, G, Q, S, D],
        }];
        let softmax_in = if causal {
            operands.push(spec(7, &[B, KV, G, Q, S]));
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
                semiring: Semiring::SumProd,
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
        (
            ProblemComposition::from_parts(ProblemCompositionParts {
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
            }),
            bindings,
        )
    }

    const fn out_dim() -> Dimension {
        DV
    }

    #[test]
    fn extracts_and_prepares_float_dtypes_across_scopes() {
        let hw = devices::h100();
        for elem in [F16, BF16, F32] {
            let (comp, bindings) =
                attention_composition(elem, elem, elem, elem, 16, 128, true, None, false);
            let plan = ExecutionPlan::plan(&hw, comp, &bindings).expect("attention compiles");
            assert_eq!(plan.stages().len(), 1);
            let stage = &plan.stages()[0];
            assert!(stage.problem.has_dual_contraction());
            let specs = AttentionSpecs::extract(stage).expect("extracts specs");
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
            assert!(matches!(
                unit.blueprint.node_at(0),
                Some(MicrokernelNode::Attention(
                    AttentionMicrokernel::Unit { .. }
                ))
            ));

            let cube = CubeLaunchPreparer::new()
                .prepare(
                    &hw,
                    stage,
                    &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                    None,
                )
                .expect("cube prepares");
            assert!(matches!(
                cube.blueprint.node_at(0),
                Some(MicrokernelNode::Attention(
                    AttentionMicrokernel::CubeStaged { .. }
                        | AttentionMicrokernel::CubeShuffle { .. }
                ))
            ));

            let hc = HypercubeLaunchPreparer::new()
                .prepare(
                    &hw,
                    stage,
                    &ScopeSettings::Hypercube(HypercubeCompositionSettings::DEFAULT),
                    None,
                )
                .expect("hypercube prepares");
            assert!(matches!(
                hc.blueprint.node_at(0),
                Some(MicrokernelNode::Attention(
                    AttentionMicrokernel::HypercubeLastArrivalShuffle { .. }
                ))
            ));
        }
    }

    #[test]
    fn extracts_e4m3_paged_and_packed_qjl_caches() {
        let hw = devices::h100();
        let (e4m3_comp, e4m3_bindings) =
            attention_composition(F16, E4M3, E4M3, F16, 1, 256, false, None, false);
        let e4m3_stage = ExecutionPlan::plan(&hw, e4m3_comp, &e4m3_bindings)
            .expect("e4m3 compiles")
            .stages()[0]
            .clone();
        let e4m3_specs = AttentionSpecs::extract(&e4m3_stage).expect("e4m3 extracts");
        assert_eq!(e4m3_specs.elements.key, E4M3);
        assert_eq!(e4m3_specs.elements.value, E4M3);

        let (paged_comp, paged_bindings) =
            attention_composition(F16, F16, F16, F16, 1, 256, false, Some(64), false);
        let paged_stage = ExecutionPlan::plan(&hw, paged_comp, &paged_bindings)
            .expect("paged compiles")
            .stages()[0]
            .clone();
        let paged_specs = AttentionSpecs::extract(&paged_stage).expect("paged extracts");
        assert_eq!(
            paged_specs.cache_kind,
            AttentionCacheKind::Pages { page_size: 64 }
        );

        let (packed_comp, packed_bindings) =
            attention_composition(F16, F16, F16, F16, 1, 256, false, None, true);
        let packed_stage = ExecutionPlan::plan(&hw, packed_comp, &packed_bindings)
            .expect("packed compiles")
            .stages()[0]
            .clone();
        let packed_specs = AttentionSpecs::extract(&packed_stage).expect("packed extracts");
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
        let (comp, bindings) = attention_composition(F32, F32, F32, F32, 8, 64, false, None, false);
        let stage = ExecutionPlan::plan(&hw, comp, &bindings)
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
