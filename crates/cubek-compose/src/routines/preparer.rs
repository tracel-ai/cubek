//! Pure host `StagePreparer` shared by `UnitRoutine`, `PlaneRoutine`, and `CubeRoutine`.

use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Levels, Partitioning, Semiring, Space};
use cubek_std::Hardware;
use cubek_std::expr::ReductionAlgebra;
use cubek_std::microkernel::{ArithmeticInstruction, CubeFootprint, KernelEstimate, UnitWork};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::tensor::PlainTensor;

use crate::plan::{
    ContractChoice, ContractMicrokernelKind, KernelPlan, MicrokernelCall, MicrokernelComposition,
    ProblemFormats, StandardCall, TileBinding,
};
use crate::problem::{DimensionRole, ProblemComposition, ProblemNode, ValueId};

/// Maximum number of elementary nodes unrolled in one fused stage.
const MAX_STAGE_NODE_COUNT: usize = 32;
/// Maximum number of tensor values bound in one fused stage.
const MAX_STAGE_VALUE_COUNT: usize = 64;
/// Maximum number of scalar AST nodes unrolled inside one `ExprTree`.
const MAX_EXPR_NODE_COUNT: usize = 128;
/// Maximum tensor rank supported by unrolled coordinate projections.
const MAX_TENSOR_RANK: usize = 8;
/// Maximum number of dimensions folded simultaneously in one `Reduce` or `Contract`.
const MAX_FOLDED_DIM_COUNT: usize = 8;
/// Maximum output cell count eligible for unit register-accumulator software MMA.
const MAX_REGISTER_MMA_CELL_COUNT: usize = 16;

/// Compute the maximum admissible vector width for `tensor` on `hw`, accounting for inner stride
/// contiguity, outer strides, start-byte offset alignment, and storage-tiled layouts.
pub fn max_vector_width_for_tensor(hw: &Hardware, tensor: &PlainTensor) -> usize {
    let meta = tensor.meta();
    if meta.is_tiled() {
        return 1;
    }
    let strides = meta.strides();
    let shape = meta.shape();
    if shape.is_empty() || *strides.last().unwrap_or(&0) != 1 {
        return 1;
    }
    let elem_bytes = tensor.elem().size();
    let start_bytes = tensor.start_bytes() as usize;
    if elem_bytes == 0 || !start_bytes.is_multiple_of(elem_bytes) {
        return 1;
    }
    let mut ceiling = hw.vector_ceiling(tensor.elem()).max(1);
    let start_elems = start_bytes / elem_bytes;
    if start_elems > 0 {
        ceiling = largest_pow2_divisor(start_elems, ceiling);
    }
    for (&ext, &stride) in shape.iter().zip(strides.iter()).take(shape.len() - 1) {
        if ext > 1 {
            ceiling = largest_pow2_divisor(stride, ceiling);
        }
    }
    let inner = *shape.last().unwrap_or(&1);
    largest_pow2_divisor(inner, ceiling)
}

/// Prepared stage artifacts returned by [`StagePreparer::prepare`].
pub struct PreparedStage<E> {
    pub partitioning: Partitioning,
    /// Resolved vector width per `ValueId` (Position Usage).
    pub widths: Vec<usize>,
    pub kernel: KernelPlan<E>,
    pub grid: Grid,
    pub estimate: KernelEstimate,
}

/// Pure host preparer shared by `UnitRoutine`, `PlaneRoutine`, and `CubeRoutine` to construct
/// `Partitioning`, `KernelPlan`, vector widths, `Grid`, and `KernelEstimate`.
pub struct StagePreparer;

impl StagePreparer {
    /// Prepare a single-stage launch for `problem` on `hw` at `enclosing_scope`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<E: Clone>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        region_extents: &[(Dimension, u32)],
        enclosing_scope: Scope,
        contract_choice: ContractChoice,
        plane_count: u32,
        plane_width: u32,
        value_alignment_ceilings: Option<&[usize]>,
    ) -> Result<PreparedStage<E>, Decline> {
        Self::check_unroll_bounds(problem)?;
        let partitioning = Self::build_partitioning(problem, region_extents, plane_count)?;
        let (bindings, mut shared_bytes) = Self::build_bindings(problem, formats, &partitioning);
        let widths =
            Self::resolve_widths(hw, problem, formats, &partitioning, value_alignment_ceilings);
        let composition = Self::assign_microkernels(
            hw,
            problem,
            formats,
            &partitioning,
            &bindings,
            &widths,
            enclosing_scope,
            contract_choice,
            plane_count,
            &mut shared_bytes,
        )?;
        let (kernel, grid, estimate) = Self::check_resources(
            hw,
            problem,
            formats,
            &partitioning,
            bindings,
            composition,
            plane_width,
            shared_bytes,
        )?;
        Ok(PreparedStage {
            partitioning,
            widths,
            kernel,
            grid,
            estimate,
        })
    }

    /// Validate unroll bounds on `problem` so every device `#[unroll]` loop has an explicit limit.
    pub fn check_unroll_bounds<E>(problem: &ProblemComposition<E>) -> Result<(), Decline> {
        if problem.nodes.len() > MAX_STAGE_NODE_COUNT {
            return Err(Decline::Unserved {
                why: "stage exceeds maximum fused node count",
            });
        }
        if problem.values.len() > MAX_STAGE_VALUE_COUNT {
            return Err(Decline::Unserved {
                why: "stage exceeds maximum bound value count",
            });
        }
        if problem.space.rank() > MAX_TENSOR_RANK {
            return Err(Decline::Unserved {
                why: "composition space exceeds maximum supported rank",
            });
        }
        for node in &problem.nodes {
            check_node_unroll_bounds(node)?;
        }
        Ok(())
    }

    /// Construct a `Partitioning` from `problem`'s `Space`, `DimensionRole`s, and per-dimension
    /// leaf extents. Splits planes across a divisible `Reduced` dimension for few-row cooperative
    /// reductions when no parallel dimension has enough rows, otherwise across a parallel axis.
    pub fn build_partitioning<E>(
        problem: &ProblemComposition<E>,
        region_extents: &[(Dimension, u32)],
        plane_count: u32,
    ) -> Result<Partitioning, Decline> {
        let space = &problem.space;
        if space.rank() == 0 {
            return Err(Decline::Unserved {
                why: "composition has an empty space",
            });
        }

        let roles = problem.dimension_roles();
        let parallel_dims: Vec<Dimension> = roles
            .iter()
            .filter(|(_, role)| *role == DimensionRole::Parallel)
            .map(|&(dim, _)| dim)
            .collect();
        let batch_count = parallel_dims.len().saturating_sub(2);
        let batch_dims = &parallel_dims[..batch_count];

        let mut leaf = Vec::with_capacity(space.rank());
        let parallel_split = (!parallel_dims.is_empty())
            .then(|| choose_plane_split_dim(&parallel_dims, space));
        // If every parallel dim is smaller than `plane_count` (e.g. `[1, 4096]` RMSNorm decode),
        // split planes along a divisible `Reduced` dim so all `plane_count` planes cooperate on
        // the single row without padding extra dummy output rows.
        let reduced_split = if plane_count > 1
            && parallel_split.is_none_or(|d| space.extent(d) < plane_count as usize)
        {
            roles
                .iter()
                .rev()
                .find(|&&(dim, role)| {
                    role == DimensionRole::Reduced
                        && space.extent(dim) >= plane_count as usize
                        && space.extent(dim).is_multiple_of(plane_count as usize)
                })
                .map(|&(dim, _)| dim)
        } else {
            None
        };

        for &(dim, role) in &roles {
            let extent = space.extent(dim);
            if extent == 0 {
                return Err(Decline::Unserved {
                    why: "composition has a zero-extent dimension",
                });
            }
            let mut tile_size = leaf_extent_for_dim(dim, role, extent, batch_dims, region_extents);
            if Some(dim) == reduced_split {
                tile_size = extent / (plane_count as usize);
            }
            leaf.push((dim, tile_size));
        }

        let mut builder = Levels::leaf(&leaf);
        if plane_count > 1
            && let Some(split_dim) = reduced_split.or(parallel_split)
        {
            builder = builder.planes(&[(split_dim, plane_count as usize)]);
        }

        let cube_dims = cube_dims_for_space(&parallel_dims, space);
        let levels = if cube_dims.len() > 3 {
            let split = cube_dims.len() - 2;
            builder
                .cubes(&cube_dims[split..])
                .batches(&cube_dims[..split])
                .build()
        } else {
            builder.cubes(&cube_dims).build()
        };
        Ok(Partitioning::new(space.clone(), levels))
    }

    /// Build `TileBinding`s and total shared memory bytes for all intermediates in `problem`.
    pub fn build_bindings<E>(
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        partitioning: &Partitioning,
    ) -> (Vec<TileBinding>, usize) {
        let region_space = region_space_of(partitioning);
        let mut bindings = Vec::with_capacity(problem.values.len());
        let mut shared_bytes = 0usize;

        for (idx, spec) in problem.values.iter().enumerate() {
            let vid = ValueId(idx as u16);
            let binding =
                binding_for_value(problem, formats, vid, spec, &region_space, &mut shared_bytes);
            bindings.push(binding);
        }
        (bindings, shared_bytes)
    }

    /// Assign concrete single-task microkernels to every node of `problem`, validating hardware
    /// capabilities and instruction preconditions.
    #[allow(clippy::too_many_arguments)]
    pub fn assign_microkernels<E: Clone>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        partitioning: &Partitioning,
        bindings: &[TileBinding],
        widths: &[usize],
        enclosing_scope: Scope,
        contract_choice: ContractChoice,
        plane_count: u32,
        shared_bytes: &mut usize,
    ) -> Result<MicrokernelComposition<E>, Decline> {
        let region_space = region_space_of(partitioning);
        let mut children = Vec::with_capacity(problem.nodes.len());
        for node in &problem.nodes {
            let call = assign_node_call(
                hw,
                problem,
                formats,
                &region_space,
                bindings,
                widths,
                node,
                enclosing_scope,
                contract_choice,
                plane_count,
                shared_bytes,
            )?;
            children.push(MicrokernelComposition::Call(call));
        }
        Ok(wrap_composition_children(children))
    }

    /// Resolve per-value vector widths from `Hardware` ceilings, global/leaf inner extents,
    /// caller tensor alignment ceilings, and scan/scatter vector safety constraints.
    pub fn resolve_widths<E>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        partitioning: &Partitioning,
        value_alignment_ceilings: Option<&[usize]>,
    ) -> Vec<usize> {
        Self::resolve_widths_for_leaf(hw, problem, formats, partitioning, value_alignment_ceilings)
    }

    /// Resolve per-value vector widths dividing both global and finest-leaf extents of
    /// `partitioning`.
    pub fn resolve_widths_for_leaf<E>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        partitioning: &Partitioning,
        value_alignment_ceilings: Option<&[usize]>,
    ) -> Vec<usize> {
        let leaf_space = leaf_space_of(partitioning);
        problem
            .values
            .iter()
            .enumerate()
            .map(|(idx, spec)| {
                let vid = ValueId(idx as u16);
                let mut width = base_vector_width(
                    hw,
                    problem,
                    formats,
                    &leaf_space,
                    spec,
                    vid,
                    value_alignment_ceilings,
                );
                if value_requires_scalar_width(problem, vid) {
                    width = 1;
                }
                width
            })
            .collect()
    }

    /// Validate `Grid` resources against `Hardware` limits and construct the analytical estimate.
    #[allow(clippy::too_many_arguments)]
    pub fn check_resources<E: Clone>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        partitioning: &Partitioning,
        bindings: Vec<TileBinding>,
        composition: MicrokernelComposition<E>,
        plane_width: u32,
        shared_memory_bytes: usize,
    ) -> Result<(KernelPlan<E>, Grid, KernelEstimate), Decline> {
        let grid = Grid::new(
            hw,
            partitioning,
            CubeResources {
                plane_width,
                shared_memory: shared_memory_bytes,
            },
        )?;
        let instruction = stage_arithmetic_instruction(&composition);
        let registers = if instruction == ArithmeticInstruction::Matrix {
            64
        } else {
            16
        };
        let mut demand = problem.demand(formats);
        let cubes = grid.cubes().unwrap_or(1);
        demand.bytes = Self::actual_traffic_bytes(problem, formats, partitioning, cubes);
        let has_element_parallel_coupled_reduce = problem.nodes.iter().any(|n| {
            matches!(
                n,
                ProblemNode::Reduce {
                    algebra: ReductionAlgebra::OnlineSoftmaxProduct,
                    ..
                }
            )
        });
        let is_pure_map = problem
            .nodes
            .iter()
            .all(|n| matches!(n, ProblemNode::Map { .. }));
        let raw_units = grid.launch.units_per_cube();
        let active_units = if has_element_parallel_coupled_reduce || is_pure_map {
            let cube_box = partitioning.box_of(cubecl::tile::space::ComputeScope::Cube);
            let leaf_box = leaf_space_of(partitioning);
            let out_work: u32 = problem
                .outputs
                .iter()
                .map(|&vid| {
                    let cells = cube_box.subspace(&problem.value(vid).dimensions).cells();
                    let work = if is_pure_map {
                        let width = base_vector_width(
                            hw,
                            problem,
                            formats,
                            &leaf_box,
                            problem.value(vid),
                            vid,
                            None,
                        );
                        cells.div_ceil(width.max(1))
                    } else {
                        cells
                    };
                    work.min(u32::MAX as usize) as u32
                })
                .max()
                .unwrap_or(1)
                .max(1);
            raw_units.min(out_work)
        } else {
            raw_units
        };
        let estimate = KernelEstimate {
            cubes: grid.cubes(),
            cube: CubeFootprint {
                units: active_units,
                shared_memory: shared_memory_bytes,
            },
            demand: Some(demand),
            staging: None,
            work: Some(UnitWork {
                instruction,
                registers,
            }),
        };
        let plan = KernelPlan {
            bindings,
            composition,
        };
        Ok((plan, grid, estimate))
    }

    /// Compute actual global memory traffic (bytes) across `cubes` launches by multiplying each
    /// cube's external input slice volume by `cubes` and adding exact external output bytes.
    pub fn actual_traffic_bytes<E>(
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        partitioning: &Partitioning,
        cubes: u64,
    ) -> usize {
        let cube_box = partitioning.box_of(cubecl::tile::space::ComputeScope::Cube);
        let read_per_cube: u64 = problem
            .inputs
            .iter()
            .map(|&vid| {
                let cells = cube_box
                    .subspace(&problem.value(vid).dimensions)
                    .cells() as u64;
                let elem = formats.elem_for_value(problem, vid).size() as u64;
                cells.saturating_mul(elem)
            })
            .sum();
        let write_bytes: u64 = problem
            .outputs
            .iter()
            .map(|&vid| {
                let cells = problem
                    .space
                    .subspace(&problem.value(vid).dimensions)
                    .cells() as u64;
                let elem = formats.elem_for_value(problem, vid).size() as u64;
                cells.saturating_mul(elem)
            })
            .sum();
        cubes
            .saturating_mul(read_per_cube)
            .saturating_add(write_bytes)
            .min(usize::MAX as u64) as usize
    }

    /// Build default leaf region extents for a scope's parallel tile target.
    pub fn default_region_extents<E>(
        problem: &ProblemComposition<E>,
        parallel_tile: u32,
    ) -> Vec<(Dimension, u32)> {
        problem
            .dimension_roles()
            .into_iter()
            .map(|(dim, role)| {
                let extent = extent_for_role(role, problem.space.extent(dim) as u32, parallel_tile);
                (dim, extent)
            })
            .collect()
    }
}

fn check_node_unroll_bounds<E>(node: &ProblemNode<E>) -> Result<(), Decline> {
    match node {
        ProblemNode::Map { expr, .. } | ProblemNode::Scatter { index: expr, .. } => {
            if expr.nodes.len() > MAX_EXPR_NODE_COUNT {
                return Err(Decline::Unserved {
                    why: "expression exceeds maximum unrolled node count",
                });
            }
        }
        ProblemNode::Reduce { algebra, dims, .. } => {
            if matches!(algebra, ReductionAlgebra::TopK { .. }) {
                return Err(Decline::Unserved {
                    why: "TopK reduction algebra is unsupported by elementary reduction microkernels",
                });
            }
            if dims.len() > MAX_FOLDED_DIM_COUNT {
                return Err(Decline::Unserved {
                    why: "reduction exceeds maximum simultaneously folded dimensions",
                });
            }
        }
        ProblemNode::Contract { dims, .. } => {
            if dims.len() > MAX_FOLDED_DIM_COUNT {
                return Err(Decline::Unserved {
                    why: "contraction exceeds maximum simultaneously contracted dimensions",
                });
            }
        }
        ProblemNode::Scan { algebra, .. } => {
            if !matches!(algebra, ReductionAlgebra::Scalar(_)) {
                return Err(Decline::Unserved {
                    why: "scan requires a scalar Monoid algebra",
                });
            }
        }
        ProblemNode::Extension { .. } => {}
    }
    Ok(())
}

fn leaf_extent_for_dim(
    dim: Dimension,
    role: DimensionRole,
    extent: usize,
    batch_dims: &[Dimension],
    region_extents: &[(Dimension, u32)],
) -> usize {
    let requested = region_extents
        .iter()
        .find(|(d, _)| *d == dim)
        .map_or(1, |(_, size)| *size as usize);
    match role {
        DimensionRole::Parallel => parallel_tile_extent(dim, extent, requested, batch_dims),
        DimensionRole::Reduced | DimensionRole::Role => extent,
    }
}

fn parallel_tile_extent(
    dim: Dimension,
    extent: usize,
    requested: usize,
    batch_dims: &[Dimension],
) -> usize {
    if batch_dims.contains(&dim) {
        1
    } else {
        requested.max(1).min(extent)
    }
}

fn choose_plane_split_dim(parallel_dims: &[Dimension], space: &Space) -> Dimension {
    let start = parallel_dims.len().saturating_sub(2);
    parallel_dims[start..]
        .iter()
        .copied()
        .max_by_key(|&dim| space.extent(dim))
        .unwrap_or(parallel_dims[0])
}

fn cube_dims_for_space(parallel_dims: &[Dimension], space: &Space) -> Vec<Dimension> {
    if parallel_dims.is_empty() {
        vec![space.dimension_at(0)]
    } else {
        parallel_dims.to_vec()
    }
}

fn region_space_of(partitioning: &Partitioning) -> Space {
    let root = partitioning.space();
    let Some(top) = partitioning.levels().first() else {
        return root.clone();
    };
    top.child(root)
}

fn leaf_space_of(partitioning: &Partitioning) -> Space {
    let mut cur = partitioning.space().clone();
    for level in partitioning.levels() {
        cur = level.child(&cur);
    }
    cur
}

fn binding_for_value<E>(
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    vid: ValueId,
    spec: &crate::problem::ValueSpec,
    region_space: &Space,
    shared_bytes: &mut usize,
) -> TileBinding {
    if let Some(pos) = problem.inputs.iter().position(|&id| id == vid) {
        return TileBinding::Input(pos);
    }
    if let Some(pos) = problem.outputs.iter().position(|&id| id == vid) {
        return TileBinding::Output(pos);
    }
    let elem = formats.accum;
    let sub_space = region_space.subspace(&spec.dimensions);
    *shared_bytes += sub_space.cells() * elem.size();
    TileBinding::Intermediate {
        space: sub_space,
        elem,
    }
}

#[allow(clippy::too_many_arguments)]
fn assign_node_call<E: Clone>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    region_space: &Space,
    bindings: &[TileBinding],
    widths: &[usize],
    node: &ProblemNode<E>,
    enclosing_scope: Scope,
    contract_choice: ContractChoice,
    plane_count: u32,
    shared_bytes: &mut usize,
) -> Result<MicrokernelCall<E>, Decline> {
    match node {
        ProblemNode::Contract {
            semiring,
            dims,
            lhs,
            rhs,
            out,
        } => {
            let variant = select_contract_variant(
                hw,
                problem,
                formats,
                region_space,
                bindings,
                widths,
                *semiring,
                dims,
                *lhs,
                *rhs,
                *out,
                enclosing_scope,
                contract_choice,
                plane_count,
            )?;
            if matches!(
                variant,
                ContractMicrokernelKind::PlaneFragment {
                    use_hardware_mma: true
                }
            ) {
                let out_cells = region_space
                    .subspace(&problem.value(*out).dimensions)
                    .cells();
                *shared_bytes = shared_bytes.saturating_add(out_cells * core::mem::size_of::<f32>());
            }
            Ok(MicrokernelCall::Standard(StandardCall::Contract {
                variant,
                semiring: *semiring,
                dims: dims.clone(),
                lhs: *lhs,
                rhs: *rhs,
                out: *out,
            }))
        }
        ProblemNode::Map { inputs, expr, out } => Ok(MicrokernelCall::Standard(StandardCall::Map {
            scope: enclosing_scope,
            inputs: inputs.clone(),
            expr: expr.clone(),
            out: *out,
        })),
        ProblemNode::Reduce {
            algebra,
            dims,
            input,
            auxiliary,
            out,
        } => {
            if matches!(enclosing_scope, Scope::Cube) && auxiliary.is_none() {
                // Account for cooperative cube-wide cross-plane scratch (4 * 32 * 4 = 512 bytes).
                *shared_bytes = shared_bytes.saturating_add(512);
            }
            Ok(MicrokernelCall::Standard(StandardCall::Reduce {
                scope: enclosing_scope,
                algebra: *algebra,
                dims: dims.clone(),
                input: *input,
                auxiliary: *auxiliary,
                out: *out,
            }))
        }
        ProblemNode::Scan {
            algebra,
            dim,
            inclusive,
            input,
            out,
        } => Ok(MicrokernelCall::Standard(StandardCall::Scan {
            scope: enclosing_scope,
            algebra: *algebra,
            dim: *dim,
            inclusive: *inclusive,
            input: *input,
            out: *out,
        })),
        ProblemNode::Scatter {
            algebra,
            index,
            index_inputs,
            input,
            out,
        } => assign_scatter_call(
            problem,
            enclosing_scope,
            *algebra,
            index,
            index_inputs,
            *input,
            *out,
        ),
        ProblemNode::Extension {
            inputs,
            outputs,
            payload,
        } => Ok(MicrokernelCall::Extension {
            scope: enclosing_scope,
            inputs: inputs.clone(),
            outputs: outputs.clone(),
            payload: payload.clone(),
        }),
    }
}

fn assign_scatter_call<E>(
    problem: &ProblemComposition<E>,
    enclosing_scope: Scope,
    algebra: ReductionAlgebra,
    index: &cubek_std::expr::ExprTree,
    index_inputs: &[ValueId],
    input: ValueId,
    out: ValueId,
) -> Result<MicrokernelCall<E>, Decline> {
    if enclosing_scope != Scope::Unit {
        return Err(Decline::Unserved {
            why: "scatter microkernel requires unit scope",
        });
    }
    if !matches!(algebra, ReductionAlgebra::Scalar(_)) {
        return Err(Decline::Unserved {
            why: "scatter requires a scalar Monoid algebra",
        });
    }
    if index_inputs.is_empty() {
        return Err(Decline::Unserved {
            why: "scatter requires an explicit index input tensor",
        });
    }
    if *index != cubek_std::expr::ExprTree::identity() {
        return Err(Decline::Unserved {
            why: "scatter currently requires an identity index expression",
        });
    }
    let in_cells = problem.value(input).cell_count(&problem.space);
    let idx_cells = problem.value(index_inputs[0]).cell_count(&problem.space);
    if in_cells != idx_cells {
        return Err(Decline::Unserved {
            why: "scatter index tensor must match input cell count",
        });
    }
    Ok(MicrokernelCall::Standard(StandardCall::Scatter {
        algebra,
        index_inputs: index_inputs.to_vec(),
        input,
        out,
    }))
}

#[allow(clippy::too_many_arguments)]
fn select_contract_variant<E>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    region_space: &Space,
    bindings: &[TileBinding],
    widths: &[usize],
    semiring: Semiring,
    dims: &[Dimension],
    lhs: ValueId,
    rhs: ValueId,
    out: ValueId,
    enclosing_scope: Scope,
    choice: ContractChoice,
    plane_count: u32,
) -> Result<ContractMicrokernelKind, Decline> {
    match enclosing_scope {
        Scope::Unit => Ok(ContractMicrokernelKind::UnitRegisters {
            use_register_mma: can_use_register_mma(
                problem,
                region_space,
                bindings,
                widths,
                dims,
                lhs,
                rhs,
                out,
            ),
        }),
        Scope::Plane | Scope::Cube => select_plane_contract_variant(
            hw,
            problem,
            formats,
            region_space,
            bindings,
            semiring,
            dims,
            lhs,
            rhs,
            out,
            choice,
            plane_count,
        ),
        _ => Err(Decline::Unserved {
            why: "unsupported execution scope for contraction microkernel",
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn select_plane_contract_variant<E>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    region_space: &Space,
    bindings: &[TileBinding],
    semiring: Semiring,
    dims: &[Dimension],
    lhs: ValueId,
    rhs: ValueId,
    out: ValueId,
    choice: ContractChoice,
    plane_count: u32,
) -> Result<ContractMicrokernelKind, Decline> {
    match choice {
        ContractChoice::Shuffle => Ok(ContractMicrokernelKind::PlaneShuffle),
        ContractChoice::Fragment => {
            if !can_use_hardware_mma(
                hw,
                problem,
                formats,
                region_space,
                bindings,
                semiring,
                dims,
                lhs,
                rhs,
                out,
                plane_count,
            ) {
                return Err(Decline::Unserved {
                    why: "hardware matrix instruction unavailable for this contraction stage",
                });
            }
            Ok(ContractMicrokernelKind::PlaneFragment {
                use_hardware_mma: true,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn can_use_register_mma<E>(
    problem: &ProblemComposition<E>,
    region_space: &Space,
    bindings: &[TileBinding],
    widths: &[usize],
    dims: &[Dimension],
    lhs: ValueId,
    rhs: ValueId,
    out: ValueId,
) -> bool {
    let lhs_spec = problem.value(lhs);
    let rhs_spec = problem.value(rhs);
    let out_spec = problem.value(out);
    let rhs_w = effective_tile_width(bindings, widths, rhs);
    let out_w = effective_tile_width(bindings, widths, out);
    rhs_w == out_w
        && is_direct_2d_matrix(&lhs_spec.dimensions, &rhs_spec.dimensions, &out_spec.dimensions, dims)
        && region_space.subspace(&out_spec.dimensions).cells() <= MAX_REGISTER_MMA_CELL_COUNT
}

fn effective_tile_width(bindings: &[TileBinding], widths: &[usize], vid: ValueId) -> usize {
    match bindings[usize::from(vid.0)] {
        TileBinding::Intermediate { .. } | TileBinding::OutputBox(_) | TileBinding::Virtual => 1,
        TileBinding::Input(_) | TileBinding::Output(_) => widths[usize::from(vid.0)],
    }
}

#[allow(clippy::too_many_arguments)]
fn can_use_hardware_mma<E>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    region_space: &Space,
    bindings: &[TileBinding],
    semiring: Semiring,
    dims: &[Dimension],
    lhs: ValueId,
    rhs: ValueId,
    out: ValueId,
    plane_count: u32,
) -> bool {
    if plane_count != 1 || semiring != Semiring::SumProd {
        return false;
    }
    let lhs_shared = matches!(bindings[usize::from(lhs.0)], TileBinding::Intermediate { .. });
    let rhs_shared = matches!(bindings[usize::from(rhs.0)], TileBinding::Intermediate { .. });
    if !lhs_shared || !rhs_shared {
        return false;
    }
    let lhs_spec = problem.value(lhs);
    let rhs_spec = problem.value(rhs);
    let out_spec = problem.value(out);
    if !is_direct_2d_matrix(&lhs_spec.dimensions, &rhs_spec.dimensions, &out_spec.dimensions, dims)
    {
        return false;
    }
    let m = region_space.extent(out_spec.dimensions[0]);
    let n = region_space.extent(out_spec.dimensions[1]);
    let k = region_space.extent(dims[0]);
    let lhs_elem = formats.elem_for_value(problem, lhs);
    let rhs_elem = formats.elem_for_value(problem, rhs);
    hw_has_dividing_mma(hw, lhs_elem, rhs_elem, m, n, k)
}

fn hw_has_dividing_mma(
    hw: &Hardware,
    lhs_elem: ElemType,
    rhs_elem: ElemType,
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let f32_elem = ElemType::Float(cubecl::ir::FloatKind::F32);
    hw.properties.features.matmul.cmma.iter().any(|cfg| {
        cfg.a_type == lhs_elem
            && cfg.b_type == rhs_elem
            && cfg.cd_type == f32_elem
            && m.is_multiple_of(cfg.m as usize)
            && n.is_multiple_of(cfg.n as usize)
            && k.is_multiple_of(cfg.k as usize)
    })
}

fn is_direct_2d_matrix(
    lhs_dims: &[Dimension],
    rhs_dims: &[Dimension],
    out_dims: &[Dimension],
    contracted: &[Dimension],
) -> bool {
    contracted.len() == 1
        && lhs_dims.len() == 2
        && rhs_dims.len() == 2
        && out_dims.len() == 2
        && lhs_dims.contains(&contracted[0])
        && rhs_dims.contains(&contracted[0])
        && !out_dims.contains(&contracted[0])
        && lhs_dims.contains(&out_dims[0])
        && rhs_dims.contains(&out_dims[1])
}

fn wrap_composition_children<E>(
    mut children: Vec<MicrokernelComposition<E>>,
) -> MicrokernelComposition<E> {
    if children.len() == 1 {
        children.pop().expect("single child")
    } else {
        MicrokernelComposition::Sequence(children)
    }
}

fn base_vector_width<E>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    region_space: &Space,
    spec: &crate::problem::ValueSpec,
    vid: ValueId,
    value_alignment_ceilings: Option<&[usize]>,
) -> usize {
    let Some(&inner_dim) = spec.dimensions.last() else {
        return 1;
    };
    let elem = formats.elem_for_value(problem, vid);
    let hw_ceiling = hw.vector_ceiling(elem).max(1);
    let align_ceiling = value_alignment_ceilings
        .and_then(|table| table.get(usize::from(vid.0)).copied())
        .unwrap_or(hw_ceiling);
    let ceiling = hw_ceiling.min(align_ceiling).max(1);
    let global_inner = problem.space.extent(inner_dim);
    let leaf_inner = region_space.extent(inner_dim);
    largest_pow2_divisor(global_inner, ceiling).min(largest_pow2_divisor(leaf_inner, ceiling))
}

fn value_requires_scalar_width<E>(problem: &ProblemComposition<E>, vid: ValueId) -> bool {
    let inner_dim = problem.value(vid).dimensions.last().copied();
    problem.nodes.iter().any(|node| match node {
        ProblemNode::Scan { dim, out, .. } => *out == vid && inner_dim != Some(*dim),
        ProblemNode::Scatter { out, .. } => *out == vid,
        ProblemNode::Map { inputs, expr, .. } => expr.nodes.iter().any(|en| match *en {
            cubek_std::expr::ExprNode::Restrict {
                input, dimension, ..
            } => {
                inputs.get(usize::from(input.0)) == Some(&vid) && inner_dim == Some(dimension)
            }
            _ => false,
        }),
        _ => false,
    })
}

fn largest_pow2_divisor(extent: usize, ceiling: usize) -> usize {
    let mut w = ceiling.max(1).next_power_of_two();
    while w > ceiling {
        w /= 2;
    }
    while w > 1 && !extent.is_multiple_of(w) {
        w /= 2;
    }
    w.max(1)
}



fn stage_arithmetic_instruction<E>(comp: &MicrokernelComposition<E>) -> ArithmeticInstruction {
    match comp {
        MicrokernelComposition::Call(MicrokernelCall::Standard(StandardCall::Contract {
            variant: ContractMicrokernelKind::PlaneFragment { use_hardware_mma: true },
            ..
        })) => ArithmeticInstruction::Matrix,
        MicrokernelComposition::Call(MicrokernelCall::Standard(StandardCall::Contract {
            variant: ContractMicrokernelKind::CubeStaged(cfg),
            ..
        })) if cfg.use_hardware_mma => ArithmeticInstruction::Matrix,
        MicrokernelComposition::Sequence(children) => {
            let has_matrix = children
                .iter()
                .any(|c| stage_arithmetic_instruction(c) == ArithmeticInstruction::Matrix);
            if has_matrix {
                ArithmeticInstruction::Matrix
            } else {
                ArithmeticInstruction::Vector
            }
        }
        _ => ArithmeticInstruction::Vector,
    }
}

fn extent_for_role(role: DimensionRole, global_extent: u32, parallel_tile: u32) -> u32 {
    match role {
        DimensionRole::Parallel => parallel_tile.min(global_extent).max(1),
        DimensionRole::Reduced | DimensionRole::Role => global_extent.max(1),
    }
}
