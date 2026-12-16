//! Shared pure host preparation helpers used by all four scope Routines (`build_partitioning`,
//! `assign_microkernels`, `resolve_widths`, `check_resources`).

use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubek_std::Hardware;
use cubek_std::layout::stored::BlockScales;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubeFootprint, KernelEstimate, Residency, UnitWork,
};
use cubek_std::routine::{CubeResources, EstimatedProblem, Grid};
use cubek_std::scope::Scope;

use crate::plan::{
    Blueprint, ContractMicrokernelKind, MicrokernelCall, MicrokernelComposition,
    NodeMicrokernelSetting, StagingPlan, TileBinding,
};
use crate::problem::{DimensionRole, ProblemComposition, ProblemNode, ValueId};

/// Step 1 of `prepare`: construct a `Partitioning` from `problem`'s `Space`, `DimensionRole`s,
/// and per-dimension leaf extents.
pub(crate) fn build_partitioning<E>(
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
    let mut leaf: Vec<(Dimension, usize)> = Vec::with_capacity(space.rank());
    let mut cube_dims: Vec<Dimension> = Vec::new();
    let roles = problem.dimension_roles();
    let parallel_dims: Vec<Dimension> = roles
        .iter()
        .filter(|(_, r)| *r == DimensionRole::Parallel)
        .map(|&(d, _)| d)
        .collect();
    // When there are more than 2 parallel dimensions, leading dimensions act as batch/head axes
    // with tile size 1 so each cube works on one batch slice and fits grid (X, Y, Z).
    let batch_count = parallel_dims.len().saturating_sub(2);
    let batch_dims = &parallel_dims[..batch_count];

    for (dim, role) in roles {
        let extent = space.extent(dim);
        if extent == 0 {
            return Err(Decline::Unserved {
                why: "composition has a zero-extent dimension",
            });
        }
        let requested = region_extents
            .iter()
            .find(|(d, _)| *d == dim)
            .map(|(_, s)| *s as usize)
            .unwrap_or(1);
        let tile_size = match role {
            DimensionRole::Parallel => {
                if batch_dims.contains(&dim) {
                    1
                } else {
                    requested.max(1).min(extent)
                }
            }
            DimensionRole::Reduced | DimensionRole::Role => extent,
        };
        leaf.push((dim, tile_size));
        if role == DimensionRole::Parallel {
            cube_dims.push(dim);
        }
    }

    if cube_dims.is_empty() {
        cube_dims.push(space.dimension_at(0));
    }

    let mut builder = Levels::leaf(&leaf);
    if plane_count > 1 {
        let split_candidates = if cube_dims.len() > 2 {
            &cube_dims[cube_dims.len() - 2..]
        } else {
            &cube_dims[..]
        };
        let split_dim = split_candidates
            .iter()
            .copied()
            .max_by_key(|&d| space.extent(d))
            .unwrap_or(cube_dims[0]);
        builder = builder.planes(&[(split_dim, plane_count as usize)]);
    }
    let levels = if cube_dims.len() <= 3 {
        builder.cubes(&cube_dims).build()
    } else {
        let split = cube_dims.len() - 2;
        builder
            .cubes(&cube_dims[split..])
            .batches(&cube_dims[..split])
            .build()
    };

    Ok(Partitioning::new(space.clone(), levels))
}

/// Step 2 of `prepare`: assign concrete single-task microkernels to each node of `problem` and
/// produce the compile-time [`MicrokernelComposition`] tree.
pub(crate) fn assign_microkernels<E: Clone>(
    problem: &ProblemComposition<E>,
    enclosing_scope: Scope,
    choices: &[NodeMicrokernelSetting],
    intermediate_residency: Residency,
) -> Result<MicrokernelComposition<E>, Decline> {
    if choices.len() != problem.nodes.len() {
        return Err(Decline::Unserved {
            why: "microkernel choices count does not match node count in stage",
        });
    }

    let mut children = Vec::with_capacity(problem.nodes.len());
    let mut edge_residencies: Vec<(ValueId, Residency)> = Vec::new();

    for (node, &choice) in problem.nodes.iter().zip(choices) {
        let call = match (node, choice) {
            (
                ProblemNode::Contract {
                    semiring,
                    dims,
                    lhs,
                    rhs,
                    out,
                },
                NodeMicrokernelSetting::Contract(variant),
            ) => MicrokernelCall::Contract {
                variant,
                semiring: *semiring,
                dims: dims.clone(),
                lhs: *lhs,
                rhs: *rhs,
                out: *out,
            },
            (
                ProblemNode::Contract {
                    semiring,
                    dims,
                    lhs,
                    rhs,
                    out,
                },
                _,
            ) => MicrokernelCall::Contract {
                variant: if enclosing_scope == Scope::Unit {
                    ContractMicrokernelKind::UnitRegisters
                } else {
                    ContractMicrokernelKind::PlaneFragment
                },
                semiring: *semiring,
                dims: dims.clone(),
                lhs: *lhs,
                rhs: *rhs,
                out: *out,
            },
            (ProblemNode::Map { inputs, expr, out }, _) => MicrokernelCall::Map {
                scope: enclosing_scope,
                inputs: inputs.clone(),
                expr: expr.clone(),
                out: *out,
            },
            (
                ProblemNode::Reduce {
                    algebra,
                    dims,
                    input,
                    auxiliary,
                    out,
                },
                _,
            ) => MicrokernelCall::Reduce {
                scope: enclosing_scope,
                algebra: *algebra,
                dims: dims.clone(),
                input: *input,
                auxiliary: *auxiliary,
                out: *out,
            },
            (
                ProblemNode::Scan {
                    algebra,
                    dim,
                    inclusive,
                    input,
                    out,
                },
                _,
            ) => MicrokernelCall::Scan {
                scope: enclosing_scope,
                algebra: *algebra,
                dim: *dim,
                inclusive: *inclusive,
                input: *input,
                out: *out,
            },
            (
                ProblemNode::Scatter {
                    algebra,
                    index,
                    index_inputs,
                    input,
                    out,
                },
                _,
            ) => MicrokernelCall::Scatter {
                scope: enclosing_scope,
                algebra: *algebra,
                index: index.clone(),
                index_inputs: index_inputs.clone(),
                input: *input,
                out: *out,
            },
            (
                ProblemNode::Extension {
                    inputs,
                    outputs,
                    payload,
                },
                _,
            ) => MicrokernelCall::Extension {
                scope: enclosing_scope,
                inputs: inputs.clone(),
                outputs: outputs.clone(),
                payload: payload.clone(),
            },
        };

        for out in node.output_ids() {
            if !problem.value(out).is_output {
                edge_residencies.push((out, intermediate_residency));
            }
        }

        children.push(MicrokernelComposition::Call(call));
    }

    if children.len() == 1 {
        Ok(children.into_iter().next().expect("checked len == 1"))
    } else {
        Ok(MicrokernelComposition::Sequence {
            children,
            edge_residencies,
        })
    }
}

/// Step 3 of `prepare`: resolve per-value vector widths from `Hardware` ceilings, global extents,
/// and leaf tile extents so every bound tensor is guaranteed valid for `Launcher::arg`.
pub(crate) fn resolve_widths<E>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    partitioning: &Partitioning,
) -> Vec<usize> {
    let leaf_space = leaf_space_of(partitioning);
    problem
        .values
        .iter()
        .map(|spec| {
            let ceiling = hw.vector_ceiling(spec.elem).max(1);
            let inner_dim = spec.dimensions.last().copied();
            let global_inner = inner_dim.map(|d| problem.space.extent(d)).unwrap_or(1);
            let leaf_inner = inner_dim
                .filter(|&d| leaf_space.contains(d))
                .map(|d| leaf_space.extent(d))
                .unwrap_or(1);
            let mut w = ceiling;
            while w > 1 && (!global_inner.is_multiple_of(w) || !leaf_inner.is_multiple_of(w)) {
                w /= 2;
            }
            w.max(1)
        })
        .collect()
}

/// Static tile [`Space`] at the innermost leaf level of `partitioning`.
fn leaf_space_of(partitioning: &Partitioning) -> Space {
    let mut cur = partitioning.space().clone();
    for level in partitioning.levels() {
        cur = level.child(&cur);
    }
    cur
}

/// Build per-`ValueId` [`TileBinding`] table in exact `ValueId(0..N)` order.
pub(crate) fn build_bindings<E>(
    problem: &ProblemComposition<E>,
    intermediate_residency: Residency,
) -> Vec<TileBinding> {
    let mut input_idx = 0usize;
    let mut output_idx = 0usize;
    problem
        .values
        .iter()
        .map(|spec| {
            if spec.is_input {
                let b = TileBinding::Input(input_idx);
                input_idx += 1;
                b
            } else if spec.is_output {
                let b = TileBinding::Output(output_idx);
                output_idx += 1;
                b
            } else {
                TileBinding::Intermediate {
                    dimensions: spec.dimensions.clone(),
                    elem: spec.elem,
                    residency: intermediate_residency,
                }
            }
        })
        .collect()
}

/// Step 4 of `prepare`: validate `Grid` resources against `Hardware` limits and build
/// `Blueprint` + `KernelEstimate`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_resources<E: Clone + core::fmt::Debug>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    scope: Scope,
    intermediate_residency: Residency,
    partitioning: Partitioning,
    composition: MicrokernelComposition<E>,
    widths: Vec<usize>,
    staging: Option<StagingPlan>,
    plane_width: u32,
    shared_memory: usize,
) -> Result<(Blueprint<E>, Grid, KernelEstimate), Decline> {
    let bindings = build_bindings(problem, intermediate_residency);
    let region_space = region_space_of(&partitioning);
    let intermediate_bytes: usize = bindings
        .iter()
        .filter_map(|binding| match binding {
            TileBinding::Intermediate {
                dimensions, elem, ..
            } => {
                let cells: usize = dimensions.iter().map(|&d| region_space.extent(d)).product();
                Some(cells.saturating_mul(elem.size()))
            }
            _ => None,
        })
        .sum();
    let total_shared_memory = shared_memory.saturating_add(intermediate_bytes);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width,
            shared_memory: total_shared_memory,
        },
    )?;

    let block_scales = vec![BlockScales::Fields; problem.values.len()];
    let blueprint = Blueprint {
        scope,
        partitioning,
        region_space,
        bindings,
        widths,
        block_scales,
        staging: staging.clone(),
        composition,
    };

    let has_contract = problem
        .nodes
        .iter()
        .any(|n| matches!(n, ProblemNode::Contract { .. }));
    let instruction = if has_contract && plane_width > 1 {
        ArithmeticInstruction::Matrix
    } else {
        ArithmeticInstruction::Vector
    };

    let estimate = KernelEstimate {
        cubes: grid.cubes(),
        cube: CubeFootprint {
            units: grid.launch.units_per_cube(),
            shared_memory: total_shared_memory,
        },
        demand: Some(problem.demand()),
        staging: None,
        work: Some(UnitWork {
            instruction,
            registers: if has_contract { 64 } else { 16 },
        }),
    };

    Ok((blueprint, grid, estimate))
}

/// Static tile [`Space`] covered by one top-level region yielded by `for r in &partitioning`.
fn region_space_of(partitioning: &Partitioning) -> Space {
    let root = partitioning.space();
    let Some(top) = partitioning.levels().first() else {
        return root.clone();
    };
    top.child(root)
}
