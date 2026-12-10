//! Shared crate-private helpers for co-partitioned row-pipeline routines.

use crate::kernels::pipeline::{RowPipelineProblem, RowResidency};
use crate::kernels::{BATCH, REDUCED};
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::{Decline, Unbound};
use cubecl::tile::{Dimension, Geometry, Launcher, Partitioning, Space};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::reduce::{ReadMap, ReduceOperation};
use cubek_std::routine::Grid;

/// Maximum per-unit register cache length for a row pipeline.
pub(crate) const MAX_REGISTER_SLOTS: usize = 64;

/// Map one input element through `operation`'s pre-reduction read map.
#[cube]
pub(crate) fn map_for_operation<E: Float>(value: E, #[comptime] operation: ReduceOperation) -> E {
    match comptime!(operation.read_map()) {
        ReadMap::AsRead => value,
        ReadMap::Abs => value.abs(),
        ReadMap::NonZero => {
            if value != E::from_int(0) {
                E::from_int(1)
            } else {
                E::from_int(0)
            }
        }
    }
}

/// Finalize a reduced row scalar for `operation` given the row length.
#[cube]
pub(crate) fn finalize_operation<E: Float>(
    value: E,
    row_len: usize,
    #[comptime] operation: ReduceOperation,
) -> E {
    if comptime!(operation == ReduceOperation::Mean) {
        value / E::cast_from(row_len)
    } else {
        value
    }
}

/// Label every axis of a shape/strides pair for `(BATCH, REDUCED)`, matching `ReduceRoutineProblem`'s
/// axis merging rules so arbitrary rank and arbitrary reduction axis bind without copying.
pub(crate) fn labelled_row_axes(
    shape: &[usize],
    strides: &[usize],
    axis: usize,
) -> (Vec<(usize, usize)>, Vec<Dimension>) {
    let stepping = (0..shape.len()).filter(|&d| d == axis || shape[d] != 1);
    let mut labelled: Vec<(Dimension, (usize, usize))> = Vec::new();
    for d in stepping {
        let dimension = if d == axis { REDUCED } else { BATCH };
        let entry = (shape[d], strides[d]);
        let merged = match labelled.last() {
            Some(&(prev_dim, (prev_ext, prev_stride)))
                if prev_dim == dimension && prev_stride == entry.0 * entry.1 =>
            {
                Some((prev_dim, (prev_ext * entry.0, entry.1)))
            }
            _ => None,
        };
        match merged {
            Some(combined) => *labelled.last_mut().expect("non-empty") = combined,
            None => labelled.push((dimension, entry)),
        }
    }
    if !labelled.iter().any(|&(d, _)| d == BATCH) {
        let outer_stride = labelled.first().map_or(1, |&(_, (e, s))| e * s);
        labelled.insert(0, (BATCH, (1, outer_stride)));
    }
    let axes = labelled.iter().map(|&(_, a)| a).collect();
    let dims = labelled.iter().map(|&(d, _)| d).collect();
    (axes, dims)
}

/// Concrete `[BATCH, REDUCED]` space for `problem`.
pub(crate) fn row_space(problem: &RowPipelineProblem) -> Space {
    Space::new(&[(BATCH, problem.outer_count()), (REDUCED, problem.row_len())])
}

/// Kernel partitioning leaving both `BATCH` and `REDUCED` dynamic so one compiled kernel serves
/// every shape of a given rank, layout, residency, and element types.
pub(crate) fn dynamic_partitioning(partitioning: &Partitioning) -> Partitioning {
    Partitioning::new(
        partitioning.space().clone().with_dynamic(&[BATCH, REDUCED]),
        partitioning.levels().to_vec(),
    )
}

/// Build a [`Launcher`] for `partitioning` on `grid`.
pub(crate) fn make_launcher(
    client: &cubecl::client::Client,
    partitioning: &Partitioning,
    grid: &Grid,
) -> Result<Launcher, Decline> {
    let kernel = dynamic_partitioning(partitioning);
    let concrete = partitioning.space().clone();
    grid.launcher(client, || (kernel, concrete))
}

/// Build an [`Unbound`] spec for an operand of `geometry` along `axis` at scalar width `1`.
pub(crate) fn build_unbound_operand(
    launcher: &Launcher,
    geometry: &Geometry,
    axis: usize,
) -> Result<Unbound, Decline> {
    let (axes, dims) = labelled_row_axes(geometry.shape(), geometry.strides(), axis);
    let labelled = Geometry::new(&axes);
    launcher
        .unbound(&labelled)
        .dimensions(&dims)
        .vectorize(1)
        .build_spec()
}

/// Bind a concrete [`TensorBinding`] buffer along `axis` at scalar width `1`.
pub(crate) fn build_bound_operand(
    launcher: &Launcher,
    tensor: TensorBinding,
    element: ElemType,
    axis: usize,
) -> Result<cubecl::tile::launch::Bound, Decline> {
    let (axes, dims) = labelled_row_axes(&tensor.shape, &tensor.strides, axis);
    let reshaped = TensorBinding {
        handle: tensor.handle,
        shape: axes.iter().map(|&(e, _)| e).collect(),
        strides: axes.iter().map(|&(_, s)| s).collect(),
        tiling: tensor.tiling,
    };
    launcher
        .arg(reshaped, element)
        .dimensions(&dims)
        .vectorize(1)
        .build()
}

/// Capacity for shared-memory row caching, rounded up to a power of two (minimum 1) so distinct
/// row lengths share compiled kernels where possible.
pub(crate) fn smem_row_capacity(row_len: usize) -> usize {
    row_len.max(1).next_power_of_two()
}

/// Compute shared-memory bytes required by a row-cache allocation of `elements` elements of `elem`.
pub(crate) fn smem_bytes(elements: usize, elem: ElemType) -> usize {
    elements.saturating_mul(elem.size())
}

/// Validate register-slot count for `RowResidency::Registers`.
pub(crate) fn check_register_capacity(
    per_unit_elements: usize,
    vectors_per_unit_count: usize,
) -> Result<usize, Decline> {
    if vectors_per_unit_count == 0 || per_unit_elements > vectors_per_unit_count {
        return Err(Decline::Unserved {
            why: "row elements per unit exceed the configured register cache capacity",
        });
    }
    if vectors_per_unit_count > MAX_REGISTER_SLOTS {
        return Err(Decline::Unserved {
            why: "requested register cache capacity exceeds the maximum per-unit register budget",
        });
    }
    Ok(vectors_per_unit_count)
}

/// Choose a default residency for `Auto` given `per_unit`, `smem_required_bytes`, and `smem_budget`.
pub(crate) fn auto_residency(
    per_unit: usize,
    max_reg_slots: usize,
    smem_required_bytes: usize,
    smem_budget: usize,
) -> RowResidency {
    if per_unit <= max_reg_slots {
        RowResidency::Registers
    } else if smem_budget > 0 && smem_required_bytes <= smem_budget {
        RowResidency::SharedMemory
    } else {
        RowResidency::ReRead
    }
}
