//! Crate-private [`MatmulRoutineProblem`] graph recorder ([`MatmulProblemDescriber`]).

use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Semiring};
use cubek_compose::CompositionRecorder;
use cubek_microkernel::matmul::{MatmulLayout, MatmulOperand};
use cubek_std::layout::ColumnRoles;
use cubek_std::matmul_dimensions::{EXPERT, K, M, N, S, batch_dimension};
use cubek_std::operand::{OperandBindingSpec, ProjectionKind, StoredTileSpec, TensorId};
use cubek_std::tensor::Placement;

use crate::kernels::{GroupedLhs, MatmulIndex, MatmulReading, MatmulRoutineProblem, SlabRows};

/// Maximum number of batch dimensions encoded without heap allocation.
pub const MAX_BATCH_DIMS: usize = 16;

/// Records a [`MatmulRoutineProblem`] into a [`CompositionRecorder`] without heap allocation.
pub struct MatmulProblemDescriber;

impl MatmulProblemDescriber {
    /// Records `problem`'s contraction graph and physical bindings onto `recorder`, optionally
    /// overriding the output operand's [`Placement`] (used by region-handoff launches).
    pub fn describe(
        problem: &MatmulRoutineProblem,
        recorder: &mut CompositionRecorder,
        out_placement_override: Option<Placement>,
    ) {
        let batch_len = problem.batches.len();
        if batch_len > MAX_BATCH_DIMS {
            recorder.decline(Decline::Unserved {
                why: "matmul supports at most 16 batch dimensions",
            });
            return;
        }
        let mut batch_dims = [M; MAX_BATCH_DIMS];
        for (index, &extent) in problem.batches.iter().enumerate() {
            let dim = batch_dimension(index);
            batch_dims[index] = dim;
            recorder.dim(dim, extent);
        }
        let all_batches = &batch_dims[..batch_len];

        recorder.dims(&[(M, problem.stated_rows), (N, problem.n), (K, problem.k)]);
        if problem.roles == ColumnRoles::Pairs {
            recorder.dim(S, 2);
        }
        if let Some(MatmulIndex::Slab { slabs, .. }) = problem.index {
            recorder.dim(EXPERT, slabs);
        }

        let Some(lhs) = record_lhs_input(recorder, &problem.batches, problem.batches_held.lhs)
        else {
            recorder.decline(Decline::Unserved {
                why: "lhs batch count does not factor into problem batch dimensions",
            });
            return;
        };
        let Some(rhs) = record_rhs_input(
            recorder,
            &problem.batches,
            problem.batches_held.rhs,
            matches!(problem.index, Some(MatmulIndex::Slab { .. })),
            problem.roles,
        ) else {
            recorder.decline(Decline::Unserved {
                why: "rhs batch count does not factor into problem batch dimensions",
            });
            return;
        };
        let grouped_ends = record_index_projections(recorder, problem.index, all_batches, lhs, rhs);

        let out = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
        if let Some(ends) = grouped_ends {
            recorder.set_projection(
                out,
                ProjectionKind::RunDelimited {
                    ends_input: ends,
                    run_dim: M,
                    total_extent_count: None,
                },
            );
        }
        recorder.output(out);

        let rounded_tf32 = problem.reading == MatmulReading::RoundedTf32;
        let Ok(lhs_spec) =
            operand_binding_spec(problem, lhs, MatmulOperand::Lhs, None, rounded_tf32)
        else {
            recorder.decline(Decline::Unserved {
                why: "stored tile dimensions exceed u32",
            });
            return;
        };
        let Ok(rhs_spec) =
            operand_binding_spec(problem, rhs, MatmulOperand::Rhs, None, rounded_tf32)
        else {
            recorder.decline(Decline::Unserved {
                why: "stored tile dimensions exceed u32",
            });
            return;
        };
        let Ok(mut out_spec) = operand_binding_spec(
            problem,
            out,
            MatmulOperand::Out,
            out_placement_override,
            false,
        ) else {
            recorder.decline(Decline::Unserved {
                why: "stored tile dimensions exceed u32",
            });
            return;
        };
        recorder.bind(lhs_spec);
        recorder.bind(rhs_spec);
        out_spec.accumulator_elem = Some(problem.sum());
        recorder.bind(out_spec);
    }

    /// Selects an exact subset of batch dimensions in `batches` (`len <= 16`) whose product equals
    /// `held`, writing their [`Dimension`] labels into `out` without heap allocation.
    ///
    /// Returns `None` when `batches.len() > MAX_BATCH_DIMS`, `out.len() < batches.len()`, or no
    /// subset of `batches` multiplies to `held`.
    pub fn select_batch_dims(
        batches: &[usize],
        held: usize,
        out: &mut [Dimension],
    ) -> Option<usize> {
        if batches.len() > MAX_BATCH_DIMS || out.len() < batches.len() {
            return None;
        }
        let total = batches.iter().copied().try_fold(1usize, usize::checked_mul);
        if batches.is_empty() {
            return (held == 1).then_some(0);
        }
        if held == 1 && total != Some(0) {
            return Some(0);
        }
        if total == Some(held) {
            for (i, slot) in out.iter_mut().take(batches.len()).enumerate() {
                *slot = batch_dimension(i);
            }
            return Some(batches.len());
        }
        if held == 0 {
            let zero_idx = batches.iter().position(|&ext| ext == 0)?;
            out[0] = batch_dimension(zero_idx);
            return Some(1);
        }
        let mask = find_subset_mask(batches, 0, held, 0)?;
        let mut len = 0usize;
        for i in 0..batches.len() {
            if (mask & (1u16 << i)) != 0 {
                out[len] = batch_dimension(i);
                len += 1;
            }
        }
        Some(len)
    }
}

fn find_subset_mask(batches: &[usize], idx: usize, remaining: usize, mask: u16) -> Option<u16> {
    if remaining == 1 {
        return Some(mask);
    }
    if idx >= batches.len() {
        return None;
    }
    let ext = batches[idx];
    if ext > 1
        && remaining.is_multiple_of(ext)
        && let Some(found) =
            find_subset_mask(batches, idx + 1, remaining / ext, mask | (1u16 << idx))
    {
        return Some(found);
    }
    find_subset_mask(batches, idx + 1, remaining, mask)
}

fn operand_binding_spec(
    problem: &MatmulRoutineProblem,
    id: TensorId,
    which: MatmulOperand,
    placement_override: Option<Placement>,
    rounded_tf32: bool,
) -> Result<OperandBindingSpec, ()> {
    let input = problem.inputs.get(which);
    let placement = placement_override.unwrap_or(Placement {
        elem_alignment: problem.elem_alignments.get(which),
        start_bytes: problem.start_bytes.get(which),
    });
    let stored_tile = match problem.stored_tiles.get(which) {
        Some(tile) => Some(StoredTileSpec {
            tile_row_count: u32::try_from(tile.rows).map_err(|_| ())?,
            tile_col_count: u32::try_from(tile.columns).map_err(|_| ())?,
        }),
        None => None,
    };
    let mut spec = match input.packing() {
        Some(packing) => {
            let mut stored =
                OperandBindingSpec::stored(id, problem.decoded_element(), packing.scheme);
            stored.inner_dim = Some(packing.operand.lined());
            stored.tile_order = packing.operand.tile_order();
            stored.outer_scale_spread = input.outer_spread;
            stored
        }
        None => {
            let mut plain = OperandBindingSpec::plain(id, problem.elements.get(which));
            plain.inner_dim = plain_inner_dim(which, problem.layouts.get(which));
            plain
        }
    };
    spec.placement = placement;
    spec.buffer_alignment = Some(problem.buffer_alignments.get(which));
    spec.stored_tile = stored_tile;
    spec.rounded_tf32 = rounded_tf32;
    Ok(spec)
}

fn plain_inner_dim(which: MatmulOperand, layout: MatmulLayout) -> Option<Dimension> {
    match (which, layout) {
        (MatmulOperand::Lhs, MatmulLayout::Row) => Some(K),
        (MatmulOperand::Lhs, MatmulLayout::Col) => Some(M),
        (MatmulOperand::Rhs, MatmulLayout::Row) => Some(N),
        (MatmulOperand::Rhs, MatmulLayout::Col) => Some(K),
        (MatmulOperand::Out, MatmulLayout::Row) => Some(N),
        (MatmulOperand::Out, MatmulLayout::Col) => Some(M),
        (_, MatmulLayout::Strided) => None,
    }
}

fn record_lhs_input(
    recorder: &mut CompositionRecorder,
    batches: &[usize],
    held: usize,
) -> Option<TensorId> {
    let mut dims = [M; MAX_BATCH_DIMS + 2];
    let len =
        MatmulProblemDescriber::select_batch_dims(batches, held, &mut dims[..MAX_BATCH_DIMS])?;
    dims[len] = M;
    dims[len + 1] = K;
    Some(recorder.input(&dims[..len + 2]))
}

fn record_rhs_input(
    recorder: &mut CompositionRecorder,
    batches: &[usize],
    held: usize,
    is_slab: bool,
    roles: ColumnRoles,
) -> Option<TensorId> {
    let mut dims = [M; MAX_BATCH_DIMS + 4];
    let mut len =
        MatmulProblemDescriber::select_batch_dims(batches, held, &mut dims[..MAX_BATCH_DIMS])?;
    if is_slab {
        dims[len] = EXPERT;
        len += 1;
    }
    if roles == ColumnRoles::Pairs {
        dims[len] = S;
        len += 1;
    }
    dims[len] = K;
    dims[len + 1] = N;
    let rhs = recorder.input(&dims[..len + 2]);
    recorder.set_roles(rhs, roles);
    Some(rhs)
}

fn record_index_projections(
    recorder: &mut CompositionRecorder,
    index: Option<MatmulIndex>,
    all_batches: &[Dimension],
    lhs: TensorId,
    rhs: TensorId,
) -> Option<TensorId> {
    match index {
        Some(MatmulIndex::Slab { rows, .. }) => {
            let entries = recorder.input(all_batches);
            recorder.set_projection(
                rhs,
                ProjectionKind::Slabbed {
                    table_input: entries,
                    slab_dim: EXPERT,
                },
            );
            record_slab_rows_projection(recorder, rows, all_batches, lhs)
        }
        Some(MatmulIndex::RunOfK) => {
            let ends = recorder.input(all_batches);
            let run_k = ProjectionKind::RunDelimited {
                ends_input: ends,
                run_dim: K,
                total_extent_count: None,
            };
            recorder.set_projection(lhs, run_k.clone());
            recorder.set_projection(rhs, run_k);
            None
        }
        None => None,
    }
}

fn record_slab_rows_projection(
    recorder: &mut CompositionRecorder,
    rows: SlabRows,
    all_batches: &[Dimension],
    lhs: TensorId,
) -> Option<TensorId> {
    match rows {
        SlabRows::PerBatch => None,
        SlabRows::Grouped {
            lhs: GroupedLhs::Runs,
        } => {
            let ends = recorder.input(all_batches);
            recorder.set_projection(
                lhs,
                ProjectionKind::RunDelimited {
                    ends_input: ends,
                    run_dim: M,
                    total_extent_count: None,
                },
            );
            Some(ends)
        }
        SlabRows::Grouped {
            lhs: GroupedLhs::Gathered,
        } => {
            let ends = recorder.input(all_batches);
            let gather_dims = [
                all_batches.first().copied().unwrap_or(batch_dimension(0)),
                M,
            ];
            let gather_slice = match all_batches.is_empty() {
                true => &gather_dims[1..],
                false => &gather_dims[..],
            };
            let source_rows = recorder.input(gather_slice);
            recorder.set_projection(
                lhs,
                ProjectionKind::Indexed {
                    table_input: source_rows,
                },
            );
            Some(ends)
        }
    }
}
