//! What tells one reduction from another for the autotune ([`ReduceKey`]).

use crate::kernels::{
    ReduceElements, ReduceIndices, ReduceOperandLayout, ReduceRoutineProblem, ReduceTensors,
    ReduceWorkspaceCapacity,
};
use cubecl::AutotuneKey;
use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Geometry};
use cubek_microkernel::reduce::{REDUCED, ReduceOperation};
use cubek_std::tune_key::LineAlignment;
use serde::{Deserialize, Serialize};

/// What tells one reduction from another for the autotune: its elements, its operation, how its
/// lines lie, the widest line each buffer takes (including start byte offsets), how long a row is,
/// how many rows there are, whether its caller gave scratch, and whether any operand is tiled.
/// How many axes the rows run along is not: every routine places its owners along one dimension of
/// rows whatever the rank.
///
/// **The rows are bucketed in powers of two, whatever the autotune level.** cubecl's anchor scales
/// its base by the level, so a bucket would be a power of three or five, which no line of a key
/// divides: the problem a key stands for would be read a value a line, and the candidates ranked
/// at lanes its calls do not run.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct ReduceKey {
    pub elements: ReduceElements,
    pub indices: Option<ElemType>,
    pub operation: ReduceOperation,
    pub lines_along: Dimension,
    /// The lanes of the widest line, a power of two, the input's buffer takes.
    pub input_lane_count: usize,
    /// The lanes of the widest line, a power of two, the output's buffer takes, and the indices'
    /// beside it.
    pub out_lane_count: usize,
    /// How many values a row holds, at its bucket.
    pub row_value_count: usize,
    /// How many rows there are, at their bucket.
    pub row_count: usize,
    /// Whether the caller gave scratch: a call given none cannot run a winner that takes it.
    pub has_workspace: bool,
    /// Whether any operand buffer is storage-tiled.
    pub is_tiled: bool,
}

/// The count a key holds for rows of `row_value_count` values: the power of four at or above it,
/// from 16 to [`LARGEST_BUCKET_COUNT`].
fn bucket_of_row_value_count(row_value_count: usize) -> usize {
    const FEWEST_COUNT: usize = 16;
    power_at_or_above(4, row_value_count).clamp(FEWEST_COUNT, LARGEST_BUCKET_COUNT)
}

/// The count a key holds for `row_count` rows: the power of eight at or above it, at most
/// [`LARGEST_BUCKET_COUNT`].
fn bucket_of_row_count(row_count: usize) -> usize {
    power_at_or_above(8, row_count).min(LARGEST_BUCKET_COUNT)
}

/// The count past which every call shares a bucket.
const LARGEST_BUCKET_COUNT: usize = 1 << 20;

/// The power of `base` at or above `count`, one for none, saturating on `usize` overflow.
fn power_at_or_above(base: usize, count: usize) -> usize {
    let below = base.pow(count.max(1).ilog(base));
    match below < count {
        true => below.saturating_mul(base),
        false => below,
    }
}

/// Buckets `problem.reduced_extent()` without crossing its admission limit: an already-out-of-range
/// extent stays unbucketed so keyed `prepare` declines consistently with `launch`, and a valid
/// extent is capped to the largest multiple of its line alignment within the limit so bucketing
/// never falsely declines narrow index outputs or integer means.
fn keyed_row_value_count(
    problem: &ReduceRoutineProblem,
    lines_along: Dimension,
    input_lane_count: usize,
) -> usize {
    let raw = problem.reduced_extent();
    let bucket = bucket_of_row_value_count(raw);
    let Some(limit) = problem.max_admitted_row_value_count() else {
        return bucket;
    };
    if raw > limit {
        return raw;
    }
    let step = match lines_along == REDUCED {
        true => input_lane_count.max(1),
        false => 1,
    };
    bucket.min(limit - (limit % step))
}

/// The lanes of the widest line, a power of two at most [`LineAlignment::MAX_LANE_COUNT`], that
/// divides `value_count`: the widest that keeps every line within one row of that many values.
fn widest_line_within_value_count(value_count: usize) -> usize {
    match value_count {
        0 => LineAlignment::MAX_LANE_COUNT,
        value_count => LineAlignment::within_extent_count(value_count).lane_count(),
    }
}

impl ReduceKey {
    /// The key of `out = operation(input)` along axis `axis`, read off the operands' geometry
    /// alone: what a caller holding no client or bound tensor, such as a fused reduction keying
    /// its tune, finds the candidate of a call binding those operands under. It gives no scratch;
    /// a caller that does sets [`has_workspace`](Self::has_workspace).
    ///
    /// # Assumptions
    ///
    /// - `axis < input.shape().len()`.
    /// - `out.shape()` matches `input.shape()` with `axis` equal to `operation.written_per_row()`.
    ///
    /// # Panics
    ///
    /// Where an Assumption is broken.
    pub fn stated(
        input: &Geometry,
        out: &Geometry,
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
    ) -> Self {
        Self::from(&ReduceRoutineProblem::stated(
            input, out, axis, operation, elements,
        ))
    }
}

impl From<&ReduceTensors> for ReduceKey {
    fn from(tensors: &ReduceTensors) -> Self {
        Self::from(tensors.problem())
    }
}

impl From<&ReduceTensors<Geometry>> for ReduceKey {
    /// The key of the call whose input the caller binds, read off the input's own geometry
    /// rather than the lanes the caller binds it at: the key a call binding that input gets, so a
    /// fused reduction finds the candidate its unfused round settled.
    fn from(tensors: &ReduceTensors<Geometry>) -> Self {
        Self::from(&tensors.stated_problem())
    }
}

impl From<&ReduceRoutineProblem> for ReduceKey {
    /// # Panics
    ///
    /// Where an Assumption of [`ReduceRoutineProblem`] is broken.
    fn from(problem: &ReduceRoutineProblem) -> Self {
        let out_lanes = problem
            .out_layout
            .line_alignment(problem.elements.out)
            .lane_count();
        let out_lane_count = problem.indices.map_or(out_lanes, |indices| {
            out_lanes.min(indices.layout.line_alignment(indices.element).lane_count())
        });
        // A line runs within its axis, whatever the buffer's alignment says.
        let input_lanes = problem
            .input_layout
            .line_alignment(problem.elements.input)
            .lane_count();
        let input_lane_count =
            input_lanes.min(widest_line_within_value_count(problem.line_stays_in()));
        let lines_along = problem.lines_along();
        Self::new(
            problem.elements,
            problem.indices.map(|indices| indices.element),
            problem.operation,
            lines_along,
            input_lane_count,
            out_lane_count,
            keyed_row_value_count(problem, lines_along, input_lane_count),
            bucket_of_row_count(problem.row_count()),
            problem.workspace_capacity.is_some(),
            problem.has_tiled_operand(),
        )
    }
}

impl From<&ReduceKey> for ReduceRoutineProblem {
    /// A matrix of the key's rows and their values: the reduced axis the inner one where the lines
    /// lie along it, the outer where they lie across it, each buffer aligned to the widest line
    /// the key holds for it.
    fn from(key: &ReduceKey) -> Self {
        let (shape, axis) = match key.lines_along == REDUCED {
            true => (vec![key.row_count, key.row_value_count], 1),
            false => (vec![key.row_value_count, key.row_count], 0),
        };
        let input_layout = ReduceOperandLayout {
            is_tiled: key.is_tiled,
            ..ReduceOperandLayout::dense_rows_of_value_count(key.input_lane_count)
        };
        let out_layout = ReduceOperandLayout::dense_rows_of_value_count(key.out_lane_count);
        Self {
            input_layout,
            out_layout,
            contiguous: Some(shape.len() - 1),
            shape,
            axis,
            operation: key.operation,
            elements: key.elements,
            indices: key.indices.map(|element| ReduceIndices {
                element,
                layout: out_layout,
            }),
            workspace_capacity: key
                .has_workspace
                .then_some(ReduceWorkspaceCapacity::UNBOUNDED),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::BATCH;
    use cubecl::ir::FloatKind;
    use cubecl::std::tensor::TensorHandle;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn rows_one_value_long_take_lines_one_wide() {
        let input = Geometry::row_major(&[128, 1, 1]);
        let problem = ReduceRoutineProblem::stated(
            &input,
            &input,
            2,
            ReduceOperation::Sum,
            ReduceElements::for_operation(ReduceOperation::Sum, F32, None),
        );
        assert_eq!(ReduceKey::from(&problem).input_lane_count, 1);
    }

    #[test]
    fn a_row_length_is_keyed_by_a_power_of_four() {
        assert_eq!(bucket_of_row_value_count(4097), 16384);
    }

    #[test]
    fn a_row_length_a_power_of_four_is_its_own_bucket() {
        assert_eq!(bucket_of_row_value_count(4096), 4096);
    }

    #[test]
    fn a_row_count_is_keyed_by_a_power_of_eight() {
        assert_eq!(bucket_of_row_count(65), 512);
    }

    #[test]
    fn a_row_count_past_the_largest_bucket_is_keyed_by_it() {
        assert_eq!(
            bucket_of_row_count(LARGEST_BUCKET_COUNT + 1),
            LARGEST_BUCKET_COUNT
        );
    }

    #[test]
    fn a_call_given_scratch_is_keyed_by_it() {
        let problem = ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity::UNBOUNDED),
            ..ReduceRoutineProblem::dense(&[4, 300], 1, ReduceOperation::Sum)
        };
        assert!(ReduceKey::from(&problem).has_workspace);
    }

    #[test]
    fn a_call_given_no_scratch_is_keyed_by_none() {
        let problem = ReduceRoutineProblem::dense(&[4, 300], 1, ReduceOperation::Sum);
        assert!(!ReduceKey::from(&problem).has_workspace);
    }

    #[test]
    fn a_start_byte_offset_narrows_the_keyed_lane_count() {
        let mut problem = ReduceRoutineProblem::dense(&[4, 256], 1, ReduceOperation::Sum);
        problem.input_layout.start_bytes = 4; // 1 f32 element offset -> lane_count 1
        assert_eq!(ReduceKey::from(&problem).input_lane_count, 1);
    }

    #[test]
    fn a_tiled_operand_is_reflected_in_the_key_and_round_trip() {
        let mut problem = ReduceRoutineProblem::dense(&[4, 256], 1, ReduceOperation::Sum);
        problem.input_layout.is_tiled = true;
        let key = ReduceKey::from(&problem);
        assert!(key.is_tiled);
        assert!(ReduceRoutineProblem::from(&key).has_tiled_operand());
    }

    const ROW_VALUE_COUNT: usize = 1024;
    const ROW_COUNT: usize = 64;
    const LANE_COUNT: usize = 4;

    fn key_of_lines(lines_along: Dimension) -> ReduceKey {
        ReduceKey {
            elements: ReduceElements {
                input: F32,
                accumulator: F32,
                out: F32,
            },
            indices: None,
            operation: ReduceOperation::Sum,
            lines_along,
            input_lane_count: LANE_COUNT,
            out_lane_count: LANE_COUNT,
            row_value_count: ROW_VALUE_COUNT,
            row_count: ROW_COUNT,
            has_workspace: false,
            is_tiled: false,
        }
    }

    fn problem_in_lines(shape: &[usize], axis: usize) -> ReduceRoutineProblem {
        let layout = ReduceOperandLayout::dense_rows_of_value_count(LANE_COUNT);
        ReduceRoutineProblem {
            input_layout: layout,
            out_layout: layout,
            ..ReduceRoutineProblem::dense(shape, axis, ReduceOperation::Sum)
        }
    }

    #[test]
    fn a_key_along_the_axis_stands_for_rows_of_its_buckets() {
        assert_eq!(
            ReduceRoutineProblem::from(&key_of_lines(REDUCED)),
            problem_in_lines(&[ROW_COUNT, ROW_VALUE_COUNT], 1)
        );
    }

    #[test]
    fn a_key_across_the_axis_stands_for_columns_of_its_buckets() {
        assert_eq!(
            ReduceRoutineProblem::from(&key_of_lines(BATCH)),
            problem_in_lines(&[ROW_VALUE_COUNT, ROW_COUNT], 0)
        );
    }

    #[test]
    fn a_keys_problem_along_the_axis_has_that_key() {
        let problem = problem_in_lines(&[ROW_COUNT, ROW_VALUE_COUNT], 1);
        assert_eq!(ReduceKey::from(&problem), key_of_lines(REDUCED));
    }

    #[test]
    fn a_keys_problem_across_the_axis_has_that_key() {
        let problem = problem_in_lines(&[ROW_VALUE_COUNT, ROW_COUNT], 0);
        assert_eq!(ReduceKey::from(&problem), key_of_lines(BATCH));
    }

    #[test]
    fn an_unbound_call_keys_as_its_bound_call() {
        let client = cubecl::test_device().client();
        let shape = [ROW_COUNT, ROW_VALUE_COUNT];
        let out = TensorHandle::empty(&client, [ROW_COUNT, 1], F32);
        let key = key_of_lines(REDUCED);
        let tensors = ReduceTensors::unbound(
            &client,
            Geometry::row_major(&shape),
            2,
            out.binding(),
            1,
            key.operation,
            key.elements,
        )
        .expect("valid unbound tensors");
        assert_eq!(
            ReduceKey::from(&tensors).input_lane_count,
            LineAlignment::MAX_LANE_COUNT
        );
    }

    #[test]
    fn a_key_holds_the_widest_line_its_input_takes() {
        const ROW_VALUE_COUNT: usize = 300;
        let key = ReduceKey::from(&ReduceRoutineProblem::dense(
            &[8, ROW_VALUE_COUNT],
            1,
            ReduceOperation::Sum,
        ));
        assert_eq!(key.input_lane_count, 4);
    }

    #[test]
    fn a_stored_piece_takes_its_own_lanes() {
        const PIECE_LANE_COUNT: usize = 8;
        let layout = ReduceOperandLayout::stored_piece_at_lane_count(PIECE_LANE_COUNT);
        assert_eq!(layout.line_alignment(F32).lane_count(), PIECE_LANE_COUNT);
    }

    #[test]
    fn power_at_or_above_saturates_without_overflow_for_extreme_counts() {
        assert_eq!(bucket_of_row_count(usize::MAX), LARGEST_BUCKET_COUNT);
        assert_eq!(bucket_of_row_value_count(usize::MAX), LARGEST_BUCKET_COUNT);
    }

    #[test]
    fn keying_a_narrow_i8_argmax_preserves_admission_and_idempotence() {
        use crate::kernels::ReduceCandidate;
        use cubecl::ir::IntKind;
        use cubek_std::devices;
        let hw = devices::m2_pro();
        let mut problem = ReduceRoutineProblem::dense(&[2, 100], 1, ReduceOperation::ArgMax);
        problem.elements.out = ElemType::Int(IntKind::I8);
        let key = ReduceKey::from(&problem);
        let keyed_problem = ReduceRoutineProblem::from(&key);
        let candidate = ReduceCandidate::list(&hw).remove(0);
        assert!(candidate.prepared(&key).is_some());
        assert_eq!(ReduceKey::from(&keyed_problem), key);
    }

    #[test]
    fn keying_an_indexed_row_past_32_bits_keeps_it_declined() {
        use crate::kernels::ReduceCandidate;
        use cubek_std::devices;
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[1, 1usize << 32], 1, ReduceOperation::ArgMax);
        let key = ReduceKey::from(&problem);
        let candidate = ReduceCandidate::list(&hw).remove(0);
        assert!(candidate.prepared(&key).is_none());
    }
}
