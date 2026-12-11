//! Validates whether a reduction call lies within the operation's Domain.

use crate::ReduceError;
use cubek_microkernel::reduce::ReduceOperation;

/// Validates the mathematical Domain of a reduction call before any kernel prepares or launches.
pub struct ReduceDomainValidator;

impl ReduceDomainValidator {
    /// Checks that `axis` indexes a dimension of an input of rank `rank`.
    ///
    /// # Errors
    ///
    /// [`ReduceError::InvalidAxis`] when `axis >= rank`.
    pub fn validate_axis(rank: usize, axis: usize) -> Result<(), ReduceError> {
        if axis >= rank {
            return Err(ReduceError::InvalidAxis { axis, rank });
        }
        Ok(())
    }

    /// Checks that `written_per_row > 0`, that the reduced axis holds at least `written_per_row`
    /// elements, and that `output_shape` matches `input_shape` with `axis` replaced by
    /// `written_per_row`.
    ///
    /// # Assumptions
    ///
    /// - `axis < input_shape.len()`.
    ///
    /// # Errors
    ///
    /// [`ReduceError::EmptyTopK`], [`ReduceError::ReduceAxisTooSmall`], or
    /// [`ReduceError::MismatchOutputShape`].
    pub fn validate_shape(
        input_shape: &[usize],
        output_shape: &[usize],
        axis: usize,
        written_per_row: usize,
    ) -> Result<(), ReduceError> {
        if written_per_row == 0 {
            return Err(ReduceError::EmptyTopK);
        }
        if input_shape[axis] < written_per_row {
            return Err(ReduceError::ReduceAxisTooSmall {
                axis_length: input_shape[axis],
                k: written_per_row,
            });
        }
        let mut expected_shape = input_shape.to_vec();
        expected_shape[axis] = written_per_row;
        if output_shape != expected_shape {
            return Err(ReduceError::MismatchOutputShape {
                expected_shape,
                output_shape: output_shape.to_vec(),
            });
        }
        Ok(())
    }

    /// Checks that `indices_shape` equals `values_shape`, giving one index per output value.
    ///
    /// # Errors
    ///
    /// [`ReduceError::MismatchIndicesShape`] when the two shapes differ.
    pub fn validate_indices_shape(
        values_shape: &[usize],
        indices_shape: &[usize],
    ) -> Result<(), ReduceError> {
        if indices_shape != values_shape {
            return Err(ReduceError::MismatchIndicesShape {
                values_shape: values_shape.to_vec(),
                indices_shape: indices_shape.to_vec(),
            });
        }
        Ok(())
    }

    /// Checks that an unbound input states at least one lane per line.
    ///
    /// # Errors
    ///
    /// [`ReduceError::InvalidUnboundLaneCount`] when `lane_count == 0`.
    pub fn validate_unbound_lane_count(lane_count: usize) -> Result<(), ReduceError> {
        if lane_count == 0 {
            return Err(ReduceError::InvalidUnboundLaneCount);
        }
        Ok(())
    }

    /// Maps `operation` to the indexed variant that writes both values and indices: `Max` becomes
    /// `ArgMax`, `Min` becomes `ArgMin`, and `TopK` becomes `ArgTopK`.
    ///
    /// # Errors
    ///
    /// [`ReduceError::IndicesUnsupported`] when `operation` carries no index beside its value.
    pub fn indexed_operation(operation: ReduceOperation) -> Result<ReduceOperation, ReduceError> {
        match operation {
            ReduceOperation::Max | ReduceOperation::ArgMax => Ok(ReduceOperation::ArgMax),
            ReduceOperation::Min | ReduceOperation::ArgMin => Ok(ReduceOperation::ArgMin),
            ReduceOperation::TopK { k } | ReduceOperation::ArgTopK { k } => {
                Ok(ReduceOperation::ArgTopK { k })
            }
            ReduceOperation::Sum => Err(unindexed("Sum")),
            ReduceOperation::Prod => Err(unindexed("Prod")),
            ReduceOperation::Mean => Err(unindexed("Mean")),
            ReduceOperation::MaxAbs => Err(unindexed("MaxAbs")),
            ReduceOperation::Any => Err(unindexed("Any")),
            ReduceOperation::All => Err(unindexed("All")),
        }
    }
}

fn unindexed(operation: &'static str) -> ReduceError {
    ReduceError::IndicesUnsupported { operation }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROW_COUNT: usize = 4;
    const ROW_VALUE_COUNT: usize = 8;
    const AXIS: usize = 1;

    #[test]
    fn a_top_k_keeping_nothing_is_outside_the_domain() {
        let result = ReduceDomainValidator::validate_shape(
            &[ROW_COUNT, ROW_VALUE_COUNT],
            &[ROW_COUNT, 0],
            AXIS,
            0,
        );
        assert!(matches!(result, Err(ReduceError::EmptyTopK)), "{result:?}");
    }

    #[test]
    fn a_top_k_keeping_more_than_a_row_is_outside_the_domain() {
        let k = ROW_VALUE_COUNT + 1;
        let result = ReduceDomainValidator::validate_shape(
            &[ROW_COUNT, ROW_VALUE_COUNT],
            &[ROW_COUNT, k],
            AXIS,
            k,
        );
        assert!(
            matches!(result, Err(ReduceError::ReduceAxisTooSmall { .. })),
            "{result:?}"
        );
    }

    #[test]
    fn an_output_not_one_wide_along_the_axis_is_outside_the_domain() {
        let result = ReduceDomainValidator::validate_shape(
            &[ROW_COUNT, ROW_VALUE_COUNT],
            &[ROW_COUNT, 2],
            AXIS,
            1,
        );
        assert!(
            matches!(result, Err(ReduceError::MismatchOutputShape { .. })),
            "{result:?}"
        );
    }

    #[test]
    fn an_axis_past_the_rank_is_outside_the_domain() {
        let rank = 2;
        let result = ReduceDomainValidator::validate_axis(rank, rank);
        assert!(
            matches!(result, Err(ReduceError::InvalidAxis { .. })),
            "{result:?}"
        );
    }

    #[test]
    fn indices_of_another_shape_are_outside_the_domain() {
        let result =
            ReduceDomainValidator::validate_indices_shape(&[ROW_COUNT, 1], &[1, ROW_COUNT]);
        assert!(
            matches!(result, Err(ReduceError::MismatchIndicesShape { .. })),
            "{result:?}"
        );
    }

    #[test]
    fn zero_unbound_lanes_are_outside_the_domain() {
        let result = ReduceDomainValidator::validate_unbound_lane_count(0);
        assert!(
            matches!(result, Err(ReduceError::InvalidUnboundLaneCount)),
            "{result:?}"
        );
    }

    fn has_no_index_to_write(operation: ReduceOperation, name: &str) {
        let result = ReduceDomainValidator::indexed_operation(operation);
        assert!(
            matches!(result, Err(ReduceError::IndicesUnsupported { operation }) if operation == name),
            "{result:?}"
        );
    }

    #[test]
    fn non_indexed_operations_are_refused() {
        for (operation, name) in [
            (ReduceOperation::Sum, "Sum"),
            (ReduceOperation::Prod, "Prod"),
            (ReduceOperation::Mean, "Mean"),
            (ReduceOperation::MaxAbs, "MaxAbs"),
            (ReduceOperation::Any, "Any"),
            (ReduceOperation::All, "All"),
        ] {
            has_no_index_to_write(operation, name);
        }
    }

    #[test]
    fn indexed_operations_map_to_arg_variants() {
        assert_eq!(
            ReduceDomainValidator::indexed_operation(ReduceOperation::Max).ok(),
            Some(ReduceOperation::ArgMax)
        );
        assert_eq!(
            ReduceDomainValidator::indexed_operation(ReduceOperation::Min).ok(),
            Some(ReduceOperation::ArgMin)
        );
        assert_eq!(
            ReduceDomainValidator::indexed_operation(ReduceOperation::TopK { k: 3 }).ok(),
            Some(ReduceOperation::ArgTopK { k: 3 })
        );
    }

    #[test]
    fn a_well_shaped_call_is_inside_the_domain() {
        assert!(
            ReduceDomainValidator::validate_shape(
                &[ROW_COUNT, ROW_VALUE_COUNT],
                &[ROW_COUNT, 1],
                AXIS,
                1,
            )
            .is_ok()
        );
    }
}
