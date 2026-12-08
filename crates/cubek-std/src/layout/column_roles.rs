//! The roles a weight's columns play ([`ColumnRoles`]): one matrix, or two stored end to end and
//! read in pairs, as a gated product reads its gate and its up from one weight.

/// The kinds of a weight's columns: one matrix, or two matrices end to end along its columns, the
/// first half of them then the second, which a reader may take in pairs, a column of each role at
/// once. The roles are the dimension [`S`](crate::matmul_dimensions::S) of the columns' reader.
///
/// # Guarantees
///
/// [`Single`](Self::Single) is the default, and a weight stated with no roles reads as it.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum ColumnRoles {
    /// One matrix: every column plays the one role.
    #[default]
    Single,
    /// Two matrices end to end: the first half of the columns plays role `0`, the second role `1`.
    Pairs,
}

impl ColumnRoles {
    /// The extent of [`S`](crate::matmul_dimensions::S): the matrices the columns hold.
    pub fn count(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Pairs => 2,
        }
    }

    /// The columns one role holds of `columns`: `None` where the roles do not split them evenly.
    pub fn role_width(self, columns: usize) -> Option<usize> {
        let count = self.count();
        columns.is_multiple_of(count).then_some(columns / count)
    }
}

#[cfg(test)]
mod tests {
    use super::ColumnRoles;

    /// Pairs split only an even count of columns; one matrix holds any.
    #[test]
    fn role_width_of_odd_columns_is_none() {
        assert_eq!(ColumnRoles::Pairs.role_width(7), None);
        assert_eq!(ColumnRoles::Pairs.role_width(48), Some(24));
        assert_eq!(ColumnRoles::Single.role_width(7), Some(7));
    }
}
