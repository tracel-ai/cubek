//! The roles a weight's columns play ([`ColumnRoles`]): one matrix, or two stored end to end and
//! read in pairs, as a gated product reads its gate and its up from one weight.

use cubecl::tile::Dimension;

use crate::matmul_dimensions::S;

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
    /// The roles a weight's column fragments, `(extent, stride)` coarsest first, are read in:
    /// pairs where the coarsest fragment, of two, lies inside the next, the strips of one role,
    /// at half its step, so the two are the stored strips
    /// ([`TileOrder::in_roles`](crate::layout::tile_order::TileOrder::in_roles)); one matrix where
    /// no fragment of two lies inside the next. `None` where one does at another step, which no
    /// order lays.
    pub fn of_fragments(columns: &[(usize, usize)]) -> Option<Self> {
        match columns {
            // A role of one strip steps nowhere along its strips, whatever their stride says.
            [(2, role), (strips, pitch), ..] if role < pitch => {
                (*strips == 1 || *pitch == 2 * role).then_some(Self::Pairs)
            }
            _ => Some(Self::Single),
        }
    }

    /// The roles of a reader holding `count` matrices along its columns, the extent of its
    /// [`S`](crate::matmul_dimensions::S): one, or a pair. `None` for any other count, which no
    /// weight's columns hold.
    pub fn from_count(count: usize) -> Option<Self> {
        match count {
            1 => Some(Self::Single),
            2 => Some(Self::Pairs),
            _ => None,
        }
    }

    /// The dimension a reader takes the roles apart along: [`S`] under pairs, none for one matrix.
    pub fn dimension(self) -> Option<Dimension> {
        match self {
            Self::Single => None,
            Self::Pairs => Some(S),
        }
    }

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

    /// A pair inside strips at half their step leads them; at another step it is no order's.
    #[test]
    fn a_pair_reads_as_roles_only_at_half_its_strips_step() {
        assert_eq!(
            ColumnRoles::of_fragments(&[(2, 8), (3, 16), (8, 1)]),
            Some(ColumnRoles::Pairs)
        );
        assert_eq!(ColumnRoles::of_fragments(&[(2, 8), (3, 24), (8, 1)]), None);
        assert_eq!(
            ColumnRoles::of_fragments(&[(6, 8), (8, 1)]),
            Some(ColumnRoles::Single)
        );
    }

    /// One matrix or a pair are read back from their count; no other count is roles.
    #[test]
    fn from_count_reads_one_matrix_or_a_pair() {
        for roles in [ColumnRoles::Single, ColumnRoles::Pairs] {
            assert_eq!(ColumnRoles::from_count(roles.count()), Some(roles));
        }
        assert_eq!(ColumnRoles::from_count(1), Some(ColumnRoles::Single));
        assert_eq!(ColumnRoles::from_count(2), Some(ColumnRoles::Pairs));
        assert_eq!(ColumnRoles::from_count(0), None);
        assert_eq!(ColumnRoles::from_count(3), None);
    }

    /// Pairs split only an even count of columns; one matrix holds any.
    #[test]
    fn role_width_of_odd_columns_is_none() {
        assert_eq!(ColumnRoles::Pairs.role_width(7), None);
        assert_eq!(ColumnRoles::Pairs.role_width(48), Some(24));
        assert_eq!(ColumnRoles::Single.role_width(7), Some(7));
    }
}
