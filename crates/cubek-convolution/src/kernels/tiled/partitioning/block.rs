use cubecl::tile::Space;
use cubek_microkernel::matmul::MatmulStage;

use crate::kernels::tiled::ConvRoles;

/// What one cube covers of the output, and how deep one stage of the contraction runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvBlock {
    /// Output cells along the rows dimension.
    pub rows: usize,
    /// Positions along the across dimension, which share each rhs stage unless the rhs lies along
    /// that dimension too.
    pub across: usize,
    /// Output cells along the columns dimension.
    pub columns: usize,
    /// Contraction cells one stage holds.
    pub depth: usize,
}

impl ConvBlock {
    /// Output positions the lhs stage holds: every row at every across position.
    pub fn positions(&self) -> usize {
        self.rows * self.across
    }

    /// The box one stage holds under `roles`: the rows of every across position and the columns.
    /// The rhs stage is shared by the across positions, so only the lhs one grows with them, unless
    /// the rhs lies along the dimension across too (a flattened grouped convolution goes across
    /// its groups): then every position holds a block of both, beside the others.
    pub fn stage(&self, roles: &ConvRoles) -> MatmulStage {
        let dimensions = roles.dimensions();
        let rows = match roles.rhs_across() {
            Some(across) => vec![(dimensions.m, self.rows), (across, self.across)],
            None => vec![(dimensions.m, self.positions())],
        };
        let extents: Vec<_> = rows
            .into_iter()
            .chain([(dimensions.n, self.columns), (dimensions.k, self.depth)])
            .collect();
        MatmulStage::new(Space::new(&extents), dimensions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::ConvolutionOperation::{self, BackwardData, BackwardWeight, Forward};
    use crate::kernels::tiled::ConvGrouping;
    use crate::launch::{EndPadding, SpatialWindow};

    const BLOCK: ConvBlock = ConvBlock {
        rows: 16,
        across: 2,
        columns: 32,
        depth: 96,
    };

    /// The roles of a 2d `operation` of `groups` groups at stride 1.
    fn roles(operation: ConvolutionOperation, groups: usize) -> ConvRoles {
        let window = SpatialWindow {
            stride: 1,
            padding: 1,
            dilation: 1,
            end: EndPadding::AsBeginning,
        };
        ConvRoles::of(
            operation,
            ConvGrouping::from_group_count(groups),
            &[window, window],
        )
        .expect("a served operation")
    }

    /// A flattened grouped convolution goes across its groups, which the weight lies along too:
    /// each position holds a block of both operands.
    #[test]
    fn a_flattened_grouped_convolution_holds_a_block_per_group() {
        for operation in [Forward, BackwardData] {
            let stage = BLOCK.stage(&roles(operation, 2).flattened());

            assert_eq!(stage.blocks(), BLOCK.across, "{operation:?}");
            assert_eq!(
                stage.extent(stage.dimensions().m),
                BLOCK.rows,
                "{operation:?}"
            );
        }
    }

    /// Positions across a dimension the weight does not lie along share its stage, grouped or not,
    /// whatever the operation.
    #[test]
    fn positions_across_the_input_alone_share_the_rhs_stage() {
        for (operation, groups) in [(Forward, 1), (Forward, 2), (BackwardWeight, 2)] {
            let stage = BLOCK.stage(&roles(operation, groups));

            assert_eq!(stage.blocks(), 1, "{operation:?}, {groups} groups");
            assert_eq!(
                stage.extent(stage.dimensions().m),
                BLOCK.positions(),
                "{operation:?}, {groups} groups"
            );
        }
    }
}
