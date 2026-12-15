use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, prelude::*};

/// The left operand of one contraction as the runs it lies in, each a term of one sum over the
/// same Space.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct LhsRuns {
    pub first: Tile,
    /// The runs added to the first's sum, where it lies in three.
    pub rest: ComptimeOption<LhsRunPair>,
}

/// The second and third runs of an [`LhsRuns`].
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct LhsRunPair {
    /// The run added to the first's sum.
    pub second: Tile,
    /// The run added after the second.
    pub third: Tile,
}
