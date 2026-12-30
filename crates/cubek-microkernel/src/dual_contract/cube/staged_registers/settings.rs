use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_std::microkernel::StageLayout;

/// The knobs of a
/// [`CubeStagedRegistersDualContractMicrokernel`](crate::dual_contract::cube::CubeStagedRegistersDualContractMicrokernel):
/// the planes a cube holds, how each lays its units over its two products, and how its stages of
/// keys and values are held.
///
/// A plane holds as many rows as it has units, so that one unit alone takes each row's softmax.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersDualContractMicrokernelSettings {
    /// The most heads of the group one cube holds, which read the keys it stages: fewer where the
    /// device's cubes hold no more.
    pub heads: NonZeroUsize,
    /// Planes along one head's queries.
    pub planes_along_queries: NonZeroUsize,
    /// Units of a plane, and the rows it holds.
    pub units: NonZeroUsize,
    /// Units that split a stage's keys while the plane scores them, each scoring as many rows.
    pub units_along_keys: NonZeroUsize,
    /// Units that split the value dim while the plane sums its values, each summing as many rows.
    pub units_along_values: NonZeroUsize,
    /// Keys one stage holds.
    pub stage_keys: NonZeroUsize,
    /// Values of the head dim a unit reads at once of each row and each key it scores.
    pub score_depth: NonZeroUsize,
    /// Keys a unit reads at once of each row's probabilities while it sums its values.
    pub value_depth: NonZeroUsize,
    /// Stages of keys and values in flight while the units take one, that one included.
    pub pipelining: Pipelining,
    /// How each of them, and the query, is laid out in shared memory, which decides the banks its
    /// units read at once.
    pub layout: StageLayout,
}

impl CubeStagedRegistersDualContractMicrokernelSettings {
    /// Four planes of 32 rows, each of one head, over stages of 32 keys in padded rows: a unit
    /// scores 4 rows against 8 keys, then sums 8 rows of an eighth of the value dim.
    pub const DEFAULT: Self = Self {
        heads: NonZeroUsize::new(4).unwrap(),
        planes_along_queries: NonZeroUsize::new(1).unwrap(),
        units: NonZeroUsize::new(32).unwrap(),
        units_along_keys: NonZeroUsize::new(4).unwrap(),
        units_along_values: NonZeroUsize::new(8).unwrap(),
        stage_keys: NonZeroUsize::new(32).unwrap(),
        score_depth: NonZeroUsize::new(8).unwrap(),
        value_depth: NonZeroUsize::new(4).unwrap(),
        pipelining: Pipelining::SINGLE,
        layout: StageLayout::PaddedRows,
    };

    /// Stages half as long, their values summed two keys at a time: a wide head leaves less shared
    /// memory for a stage, and its rows fewer registers for a step.
    pub const SHORT_STAGES: Self = Self {
        stage_keys: NonZeroUsize::new(16).unwrap(),
        value_depth: NonZeroUsize::new(2).unwrap(),
        ..Self::DEFAULT
    };

    /// The default, then the shorter stages.
    pub const RACED: [Self; 2] = [Self::DEFAULT, Self::SHORT_STAGES];
}

impl core::fmt::Display for CubeStagedRegistersDualContractMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "heads={} planes_along_queries={} units={} units_along_keys={} units_along_values={} \
             stage_keys={} score_depth={} value_depth={} stages={}{}",
            self.heads,
            self.planes_along_queries,
            self.units,
            self.units_along_keys,
            self.units_along_values,
            self.stage_keys,
            self.score_depth,
            self.value_depth,
            self.pipelining.stage_count(),
            self.layout,
        )
    }
}
