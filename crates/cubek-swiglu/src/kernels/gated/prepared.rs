//! Prepared gated-product launch metadata ([`GatedPrepared`]) for autotuning deduplication and
//! roofline priority estimation.

use cubek_compose::PreparedLaunch;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::LaunchSettings;

/// Prepared gated-product launch metadata holding its launch grid, analytical performance
/// estimate, and compiled blueprint identity for candidate deduplication.
///
/// # Guarantees
///
/// - Two prepared launches compare equal if and only if they compile the same kernel: the same
///   blueprint, `cube_dim`, and settled vector widths.
#[derive(Clone, Debug)]
pub struct GatedPrepared {
    prepared: PreparedLaunch,
    estimate: KernelEstimate,
}

impl GatedPrepared {
    /// The cubes and units the launch spawns.
    pub fn launch(&self) -> &LaunchSettings {
        &self.prepared.grid().launch
    }

    /// Analytical performance estimate of the prepared launch.
    pub fn estimate(&self) -> &KernelEstimate {
        &self.estimate
    }

    /// Borrows the underlying `cubek-compose` [`PreparedLaunch`].
    pub fn prepared_launch(&self) -> &PreparedLaunch {
        &self.prepared
    }

    /// Whether the prepared microkernel uses block-scaled matrix instructions.
    pub fn is_block_scaled(&self) -> bool {
        self.prepared
            .contract_meta()
            .is_some_and(|meta| meta.is_block_scaled)
    }

    /// Rows covered by one cube's output box.
    pub fn cube_box_row_count(&self) -> usize {
        self.prepared
            .contract_meta()
            .map_or(0, |meta| meta.box_row_count)
    }

    /// Per-role columns covered by one cube's output box.
    pub fn cube_box_col_count(&self) -> usize {
        self.prepared
            .contract_meta()
            .map_or(0, |meta| meta.box_col_count)
    }
}

impl GatedPrepared {
    pub(crate) fn new(prepared: PreparedLaunch, estimate: KernelEstimate) -> Self {
        Self { prepared, estimate }
    }
}

impl PartialEq for GatedPrepared {
    fn eq(&self, other: &Self) -> bool {
        prepared_eq(&self.prepared, &other.prepared)
    }
}

impl Eq for GatedPrepared {}

fn prepared_eq(left: &PreparedLaunch, right: &PreparedLaunch) -> bool {
    left.blueprint() == right.blueprint()
        && left.grid().launch.cube_dim == right.grid().launch.cube_dim
        && left.width() == right.width()
        && left.operand_widths() == right.operand_widths()
}
