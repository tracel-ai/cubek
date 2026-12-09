//! Per-stage-variant contract.

use cubek_std::InvalidConfigError;

use crate::{
    definition::MatmulSetupError,
    multi_level::{CubeDimResource, definition::BatchMatmulBlueprint},
};

use super::{PartitionedStageMatmul, StageMatmul};

pub trait StageVariant: Sized {
    /// Compute resources required for this stage variant on the given
    /// blueprint.
    fn cubedim_resource(
        blueprint: &BatchMatmulBlueprint,
    ) -> Result<CubeDimResource, InvalidConfigError>;

    /// Per-variant blueprint validation.
    fn validate_blueprint(
        blueprint: &BatchMatmulBlueprint,
        plane_dim: u32,
    ) -> Result<(), MatmulSetupError>;

    /// Wrap shared [`PartitionedStageMatmul`] data into the variant of
    /// [`StageMatmul`] that matches this kind.
    fn build(data: PartitionedStageMatmul) -> StageMatmul;
}
