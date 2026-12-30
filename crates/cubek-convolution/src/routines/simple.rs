use cubek_matmul::multi_level::{
    args::TensorArgs,
    components::global::read::sync_full_strided::SyncFullStridedLoading,
    definition::BatchMatmulBlueprint,
    routines::batch::simple::{SimpleAlgorithm, SimpleArgs},
};

use crate::{components::global::read::strategy::sync_bias::SyncBiasLoading, routines::Routine};

/// The partial sums of a split weight gradient, on matrix instructions.
pub struct SimpleSyncStridedConv;

impl Routine for SimpleSyncStridedConv {
    type Blueprint = BatchMatmulBlueprint;
    type Strategy = SimpleArgs;
    type MatmulRoutine =
        SimpleAlgorithm<SyncFullStridedLoading, SyncFullStridedLoading, SyncBiasLoading>;
    type Args = TensorArgs;
}
