//! Tiled matmul Operation facade: [`MatmulStrategy`] and [`Matmul`].

use crate::kernels::plan::MatmulCall;
use crate::kernels::{
    CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings, MatmulRoutine, MatmulRoutineSettings,
    UnitRegistersMatmulRoutine, UnitRegistersMatmulRoutineSettings,
};
use cubecl::tile::launch::TileLaunchReceiver;

/// Strategy selecting which tiled matmul routine [`Matmul`] prepares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MatmulStrategy {
    /// Try the default staged routine on the call's device, falling back to the unconditional
    /// unit-registers floor.
    #[default]
    Auto,
    /// Explicit matmul routine and its settings.
    Routine(MatmulRoutineSettings),
}

/// Tiled matmul Operation dispatching prepared [`MatmulTileLaunch`](super::MatmulTileLaunch)
/// instances through [`TileLaunchReceiver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Matmul {
    strategy: MatmulStrategy,
}

impl Matmul {
    /// Build a tiled matmul Operation using `strategy` without touching any device.
    pub fn new(strategy: MatmulStrategy) -> Self {
        Self { strategy }
    }

    /// Prepare a destination-targeting matmul launch on `call` and deliver it to `receiver`.
    pub fn launch_tile<V: TileLaunchReceiver>(&self, call: &MatmulCall, receiver: V) -> V::Output {
        match self.strategy {
            MatmulStrategy::Routine(settings) => settings.tile_launch(call, receiver),
            MatmulStrategy::Auto => {
                if let Ok(prepared) = CubeStagedMatmulRoutine.sink_launch_on(
                    &call.hw,
                    &call.client,
                    call.lhs.tensor.clone(),
                    call.rhs.tensor.clone(),
                    &CubeStagedMatmulRoutineSettings::DEFAULT,
                ) {
                    return receiver.receive(Ok(prepared));
                }
                let prepared = UnitRegistersMatmulRoutine.sink_launch_on(
                    &call.hw,
                    &call.client,
                    call.lhs.tensor.clone(),
                    call.rhs.tensor.clone(),
                    &UnitRegistersMatmulRoutineSettings::DEFAULT,
                );
                receiver.receive(prepared)
            }
        }
    }
}
