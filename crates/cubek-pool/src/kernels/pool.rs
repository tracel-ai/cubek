//! Tiled max-pooling Operation facade: [`PoolStrategy`] and [`Pool`].

use crate::kernels::{CubeMaxPoolRoutine, CubeMaxPoolRoutineSettings, PoolTensors, PoolTileLaunch};
use cubecl::tile::Geometry;
use cubecl::tile::launch::TileLaunchReceiver;
use cubek_std::Hardware;
use cubek_std::routine::Routine;

/// Strategy selecting which tiled max-pooling routine [`Pool`] prepares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PoolStrategy {
    /// First serving [`CubeMaxPoolRoutine`] setting on the target device.
    #[default]
    Auto,
    /// Explicit [`CubeMaxPoolRoutine`] settings.
    Cube(CubeMaxPoolRoutineSettings),
}

/// Tiled max-pooling Operation dispatching prepared [`PoolTileLaunch`] instances through
/// [`TileLaunchReceiver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Pool {
    strategy: PoolStrategy,
}

impl Pool {
    /// Build a tiled max-pooling Operation using `strategy` without touching any device.
    pub fn new(strategy: PoolStrategy) -> Self {
        Self { strategy }
    }

    /// Prepare a sink-targeting max-pooling launch over `tensors` on `hw` and deliver it to
    /// `receiver`.
    pub fn launch_tile<V: TileLaunchReceiver>(
        &self,
        hw: &Hardware,
        tensors: PoolTensors<Geometry>,
        receiver: V,
    ) -> V::Output {
        let prepared = match self.strategy {
            PoolStrategy::Cube(settings) => {
                CubeMaxPoolRoutine::prepare(hw, tensors.problem(), &settings).and_then(
                    |(bp, grid)| PoolTileLaunch::new(CubeMaxPoolRoutine, tensors, &bp, grid),
                )
            }
            PoolStrategy::Auto => CubeMaxPoolRoutine::prepare_first_served(hw, tensors.problem())
                .and_then(|(bp, grid)| PoolTileLaunch::new(CubeMaxPoolRoutine, tensors, &bp, grid)),
        };
        receiver.receive(prepared)
    }
}
