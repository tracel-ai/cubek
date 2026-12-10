//! Tiled interpolation Operation facade: [`Interpolate`].

use crate::kernels::{
    CubeInterpolateRoutine, CubeStagedInterpolateRoutine, InterpolateKernel, InterpolateStrategy,
    InterpolateTensors, InterpolateTileLaunch, select,
};
use cubecl::tile::Geometry;
use cubecl::tile::launch::TileLaunchReceiver;
use cubek_std::Hardware;
use cubek_std::routine::Routine;

/// Tiled interpolation Operation dispatching prepared [`InterpolateTileLaunch`] instances through
/// [`TileLaunchReceiver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Interpolate {
    strategy: InterpolateStrategy,
}

impl Interpolate {
    /// Build a tiled interpolation Operation using `strategy` without touching any device.
    pub fn new(strategy: InterpolateStrategy) -> Self {
        Self { strategy }
    }

    /// Prepare a sink-targeting interpolation launch over `tensors` on `hw` and deliver it to
    /// `receiver`.
    pub fn launch_tile<V: TileLaunchReceiver>(
        &self,
        hw: &Hardware,
        tensors: InterpolateTensors<Geometry>,
        receiver: V,
    ) -> V::Output {
        let candidates = select(
            self.strategy,
            &hw.properties.hardware,
            &tensors.problem().forward,
        );
        let mut last_decline = cubecl::tile::launch::Decline::Unserved {
            why: "no interpolate kernel candidate listed for this strategy",
        };
        for kernel in candidates {
            match kernel {
                InterpolateKernel::Cube(settings) => {
                    match CubeInterpolateRoutine::prepare(hw, tensors.problem(), &settings)
                        .and_then(|(bp, grid)| {
                            InterpolateTileLaunch::new(
                                CubeInterpolateRoutine,
                                tensors.clone(),
                                bp,
                                grid,
                            )
                        }) {
                        Ok(prepared) => return receiver.receive(Ok(prepared)),
                        Err(err) => last_decline = err,
                    }
                }
                InterpolateKernel::CubeStaged(settings) => {
                    match CubeStagedInterpolateRoutine::prepare(hw, tensors.problem(), &settings)
                        .and_then(|(bp, grid)| {
                            InterpolateTileLaunch::new(
                                CubeStagedInterpolateRoutine,
                                tensors.clone(),
                                bp,
                                grid,
                            )
                        }) {
                        Ok(prepared) => return receiver.receive(Ok(prepared)),
                        Err(err) => last_decline = err,
                    }
                }
            }
        }
        receiver.receive::<InterpolateTileLaunch<CubeInterpolateRoutine>>(Err(last_decline))
    }
}
