//! Tiled convolution Operation facade: [`ConvStrategy`] and [`Convolution`].

use crate::kernels::tiled::routines::{PlaneWindowConvRoutine, PlaneWindowConvSettings};
use crate::kernels::tiled::{
    ConvRoutine, ConvTensors, ConvTileLaunch, CubeStagedConvRoutine, CubeStagedConvSettings,
};
use cubecl::tile::Geometry;
use cubecl::tile::launch::{Decline, TileLaunchReceiver};
use cubek_std::Hardware;
use cubek_std::routine::Routine;

/// Strategy selecting which tiled convolution routine [`Convolution`] prepares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConvStrategy {
    /// Cube-staged tensor-core/MMA convolution at explicit settings.
    CubeStaged(CubeStagedConvSettings),
    /// Plane-window direct register convolution at explicit settings.
    PlaneWindow(PlaneWindowConvSettings),
    /// First serving cube-staged candidate on `hw`, falling back to the plane-window routine.
    Auto,
}

/// Tiled convolution Operation dispatching prepared [`ConvTileLaunch`] instances through
/// [`TileLaunchReceiver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Convolution {
    strategy: ConvStrategy,
}

impl Convolution {
    /// Build a tiled convolution Operation using `strategy`.
    pub fn new(strategy: ConvStrategy) -> Self {
        Self { strategy }
    }

    /// Prepare a sink-targeting tiled convolution launch over `tensors` on `hw` and deliver it to
    /// `receiver`.
    pub fn launch_tile<V: TileLaunchReceiver>(
        &self,
        hw: &Hardware,
        tensors: ConvTensors<Geometry>,
        receiver: V,
    ) -> V::Output {
        match &self.strategy {
            ConvStrategy::CubeStaged(settings) => {
                let prepared = prepare_cube_staged(hw, tensors, settings);
                receiver.receive(prepared)
            }
            ConvStrategy::PlaneWindow(settings) => {
                let prepared = prepare_plane_window(hw, tensors, settings);
                receiver.receive(prepared)
            }
            ConvStrategy::Auto => {
                let problem = tensors.problem();
                for settings in CubeStagedConvRoutine::settings(hw) {
                    if let Ok(flattened) = problem
                        .clone()
                        .with_flatten(CubeStagedConvRoutine::flatten(&settings))
                        && let Ok((blueprint, grid)) =
                            CubeStagedConvRoutine::prepare(hw, &flattened, &settings)
                    {
                        let prepared = ConvTileLaunch::new(
                            CubeStagedConvRoutine,
                            flattened,
                            tensors,
                            blueprint,
                            grid,
                        );
                        return receiver.receive(prepared);
                    }
                }
                let prepared = prepare_plane_window_first(hw, tensors);
                receiver.receive(prepared)
            }
        }
    }
}

fn prepare_cube_staged(
    hw: &Hardware,
    tensors: ConvTensors<Geometry>,
    settings: &CubeStagedConvSettings,
) -> Result<
    ConvTileLaunch<CubeStagedConvRoutine, cubek_microkernel::matmul::cube::CubeStagedMicrokernel>,
    Decline,
> {
    let problem = tensors
        .problem()
        .with_flatten(CubeStagedConvRoutine::flatten(settings))?;
    let (blueprint, grid) = CubeStagedConvRoutine::prepare(hw, &problem, settings)?;
    ConvTileLaunch::new(CubeStagedConvRoutine, problem, tensors, blueprint, grid)
}

fn prepare_plane_window(
    hw: &Hardware,
    tensors: ConvTensors<Geometry>,
    settings: &PlaneWindowConvSettings,
) -> Result<
    ConvTileLaunch<
        PlaneWindowConvRoutine,
        cubek_microkernel::matmul::unit::UnitRegistersMicrokernel,
    >,
    Decline,
> {
    let problem = tensors
        .problem()
        .with_flatten(PlaneWindowConvRoutine::flatten(settings))?;
    let (blueprint, grid) = PlaneWindowConvRoutine::prepare(hw, &problem, settings)?;
    ConvTileLaunch::new(PlaneWindowConvRoutine, problem, tensors, blueprint, grid)
}

fn prepare_plane_window_first(
    hw: &Hardware,
    tensors: ConvTensors<Geometry>,
) -> Result<
    ConvTileLaunch<
        PlaneWindowConvRoutine,
        cubek_microkernel::matmul::unit::UnitRegistersMicrokernel,
    >,
    Decline,
> {
    let problem = tensors.problem();
    let (blueprint, grid) = PlaneWindowConvRoutine::prepare_first_served(hw, &problem)?;
    ConvTileLaunch::new(PlaneWindowConvRoutine, problem, tensors, blueprint, grid)
}
