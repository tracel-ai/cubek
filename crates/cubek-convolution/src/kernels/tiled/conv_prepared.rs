use crate::kernels::tiled::{CubeStagedConvBlueprint, PlaneWindowConvBlueprint};
use cubecl::CubeDim;

/// What a [`ConvCandidate`](crate::kernels::tiled::ConvCandidate) compiles for a key and the cube
/// it launches.
///
/// # Guarantees
///
/// Two of one key are equal exactly where they compile one kernel and launch it in one cube.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvPrepared {
    compiled: ConvCompiled,
    cube_dim: CubeDim,
}

#[derive(Debug, Clone, PartialEq)]
enum ConvCompiled {
    CubeStaged(Box<CubeStagedConvBlueprint>),
    PlaneWindow(Box<PlaneWindowConvBlueprint>),
}

impl ConvPrepared {
    pub(crate) fn cube_staged(blueprint: CubeStagedConvBlueprint, cube_dim: CubeDim) -> Self {
        Self {
            compiled: ConvCompiled::CubeStaged(Box::new(blueprint)),
            cube_dim,
        }
    }

    pub(crate) fn plane_window(blueprint: PlaneWindowConvBlueprint, cube_dim: CubeDim) -> Self {
        Self {
            compiled: ConvCompiled::PlaneWindow(Box::new(blueprint)),
            cube_dim,
        }
    }
}
