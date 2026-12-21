use cubecl::{
    prelude::*,
    std::tensor::{
        launch::{MemoryArg, ViewLayoutLaunchArg},
        layout::*,
    },
};
use cubek_matmul::multi_level::args::BatchedCoords;

/// Maps an output channel to its bias element.
///
/// # Assumptions
///
/// The vector size is 1 unless the stride is 1: the bias shares the output's vector, which the
/// launch narrows to 1 for a strided bias.
#[derive(CubeType)]
pub struct BiasLayout {
    shape: u32,
    stride: usize,
    #[cube(comptime)]
    vector_size: u32,
}

#[cube]
impl Layout for BiasLayout {
    type Coordinates = BatchedCoords;
    type SourceCoordinates = Coords1d;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        let (_, _, n) = pos;
        (n as usize * self.stride) / self.vector_size as usize
    }

    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        let (_, _, n) = pos;
        n < self.shape
    }

    fn shape(&self) -> Self::Coordinates {
        (1, 1, self.shape)
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        (self.to_source_pos(pos), self.is_in_bounds(pos))
    }
}

impl ViewLayoutLaunchArg for BiasLayout {
    type RuntimeArg = ();
    type CompilationArg = ();

    fn register<B: MemoryArg>(
        _: Self::RuntimeArg,
        buffer: &B,
        _: Type,
        launcher: &mut KernelLauncher,
    ) {
        <u32 as LaunchArg>::register(buffer.shape()[0] as u32, launcher);
        <usize as LaunchArg>::register(buffer.strides()[0], launcher);
    }

    fn expand(
        _: &Self::CompilationArg,
        ty: Type,
        builder: &mut KernelBuilder,
    ) -> <Self as CubeType>::ExpandType {
        BiasLayoutExpand {
            shape: <u32 as LaunchArg>::expand(&(), builder),
            stride: <usize as LaunchArg>::expand(&(), builder),
            vector_size: ty.vector_size() as u32,
        }
    }
}
