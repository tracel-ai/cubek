//! Heap-boxed [`TileTensor`] launch wrapper ([`BoxedTileTensor`]) keeping absent
//! [`ComptimeOption`] slots to a single pointer.

use std::sync::Arc;

use cubecl::tile::{Partitioning, Tile, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, CubeType, cube, prelude::*};

/// Heap-boxed [`TileTensor`] wrapper whose `None` in [`ComptimeOption`] occupies a single pointer
/// with zero allocation.
///
/// # Guarantees
///
/// - `ComptimeOptionArgs<&mut BoxedTileTensor>` uses pointer niche optimization so absent slots
///   occupy `size_of::<usize>()` bytes and perform no heap allocation.
#[derive(CubeType)]
pub struct BoxedTileTensor {
    /// Underlying tile tensor.
    pub inner: TileTensor<'static>,
}

impl LaunchArg for BoxedTileTensor {
    type RuntimeArg = Box<TileTensorLaunch>;
    type CompilationArg = Arc<<TileTensor<'static> as LaunchArg>::CompilationArg>;

    fn register(arg: Self::RuntimeArg, launcher: &mut KernelLauncher) -> Self::CompilationArg {
        Arc::new(TileTensor::register(*arg, launcher))
    }

    fn expand(arg: &Self::CompilationArg, builder: &mut KernelBuilder) -> Self::ExpandType {
        BoxedTileTensorExpand {
            inner: TileTensor::expand(arg, builder),
        }
    }
}

#[cube]
impl BoxedTileTensor {
    /// Serves the underlying [`TileTensor`] as a mutable [`Tile`] under `partitioning`.
    pub fn tile_mut(&mut self, partitioning: &Partitioning) -> Tile {
        self.inner.tile_mut(partitioning)
    }
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;
    use cubecl::prelude::{ComptimeOptionArgs, ComptimeOptionCompilationArg};

    use super::BoxedTileTensor;

    #[test]
    fn absent_boxed_tile_tensor_uses_single_pointer_niche() {
        assert_eq!(
            size_of::<ComptimeOptionArgs<&mut BoxedTileTensor>>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<ComptimeOptionCompilationArg<&mut BoxedTileTensor>>(),
            size_of::<usize>()
        );
    }
}
