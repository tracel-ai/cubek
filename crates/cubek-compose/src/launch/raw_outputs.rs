//! Optional writable raw tensor and atomic output bundle ([`RawOutputs`]) passed into composition
//! kernels by `&mut` so CubeCL registers every present buffer as written while absent slots compile
//! away completely.

use std::sync::Arc;

use cubecl::tile::launch::{Output, OutputArgs};
use cubecl::{self as cubecl, CubeType, prelude::*};

use crate::launch::raw_tensor::{RawTensor, RawTensorLaunch};

/// Optional writable raw tensors and atomic `f32` outputs for composition kernels.
///
/// Heap-boxed at launch so absent [`ComptimeOption<RawOutputs>`] slots occupy a single pointer
/// with zero allocation.
#[derive(CubeType)]
pub struct RawOutputs {
    /// Writable raw tensor slot 0 (e.g. `slot_out`, `block_pages`, `dst`, or merged `out`).
    pub raw0: ComptimeOption<RawTensor>,
    /// Writable raw tensor slot 1 (e.g. `slot_max` or merged `logsumexp`).
    pub raw1: ComptimeOption<RawTensor>,
    /// Writable raw tensor slot 2 (e.g. `slot_sum`).
    pub raw2: ComptimeOption<RawTensor>,
    /// Writable raw tensor slot 3 (e.g. `out` for last-arrival shuffle attention).
    pub raw3: ComptimeOption<RawTensor>,
    /// Writable raw tensor slot 4 (e.g. `logsumexp` for last-arrival shuffle attention).
    pub raw4: ComptimeOption<RawTensor>,
    /// First auxiliary atomic `f32` accumulation output.
    pub atomic0: ComptimeOption<Output<'static, f32>>,
    /// Second auxiliary atomic `f32` accumulation output.
    pub atomic1: ComptimeOption<Output<'static, f32>>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "kernel argument slots are expanded at compile time; absent slots emit no payload"
)]
struct RawOutputsInnerLaunch {
    raw0: ComptimeOptionArgs<RawTensor>,
    raw1: ComptimeOptionArgs<RawTensor>,
    raw2: ComptimeOptionArgs<RawTensor>,
    raw3: ComptimeOptionArgs<RawTensor>,
    raw4: ComptimeOptionArgs<RawTensor>,
    atomic0: ComptimeOptionArgs<Output<'static, f32>>,
    atomic1: ComptimeOptionArgs<Output<'static, f32>>,
}

impl RawOutputsInnerLaunch {
    fn empty() -> Self {
        Self {
            raw0: ComptimeOptionArgs::None,
            raw1: ComptimeOptionArgs::None,
            raw2: ComptimeOptionArgs::None,
            raw3: ComptimeOptionArgs::None,
            raw4: ComptimeOptionArgs::None,
            atomic0: ComptimeOptionArgs::None,
            atomic1: ComptimeOptionArgs::None,
        }
    }
}

/// Heap-boxed runtime launch payload for [`RawOutputs`].
///
/// # Guarantees
///
/// - `ComptimeOptionArgs<RawOutputs>` uses pointer niche optimization so absent slots occupy
///   `size_of::<usize>()` bytes and allocate nothing.
pub struct RawOutputsLaunch {
    inner: Box<RawOutputsInnerLaunch>,
}

impl RawOutputsLaunch {
    /// Builds an empty writable bundle with every slot absent.
    pub fn empty() -> Self {
        Self {
            inner: Box::new(RawOutputsInnerLaunch::empty()),
        }
    }

    /// Builds a bundle containing a single writable raw tensor in `raw0`.
    pub fn one_raw(raw0: RawTensorLaunch) -> Self {
        Self::three_raw(raw0, None, None)
    }

    /// Builds a bundle containing up to three writable raw tensors (`raw0..raw2`).
    pub fn three_raw(
        raw0: RawTensorLaunch,
        raw1: Option<RawTensorLaunch>,
        raw2: Option<RawTensorLaunch>,
    ) -> Self {
        Self {
            inner: Box::new(RawOutputsInnerLaunch {
                raw0: ComptimeOptionArgs::Some(raw0),
                raw1: raw1.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
                raw2: raw2.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
                ..RawOutputsInnerLaunch::empty()
            }),
        }
    }

    /// Builds a bundle containing partial attention slots (`slot_out`, `slot_max`, `slot_sum`)
    /// in `raw0..raw3`, plus optional final `out` (`raw3`) and `logsumexp` (`raw4`).
    pub fn attention_slots(
        slot_out: RawTensorLaunch,
        slot_max: RawTensorLaunch,
        slot_sum: RawTensorLaunch,
        out: Option<RawTensorLaunch>,
        logsumexp: Option<RawTensorLaunch>,
    ) -> Self {
        Self {
            inner: Box::new(RawOutputsInnerLaunch {
                raw0: ComptimeOptionArgs::Some(slot_out),
                raw1: ComptimeOptionArgs::Some(slot_max),
                raw2: ComptimeOptionArgs::Some(slot_sum),
                raw3: out.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
                raw4: logsumexp.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
                ..RawOutputsInnerLaunch::empty()
            }),
        }
    }

    /// Builds a bundle containing one atomic `f32` output in `atomic0`.
    pub fn one_atomic(atomic0: OutputArgs<'static, f32>) -> Self {
        Self {
            inner: Box::new(RawOutputsInnerLaunch {
                atomic0: ComptimeOptionArgs::Some(atomic0),
                ..RawOutputsInnerLaunch::empty()
            }),
        }
    }

    /// Builds a bundle containing two atomic `f32` outputs in `atomic0` and `atomic1`.
    pub fn two_atomics(
        atomic0: OutputArgs<'static, f32>,
        atomic1: OutputArgs<'static, f32>,
    ) -> Self {
        Self {
            inner: Box::new(RawOutputsInnerLaunch {
                atomic0: ComptimeOptionArgs::Some(atomic0),
                atomic1: ComptimeOptionArgs::Some(atomic1),
                ..RawOutputsInnerLaunch::empty()
            }),
        }
    }

    /// Returns the widest [`AddressType`] required by any writable raw tensor in this bundle.
    pub fn required_address_type(&self) -> AddressType {
        [
            &self.inner.raw0,
            &self.inner.raw1,
            &self.inner.raw2,
            &self.inner.raw3,
            &self.inner.raw4,
        ]
        .into_iter()
        .fold(AddressType::U32, |acc, slot| match slot {
            ComptimeOptionArgs::Some(raw) => acc.max(raw.required_address_type()),
            ComptimeOptionArgs::None => acc,
        })
    }
}

/// Compile-time specialization key for [`RawOutputs`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RawOutputsInnerCompilationArg {
    /// Compilation key for writable raw tensor slot 0.
    pub raw0: ComptimeOptionCompilationArg<RawTensor>,
    /// Compilation key for writable raw tensor slot 1.
    pub raw1: ComptimeOptionCompilationArg<RawTensor>,
    /// Compilation key for writable raw tensor slot 2.
    pub raw2: ComptimeOptionCompilationArg<RawTensor>,
    /// Compilation key for writable raw tensor slot 3.
    pub raw3: ComptimeOptionCompilationArg<RawTensor>,
    /// Compilation key for writable raw tensor slot 4.
    pub raw4: ComptimeOptionCompilationArg<RawTensor>,
    /// Compilation key for atomic output slot 0.
    pub atomic0: ComptimeOptionCompilationArg<Output<'static, f32>>,
    /// Compilation key for atomic output slot 1.
    pub atomic1: ComptimeOptionCompilationArg<Output<'static, f32>>,
}

impl LaunchArg for RawOutputs {
    type RuntimeArg = RawOutputsLaunch;
    type CompilationArg = Arc<RawOutputsInnerCompilationArg>;

    fn register(arg: Self::RuntimeArg, launcher: &mut KernelLauncher) -> Self::CompilationArg {
        let inner = *arg.inner;
        Arc::new(RawOutputsInnerCompilationArg {
            raw0: ComptimeOption::<RawTensor>::register(inner.raw0, launcher),
            raw1: ComptimeOption::<RawTensor>::register(inner.raw1, launcher),
            raw2: ComptimeOption::<RawTensor>::register(inner.raw2, launcher),
            raw3: ComptimeOption::<RawTensor>::register(inner.raw3, launcher),
            raw4: ComptimeOption::<RawTensor>::register(inner.raw4, launcher),
            atomic0: ComptimeOption::<Output<'static, f32>>::register(inner.atomic0, launcher),
            atomic1: ComptimeOption::<Output<'static, f32>>::register(inner.atomic1, launcher),
        })
    }

    fn expand(arg: &Self::CompilationArg, builder: &mut KernelBuilder) -> Self::ExpandType {
        RawOutputsExpand {
            raw0: ComptimeOption::<RawTensor>::expand(&arg.raw0, builder),
            raw1: ComptimeOption::<RawTensor>::expand(&arg.raw1, builder),
            raw2: ComptimeOption::<RawTensor>::expand(&arg.raw2, builder),
            raw3: ComptimeOption::<RawTensor>::expand(&arg.raw3, builder),
            raw4: ComptimeOption::<RawTensor>::expand(&arg.raw4, builder),
            atomic0: ComptimeOption::<Output<'static, f32>>::expand(&arg.atomic0, builder),
            atomic1: ComptimeOption::<Output<'static, f32>>::expand(&arg.atomic1, builder),
        }
    }
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;
    use cubecl::prelude::{ComptimeOptionArgs, ComptimeOptionCompilationArg};

    use super::{RawOutputs, RawOutputsLaunch};

    #[test]
    fn raw_outputs_option_uses_single_pointer_niche() {
        assert_eq!(size_of::<RawOutputsLaunch>(), size_of::<usize>());
        assert_eq!(
            size_of::<ComptimeOptionArgs<RawOutputs>>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<ComptimeOptionCompilationArg<RawOutputs>>(),
            size_of::<usize>()
        );
    }
}
