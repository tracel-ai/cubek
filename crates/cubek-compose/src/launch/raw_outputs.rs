//! Optional writable raw tensor and atomic output bundle ([`RawOutputs`]) passed into composition
//! kernels by `&mut` so CubeCL registers every present buffer as written while absent slots compile
//! away completely.

use std::sync::Arc;

use cubecl::frontend::OwnedTensor;
use cubecl::tile::launch::{Output, OutputArgs};
use cubecl::{self as cubecl, CubeType, cube, prelude::*};

use crate::launch::raw_tensor::{RawTensor, RawTensorLaunch};

/// Optional writable raw tensors, typed raw buffers, and atomic outputs for composition kernels.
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
    /// Auxiliary atomic `u32` output (for example, fused region `amax` reduction).
    pub atomic_u32: ComptimeOption<&'static [Atomic<u32>]>,
    /// First writable flat `u32` buffer (for example, packed NVFP4 value words).
    pub buf_u32_0: ComptimeOption<Box<[u32]>>,
    /// Second writable flat `u32` buffer (for example, packed NVFP4 block-scale words).
    pub buf_u32_1: ComptimeOption<Box<[u32]>>,
    /// Writable flat `f32` buffer (for example, NVFP4 per-tensor global scale).
    pub buf_f32_0: ComptimeOption<Box<[f32]>>,
}

#[cube]
impl RawOutputs {
    /// Borrows writable raw tensor slot 0.
    ///
    /// # Assumptions
    ///
    /// - `raw0` is present at launch time.
    pub(crate) fn raw0_ref(&self) -> &RawTensor {
        self.raw0.as_ref().unwrap()
    }

    /// Borrows writable raw tensor slot 1.
    ///
    /// # Assumptions
    ///
    /// - `raw1` is present at launch time.
    pub(crate) fn raw1_ref(&self) -> &RawTensor {
        self.raw1.as_ref().unwrap()
    }

    /// Borrows writable raw tensor slot 3.
    ///
    /// # Assumptions
    ///
    /// - `raw3` is present at launch time.
    pub(crate) fn raw3_ref(&self) -> &RawTensor {
        self.raw3.as_ref().unwrap()
    }

    /// Reinterprets writable raw tensor slot 0 as an [`OwnedTensor`] of `C`.
    ///
    /// # Assumptions
    ///
    /// - `raw0` is present and matches `C`.
    pub(crate) fn raw0_owned<C: CubePrimitive>(&mut self) -> OwnedTensor<C> {
        raw_owned::<C>(&mut self.raw0)
    }

    /// Reinterprets writable raw tensor slot 1 as an [`OwnedTensor`] of `C`.
    ///
    /// # Assumptions
    ///
    /// - `raw1` is present and matches `C`.
    pub(crate) fn raw1_owned<C: CubePrimitive>(&mut self) -> OwnedTensor<C> {
        raw_owned::<C>(&mut self.raw1)
    }

    /// Reinterprets writable raw tensor slot 2 as an [`OwnedTensor`] of `C`.
    ///
    /// # Assumptions
    ///
    /// - `raw2` is present and matches `C`.
    pub(crate) fn raw2_owned<C: CubePrimitive>(&mut self) -> OwnedTensor<C> {
        raw_owned::<C>(&mut self.raw2)
    }

    /// Reinterprets writable raw tensor slot 3 as an [`OwnedTensor`] of `C`.
    ///
    /// # Assumptions
    ///
    /// - `raw3` is present and matches `C`.
    pub(crate) fn raw3_owned<C: CubePrimitive>(&mut self) -> OwnedTensor<C> {
        raw_owned::<C>(&mut self.raw3)
    }
}

/// Reinterprets a present optional writable [`RawTensor`] slot as an [`OwnedTensor`] of `C`.
///
/// # Assumptions
///
/// - `slot` is `Some` and its registered element type and vector width match `C`.
#[cube]
pub fn raw_owned<C: CubePrimitive>(slot: &mut ComptimeOption<RawTensor>) -> OwnedTensor<C> {
    slot.as_mut().unwrap().as_owned::<C>()
}

/// Reinterprets `raw_outputs.raw0` as an [`OwnedTensor`] of `C`.
///
/// # Assumptions
///
/// - `raw_outputs` and its `raw0` slot are `Some` and match `C`.
#[cube]
pub fn raw0_owned<C: CubePrimitive>(
    raw_outputs: &mut ComptimeOption<RawOutputs>,
) -> OwnedTensor<C> {
    raw_outputs.as_mut().unwrap().raw0_owned::<C>()
}

/// Extracts `raw_outputs.atomic_u32` when `present` is true, or returns `ComptimeOption::None`.
///
/// # Assumptions
///
/// - When `present` is true, `raw_outputs` and its `atomic_u32` slot are `Some`.
///
/// # Panics
///
/// Panics at kernel expansion when `present` is true and either `raw_outputs` or
/// `raw_outputs.atomic_u32` is `None`, violating `# Assumptions`.
#[cube]
pub fn optional_atomic_u32(
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    #[comptime] present: bool,
) -> ComptimeOption<&'static [Atomic<u32>]> {
    if present {
        ComptimeOption::new_Some(raw_outputs.as_mut().unwrap().atomic_u32.unwrap())
    } else {
        ComptimeOption::new_None()
    }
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
    atomic_u32: ComptimeOptionArgs<&'static [Atomic<u32>]>,
    buf_u32_0: ComptimeOptionArgs<Box<[u32]>>,
    buf_u32_1: ComptimeOptionArgs<Box<[u32]>>,
    buf_f32_0: ComptimeOptionArgs<Box<[f32]>>,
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
            atomic_u32: ComptimeOptionArgs::None,
            buf_u32_0: ComptimeOptionArgs::None,
            buf_u32_1: ComptimeOptionArgs::None,
            buf_f32_0: ComptimeOptionArgs::None,
        }
    }

    fn has_raw_slots_with_raw3(&self, needs_raw3: bool) -> bool {
        has_arg(&self.raw0)
            && has_arg(&self.raw1)
            && has_arg(&self.raw2)
            && (!needs_raw3 || has_arg(&self.raw3))
    }

    fn has_atomics_with_second(&self, needs_second: bool) -> bool {
        has_arg(&self.atomic0) && (!needs_second || has_arg(&self.atomic1))
    }

    fn has_atomic_u32(&self) -> bool {
        has_arg(&self.atomic_u32)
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

    /// Builds a bundle containing split online-softmax partial slots (`slot_out`, `slot_max`,
    /// `slot_sum`) in `raw0..raw2`, plus optional final `out` (`raw3`) and `logsumexp` (`raw4`).
    pub fn partial_slots(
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

    /// Builds a bundle containing one atomic `u32` output slice in `atomic_u32`.
    pub fn atomic_u32(atomic_u32: BufferArg) -> Self {
        Self {
            inner: Box::new(RawOutputsInnerLaunch {
                atomic_u32: ComptimeOptionArgs::Some(atomic_u32),
                ..RawOutputsInnerLaunch::empty()
            }),
        }
    }

    /// Builds a bundle containing packed NVFP4 value words (`buf_u32_0`), block-scale words
    /// (`buf_u32_1`), and per-tensor scale (`buf_f32_0`).
    pub fn nvfp4_buffers(
        out_words: BufferArg,
        out_scales: BufferArg,
        out_global_scale: BufferArg,
    ) -> Self {
        Self {
            inner: Box::new(RawOutputsInnerLaunch {
                buf_u32_0: ComptimeOptionArgs::Some(out_words),
                buf_u32_1: ComptimeOptionArgs::Some(out_scales),
                buf_f32_0: ComptimeOptionArgs::Some(out_global_scale),
                ..RawOutputsInnerLaunch::empty()
            }),
        }
    }

    /// Returns the widest [`AddressType`] required by any writable raw tensor in this bundle.
    pub fn required_address_type(&self) -> AddressType {
        RawTensorLaunch::max_address_type(&[
            &self.inner.raw0,
            &self.inner.raw1,
            &self.inner.raw2,
            &self.inner.raw3,
            &self.inner.raw4,
        ])
    }
}

impl RawOutputsLaunch {
    pub(crate) fn has_raw_slots_with_raw3(&self, needs_raw3: bool) -> bool {
        self.inner.has_raw_slots_with_raw3(needs_raw3)
    }

    pub(crate) fn has_atomics_with_second(&self, needs_second: bool) -> bool {
        self.inner.has_atomics_with_second(needs_second)
    }

    pub(crate) fn has_atomic_u32(&self) -> bool {
        self.inner.has_atomic_u32()
    }
}

fn has_arg<C: LaunchArg>(arg: &ComptimeOptionArgs<C>) -> bool {
    crate::launch::operands::KernelOperandsLaunch::option_ref(arg).is_some()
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
    /// Compilation key for atomic `u32` output slot.
    pub atomic_u32: ComptimeOptionCompilationArg<&'static [Atomic<u32>]>,
    /// Compilation key for flat `u32` buffer slot 0.
    pub buf_u32_0: ComptimeOptionCompilationArg<Box<[u32]>>,
    /// Compilation key for flat `u32` buffer slot 1.
    pub buf_u32_1: ComptimeOptionCompilationArg<Box<[u32]>>,
    /// Compilation key for flat `f32` buffer slot 0.
    pub buf_f32_0: ComptimeOptionCompilationArg<Box<[f32]>>,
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
            atomic_u32: ComptimeOption::<&'static [Atomic<u32>]>::register(
                inner.atomic_u32,
                launcher,
            ),
            buf_u32_0: ComptimeOption::<Box<[u32]>>::register(inner.buf_u32_0, launcher),
            buf_u32_1: ComptimeOption::<Box<[u32]>>::register(inner.buf_u32_1, launcher),
            buf_f32_0: ComptimeOption::<Box<[f32]>>::register(inner.buf_f32_0, launcher),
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
            atomic_u32: ComptimeOption::<&'static [Atomic<u32>]>::expand(&arg.atomic_u32, builder),
            buf_u32_0: ComptimeOption::<Box<[u32]>>::expand(&arg.buf_u32_0, builder),
            buf_u32_1: ComptimeOption::<Box<[u32]>>::expand(&arg.buf_u32_1, builder),
            buf_f32_0: ComptimeOption::<Box<[f32]>>::expand(&arg.buf_f32_0, builder),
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
