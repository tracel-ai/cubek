//! Heap-boxed extended input operand bundle ([`ExtraOperands`]) keeping absent
//! [`ComptimeOption`] slots to a single pointer.

use std::sync::Arc;

use cubecl::prelude::*;
use cubecl::std::FastDivmod;
use cubecl::tile::{TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, CubeType};
use cubek_microkernel::row_store::BoundScalar;

use crate::launch::raw_tensor::RawTensor;

/// Launch-time payload for [`ExtraOperands`] (inputs 2..5, read-only raw tensors, optional NVFP4
/// calibration bound, and runtime `u32` and `f32` scalars).
pub struct ExtraOperandsInnerLaunch {
    /// Input operand slot 2.
    pub in2: ComptimeOptionArgs<TileTensor<'static>>,
    /// Input operand slot 3.
    pub in3: ComptimeOptionArgs<TileTensor<'static>>,
    /// Input operand slot 4.
    pub in4: ComptimeOptionArgs<TileTensor<'static>>,
    /// Input operand slot 5.
    pub in5: ComptimeOptionArgs<TileTensor<'static>>,
    /// Read-only raw tensor slot 0 (for example, attention sequence lengths or block indices).
    pub raw_in0: ComptimeOptionArgs<RawTensor>,
    /// Read-only raw tensor slot 1 (for example, packed query ends or cache page table).
    pub raw_in1: ComptimeOptionArgs<RawTensor>,
    /// Read-only raw tensor slot 2 (for example, coarser quantization scales).
    pub raw_in2: ComptimeOptionArgs<RawTensor>,
    /// Optional 1-element calibration bound driving fused NVFP4 per-tensor scaling.
    pub bound: ComptimeOptionArgs<BoundScalar>,
    /// Optional precomputed fast division/modulo divisor (`u32`).
    pub divmod0: ComptimeOptionArgs<FastDivmod<u32>>,
    /// Optional runtime `u32` scalar leaves.
    pub u32_scalars: SequenceArg<u32>,
    /// Optional runtime `f32` scalar leaves.
    pub f32_scalars: SequenceArg<f32>,
}

impl ExtraOperandsInnerLaunch {
    /// Builds an empty extended operand bundle with every slot absent.
    pub fn empty() -> Self {
        Self {
            in2: ComptimeOptionArgs::None,
            in3: ComptimeOptionArgs::None,
            in4: ComptimeOptionArgs::None,
            in5: ComptimeOptionArgs::None,
            raw_in0: ComptimeOptionArgs::None,
            raw_in1: ComptimeOptionArgs::None,
            raw_in2: ComptimeOptionArgs::None,
            bound: ComptimeOptionArgs::None,
            divmod0: ComptimeOptionArgs::None,
            u32_scalars: SequenceArg::new(),
            f32_scalars: SequenceArg::new(),
        }
    }

    /// Builds an extended operand bundle holding only optional `in2` and `in3` tile tensors.
    pub fn two_extra_inputs(in2: Option<TileTensorLaunch>, in3: Option<TileTensorLaunch>) -> Self {
        Self {
            in2: ComptimeOptionArgs::from(in2),
            in3: ComptimeOptionArgs::from(in3),
            ..Self::empty()
        }
    }

    /// Returns the widest [`AddressType`] required by any raw tensor carried in this bundle.
    pub fn required_address_type(&self) -> AddressType {
        [&self.raw_in0, &self.raw_in1, &self.raw_in2]
            .into_iter()
            .fold(AddressType::U32, |acc, slot| match slot {
                ComptimeOptionArgs::Some(raw) => acc.max(raw.required_address_type()),
                ComptimeOptionArgs::None => acc,
            })
    }
}

/// Compilation-time key for [`ExtraOperands`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ExtraOperandsInnerCompilationArg {
    /// Compilation key for `in2`.
    pub in2: ComptimeOptionCompilationArg<TileTensor<'static>>,
    /// Compilation key for `in3`.
    pub in3: ComptimeOptionCompilationArg<TileTensor<'static>>,
    /// Compilation key for `in4`.
    pub in4: ComptimeOptionCompilationArg<TileTensor<'static>>,
    /// Compilation key for `in5`.
    pub in5: ComptimeOptionCompilationArg<TileTensor<'static>>,
    /// Compilation key for `raw_in0`.
    pub raw_in0: ComptimeOptionCompilationArg<RawTensor>,
    /// Compilation key for `raw_in1`.
    pub raw_in1: ComptimeOptionCompilationArg<RawTensor>,
    /// Compilation key for `raw_in2`.
    pub raw_in2: ComptimeOptionCompilationArg<RawTensor>,
    /// Compilation key for `bound`.
    pub bound: ComptimeOptionCompilationArg<BoundScalar>,
    /// Compilation key for `divmod0`.
    pub divmod0: ComptimeOptionCompilationArg<FastDivmod<u32>>,
    /// Compilation key for `u32_scalars`.
    pub u32_scalars: SequenceCompilationArg<u32>,
    /// Compilation key for `f32_scalars`.
    pub f32_scalars: SequenceCompilationArg<f32>,
}

/// Heap-boxed extended operand bundle holding inputs 2..5, read-only raw tensors, optional NVFP4
/// calibration bound, and runtime `u32` / `f32` scalars so simple launches keep
/// [`ComptimeOption<ExtraOperands>`] to a single pointer.
#[derive(CubeType)]
pub struct ExtraOperands {
    /// Input operand slot 2.
    pub in2: ComptimeOption<TileTensor<'static>>,
    /// Input operand slot 3.
    pub in3: ComptimeOption<TileTensor<'static>>,
    /// Input operand slot 4.
    pub in4: ComptimeOption<TileTensor<'static>>,
    /// Input operand slot 5.
    pub in5: ComptimeOption<TileTensor<'static>>,
    /// Read-only raw tensor slot 0.
    pub raw_in0: ComptimeOption<RawTensor>,
    /// Read-only raw tensor slot 1.
    pub raw_in1: ComptimeOption<RawTensor>,
    /// Read-only raw tensor slot 2.
    pub raw_in2: ComptimeOption<RawTensor>,
    /// Optional 1-element calibration bound driving fused NVFP4 per-tensor scaling.
    pub bound: ComptimeOption<BoundScalar>,
    /// Optional precomputed fast division/modulo divisor (`u32`).
    pub divmod0: ComptimeOption<FastDivmod<u32>>,
    /// Optional runtime `u32` scalar leaves.
    pub u32_scalars: Sequence<u32>,
    /// Optional runtime `f32` scalar leaves.
    pub f32_scalars: Sequence<f32>,
}

impl LaunchArg for ExtraOperands {
    type RuntimeArg = Box<ExtraOperandsInnerLaunch>;
    type CompilationArg = Arc<ExtraOperandsInnerCompilationArg>;

    fn register(arg: Self::RuntimeArg, launcher: &mut KernelLauncher) -> Self::CompilationArg {
        let inner = *arg;
        Arc::new(ExtraOperandsInnerCompilationArg {
            in2: ComptimeOption::<TileTensor<'static>>::register(inner.in2, launcher),
            in3: ComptimeOption::<TileTensor<'static>>::register(inner.in3, launcher),
            in4: ComptimeOption::<TileTensor<'static>>::register(inner.in4, launcher),
            in5: ComptimeOption::<TileTensor<'static>>::register(inner.in5, launcher),
            raw_in0: ComptimeOption::<RawTensor>::register(inner.raw_in0, launcher),
            raw_in1: ComptimeOption::<RawTensor>::register(inner.raw_in1, launcher),
            raw_in2: ComptimeOption::<RawTensor>::register(inner.raw_in2, launcher),
            bound: ComptimeOption::<BoundScalar>::register(inner.bound, launcher),
            divmod0: ComptimeOption::<FastDivmod<u32>>::register(inner.divmod0, launcher),
            u32_scalars: Sequence::<u32>::register(inner.u32_scalars, launcher),
            f32_scalars: Sequence::<f32>::register(inner.f32_scalars, launcher),
        })
    }

    fn expand(arg: &Self::CompilationArg, builder: &mut KernelBuilder) -> Self::ExpandType {
        ExtraOperandsExpand {
            in2: ComptimeOption::<TileTensor<'static>>::expand(&arg.in2, builder),
            in3: ComptimeOption::<TileTensor<'static>>::expand(&arg.in3, builder),
            in4: ComptimeOption::<TileTensor<'static>>::expand(&arg.in4, builder),
            in5: ComptimeOption::<TileTensor<'static>>::expand(&arg.in5, builder),
            raw_in0: ComptimeOption::<RawTensor>::expand(&arg.raw_in0, builder),
            raw_in1: ComptimeOption::<RawTensor>::expand(&arg.raw_in1, builder),
            raw_in2: ComptimeOption::<RawTensor>::expand(&arg.raw_in2, builder),
            bound: ComptimeOption::<BoundScalar>::expand(&arg.bound, builder),
            divmod0: ComptimeOption::<FastDivmod<u32>>::expand(&arg.divmod0, builder),
            u32_scalars: Sequence::<u32>::expand(&arg.u32_scalars, builder),
            f32_scalars: Sequence::<f32>::expand(&arg.f32_scalars, builder),
        }
    }
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;
    use cubecl::prelude::{ComptimeOptionArgs, ComptimeOptionCompilationArg};

    use super::ExtraOperands;

    #[test]
    fn absent_extra_operands_uses_single_pointer_niche() {
        assert_eq!(
            size_of::<ComptimeOptionArgs<ExtraOperands>>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<ComptimeOptionCompilationArg<ExtraOperands>>(),
            size_of::<usize>()
        );
    }
}
