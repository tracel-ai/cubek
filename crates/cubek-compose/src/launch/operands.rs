//! Fixed-slot runtime operand bundle ([`KernelOperands`]) for composition kernels.

use std::sync::Arc;

use cubecl::prelude::*;
use cubecl::tile::{Partitioning, Tile, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, CubeLaunch, CubeType, cube};

use crate::launch::raw_tensor::{RawTensor, RawTensorLaunch};

/// Runtime argument type produced by [`cubecl::tile::Launcher::partitioning_arg`].
pub type PartitioningArg = <Partitioning as LaunchArg>::RuntimeArg;

/// Extended operand bundle for multi-input, raw-tensor, and `u32`-scalar composition launches.
///
/// Heap-boxed at launch so absent [`ComptimeOption<ExtraOperands>`] slots occupy a single pointer
/// with zero allocation on single- and dual-input kernels.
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
    /// Optional read-only raw tensor slot 0 (such as sequence lengths, listed blocks, or strided query).
    pub raw_in0: ComptimeOption<RawTensor>,
    /// Optional read-only raw tensor slot 1 (such as cumulative query ends or cache page table).
    pub raw_in1: ComptimeOption<RawTensor>,
    /// Runtime `u32` scalar leaves (such as dynamic lengths or runtime `k`).
    pub u32_scalars: Sequence<u32>,
}

/// Runtime payload for [`ExtraOperands`], heap-allocated inside [`Box`] only when present.
#[allow(
    clippy::large_enum_variant,
    reason = "extended operand slots are expanded at compile time; absent slots emit no payload"
)]
pub struct ExtraOperandsInnerLaunch {
    /// Input operand slot 2.
    pub in2: ComptimeOptionArgs<TileTensor<'static>>,
    /// Input operand slot 3.
    pub in3: ComptimeOptionArgs<TileTensor<'static>>,
    /// Input operand slot 4.
    pub in4: ComptimeOptionArgs<TileTensor<'static>>,
    /// Input operand slot 5.
    pub in5: ComptimeOptionArgs<TileTensor<'static>>,
    /// Optional read-only raw tensor slot 0.
    pub raw_in0: ComptimeOptionArgs<RawTensor>,
    /// Optional read-only raw tensor slot 1.
    pub raw_in1: ComptimeOptionArgs<RawTensor>,
    /// Runtime `u32` scalar leaves.
    pub u32_scalars: SequenceArg<u32>,
}

impl ExtraOperandsInnerLaunch {
    /// Builds an empty extended operand payload with all slots absent and no scalars.
    pub fn empty() -> Self {
        Self {
            in2: ComptimeOptionArgs::None,
            in3: ComptimeOptionArgs::None,
            in4: ComptimeOptionArgs::None,
            in5: ComptimeOptionArgs::None,
            raw_in0: ComptimeOptionArgs::None,
            raw_in1: ComptimeOptionArgs::None,
            u32_scalars: SequenceArg::new(),
        }
    }
}

/// Compile-time specialization key for [`ExtraOperands`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ExtraOperandsInnerCompilationArg {
    /// Compilation key for input operand slot 2.
    pub in2: ComptimeOptionCompilationArg<TileTensor<'static>>,
    /// Compilation key for input operand slot 3.
    pub in3: ComptimeOptionCompilationArg<TileTensor<'static>>,
    /// Compilation key for input operand slot 4.
    pub in4: ComptimeOptionCompilationArg<TileTensor<'static>>,
    /// Compilation key for input operand slot 5.
    pub in5: ComptimeOptionCompilationArg<TileTensor<'static>>,
    /// Compilation key for raw input slot 0.
    pub raw_in0: ComptimeOptionCompilationArg<RawTensor>,
    /// Compilation key for raw input slot 1.
    pub raw_in1: ComptimeOptionCompilationArg<RawTensor>,
    /// Compilation key for runtime `u32` scalar leaves.
    pub u32_scalars: SequenceCompilationArg<u32>,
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
            u32_scalars: Sequence::<u32>::register(inner.u32_scalars, launcher),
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
            u32_scalars: Sequence::<u32>::expand(&arg.u32_scalars, builder),
        }
    }
}

/// Fixed-slot runtime operand bundle passed into composition kernels.
///
/// Present slots hold up to two primary [`TileTensor`]s, an optional runtime `f32` scalar leaf,
/// and an optional heap-boxed [`ExtraOperands`] extension; absent slots compile away via
/// [`ComptimeOption`].
#[derive(CubeType, CubeLaunch)]
#[allow(
    clippy::large_enum_variant,
    reason = "kernel argument slots are expanded at compile time; absent slots emit no payload"
)]
pub struct KernelOperands {
    /// Input operand slot 0.
    pub in0: ComptimeOption<TileTensor<'static>>,
    /// Input operand slot 1.
    pub in1: ComptimeOption<TileTensor<'static>>,
    /// Optional runtime `f32` scalar leaf (such as normalization epsilon or attention scale).
    pub f32_scalar: ComptimeOption<f32>,
    /// Optional extended operand bundle (`in2..in5`, `raw_in0..raw_in1`, `u32_scalars`).
    pub extra: ComptimeOption<ExtraOperands>,
}

impl KernelOperandsLaunch {
    /// Builds launch operands with every slot absent.
    pub fn empty() -> Self {
        Self::new(
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
        )
    }

    /// Builds launch operands carrying two runtime `u32` scalar leaves (`u32_scalars[0..2]`).
    pub fn two_u32_scalars(first: u32, second: u32) -> Self {
        let mut u32_scalars = SequenceArg::new();
        u32_scalars.push(first);
        u32_scalars.push(second);
        Self {
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                u32_scalars,
                ..ExtraOperandsInnerLaunch::empty()
            })),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying a single input tensor (`in0`), with all other slots absent.
    pub fn one_input(input: TileTensorLaunch) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(input),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying only two input tensors (`in0` and `in1`), with all other
    /// slots absent.
    pub fn two_inputs(lhs: TileTensorLaunch, rhs: TileTensorLaunch) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(lhs),
            in1: ComptimeOptionArgs::Some(rhs),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying two input tensors (`in0` and `in1`) and one runtime `f32`
    /// scalar leaf (`f32_scalar`).
    pub fn two_inputs_with_f32_scalar(
        in0: TileTensorLaunch,
        in1: TileTensorLaunch,
        scalar: f32,
    ) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(in0),
            in1: ComptimeOptionArgs::Some(in1),
            f32_scalar: ComptimeOptionArgs::Some(scalar),
            extra: ComptimeOptionArgs::None,
        }
    }

    /// Builds launch operands carrying six input tensors (`in0..in5`), two `u32` scalars, and one
    /// `f32` scalar (for attention backward passes).
    #[allow(
        clippy::too_many_arguments,
        reason = "packs six tile-tensor inputs and three runtime scalars directly into KernelOperands"
    )]
    pub fn six_inputs_with_scalars(
        inputs: [TileTensorLaunch; 6],
        u32_0: u32,
        u32_1: u32,
        f32_0: f32,
    ) -> Self {
        let [in0, in1, in2, in3, in4, in5] = inputs;
        let mut u32_scalars = SequenceArg::new();
        u32_scalars.push(u32_0);
        u32_scalars.push(u32_1);
        Self {
            in0: ComptimeOptionArgs::Some(in0),
            in1: ComptimeOptionArgs::Some(in1),
            f32_scalar: ComptimeOptionArgs::Some(f32_0),
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                in2: ComptimeOptionArgs::Some(in2),
                in3: ComptimeOptionArgs::Some(in3),
                in4: ComptimeOptionArgs::Some(in4),
                in5: ComptimeOptionArgs::Some(in5),
                u32_scalars,
                ..ExtraOperandsInnerLaunch::empty()
            })),
        }
    }

    /// Builds launch operands carrying read-only raw tensors and runtime `u32` scalars.
    pub fn raw_inputs(
        raw_in0: RawTensorLaunch,
        raw_in1: Option<RawTensorLaunch>,
        scalars: &[u32],
    ) -> Self {
        let mut u32_scalars = SequenceArg::new();
        for &value in scalars {
            u32_scalars.push(value);
        }
        Self {
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                raw_in0: ComptimeOptionArgs::Some(raw_in0),
                raw_in1: raw_in1.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
                u32_scalars,
                ..ExtraOperandsInnerLaunch::empty()
            })),
            ..Self::empty()
        }
    }

    /// Builds launch operands for forward attention kernels.
    #[allow(
        clippy::too_many_arguments,
        reason = "packs Q/K/V, optional fixup, mask, distance bias, lengths, query_ends, and scalars"
    )]
    pub fn attention(
        query: TileTensorLaunch,
        key: TileTensorLaunch,
        value: TileTensorLaunch,
        key_fixup: Option<TileTensorLaunch>,
        mask: ComptimeOptionArgs<TileTensor<'static>>,
        distance_bias: ComptimeOptionArgs<TileTensor<'static>>,
        lengths: RawTensorLaunch,
        query_ends: Option<RawTensorLaunch>,
        u32_values: &[u32],
        scale: f32,
    ) -> Self {
        let mut u32_scalars = SequenceArg::new();
        for &v in u32_values {
            u32_scalars.push(v);
        }
        Self {
            in0: ComptimeOptionArgs::Some(query),
            in1: ComptimeOptionArgs::Some(key),
            f32_scalar: ComptimeOptionArgs::Some(scale),
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                in2: ComptimeOptionArgs::Some(value),
                in3: key_fixup.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
                in4: mask,
                in5: distance_bias,
                raw_in0: ComptimeOptionArgs::Some(lengths),
                raw_in1: query_ends.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
                u32_scalars,
            })),
        }
    }
}

#[cube]
impl KernelOperands {
    /// Returns the compile-time [`ElemType`] of `in0`.
    ///
    /// # Assumptions
    ///
    /// - `in0` is `ComptimeOption::Some` for this launch.
    pub fn input0_element(&self) -> comptime_type!(ElemType) {
        self.in0.as_ref().unwrap().element()
    }

    /// Reads the runtime `u32` scalar leaf at compile-time `index`.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` and `index < extra.u32_scalars.len()`.
    pub fn u32_scalar(&self, #[comptime] index: usize) -> u32 {
        *self.extra.as_ref().unwrap().u32_scalars.index(index)
    }

    /// Reads the runtime `f32` scalar leaf.
    ///
    /// # Assumptions
    ///
    /// - `f32_scalar` is `ComptimeOption::Some` for this launch.
    pub fn f32_scalar(&self) -> f32 {
        *self.f32_scalar.as_ref().unwrap()
    }

    /// Serves `in0` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `in0` is `ComptimeOption::Some` for this launch.
    pub fn input0_tile(&self, partitioning: &Partitioning) -> Tile {
        self.in0.as_ref().unwrap().tile(partitioning)
    }

    /// Serves `in1` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `in1` is `ComptimeOption::Some` for this launch.
    pub fn input1_tile(&self, partitioning: &Partitioning) -> Tile {
        self.in1.as_ref().unwrap().tile(partitioning)
    }

    /// Returns the compile-time [`ElemType`] of `extra.in2`.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in2` are `ComptimeOption::Some` for this launch.
    pub fn input2_element(&self) -> comptime_type!(ElemType) {
        self.extra.as_ref().unwrap().in2.as_ref().unwrap().element()
    }

    /// Serves `extra.in2` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in2` are `ComptimeOption::Some` for this launch.
    pub fn input2_tile(&self, partitioning: &Partitioning) -> Tile {
        self.extra
            .as_ref()
            .unwrap()
            .in2
            .as_ref()
            .unwrap()
            .tile(partitioning)
    }

    /// Serves `extra.in3` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in3` are `ComptimeOption::Some` for this launch.
    pub fn input3_tile(&self, partitioning: &Partitioning) -> Tile {
        self.extra
            .as_ref()
            .unwrap()
            .in3
            .as_ref()
            .unwrap()
            .tile(partitioning)
    }

    /// Serves `extra.in4` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in4` are `ComptimeOption::Some` for this launch.
    pub fn input4_tile(&self, partitioning: &Partitioning) -> Tile {
        self.extra
            .as_ref()
            .unwrap()
            .in4
            .as_ref()
            .unwrap()
            .tile(partitioning)
    }

    /// Serves `extra.in5` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in5` are `ComptimeOption::Some` for this launch.
    pub fn input5_tile(&self, partitioning: &Partitioning) -> Tile {
        self.extra
            .as_ref()
            .unwrap()
            .in5
            .as_ref()
            .unwrap()
            .tile(partitioning)
    }

    /// Serves `extra.in3` as an optional [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` for this launch.
    pub fn optional_input3_tile(&self, partitioning: &Partitioning) -> ComptimeOption<Tile> {
        self.extra
            .as_ref()
            .unwrap()
            .in3
            .as_ref()
            .map(|t| t.tile(partitioning))
    }

    /// Serves `extra.in4` as an optional [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` for this launch.
    pub fn optional_input4_tile(&self, partitioning: &Partitioning) -> ComptimeOption<Tile> {
        self.extra
            .as_ref()
            .unwrap()
            .in4
            .as_ref()
            .map(|t| t.tile(partitioning))
    }

    /// Serves `extra.in5` as an optional [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` for this launch.
    pub fn optional_input5_tile(&self, partitioning: &Partitioning) -> ComptimeOption<Tile> {
        self.extra
            .as_ref()
            .unwrap()
            .in5
            .as_ref()
            .map(|t| t.tile(partitioning))
    }

    /// Borrows the read-only raw tensor in slot 0.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.raw_in0` are `ComptimeOption::Some` for this launch.
    pub fn raw_input0(&self) -> &RawTensor {
        self.extra.as_ref().unwrap().raw_in0.as_ref().unwrap()
    }

    /// Borrows the read-only raw tensor in slot 1.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.raw_in1` are `ComptimeOption::Some` for this launch.
    pub fn raw_input1(&self) -> &RawTensor {
        self.extra.as_ref().unwrap().raw_in1.as_ref().unwrap()
    }

    /// Returns whether read-only raw tensor slot 1 is present at compile time.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` for this launch.
    pub fn has_raw_input1(&self) -> comptime_type!(bool) {
        self.extra.as_ref().unwrap().raw_in1.is_some()
    }

    /// Borrows the optional read-only raw tensor in slot 1 as a `Tensor<u32>`.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` and, when present, `extra.raw_in1` holds `u32` elements.
    pub fn optional_raw_input1_u32(&self) -> ComptimeOption<&Tensor<u32>> {
        self.extra
            .as_ref()
            .unwrap()
            .raw_in1
            .as_ref()
            .map(|raw| raw.as_tensor::<u32>())
    }
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;
    use cubecl::prelude::{ComptimeOptionArgs, ComptimeOptionCompilationArg};
    use cubecl::tile::TileTensor;

    use super::{ExtraOperands, KernelOperandsCompilationArg, KernelOperandsLaunch};

    #[test]
    fn extra_operands_option_uses_single_pointer_niche() {
        assert_eq!(
            size_of::<ComptimeOptionArgs<ExtraOperands>>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<ComptimeOptionCompilationArg<ExtraOperands>>(),
            size_of::<usize>()
        );
    }

    #[test]
    fn kernel_operands_launch_holds_only_two_inline_tensors_plus_scalar_and_pointer() {
        let two_tensors = 2 * size_of::<ComptimeOptionArgs<TileTensor<'static>>>();
        let expected_upper_bound = two_tensors + 2 * size_of::<usize>();
        assert!(
            size_of::<KernelOperandsLaunch>() <= expected_upper_bound,
            "KernelOperandsLaunch grew to {} bytes (two tensors = {} bytes)",
            size_of::<KernelOperandsLaunch>(),
            two_tensors
        );
        let two_comp_tensors = 2 * size_of::<ComptimeOptionCompilationArg<TileTensor<'static>>>();
        let comp_upper_bound = two_comp_tensors + 2 * size_of::<usize>();
        assert!(
            size_of::<KernelOperandsCompilationArg>() <= comp_upper_bound,
            "KernelOperandsCompilationArg grew to {} bytes (two tensors = {} bytes)",
            size_of::<KernelOperandsCompilationArg>(),
            two_comp_tensors
        );
    }
}
