//! Fixed-slot runtime operand bundle ([`KernelOperands`]) for composition kernels.

use cubecl::prelude::*;
use cubecl::tile::launch::Output;
use cubecl::tile::{Partitioning, Tile, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, CubeLaunch, CubeType, cube};

use crate::launch::raw_tensor::{RawTensor, RawTensorLaunch};

/// Runtime argument type produced by [`cubecl::tile::Launcher::partitioning_arg`].
pub type PartitioningArg = <Partitioning as LaunchArg>::RuntimeArg;

/// Fixed-slot runtime operand bundle passed into composition kernels.
///
/// Present slots hold bound [`TileTensor`]s, an optional atomic [`Output`], and runtime scalar
/// sequences; absent slots compile away via [`ComptimeOption`].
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
    /// Input operand slot 2.
    pub in2: ComptimeOption<TileTensor<'static>>,
    /// Input operand slot 3.
    pub in3: ComptimeOption<TileTensor<'static>>,
    /// Input operand slot 4.
    pub in4: ComptimeOption<TileTensor<'static>>,
    /// Input operand slot 5.
    pub in5: ComptimeOption<TileTensor<'static>>,
    /// Input operand slot 6.
    pub in6: ComptimeOption<TileTensor<'static>>,
    /// Input operand slot 7.
    pub in7: ComptimeOption<TileTensor<'static>>,
    /// Auxiliary output operand slot 0.
    pub out0: ComptimeOption<TileTensor<'static>>,
    /// Auxiliary output operand slot 1.
    pub out1: ComptimeOption<TileTensor<'static>>,
    /// Auxiliary output operand slot 2.
    pub out2: ComptimeOption<TileTensor<'static>>,
    /// Auxiliary output operand slot 3.
    pub out3: ComptimeOption<TileTensor<'static>>,
    /// Optional atomic `f32` accumulation output.
    pub atomic_out: ComptimeOption<Output<'static, f32>>,
    /// Optional read-only raw tensor slot 0 (such as sequence lengths, listed blocks, or strided query).
    pub raw_in0: ComptimeOption<RawTensor>,
    /// Optional read-only raw tensor slot 1 (such as cumulative query ends or cache page table).
    pub raw_in1: ComptimeOption<RawTensor>,
    /// Runtime `u32` scalar leaves (such as dynamic lengths or runtime `k`).
    pub u32_scalars: Sequence<u32>,
    /// Runtime `f32` scalar leaves (such as normalization epsilon).
    pub f32_scalars: Sequence<f32>,
}

impl KernelOperandsLaunch {
    /// Builds launch operands with every tensor slot absent and empty scalar sequences.
    pub fn empty() -> Self {
        Self::new(
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            SequenceArg::new(),
            SequenceArg::new(),
        )
    }

    /// Builds launch operands carrying two runtime `u32` scalar leaves (`u32_scalars[0..2]`).
    pub fn two_u32_scalars(first: u32, second: u32) -> Self {
        let mut u32_scalars = SequenceArg::new();
        u32_scalars.push(first);
        u32_scalars.push(second);
        Self {
            u32_scalars,
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying a single input tensor (`in0`), with all other slots absent
    /// and scalar sequences empty.
    pub fn one_input(input: TileTensorLaunch) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(input),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying only two input tensors (`in0` and `in1`), with all other
    /// slots absent and scalar sequences empty.
    pub fn two_inputs(lhs: TileTensorLaunch, rhs: TileTensorLaunch) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(lhs),
            in1: ComptimeOptionArgs::Some(rhs),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying two input tensors (`in0` and `in1`) and one runtime `f32`
    /// scalar leaf (`f32_scalars[0]`).
    pub fn two_inputs_with_f32_scalar(
        in0: TileTensorLaunch,
        in1: TileTensorLaunch,
        scalar: f32,
    ) -> Self {
        let mut f32_scalars = SequenceArg::new();
        f32_scalars.push(scalar);
        Self {
            in0: ComptimeOptionArgs::Some(in0),
            in1: ComptimeOptionArgs::Some(in1),
            f32_scalars,
            ..Self::empty()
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
        let mut f32_scalars = SequenceArg::new();
        f32_scalars.push(f32_0);
        Self {
            in0: ComptimeOptionArgs::Some(in0),
            in1: ComptimeOptionArgs::Some(in1),
            in2: ComptimeOptionArgs::Some(in2),
            in3: ComptimeOptionArgs::Some(in3),
            in4: ComptimeOptionArgs::Some(in4),
            in5: ComptimeOptionArgs::Some(in5),
            u32_scalars,
            f32_scalars,
            ..Self::empty()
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
            raw_in0: ComptimeOptionArgs::Some(raw_in0),
            raw_in1: raw_in1.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
            u32_scalars,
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
        let mut f32_scalars = SequenceArg::new();
        f32_scalars.push(scale);
        Self {
            in0: ComptimeOptionArgs::Some(query),
            in1: ComptimeOptionArgs::Some(key),
            in2: ComptimeOptionArgs::Some(value),
            in3: key_fixup.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
            in4: mask,
            in5: distance_bias,
            raw_in0: ComptimeOptionArgs::Some(lengths),
            raw_in1: query_ends.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
            u32_scalars,
            f32_scalars,
            ..Self::empty()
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
    /// - `index < self.u32_scalars.len()`.
    pub fn u32_scalar(&self, #[comptime] index: usize) -> u32 {
        *self.u32_scalars.index(index)
    }

    /// Reads the runtime `f32` scalar leaf at compile-time `index`.
    ///
    /// # Assumptions
    ///
    /// - `index < self.f32_scalars.len()`.
    pub fn f32_scalar(&self, #[comptime] index: usize) -> f32 {
        *self.f32_scalars.index(index)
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

    /// Returns the compile-time [`ElemType`] of `in2`.
    pub fn input2_element(&self) -> comptime_type!(ElemType) {
        self.in2.as_ref().unwrap().element()
    }

    /// Serves `in2` as a [`Tile`] under `partitioning`.
    pub fn input2_tile(&self, partitioning: &Partitioning) -> Tile {
        self.in2.as_ref().unwrap().tile(partitioning)
    }

    /// Serves `in3` as a [`Tile`] under `partitioning`.
    pub fn input3_tile(&self, partitioning: &Partitioning) -> Tile {
        self.in3.as_ref().unwrap().tile(partitioning)
    }

    /// Serves `in4` as a [`Tile`] under `partitioning`.
    pub fn input4_tile(&self, partitioning: &Partitioning) -> Tile {
        self.in4.as_ref().unwrap().tile(partitioning)
    }

    /// Serves `in5` as a [`Tile`] under `partitioning`.
    pub fn input5_tile(&self, partitioning: &Partitioning) -> Tile {
        self.in5.as_ref().unwrap().tile(partitioning)
    }
}
