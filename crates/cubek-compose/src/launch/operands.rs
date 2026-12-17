//! Fixed-slot runtime operand bundle ([`KernelOperands`]) for composition kernels.

use cubecl::prelude::*;
use cubecl::tile::launch::Output;
use cubecl::tile::{Partitioning, Tile, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, CubeLaunch, CubeType, cube};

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
            SequenceArg::new(),
            SequenceArg::new(),
        )
    }

    /// Builds launch operands carrying two runtime `u32` scalar leaves (`u32_scalars[0..2]`).
    pub fn two_u32_scalars(first: u32, second: u32) -> Self {
        let mut u32_scalars = SequenceArg::new();
        u32_scalars.push(first);
        u32_scalars.push(second);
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
            u32_scalars,
            SequenceArg::new(),
        )
    }

    /// Builds launch operands carrying a single input tensor (`in0`), with all other slots absent
    /// and scalar sequences empty.
    pub fn one_input(input: TileTensorLaunch) -> Self {
        Self::new(
            ComptimeOptionArgs::Some(input),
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

    /// Builds launch operands carrying only two input tensors (`in0` and `in1`), with all other
    /// slots absent and scalar sequences empty.
    pub fn two_inputs(lhs: TileTensorLaunch, rhs: TileTensorLaunch) -> Self {
        Self::new(
            ComptimeOptionArgs::Some(lhs),
            ComptimeOptionArgs::Some(rhs),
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

    /// Builds launch operands carrying two input tensors (`in0` and `in1`) and one runtime `f32`
    /// scalar leaf (`f32_scalars[0]`).
    pub fn two_inputs_with_f32_scalar(
        in0: TileTensorLaunch,
        in1: TileTensorLaunch,
        scalar: f32,
    ) -> Self {
        let mut f32_scalars = SequenceArg::new();
        f32_scalars.push(scalar);
        Self::new(
            ComptimeOptionArgs::Some(in0),
            ComptimeOptionArgs::Some(in1),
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
            f32_scalars,
        )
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
}
