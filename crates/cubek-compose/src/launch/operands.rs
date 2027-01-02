//! Fixed-slot runtime operand bundle ([`KernelOperands`]) for composition kernels.

use cubecl::frontend::OwnedTensor;
use cubecl::prelude::*;
use cubecl::std::FastDivmod;
use cubecl::tile::{Partitioning, Tile, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, CubeLaunch, CubeType, cube};
use cubek_microkernel::row_store::{BoundScalar, BoundScalarArgs};

use crate::launch::extra_operands::{ExtraOperands, ExtraOperandsInnerLaunch};
use crate::launch::raw_tensor::{RawTensor, RawTensorLaunch};

/// Runtime argument type produced by [`cubecl::tile::Launcher::partitioning_arg`].
pub type PartitioningArg = <Partitioning as LaunchArg>::RuntimeArg;

/// Fixed-slot runtime operand bundle passed into composition kernels.
///
/// Holds up to two inline [`TileTensor`] inputs, one optional runtime `f32` scalar leaf, two
/// optional inline runtime `u32` scalar leaves, and an optional heap-boxed [`ExtraOperands`]
/// extension (`in2..in5`, `raw_in0..raw_in2`, `bound`, `divmod0`, `u32_scalars`, `f32_scalars`);
/// absent slots compile away via [`ComptimeOption`] with zero heap allocation on single- and
/// dual-input launches.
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
    /// Optional inline runtime `u32` scalar leaf 0 (such as split part count).
    pub u32_scalar0: ComptimeOption<u32>,
    /// Optional inline runtime `u32` scalar leaf 1 (such as partial value count).
    pub u32_scalar1: ComptimeOption<u32>,
    /// Optional extended operand bundle (`in2..in5`, `raw_in0..raw_in2`, `bound`, `divmod0`,
    /// `u32_scalars`, `f32_scalars`), boxed to a single pointer when absent.
    pub extra: ComptimeOption<ExtraOperands>,
}

impl KernelOperandsLaunch {
    /// Builds launch operands with every slot absent and zero heap allocation.
    pub fn empty() -> Self {
        Self::new(
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
        )
    }

    /// Builds launch operands carrying a single input tensor (`in0`) with zero heap allocation.
    pub fn one_input(input: TileTensorLaunch) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(input),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying two input tensors (`in0` and `in1`) with zero heap
    /// allocation.
    pub fn two_inputs(lhs: TileTensorLaunch, rhs: TileTensorLaunch) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(lhs),
            in1: ComptimeOptionArgs::Some(rhs),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying one input tensor (`in0`) and one runtime `f32` scalar leaf
    /// with zero heap allocation.
    pub fn one_input_with_f32_scalar(in0: TileTensorLaunch, scalar: f32) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(in0),
            f32_scalar: ComptimeOptionArgs::Some(scalar),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying two input tensors (`in0` and `in1`) and one runtime `f32`
    /// scalar leaf with zero heap allocation.
    pub fn two_inputs_with_f32_scalar(
        in0: TileTensorLaunch,
        in1: TileTensorLaunch,
        scalar: f32,
    ) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(in0),
            in1: ComptimeOptionArgs::Some(in1),
            f32_scalar: ComptimeOptionArgs::Some(scalar),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying three input tensors (`in0`, `in1`, `in2`) and one runtime
    /// `f32` scalar leaf.
    pub fn three_inputs_with_f32_scalar(
        in0: TileTensorLaunch,
        in1: TileTensorLaunch,
        in2: TileTensorLaunch,
        scalar: f32,
    ) -> Self {
        Self::four_inputs_with_optional_f32_scalar(
            Some(in0),
            Some(in1),
            Some(in2),
            None,
            Some(scalar),
        )
    }

    /// Builds launch operands carrying one input tensor (`in0`) and one inline runtime `u32`
    /// scalar leaf (`u32_scalar0`) with zero heap allocation.
    pub fn one_input_with_u32_scalar(in0: TileTensorLaunch, scalar: u32) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(in0),
            u32_scalar0: ComptimeOptionArgs::Some(scalar),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying two runtime `u32` scalar leaves (`u32_scalar0`,
    /// `u32_scalar1`) with zero heap allocation.
    pub fn two_u32_scalars(first: u32, second: u32) -> Self {
        Self {
            u32_scalar0: ComptimeOptionArgs::Some(first),
            u32_scalar1: ComptimeOptionArgs::Some(second),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying one input tensor (`in0`) and two runtime `u32` scalar
    /// leaves (`u32_scalar0`, `u32_scalar1`) with zero heap allocation.
    pub fn one_input_with_two_u32_scalars(in0: TileTensorLaunch, first: u32, second: u32) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(in0),
            u32_scalar0: ComptimeOptionArgs::Some(first),
            u32_scalar1: ComptimeOptionArgs::Some(second),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying two input tensors (`in0`, `in1`), two inline runtime `u32`
    /// scalar leaves (`u32_scalar0`, `u32_scalar1`), and an optional `f32` scalar leaf with zero
    /// heap allocation.
    pub fn two_inputs_with_two_u32_scalars(
        lhs: TileTensorLaunch,
        rhs: TileTensorLaunch,
        first: u32,
        second: u32,
        f32_scalar: Option<f32>,
    ) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(lhs),
            in1: ComptimeOptionArgs::Some(rhs),
            f32_scalar: ComptimeOptionArgs::from(f32_scalar),
            u32_scalar0: ComptimeOptionArgs::Some(first),
            u32_scalar1: ComptimeOptionArgs::Some(second),
            extra: ComptimeOptionArgs::None,
        }
    }

    /// Builds launch operands carrying two input tensors (`in0`, `in1`), an NVFP4 calibration
    /// [`BoundScalarArgs`], runtime `u32` scalars (packed into `extra.u32_scalars`), and an
    /// optional `f32` scalar leaf.
    pub fn two_inputs_with_nvfp4_bound(
        lhs: TileTensorLaunch,
        rhs: TileTensorLaunch,
        bound: BoundScalarArgs,
        u32_values: &[u32],
        f32_scalar: Option<f32>,
    ) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(lhs),
            in1: ComptimeOptionArgs::Some(rhs),
            f32_scalar: ComptimeOptionArgs::from(f32_scalar),
            u32_scalar0: ComptimeOptionArgs::None,
            u32_scalar1: ComptimeOptionArgs::None,
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                bound: ComptimeOptionArgs::Some(bound),
                u32_scalars: sequence_arg(u32_values),
                ..ExtraOperandsInnerLaunch::empty()
            })),
        }
    }

    /// Builds launch operands carrying up to four optional input tensors (`in0..in3`) and one
    /// optional runtime `f32` scalar leaf, allocating the extra-operand extension only when `in2`
    /// or `in3` is present.
    pub fn four_inputs_with_optional_f32_scalar(
        in0: Option<TileTensorLaunch>,
        in1: Option<TileTensorLaunch>,
        in2: Option<TileTensorLaunch>,
        in3: Option<TileTensorLaunch>,
        scalar: Option<f32>,
    ) -> Self {
        let extra = match (in2, in3) {
            (None, None) => ComptimeOptionArgs::None,
            (in2, in3) => ComptimeOptionArgs::Some(Box::new(
                ExtraOperandsInnerLaunch::two_extra_inputs(in2, in3),
            )),
        };
        Self {
            in0: ComptimeOptionArgs::from(in0),
            in1: ComptimeOptionArgs::from(in1),
            f32_scalar: ComptimeOptionArgs::from(scalar),
            u32_scalar0: ComptimeOptionArgs::None,
            u32_scalar1: ComptimeOptionArgs::None,
            extra,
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
        Self {
            in0: ComptimeOptionArgs::Some(in0),
            in1: ComptimeOptionArgs::Some(in1),
            f32_scalar: ComptimeOptionArgs::Some(f32_0),
            u32_scalar0: ComptimeOptionArgs::None,
            u32_scalar1: ComptimeOptionArgs::None,
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                in2: ComptimeOptionArgs::Some(in2),
                in3: ComptimeOptionArgs::Some(in3),
                in4: ComptimeOptionArgs::Some(in4),
                in5: ComptimeOptionArgs::Some(in5),
                u32_scalars: sequence_arg(&[u32_0, u32_1]),
                ..ExtraOperandsInnerLaunch::empty()
            })),
        }
    }

    /// Builds launch operands for unit-scope page-index composition (`blocks`, `pages`, fast
    /// `blocks_per_page` divisor, and `[listed, blocks_per_page, page_blocks, last_page]`).
    pub fn index_compose(
        blocks: RawTensorLaunch,
        pages: RawTensorLaunch,
        listed: u32,
        blocks_per_page: u32,
        page_blocks: u32,
        last_page: u32,
    ) -> Self {
        Self {
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                raw_in0: ComptimeOptionArgs::Some(blocks),
                raw_in1: ComptimeOptionArgs::Some(pages),
                divmod0: ComptimeOptionArgs::Some(blocks_per_page),
                u32_scalars: sequence_arg(&[listed, blocks_per_page, page_blocks, last_page]),
                ..ExtraOperandsInnerLaunch::empty()
            })),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying read-only raw tensors and runtime `u32` scalars.
    pub fn raw_inputs(
        raw_in0: RawTensorLaunch,
        raw_in1: Option<RawTensorLaunch>,
        scalars: &[u32],
    ) -> Self {
        Self::raw_inputs_with_f32_scalars(raw_in0, raw_in1, scalars, &[])
    }

    /// Builds launch operands carrying read-only raw tensors together with runtime `u32` and `f32`
    /// scalar sequences.
    pub fn raw_inputs_with_f32_scalars(
        raw_in0: RawTensorLaunch,
        raw_in1: Option<RawTensorLaunch>,
        u32_values: &[u32],
        f32_values: &[f32],
    ) -> Self {
        Self::three_raw_inputs_with_scalars(raw_in0, raw_in1, None, u32_values, f32_values)
    }

    /// Builds launch operands carrying up to three read-only raw tensors (`raw_in0..raw_in2`)
    /// together with runtime `u32` and `f32` scalar sequences.
    pub fn three_raw_inputs_with_scalars(
        raw_in0: RawTensorLaunch,
        raw_in1: Option<RawTensorLaunch>,
        raw_in2: Option<RawTensorLaunch>,
        u32_values: &[u32],
        f32_values: &[f32],
    ) -> Self {
        Self {
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                raw_in0: ComptimeOptionArgs::Some(raw_in0),
                raw_in1: ComptimeOptionArgs::from(raw_in1),
                raw_in2: ComptimeOptionArgs::from(raw_in2),
                u32_scalars: sequence_arg(u32_values),
                f32_scalars: sequence_arg(f32_values),
                ..ExtraOperandsInnerLaunch::empty()
            })),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying only runtime `f32` and `u32` scalars (for example,
    /// distribution parameters and PRNG seeds), staying inline with zero heap allocation when at
    /// most one `f32` and two `u32` scalars are supplied.
    pub fn scalars_only(f32_values: &[f32], u32_values: &[u32]) -> Self {
        if f32_values.len() <= 1 && u32_values.len() <= 2 {
            return Self {
                f32_scalar: ComptimeOptionArgs::from(f32_values.first().copied()),
                u32_scalar0: ComptimeOptionArgs::from(u32_values.first().copied()),
                u32_scalar1: ComptimeOptionArgs::from(u32_values.get(1).copied()),
                ..Self::empty()
            };
        }
        Self {
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                u32_scalars: sequence_arg(u32_values),
                f32_scalars: sequence_arg(f32_values),
                ..ExtraOperandsInnerLaunch::empty()
            })),
            ..Self::empty()
        }
    }

    /// Builds launch operands carrying two required input tensors (`in0`, `in1`) and one optional
    /// third input tensor (`in2`, such as a per-channel bias), allocating [`ExtraOperands`] only
    /// when `in2` is present.
    pub fn three_inputs(
        in0: TileTensorLaunch,
        in1: TileTensorLaunch,
        in2: Option<TileTensorLaunch>,
    ) -> Self {
        Self::three_inputs_with_u32_scalars(in0, in1, in2, &[])
    }

    /// Builds launch operands carrying `in0`, `in1`, optional `in2`, and runtime `u32` scalars.
    pub fn three_inputs_with_u32_scalars(
        in0: TileTensorLaunch,
        in1: TileTensorLaunch,
        in2: Option<TileTensorLaunch>,
        u32_values: &[u32],
    ) -> Self {
        if in2.is_none() && u32_values.len() <= 2 {
            return Self {
                in0: ComptimeOptionArgs::Some(in0),
                in1: ComptimeOptionArgs::Some(in1),
                u32_scalar0: ComptimeOptionArgs::from(u32_values.first().copied()),
                u32_scalar1: ComptimeOptionArgs::from(u32_values.get(1).copied()),
                ..Self::empty()
            };
        }
        Self {
            in0: ComptimeOptionArgs::Some(in0),
            in1: ComptimeOptionArgs::Some(in1),
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                in2: ComptimeOptionArgs::from(in2),
                u32_scalars: sequence_arg(u32_values),
                ..ExtraOperandsInnerLaunch::empty()
            })),
            ..Self::empty()
        }
    }

    /// Builds launch operands for forward dual-contraction kernels.
    #[allow(
        clippy::too_many_arguments,
        reason = "packs lhs/rhs0/rhs1, optional residual fixup, mask, step bias, lengths, run ends, lookahead, and scalars"
    )]
    pub fn dual_contract(
        lhs: TileTensorLaunch,
        rhs0: TileTensorLaunch,
        rhs1: TileTensorLaunch,
        rhs0_fixup: Option<TileTensorLaunch>,
        mask: ComptimeOptionArgs<TileTensor<'static>>,
        step_bias: ComptimeOptionArgs<TileTensor<'static>>,
        lengths: RawTensorLaunch,
        run_ends: Option<RawTensorLaunch>,
        lookahead: Option<RawTensorLaunch>,
        u32_values: &[u32],
        scale: f32,
    ) -> Self {
        Self {
            in0: ComptimeOptionArgs::Some(lhs),
            in1: ComptimeOptionArgs::Some(rhs0),
            f32_scalar: ComptimeOptionArgs::Some(scale),
            u32_scalar0: ComptimeOptionArgs::None,
            u32_scalar1: ComptimeOptionArgs::None,
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                in2: ComptimeOptionArgs::Some(rhs1),
                in3: ComptimeOptionArgs::from(rhs0_fixup),
                in4: mask,
                in5: step_bias,
                raw_in0: ComptimeOptionArgs::Some(lengths),
                raw_in1: ComptimeOptionArgs::from(run_ends),
                raw_in2: ComptimeOptionArgs::from(lookahead),
                bound: ComptimeOptionArgs::None,
                divmod0: ComptimeOptionArgs::None,
                u32_scalars: sequence_arg(u32_values),
                f32_scalars: SequenceArg::new(),
            })),
        }
    }

    /// Builds launch operands carrying up to six optional input tensors (`in0..in5`) and any
    /// number of runtime `f32` scalars, staying inline with zero heap allocation (`extra: None`)
    /// when `in2..in5` are all absent and `f32_values.len() <= 1`.
    pub fn with_inputs_and_f32_scalars(
        inputs: [Option<TileTensorLaunch>; 6],
        f32_values: &[f32],
    ) -> Self {
        let [in0, in1, in2, in3, in4, in5] = inputs;
        let needs_extra = in2.is_some()
            || in3.is_some()
            || in4.is_some()
            || in5.is_some()
            || f32_values.len() > 1;
        if !needs_extra {
            return Self {
                in0: ComptimeOptionArgs::from(in0),
                in1: ComptimeOptionArgs::from(in1),
                f32_scalar: ComptimeOptionArgs::from(f32_values.first().copied()),
                ..Self::empty()
            };
        }
        Self {
            in0: ComptimeOptionArgs::from(in0),
            in1: ComptimeOptionArgs::from(in1),
            extra: ComptimeOptionArgs::Some(Box::new(ExtraOperandsInnerLaunch {
                in2: ComptimeOptionArgs::from(in2),
                in3: ComptimeOptionArgs::from(in3),
                in4: ComptimeOptionArgs::from(in4),
                in5: ComptimeOptionArgs::from(in5),
                f32_scalars: sequence_arg(f32_values),
                ..ExtraOperandsInnerLaunch::empty()
            })),
            ..Self::empty()
        }
    }

    /// Number of contiguous present tile-tensor inputs starting from `in0` (`0..=6`).
    pub fn tile_input_count_from_zero(&self) -> usize {
        let extra = Self::option_ref(&self.extra);
        let present = [
            Self::option_ref(&self.in0).is_some(),
            Self::option_ref(&self.in1).is_some(),
            extra.is_some_and(|e| Self::option_ref(&e.in2).is_some()),
            extra.is_some_and(|e| Self::option_ref(&e.in3).is_some()),
            extra.is_some_and(|e| Self::option_ref(&e.in4).is_some()),
            extra.is_some_and(|e| Self::option_ref(&e.in5).is_some()),
        ];
        present.iter().take_while(|&&ok| ok).count()
    }

    /// Number of runtime `f32` scalar leaves bound across inline `f32_scalar` and
    /// `extra.f32_scalars`.
    pub fn f32_scalar_count(&self) -> usize {
        let extra_count =
            Self::option_ref(&self.extra).map_or(0, |extra| extra.f32_scalars.values.len());
        match Self::option_ref(&self.f32_scalar) {
            Some(_) => extra_count.max(1),
            None => extra_count,
        }
    }

    /// Returns the widest [`AddressType`] required by any raw input tensor in this bundle.
    pub fn required_address_type(&self) -> AddressType {
        Self::option_ref(&self.extra)
            .map_or(AddressType::U32, |extra| extra.required_address_type())
    }
}

impl KernelOperandsLaunch {
    pub(crate) fn option_ref<C: LaunchArg>(arg: &ComptimeOptionArgs<C>) -> Option<&C::RuntimeArg> {
        match arg {
            ComptimeOptionArgs::Some(value) => Some(value),
            ComptimeOptionArgs::None => None,
        }
    }

    pub(crate) fn has_split_scalars_with_second(&self, needs_second: bool) -> bool {
        Self::option_ref(&self.u32_scalar0).is_some()
            && (!needs_second || Self::option_ref(&self.u32_scalar1).is_some())
    }
}

fn sequence_arg<T: LaunchArg<RuntimeArg = T> + Copy>(values: &[T]) -> SequenceArg<T> {
    let mut seq = SequenceArg::new();
    for &value in values {
        seq.push(value);
    }
    seq
}

#[cube]
impl KernelOperands {
    /// Returns the compile-time [`ElemType`] of `in0`.
    ///
    /// # Assumptions
    ///
    /// - `in0` is `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`in0` is `ComptimeOption::None`).
    pub fn input0_element(&self) -> comptime_type!(ElemType) {
        self.in0.as_ref().unwrap().element()
    }

    /// Returns the compile-time [`ElemType`] of `in0` when present, or `fallback` when `in0` is
    /// absent.
    pub fn input0_element_or(&self, #[comptime] fallback: ElemType) -> comptime_type!(ElemType) {
        #[comptime]
        match &self.in0 {
            ComptimeOption::Some(tensor) => tensor.element(),
            ComptimeOption::None => comptime!(fallback),
        }
    }

    /// Serves `in0` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `in0` is `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`in0` is `ComptimeOption::None`).
    pub fn input0_tile(&self, partitioning: &Partitioning) -> Tile {
        unwrap_tile(&self.in0, partitioning)
    }

    /// Serves `in1` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `in1` is `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`in1` is `ComptimeOption::None`).
    pub fn input1_tile(&self, partitioning: &Partitioning) -> Tile {
        unwrap_tile(&self.in1, partitioning)
    }

    /// Serves `in0` as an optional [`Tile`] under `partitioning`.
    pub fn optional_input0_tile(&self, partitioning: &Partitioning) -> ComptimeOption<Tile> {
        map_tile(&self.in0, partitioning)
    }

    /// Serves `in1` as an optional [`Tile`] under `partitioning`.
    pub fn optional_input1_tile(&self, partitioning: &Partitioning) -> ComptimeOption<Tile> {
        map_tile(&self.in1, partitioning)
    }

    /// Returns the compile-time [`ElemType`] of `extra.in2`.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in2` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.in2` is `ComptimeOption::None`).
    pub fn input2_element(&self) -> comptime_type!(ElemType) {
        self.input2_tensor().element()
    }

    /// Borrows `extra.in2` directly as a [`TileTensor`] (for procedural epilogue builders).
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in2` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.in2` is `ComptimeOption::None`).
    pub fn input2_tensor(&self) -> &TileTensor<'static> {
        self.extra_ref().in2.as_ref().unwrap()
    }

    /// Serves `extra.in2` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in2` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.in2` is `ComptimeOption::None`).
    pub fn input2_tile(&self, partitioning: &Partitioning) -> Tile {
        unwrap_tile(&self.extra_ref().in2, partitioning)
    }

    /// Serves `extra.in3` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in3` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.in3` is `ComptimeOption::None`).
    pub fn input3_tile(&self, partitioning: &Partitioning) -> Tile {
        unwrap_tile(&self.extra_ref().in3, partitioning)
    }

    /// Serves `extra.in4` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in4` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.in4` is `ComptimeOption::None`).
    pub fn input4_tile(&self, partitioning: &Partitioning) -> Tile {
        unwrap_tile(&self.extra_ref().in4, partitioning)
    }

    /// Serves `extra.in5` as a [`Tile`] under `partitioning`.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.in5` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.in5` is `ComptimeOption::None`).
    pub fn input5_tile(&self, partitioning: &Partitioning) -> Tile {
        unwrap_tile(&self.extra_ref().in5, partitioning)
    }

    /// Serves `extra.in2` as an optional [`Tile`] under `partitioning`.
    pub fn optional_input2_tile(&self, partitioning: &Partitioning) -> ComptimeOption<Tile> {
        self.optional_extra_tile(partitioning, 2usize)
    }

    /// Serves `extra.in3` as an optional [`Tile`] under `partitioning`.
    pub fn optional_input3_tile(&self, partitioning: &Partitioning) -> ComptimeOption<Tile> {
        self.optional_extra_tile(partitioning, 3usize)
    }

    /// Serves `extra.in4` as an optional [`Tile`] under `partitioning`.
    pub fn optional_input4_tile(&self, partitioning: &Partitioning) -> ComptimeOption<Tile> {
        self.optional_extra_tile(partitioning, 4usize)
    }

    /// Serves `extra.in5` as an optional [`Tile`] under `partitioning`.
    pub fn optional_input5_tile(&self, partitioning: &Partitioning) -> ComptimeOption<Tile> {
        self.optional_extra_tile(partitioning, 5usize)
    }

    /// Borrows the read-only raw tensor in slot 0.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.raw_in0` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.raw_in0` is
    /// `ComptimeOption::None`).
    pub fn raw_input0(&self) -> &RawTensor {
        unwrap_raw(&self.extra_ref().raw_in0)
    }

    /// Borrows the read-only raw tensor in slot 1.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.raw_in1` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.raw_in1` is
    /// `ComptimeOption::None`).
    pub fn raw_input1(&self) -> &RawTensor {
        unwrap_raw(&self.extra_ref().raw_in1)
    }

    /// Borrows the read-only raw tensor in slot 2.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.raw_in2` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.raw_in2` is
    /// `ComptimeOption::None`).
    pub fn raw_input2(&self) -> &RawTensor {
        unwrap_raw(&self.extra_ref().raw_in2)
    }

    /// Borrows the calibration [`BoundScalar`] driving fused NVFP4 per-tensor scaling.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.bound` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.bound` is
    /// `ComptimeOption::None`).
    pub fn nvfp4_bound(&self) -> &BoundScalar {
        self.extra_ref().bound.as_ref().unwrap()
    }

    /// Returns whether the precomputed fast division/modulo slot `divmod0` is present at compile
    /// time.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` is `ComptimeOption::None`).
    pub fn has_divmod0(&self) -> comptime_type!(bool) {
        self.extra_ref().divmod0.is_some()
    }

    /// Reads the precomputed [`FastDivmod<u32>`] in slot 0.
    ///
    /// # Assumptions
    ///
    /// - `extra` and `extra.divmod0` are `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` or `extra.divmod0` is
    /// `ComptimeOption::None`).
    pub fn divmod0(&self) -> FastDivmod<u32> {
        self.extra_ref().divmod0.unwrap()
    }

    /// Returns whether read-only raw tensor slot 1 is present at compile time.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` is `ComptimeOption::None`).
    pub fn has_raw_input1(&self) -> comptime_type!(bool) {
        self.extra_ref().raw_in1.is_some()
    }

    /// Borrows the optional read-only raw tensor in slot 1 as a `Tensor<u32>`.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` and, when present, `extra.raw_in1` holds `u32` elements.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`extra` is `ComptimeOption::None`).
    pub fn optional_raw_input1_u32(&self) -> ComptimeOption<&Tensor<u32>> {
        self.extra_ref()
            .raw_in1
            .as_ref()
            .map(|raw| raw.as_tensor::<u32>())
    }

    /// Reads the runtime `f32` scalar leaf.
    ///
    /// # Assumptions
    ///
    /// - `f32_scalar` is `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`f32_scalar` is `ComptimeOption::None`).
    pub fn f32_scalar(&self) -> f32 {
        self.f32_scalar.unwrap()
    }

    /// Returns the optional runtime `f32` scalar leaf.
    pub fn optional_f32_scalar(&self) -> ComptimeOption<f32> {
        self.f32_scalar
    }

    /// Reads the runtime `f32` scalar leaf at compile-time `index`, preferring inline
    /// `f32_scalar` when `index == 0` and present, and falling back to `extra.f32_scalars`.
    ///
    /// # Assumptions
    ///
    /// - Either `index == 0 && self.f32_scalar.is_some()`, or `extra` is `ComptimeOption::Some`
    ///   and `index < extra.f32_scalars.len()`.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (inline slot absent and `extra` absent or `index`
    /// out of bounds).
    pub fn f32_scalar_at(&self, #[comptime] index: usize) -> f32 {
        if comptime!(index == 0 && self.f32_scalar.is_some()) {
            self.f32_scalar.unwrap()
        } else {
            *self.extra_ref().f32_scalars.index(index)
        }
    }

    /// Builds a `Sequence<f32>` holding the first `count` runtime `f32` scalar leaves via
    /// [`f32_scalar_at`](Self::f32_scalar_at).
    ///
    /// # Assumptions
    ///
    /// - At least `count` runtime `f32` scalars were bound on the launch operands.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated.
    pub fn f32_scalar_sequence(&self, #[comptime] count: usize) -> Sequence<f32> {
        let mut seq = Sequence::<f32>::new();
        #[unroll]
        for idx in 0..count {
            seq.push(self.f32_scalar_at(idx));
        }
        seq
    }

    /// Reads inline runtime `u32` scalar leaf 0.
    ///
    /// # Assumptions
    ///
    /// - `u32_scalar0` is `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`u32_scalar0` is `ComptimeOption::None`).
    pub fn u32_scalar0(&self) -> u32 {
        self.u32_scalar0.unwrap()
    }

    /// Returns optional inline runtime `u32` scalar leaf 0.
    pub fn optional_u32_scalar0(&self) -> ComptimeOption<u32> {
        self.u32_scalar0
    }

    /// Reads inline runtime `u32` scalar leaf 1.
    ///
    /// # Assumptions
    ///
    /// - `u32_scalar1` is `ComptimeOption::Some` for this launch.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (`u32_scalar1` is `ComptimeOption::None`).
    pub fn u32_scalar1(&self) -> u32 {
        self.u32_scalar1.unwrap()
    }

    /// Returns optional inline runtime `u32` scalar leaf 1.
    pub fn optional_u32_scalar1(&self) -> ComptimeOption<u32> {
        self.u32_scalar1
    }

    /// Reads the runtime `u32` scalar leaf at compile-time `index`, preferring inline
    /// `u32_scalar0` / `u32_scalar1` when present and falling back to `extra.u32_scalars`.
    ///
    /// # Assumptions
    ///
    /// - Either the matching inline slot (`0` or `1`) is `ComptimeOption::Some`, or `extra` is
    ///   `ComptimeOption::Some` and `index < extra.u32_scalars.len()`.
    ///
    /// # Panics
    ///
    /// Panics when `# Assumptions` is violated (inline slot absent and `extra` absent or `index`
    /// out of bounds).
    pub fn u32_scalar(&self, #[comptime] index: usize) -> u32 {
        if comptime!(index == 0 && self.u32_scalar0.is_some()) {
            self.u32_scalar0.unwrap()
        } else {
            self.u32_scalar_tail(index)
        }
    }
}

#[cube]
impl KernelOperands {
    /// Returns whether read-only raw tensor slot 2 is present at compile time.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` for this launch.
    pub(crate) fn has_raw_input2(&self) -> comptime_type!(bool) {
        self.extra_ref().raw_in2.is_some()
    }

    /// The optional read-only raw tensor in slot 2 as an owned `u32` tensor.
    ///
    /// # Assumptions
    ///
    /// - `extra` is `ComptimeOption::Some` and, when present, `extra.raw_in2` holds `u32` elements.
    pub(crate) fn optional_raw_input2_u32(&self) -> ComptimeOption<OwnedTensor<u32>> {
        self.extra_ref()
            .raw_in2
            .as_ref()
            .map(|raw| raw.as_owned_read::<u32>())
    }

    pub(crate) fn optional_raw_tensor<C: CubePrimitive>(
        &self,
        #[comptime] slot: usize,
        #[comptime] present: bool,
    ) -> ComptimeOption<&Tensor<C>> {
        if present {
            ComptimeOption::new_Some(self.raw_input_tensor::<C>(slot))
        } else {
            ComptimeOption::new_None()
        }
    }

    fn raw_input_tensor<C: CubePrimitive>(&self, #[comptime] slot: usize) -> &Tensor<C> {
        match slot {
            0usize => self.raw_input0().as_tensor::<C>(),
            1usize => self.raw_input1().as_tensor::<C>(),
            _ => self.raw_input2().as_tensor::<C>(),
        }
    }

    fn extra_ref(&self) -> &ExtraOperands {
        self.extra.as_ref().unwrap()
    }

    fn optional_extra_tile(
        &self,
        partitioning: &Partitioning,
        #[comptime] slot: usize,
    ) -> ComptimeOption<Tile> {
        #[comptime]
        match &self.extra {
            ComptimeOption::Some(extra) => map_extra_tile(extra, partitioning, slot),
            ComptimeOption::None => ComptimeOption::new_None(),
        }
    }

    fn u32_scalar_tail(&self, #[comptime] index: usize) -> u32 {
        if comptime!(index == 1 && self.u32_scalar1.is_some()) {
            self.u32_scalar1.unwrap()
        } else {
            *self.extra_ref().u32_scalars.index(index)
        }
    }
}

#[cube]
fn unwrap_tile(slot: &ComptimeOption<TileTensor<'static>>, partitioning: &Partitioning) -> Tile {
    slot.as_ref().unwrap().tile(partitioning)
}

#[cube]
fn map_tile(
    slot: &ComptimeOption<TileTensor<'static>>,
    partitioning: &Partitioning,
) -> ComptimeOption<Tile> {
    slot.as_ref().map(|tensor| tensor.tile(partitioning))
}

#[cube]
fn map_extra_tile(
    extra: &ExtraOperands,
    partitioning: &Partitioning,
    #[comptime] slot: usize,
) -> ComptimeOption<Tile> {
    match slot {
        2usize => map_tile(&extra.in2, partitioning),
        3usize => map_tile(&extra.in3, partitioning),
        4usize => map_tile(&extra.in4, partitioning),
        _ => map_tile(&extra.in5, partitioning),
    }
}

#[cube]
fn unwrap_raw(slot: &ComptimeOption<RawTensor>) -> &RawTensor {
    slot.as_ref().unwrap()
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;
    use cubecl::prelude::{ComptimeOptionArgs, ComptimeOptionCompilationArg};
    use cubecl::tile::TileTensor;

    use super::{KernelOperandsCompilationArg, KernelOperandsLaunch};

    #[test]
    fn kernel_operands_launch_stays_compact_for_two_inline_tensors_and_scalars() {
        let two_tensors = 2 * size_of::<ComptimeOptionArgs<TileTensor<'static>>>();
        let expected_upper_bound = two_tensors + 4 * size_of::<usize>();
        assert!(
            size_of::<KernelOperandsLaunch>() <= expected_upper_bound,
            "KernelOperandsLaunch grew to {} bytes (two tensors = {} bytes)",
            size_of::<KernelOperandsLaunch>(),
            two_tensors
        );
        let two_comp_tensors = 2 * size_of::<ComptimeOptionCompilationArg<TileTensor<'static>>>();
        let comp_upper_bound = two_comp_tensors + 4 * size_of::<usize>();
        assert!(
            size_of::<KernelOperandsCompilationArg>() <= comp_upper_bound,
            "KernelOperandsCompilationArg grew to {} bytes (two tensors = {} bytes)",
            size_of::<KernelOperandsCompilationArg>(),
            two_comp_tensors
        );
    }

    #[test]
    fn with_inputs_and_f32_scalars_stays_inline_and_reports_exact_counts() {
        use cubecl::ir::{ElemType, FloatKind};
        use cubecl::prelude::TensorArg;
        use cubecl::tile::{Dimension, TileSpec, TileTensorLaunch};
        use cubecl::zspace::{Shape, Strides};

        let tile = || {
            TileTensorLaunch::new(
                TensorArg::Alias {
                    input_pos: 0,
                    strides: Strides::from([1]),
                    shape: Shape::from([1]),
                },
                ElemType::Float(FloatKind::F32),
                1,
                TileSpec::direct(&[Dimension(0)]),
            )
        };

        let inline = KernelOperandsLaunch::with_inputs_and_f32_scalars(
            [Some(tile()), Some(tile()), None, None, None, None],
            &[1e-5],
        );
        assert!(matches!(inline.extra, ComptimeOptionArgs::None));
        assert_eq!(inline.tile_input_count_from_zero(), 2);
        assert_eq!(inline.f32_scalar_count(), 1);

        let multi_scalar = KernelOperandsLaunch::with_inputs_and_f32_scalars(
            [Some(tile()), None, None, None, None, None],
            &[1.0, 2.0, 3.0],
        );
        assert!(matches!(multi_scalar.extra, ComptimeOptionArgs::Some(_)));
        assert_eq!(multi_scalar.tile_input_count_from_zero(), 1);
        assert_eq!(multi_scalar.f32_scalar_count(), 3);

        let six_tiles = KernelOperandsLaunch::with_inputs_and_f32_scalars(
            [
                Some(tile()),
                Some(tile()),
                Some(tile()),
                Some(tile()),
                Some(tile()),
                Some(tile()),
            ],
            &[],
        );
        assert!(matches!(six_tiles.extra, ComptimeOptionArgs::Some(_)));
        assert_eq!(six_tiles.tile_input_count_from_zero(), 6);
        assert_eq!(six_tiles.f32_scalar_count(), 0);

        let gapped = KernelOperandsLaunch::with_inputs_and_f32_scalars(
            [Some(tile()), None, Some(tile()), None, None, None],
            &[],
        );
        assert_eq!(gapped.tile_input_count_from_zero(), 1);
    }
}
