//! Dynamically typed raw tensor launch argument ([`RawTensor`], [`RawTensorLaunch`]) carrying a
//! [`TensorArg`] together with its [`ElemType`] and vector width without adding element type
//! parameters to composition kernels.

use std::marker::PhantomData;

use cubecl::frontend::buffer_len::expand_buffer_length_native;
use cubecl::frontend::{
    AsMutExpand, AsRefExpand, BufferCompilationArg, CubeDebug, ExpandTypeClone, IntoExpand,
    OwnedTensor, PlaceExpand, TensorExpand, TensorMeta, TensorMetaCompilationArg, TensorMetaExpand,
    TensorMetaLaunch, slice,
};
use cubecl::ir::Scope;
use cubecl::ir::pliron::value::Value;
use cubecl::ir::types::VectorType;
use cubecl::{self as cubecl, cube, prelude::*};

/// Runtime launch payload for a [`RawTensor`].
///
/// # Assumptions
///
/// - `vector_size >= 1`.
pub struct RawTensorLaunch {
    /// Underlying tensor argument (handle or alias).
    pub tensor: TensorArg,
    /// Scalar element type stored in the buffer.
    pub elem: ElemType,
    /// Vector width in scalar elements per line (`1` for unvectorized tensors).
    pub vector_size: usize,
}

impl RawTensorLaunch {
    /// Wraps a scalar (`vector_size == 1`) tensor argument carrying `elem`.
    pub fn scalar(tensor: TensorArg, elem: ElemType) -> Self {
        Self {
            tensor,
            elem,
            vector_size: 1,
        }
    }

    /// Wraps a vectorized tensor argument carrying `elem` lines of `vector_size` scalars.
    pub fn vectorized(tensor: TensorArg, elem: ElemType, vector_size: usize) -> Self {
        Self {
            tensor,
            elem,
            vector_size,
        }
    }

    /// Wraps a scalar `u32` tensor argument.
    pub fn u32(tensor: TensorArg) -> Self {
        Self::scalar(tensor, ElemType::UInt(cubecl::ir::UIntKind::U32))
    }

    /// Wraps a scalar `f32` tensor argument.
    pub fn f32(tensor: TensorArg) -> Self {
        Self::scalar(tensor, ElemType::Float(cubecl::ir::FloatKind::F32))
    }

    /// Returns the [`AddressType`] required to address every element of this tensor without 32-bit
    /// overflow.
    pub fn required_address_type(&self) -> AddressType {
        let max_offset = self
            .tensor
            .shape()
            .iter()
            .zip(self.tensor.strides().iter())
            .fold(1usize, |acc, (&dim, &stride)| {
                acc.saturating_add(dim.saturating_sub(1).saturating_mul(stride))
            });
        let span = max_offset.max(self.tensor.size());
        AddressType::from_len(span.saturating_mul(self.elem.size().max(1)))
    }
}

impl RawTensorLaunch {
    /// Returns the widest [`AddressType`] required by any present raw tensor launch slot.
    pub(crate) fn max_address_type(slots: &[&ComptimeOptionArgs<RawTensor>]) -> AddressType {
        slots
            .iter()
            .filter_map(|slot| crate::launch::operands::KernelOperandsLaunch::option_ref(slot))
            .map(Self::required_address_type)
            .max()
            .unwrap_or(AddressType::U32)
    }
}

/// Compile-time specialization key for a [`RawTensor`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RawTensorCompilationArg {
    /// Shape/stride/length metadata compilation key.
    pub meta: TensorMetaCompilationArg,
    /// Buffer binding (fresh or inplace alias).
    pub buffer: BufferCompilationArg,
    /// Scalar element type stored in the buffer.
    pub elem: ElemType,
    /// Vector width in scalar elements per line.
    pub vector_size: usize,
    /// Number of logical dimensions of the tensor.
    pub rank: usize,
    /// Whether the tensor has contiguous row-major strides.
    pub is_contiguous: bool,
}

/// Kernel-side handle for a dynamically typed raw tensor.
pub struct RawTensor {
    _marker: PhantomData<()>,
}

/// Expanded IR representation of a [`RawTensor`].
#[derive(Clone)]
pub struct RawTensorExpand {
    meta: TensorMetaExpand,
    buffer: Value,
    elem: ElemType,
    vector_size: usize,
    rank: usize,
    is_contiguous: bool,
}

impl CubeType for RawTensor {
    type ExpandType = RawTensorExpand;
}

impl CubeDebug for RawTensorExpand {}

impl IntoExpand for RawTensorExpand {
    type Expand = Self;
    fn into_expand(self, _: &Scope) -> Self {
        self
    }
}

impl ExpandTypeClone for RawTensorExpand {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl PlaceExpand for RawTensorExpand {
    fn create_mut_place(self, _: &Scope) -> Self {
        self
    }
    fn read_place(self, _: &Scope) -> Self {
        self
    }
}

impl AsRefExpand for RawTensorExpand {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}

impl AsMutExpand for RawTensorExpand {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}

impl LaunchArg for RawTensor {
    type RuntimeArg = RawTensorLaunch;
    type CompilationArg = RawTensorCompilationArg;

    fn register(arg: Self::RuntimeArg, launcher: &mut KernelLauncher) -> Self::CompilationArg {
        let rank = arg.tensor.shape().len();
        let is_contiguous =
            cubecl::std::tensor::is_contiguous(arg.tensor.shape(), arg.tensor.strides());
        let len = arg.tensor.size() / arg.vector_size;
        let meta_arg = TensorMetaLaunch::new(len, rank);
        let line_size = arg.elem.size() * arg.vector_size;
        let buffer = match &arg.tensor {
            TensorArg::Handle { .. } => BufferCompilationArg { inplace: None },
            TensorArg::Alias { input_pos, .. } => BufferCompilationArg {
                inplace: Some(*input_pos),
            },
        };
        launcher.register_tensor(arg.tensor, line_size);
        let meta = TensorMeta::register(meta_arg, launcher);
        RawTensorCompilationArg {
            meta,
            buffer,
            elem: arg.elem,
            vector_size: arg.vector_size,
            rank,
            is_contiguous,
        }
    }

    fn expand(arg: &Self::CompilationArg, builder: &mut KernelBuilder) -> RawTensorExpand {
        let buffer = match arg.buffer.inplace {
            Some(id) => builder.inplace(id),
            None => {
                let scope = &builder.scope;
                let held = arg.elem.to_type(scope.ctx());
                let line = match arg.vector_size {
                    1 => held,
                    width => VectorType::get(scope.ctx(), held, width).into(),
                };
                builder.tensor(line)
            }
        };
        let meta = TensorMeta::expand(&arg.meta, builder);
        RawTensorExpand {
            meta,
            buffer,
            elem: arg.elem,
            vector_size: arg.vector_size,
            rank: arg.rank,
            is_contiguous: arg.is_contiguous,
        }
    }
}

#[cube]
impl RawTensor {
    /// Returns the compile-time scalar [`ElemType`] of this tensor.
    pub fn element(&self) -> comptime_type!(ElemType) {
        intrinsic!(|_| self.elem)
    }

    /// Returns the compile-time vector width in scalar elements per line of this tensor.
    pub fn vector_size(&self) -> comptime_type!(usize) {
        intrinsic!(|_| self.vector_size)
    }

    /// Returns the compile-time rank of this tensor.
    pub fn rank(&self) -> comptime_type!(usize) {
        intrinsic!(|_| self.rank)
    }

    /// Returns whether this tensor has contiguous row-major strides at compile time.
    pub fn is_contiguous(&self) -> comptime_type!(bool) {
        intrinsic!(|_| self.is_contiguous)
    }

    /// Reinterprets this tensor as a read-only [`Tensor`] of `C`.
    ///
    /// # Assumptions
    ///
    /// - The runtime buffer was registered with the exact element type and vector width of `C`.
    pub fn as_tensor<C: CubePrimitive>(&self) -> &Tensor<C> {
        intrinsic!(|scope| {
            let len = expand_buffer_length_native(scope, self.buffer);
            let lines = slice::from_raw_parts::<C>(
                scope,
                self.buffer,
                0usize.into_expand(scope),
                len.into(),
            );
            scope.create_kernel_ref(TensorExpand::__expand_from_parts(self.meta, lines))
        })
    }

    /// Reinterprets this tensor as an [`OwnedTensor`] of `C` for mutable tensor writes.
    ///
    /// # Assumptions
    ///
    /// - The runtime buffer was registered with the exact element type and vector width of `C`
    ///   through a `&mut` kernel parameter.
    pub fn as_owned<C: CubePrimitive>(&mut self) -> OwnedTensor<C> {
        self.as_owned_read::<C>()
    }
}

#[cube]
impl RawTensor {
    /// Reinterprets this tensor as an [`OwnedTensor`] of `C` a struct can hold, for reads only.
    ///
    /// # Assumptions
    ///
    /// - The runtime buffer was registered with the exact element type and vector width of `C`.
    /// - Nothing is written through the result.
    pub(crate) fn as_owned_read<C: CubePrimitive>(&self) -> OwnedTensor<C> {
        intrinsic!(|scope| {
            let len = expand_buffer_length_native(scope, self.buffer);
            let lines = slice::from_raw_parts::<C>(
                scope,
                self.buffer,
                0usize.into_expand(scope),
                len.into(),
            );
            OwnedTensor::__expand_from_parts(scope, self.meta, lines.expand.into())
        })
    }
}
