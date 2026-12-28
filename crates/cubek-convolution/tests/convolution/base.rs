//! What every convolution routine computes, on the host from the same inputs the routine reads:
//! the forward pass, the gradient of its input and the gradient of its weight, of any rank, grouped
//! or not, padded unevenly or not; and the scope a test reaches a routine through.
//!
//! Tensors lie as the routines take them, `[batch, ..spatial, channels]` in and out and
//! `[out_channels, ..kernel, channels / groups]` weights, in whichever storage the case states: the
//! gaps a storage leaves hold a poison no convolution here reaches, so a read past a tensor's
//! elements, or a cell the routine never writes, shows.

use core::fmt::Debug;

use cubecl::client::Client;
use cubecl::features::TypeUsage;
use cubecl::ir::{AddressType, ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, Strides};
use cubek_convolution::components::{
    ConvSetupError, ConvolutionOperation, ConvolutionProblem, Dimensionality,
};
use cubek_convolution::{ConvolutionArgs, ConvolutionInputs, SpatialWindow, Strategy, launch_ref};
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems, MatmulSetupError};
use cubek_std::{InputBinding, MatrixLayout};
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, Written};
use half::{bf16, f16};

pub(crate) const F16: ElemType = ElemType::Float(FloatKind::F16);
pub(crate) const BF16: ElemType = ElemType::Float(FloatKind::BF16);
pub(crate) const F32: ElemType = ElemType::Float(FloatKind::F32);
pub(crate) const TF32: ElemType = ElemType::Float(FloatKind::TF32);

/// What a gap of a stored tensor holds: no convolution here reaches it.
const POISON: f32 = 99.;

/// The terms one matrix instruction sums: the `k` of the tile `Forced::instruction_tile` names.
const INSTRUCTION_DEPTH: usize = if cfg!(target_os = "macos") { 8 } else { 16 };

/// One pass of a convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass {
    /// The output, from the input and the weight, plus the bias where the case has one.
    Forward,
    /// The input's gradient, from the output's gradient and the weight.
    BackwardData,
    /// The weight's gradient, from the input and the output's gradient.
    BackwardWeight,
}

impl Pass {
    pub(crate) const ALL: [Pass; 3] = [Pass::Forward, Pass::BackwardData, Pass::BackwardWeight];
}

/// How a tensor lies in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Storage {
    /// Contiguous, channels innermost.
    Dense,
    /// Channels outermost after the batch: what a framework's `NCHW` tensor is.
    ChannelsFirst,
    /// Channels innermost, each position's channels padded to a multiple of eight, with a guard
    /// past the last batch.
    Padded,
    /// Channels outermost after the batch, each row of the innermost spatial axis padded to a
    /// multiple of eight, with a guard past the last batch.
    ChannelsFirstPadded,
    /// Channels innermost, every element two apart.
    Gapped,
    /// Channels innermost, a gap one position wide after each row of the innermost spatial axis.
    GappedRows,
    /// Contiguous, channels innermost, starting one element past its buffer's start.
    Offset,
}

/// The values a case's tensors hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Values {
    /// Sixty-fourths in `[-0.52, 0.52]`: every element holds them exactly, and an `f32`
    /// accumulator sums their products exactly, so only the output's rounding differs.
    SixtyFourths,
    /// `-1`, `0` and `1` on periods of 7, 5, 11 and 13 (input, weight, output gradient, bias),
    /// prime to every channel and tap count here, so no position or channel repeats another's
    /// values; every partial sum stays under 2048, so every accumulator sums them exactly. The
    /// routine matches the host to within [`Conv::tolerance`].
    Ramp,
    /// Every element is one, so an output is the count of products it sums.
    Ones,
    /// Sixty-fourths in `[0, 1.03]`: sums grow with the reduction, so an accumulator that is too
    /// narrow drops the products that no longer change it.
    Positive,
}

/// One convolution of `N` spatial axes: its geometry, the element it reads and writes, how its
/// tensors lie and what they hold.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Conv<const N: usize> {
    batches: usize,
    spatial: [usize; N],
    channels: usize,
    out_channels: usize,
    groups: usize,
    kernel: [usize; N],
    stride: [usize; N],
    dilation: [usize; N],
    /// At the beginning and the end of each spatial axis, a negative end leaving the last
    /// positions unread. A routine handed [`Conv::args`] is told only the beginning: the end is
    /// the output it is handed.
    padding: [(usize, isize); N],
    bias: bool,
    bias_storage: Option<Storage>,
    storage: Storage,
    out_grad_storage: Storage,
    element: ElemType,
    /// The element the inputs are contracted in.
    contracted: ElemType,
    values: Values,
}

impl<const N: usize> Conv<N> {
    /// A convolution of `element`, one batch of one channel to one, a kernel of one, unpadded: the
    /// rest is stated by the builders.
    pub(crate) fn of(element: ElemType) -> Self {
        Self {
            batches: 1,
            spatial: [1; N],
            channels: 1,
            out_channels: 1,
            groups: 1,
            kernel: [1; N],
            stride: [1; N],
            dilation: [1; N],
            padding: [(0, 0); N],
            bias: false,
            bias_storage: None,
            storage: Storage::Dense,
            out_grad_storage: Storage::Dense,
            element,
            contracted: element,
            values: Values::SixtyFourths,
        }
    }

    pub(crate) fn batches(self, batches: usize) -> Self {
        Self { batches, ..self }
    }

    pub(crate) fn spatial(self, spatial: [usize; N]) -> Self {
        Self { spatial, ..self }
    }

    pub(crate) fn channels(self, channels: usize) -> Self {
        Self { channels, ..self }
    }

    pub(crate) fn out_channels(self, out_channels: usize) -> Self {
        Self {
            out_channels,
            ..self
        }
    }

    /// The same convolution in `groups` groups, each output channel reading its group's input
    /// channels alone.
    pub(crate) fn groups(self, groups: usize) -> Self {
        Self { groups, ..self }
    }

    pub(crate) fn kernel(self, kernel: [usize; N]) -> Self {
        Self { kernel, ..self }
    }

    pub(crate) fn stride(self, stride: [usize; N]) -> Self {
        Self { stride, ..self }
    }

    pub(crate) fn dilation(self, dilation: [usize; N]) -> Self {
        Self { dilation, ..self }
    }

    /// Padded `(beginning, end)` along each spatial axis.
    pub(crate) fn padding(self, padding: [(usize, isize); N]) -> Self {
        Self { padding, ..self }
    }

    /// Padded `padding` at both ends of each spatial axis.
    pub(crate) fn padded(self, padding: [usize; N]) -> Self {
        Self {
            padding: padding.map(|side| (side, side as isize)),
            ..self
        }
    }

    /// The same convolution plus a bias, one value per output channel.
    pub(crate) fn with_bias(self) -> Self {
        Self { bias: true, ..self }
    }

    /// The bias stored as `storage`, whatever the other tensors are.
    pub(crate) fn bias_stored(self, storage: Storage) -> Self {
        Self {
            bias_storage: Some(storage),
            ..self
        }
    }

    /// Every tensor of the convolution stored as `storage`.
    pub(crate) fn stored(self, storage: Storage) -> Self {
        Self {
            storage,
            out_grad_storage: storage,
            ..self
        }
    }

    /// The output's gradient stored as `storage`, whatever the other tensors are.
    pub(crate) fn out_grad_stored(self, storage: Storage) -> Self {
        Self {
            out_grad_storage: storage,
            ..self
        }
    }

    pub(crate) fn is_contracted_in(&self, element: ElemType) -> bool {
        self.contracted == element
    }

    pub(crate) fn contracted_in(self, contracted: ElemType) -> Self {
        Self { contracted, ..self }
    }

    pub(crate) fn values(self, values: Values) -> Self {
        Self { values, ..self }
    }

    pub(crate) fn storage(&self) -> Storage {
        self.storage
    }

    pub(crate) fn element(&self) -> ElemType {
        self.element
    }

    pub(crate) fn group_count(&self) -> usize {
        self.groups
    }

    pub(crate) fn channels_count(&self) -> usize {
        self.channels
    }

    pub(crate) fn out_channels_count(&self) -> usize {
        self.out_channels
    }

    pub(crate) fn kernel_size(&self) -> [usize; N] {
        self.kernel
    }

    /// The extent of each spatial axis of the output.
    pub(crate) fn out_spatial(&self) -> [usize; N] {
        core::array::from_fn(|axis| {
            let (begin, end) = self.padding[axis];
            let reach = self.dilation[axis] * (self.kernel[axis] - 1) + 1;
            let padded = (self.spatial[axis] + begin).strict_add_signed(end);
            (padded - reach) / self.stride[axis] + 1
        })
    }

    /// What a routine is told: the stride, the beginning's padding and the dilation.
    pub(crate) fn args(&self) -> ConvolutionArgs<N> {
        ConvolutionArgs {
            stride: self.stride,
            padding: self.padding.map(|(begin, _)| begin),
            dilation: self.dilation,
        }
    }

    /// The window of each spatial axis, its padding at both ends stated.
    pub(crate) fn windows(&self) -> [SpatialWindow; N] {
        core::array::from_fn(|axis| SpatialWindow {
            stride: self.stride[axis],
            padding_start: self.padding[axis].0,
            dilation: self.dilation[axis],
            padding_end: self.padding[axis].1,
        })
    }

    pub(crate) fn input_shape(&self) -> Vec<usize> {
        [
            vec![self.batches],
            self.spatial.to_vec(),
            vec![self.channels],
        ]
        .concat()
    }

    pub(crate) fn weight_shape(&self) -> Vec<usize> {
        let per_group = self.channels / self.groups;
        [
            vec![self.out_channels],
            self.kernel.to_vec(),
            vec![per_group],
        ]
        .concat()
    }

    pub(crate) fn out_shape(&self) -> Vec<usize> {
        let out = self.out_spatial().to_vec();
        [vec![self.batches], out, vec![self.out_channels]].concat()
    }

    /// The shape of what `pass` writes.
    pub(crate) fn written_shape(&self, pass: Pass) -> Vec<usize> {
        match pass {
            Pass::Forward => self.out_shape(),
            Pass::BackwardData => self.input_shape(),
            Pass::BackwardWeight => self.weight_shape(),
        }
    }

    /// `count` values of the kind the case holds, for the tensor `role` names, as the case's
    /// element holds them.
    fn host_values(&self, count: usize, role: Role) -> Vec<f32> {
        let (seed, period) = match role {
            Role::Input => (3, 7),
            Role::Weight => (23, 5),
            Role::OutGrad => (41, 11),
            Role::Bias => (53, 13),
        };
        (0..count)
            .map(|i| match self.values {
                Values::SixtyFourths => ((i * 17 + seed) % 67) as f32 / 64. - 33. / 64.,
                Values::Ramp => ((i % period) % 3) as f32 - 1.,
                Values::Ones => 1.,
                Values::Positive => ((i * 17 + seed) % 67) as f32 / 64.,
            })
            .map(|value| match self.element {
                F16 => f16::from_f32(value).to_f32(),
                BF16 => bf16::from_f32(value).to_f32(),
                _ => value,
            })
            .collect()
    }

    pub(crate) fn input(&self) -> Vec<f32> {
        self.host_values(self.input_shape().iter().product(), Role::Input)
    }

    pub(crate) fn weight(&self) -> Vec<f32> {
        self.host_values(self.weight_shape().iter().product(), Role::Weight)
    }

    pub(crate) fn out_grad(&self) -> Vec<f32> {
        self.host_values(self.out_shape().iter().product(), Role::OutGrad)
    }

    pub(crate) fn bias_values(&self) -> Vec<f32> {
        self.host_values(self.out_channels, Role::Bias)
    }

    /// The three passes on the host, in `f64`, by walking every window of the forward pass once:
    /// the output, the input's gradient and the weight's gradient, each row-major.
    fn passes(&self) -> [Vec<f64>; 3] {
        let (input, weight, out_grad) = (self.input(), self.weight(), self.out_grad());
        let out_spatial = self.out_spatial();
        let taps: usize = self.kernel.iter().product();
        let per_group = self.channels / self.groups;
        let out_per_group = self.out_channels / self.groups;
        let mut out = vec![0.0f64; out_grad.len()];
        let mut in_grad = vec![0.0f64; input.len()];
        let mut weight_grad = vec![0.0f64; weight.len()];
        for (at, y) in out.iter_mut().enumerate() {
            let co = at % self.out_channels;
            let group = co / out_per_group;
            let mut batch = at / self.out_channels;
            let mut position = [0; N];
            for axis in (0..N).rev() {
                position[axis] = batch % out_spatial[axis];
                batch /= out_spatial[axis];
            }
            for tap in 0..taps {
                let mut rest = tap;
                let mut read = [0; N];
                let mut inside = true;
                for axis in (0..N).rev() {
                    let k = rest % self.kernel[axis];
                    rest /= self.kernel[axis];
                    let p = (position[axis] * self.stride[axis] + k * self.dilation[axis]) as isize
                        - self.padding[axis].0 as isize;
                    inside &= p >= 0 && p < self.spatial[axis] as isize;
                    read[axis] = p.max(0) as usize;
                }
                if !inside {
                    continue;
                }
                let mut pixel = batch;
                for (&extent, &at) in self.spatial.iter().zip(&read) {
                    pixel = pixel * extent + at;
                }
                for ci in 0..per_group {
                    let xi = pixel * self.channels + group * per_group + ci;
                    let wi = (co * taps + tap) * per_group + ci;
                    *y += input[xi] as f64 * weight[wi] as f64;
                    in_grad[xi] += out_grad[at] as f64 * weight[wi] as f64;
                    weight_grad[wi] += out_grad[at] as f64 * input[xi] as f64;
                }
            }
        }
        if self.bias {
            let bias = self.bias_values();
            for (at, y) in out.iter_mut().enumerate() {
                *y += bias[at % self.out_channels] as f64;
            }
        }
        [out, in_grad, weight_grad]
    }

    /// What `pass` writes, on the host.
    pub(crate) fn reference(&self, pass: Pass) -> HostData {
        let [out, in_grad, weight_grad] = self.passes();
        let written = match pass {
            Pass::Forward => out,
            Pass::BackwardData => in_grad,
            Pass::BackwardWeight => weight_grad,
        };
        let values = written.into_iter().map(|value| value as f32).collect();
        HostData::row_major(
            HostDataVec::F32(values),
            Shape::from(self.written_shape(pass)),
        )
    }

    /// The most terms one element of `pass` sums: masked taps are counted.
    fn term_count(&self, pass: Pass) -> usize {
        let taps: usize = self.kernel.iter().product();
        let positions: usize = self.out_spatial().iter().product();
        match pass {
            Pass::Forward => self.channels / self.groups * taps,
            Pass::BackwardData => self.out_channels / self.groups * taps,
            Pass::BackwardWeight => self.batches * positions,
        }
    }

    /// A matrix instruction may round a sum whose partial sums cancel, once per instruction.
    /// Otherwise exact where the element holds the result, else the output element's rounding.
    pub(crate) fn tolerance(&self, pass: Pass) -> f32 {
        let terms = self.term_count(pass);
        match (self.values, self.element) {
            (Values::Ones, _) => 0.,
            (Values::Ramp, _) => {
                f32::EPSILON * terms as f32 * terms.div_ceil(INSTRUCTION_DEPTH) as f32
            }
            (_, F16) => 2e-3,
            (_, BF16) => 1.6e-2,
            _ => 2e-4,
        }
    }

    /// The largest error the comparison lets pass at `tolerance`, which it scales by the expected
    /// value where that exceeds one.
    fn allowance(&self, pass: Pass, tolerance: f32) -> f32 {
        let peak = (self.reference(pass).iter_indexed_f32())
            .fold(1f32, |peak, (_, value)| peak.max(value.abs()));
        tolerance * peak
    }

    /// `values`, logically row-major in `shape`, uploaded as `storage` lays them, its gaps poisoned.
    pub(crate) fn store(
        &self,
        client: &Client,
        shape: &[usize],
        values: &[f32],
        storage: Storage,
    ) -> TensorHandle {
        let rank = shape.len();
        let order: Vec<usize> = match storage {
            Storage::ChannelsFirst | Storage::ChannelsFirstPadded if rank > 2 => {
                [vec![0, rank - 1], (1..rank - 1).collect()].concat()
            }
            _ => (0..rank).collect(),
        };
        let mut strides = vec![0; rank];
        let mut size = match storage {
            Storage::Gapped => 2,
            _ => 1,
        };
        let padded = matches!(storage, Storage::Padded | Storage::ChannelsFirstPadded) && rank > 1;
        for &axis in order.iter().rev() {
            strides[axis] = size;
            size *= shape[axis];
            if padded && Some(&axis) == order.last() {
                size = size.next_multiple_of(8);
            }
            size += match storage {
                Storage::GappedRows if rank > 2 && axis == rank - 2 => strides[axis],
                _ => 0,
            };
        }
        if padded {
            size += strides[0];
        }
        let lead = usize::from(storage == Storage::Offset);
        let mut data = vec![POISON; lead + size];
        for (index, value) in values.iter().enumerate() {
            let mut rest = index;
            let mut offset = 0;
            for axis in (0..rank).rev() {
                offset += rest % shape[axis] * strides[axis];
                rest /= shape[axis];
            }
            data[lead + offset] = *value;
        }
        let bytes = match self.element {
            F16 => {
                f16::as_bytes(&data.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>()).to_vec()
            }
            BF16 => bf16::as_bytes(&data.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>())
                .to_vec(),
            _ => f32::as_bytes(&data).to_vec(),
        };
        let handle = client.create_from_slice(&bytes);
        let handle = match storage {
            Storage::Offset => handle.offset_start(self.element.size() as u64),
            _ => handle,
        };
        TensorHandle::new(
            handle,
            Shape::from(shape.to_vec()),
            Strides::new(&strides),
            self.element,
        )
    }

    /// Every tensor a pass of this convolution reads or writes, uploaded.
    pub(crate) fn tensors(&self, client: &Client, pass: Pass) -> ConvTensors {
        let written_shape = self.written_shape(pass);
        let poison = vec![POISON; written_shape.iter().product()];
        ConvTensors {
            input: self.store(client, &self.input_shape(), &self.input(), self.storage),
            weight: self.store(client, &self.weight_shape(), &self.weight(), self.storage),
            // A bias beside channels-first tensors is a strided view, its gaps poisoned.
            bias: self.bias.then(|| {
                let storage = self.bias_storage.unwrap_or(match self.storage {
                    Storage::Dense | Storage::Padded => Storage::Dense,
                    _ => Storage::Gapped,
                });
                self.store(client, &[self.out_channels], &self.bias_values(), storage)
            }),
            out_grad: self.store(
                client,
                &self.out_shape(),
                &self.out_grad(),
                self.out_grad_storage,
            ),
            written: self.store(client, &written_shape, &poison, self.storage),
        }
    }

    /// `written` with the gap after each of its rows as one more position, so that a write into a
    /// gap shows.
    fn with_row_gaps(&self, written: TensorHandle) -> TensorHandle {
        let mut shape = written.shape().clone();
        if self.storage == Storage::GappedRows {
            shape[N] += 1;
        }
        let strides = written.strides().clone();
        TensorHandle::new(written.handle, shape, strides, self.element)
    }

    /// The problem the multi-level routines plan `pass` as, its operands the tensors given.
    pub(crate) fn problem(&self, pass: Pass, tensors: &ConvTensors) -> ConvolutionProblem {
        let batches = self.batches;
        let taps: usize = self.kernel.iter().product();
        let in_positions: usize = self.spatial.iter().product();
        let out_positions: usize = self.out_spatial().iter().product();
        let (m, n, k, lhs, rhs, operation, padded_channels) = match pass {
            Pass::Forward => (
                batches * out_positions,
                self.out_channels,
                taps * self.channels,
                (MatrixLayout::RowMajor, None),
                (MatrixLayout::ColMajor, None),
                ConvolutionOperation::Forward,
                self.channels,
            ),
            Pass::BackwardData => (
                batches * in_positions,
                self.channels,
                self.out_channels * taps,
                (MatrixLayout::RowMajor, Some(&tensors.out_grad)),
                (MatrixLayout::RowMajor, Some(&tensors.weight)),
                ConvolutionOperation::BackwardData,
                self.out_channels,
            ),
            Pass::BackwardWeight => (
                self.out_channels,
                self.channels * taps,
                batches * out_positions,
                (MatrixLayout::ColMajor, Some(&tensors.input)),
                (MatrixLayout::RowMajor, Some(&tensors.out_grad)),
                ConvolutionOperation::BackwardWeight,
                self.channels,
            ),
        };
        let strides = |(layout, tensor): (MatrixLayout, Option<&TensorHandle>),
                       dims: [usize; 2]| {
            tensor.map_or_else(
                || layout.to_strides(&dims),
                |tensor| tensor.strides().clone(),
            )
        };
        ConvolutionProblem {
            m,
            n,
            k,
            lhs_strides: strides(lhs, [m, k]),
            rhs_strides: strides(rhs, [k, n]),
            lhs_layout: lhs.0,
            rhs_layout: rhs.0,
            kernel_size: self.kernel.iter().map(|&k| k as u32).collect(),
            stride: self.stride.iter().map(|&s| s as u32).collect(),
            padding: self
                .padding
                .iter()
                .map(|&(begin, _)| begin as i32)
                .collect(),
            dilation: self.dilation.iter().map(|&d| d as u32).collect(),
            batches,
            in_shape: Shape::from(self.spatial.to_vec()),
            channels: self.channels,
            out_channels: self.out_channels,
            padded_channels,
            out_shape: Shape::from(self.out_spatial().to_vec()),
            dimensionality: Self::dimensionality(),
            operation,
            global_dtypes: self.global_elems(),
            address_type: AddressType::U32,
        }
    }

    pub(crate) fn dimensionality() -> Dimensionality {
        match N {
            1 => Dimensionality::Dim1,
            2 => Dimensionality::Dim2,
            3 => Dimensionality::Dim3,
            _ => panic!("a convolution has one to three spatial axes, not {N}"),
        }
    }

    pub(crate) fn global_elems(&self) -> MatmulGlobalElems {
        MatmulGlobalElems {
            lhs: self.element,
            rhs: self.element,
            out: self.element,
        }
    }

    /// The elements a routine planned on the matmul reads and sums at.
    pub(crate) fn matmul_elems(&self) -> MatmulElems {
        MatmulElems {
            lhs_register: self.contracted,
            rhs_register: self.contracted,
            ..MatmulElems::from_globals(&self.global_elems())
        }
    }
}

/// Which tensor a case's values are for.
#[derive(Debug, Clone, Copy)]
enum Role {
    Input,
    Weight,
    OutGrad,
    Bias,
}

/// Every tensor a pass reads, and the one it writes, poisoned.
pub(crate) struct ConvTensors {
    pub input: TensorHandle,
    pub weight: TensorHandle,
    pub bias: Option<TensorHandle>,
    pub out_grad: TensorHandle,
    pub written: TensorHandle,
}

/// A convolution routine, launched on one pass of a case.
pub(crate) trait ConvRoutine<const N: usize>: Debug {
    /// Launch `pass` of `conv` on `tensors`, writing `tensors.written`.
    ///
    /// # Errors
    ///
    /// Why the routine runs no such pass.
    fn launch(
        &self,
        client: &Client,
        conv: &Conv<N>,
        pass: Pass,
        tensors: &ConvTensors,
    ) -> Result<(), ConvSetupError>;
}

/// Which declines a scope may answer a case with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Declines {
    /// None: the routine serves every case it is given.
    Never,
    /// Its own, where the device runs no such pass.
    AsItStates,
}

/// One pass of one convolution.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConvCase<const N: usize> {
    pub conv: Conv<N>,
    pub pass: Pass,
}

/// A convolution routine against the host's passes, on convolutions of `N` spatial axes.
pub(crate) struct Convolves<R, const N: usize> {
    routine: R,
    declines: Declines,
}

impl<R, const N: usize> Convolves<R, N> {
    pub(crate) fn new(routine: R, declines: Declines) -> Self {
        Self { routine, declines }
    }

    /// Each of `passes` of each of `convs`.
    pub(crate) fn at(&self, passes: &[Pass], convs: &[Conv<N>]) -> Vec<ConvCase<N>> {
        convs
            .iter()
            .flat_map(|&conv| passes.iter().map(move |&pass| ConvCase { conv, pass }))
            .collect()
    }
}

impl<R: ConvRoutine<N>, const N: usize> ScopeChecker for Convolves<R, N> {
    type Case = ConvCase<N>;

    /// # Panics
    ///
    /// Where a routine that declines nothing refuses a case.
    fn launch(&self, client: &Client, case: &ConvCase<N>) -> Result<Vec<Written>, Decline> {
        let usage = client.properties().features.type_usage(case.conv.element);
        if !usage.contains(TypeUsage::Arithmetic) {
            return Err(Decline::Unserved {
                why: "the device does no arithmetic in the element",
            });
        }
        let tensors = case.conv.tensors(client, case.pass);
        match (
            self.routine.launch(client, &case.conv, case.pass, &tensors),
            self.declines,
        ) {
            (Ok(()), _) => Ok(vec![Written {
                name: "written",
                tensor: case.conv.with_row_gaps(tensors.written),
                host: HostDataType::F32,
            }]),
            (Err(ConvSetupError::Matmul(MatmulSetupError::Broken(broken))), _) => Err(broken),
            (Err(_), Declines::AsItStates) => Err(Decline::Unserved {
                why: "the routine runs no such pass on this device",
            }),
            (Err(why), Declines::Never) => {
                panic!("{:?} refused {case:?}: {why:?}", self.routine)
            }
        }
    }

    fn reference(&self, case: &ConvCase<N>) -> Vec<HostData> {
        let reference = case.conv.reference(case.pass);
        vec![match case.conv.storage {
            Storage::GappedRows => poison_row_gaps(&reference),
            _ => reference,
        }]
    }

    /// # Panics
    ///
    /// Where a Ramp case's tolerance, scaled by its largest expected value as the comparison
    /// does, reaches half a term: a wrong index or mask could then pass.
    fn tolerance(&self, case: &ConvCase<N>) -> f32 {
        let tolerance = case.conv.tolerance(case.pass);
        assert!(
            case.conv.values != Values::Ramp || case.conv.allowance(case.pass, tolerance) < 0.5,
            "{case:?} allows an error of half a term"
        );
        tolerance
    }
}

/// `reference` with one more position at the end of each of its rows, holding the poison.
fn poison_row_gaps(reference: &HostData) -> HostData {
    let mut shape = reference.shape.clone();
    let rank = shape.len();
    let (columns, channels) = (shape[rank - 2], shape[rank - 1]);
    shape[rank - 2] += 1;
    let values: Vec<f32> = (reference.iter_indexed_f32())
        .map(|(_, value)| value)
        .collect();
    let gapped = (values.chunks(columns * channels))
        .flat_map(|row| row.iter().copied().chain(vec![POISON; channels]))
        .collect();
    HostData::row_major(HostDataVec::F32(gapped), shape)
}

/// A public [`Strategy`] reached through [`launch_ref`], as burn reaches it, on every pass.
#[derive(Debug)]
pub(crate) struct ByStrategy(pub Strategy);

impl<const N: usize> ConvRoutine<N> for ByStrategy {
    fn launch(
        &self,
        client: &Client,
        conv: &Conv<N>,
        pass: Pass,
        tensors: &ConvTensors,
    ) -> Result<(), ConvSetupError> {
        launch_ref(
            &self.0,
            client,
            tensors.inputs(conv, pass),
            conv.args(),
            conv.matmul_elems(),
        )
    }
}

impl ConvTensors {
    /// The bindings `pass` reads and writes, as [`launch_ref`] takes them.
    pub(crate) fn inputs<const N: usize>(&self, conv: &Conv<N>, pass: Pass) -> ConvolutionInputs {
        let read =
            |tensor: &TensorHandle| InputBinding::new(tensor.clone().binding(), conv.element);
        let written = self.written.clone().binding();
        match pass {
            Pass::Forward => ConvolutionInputs::Forward {
                input: read(&self.input),
                weight: read(&self.weight),
                bias: self.bias.as_ref().map(read),
                out: written,
            },
            Pass::BackwardData => ConvolutionInputs::BackwardData {
                out_grad: read(&self.out_grad),
                weights: read(&self.weight),
                in_grad: written,
            },
            Pass::BackwardWeight => ConvolutionInputs::BackwardWeight {
                input: read(&self.input),
                out_grad: read(&self.out_grad),
                weight_grad: written,
            },
        }
    }
}
