//! The conversion of `f32` inputs as they are staged, on a device: to `f16`, which stands in for
//! tf32 where the device lacks it.

use super::*;
use crate::components::ConvolutionOperation::{self, BackwardData, BackwardWeight, Forward};
use crate::eval::benchmarks::settings;
use crate::kernels::tiled::{
    ConvDecline, ConvProblem, ConvRoutine, ConvTensors, CubeStagedConvSettings,
};
use crate::launch::SpatialWindow;
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, Strides};
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek_microkernel::matmul::MatmulOperands;
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernel;
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::{Grid, Routine};
use cubek_std::{Hardware, InputBinding};
use cubek_test_utils::{HostData, HostDataType, TestOutcome, assert_equals_approx};
use half::f16;

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);

/// How the inputs lie in their buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    Dense,
    /// Dense from the buffer's second element on.
    Offset,
    ChannelsFirst,
}

/// `values` of `shape`, stored in `element` as `layout` says.
fn stored(
    client: &Client,
    shape: [usize; 4],
    values: &[f32],
    element: ElemType,
    layout: Layout,
) -> TensorHandle {
    let [batches, rows, columns, channels] = shape;
    let strides = match layout {
        Layout::ChannelsFirst => [channels * rows * columns, columns, 1, rows * columns],
        _ => [rows * columns * channels, columns * channels, channels, 1],
    };
    let lead = usize::from(layout == Layout::Offset);
    let mut data = vec![f32::NAN; lead + batches * rows * columns * channels];
    for (index, value) in values.iter().enumerate() {
        let (mut rest, mut cell) = (index, lead);
        for axis in (0..shape.len()).rev() {
            cell += rest % shape[axis] * strides[axis];
            rest /= shape[axis];
        }
        data[cell] = *value;
    }
    let halves: Vec<f16> = data.iter().copied().map(f16::from_f32).collect();
    let bytes: &[u8] = match element {
        F16 => bytemuck::cast_slice(&halves),
        _ => bytemuck::cast_slice(&data),
    };
    let handle = client
        .create_from_slice(bytes)
        .offset_start((lead * element.size()) as u64);
    TensorHandle::new(
        handle,
        Shape::from(shape.to_vec()),
        Strides::new(&strides),
        element,
    )
}

/// The shapes of a convolution's operands, and the window they agree under.
#[derive(Debug)]
struct Shapes {
    operation: ConvolutionOperation,
    window: SpatialWindow,
    input: [usize; 4],
    rhs: [usize; 4],
    out: [usize; 4],
}

impl Shapes {
    /// Whole numbers every sum stays exact in, and the output they are written to.
    fn tensors(
        &self,
        client: &Client,
        inputs: ElemType,
        layout: Layout,
    ) -> (ConvTensors, TensorHandle) {
        let whole = |shape: [usize; 4], modulo: usize| {
            let cells = shape.iter().product::<usize>();
            let values: Vec<f32> = (0..cells).map(|i| (i % modulo) as f32 - 3.0).collect();
            let tensor = stored(client, shape, &values, inputs, layout);
            InputBinding::new(tensor.binding(), inputs)
        };
        let (input, rhs) = (whole(self.input, 7), whole(self.rhs, 5));
        let written = TensorHandle::empty(client, self.out.to_vec(), F32);
        let out = written.clone().binding();
        let window = [self.window; 2];
        let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: inputs,
            rhs: inputs,
            out: F32,
        });
        let tensors = match self.operation {
            BackwardData => ConvTensors::backward_data(client, input, rhs, out, &window, dtypes),
            BackwardWeight => {
                ConvTensors::backward_weight(client, input, rhs, out, &window, dtypes)
            }
            _ => ConvTensors::forward(client, input, rhs, None, out, &window, dtypes),
        };
        (tensors.expect("the shapes agree"), written)
    }

    /// What the convolution writes from inputs stored in `inputs`, converted where `converted`
    /// says.
    ///
    /// # Errors
    ///
    /// What the routine declines the setting for.
    fn written(
        &self,
        inputs: ElemType,
        converted: Option<ElemType>,
        layout: Layout,
    ) -> Result<HostData, Decline> {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let (tensors, written) = self.tensors(&client, inputs, layout);
        let problem = tensors.problem();
        let settings = settings::F2X2_P2X2_T16;
        let (blueprint, grid) = match converted {
            None => CubeStagedConvRoutine::prepare(&hw, &problem, &settings),
            Some(element) => converting(&hw, &problem, &settings, element),
        }?;
        assert_eq!(
            CubeStagedConvRoutine::converts_inputs(&blueprint),
            converted.is_some()
        );
        let launch = CubeStagedConvRoutine::bind_prepared(&problem, tensors, (blueprint, &grid))
            .expect("a prepared launch binds");
        CubeStagedConvRoutine::dispatch(launch);
        let host = HostData::from_tensor_handle(&client, written, HostDataType::F32);
        Ok(host)
    }

    /// The skip of a device `why` says offers no instruction for the setting.
    fn unoffered(&self, why: Decline) -> TestOutcome {
        let skipped = [
            ConvDecline::InstructionUnoffered,
            ConvDecline::RowsNotPicked,
        ];
        assert!(
            skipped.map(Decline::from).contains(&why),
            "the setting serves this problem: {why}"
        );
        TestOutcome::refused(self, &why)
    }

    /// Inputs converted to `f16` give what the same values stored in `f16` give.
    fn check(self, layout: Layout) {
        let exact = match self.written(F16, None, Layout::Dense) {
            Ok(exact) => exact,
            Err(why) => return self.unoffered(why).enforce(),
        };
        let converted = self
            .written(F32, Some(F16), layout)
            .expect("the instruction serves the converted inputs too");
        TestOutcome::Validated(assert_equals_approx(&converted, &exact, 0.0)).enforce();
    }
}

/// `problem` prepared to convert its inputs to `element`, which no caller can ask for but tf32.
fn converting(
    hw: &Hardware,
    problem: &ConvProblem,
    settings: &CubeStagedConvSettings,
    element: ElemType,
) -> Result<(CubeStagedConvBlueprint, Grid), Decline> {
    let item = problem.work_item().read_as(element);
    let plane = PlaneFragmentMatmulMicrokernel::candidates(hw, &item, &settings.microkernel.plane)
        .find(|plane| plane.instruction().shape()[0].1 == settings.rows.get())
        .ok_or(ConvDecline::InstructionUnoffered)?;
    let reads = MatmulOperands::inputs_at(element);
    CubeStagedConvRoutine::prepare_on(hw, problem, settings, plane, reads)
}

#[test]
fn a_forward_converts_its_inputs() {
    Shapes {
        operation: Forward,
        window: padded_by_one(1),
        input: [2, 9, 9, 64],
        rhs: [64, 3, 3, 64],
        out: [2, 9, 9, 64],
    }
    .check(Layout::Dense);
}

#[test]
fn a_strided_forward_converts_its_inputs() {
    Shapes {
        operation: Forward,
        window: padded_by_one(2),
        input: [2, 12, 15, 64],
        rhs: [32, 3, 3, 64],
        out: [2, 6, 8, 32],
    }
    .check(Layout::Dense);
}

#[test]
fn a_forward_of_overhanging_channels_converts_its_inputs() {
    Shapes {
        operation: Forward,
        window: padded_by_one(1),
        input: [2, 9, 9, 12],
        rhs: [10, 3, 3, 12],
        out: [2, 9, 9, 10],
    }
    .check(Layout::Dense);
}

/// Two groups, which the channels of the weight state.
#[test]
fn a_grouped_forward_converts_its_inputs() {
    Shapes {
        operation: Forward,
        window: padded_by_one(1),
        input: [2, 9, 9, 64],
        rhs: [64, 3, 3, 32],
        out: [2, 9, 9, 64],
    }
    .check(Layout::Dense);
}

#[test]
fn a_weight_gradient_converts_its_inputs() {
    Shapes {
        operation: BackwardWeight,
        window: padded_by_one(1),
        input: [2, 4, 12, 64],
        rhs: [2, 4, 12, 64],
        out: [64, 3, 3, 64],
    }
    .check(Layout::Dense);
}

#[test]
fn a_strided_data_gradient_converts_its_inputs() {
    Shapes {
        operation: BackwardData,
        window: padded_by_one(2),
        input: [2, 7, 6, 32],
        rhs: [32, 3, 3, 64],
        out: [2, 13, 11, 64],
    }
    .check(Layout::Dense);
}

#[test]
fn an_offset_forward_converts_its_inputs() {
    odd_map().check(Layout::Offset);
}

#[test]
fn a_channels_first_forward_converts_its_inputs() {
    odd_map().check(Layout::ChannelsFirst);
}

/// Windows laid end to end, the last reaching past the input by its end padding alone.
#[test]
fn a_forward_of_windows_end_to_end_converts_its_inputs() {
    Shapes {
        operation: Forward,
        window: END_TO_END,
        input: [2, 61, 61, 64],
        rhs: [32, 4, 4, 64],
        out: [2, 16, 16, 32],
    }
    .check(Layout::Dense);
}

#[test]
fn a_weight_gradient_of_windows_end_to_end_converts_its_inputs() {
    Shapes {
        operation: BackwardWeight,
        window: END_TO_END,
        input: [2, 61, 61, 64],
        rhs: [2, 16, 16, 32],
        out: [32, 4, 4, 64],
    }
    .check(Layout::Dense);
}

/// Four taps every four positions, over an input three positions short of whole windows.
const END_TO_END: SpatialWindow = SpatialWindow {
    stride: 4,
    padding_start: 0,
    dilation: 1,
    padding_end: 3,
};

fn padded_by_one(stride: usize) -> SpatialWindow {
    SpatialWindow {
        stride,
        padding_start: 1,
        dilation: 1,
        padding_end: 1,
    }
}

fn odd_map() -> Shapes {
    Shapes {
        operation: Forward,
        window: padded_by_one(1),
        input: [2, 6, 7, 64],
        rhs: [32, 3, 3, 64],
        out: [2, 6, 7, 32],
    }
}
