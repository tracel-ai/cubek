//! The three passes of a window padded before its input's start alone, against the host's.

use cubecl::client::Client;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_convolution::kernels::tiled::{ConvDecline, ConvRoutineKind, ConvTensors};
use cubek_convolution::{ConvolutionInputs, EndPadding, SpatialWindow};
use cubek_std::routine::ROUTINE_LISTS_NO_SETTING;
use cubek_std::{Hardware, InputBinding};
use cubek_test_utils::{HostData, HostDataType};

use crate::convolution::{Conv, F16, Storage};

const BATCH: usize = 2;
const LEN: usize = 37;
const TAPS: usize = 3;
const DILATION: usize = 2;
const CHANNELS: usize = 64;
const FILTERS: usize = 32;
const PAD: usize = (TAPS - 1) * DILATION;

const WINDOW: [SpatialWindow; 1] = [SpatialWindow {
    stride: 1,
    padding: PAD,
    dilation: DILATION,
    end: EndPadding::Omitted,
}];

const INPUT: [usize; 3] = [BATCH, LEN, CHANNELS];
const WEIGHT: [usize; 3] = [FILTERS, TAPS, CHANNELS];
const OUTPUT: [usize; 3] = [BATCH, LEN, FILTERS];

fn ramp(shape: [usize; 3]) -> Vec<f32> {
    (0..shape.iter().product::<usize>())
        .map(|i| ((i * 7 + i / 3) % 5) as f32 - 2.0)
        .collect()
}

/// `(input position, output position, tap)` of every product the causal window sums.
fn products() -> impl Iterator<Item = (usize, usize, usize)> {
    (0..LEN).flat_map(|out| {
        (0..TAPS).filter_map(move |tap| {
            (out + tap * DILATION)
                .checked_sub(PAD)
                .map(|pos| (pos, out, tap))
        })
    })
}

fn input_at(batch: usize, pos: usize, channel: usize) -> usize {
    (batch * LEN + pos) * CHANNELS + channel
}

fn output_at(batch: usize, pos: usize, filter: usize) -> usize {
    (batch * LEN + pos) * FILTERS + filter
}

fn weight_at(filter: usize, tap: usize, channel: usize) -> usize {
    (filter * TAPS + tap) * CHANNELS + channel
}

/// Every `(batch, filter, channel)`.
fn crossings() -> impl Iterator<Item = (usize, usize, usize)> {
    (0..BATCH).flat_map(|b| (0..FILTERS).flat_map(move |f| (0..CHANNELS).map(move |c| (b, f, c))))
}

fn host_forward(input: &[f32], weight: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; OUTPUT.iter().product()];
    for (pos, at, tap) in products() {
        for (b, f, c) in crossings() {
            out[output_at(b, at, f)] += input[input_at(b, pos, c)] * weight[weight_at(f, tap, c)];
        }
    }
    out
}

fn host_weight_grad(input: &[f32], out_grad: &[f32]) -> Vec<f32> {
    let mut grad = vec![0.0; WEIGHT.iter().product()];
    for (pos, at, tap) in products() {
        for (b, f, c) in crossings() {
            grad[weight_at(f, tap, c)] +=
                input[input_at(b, pos, c)] * out_grad[output_at(b, at, f)];
        }
    }
    grad
}

fn host_data_grad(out_grad: &[f32], weight: &[f32]) -> Vec<f32> {
    let mut grad = vec![0.0; INPUT.iter().product()];
    for (pos, at, tap) in products() {
        for (b, f, c) in crossings() {
            grad[input_at(b, pos, c)] +=
                out_grad[output_at(b, at, f)] * weight[weight_at(f, tap, c)];
        }
    }
    grad
}

fn upload(client: &Client, shape: [usize; 3], values: &[f32]) -> TensorHandle {
    Conv::<1>::of(F16).store(client, &shape, values, Storage::Dense)
}

/// Launches the pass `inputs` states over `lhs` and `rhs` through `routine` and holds the result
/// to `want`, unless the device offers the routine no instruction.
fn check(
    routine: ConvRoutineKind,
    inputs: fn(InputBinding, InputBinding, TensorHandle) -> ConvolutionInputs,
    (lhs, lhs_values): ([usize; 3], Vec<f32>),
    (rhs, rhs_values): ([usize; 3], Vec<f32>),
    (shape, want): ([usize; 3], Vec<f32>),
) {
    let client = cubecl::test_device().client();
    let dense =
        |shape, values: &[f32]| InputBinding::new(upload(&client, shape, values).binding(), F16);
    let out = upload(&client, shape, &vec![100.0; want.len()]);
    let operands = inputs(
        dense(lhs, &lhs_values),
        dense(rhs, &rhs_values),
        out.clone(),
    );
    let elems = Conv::<1>::of(F16).matmul_elems();
    let tensors = ConvTensors::of(&client, operands, &WINDOW, elems)
        .expect("a causal window states an output of the input's extent");
    if let Err(declined) = routine.launch_on(&Hardware::from_client(&client), tensors) {
        let unoffered = [
            Decline::from(ConvDecline::InstructionUnoffered),
            Decline::Unserved {
                why: ROUTINE_LISTS_NO_SETTING,
            },
        ];
        assert!(unoffered.contains(&declined), "{declined:?}");
        return;
    }
    let got = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    for (i, &want) in want.iter().enumerate() {
        let index = [
            i / (shape[1] * shape[2]),
            i / shape[2] % shape[1],
            i % shape[2],
        ];
        assert_eq!(got.get_f32(&index), want, "{index:?}");
    }
}

fn check_forward(routine: ConvRoutineKind) {
    let (input, weight) = (ramp(INPUT), ramp(WEIGHT));
    let want = host_forward(&input, &weight);
    check(
        routine,
        |input, weight, out| ConvolutionInputs::Forward {
            input,
            weight,
            bias: None,
            out: out.binding(),
        },
        (INPUT, input),
        (WEIGHT, weight),
        (OUTPUT, want),
    );
}

#[test]
fn the_plane_window_forward_reads_nothing_after_an_output_s_position() {
    check_forward(ConvRoutineKind::PlaneWindow);
}

#[test]
fn the_cube_staged_forward_reads_nothing_after_an_output_s_position() {
    check_forward(ConvRoutineKind::CubeStaged(None));
}

#[test]
fn the_weight_grad_of_a_causal_window_matches_the_host() {
    let (input, out_grad) = (ramp(INPUT), ramp(OUTPUT));
    let want = host_weight_grad(&input, &out_grad);
    check(
        ConvRoutineKind::CubeStaged(None),
        |input, out_grad, weight_grad| ConvolutionInputs::BackwardWeight {
            input,
            out_grad,
            weight_grad: weight_grad.binding(),
        },
        (INPUT, input),
        (OUTPUT, out_grad),
        (WEIGHT, want),
    );
}

#[test]
fn the_data_grad_of_a_causal_window_matches_the_host() {
    let (out_grad, weight) = (ramp(OUTPUT), ramp(WEIGHT));
    let want = host_data_grad(&out_grad, &weight);
    check(
        ConvRoutineKind::CubeStaged(None),
        |out_grad, weights, in_grad| ConvolutionInputs::BackwardData {
            out_grad,
            weights,
            in_grad: in_grad.binding(),
        },
        (OUTPUT, out_grad),
        (WEIGHT, weight),
        (INPUT, want),
    );
}
