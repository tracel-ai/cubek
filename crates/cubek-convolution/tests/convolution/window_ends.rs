//! The tiled routines over a window padded unalike at its two ends, against the host's passes.

use cubecl::client::Client;
use cubek_convolution::components::ConvSetupError;
use cubek_convolution::kernels::tiled::{ConvRoutineKind, ConvTensors as TiledTensors};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::convolution::{
    Conv, ConvCase, ConvRoutine, ConvTensors, Convolves, Declines, F16, Pass, Values,
};

const TAPS: usize = 3;

/// A tiled routine handed the case's windows as they are padded at both ends.
#[derive(Debug)]
struct Windowed(ConvRoutineKind);

impl ConvRoutine<1> for Windowed {
    fn launch(
        &self,
        client: &Client,
        conv: &Conv<1>,
        pass: Pass,
        tensors: &ConvTensors,
    ) -> Result<(), ConvSetupError> {
        let inputs = tensors.inputs(conv, pass);
        let tiled = TiledTensors::of(client, inputs, &conv.windows(), conv.matmul_elems())?;
        Ok(self.0.launch_on(&Hardware::from_client(client), tiled)?)
    }
}

/// `routine`'s `pass` of `conv` over an input of 37 positions.
fn check_conv(routine: ConvRoutineKind, pass: Pass, conv: Conv<1>) {
    let conv = conv
        .batches(2)
        .spatial([37])
        .channels(64)
        .out_channels(32)
        .values(Values::Ramp);
    let scope = Convolves::new(Windowed(routine), Declines::AsItStates);
    scope.check([ConvCase { conv, pass }]);
}

/// `routine`'s `pass` of a causal convolution of [`TAPS`] taps, `dilation` apart, at `stride`.
fn check(routine: ConvRoutineKind, pass: Pass, stride: usize, dilation: usize) {
    let conv = Conv::of(F16)
        .kernel([TAPS])
        .stride([stride])
        .dilation([dilation])
        .padding([((TAPS - 1) * dilation, 0)]);
    check_conv(routine, pass, conv);
}

/// The cube staged `pass` of a convolution of four taps padded by `padding` at its two ends.
fn check_ends(pass: Pass, padding: (usize, isize)) {
    check_conv(CUBE, pass, Conv::of(F16).kernel([4]).padding([padding]));
}

const CUBE: ConvRoutineKind = ConvRoutineKind::CubeStaged(None);

#[test]
fn the_plane_window_forward_reads_nothing_after_an_output_s_position() {
    check(ConvRoutineKind::PlaneWindow, Pass::Forward, 1, 2);
}

#[test]
fn the_cube_staged_forward_reads_nothing_after_an_output_s_position() {
    check(CUBE, Pass::Forward, 1, 2);
}

#[test]
fn a_strided_causal_forward_matches_the_host() {
    check(CUBE, Pass::Forward, 2, 1);
}

#[test]
fn the_weight_grad_of_a_causal_window_matches_the_host() {
    check(CUBE, Pass::BackwardWeight, 1, 2);
}

#[test]
fn the_data_grad_of_a_causal_window_matches_the_host() {
    check(CUBE, Pass::BackwardData, 1, 2);
}

#[test]
fn the_phased_data_grad_of_a_causal_window_matches_the_host() {
    check(CUBE, Pass::BackwardData, 2, 1);
}

#[test]
fn a_forward_padded_more_after_its_input_matches_the_host() {
    check_ends(Pass::Forward, (0, 1));
}

#[test]
fn a_data_grad_padded_more_after_its_input_matches_the_host() {
    check_ends(Pass::BackwardData, (0, 1));
}

#[test]
fn a_data_grad_padded_less_after_its_input_matches_the_host() {
    check_ends(Pass::BackwardData, (2, 1));
}

#[test]
fn a_forward_that_leaves_its_last_positions_unread_matches_the_host() {
    check_ends(Pass::Forward, (0, -2));
}

#[test]
fn a_weight_grad_that_leaves_the_last_positions_unread_matches_the_host() {
    check_ends(Pass::BackwardWeight, (0, -2));
}

#[test]
fn a_data_grad_is_zero_at_the_positions_no_window_reads() {
    check_ends(Pass::BackwardData, (0, -2));
}
