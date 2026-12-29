//! The tiled routines over a window padded unalike at its two ends, against the host's passes.

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubek_convolution::components::ConvSetupError;
use cubek_convolution::eval::benchmarks::settings;
use cubek_convolution::kernels::tiled::{ConvRoutineKind, ConvTensors as TiledTensors};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::convolution::{
    Conv, ConvCase, ConvRoutine, ConvTensors, Convolves, Declines, F16, F32, Pass, TF32, Values,
};

const TAPS: usize = 3;

/// A tiled routine handed the case's windows as they are padded at both ends.
#[derive(Debug)]
struct Windowed(ConvRoutineKind);

impl<const N: usize> ConvRoutine<N> for Windowed {
    fn launch(
        &self,
        client: &Client,
        conv: &Conv<N>,
        pass: Pass,
        tensors: &ConvTensors,
    ) -> Result<(), ConvSetupError> {
        let inputs = tensors.inputs(conv, pass);
        let tiled = TiledTensors::of(client, inputs, &conv.windows(), conv.matmul_elems())?;
        Ok(self.0.launch_on(&Hardware::from_client(client), tiled)?)
    }
}

/// `routine`'s `pass` of `conv` over two batches of an input of `spatial` positions.
fn check_conv<const N: usize>(
    routine: ConvRoutineKind,
    pass: Pass,
    spatial: [usize; N],
    conv: Conv<N>,
) {
    let conv = conv
        .batches(2)
        .spatial(spatial)
        .channels(64)
        .out_channels(32)
        .values(Values::Ramp);
    let scope = Convolves::new(Windowed(routine), Declines::AsItStates);
    scope.check([ConvCase { conv, pass }]);
}

/// `routine`'s `pass` of a causal convolution of [`TAPS`] taps, `dilation` apart, at `stride`.
fn check(routine: ConvRoutineKind, pass: Pass, stride: usize, dilation: usize) {
    let conv = Conv::of(element(routine))
        .kernel([TAPS])
        .stride([stride])
        .dilation([dilation])
        .padding([((TAPS - 1) * dilation, 0)]);
    check_conv(routine, pass, [37], conv);
}

/// The cube staged `pass` of a convolution of four taps padded by `padding` at its two ends.
fn check_ends(pass: Pass, padding: (usize, isize)) {
    let conv = Conv::of(F16).kernel([4]).padding([padding]);
    check_conv(CUBE, pass, [37], conv);
}

/// `routine`'s `pass` of windows laid end to end, `taps` by `taps`, the last of each axis reaching
/// past the input by its end padding: 16 windows an axis, which every tile divides.
fn check_end_to_end(routine: ConvRoutineKind, pass: Pass, taps: usize) {
    check_end_to_end_of(Conv::of(element(routine)), routine, pass, taps);
}

/// [`check_end_to_end`] in the elements of `conv`.
fn check_end_to_end_of(conv: Conv<2>, routine: ConvRoutineKind, pass: Pass, taps: usize) {
    const OVER: usize = 3;
    let conv = conv
        .kernel([taps; 2])
        .stride([taps; 2])
        .padding([(0, OVER as isize); 2]);
    check_conv(routine, pass, [16 * taps - OVER; 2], conv);
}

/// The cube staged routine at a setting whose batch and positions run flattened.
fn flattened() -> ConvRoutineKind {
    ConvRoutineKind::CubeStaged(Some(settings::F2X2_P2X2_T16.flattened()))
}

/// The element `routine` serves on most devices.
fn element(routine: ConvRoutineKind) -> ElemType {
    match routine {
        ConvRoutineKind::PlaneWindow | ConvRoutineKind::CubeUnits(_) => F32,
        ConvRoutineKind::CubeStaged(_) => F16,
    }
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

#[test]
fn a_cube_staged_forward_of_windows_end_to_end_reads_zero_past_the_input() {
    check_end_to_end(CUBE, Pass::Forward, 4);
}

#[test]
fn a_cube_staged_weight_grad_of_windows_end_to_end_reads_zero_past_the_input() {
    check_end_to_end(CUBE, Pass::BackwardWeight, 4);
}

#[test]
fn a_rounded_forward_of_windows_end_to_end_reads_zero_past_the_input() {
    check_end_to_end_of(Conv::of(F32).contracted_in(TF32), CUBE, Pass::Forward, 4);
}

#[test]
fn a_rounded_weight_grad_of_windows_end_to_end_reads_zero_past_the_input() {
    let conv = Conv::of(F32).contracted_in(TF32);
    check_end_to_end_of(conv, CUBE, Pass::BackwardWeight, 4);
}

#[test]
fn a_flattened_cube_staged_forward_of_windows_end_to_end_reads_zero_past_the_input() {
    check_end_to_end(flattened(), Pass::Forward, 4);
}

#[test]
fn a_flattened_cube_staged_weight_grad_of_windows_end_to_end_reads_zero_past_the_input() {
    check_end_to_end(flattened(), Pass::BackwardWeight, 4);
}

#[test]
fn a_plane_window_forward_of_windows_end_to_end_reads_zero_past_the_input() {
    check_end_to_end(ConvRoutineKind::PlaneWindow, Pass::Forward, 4);
}

#[test]
fn a_plane_window_weight_grad_of_windows_end_to_end_reads_zero_past_the_input() {
    check_end_to_end(ConvRoutineKind::PlaneWindow, Pass::BackwardWeight, 4);
}

#[test]
fn a_forward_of_one_tap_reads_zero_past_the_input() {
    check_end_to_end(CUBE, Pass::Forward, 1);
}

#[test]
fn a_data_grad_of_one_tap_is_zero_past_the_gradient() {
    let conv = Conv::of(F16).kernel([1; 2]).padding([(0, -3); 2]);
    check_conv(CUBE, Pass::BackwardData, [16; 2], conv);
}

#[test]
fn a_strided_data_grad_is_zero_at_the_positions_no_window_reads() {
    let conv = Conv::of(F16)
        .kernel([3; 2])
        .stride([2; 2])
        .padding([(1, -3); 2]);
    check_conv(CUBE, Pass::BackwardData, [16; 2], conv);
}

#[test]
fn a_strided_data_grad_padded_more_after_its_input_matches_the_host() {
    let conv = Conv::of(F16).kernel([4]).stride([2]).padding([(1, 3)]);
    check_conv(CUBE, Pass::BackwardData, [37], conv);
}

#[test]
fn a_cube_units_forward_of_windows_end_to_end_reads_zero_past_the_input() {
    check_end_to_end(ConvRoutineKind::CubeUnits(None), Pass::Forward, 4);
}

#[test]
fn a_cube_units_weight_grad_of_windows_end_to_end_reads_zero_past_the_input() {
    check_end_to_end(ConvRoutineKind::CubeUnits(None), Pass::BackwardWeight, 4);
}
