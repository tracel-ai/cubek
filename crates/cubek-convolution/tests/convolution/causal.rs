//! The tiled routines over a window padded before its input's start alone, against the host's
//! passes.

use cubecl::client::Client;
use cubek_convolution::components::ConvSetupError;
use cubek_convolution::kernels::tiled::{ConvRoutineKind, ConvTensors as TiledTensors};
use cubek_convolution::{EndPadding, SpatialWindow};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::convolution::{
    Conv, ConvCase, ConvRoutine, ConvTensors, Convolves, Declines, F16, Pass, Values,
};

const TAPS: usize = 3;

/// A tiled routine handed the case's windows with their end padding omitted.
#[derive(Debug)]
struct Causal(ConvRoutineKind);

impl ConvRoutine<1> for Causal {
    fn launch(
        &self,
        client: &Client,
        conv: &Conv<1>,
        pass: Pass,
        tensors: &ConvTensors,
    ) -> Result<(), ConvSetupError> {
        let windows = conv.args().windows().map(|window| SpatialWindow {
            end: EndPadding::Omitted,
            ..window
        });
        let inputs = tensors.inputs(conv, pass);
        let tiled = TiledTensors::of(client, inputs, &windows, conv.matmul_elems())?;
        Ok(self.0.launch_on(&Hardware::from_client(client), tiled)?)
    }
}

/// `routine`'s `pass` of a causal convolution of [`TAPS`] taps, `dilation` apart, at `stride`.
fn check(routine: ConvRoutineKind, pass: Pass, stride: usize, dilation: usize) {
    let conv = Conv::of(F16)
        .batches(2)
        .spatial([37])
        .channels(64)
        .out_channels(32)
        .kernel([TAPS])
        .stride([stride])
        .dilation([dilation])
        .padding([((TAPS - 1) * dilation, 0)])
        .values(Values::Ramp);
    let scope = Convolves::new(Causal(routine), Declines::AsItStates);
    scope.check([ConvCase { conv, pass }]);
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
