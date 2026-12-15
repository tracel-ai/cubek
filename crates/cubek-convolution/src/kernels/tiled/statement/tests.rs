use super::{ConvForwardStatement, ConvSpatialStatement, ConvTermStatement};
use crate::kernels::tiled::{ConvDecline, ConvRoutineKind, ConvTensors};
use crate::launch::{EndPadding, SpatialWindow};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek_std::{Hardware, InputBinding};
use cubek_test_utils::TestOutcome;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const CHANNEL_COUNT: usize = 37;
const TAP_COUNT: usize = 4;
const ROW_COUNT: usize = 13;
const WINDOW: SpatialWindow = SpatialWindow {
    stride: 1,
    padding: TAP_COUNT - 1,
    dilation: 1,
    end: EndPadding::Omitted,
};

fn dtypes() -> MatmulElems {
    MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: F32,
        rhs: F32,
        out: F32,
    })
}

/// A causal depthwise forward.
fn statement() -> ConvForwardStatement {
    ConvForwardStatement {
        batch_count: 1,
        group_count: CHANNEL_COUNT,
        in_channel_count: 1,
        out_channel_count: 1,
        spatial: vec![ConvSpatialStatement {
            input_cell_count: ROW_COUNT,
            tap_count: TAP_COUNT,
            window: WINDOW,
        }],
        terms: ConvTermStatement::default(),
        dtypes: dtypes(),
    }
}

/// The admission of [`statement`] by `kind` and the launch of the tensors it states.
fn admitted_and_launched(client: &Client, kind: ConvRoutineKind) -> [Result<(), Decline>; 2] {
    let hw = Hardware::from_client(client);
    let buffer = |shape: &[usize]| TensorHandle::empty(client, shape.to_vec(), F32).binding();
    let operand = |shape: &[usize]| InputBinding::new(buffer(shape), F32);
    let launched = ConvTensors::forward(
        client,
        operand(&[1, ROW_COUNT, CHANNEL_COUNT]),
        operand(&[CHANNEL_COUNT, TAP_COUNT, 1]),
        None,
        buffer(&[1, ROW_COUNT, CHANNEL_COUNT]),
        &[WINDOW],
        dtypes(),
    )
    .and_then(|tensors| kind.launch_on(&hw, tensors));
    [kind.admit(&hw, &statement()), launched]
}

#[test]
fn admission_agrees_with_launch_on_a_served_depthwise_forward() {
    let client = cubecl::test_device().client();
    let [admitted, launched] = admitted_and_launched(&client, ConvRoutineKind::PlaneWindow);
    assert_eq!(admitted, launched);
    if let Err(why) = launched {
        TestOutcome::refused(&"a depthwise forward", &why).enforce();
    }
}

#[test]
fn admission_agrees_with_launch_on_a_declined_depthwise_forward() {
    let client = cubecl::test_device().client();
    // Which refusal the cube staged routine names depends on the settings the device lists.
    let [admitted, launched] = admitted_and_launched(&client, ConvRoutineKind::CubeStaged(None));
    assert!(admitted.is_err());
    assert_eq!(admitted, launched);
}

#[test]
fn a_forward_of_an_empty_batch_is_admitted_by_a_routine_that_declines_the_batch() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let empty = ConvForwardStatement {
        batch_count: 0,
        ..statement()
    };
    let admitted = ConvRoutineKind::CubeStaged(None).admit(&hw, &empty);
    assert_eq!(admitted, Ok(()));
}

#[test]
fn a_bias_on_a_depthwise_forward_is_declined() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let biased = ConvForwardStatement {
        terms: ConvTermStatement { bias: Some(F32) },
        ..statement()
    };
    let admitted = ConvRoutineKind::PlaneWindow.admit(&hw, &biased);
    assert_eq!(admitted, Err(ConvDecline::Depthwise.into()));
}

#[test]
fn a_channel_total_past_usize_is_declined() {
    let overflowing = ConvForwardStatement {
        group_count: usize::MAX,
        out_channel_count: 2,
        ..statement()
    };
    assert_eq!(
        overflowing.problem().err(),
        Some(ConvDecline::ExtentOverflow.into())
    );
}

#[test]
fn a_padded_input_past_usize_is_declined() {
    let mut overflowing = statement();
    overflowing.spatial[0].window.padding = usize::MAX;
    assert_eq!(
        overflowing.problem().err(),
        Some(ConvDecline::ExtentOverflow.into())
    );
}
