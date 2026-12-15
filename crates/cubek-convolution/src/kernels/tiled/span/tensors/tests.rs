use super::*;
use crate::kernels::tiled::{CausalSpanConv, CausalSpanConvStrategy, ConvSpanStatement};
use cubecl::ir::{FloatKind, UIntKind};
use cubecl::prelude::CubeElement;
use cubecl::quant::scheme::QuantScheme;
use cubecl::std::tensor::TensorHandle;
use cubek_matmul::definition::MatmulGlobalElems;
use cubek_std::Hardware;
use cubek_test_utils::TestOutcome;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const U32: ElemType = ElemType::UInt(UIntKind::U32);
const CHANNEL_COUNT: usize = 37;
const TAP_COUNT: usize = 4;
const RING_COLUMN_COUNT: usize = 8;
const ROW_COUNT: usize = 5;

fn buffer(client: &Client, shape: &[usize], element: ElemType) -> TensorBinding {
    TensorHandle::empty(client, shape.to_vec(), element).binding()
}

fn plain(client: &Client, shape: &[usize]) -> InputBinding {
    InputBinding::new(buffer(client, shape, F32), F32)
}

/// A tensor stated as quantized, which no launch reads.
fn quantized(client: &Client, shape: &[usize]) -> InputBinding {
    InputBinding::quantized(
        buffer(client, shape, U32),
        buffer(client, &[1], F32),
        shape.to_vec().into(),
        QuantScheme::default(),
        U32,
        F32,
    )
}

/// One sequence over `row_count` packed rows.
fn tensors(client: &Client, row_count: usize) -> ConvSpanTensors {
    ConvSpanTensors {
        input: plain(client, &[1, row_count, CHANNEL_COUNT]),
        weight: plain(client, &[CHANNEL_COUNT, TAP_COUNT, 1]),
        offsets: None,
        ring: buffer(client, &[1, RING_COLUMN_COUNT, CHANNEL_COUNT], F32),
        table: buffer(client, &[1, 4], U32),
        out: buffer(client, &[1, row_count, CHANNEL_COUNT], F32),
        dilation: 1,
        dtypes: dtypes(),
    }
}

fn dtypes() -> MatmulElems {
    MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: F32,
        rhs: F32,
        out: F32,
    })
}

/// [`tensors`] with its table's one sequence spanning every row, so a launch writes them.
fn spanning_tensors(client: &Client, row_count: usize) -> ConvSpanTensors {
    let span = [0u32, 0, 0, row_count as u32];
    let table = client.create_from_slice(u32::as_bytes(&span));
    ConvSpanTensors {
        table: TensorHandle::new_contiguous(vec![1, 4], table, U32).binding(),
        ..tensors(client, row_count)
    }
}

/// What [`tensors`] bind.
fn statement(row_count: usize) -> ConvSpanStatement {
    ConvSpanStatement {
        channel_count: CHANNEL_COUNT,
        tap_count: TAP_COUNT,
        dilation: 1,
        row_count,
        sequence_count: 1,
        ring_column_count: RING_COLUMN_COUNT,
        offset_group_count: None,
        dtypes: dtypes(),
    }
}

/// The admission of `statement` and the execution of `tensors`.
fn admitted_and_executed(
    client: &Client,
    statement: ConvSpanStatement,
    tensors: ConvSpanTensors,
) -> [Result<(), Decline>; 2] {
    let conv = CausalSpanConv::new(CausalSpanConvStrategy::PlaneSpan(None));
    let admitted = conv.admit(&Hardware::from_client(client), &statement);
    [admitted, conv.execute(client, tensors)]
}

/// The two answers of [`admitted_and_executed`] agree, a skip where the device declines both.
fn assert_agreed_and_served([admitted, executed]: [Result<(), Decline>; 2]) {
    assert_eq!(admitted, executed);
    if let Err(why) = executed {
        TestOutcome::refused(&"a span", &why).enforce();
    }
}

fn execute(client: &Client, tensors: ConvSpanTensors) -> Result<(), Decline> {
    CausalSpanConv::new(CausalSpanConvStrategy::PlaneSpan(None)).execute(client, tensors)
}

#[test]
fn a_quantized_weight_is_declined() {
    let client = cubecl::test_device().client();
    let tensors = ConvSpanTensors {
        weight: quantized(&client, &[CHANNEL_COUNT, TAP_COUNT, 1]),
        ..tensors(&client, ROW_COUNT)
    };
    assert_eq!(
        execute(&client, tensors),
        Err(ConvDecline::Quantized.into())
    );
}

#[test]
fn quantized_offsets_are_declined() {
    let client = cubecl::test_device().client();
    let tensors = ConvSpanTensors {
        offsets: Some(quantized(&client, &[ROW_COUNT, 1, TAP_COUNT])),
        ..tensors(&client, ROW_COUNT)
    };
    assert_eq!(
        execute(&client, tensors),
        Err(ConvDecline::Quantized.into())
    );
}

#[test]
fn an_empty_output_launches_nothing() {
    let client = cubecl::test_device().client();
    let tensors = tensors(&client, 0);
    assert_eq!(execute(&client, tensors), Ok(()));
}

#[test]
fn an_empty_output_over_a_table_of_three_columns_is_declined() {
    let client = cubecl::test_device().client();
    let tensors = ConvSpanTensors {
        table: buffer(&client, &[1, 3], U32),
        ..tensors(&client, 0)
    };
    assert_eq!(
        execute(&client, tensors),
        Err(ConvDecline::SpanTableShape.into())
    );
}

#[test]
fn admission_agrees_with_execute_on_a_served_span() {
    let client = cubecl::test_device().client();
    let tensors = spanning_tensors(&client, ROW_COUNT);
    assert_agreed_and_served(admitted_and_executed(
        &client,
        statement(ROW_COUNT),
        tensors,
    ));
}

#[test]
fn admission_agrees_with_execute_on_a_ring_shorter_than_the_past() {
    let client = cubecl::test_device().client();
    let statement = ConvSpanStatement {
        ring_column_count: TAP_COUNT - 2,
        ..statement(ROW_COUNT)
    };
    let tensors = ConvSpanTensors {
        ring: buffer(&client, &[1, TAP_COUNT - 2, CHANNEL_COUNT], F32),
        ..spanning_tensors(&client, ROW_COUNT)
    };
    let declined = Err(ConvDecline::SpanRingShorterThanPast.into());
    assert_eq!(
        admitted_and_executed(&client, statement, tensors),
        [declined.clone(), declined]
    );
}

#[test]
fn admission_agrees_with_execute_on_one_channel() {
    let client = cubecl::test_device().client();
    let statement = ConvSpanStatement {
        channel_count: 1,
        ..statement(ROW_COUNT)
    };
    let tensors = ConvSpanTensors {
        input: plain(&client, &[1, ROW_COUNT, 1]),
        weight: plain(&client, &[1, TAP_COUNT, 1]),
        ring: buffer(&client, &[1, RING_COLUMN_COUNT, 1], F32),
        out: buffer(&client, &[1, ROW_COUNT, 1], F32),
        ..spanning_tensors(&client, ROW_COUNT)
    };
    assert_agreed_and_served(admitted_and_executed(&client, statement, tensors));
}

#[test]
fn admission_agrees_with_execute_on_no_channel() {
    let client = cubecl::test_device().client();
    let statement = ConvSpanStatement {
        channel_count: 0,
        ..statement(ROW_COUNT)
    };
    let tensors = ConvSpanTensors {
        input: plain(&client, &[1, ROW_COUNT, 0]),
        weight: plain(&client, &[0, TAP_COUNT, 1]),
        ring: buffer(&client, &[1, RING_COLUMN_COUNT, 0], F32),
        out: buffer(&client, &[1, ROW_COUNT, 0], F32),
        ..spanning_tensors(&client, ROW_COUNT)
    };
    let declined = Err(ConvDecline::Groups.into());
    assert_eq!(
        admitted_and_executed(&client, statement, tensors),
        [declined.clone(), declined]
    );
}

#[test]
fn a_ring_past_usize_is_declined() {
    let overflowing = ConvSpanStatement {
        sequence_count: usize::MAX,
        ..statement(ROW_COUNT)
    };
    assert_eq!(
        overflowing.problem().err(),
        Some(ConvDecline::ExtentOverflow.into())
    );
}
