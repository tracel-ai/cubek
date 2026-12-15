use super::*;
use crate::components::ConvolutionOperation;
use crate::kernels::tiled::routines::test_support::cpu;
use crate::kernels::tiled::{ConvBias, ConvFlatten, LoneChannelKind, SpatialDim};
use crate::launch::{EndPadding, SpatialWindow};
use cubecl::ir::FloatKind;
use cubek_microkernel::matmul::MatmulOperands;
use cubek_std::devices;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const THREAD_COUNT: u32 = 12;
const CHANNEL_COUNT: usize = 37;
const TAP_COUNT: usize = 4;
const ROW_COUNT: usize = 13;
const SEQUENCE_COUNT: usize = 3;
const RING_COLUMN_COUNT: usize = 8;

/// The causal forward of one filter a channel over the packed rows, its taps `dilation` apart.
fn forward(dilation: usize) -> ConvProblem {
    ConvProblem {
        operation: ConvolutionOperation::Forward,
        batch_count: 1,
        group_count: CHANNEL_COUNT,
        lone_channel: LoneChannelKind::Contracted,
        in_channel_count: 1,
        out_channel_count: 1,
        spatial: vec![SpatialDim {
            gathered_cells: ROW_COUNT,
            tap_count: TAP_COUNT,
            out_cells: ROW_COUNT,
            window: SpatialWindow {
                stride: 1,
                padding: (TAP_COUNT - 1) * dilation,
                dilation,
                end: EndPadding::Omitted,
            },
        }],
        elements: MatmulOperands::all(F32),
        sum: F32,
        alignments: MatmulOperands::all(ElemAlignment::new(
            &[1, ROW_COUNT, CHANNEL_COUNT],
            &[ROW_COUNT * CHANNEL_COUNT, CHANNEL_COUNT, 1],
        )),
        start_bytes: MatmulOperands::all(0),
        out_strides: None,
        bias: ConvBias::Absent,
        flatten: ConvFlatten::Unflattened,
    }
}

fn problem() -> ConvSpanProblem {
    ConvSpanProblem {
        conv: forward(1),
        table_shape: vec![SEQUENCE_COUNT, 4],
        ring_shape: vec![SEQUENCE_COUNT, RING_COLUMN_COUNT, CHANNEL_COUNT],
        ring_alignment: ElemAlignment::new(
            &[SEQUENCE_COUNT, RING_COLUMN_COUNT, CHANNEL_COUNT],
            &[RING_COLUMN_COUNT * CHANNEL_COUNT, CHANNEL_COUNT, 1],
        ),
        ring_start_bytes: 0,
        offsets: TapOffsets::Absent,
        tiled: false,
    }
}

fn declined_on(hw: &Hardware, problem: &ConvSpanProblem) -> Decline {
    PlaneSpanConvRoutine::prepare_first_served(hw, problem).expect_err("no setting serves it")
}

fn assert_declined(problem: ConvSpanProblem, decline: ConvDecline) {
    let hw = cpu(THREAD_COUNT, THREAD_COUNT);
    assert_eq!(declined_on(&hw, &problem), decline.into());
}

#[test]
fn the_routine_prepares_without_any_feature() {
    let hw = cpu(THREAD_COUNT, THREAD_COUNT);
    let prepared = PlaneSpanConvRoutine::prepare_first_served(&hw, &problem());
    assert!(prepared.is_ok(), "{:?}", prepared.err());
}

#[test]
fn a_weight_that_is_not_one_filter_a_channel_is_declined() {
    let conv = ConvProblem {
        in_channel_count: 2,
        ..forward(1)
    };
    assert_declined(
        ConvSpanProblem { conv, ..problem() },
        ConvDecline::SpanChannels,
    );
}

#[test]
fn a_lone_channel_run_per_channel_prepares() {
    let hw = cpu(THREAD_COUNT, THREAD_COUNT);
    let conv = ConvProblem {
        group_count: 1,
        lone_channel: LoneChannelKind::PerChannel,
        ..forward(1)
    };
    let problem = ConvSpanProblem {
        conv,
        ring_shape: vec![SEQUENCE_COUNT, RING_COLUMN_COUNT, 1],
        ..problem()
    };
    let prepared = PlaneSpanConvRoutine::prepare_first_served(&hw, &problem);
    assert!(prepared.is_ok(), "{:?}", prepared.err());
}

#[test]
fn an_input_of_two_batches_is_declined() {
    let conv = ConvProblem {
        batch_count: 2,
        ..forward(1)
    };
    let problem = ConvSpanProblem { conv, ..problem() };
    assert_declined(problem, ConvDecline::SpanInputBatch);
}

#[test]
fn a_tiled_tensor_is_declined() {
    let problem = ConvSpanProblem {
        tiled: true,
        ..problem()
    };
    assert_declined(problem, ConvDecline::SpanTiled);
}

#[test]
fn a_ring_of_other_channels_is_declined() {
    let problem = ConvSpanProblem {
        ring_shape: vec![SEQUENCE_COUNT, RING_COLUMN_COUNT, CHANNEL_COUNT + 1],
        ..problem()
    };
    assert_declined(problem, ConvDecline::SpanRingShape);
}

#[test]
fn a_ring_shorter_than_the_past_is_declined() {
    let problem = ConvSpanProblem {
        ring_shape: vec![SEQUENCE_COUNT, TAP_COUNT - 2, CHANNEL_COUNT],
        ..problem()
    };
    assert_declined(problem, ConvDecline::SpanRingShorterThanPast);
}

#[test]
fn a_past_longer_than_a_cube_box_is_declined() {
    const DILATION: usize = 1 << 20;
    let problem = ConvSpanProblem {
        conv: forward(DILATION),
        ring_shape: vec![SEQUENCE_COUNT, TAP_COUNT * DILATION, CHANNEL_COUNT],
        ..problem()
    };
    assert_declined(problem, ConvDecline::SpanBlockRows);
}

#[test]
fn a_table_of_three_columns_is_declined() {
    let problem = ConvSpanProblem {
        table_shape: vec![SEQUENCE_COUNT, 3],
        ..problem()
    };
    assert_declined(problem, ConvDecline::SpanTableShape);
}

#[test]
fn offsets_whose_groups_do_not_divide_the_channels_are_declined() {
    let problem = ConvSpanProblem {
        offsets: TapOffsets::PerRow(vec![ROW_COUNT, 2, TAP_COUNT]),
        ..problem()
    };
    assert_declined(problem, ConvDecline::SpanOffsetsShape);
}

#[test]
fn more_buffers_than_the_device_binds_are_declined() {
    let mut hw = cpu(THREAD_COUNT, THREAD_COUNT);
    devices::topology(&mut hw).max_bindings = 5;
    let problem = ConvSpanProblem {
        offsets: TapOffsets::PerRow(vec![ROW_COUNT, 1, TAP_COUNT]),
        ..problem()
    };
    assert_eq!(declined_on(&hw, &problem), ConvDecline::SpanBindings.into());
}

#[test]
fn a_span_of_no_sequence_is_not_prepared() {
    // A past no setting's box holds, which only preparing refuses.
    const DILATION: usize = 1 << 20;
    let hw = cpu(THREAD_COUNT, THREAD_COUNT);
    let problem = ConvSpanProblem {
        conv: forward(DILATION),
        table_shape: vec![0, 4],
        ring_shape: vec![0, TAP_COUNT * DILATION, CHANNEL_COUNT],
        ..problem()
    };
    let planned = PlaneSpanConvRoutine::planned(&hw, &problem, None);
    assert!(matches!(planned, Ok(None)));
}
