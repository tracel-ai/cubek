//! The span convolution against the host's causal convolution of each sequence over its ring,
//! followed by the ring's advance.

use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, Strides};
use cubek_convolution::kernels::tiled::{
    CausalSpanConv, CausalSpanConvStrategy, ConvSpanTensors, PlaneWindowSpanConvSettings, UnitBlock,
};
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_std::{Hardware, InputBinding};
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, Written};

use crate::convolution::{Conv, F16, F32, Storage};

const CHANNEL_COUNT: usize = 37;
const TAP_COUNT: usize = 4;
/// Output rows past the last span, which no launch may write.
const SPARE_ROW_COUNT: usize = 3;
/// What the output holds before a launch.
const UNWRITTEN: f32 = 99.0;

/// The sequences of one launch and how its tensors are stated.
#[derive(Debug, Clone)]
struct SpanCase {
    /// The rows of each sequence's span, packed one after the other.
    lengths: Vec<usize>,
    /// The positions each stream held before its span.
    helds: Vec<usize>,
    tap_count: usize,
    dilation: usize,
    ring_column_count: usize,
    /// The groups of the per-row offsets, where the filters have them.
    offset_group_count: Option<usize>,
    /// How the input and the ring lie.
    storage: Storage,
    element: ElemType,
    channel_count: usize,
    /// The rows of no span after each sequence's.
    gap_row_count: usize,
    /// The strides of the table's rows and fields.
    table_strides: [usize; 2],
    /// The routine's setting, its first that serves where none is pinned.
    settings: Option<PlaneWindowSpanConvSettings>,
}

/// Which tensor a case's values are for.
#[derive(Debug, Clone, Copy)]
enum Role {
    Input,
    Weight,
    Offsets,
    Ring,
}

/// Cell `index` of a tensor: a whole number small enough that every sum here stays exact, a
/// period of its own a role.
fn value(index: usize, role: Role) -> f32 {
    let (modulo, offset) = match role {
        Role::Input => (7, 3.0),
        Role::Weight => (5, 2.0),
        Role::Offsets => (3, 1.0),
        Role::Ring => (11, 5.0),
    };
    (index * 13 % modulo) as f32 - offset
}

/// The first `len` cells of a tensor.
fn values(len: usize, role: Role) -> Vec<f32> {
    (0..len).map(|index| value(index, role)).collect()
}

/// Rows of the pinned small boxes: a plane each, four where a cube holds them.
fn small_box_row_count() -> usize {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    hw.full_cube_planes().min(4)
}

/// One-cell blocks on a plane for each of `row_count` rows, so a box holds `row_count` rows.
fn small_boxes(row_count: usize) -> PlaneWindowSpanConvSettings {
    PlaneWindowSpanConvSettings {
        block: UnitBlock::OneCell,
        planes: MatmulPlaneLayout::new(row_count, 1),
        blocks_per_plane: NonZeroUsize::new(8).expect("a block"),
    }
}

impl SpanCase {
    fn new(lengths: &[usize], helds: &[usize]) -> Self {
        Self {
            lengths: lengths.to_vec(),
            helds: helds.to_vec(),
            tap_count: TAP_COUNT,
            dilation: 1,
            ring_column_count: 8,
            offset_group_count: None,
            storage: Storage::Dense,
            element: F32,
            channel_count: CHANNEL_COUNT,
            gap_row_count: 0,
            table_strides: [4, 1],
            settings: None,
        }
    }

    fn row_count(&self) -> usize {
        self.first_row(self.lengths.len()) + SPARE_ROW_COUNT
    }

    /// The slot of sequence `sequence`, apart from its place in the table.
    fn slot(&self, sequence: usize) -> usize {
        self.lengths.len() - 1 - sequence
    }

    fn first_row(&self, sequence: usize) -> usize {
        self.lengths[..sequence].iter().sum::<usize>() + sequence * self.gap_row_count
    }

    fn input(&self) -> Vec<f32> {
        values(self.row_count() * self.channel_count, Role::Input)
    }

    fn weight(&self) -> Vec<f32> {
        values(self.channel_count * self.tap_count, Role::Weight)
    }

    fn offsets(&self, group_count: usize) -> Vec<f32> {
        let cell_count = self.row_count() * group_count * self.tap_count;
        values(cell_count, Role::Offsets)
    }

    fn ring(&self) -> Vec<f32> {
        let column_count = self.lengths.len() * self.ring_column_count;
        values(column_count * self.channel_count, Role::Ring)
    }

    fn table(&self) -> Vec<u32> {
        (0..self.lengths.len())
            .flat_map(|sequence| {
                [
                    self.slot(sequence),
                    self.helds[sequence],
                    self.first_row(sequence),
                    self.lengths[sequence],
                ]
            })
            .map(|value| value as u32)
            .collect()
    }

    /// [`table`](Self::table) laid at its strides.
    fn table_buffer(&self) -> Vec<u32> {
        let [row_stride, field_stride] = self.table_strides;
        let mut cells = vec![u32::MAX; self.lengths.len() * row_stride];
        for (sequence, fields) in self.table().chunks(4).enumerate() {
            for (field, &value) in fields.iter().enumerate() {
                cells[sequence * row_stride + field * field_stride] = value;
            }
        }
        cells
    }

    fn store(
        &self,
        client: &Client,
        shape: &[usize],
        values: &[f32],
        storage: Storage,
    ) -> TensorHandle {
        Conv::<1>::of(self.element).store(client, shape, values, storage)
    }

    fn bound(&self, handle: TensorHandle) -> InputBinding {
        InputBinding::new(handle.binding(), self.element)
    }

    /// The row `back` positions before row `row` of `sequence`'s span, channel `channel`: in the
    /// span, in the ring where it still holds it, else zero.
    fn read(&self, sequence: usize, row: usize, back: usize, channel: usize) -> f32 {
        if back <= row {
            let at = self.first_row(sequence) + row - back;
            return value(at * self.channel_count + channel, Role::Input);
        }
        let before = back - row;
        let held = self.helds[sequence];
        if before > held.min(self.ring_column_count) {
            return 0.0;
        }
        let column = (held - before) % self.ring_column_count;
        let cell = (self.slot(sequence) * self.ring_column_count + column) * self.channel_count;
        value(cell + channel, Role::Ring)
    }

    /// The output's cell of row `row` of `sequence`'s span, channel `channel`.
    fn cell(&self, sequence: usize, row: usize, channel: usize) -> f32 {
        let at = self.first_row(sequence) + row;
        let offset = |tap: usize| {
            self.offset_group_count.map_or(0.0, |groups| {
                let group = channel / (self.channel_count / groups);
                value((at * groups + group) * self.tap_count + tap, Role::Offsets)
            })
        };
        (0..self.tap_count)
            .map(|tap| {
                let filter = value(channel * self.tap_count + tap, Role::Weight) + offset(tap);
                let back = (self.tap_count - 1 - tap) * self.dilation;
                filter * self.read(sequence, row, back, channel)
            })
            .sum()
    }

    fn expected_out(&self) -> Vec<f32> {
        let mut out = vec![UNWRITTEN; self.row_count() * self.channel_count];
        for (sequence, &length) in self.lengths.iter().enumerate() {
            for row in 0..length {
                let first = (self.first_row(sequence) + row) * self.channel_count;
                for channel in 0..self.channel_count {
                    out[first + channel] = self.cell(sequence, row, channel);
                }
            }
        }
        out
    }

    fn expected_ring(&self) -> Vec<f32> {
        let mut ring = self.ring();
        let input = self.input();
        for (sequence, &length) in self.lengths.iter().enumerate() {
            for row in length - length.min(self.ring_column_count)..length {
                let column = (self.helds[sequence] + row) % self.ring_column_count;
                let to =
                    (self.slot(sequence) * self.ring_column_count + column) * self.channel_count;
                let from = (self.first_row(sequence) + row) * self.channel_count;
                ring[to..to + self.channel_count]
                    .copy_from_slice(&input[from..from + self.channel_count]);
            }
        }
        ring
    }

    fn out_shape(&self) -> [usize; 3] {
        [1, self.row_count(), self.channel_count]
    }

    fn ring_shape(&self) -> [usize; 3] {
        [
            self.lengths.len(),
            self.ring_column_count,
            self.channel_count,
        ]
    }
}

/// The span operation on a [`SpanCase`].
struct SpanScopeChecker;

impl ScopeChecker for SpanScopeChecker {
    type Case = SpanCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let rows = case.row_count();
        let input = case.store(client, &case.out_shape(), &case.input(), case.storage);
        let weight_shape = [case.channel_count, case.tap_count, 1];
        let weight = case.store(client, &weight_shape, &case.weight(), Storage::Dense);
        let offsets = case.offset_group_count.map(|groups| {
            let shape = [rows, groups, case.tap_count];
            case.store(client, &shape, &case.offsets(groups), Storage::Dense)
        });
        let ring = case.store(client, &case.ring_shape(), &case.ring(), case.storage);
        let unwritten = vec![UNWRITTEN; rows * case.channel_count];
        let out = case.store(client, &case.out_shape(), &unwritten, Storage::Dense);
        let table = TensorHandle::new(
            client.create_from_slice(u32::as_bytes(&case.table_buffer())),
            Shape::from(vec![case.lengths.len(), 4]),
            Strides::new(&case.table_strides),
            ElemType::UInt(UIntKind::U32),
        );
        let tensors = ConvSpanTensors {
            input: case.bound(input),
            weight: case.bound(weight),
            offsets: offsets.map(|offsets| case.bound(offsets)),
            ring: ring.clone().binding(),
            table: table.binding(),
            out: out.clone().binding(),
            dilation: case.dilation,
            dtypes: MatmulElems::from_globals(&MatmulGlobalElems {
                lhs: case.element,
                rhs: case.element,
                out: case.element,
            }),
        };
        CausalSpanConv::new(CausalSpanConvStrategy::PlaneSpan(case.settings))
            .execute(client, tensors)?;
        Ok(vec![
            Written {
                name: "out",
                tensor: out,
                host: HostDataType::F32,
            },
            Written {
                name: "ring",
                tensor: ring,
                host: HostDataType::F32,
            },
        ])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        vec![
            HostData::row_major(
                HostDataVec::F32(case.expected_out()),
                Shape::from(case.out_shape().to_vec()),
            ),
            HostData::row_major(
                HostDataVec::F32(case.expected_ring()),
                Shape::from(case.ring_shape().to_vec()),
            ),
        ]
    }

    /// Whole numbers summed exactly.
    fn tolerance(&self, _case: &Self::Case) -> f32 {
        0.0
    }
}

#[test]
fn prefill_spans_of_lengths_0_7_13() {
    let cases = [F16, F32].map(|element| SpanCase {
        element,
        ..SpanCase::new(&[0, 7, 13], &[3, 0, 5])
    });
    SpanScopeChecker.check(cases);
}

#[test]
fn sixty_four_one_row_decode_spans() {
    let helds: Vec<usize> = (0..64).map(|sequence| sequence % 11).collect();
    SpanScopeChecker.check([SpanCase::new(&[1; 64], &helds)]);
}

#[test]
fn dilated_taps_read_the_wrapped_ring() {
    let case = SpanCase {
        dilation: 2,
        ..SpanCase::new(&[5, 9, 1], &[13, 6, 29])
    };
    SpanScopeChecker.check([case]);
}

#[test]
fn a_span_longer_than_the_ring_keeps_its_last_columns() {
    let case = SpanCase {
        ring_column_count: 5,
        ..SpanCase::new(&[17, 2], &[4, 11])
    };
    SpanScopeChecker.check([case]);
}

#[test]
fn a_one_tap_span_advances_its_ring() {
    let case = SpanCase {
        tap_count: 1,
        ring_column_count: 4,
        ..SpanCase::new(&[3, 6], &[2, 7])
    };
    SpanScopeChecker.check([case]);
}

#[test]
fn dynamic_tap_offsets_add_to_the_static_filter() {
    let cases = [1, CHANNEL_COUNT].map(|groups| SpanCase {
        offset_group_count: Some(groups),
        ..SpanCase::new(&[2, 19], &[9, 1])
    });
    SpanScopeChecker.check(cases);
}

#[test]
fn strided_input_and_ring() {
    let cases = [Storage::Padded, Storage::Gapped, Storage::Offset].map(|storage| SpanCase {
        storage,
        ..SpanCase::new(&[6, 11], &[10, 2])
    });
    SpanScopeChecker.check(cases);
}

#[test]
fn spans_cover_several_boxes() {
    let box_row_count = small_box_row_count();
    let case = SpanCase {
        settings: Some(small_boxes(box_row_count)),
        ..SpanCase::new(&[3 * box_row_count + 1, 2 * box_row_count, 1], &[5, 0, 9])
    };
    SpanScopeChecker.check([case]);
}

#[test]
fn two_hundred_channels_cover_many_boxes() {
    let case = SpanCase {
        channel_count: 203,
        settings: Some(small_boxes(small_box_row_count())),
        ..SpanCase::new(&[5, 9], &[6, 2])
    };
    SpanScopeChecker.check([case]);
}

#[test]
fn one_channel_spans() {
    let plain = SpanCase {
        channel_count: 1,
        ..SpanCase::new(&[0, 7, 19], &[3, 0, 5])
    };
    let shifted = SpanCase {
        offset_group_count: Some(1),
        ..plain.clone()
    };
    SpanScopeChecker.check([plain, shifted]);
}

#[test]
fn more_spans_than_a_cube_has_units() {
    let helds: Vec<usize> = (0..300).map(|sequence| sequence % 11).collect();
    let case = SpanCase {
        tap_count: 2,
        settings: Some(small_boxes(1)),
        ..SpanCase::new(&[1; 300], &helds)
    };
    SpanScopeChecker.check([case]);
}

#[test]
fn a_ring_of_exactly_the_past_wraps() {
    let case = SpanCase {
        ring_column_count: TAP_COUNT - 1,
        ..SpanCase::new(&[2, 9], &[7, 5])
    };
    SpanScopeChecker.check([case]);
}

#[test]
fn a_past_as_long_as_a_box_is_read() {
    let box_row_count = small_box_row_count();
    let case = SpanCase {
        tap_count: box_row_count + 1,
        settings: Some(small_boxes(box_row_count)),
        ..SpanCase::new(&[2 * box_row_count + 1, 1], &[13, 6])
    };
    SpanScopeChecker.check([case]);
}

#[test]
fn rows_between_spans_stay_unwritten() {
    let case = SpanCase {
        gap_row_count: 2,
        ..SpanCase::new(&[4, 7, 1], &[1, 9, 3])
    };
    SpanScopeChecker.check([case]);
}

#[test]
fn a_table_is_read_by_its_strides() {
    let case = SpanCase {
        table_strides: [9, 2],
        ..SpanCase::new(&[4, 7, 1], &[1, 9, 3])
    };
    SpanScopeChecker.check([case]);
}
