//! The cube staged integer routine: a cube's units fill its stages with the codes of two inputs
//! packed in 8 bits and multiply them with the packed integer dot product, on any device whose cubes
//! hold the units and the shared memory a box asks.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_matmul::kernels::{
    CubeStagedIntegerMatmulRoutineSettings, MatmulIndexTable, MatmulPrepared,
    MatmulRoutineSettings, MatmulTensors,
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataVec, ScopeChecker};

use crate::matmul::Declines;
use crate::tiled::packed::{PackedFormat, PackedProduct, PackedSlabs, PackedSlabsSpec, Stored};
use crate::tiled::{ByRoutine, RoutineProduct, upload};

const HALF_SCALES: PackedFormat = PackedFormat::Q8HalfScales;

/// Both inputs packed along `k` in `format`.
fn both_in(format: PackedFormat) -> PackedProduct {
    PackedProduct::of(
        Stored::Packed { format, seed: 3 },
        Stored::Packed { format, seed: 5 },
    )
}

/// Every setting, at extents its boxes and stages divide and at ones they do not, a single row and a
/// single column among them, and each 8-bit format.
#[test]
fn every_setting_matches_the_dequantized_product() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let products = [
        both_in(HALF_SCALES).m(128).n(256).k(256),
        both_in(HALF_SCALES).m(33).n(77).k(96),
        both_in(HALF_SCALES).m(1).n(130).k(32),
        both_in(HALF_SCALES).m(300).n(1).k(160),
        both_in(PackedFormat::Q8).m(100).n(144).k(96),
        both_in(PackedFormat::Q8F).m(100).n(144).k(96),
    ];
    staged.check(staged.at(
        CubeStagedIntegerMatmulRoutineSettings::packed_list(staged.hw()),
        &products,
    ));
}

/// A weight a framework hands as the transposed view of the matrix that stores it, as a tied
/// embedding is, its rows of words dense or padded, beside inputs of two scale elements.
#[test]
fn the_lead_reads_a_transposed_view_and_scales_of_two_elements() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let lhs = Stored::Packed {
        format: HALF_SCALES,
        seed: 3,
    };
    let products = [
        PackedProduct::of(
            lhs,
            Stored::PackedViewedTransposed {
                format: HALF_SCALES,
                seed: 5,
                scale_pitch_bytes: None,
                word_pitch: None,
            },
        ),
        PackedProduct::of(
            lhs,
            Stored::PackedViewedTransposed {
                format: HALF_SCALES,
                seed: 5,
                scale_pitch_bytes: None,
                word_pitch: Some(32),
            },
        ),
        PackedProduct::of(
            lhs,
            Stored::Packed {
                format: PackedFormat::Q8,
                seed: 7,
            },
        ),
    ]
    .map(|product| product.m(100).n(144).k(96));
    staged.check(staged.at_lead(
        CubeStagedIntegerMatmulRoutineSettings::packed_list(staged.hw()),
        &products,
    ));
}

/// Some of the rows of a packed activation against some of the columns of a packed weight, both read
/// where they lie.
#[derive(Debug, Clone)]
struct WindowsOfRows;

impl WindowsOfRows {
    const DEPTH: usize = 96;
    /// The first row read of an input, how many are, and how many it stores.
    const LHS: [usize; 3] = [37, 66, 110];
    const RHS: [usize; 3] = [5, 45, 50];

    fn input(operand: MatmulOperand, [_, _, stored]: [usize; 3]) -> PackedSlabsSpec {
        PackedSlabsSpec {
            format: HALF_SCALES,
            operand,
            slabs: 1,
            rows: stored,
            k: Self::DEPTH,
            seed: stored,
        }
    }

    fn inputs() -> [(PackedSlabsSpec, [usize; 3]); 2] {
        [
            (MatmulOperand::Lhs, Self::LHS),
            (MatmulOperand::Rhs, Self::RHS),
        ]
        .map(|(operand, rows)| (Self::input(operand, rows), rows))
    }
}

impl RoutineProduct for WindowsOfRows {
    fn launch(
        &self,
        hw: &Hardware,
        client: &Client,
        settings: MatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline> {
        let [lhs, rhs] = Self::inputs().map(|(input, [first, count, _])| {
            PackedSlabs::new(client, input)
                .matrix()
                .window(first, count)
                .expect("the matrix holds the rows")
        });
        let shape = shape![Self::LHS[1], Self::RHS[1]];
        let (out, bound) = Self::poisoned(client, shape, ElemType::Float(FloatKind::BF16));
        let tensors = MatmulTensors::writing_into(client, lhs, rhs, bound, settings.rows_kind())?;
        MatmulPrepared::prepare(hw, &tensors.problem(), settings)?.launch(&tensors)?;
        Ok(out)
    }

    fn reference(&self) -> HostData {
        let [
            (lhs, [first_row, rows, _]),
            (rhs, [first_column, columns, _]),
        ] = Self::inputs().map(|(input, rows)| (input.dequantized(), rows));
        let out = (0..rows * columns)
            .map(|at| (first_row + at / columns, first_column + at % columns))
            .map(|(row, column)| {
                (0..Self::DEPTH)
                    .map(|k| lhs.cell(0, k, row) * rhs.cell(0, k, column))
                    .sum()
            })
            .collect();
        HostData::row_major(HostDataVec::F32(out), shape![rows, columns])
    }

    fn tolerance(&self) -> f32 {
        both_in(HALF_SCALES).tolerance()
    }
}

#[test]
fn the_lead_reads_a_window_of_either_inputs_rows() {
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check(staged.at_lead(
        CubeStagedIntegerMatmulRoutineSettings::packed_list(staged.hw()),
        &[WindowsOfRows],
    ));
}

/// The same packed rows against the slab of a packed stack each batch's entry names, the last entry
/// past the stack, so its batch sums nothing.
#[derive(Debug, Clone)]
struct RowsAgainstAStack;

impl RowsAgainstAStack {
    const ROWS: usize = 37;
    const COLUMNS: usize = 45;
    const DEPTH: usize = 96;
    const SLABS: usize = 3;
    const ENTRIES: [u32; 5] = [2, 0, 1, 2, Self::SLABS as u32];

    fn input(operand: MatmulOperand) -> PackedSlabsSpec {
        let (slabs, rows, seed) = match operand {
            MatmulOperand::Lhs => (1, Self::ROWS, 3),
            _ => (Self::SLABS, Self::COLUMNS, 5),
        };
        PackedSlabsSpec {
            format: HALF_SCALES,
            operand,
            slabs,
            rows,
            k: Self::DEPTH,
            seed,
        }
    }
}

impl RoutineProduct for RowsAgainstAStack {
    fn launch(
        &self,
        hw: &Hardware,
        client: &Client,
        settings: MatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline> {
        let lhs = PackedSlabs::new(client, Self::input(MatmulOperand::Lhs)).matrix();
        let rhs = PackedSlabs::new(client, Self::input(MatmulOperand::Rhs)).stack();
        let table = MatmulIndexTable::Slab {
            slabs: Self::SLABS,
            entries: upload(client, &[Self::ENTRIES.len()], &Self::ENTRIES),
            groups: None,
        };
        let shape = shape![Self::ENTRIES.len(), Self::ROWS, Self::COLUMNS];
        let (out, bound) = Self::poisoned(client, shape, ElemType::Float(FloatKind::BF16));
        let tensors = MatmulTensors::indexed(client, lhs, rhs, table, bound, settings.rows_kind())?;
        MatmulPrepared::prepare(hw, &tensors.problem(), settings)?.launch(&tensors)?;
        Ok(out)
    }

    fn reference(&self) -> HostData {
        let [rows, stack] =
            [MatmulOperand::Lhs, MatmulOperand::Rhs].map(|input| Self::input(input).dequantized());
        let cell = |slab: usize, row: usize, column: usize| -> f32 {
            (0..Self::DEPTH)
                .map(|k| rows.cell(0, k, row) * stack.cell(slab, k, column))
                .sum()
        };
        let cells = Self::ROWS * Self::COLUMNS;
        let out = Self::ENTRIES
            .iter()
            .flat_map(|&slab| (0..cells).map(move |at| (slab as usize, at)))
            .map(|(slab, at)| match slab < Self::SLABS {
                true => cell(slab, at / Self::COLUMNS, at % Self::COLUMNS),
                false => 0.0,
            })
            .collect();
        let shape = shape![Self::ENTRIES.len(), Self::ROWS, Self::COLUMNS];
        HostData::row_major(HostDataVec::F32(out), shape)
    }

    fn tolerance(&self) -> f32 {
        both_in(HALF_SCALES).tolerance()
    }
}

#[test]
fn every_setting_reads_the_slab_each_batch_names() {
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedIntegerMatmulRoutineSettings::packed_list(staged.hw()),
        &[RowsAgainstAStack],
    ));
}
