//! Tests of the cube staged integer settings: what they prepare, the shared memory it holds, how it
//! reads its inputs' words, and its declines.

use super::*;
use crate::kernels::{GroupedLhs, MatmulIndex, MatmulPrepared, MatmulRoutineProblem, SlabRows};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::Dimension;
use cubecl::tile::launch::Decline;
use cubek_compose::MATMUL_GROUPED_ROWS_UNREAD;
use cubek_microkernel::matmul::MatmulOperands;
use cubek_microkernel::matmul::cube::CubeStagedIntegerMatmulMicrokernel;
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::ArithmeticInstruction;
use cubek_std::{Hardware, devices};

const BF16: ElemType = ElemType::Float(FloatKind::BF16);

fn at(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    settings: CubeStagedIntegerMatmulRoutineSettings,
) -> Result<MatmulPrepared, Decline> {
    MatmulPrepared::prepare(hw, problem, settings.into())
}

fn at_its_default(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
) -> Result<MatmulPrepared, Decline> {
    at(hw, problem, CubeStagedIntegerMatmulRoutineSettings::DEFAULT)
}

/// `value`s whose words run along `lined` of `dimensions`, under an `f16` scale a block of `block`
/// of them.
fn packed(
    value: QuantValue,
    block: u8,
    lined: Dimension,
    dimensions: [Dimension; 2],
) -> Option<Packing> {
    let (store, scales) = match lined == dimensions[0] {
        true => (
            QuantStore::PackedU32(1),
            BlockScale::per_block([block, 1], ScaleDtype::F16),
        ),
        false => (
            QuantStore::PackedU32(0),
            BlockScale::per_block([block], ScaleDtype::F16),
        ),
    };
    let scheme = QuantScheme::new(value, store).with_levels([scales]);
    Some(Packing {
        operand: Operand::of_scheme(&scheme, lined, dimensions).expect("blocks along the words"),
        scheme,
    })
}

/// `m × n`, `k` deep, of `lhs` against `rhs`.
fn product(
    [m, n, k]: [usize; 3],
    lhs: Option<Packing>,
    rhs: Option<Packing>,
) -> MatmulRoutineProblem {
    let packings = MatmulOperands {
        lhs,
        rhs,
        out: None,
    };
    MatmulRoutineProblem::packed(m, n, k, BF16, packings)
}

/// A product of 8-bit integers along `K` under blocks of `block`.
fn integers(shape: [usize; 3], block: u8) -> MatmulRoutineProblem {
    product(
        shape,
        packed(QuantValue::Q8S, block, K, [M, K]),
        packed(QuantValue::Q8S, block, K, [K, N]),
    )
}

/// It reads no feature: a device lacking every one runs each setting as the device that has them
/// does.
#[test]
fn every_setting_prepares_lacking_every_feature() {
    let full = devices::h100();
    let lacking = devices::lacking_every_feature(full.clone());
    for problem in [
        integers([512, 2048, 2048], 32),
        integers([37, 129, 96], 32),
        integers([64, 64, 256], 128),
        integers([64, 64, 256], 8),
    ] {
        for settings in CubeStagedIntegerMatmulRoutineSettings::packed_list(&full) {
            let [with, without] = [&full, &lacking].map(|hw| {
                let prepared = at(hw, &problem, settings);
                prepared.unwrap_or_else(|why| panic!("{settings}: {why}"))
            });
            let [with, without] = [&with, &without].map(MatmulPrepared::prepared_launch);
            assert_eq!(with.blueprint(), without.blueprint(), "{settings}");
            assert_eq!(
                with.operand_widths(),
                without.operand_widths(),
                "{settings}"
            );
        }
    }
}

/// Its units' work is counted at the rate of packed dot products, not of products of floats.
#[test]
fn its_work_is_counted_in_packed_dots() {
    let problem = integers([512, 2048, 2048], 32);
    let prepared = at_its_default(&devices::h100(), &problem).expect("the box fits");
    let work = prepared.estimate(&problem).work;
    let work = work.expect("a cube counts its units' work");
    assert_eq!(work.instruction, ArithmeticInstruction::PackedDot);
}

/// It serves every count of rows a tune key stands for, cutting each the box the key was raced on.
#[test]
fn every_row_count_is_cut_the_same_box() {
    let hw = devices::h100();
    for settings in CubeStagedIntegerMatmulRoutineSettings::packed_list(&hw) {
        let cut = |rows| {
            let problem = integers([rows, 2048, 2048], 32);
            let prepared = at(&hw, &problem, settings);
            let prepared = prepared.unwrap_or_else(|why| panic!("{settings}: {why}"));
            let launch = prepared.prepared_launch();
            (
                prepared.cube_block(),
                launch.operand_widths(),
                launch.blueprint().storage().clone(),
            )
        };
        let key = cut(32);
        for rows in [1, 7, 17, 31] {
            assert_eq!(cut(rows), key, "{settings} at {rows} rows");
        }
    }
}

/// A device whose cubes hold too few units for a box refuses it as unserved.
#[test]
fn a_device_too_small_for_a_box_declines_it() {
    let on_cpu = at_its_default(&devices::cpu_12(), &integers([512, 2048, 2048], 32));
    assert!(
        matches!(on_cpu, Err(ref why) if !why.is_broken()),
        "{on_cpu:?}"
    );
}

/// A ring whose stages in flight take more shared memory than a cube holds is refused.
#[test]
fn stages_past_the_shared_memory_are_declined() {
    let mut hw = devices::h100();
    devices::topology(&mut hw).max_shared_memory_size = 4 * 1024;
    let declined = at_its_default(&hw, &integers([512, 2048, 2048], 32));
    assert!(
        matches!(declined, Err(Decline::SharedMemoryPastDevice { .. })),
        "{declined:?}"
    );
}

/// The words one line of the lhs holds, prepared at the default for inputs that start `start_bytes`
/// into their buffers.
fn lhs_line_words(start_bytes: u64) -> usize {
    let problem = MatmulRoutineProblem {
        start_bytes: MatmulOperands {
            lhs: start_bytes,
            ..MatmulOperands::all(0)
        },
        ..integers([512, 2048, 2048], 32)
    };
    let prepared = at_its_default(&devices::h100(), &problem).expect("the box fits");
    let widths = prepared.prepared_launch().operand_widths();
    let [lhs, _, _] = widths.expect("a prepared matmul carries its widths");
    lhs
}

/// Words are read as many to a load as the device loads, and as many as where they start leaves
/// aligned.
#[test]
fn words_are_read_as_widely_as_their_start_admits() {
    assert_eq!(lhs_line_words(0), 4);
    assert_eq!(lhs_line_words(8), 2);
    assert_eq!(lhs_line_words(4), 1);
}

fn declined(problem: &MatmulRoutineProblem) -> Option<Decline> {
    at_its_default(&devices::h100(), problem).err()
}

/// It quantizes nothing: a float input on either side is refused.
#[test]
fn a_float_input_is_declined() {
    let shape = [512, 2048, 2048];
    let float = Some(CubeStagedIntegerMatmulMicrokernel::FLOAT_INPUT);
    let [lhs, rhs] = [[M, K], [K, N]].map(|dims| packed(QuantValue::Q8S, 32, K, dims));
    assert_eq!(declined(&product(shape, lhs, None)), float);
    assert_eq!(declined(&product(shape, None, rhs)), float);
    assert_eq!(
        declined(&MatmulRoutineProblem::dense(512, 2048, 2048, BF16)),
        float
    );
}

/// Four-bit integers, words across `K` and a table that groups the rows are no product it computes.
#[test]
fn other_values_words_across_k_and_grouped_rows_are_declined() {
    let shape = [512, 2048, 2048];
    let lhs = packed(QuantValue::Q8S, 32, K, [M, K]);
    let four_bits = product(shape, lhs, packed(QuantValue::Q4S, 32, K, [K, N]));
    assert_eq!(
        declined(&four_bits),
        Some(CubeStagedIntegerMatmulMicrokernel::OTHER_THAN_8_BIT_INTEGERS)
    );
    let along_n = product(shape, lhs, packed(QuantValue::Q8S, 32, N, [K, N]));
    assert_eq!(
        declined(&along_n),
        Some(CubeStagedIntegerMatmulMicrokernel::WORDS_ACROSS_K)
    );
    let grouped = MatmulRoutineProblem {
        index: Some(MatmulIndex::Slab {
            slabs: 4,
            rows: SlabRows::Grouped {
                lhs: GroupedLhs::Runs,
            },
        }),
        ..integers(shape, 32)
    };
    assert_eq!(declined(&grouped), Some(MATMUL_GROUPED_ROWS_UNREAD));
}
