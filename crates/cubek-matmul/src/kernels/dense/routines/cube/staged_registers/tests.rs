//! Tests of the cube staged registers settings: what it prepares, how it reads each input's buffer,
//! and its declines.

use super::*;
use crate::kernels::{MatmulIndex, MatmulPrepared, MatmulRoutineProblem, SlabRows};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::Dimension;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::cube::{
    CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{
    MatmulDestination, MatmulLayout, MatmulLines, MatmulOperand, MatmulOperands,
};
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::{Hardware, devices};

const BF16: ElemType = ElemType::Float(FloatKind::BF16);
const F32: ElemType = ElemType::Float(FloatKind::F32);

fn at(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    settings: CubeStagedRegistersMatmulRoutineSettings,
) -> Result<MatmulPrepared, Decline> {
    MatmulPrepared::prepare(hw, problem, settings.into())
}

fn at_its_default(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
) -> Result<MatmulPrepared, Decline> {
    at(
        hw,
        problem,
        CubeStagedRegistersMatmulRoutineSettings::DEFAULT,
    )
}

/// How each input of a prepared launch is read.
fn lines_of(prepared: &MatmulPrepared) -> MatmulOperands<MatmulLines> {
    let meta = prepared.prepared_launch().contract_meta();
    meta.expect("a prepared matmul carries its binding").lines
}

/// `m × n`, `k` deep, against a rhs laid along `K`.
fn against_a_col_rhs(m: usize, n: usize, k: usize, element: ElemType) -> MatmulRoutineProblem {
    MatmulRoutineProblem::dense(m, n, k, element).laid(MatmulOperand::Rhs, MatmulLayout::Col)
}

/// 8-bit values whose words and blocks of 32 run along `lined` of `dimensions`.
fn q8_along(lined: Dimension, dimensions: [Dimension; 2]) -> Packing {
    let (store, block) = match lined == dimensions[0] {
        true => (
            QuantStore::PackedU32(1),
            BlockScale::per_block([32, 1], ScaleDtype::F16),
        ),
        false => (
            QuantStore::PackedU32(0),
            BlockScale::per_block([32], ScaleDtype::F16),
        ),
    };
    let scheme = QuantScheme::new(QuantValue::Q8S, store).with_levels([block]);
    Packing {
        operand: Operand::of_scheme(&scheme, lined, dimensions).expect("blocks along the words"),
        scheme,
    }
}

fn against_q8(lined: Dimension) -> MatmulRoutineProblem {
    let packings = MatmulOperands {
        rhs: Some(q8_along(lined, [K, N])),
        ..MatmulOperands::all(None)
    };
    MatmulRoutineProblem::packed(512, 2048, 2048, BF16, packings)
}

/// It reads no feature: a device lacking every one runs each setting, against a float rhs and a
/// packed one, as the device that has them does.
#[test]
fn every_setting_prepares_lacking_every_feature() {
    let full = devices::h100();
    let lacking = devices::lacking_every_feature(full.clone());
    let problems = [
        MatmulRoutineProblem::dense(512, 2048, 2048, BF16),
        against_a_col_rhs(37, 129, 53, F32),
        against_q8(K),
        against_q8(N),
    ];
    for problem in &problems {
        for settings in CubeStagedRegistersMatmulRoutineSettings::list(&full) {
            let [with, without] = [&full, &lacking].map(|hw| {
                let prepared = at(hw, problem, settings);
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

/// A device whose cubes hold too few units for a box refuses it as unserved, and one whose shared
/// memory holds the smallest box runs it.
#[test]
fn a_device_too_small_for_a_box_declines_it() {
    let problem = MatmulRoutineProblem::dense(512, 2048, 2048, BF16);
    let on_cpu = at_its_default(&devices::cpu_12(), &problem);
    assert!(
        matches!(on_cpu, Err(ref why) if !why.is_broken()),
        "{on_cpu:?}"
    );

    let hw = devices::wgpu_no_subgroups();
    let served = CubeStagedRegistersMatmulRoutineSettings::list(&hw)
        .into_iter()
        .filter(|&settings| at(&hw, &problem, settings).is_ok())
        .count();
    assert!(served > 0, "no box fits {hw:?}");
}

/// The device whose cubes hold `kibibytes` of shared memory.
fn holding_kibibytes(kibibytes: usize) -> Hardware {
    let mut hw = devices::h100();
    devices::topology(&mut hw).max_shared_memory_size = kibibytes * 1024;
    hw
}

/// A ring whose stages in flight take more shared memory than a cube holds is refused, and one of a
/// smaller box in the same room runs.
#[test]
fn stages_past_the_shared_memory_are_declined() {
    let hw = holding_kibibytes(11);
    let default = at_its_default(&hw, &against_q8(K));
    assert!(
        matches!(default, Err(Decline::SharedMemoryPastDevice { .. })),
        "{default:?}"
    );
    let small = CubeStagedRegistersMatmulRoutineSettings {
        microkernel: CubeStagedRegistersMatmulMicrokernelSettings::SMALL,
    };
    let small = at(&hw, &against_q8(K), small);
    assert!(small.is_ok(), "{small:?}");
}

/// A box whose stages would not fit decoded holds a 16-bit float input as it is stored.
#[test]
fn a_float_input_is_staged_as_stored_where_decoded_it_would_not_fit() {
    let lhs_lines =
        |hw: &Hardware| lines_of(&at_its_default(hw, &against_q8(K)).expect("both rings fit")).lhs;
    assert_eq!(lhs_lines(&holding_kibibytes(16)), MatmulLines::Words);
    assert_eq!(lhs_lines(&holding_kibibytes(14)), MatmulLines::AsStored);
}

/// A box over several scale blocks of `N` takes the room of the same box over one: its stages hold
/// the lhs once, not once a block.
#[test]
fn a_box_over_several_blocks_takes_no_more_shared_memory() {
    let shared_memory = |problem| {
        let prepared = at_its_default(&devices::h100(), &problem).expect("the ring fits");
        prepared.grid().shared_memory
    };
    assert_eq!(shared_memory(against_q8(N)), 16 * 1024);
    assert_eq!(shared_memory(against_q8(K)), 16 * 1024);
}

/// How the rhs of `problem` is read at the default, and how many of its values a line holds.
fn rhs_read(problem: &MatmulRoutineProblem) -> (MatmulLines, usize) {
    let prepared =
        at_its_default(&devices::strix_halo(), problem).unwrap_or_else(|why| panic!("{why}"));
    let widths = prepared.prepared_launch().operand_widths();
    let [_, rhs_width, _] = widths.expect("a prepared matmul carries its widths");
    (lines_of(&prepared).rhs, rhs_width)
}

/// A col rhs is read in runs of `K` that land across the stage where its rows and the problem's
/// edge leave them whole, in the order of its buffer where an odd column count cuts them, and an
/// element at a time where its rows start partway into a word.
#[test]
fn a_col_rhs_is_read_as_its_buffer_admits() {
    use MatmulLines::{AsStored, Words, WordsAlongK};
    assert_eq!(
        rhs_read(&against_a_col_rhs(512, 2048, 2048, BF16)),
        (WordsAlongK, 8)
    );
    assert_eq!(
        rhs_read(&against_a_col_rhs(512, 2049, 2048, BF16)),
        (Words, 8)
    );
    assert_eq!(
        rhs_read(&against_a_col_rhs(512, 2048, 2047, BF16)),
        (AsStored, 1)
    );
}

/// A row rhs is read along `N` out of its words, and element by element where its rows start
/// partway into one.
#[test]
fn a_row_rhs_is_read_along_its_rows() {
    let row = |n| MatmulRoutineProblem::dense(512, n, 2048, BF16);
    assert_eq!(rhs_read(&row(2048)), (MatmulLines::Words, 8));
    assert_eq!(rhs_read(&row(2047)), (MatmulLines::AsStored, 1));
}

/// A packed rhs is read out of its words whichever way they run: a stage's depth at once along
/// `K`, and as widely as the device loads words along `N`.
#[test]
fn a_packed_rhs_is_read_along_its_words() {
    assert_eq!(rhs_read(&against_q8(K)), (MatmulLines::WordsAlongK, 8));
    assert_eq!(rhs_read(&against_q8(N)), (MatmulLines::AsStored, 16));
}

/// A float rhs beside a packed lhs is read along its rows even where its caller laid it along `K`,
/// an element at a time: a launch binds it in rows.
#[test]
fn a_float_rhs_beside_a_packed_lhs_is_read_along_its_rows() {
    let packings = MatmulOperands {
        lhs: Some(q8_along(K, [M, K])),
        ..MatmulOperands::all(None)
    };
    let in_rows = MatmulRoutineProblem::packed(512, 2048, 2048, BF16, packings);
    assert_eq!(rhs_read(&in_rows), (MatmulLines::Words, 8));
    let along_k = in_rows.laid(MatmulOperand::Rhs, MatmulLayout::Col);
    assert_eq!(rhs_read(&along_k), (MatmulLines::AsStored, 1));
}

/// A table that groups the rows, and an lhs packed along them, are no product a box of the output
/// reads.
#[test]
fn grouped_rows_and_an_lhs_packed_along_its_rows_are_declined() {
    let hw = devices::strix_halo();
    let grouped = MatmulRoutineProblem {
        index: Some(MatmulIndex::Slab {
            slabs: 4,
            rows: SlabRows::Grouped {
                lhs: crate::kernels::GroupedLhs::Runs,
            },
        }),
        ..MatmulRoutineProblem::dense(512, 2048, 2048, BF16)
    };
    assert_eq!(
        at_its_default(&hw, &grouped).err(),
        Some(cubek_compose::MATMUL_GROUPED_ROWS_UNREAD)
    );
    let lhs_along_rows = MatmulRoutineProblem::packed(
        512,
        2048,
        2048,
        BF16,
        MatmulOperands {
            lhs: Some(q8_along(M, [M, K])),
            ..MatmulOperands::all(None)
        },
    );
    assert_eq!(
        at_its_default(&hw, &lhs_along_rows).err(),
        Some(CubeStagedRegistersMatmulMicrokernel::LHS_PACKED_ALONG_ROWS)
    );
}

/// It runs no plane operation, so a sink attached to its output reaches a device without subgroups
/// too.
#[test]
fn a_sink_is_served_without_subgroups() {
    let hw = devices::wgpu_no_subgroups();
    let problem = MatmulRoutineProblem {
        destination: MatmulDestination::Sink,
        ..MatmulRoutineProblem::dense(512, 2048, 2048, BF16)
    };
    let served = CubeStagedRegistersMatmulRoutineSettings::list(&hw)
        .into_iter()
        .filter(|&settings| at(&hw, &problem, settings).is_ok())
        .count();
    assert!(served > 0, "no box serves a sink on {hw:?}");
}
