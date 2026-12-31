//! The word a cube of groups raises to the largest magnitude it writes, against the output read
//! back.

use crate::launch::row_reduce::{RowReduceLaunch, RowReduceMicrokernel, RowReduceSettings};
use crate::launch::{Lines, RowBatch};
use crate::row_reduce::{F32, RowReduceProgramKind};
use cubecl::features::AtomicUsage;
use cubecl::ir::{Type, UIntKind};
use cubecl::prelude::*;
use cubecl::zspace::shape;
use cubek_microkernel::map::{MapOperand, MapStep, MapStepOp};
use cubek_microkernel::row_reduce::RowReduceProgram;
use cubek_microkernel::row_reduce::cube::CubeGroupsRowReduceMicrokernelSettings;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, TestInput, TestOutcome, ValidationResult};

const ROWS: usize = 3;
const DIM: usize = 96;
const UNITS: usize = 16;
/// What the epilogue adds, which a row past the last one would write alone.
const SHIFT: f32 = 100.0;

/// `out = x + scalar0`, its amax recorded.
fn shifted() -> RowReduceProgram {
    let mut program = RowReduceProgramKind::MaxCenter.program();
    program.writes_amax = true;
    program.has_scalar_input = true;
    program.scalar_post.has_scalar_input = true;
    program.scalar_post.steps[0] = MapStep {
        op: MapStepOp::Identity,
        lhs: MapOperand::Input(1),
        rhs: MapOperand::Unused,
    };
    program.epilogue.steps[0] = MapStep {
        op: MapStepOp::Add,
        lhs: MapOperand::Input(0),
        rhs: MapOperand::Input(1),
    };
    program
}

/// Shifts `input`'s rows on `group_count` groups a cube and holds the word to what was written.
fn check_word(group_count: usize, input: Vec<f32>) {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
    if !hw
        .properties
        .atomic_type_usage(atomic)
        .is_superset(AtomicUsage::LoadStore | AtomicUsage::MinMax)
    {
        let why = "no u32 min/max atomics".to_string();
        TestOutcome::Validated(ValidationResult::Skipped(why)).enforce();
        return;
    }
    let settings = RowReduceSettings::CubeGroups {
        group: CubeGroupsRowReduceMicrokernelSettings::with_unit_count(UNITS),
        group_count,
    };
    let batch = RowBatch {
        rows: ROWS,
        dim: DIM,
    };
    let launch = RowReduceLaunch::new(
        &hw,
        shifted(),
        F32,
        batch,
        &settings,
        Lines::One,
        Lines::One,
    )
    .expect("a cube of groups runs everywhere");
    assert!(matches!(
        launch.microkernel,
        RowReduceMicrokernel::CubeGroups { microkernel, .. } if microkernel.unit_count() == UNITS
    ));
    let tensor = |values: Vec<f32>| {
        TestInput::builder(client.clone(), shape![1, ROWS, DIM])
            .dtype(F32)
            .custom(values)
            .generate_without_host_data()
    };
    let out = tensor(vec![-7.0; ROWS * DIM]);
    let word = client.create_from_slice(u32::as_bytes(&[0]));

    launch
        .launch(
            &client,
            tensor(input).binding(),
            None,
            None,
            out.clone().binding(),
            None,
            Some(SHIFT),
            Some(word.clone()),
        )
        .expect("the launch is admitted");

    let written = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    let largest = (0..ROWS * DIM)
        .map(|i| written.data.get_f32(i).abs())
        .fold(0.0, f32::max);
    let bytes = client.read_one(word).expect("read the word");
    assert_eq!(u32::from_bytes(&bytes)[0], largest.to_bits());
}

#[test]
fn a_group_past_the_last_row_raises_nothing() {
    let below_the_shift = RowBatch::eighths(ROWS * DIM)
        .into_iter()
        .map(|x| x - SHIFT / 2.0)
        .collect();

    check_word(ROWS + 1, below_the_shift);
}

/// Three groups of sixteen units leave a plane of 32 or 64 lanes partly filled.
#[test]
fn a_cube_of_a_partly_filled_last_plane_raises_what_it_writes() {
    let mut peaked = RowBatch::eighths(ROWS * DIM);
    peaked[ROWS * DIM - 1] = 5.0 * SHIFT;

    check_word(ROWS, peaked);
}
