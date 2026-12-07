//! Tests for the cube staged convolution routine: which settings decline which shapes, and the
//! levels each prepares.

use super::*;
use crate::components::ConvolutionOperation;
use crate::eval::benchmarks::Conv2dProblem;
use crate::eval::benchmarks::settings;
use crate::kernels::tiled::routines::test_support::{
    cell_stating_cmma, cmma_8x32_only, cmma_only, dense, mma_only, nvidia, problems,
};
use crate::kernels::tiled::{ConvDecline, ConvProblem, ConvRoutine, CubeStagedConvSettings};
use crate::launch::ConvolutionArgs;
use cubecl::prelude::CubeCount;
use cubecl::tile::launch::Decline;
use cubek_std::devices::{self, topology};
use cubek_std::microkernel::{KernelEstimate, StageLayout};
use cubek_std::routine::EstimatedProblem;
use cubek_std::routine::Routine;

fn conv2d(name: &str) -> Conv2dProblem {
    problems()
        .into_iter()
        .find(|(known, _)| *known == name)
        .expect("a catalog problem")
        .1
}

fn problem(name: &str) -> ConvProblem {
    ConvProblem::from(&conv2d(name))
}

/// A few channels make a step of taps beside the channels, which both instructions serve.
#[test]
fn a_step_of_taps_is_served_by_either_instruction() {
    let problem = problem("few_channels_deep_filter");
    for hw in [nvidia(), cmma_only(), mma_only()] {
        for settings in [settings::F2X2_P2X2_T16, settings::F1X2_P1X2_T16] {
            assert!(
                CubeStagedConvRoutine::prepare(&hw, &problem, &settings).is_ok(),
                "{settings}"
            );
        }
    }
}

/// A cmma fragment's store cannot be cut short, so its output is masked and bounces; a manual mma
/// writes its own cells and masks only where the extent needs it.
#[test]
fn only_a_cmma_output_is_masked_to_bounce() {
    let problem = problem("channels_64");
    let masks_out = |hw| {
        CubeStagedConvRoutine::prepare(&hw, &problem, &settings::F2X2_P2X2_T16)
            .expect("the setting prepares")
            .0
            .masks_out
    };
    assert!(masks_out(nvidia()));
    assert!(!masks_out(mma_only()));
}

/// Where the target states which unit holds which cell, a cmma fragment needs no scratch, and only
/// an output whose rows its store cannot step through is masked: a weight backward's, laid with its
/// rows innermost, and a strided data backward's, whose phases interleave.
#[test]
fn a_cmma_output_whose_rows_are_not_stored_in_turn_is_masked() {
    let hw = cell_stating_cmma();
    let masks_out = |operation, stride| {
        let problem = ConvProblem::from(&Conv2dProblem {
            operation,
            args: ConvolutionArgs {
                stride: [stride; 2],
                ..dense().args
            },
            ..dense()
        });
        CubeStagedConvRoutine::prepare(&hw, &problem, &settings::F2X2_P2X2_T16)
            .expect("the setting prepares")
            .0
            .masks_out
    };
    assert!(masks_out(ConvolutionOperation::BackwardWeight, 1));
    assert!(masks_out(ConvolutionOperation::BackwardData, 2));
    assert!(!masks_out(ConvolutionOperation::Forward, 1));
    assert!(!masks_out(ConvolutionOperation::Forward, 2));
    assert!(!masks_out(ConvolutionOperation::BackwardData, 1));
}

/// The same target masks an output whose strides are not rows: its channels apart, or flattened
/// positions that step unevenly from one row of the map to the next.
#[test]
fn a_cmma_output_bound_at_other_strides_than_rows_is_masked() {
    let hw = cell_stating_cmma();
    let problem = ConvProblem::from(&dense());
    let masks_out = |settings: CubeStagedConvSettings, strides: [usize; 4]| {
        let problem = problem.clone().with_out_strides(strides.to_vec());
        let problem = flattened(&problem, &settings).expect("a forward flattens");
        CubeStagedConvRoutine::prepare(&hw, &problem, &settings)
            .expect("the setting prepares")
            .0
            .masks_out
    };
    let whole = settings::F2X2_P2X2_T16;
    let (dense, gapped_rows) = (
        [56 * 56 * 64, 56 * 64, 64, 1],
        [56 * 60 * 64, 60 * 64, 64, 1],
    );
    let channels_first = [64 * 56 * 56, 56, 1, 56 * 56];
    for settings in [whole, whole.flattened()] {
        assert!(!masks_out(settings, dense));
        assert!(masks_out(settings, channels_first));
    }
    assert!(!masks_out(whole, gapped_rows));
    assert!(masks_out(whole.flattened(), gapped_rows));
}

/// A device with no matrix instruction and no plane operations, as a CPU runtime, is declined by
/// name before anything is placed.
#[test]
fn a_device_with_no_matrix_instruction_or_planes_declines_every_problem() {
    let hw = devices::cpu_12();
    for (name, problem) in staged_problems() {
        let declined =
            CubeStagedConvRoutine::prepare(&hw, &problem, &settings::F2X2_P2X2_T16).err();
        assert_eq!(
            declined,
            Some(Decline::from(ConvDecline::InstructionUnoffered)),
            "{name}"
        );
    }
}

/// A split holding more planes than a cube of the device spawns is refused by name before any
/// launch, at either plane width, on a device whose tile picks the eight-row instruction.
#[test]
fn planes_across_past_the_cube_are_refused_by_name() {
    let narrow = problem("map_7_wide");
    let settings = settings::F1X1_P1X2_T8.across(7);
    for (plane_width, most_units) in [(32, 256), (64, 512)] {
        let mut hw = cmma_8x32_only();
        let device = topology(&mut hw);
        device.plane_size_min = plane_width;
        device.plane_size_max = plane_width;
        device.max_units_per_cube = most_units;
        assert!(matches!(
            CubeStagedConvRoutine::prepare(&hw, &narrow, &settings).err(),
            Some(Decline::CubePastDevice { .. })
        ));
    }
    assert!(CubeStagedConvRoutine::prepare(&cmma_8x32_only(), &narrow, &settings).is_ok());
}

/// The catalog's 64 channel shape read as a data backward of `channels_out` output channels,
/// which it contracts.
fn data_backward(channels_out: usize) -> ConvProblem {
    let forward = conv2d("channels_64");
    let [_, channels_in, kh, kw] = forward.weight_shape;
    ConvProblem::from(&Conv2dProblem {
        operation: ConvolutionOperation::BackwardData,
        weight_shape: [channels_out, channels_in, kh, kw],
        ..forward
    })
}

/// A data backward reads its gradient back through the taps, so a box that overhangs the output
/// channels reads it one element wide, where whole boxes read vectors.
#[test]
fn a_data_backward_over_overhanging_channels_reads_one_element_wide() {
    let widths = |channels_out| {
        let settings = settings::F2X2_P2X2_T16;
        CubeStagedConvRoutine::prepare(&nvidia(), &data_backward(channels_out), &settings)
            .expect("cmma serves whole steps of channels")
            .0
            .widths
    };
    assert!(widths(32).lhs > 1);
    assert_eq!(widths(24).lhs, 1);
}

/// A few output channels make a data backward step of taps and channels, which both
/// instructions serve.
#[test]
fn a_data_backward_step_across_taps_is_served_by_either_instruction() {
    let problem = data_backward(3);
    let settings = settings::F2X2_P2X2_T16;
    for hw in [nvidia(), cmma_only(), mma_only()] {
        assert!(CubeStagedConvRoutine::prepare(&hw, &problem, &settings).is_ok());
    }
}

/// `problem` with its output positions flattened as `settings` run it, as a launch flattens it.
fn flattened(
    problem: &ConvProblem,
    settings: &CubeStagedConvSettings,
) -> Result<ConvProblem, Decline> {
    problem
        .clone()
        .with_flatten(CubeStagedConvRoutine::flatten(settings))
}

/// The catalog problems as the launch states them.
fn staged_problems() -> Vec<(&'static str, ConvProblem)> {
    problems()
        .into_iter()
        .map(|(name, problem)| (name, ConvProblem::from(&problem)))
        .collect()
}

/// A stage layout that is not cut into tiles of the instruction is declined by name.
#[test]
fn a_stage_not_in_tiles_is_declined() {
    let problem = ConvProblem::from(&dense());
    for layout in [StageLayout::Strided, StageLayout::PaddedRows] {
        let mut settings = settings::F2X2_P2X2_T16;
        settings.microkernel.stage_layout = layout;
        let refusal = CubeStagedConvRoutine::prepare(&cmma_only(), &problem, &settings).err();
        assert_eq!(refusal, Some(ConvDecline::StageNotInTiles.into()));
    }
}

/// The refusals the routine states for a setting its device lists: an instruction the device
/// lacks, output positions with nothing to flatten, a window that flattens to no fewer cells, and a
/// stage past the device's shared memory.
fn named(refusal: &Decline) -> bool {
    [
        Decline::from(ConvDecline::InstructionUnoffered),
        Decline::from(ConvDecline::RowsNotPicked),
        Decline::from(ConvDecline::Unflattenable),
        Decline::from(ConvDecline::WindowNoTighter),
    ]
    .contains(refusal)
        || matches!(refusal, Decline::SharedMemoryPastDevice { .. })
}

/// Every listed setting prepares each problem or is declined by name, and some setting serves
/// each problem, through either instruction.
#[test]
fn every_setting_prepares_or_declines_by_name() {
    for hw in [nvidia(), cmma_only(), mma_only()] {
        for (name, problem) in staged_problems() {
            for settings in CubeStagedConvRoutine::settings(&hw) {
                let Err(refusal) = flattened(&problem, &settings)
                    .and_then(|problem| CubeStagedConvRoutine::prepare(&hw, &problem, &settings))
                else {
                    continue;
                };
                assert!(named(&refusal), "{settings} on {name}: {refusal:?}");
            }
            assert!(
                CubeStagedConvRoutine::prepare_first_served(&hw, &problem).is_ok(),
                "no setting serves {name}"
            );
        }
    }
}

/// A cube's estimate holds the staging its partitioning places, and the cubes perform at least
/// what the problem asks.
#[test]
fn every_setting_estimates_whole() {
    let hw = nvidia();
    let mut prepared = 0;
    for settings in CubeStagedConvRoutine::settings(&hw) {
        for (name, problem) in staged_problems() {
            let Ok(problem) = flattened(&problem, &settings) else {
                continue;
            };
            let Ok((blueprint, grid)) = CubeStagedConvRoutine::prepare(&hw, &problem, &settings)
            else {
                continue;
            };
            prepared += 1;
            let mut estimate = KernelEstimate::from(&grid);
            CubeStagedConvRoutine::estimate(&problem, &blueprint, &grid, &mut estimate);
            let staging = estimate.staging.as_ref().expect("a staging");
            assert!(estimate.work.is_some(), "{settings} on {name}: no work");
            assert!(!staging.reads.is_empty(), "{settings} on {name}");
            let performed = staging.operations * estimate.cubes.expect("a static grid") as f64;
            let useful = problem.demand().compute_ops as f64;
            assert!(performed >= useful, "{settings} on {name}");
        }
    }
    assert!(prepared > 0, "no setting prepares here");
}

/// A flattened forward without groups has no dimension across, so planes spread across one are
/// declined by name.
#[test]
fn planes_across_a_flattened_forward_are_declined() {
    let settings = settings::F1X2_P1X2_T16.across(2).flattened();
    let problem = ConvProblem::from(&dense());
    let problem = flattened(&problem, &settings).expect("a 2D forward flattens");
    assert_eq!(
        CubeStagedConvRoutine::prepare(&nvidia(), &problem, &settings).err(),
        Some(ConvDecline::NothingAcross.into())
    );
}

/// Few channels leave a step of taps and channels mostly padding, which the flattened window fills,
/// so it is served; many channels fill a step already, so it is declined by name.
#[test]
fn a_flattened_window_is_served_where_it_walks_fewer_cells() {
    let settings = settings::F2X2_P2X2_T16.window_flattened().width_one();
    let prepare = |problem: ConvProblem| {
        let problem = flattened(&problem, &settings).expect("a forward flattens its window");
        CubeStagedConvRoutine::prepare(&nvidia(), &problem, &settings).err()
    };
    assert_eq!(prepare(problem("few_channels_deep_filter")), None);
    assert_eq!(
        prepare(problem("channels_64")),
        Some(ConvDecline::WindowNoTighter.into())
    );
}

/// Flattened rows hold the batch, so a batch whose boxes outnumber the grid's `Y` still prepares:
/// they ride `X`.
#[test]
fn flattened_rows_of_a_large_batch_ride_the_grid_x() {
    const BATCH: usize = 2048;
    let settings = settings::F2X2_P2X2_T16.flattened();
    let large = Conv2dProblem {
        input_shape: [BATCH, 64, 58, 58],
        ..dense()
    };
    let problem = flattened(&ConvProblem::from(&large), &settings).expect("a 2D forward flattens");
    let (_, grid) = CubeStagedConvRoutine::prepare(&nvidia(), &problem, &settings)
        .expect("the boxes fit the grid's X");
    let CubeCount::Static(x, ..) = grid.launch.cube_count else {
        panic!("a prepared grid states its cubes");
    };
    assert!(x as usize > u16::MAX as usize, "{x} cubes along X");
}
