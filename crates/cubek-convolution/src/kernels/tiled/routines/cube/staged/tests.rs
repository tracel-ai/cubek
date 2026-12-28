//! Tests for cube-staged tiled convolution preparation through `cubek-compose`: which settings
//! decline which shapes, and the levels, widths, masking, and estimates each prepares.

use super::*;
use crate::components::ConvolutionOperation;
use crate::eval::benchmarks::{Conv2dElement, Conv2dProblem, settings};
use crate::kernels::tiled::routines::test_support::{
    cell_stating_cmma, cmma_8x32_only, cmma_f32_only, cmma_only, cmma_tf32_and_f32, cpu, dense,
    mma_only, nvidia, nvidia_tf32, problems,
};
use crate::kernels::tiled::{
    CI, ConvBias, ConvBinding, ConvDecline, ConvLauncher, ConvProblem, CubeStagedConvSettings, P,
};
use crate::launch::ConvolutionArgs;
use core::num::NonZeroUsize;
use cubecl::prelude::CubeCount;
use cubecl::tile::StageStorage;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::stage::RowChunks;
use cubek_compose::{ContractMicrokernel, MicrokernelNode, PreparedLaunch, WorkspacePolicy};
use cubek_matmul::kernels::MatmulReading;
use cubek_std::Hardware;
use cubek_std::devices::{self, topology};
use cubek_std::microkernel::{KernelEstimate, StageLayout};
use cubek_std::routine::EstimatedProblem;

fn list_settings(hw: &Hardware) -> Vec<CubeStagedConvSettings> {
    CubeStagedConvSettingsLister::on(hw)
        .map(|lister| lister.list())
        .unwrap_or_default()
}

fn prepare(
    hw: &Hardware,
    problem: &ConvProblem,
    settings: &CubeStagedConvSettings,
) -> Result<PreparedLaunch, Decline> {
    let scope = settings.to_scope_settings();
    PreparedLaunch::prepare_composable(hw, problem, &scope)
}

fn prepare_estimated(
    hw: &Hardware,
    problem: &ConvProblem,
    settings: &CubeStagedConvSettings,
) -> Result<PreparedLaunch, Decline> {
    let scope = settings.to_scope_settings();
    PreparedLaunch::prepare_composable_estimated(hw, problem, &scope, WorkspacePolicy::Absent, None)
}

fn conv2d_named(name: &str) -> Conv2dProblem {
    problems()
        .into_iter()
        .find(|(known, _)| *known == name)
        .expect("a catalog problem")
        .1
}

fn problem_named(name: &str) -> ConvProblem {
    ConvProblem::from(&conv2d_named(name))
}

/// On a device lacking every feature it reads (planes, stores reaching other cubes, atomics), every
/// setting it lists on the device that has them prepares or declines as unsupported.
#[test]
fn every_setting_prepares_or_declines_lacking_every_feature() {
    let lacking = devices::lacking_every_feature(nvidia());
    let problem = ConvProblem::from(&dense());
    for settings in list_settings(&nvidia()) {
        let problem = flattened(&problem, &settings);
        let prepared = prepare(&lacking, &problem, &settings);
        assert!(
            matches!(prepared, Ok(_) | Err(Decline::Unserved { .. })),
            "{settings}: {prepared:?}"
        );
    }
}

/// A few channels make a step of taps beside the channels, which both instructions serve.
#[test]
fn a_step_of_taps_is_served_by_either_instruction() {
    let problem = problem_named("few_channels_deep_filter");
    for hw in [nvidia(), cmma_only(), mma_only()] {
        for settings in [settings::F2X2_P2X2_T16, settings::F1X2_P1X2_T16] {
            assert!(prepare(&hw, &problem, &settings).is_ok(), "{settings}");
        }
    }
}

/// A cmma fragment's store cannot be cut short, so its output is masked and bounces; a manual mma
/// writes its own cells and masks only where the extent needs it.
#[test]
fn only_a_cmma_output_is_masked_to_bounce() {
    let problem = problem_named("channels_64");
    let masks_out = |hw| {
        prepare(&hw, &problem, &settings::F2X2_P2X2_T16)
            .expect("the setting prepares")
            .masks_out()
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
        prepare(&hw, &problem, &settings::F2X2_P2X2_T16)
            .expect("the setting prepares")
            .masks_out()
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
        let problem = flattened(&problem, &settings);
        prepare(&hw, &problem, &settings)
            .expect("the setting prepares")
            .masks_out()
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
        let declined = prepare(&hw, &problem, &settings::F2X2_P2X2_T16).err();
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
    let narrow = problem_named("map_7_wide");
    let settings = settings::F1X1_P1X2_T8.across(7);
    for (plane_width, most_units) in [(32, 256), (64, 512)] {
        let mut hw = cmma_8x32_only();
        let device = topology(&mut hw);
        device.plane_size_min = plane_width;
        device.plane_size_max = plane_width;
        device.max_units_per_cube = most_units;
        assert!(matches!(
            prepare(&hw, &narrow, &settings).err(),
            Some(Decline::CubePastDevice { .. })
        ));
    }
    assert!(prepare(&cmma_8x32_only(), &narrow, &settings).is_ok());
}

/// The catalog's 64 channel shape read as a data backward of `channels_out` output channels,
/// which it contracts.
fn data_backward_of_out_channels(channels_out: usize) -> ConvProblem {
    let forward = conv2d_named("channels_64");
    let [_, channels_in, kh, kw] = forward.weight_shape;
    ConvProblem::from(&Conv2dProblem {
        operation: ConvolutionOperation::BackwardData,
        weight_shape: [channels_out, channels_in, kh, kw],
        ..forward
    })
}

/// The output binds in lines, but one element wide where a stride's phases interleave its cells,
/// where a bias is added to it, and where it lies along the rows or its channels are apart.
#[test]
fn the_output_is_written_in_lines_where_its_cells_run_together() {
    let of = |operation, stride, bias| {
        ConvProblem::from(&Conv2dProblem {
            operation,
            bias,
            args: ConvolutionArgs {
                stride: [stride; 2],
                ..dense().args
            },
            ..dense()
        })
    };
    let written = |problem: &ConvProblem| {
        prepare(&nvidia(), problem, &settings::F2X2_P2X2_T16)
            .expect("the setting prepares")
            .operand_widths()
            .expect("contraction widths")[2]
    };
    use ConvolutionOperation::{BackwardData, BackwardWeight, Forward};
    assert!(written(&of(Forward, 1, ConvBias::Absent)) > 1);
    assert!(written(&of(BackwardData, 1, ConvBias::Absent)) > 1);
    assert_eq!(written(&of(BackwardWeight, 1, ConvBias::Absent)), 1);
    assert_eq!(written(&of(BackwardData, 2, ConvBias::Absent)), 1);
    assert_eq!(written(&of(Forward, 1, ConvBias::PerChannel)), 1);
    let mut channels_first = of(Forward, 1, ConvBias::Absent);
    channels_first.alignments.out =
        ElemAlignment::new(&[2, 56, 56, 64], &[64 * 56 * 56, 56, 1, 56 * 56]);
    assert_eq!(written(&channels_first), 1);
}

/// The width a flattened setting binds an output of `strides` at.
fn flattened_output_width(strides: [usize; 4]) -> usize {
    let settings = settings::F2X2_P2X2_T16.flattened();
    let mut problem = ConvProblem::from(&dense()).with_out_strides(strides.to_vec());
    problem.alignments.out = ElemAlignment::new(&[2, 56, 56, 64], &strides);
    prepare(&nvidia(), &flattened(&problem, &settings), &settings)
        .expect("the setting prepares")
        .operand_widths()
        .expect("contraction widths")[2]
}

/// Flattened positions step unevenly over an output with gaps between its rows, but its channels
/// still run together, so the output binds in the lines a dense one does.
#[test]
fn a_flattened_output_with_gapped_rows_is_written_in_lines() {
    let dense_rows = flattened_output_width([56 * 56 * 64, 56 * 64, 64, 1]);
    assert!(dense_rows > 1);
    assert_eq!(
        flattened_output_width([56 * 60 * 64, 60 * 64, 64, 1]),
        dense_rows
    );
}

/// A flattened output whose channels lie apart has no line to write.
#[test]
fn a_flattened_output_with_channels_apart_is_written_one_element_wide() {
    assert_eq!(flattened_output_width([64 * 56 * 56, 56, 1, 56 * 56]), 1);
}

/// A data backward reads its gradient back through the taps, so a box that overhangs the output
/// channels reads it one element wide, where whole boxes read vectors.
#[test]
fn a_data_backward_over_overhanging_channels_reads_one_element_wide() {
    let widths = |channels_out| {
        let settings = settings::F2X2_P2X2_T16;
        prepare(
            &nvidia(),
            &data_backward_of_out_channels(channels_out),
            &settings,
        )
        .expect("cmma serves whole steps of channels")
        .operand_widths()
        .expect("contraction widths")
    };
    assert!(widths(32)[0] > 1);
    assert_eq!(widths(24)[0], 1);
}

/// A few output channels make a data backward step of taps and channels, which both
/// instructions serve.
#[test]
fn a_data_backward_step_across_taps_is_served_by_either_instruction() {
    let problem = data_backward_of_out_channels(3);
    let settings = settings::F2X2_P2X2_T16;
    for hw in [nvidia(), cmma_only(), mma_only()] {
        assert!(prepare(&hw, &problem, &settings).is_ok());
    }
}

/// `problem` with its output positions flattened as `settings` run it, as a launch flattens it.
fn flattened(problem: &ConvProblem, settings: &CubeStagedConvSettings) -> ConvProblem {
    problem.clone().with_flatten(settings.flatten)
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
        let refusal = prepare(&cmma_only(), &problem, &settings).err();
        assert_eq!(refusal, Some(ConvDecline::StageNotInTiles.into()));
    }
}

/// A depthwise forward contracts its taps alone, with its channels a dimension of every operand:
/// no matrix instruction computes that.
#[test]
fn a_depthwise_forward_is_declined() {
    let problem = ConvProblem {
        group_count: 64,
        in_channel_count: 1,
        out_channel_count: 1,
        ..ConvProblem::from(&dense())
    };
    let refusal = prepare(&nvidia(), &problem, &settings::F2X2_P2X2_T16);
    assert_eq!(refusal.err(), Some(ConvDecline::Depthwise.into()));
}

/// The refusals the routine states for a setting its device lists: an instruction the device
/// lacks, output positions with nothing to flatten, and a stage past the device's shared memory.
fn named(refusal: &Decline) -> bool {
    [
        Decline::from(ConvDecline::InstructionUnoffered),
        Decline::from(ConvDecline::RowsNotPicked),
        Decline::from(ConvDecline::Unflattenable),
    ]
    .contains(refusal)
        || matches!(refusal, Decline::SharedMemoryPastDevice { .. })
}

/// Every listed setting prepares each problem or is declined by name.
#[test]
fn every_setting_prepares_or_is_declined_by_name() {
    for hw in [nvidia(), cmma_only(), mma_only()] {
        for (name, problem) in staged_problems() {
            for settings in list_settings(&hw) {
                let problem = flattened(&problem, &settings);
                let Err(refusal) = prepare(&hw, &problem, &settings) else {
                    continue;
                };
                assert!(named(&refusal), "{settings} on {name}: {refusal:?}");
            }
        }
    }
}

/// Some setting serves each problem, through either instruction.
#[test]
fn some_setting_serves_each_problem() {
    for hw in [nvidia(), cmma_only(), mma_only()] {
        for (name, problem) in staged_problems() {
            assert!(
                ConvLauncher::prepare_first_cube_staged(&hw, &problem).is_ok(),
                "no setting serves {name}"
            );
        }
    }
}

/// A forward contracts the input channels, and a flattened weight backward its flattened batch and
/// positions: the walk contracts its planes' `K`, laid over the roles.
#[test]
fn a_blueprint_names_the_contracted_dimension_of_its_roles() {
    let settings = settings::F2X2_P2X2_T16;
    let contracted = |problem: ConvProblem, settings: CubeStagedConvSettings| {
        let problem = flattened(&problem, &settings);
        let prepared = prepare(&nvidia(), &problem, &settings).expect("the setting prepares");
        let Some(MicrokernelNode::Contract(ContractMicrokernel::CubeStagedEpilogue(node))) =
            prepared.blueprint().node_at(0)
        else {
            panic!("expected CubeStagedEpilogue");
        };
        node.walk.contracted()
    };
    let weight = ConvProblem::from(&Conv2dProblem {
        operation: ConvolutionOperation::BackwardWeight,
        ..dense()
    });
    assert_eq!(contracted(ConvProblem::from(&dense()), settings), CI);
    assert_eq!(contracted(weight, settings.flattened()), P);
}

/// A stage's rows take the arrangement its instruction reads: padded for a cmma fragment, swizzled
/// for a manual mma.
#[test]
fn a_stage_arranges_its_rows_as_its_instruction_reads_them() {
    let problem = ConvProblem::from(&dense());
    let row_chunks = |hw: &Hardware| {
        let prepared = prepare(hw, &problem, &settings::F2X2_P2X2_T16).expect("prepares");
        match prepared.blueprint().storage() {
            StageStorage::Tiled { chunks, .. } => *chunks,
            storage => panic!("a convolution stages in tiles, not {storage:?}"),
        }
    };
    assert_eq!(row_chunks(&cmma_only()), RowChunks::Padded);
    assert_eq!(row_chunks(&mma_only()), RowChunks::Swizzled);
}

/// A device with no plane instruction lists no cube staged setting.
#[test]
fn a_device_with_no_plane_instruction_lists_no_cube_staged_setting() {
    assert!(list_settings(&cpu(12, 12)).is_empty());
    assert!(!list_settings(&nvidia()).is_empty());
}

/// Every listed setting that prepares a catalog problem on the device, with the problem it
/// prepared and the estimate of its launch.
fn estimates() -> Vec<(String, ConvProblem, KernelEstimate, CubeStagedConvSettings)> {
    let hw = nvidia();
    let mut estimates = Vec::new();
    for settings in list_settings(&hw) {
        for (name, problem) in staged_problems() {
            let problem = flattened(&problem, &settings);
            let Ok(prepared) = prepare_estimated(&hw, &problem, &settings) else {
                continue;
            };
            let estimate = prepared.estimate().expect("estimate requested").clone();
            estimates.push((name.to_string(), problem, estimate, settings));
        }
    }
    assert!(!estimates.is_empty(), "no setting prepares here");
    estimates
}

/// A cube's estimate holds the staging its partitioning places.
#[test]
fn an_estimate_holds_the_staging_its_partitioning_places() {
    for (name, _, estimate, settings) in estimates() {
        let staging = estimate.staging.as_ref().expect("a staging");
        assert!(estimate.work.is_some(), "{settings} on {name}: no work");
        assert!(!staging.reads.is_empty(), "{settings} on {name}");
    }
}

/// The cubes perform at least what the problem asks.
#[test]
fn the_cubes_perform_at_least_what_the_problem_asks() {
    for (name, problem, estimate, settings) in estimates() {
        let staging = estimate.staging.as_ref().expect("a staging");
        let performed = staging.operations * estimate.cubes.expect("a static grid") as f64;
        let useful = problem.demand().compute_ops as f64;
        assert!(performed >= useful, "{settings} on {name}");
    }
}

/// A flattened forward without groups has no dimension across, so planes spread across one are
/// declined by name.
#[test]
fn planes_across_a_flattened_forward_are_declined() {
    let settings = settings::F1X2_P1X2_T16.across(2).flattened();
    let problem = ConvProblem::from(&dense());
    let problem = flattened(&problem, &settings);
    assert_eq!(
        prepare(&nvidia(), &problem, &settings).err(),
        Some(ConvDecline::NothingAcross.into())
    );
}

/// Flattened rows hold the batch, so a batch whose boxes outnumber the grid's `Y` still prepares:
/// they ride `X`.
#[test]
fn flattened_rows_of_a_large_batch_ride_the_grid_x() {
    const BATCH_COUNT: usize = 2048;
    let settings = settings::F2X2_P2X2_T16.flattened();
    let large = Conv2dProblem {
        input_shape: [BATCH_COUNT, 64, 58, 58],
        ..dense()
    };
    let problem = flattened(&ConvProblem::from(&large), &settings);
    let prepared = prepare(&nvidia(), &problem, &settings).expect("the boxes fit the grid's X");
    let CubeCount::Static(x, ..) = prepared.grid().launch.cube_count else {
        panic!("a prepared grid states its cubes");
    };
    assert!(x as usize > u16::MAX as usize, "{x} cubes along X");
}

/// A flattened setting declines a problem that is not flattened, by name.
#[test]
fn a_flattened_setting_declines_an_unflattened_problem() {
    let problem = ConvProblem::from(&dense());
    let settings = settings::F2X2_P2X2_T16.flattened();
    assert_eq!(
        prepare(&nvidia(), &problem, &settings).err(),
        Some(ConvDecline::FlattenElsewhere.into())
    );
}

/// A phased data backward flattened is declined by `prepare` as unflattenable, before any role of
/// it is read.
#[test]
fn a_phased_data_backward_flattened_is_declined_by_prepare() {
    let phased = ConvProblem::from(&Conv2dProblem {
        input_shape: [2, 4, 10, 8],
        weight_shape: [4, 4, 3, 3],
        args: ConvolutionArgs {
            stride: [2; 2],
            padding: [1; 2],
            dilation: [1; 2],
        },
        operation: ConvolutionOperation::BackwardData,
        element: Conv2dElement::F32,
        bias: ConvBias::Absent,
    });
    let settings = settings::F2X2_P2X2_T16.flattened();
    let problem = flattened(&phased, &settings);
    assert_eq!(
        prepare(&nvidia(), &problem, &settings).err(),
        Some(ConvDecline::Unflattenable.into())
    );
}

/// A setting whose instruction has rows the device offers none of is declined by name.
#[test]
fn a_setting_of_rows_the_device_does_not_offer_is_declined() {
    let problem = ConvProblem::from(&dense());
    assert_eq!(
        prepare(&cmma_8x32_only(), &problem, &settings::F2X2_P2X2_T16).err(),
        Some(ConvDecline::RowsNotPicked.into())
    );
}

/// A setting whose planes issue one instruction together is declined by name.
#[test]
fn a_plane_group_setting_is_declined() {
    let problem = ConvProblem::from(&dense());
    let mut settings = settings::F2X2_P2X2_T16;
    settings.microkernel.plane.holder = ComputeScope::PlaneGroup { planes: 4 };
    assert_eq!(
        prepare(&nvidia(), &problem, &settings).err(),
        Some(ConvDecline::WgmmaUnserved.into())
    );
}

/// A problem that may be rounded to tf32 is where the device offers an instruction of the setting's
/// rows over it, and runs exactly where only `f32` has one.
#[test]
fn a_problem_that_may_be_rounded_runs_exactly_without_tf32() {
    let problem = ConvProblem {
        reading: MatmulReading::RoundedTf32,
        ..ConvProblem::from(&Conv2dProblem {
            element: Conv2dElement::F32,
            ..dense()
        })
    };
    let converts = |hw, rows| {
        let settings = CubeStagedConvSettings {
            rows: NonZeroUsize::new(rows).unwrap(),
            ..settings::F2X2_P2X2_T16
        };
        let prepared = prepare(&hw, &problem, &settings).expect("the setting prepares");
        ConvBinding::converts_inputs(&prepared)
    };
    assert!(converts(nvidia_tf32(), 16));
    assert!(!converts(cmma_f32_only(), 16));
    assert!(converts(cmma_tf32_and_f32(), 16));
    assert!(!converts(cmma_tf32_and_f32(), 8));
}
