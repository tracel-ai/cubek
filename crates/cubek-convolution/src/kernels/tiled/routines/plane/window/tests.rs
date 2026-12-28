//! Pure preparation tests for plane-window tiled convolution through `cubek-compose`.

use crate::components::ConvolutionOperation;
use crate::eval::benchmarks::{Conv2dElement, Conv2dProblem, problems};
use crate::kernels::tiled::routines::test_support::{cpu, dense, nvidia};
use crate::kernels::tiled::{
    B, CO, ConvBias, ConvDecline, ConvDimension, ConvLauncher, ConvProblem, ConvRoutineKind,
};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::ops::matmul::LhsVectorDimension;
use cubecl::tile::space::PlaneOrder;
use cubek_compose::{ContractMicrokernel, MicrokernelNode, PreparedLaunch};
use cubek_microkernel::matmul::MatmulOperands;
use cubek_std::{Hardware, devices};

const THREAD_COUNT: u32 = 12;
const CORE_COUNT: u32 = 12;
const SMT_THREAD_COUNT: u32 = 32;
const SMT_CORE_COUNT: u32 = 16;
const ODD_CHANNEL_COUNT: usize = 10;

/// One image of `f32` through `operation`, over the map and channels the tests share.
fn on(operation: ConvolutionOperation) -> ConvProblem {
    ConvProblem::from(&Conv2dProblem {
        operation,
        input_shape: [1, 64, 58, 58],
        element: Conv2dElement::F32,
        ..dense()
    })
}

/// A `f32` layer of one image over a 9 wide map: `channels_in` channels to 16 under a 3 wide
/// filter.
fn layer(operation: ConvolutionOperation, channels_in: usize) -> ConvProblem {
    ConvProblem::from(&Conv2dProblem {
        operation,
        input_shape: [1, channels_in, 9, 9],
        weight_shape: [16, channels_in, 3, 3],
        element: Conv2dElement::F32,
        ..dense()
    })
}

/// The `f32` forward of 64 channels over a 9 wide map, each channel under a filter of its own.
fn depthwise(bias: ConvBias) -> ConvProblem {
    ConvProblem {
        group_count: 64,
        in_channel_count: 1,
        out_channel_count: 1,
        bias,
        ..layer(ConvolutionOperation::Forward, 64)
    }
}

fn first_served(hw: &Hardware, problem: &ConvProblem) -> PreparedLaunch {
    ConvLauncher::prepare_first_plane_window(hw, problem).expect("a setting serves the problem")
}

/// The order of the planes of a cube of the prepared launch.
fn plane_order_of(prepared: &PreparedLaunch) -> PlaneOrder {
    prepared
        .blueprint()
        .partitioning()
        .levels()
        .iter()
        .find_map(|level| level.plane_order())
        .expect("the plane window routine launches planes")
        .clone()
}

/// The planes a cube of the prepared launch lays along the rows and the across dimension.
fn planes_of(prepared: &PreparedLaunch, problem: &ConvProblem) -> (usize, usize) {
    let roles = problem.roles();
    let order = plane_order_of(prepared);
    (
        order.block_along(roles.dimensions().m),
        roles
            .free
            .across
            .map_or(1, |across| order.block_along(across)),
    )
}

/// The units a cube of the prepared launch holds, which take the launch's tiles in turns: one-unit
/// planes, each holding one tile of a box of one.
fn units_of(prepared: &PreparedLaunch, problem: &ConvProblem) -> usize {
    let order = plane_order_of(prepared);
    for dimension in problem.roles().plane_dimensions() {
        assert_eq!(order.block_along(dimension), 1, "{dimension:?}");
    }
    order.planes_per_cube()
}

/// Every operation prepares at each block setting on a CPU runtime, with largest block then 1x1.
#[test]
fn every_operation_prepares_at_each_block_setting_on_a_cpu_runtime() {
    let hw = cpu(THREAD_COUNT, CORE_COUNT);
    let settings = ConvRoutineKind::plane_window_scope_settings(&hw);
    assert_eq!(settings.len(), 2);
    for operation in [
        ConvolutionOperation::Forward,
        ConvolutionOperation::BackwardData,
        ConvolutionOperation::BackwardWeight,
    ] {
        let problem = on(operation);
        let dims = problem.roles().dimensions();
        let expected_largest = match operation {
            ConvolutionOperation::BackwardWeight => (4, 8),
            _ => (4, 2),
        };
        for (scope, expected) in settings.iter().zip([expected_largest, (1, 1)]) {
            let prepared = PreparedLaunch::prepare_composable(&hw, &problem, scope)
                .unwrap_or_else(|refusal| panic!("{operation:?}: {refusal:?}"));
            let leaf = prepared.blueprint().partitioning().leaf();
            assert_eq!(
                (leaf.extent(dims.m), leaf.extent(dims.n)),
                expected,
                "{operation:?}"
            );
        }
    }
}

/// The window's units sum in the output's element, so a sum wider than it is refused.
#[test]
fn a_sum_wider_than_the_output_is_declined() {
    let hw = cpu(THREAD_COUNT, CORE_COUNT);
    let problem = ConvProblem {
        sum: ElemType::Float(FloatKind::F32),
        elements: MatmulOperands {
            out: ElemType::Float(FloatKind::F16),
            ..on(ConvolutionOperation::BackwardData).elements
        },
        ..on(ConvolutionOperation::BackwardData)
    };
    let refusal = ConvLauncher::prepare_first_plane_window(&hw, &problem).err();
    assert_eq!(refusal, Some(ConvDecline::SumWiderThanOutput.into()));
}

#[test]
fn a_depthwise_forward_prepares_at_each_block_setting_on_a_cpu_runtime() {
    let hw = cpu(THREAD_COUNT, CORE_COUNT);
    let problem = depthwise(ConvBias::Absent);
    for scope in ConvRoutineKind::plane_window_scope_settings(&hw) {
        let prepared = PreparedLaunch::prepare_composable(&hw, &problem, &scope);
        assert!(prepared.is_ok(), "{:?}", prepared.err());
    }
}

/// A bias has no output channel of a depthwise forward to read along.
#[test]
fn a_depthwise_forward_with_a_bias_is_declined() {
    let problem = depthwise(ConvBias::PerChannel);
    let hw = cpu(THREAD_COUNT, CORE_COUNT);
    let refusal = ConvLauncher::prepare_first_plane_window(&hw, &problem).err();
    assert_eq!(refusal, Some(ConvDecline::Depthwise.into()));
}

/// A forward reads its rhs along the channels as wide as its input, and writes its output a value
/// at a time.
#[test]
fn a_forward_reads_its_rhs_as_wide_as_its_input() {
    let hw = cpu(THREAD_COUNT, CORE_COUNT);
    let prepared = first_served(&hw, &on(ConvolutionOperation::Forward));
    let [lhs_w, rhs_w, out_w] = prepared.operand_widths().expect("widths");
    assert!(lhs_w > 1);
    assert_eq!(rhs_w, lhs_w);
    assert_eq!(out_w, 1);
}

/// An input vector not dividing the rows is narrowed to one that does, never declined.
#[test]
fn an_input_vector_not_dividing_the_rows_is_narrowed_not_declined() {
    let hw = cpu(THREAD_COUNT, CORE_COUNT);
    let problem = layer(ConvolutionOperation::BackwardWeight, ODD_CHANNEL_COUNT);
    let roles = problem.roles();
    let space = problem.space();
    for scope in ConvRoutineKind::plane_window_scope_settings(&hw) {
        let prepared = PreparedLaunch::prepare_composable(&hw, &problem, &scope)
            .expect("the setting prepares");
        let [lhs_w, ..] = prepared.operand_widths().expect("widths");
        assert!(
            LhsVectorDimension::of(
                &space.subspace(&roles.lhs),
                &space.subspace(&roles.rhs),
                &space.subspace(&roles.free.in_order().collect::<Vec<_>>()),
                lhs_w,
            )
            .is_ok()
        );
    }
}

/// The catalog problem named `name`, and the layer it states.
fn catalog_entry_named(name: &str) -> (ConvProblem, Conv2dProblem) {
    problems()
        .into_iter()
        .find_map(|entry| {
            (entry.id == name).then(|| (ConvProblem::from(&entry.value), entry.value))
        })
        .expect("the catalog lists the problem")
}

/// Units sweeping every cube take a core each, and the tiles go to them in turns.
#[test]
fn units_sweeping_every_cube_take_a_core_each() {
    let (problem, _) = catalog_entry_named("cpu_3x3_c64_56");
    for cores in [32, 16] {
        let hw = cpu(cores, cores);
        let units = units_of(&first_served(&hw, &problem), &problem);
        assert_eq!(units, cores as usize);
    }
}

/// A core's second hardware thread adds no unit.
#[test]
fn units_number_the_physical_cores_not_the_threads() {
    let (problem, _) = catalog_entry_named("cpu_3x3_c64_56");
    let hw = cpu(SMT_THREAD_COUNT, SMT_CORE_COUNT);
    assert_eq!(units_of(&first_served(&hw, &problem), &problem), 16);
}

/// No unit is launched idle: fewer tiles than cores take a unit each.
#[test]
fn fewer_tiles_than_cores_take_a_unit_each() {
    let (problem, _) = catalog_entry_named("cpu_narrow_c64_7");
    assert_eq!(
        units_of(
            &first_served(&cpu(SMT_THREAD_COUNT, SMT_CORE_COUNT), &problem),
            &problem
        ),
        14
    );
}

/// A GPU spreads its cubes rather than sweeping them, so it keeps the split covering the tiles in
/// the fewest cubes.
#[test]
fn a_gpu_keeps_the_fewest_cubes() {
    let hw = nvidia();
    let (problem, _) = catalog_entry_named("cpu_3x3_c64_56");
    assert_eq!(planes_of(&first_served(&hw, &problem), &problem), (14, 2));
}

/// A device whose plane width is a range lists no cube staged setting, and the plane window
/// routine still serves it. The problem is `f32`, since an `f16` one sums wider than its output
/// and is declined.
#[test]
fn the_plane_window_routine_serves_a_ranged_plane_width() {
    let mut hw = nvidia();
    let device = devices::topology(&mut hw);
    (device.plane_size_min, device.plane_size_max) = (32, 64);
    let problem = Conv2dProblem {
        element: Conv2dElement::F32,
        ..dense()
    };
    assert!(ConvLauncher::prepare_first_plane_window(&hw, &ConvProblem::from(&problem)).is_ok());
}

/// An element the device has no matrix instruction for is served by the plane window routine.
#[test]
fn the_plane_window_routine_serves_an_f32_problem_without_f32_instructions() {
    let problem = Conv2dProblem {
        element: Conv2dElement::F32,
        ..dense()
    };
    assert!(
        ConvLauncher::prepare_first_plane_window(&nvidia(), &ConvProblem::from(&problem)).is_ok()
    );
}

/// A depthwise forward needs no matrix instruction either.
#[test]
fn the_plane_window_routine_serves_a_depthwise_forward_without_f32_instructions() {
    let problem = depthwise(ConvBias::Absent);
    assert!(ConvLauncher::prepare_first_plane_window(&nvidia(), &problem).is_ok());
}

/// The planes are bounded on the rows, the columns, the dimension across and the outer ones, in
/// that order.
#[test]
fn a_plane_window_blueprint_bounds_its_plane_dimensions() {
    let problem = on(ConvolutionOperation::Forward);
    let prepared = first_served(&nvidia(), &problem);
    let Some(MicrokernelNode::Contract(ContractMicrokernel::PlaneWindow(node))) =
        prepared.blueprint().node_at(0)
    else {
        panic!("expected PlaneWindow");
    };
    let spatial = |dim| ConvDimension::Out(dim).as_dimension();
    assert_eq!(node.bounded_dims, [spatial(1), CO, spatial(0), B]);
}
