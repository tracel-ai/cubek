use super::{ConvStep, ConvTiles};
use crate::components::ConvolutionOperation;
use crate::eval::benchmarks::Conv2dProblem;
use crate::eval::benchmarks::settings;
use crate::kernels::tiled::routines::test_support::{
    cmma_only, dense, few_channels_deep_filter, mma_only,
};
use crate::kernels::tiled::{ConvFlatten, ConvProblem, CubeStagedConvSettings};
use cubecl::tile::StageStorage;
use cubecl::tile::stage::RowChunks;
use cubek_std::Hardware;
use cubek_std::microkernel::StageLayout;

const BUDGET: usize = 48 * 1024;

/// The tiles of the 2x2 grid on the mma device on `problem`.
fn tiles(problem: &ConvProblem) -> ConvTiles {
    let settings = settings::F2X2_P2X2_T16;
    let plane = settings
        .plane(&mma_only(), problem)
        .expect("the device offers mma");
    ConvTiles::new(problem, &plane, &settings)
}

/// The steps a stage of the Mma 2x2 grid holds on `problem`, within `budget`.
fn steps(problem: &ConvProblem, budget: usize) -> usize {
    let tiles = tiles(problem);
    let storage = tiles.storage(problem);
    tiles.stage(&mma_only(), problem, &storage, budget).0.1
}

/// The forward of three channels under an 11 wide filter at stride four, six steps of eight.
fn alexnet_like() -> ConvProblem {
    ConvProblem::from(&few_channels_deep_filter())
}

/// A weight backward whose walk is seven steps of eight, a prime count, takes it whole as one
/// stage.
#[test]
fn a_prime_walk_is_one_stage() {
    let problem = ConvProblem::from(&Conv2dProblem {
        operation: ConvolutionOperation::BackwardWeight,
        ..dense()
    });
    assert_eq!(steps(&problem, BUDGET), 7);
    assert_eq!(steps(&problem, 1024), 1);
}

/// A walk with a divisor in reach keeps it: six steps of the AlexNet-like forward run three
/// at a time.
#[test]
fn a_walk_with_a_divisor_keeps_it() {
    let problem = alexnet_like();
    assert_eq!(steps(&problem, BUDGET), 3);
}

/// A budget that holds two steps but not three takes a walk of six down from three to two.
#[test]
fn a_stage_walks_down_to_the_budget() {
    let problem = alexnet_like();
    let tiles = tiles(&problem);
    let storage = tiles.storage(&problem);
    let two = tiles.stage_bytes(&mma_only(), &problem.work_item(), &storage, 2);
    assert_eq!(steps(&problem, two), 2);
}

/// The tiles of `settings` on `problem`, on `hw`.
fn tiles_on(hw: &Hardware, problem: &ConvProblem, settings: &CubeStagedConvSettings) -> ConvTiles {
    let plane = settings
        .plane(hw, problem)
        .expect("the device offers the instruction");
    ConvTiles::new(problem, &plane, settings)
}

/// How a stage of the base setting lays its rows on `hw`.
fn row_chunks(hw: &Hardware) -> RowChunks {
    let problem = ConvProblem::from(&dense());
    match tiles_on(hw, &problem, &settings::F2X2_P2X2_T16).storage(&problem) {
        StageStorage::Tiled { chunks, .. } => chunks,
        storage => panic!("a convolution stages in tiles, not {storage:?}"),
    }
}

/// A stage's rows take the arrangement its instruction reads: padded for a cmma fragment, swizzled
/// for a manual mma.
#[test]
fn a_stage_arranges_its_rows_as_its_instruction_reads_them() {
    assert_eq!(row_chunks(&cmma_only()), RowChunks::Padded);
    assert_eq!(row_chunks(&mma_only()), RowChunks::Swizzled);
}

/// Padding gives each 32 byte row of a stage a chunk more than its rows in order take.
#[test]
fn padded_rows_take_a_chunk_each() {
    let problem = ConvProblem::from(&dense());
    let hw = cmma_only();
    let bytes = |settings: CubeStagedConvSettings| {
        let tiles = tiles_on(&hw, &problem, &settings);
        tiles.stage_bytes(&hw, &problem.work_item(), &tiles.storage(&problem), 1)
    };
    let spread = settings::F2X2_P2X2_T16;
    let mut in_order = spread;
    in_order.microkernel.stage_layout = StageLayout::Blocks;
    assert_eq!(2 * bytes(spread), 3 * bytes(in_order));
}

/// A double ring's two stages fit the budget together.
#[test]
fn a_ring_counts_every_stage_it_holds() {
    let problem = ConvProblem::from(&dense());
    let hw = cmma_only();
    let settings = settings::F2X2_P2X2_T16;
    let single = tiles_on(&hw, &problem, &settings);
    let double = tiles_on(&hw, &problem, &settings.double_ring());
    let storage = single.storage(&problem);
    let two = single.stage_bytes(&hw, &problem.work_item(), &storage, 2);
    assert_eq!(single.stage(&hw, &problem, &storage, two).0.1, 2);
    assert_eq!(double.stage(&hw, &problem, &storage, two).0.1, 1);
}

/// The contraction cells `problem` walks at an instruction of depth `k`, the cut steps counted whole.
fn walked(problem: &ConvProblem, k: usize) -> usize {
    ConvStep::new(problem, k).walked_cells(problem)
}

/// Flattening the window of three channels under an 11 by 11 filter fills the steps with cells of
/// the window, where the unflattened step pads its taps and its channels.
#[test]
fn a_flattened_window_walks_fewer_cells_than_a_step_of_taps() {
    let plain = alexnet_like();
    let window = plain
        .clone()
        .with_flatten(ConvFlatten::Window)
        .expect("a forward flattens its window");
    assert_eq!((walked(&plain, 32), walked(&window, 32)), (704, 384));
    assert_eq!((walked(&plain, 16), walked(&window, 16)), (528, 368));
    assert!(ConvStep::flattens_window_tighter(&window, 32));
}
