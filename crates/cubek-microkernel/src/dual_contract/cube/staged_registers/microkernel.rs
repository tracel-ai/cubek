use super::plan::CubeStagedRegistersDualContractPlan;
use super::rows::CubeRegistersDualContract;
use crate::dual_contract::{S, StepRange, VisibleSteps};
use cubecl::tile::stage::RingRoom;
use cubecl::tile::{Region, StageStorage, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The body of
/// [`CubeStagedRegistersDualContractMicrokernel::dual_contract`](super::CubeStagedRegistersDualContractMicrokernel::dual_contract):
/// the query staged once, the keys and values a stage at a time, each taken into the cube's rows
/// by all its units, then the rows normalized and drained.
#[cube]
pub fn cube_staged_registers_dual_contract_microkernel<EA: Float>(
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    visible: &VisibleSteps,
    steps: StepRange,
    scale: EA,
    #[comptime] plan: CubeStagedRegistersDualContractPlan,
    #[comptime] room: RingRoom,
    #[comptime] storage: StageStorage,
) {
    let walk = cube.walk();
    let (key, key_scale) = key.factor();
    let (value, value_scale) = value.factor();

    let mut rows = CubeRegistersDualContract::<EA>::open(
        &walk,
        query,
        scale * EA::cast_from(key_scale.whole()),
        plan,
    );
    sync_cube();

    let seen_by_all = visible.seen_by_all(cube, comptime!(plan.query_count()));
    let mut stages = Stages::smem_in(
        &walk,
        &key,
        &value,
        storage,
        plan.pipelining,
        room,
        comptime!(Some(plan.decoded)),
    );
    // The keys and values are cut to the attended keys: every stage but the walk's last lies
    // inside them, and fills unchecked.
    let run = cube
        .walk()
        .over_run(S)
        .range(steps.first_step, steps.step_count);
    stages.walk(run, |slot, stage| {
        slot.consume(|keys, values| {
            for plane in stage {
                rows.step(&plane, keys, values, visible, &seen_by_all);
            }
        });
    });
    stages.free();

    for plane in cube.planes() {
        rows.store(&plane, out, &value_scale);

        #[comptime]
        match logsumexp {
            ComptimeOption::Some(logsumexp) => rows.store_logsumexp(&plane, logsumexp),
            ComptimeOption::None => {}
        }
    }
}
