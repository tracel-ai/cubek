use super::keys::RoundedKeys;
use super::plan::CubeStagedIntegerAttentionPlan;
use super::rows::IntegerScoredRows;
use crate::attention::{StepRange, VisibleKeys};
use cubecl::tile::{Region, StageStorage, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The body of
/// [`CubeStagedIntegerAttentionMicrokernel::attention`](super::CubeStagedIntegerAttentionMicrokernel::attention):
/// each unit's row of the query rounded into its registers, the keys rounded and the values staged a
/// stage at a time, each taken into the cube's rows by all its units, then the rows normalized and
/// drained.
#[cube]
pub fn cube_staged_integer_attention_microkernel<EA: Float>(
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    visible: &VisibleKeys,
    steps: StepRange,
    scale: EA,
    #[comptime] plan: CubeStagedIntegerAttentionPlan,
) {
    let walk = cube.walk();
    let (key, key_scale) = key.factor();
    let (value, value_scale) = value.factor();
    let scale = scale * EA::cast_from(key_scale.whole());

    let mut rows = IntegerScoredRows::<EA>::open(&walk, query, scale, plan);
    let mut keys = RoundedKeys::unfilled(plan);
    let mut values = value.stage_for(
        &walk,
        StageStorage::STRIDED,
        comptime!(Some(plan.staged_value)),
    );

    let seen_by_all = visible.seen_by_all(cube, comptime!(plan.query_count()));
    for stage in walk.range(steps.first_step, steps.step_count) {
        // Every unit is past its last read of the previous stage before this one lands.
        sync_cube();
        keys.round_from(&key.at(&stage), &stage, visible);
        if comptime!(plan.decodes_values) {
            values.dequantize_from(&value.at(&stage));
        } else {
            values.copy_from(&value.at(&stage));
        }
        sync_cube();
        for plane in &stage {
            rows.step(&plane, &keys, &values, visible, &seen_by_all);
        }
    }

    for plane in cube.planes() {
        rows.store(&plane, out, &value_scale);

        #[comptime]
        match logsumexp {
            ComptimeOption::Some(logsumexp) => rows.store_logsumexp(&plane, logsumexp),
            ComptimeOption::None => {}
        }
    }
}
