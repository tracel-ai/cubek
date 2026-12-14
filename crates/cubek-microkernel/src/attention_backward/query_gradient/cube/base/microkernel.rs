use super::CubeQueryGradientMicrokernel;
use crate::attention::{G, Q, S};
use crate::attention_backward::base::{ScoreWindows, drain_scaled};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Region, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// [`CubeQueryGradientMicrokernel::query_gradient`].
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn cube_query_gradient<EA: Float, ES: Float>(
    cube: &Region,
    query_gradient: &Tile,
    delta: &Tile,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    out: &Tile,
    out_gradient: &Tile,
    logsumexp: &Tile,
    bias: &Tile,
    steps: usize,
    scale: EA,
    #[comptime] microkernel: CubeQueryGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
) {
    for plane in cube.planes() {
        let mut delta = delta.at(&plane);
        delta.dot::<EA>(&out_gradient.at(&plane), &out.at(&plane));
    }

    let walk = cube.walk().range(0, steps);

    // The query and the output's gradient span no key: staged once for every plane, before the
    // walk.
    let storage = comptime!(microkernel.plane.stage_storage());
    let mut staged_query = query.stage_for(&walk, storage.clone(), None);
    staged_query.copy_from(query);
    let mut staged_out_gradient = out_gradient.stage_for(&walk, storage.clone(), None);
    staged_out_gradient.copy_from(out_gradient);

    let windows = ScoreWindows::held_or_open::<EA, ES>(
        &walk,
        comptime!(vec![G, Q, S]),
        microkernel.plane.holder(),
    );
    let gradient = ScoreWindows::cast_box::<EA>(
        &windows,
        &walk,
        comptime!(vec![G, Q, S]),
        &staged_out_gradient,
    );
    let sum = microkernel
        .plane
        .runtime()
        .open_sum::<EA>(query_gradient, &gradient, key);

    // The staged operands and the dot products land before any plane reads them.
    sync_cube();

    let mut stages = Stages::smem(&walk, key, value, storage.clone(), pipelining, None);

    stages.walk(walk, |slot, stage| {
        slot.consume(|key, value| {
            for plane in stage {
                microkernel.plane.runtime().step::<EA, ES>(
                    &plane,
                    &sum.at(&plane),
                    &ScoreWindows::held_at(&windows, &plane),
                    &staged_query.at(&plane),
                    &staged_out_gradient.at(&plane),
                    &key.at(&plane),
                    &value.at(&plane),
                    &bias.at(&plane),
                    &logsumexp.at(&plane),
                    &delta.at(&plane),
                    scale,
                    microkernel.score_levels(),
                    microkernel.score_gradient_levels(),
                    pipelining.fragments,
                );
            }
        });
    });

    for plane in cube.planes() {
        drain_scaled::<EA>(
            &sum.at(&plane),
            &query_gradient.at(&plane),
            scale,
            microkernel.plane.seq_q(),
        );
    }
}
