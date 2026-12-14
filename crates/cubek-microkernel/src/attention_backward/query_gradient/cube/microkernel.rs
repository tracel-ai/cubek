use super::base::CubeQueryGradientMicrokernel;
use crate::attention::{G, Q, S, StepRange};
use crate::attention_backward::query_gradient::plane::PlaneQueryGradientMicrokernel;
use crate::attention_backward::{ScoreWindows, drain_scaled, stage_storage};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Region, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's queries of some heads: each plane's dot products of the output with its gradient,
/// then its queries' gradient over `steps` of the cube's walk through `S`, each plane taking every
/// stage with the plane microkernel's step.
///
/// The cube stages its box of the query and of the output's gradient once, and the keys and values
/// a stage at a time for all its planes, as many stages in flight as `pipelining` says, met on
/// `sync_cube`. Every tile is windowed to `cube`.
///
/// # Assumptions
///
/// All units in the cube execute uniformly,
/// `steps.first_step + steps.step_count <= cube.walk().total()`, and every tile is windowed to
/// `cube`.
///
/// # Guarantees
///
/// Writes each plane's output-gradient dot product into `delta` and its accumulated query gradient
/// into `query_gradient`.
#[cube]
pub fn cube_staged_query_gradient_microkernel<EA: Float, ES: Float>(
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
    steps: StepRange,
    scale: EA,
    #[comptime] microkernel: CubeQueryGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
) {
    for plane in cube.planes() {
        let mut delta = delta.at(&plane);
        delta.dot::<EA>(&out_gradient.at(&plane), &out.at(&plane));
    }

    let walk = cube.walk().range(steps.first_step, steps.step_count);

    // The query and the output's gradient span no key: staged once for every plane, before the
    // walk.
    let storage = comptime!(stage_storage(
        microkernel.plane.holder(),
        microkernel.plane.score
    ));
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
    let sum = PlaneQueryGradientMicrokernel::open_sum::<EA>(
        query_gradient,
        &gradient,
        key,
        microkernel.plane,
    );

    // The staged operands and the dot products land before any plane reads them.
    sync_cube();

    let mut stages = Stages::smem(&walk, key, value, storage.clone(), pipelining, None);

    stages.walk(walk, |slot, stage| {
        slot.consume(|key, value| {
            for plane in stage {
                PlaneQueryGradientMicrokernel::step::<EA, ES>(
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
                    microkernel.plane,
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
