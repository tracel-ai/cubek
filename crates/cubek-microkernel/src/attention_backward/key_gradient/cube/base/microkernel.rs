use super::CubeKeyGradientMicrokernel;
use crate::attention::{Q, S, StepRange};
use crate::attention_backward::base::ScoreWindows;
use crate::attention_backward::key_gradient::share::{QueryGradientAdder, QueryGradientSharer};
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Region, Scratch, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// [`CubeKeyGradientMicrokernel::key_gradient`], adding each stage's share of the query's
/// gradient into `query_gradient` where it is given, on the product and through the scratch
/// `sharing` gives with it ([`CubeKeyGradientMicrokernel::key_gradient_sharing`]).
#[cube]
pub fn cube_key_gradient<EA: Float, ES: Float>(
    cube: &Region,
    key_gradient: &Tile,
    value_gradient: &Tile,
    query_gradient: &ComptimeOption<Tile>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    out_gradient: &Tile,
    logsumexp: &Tile,
    delta: &Tile,
    bias: &Tile,
    steps: StepRange,
    scale: EA,
    #[comptime] microkernel: CubeKeyGradientMicrokernel,
    #[comptime] sharing: Option<(PlaneFragmentMatmulMicrokernel, Scratch)>,
    #[comptime] pipelining: Pipelining,
) {
    let plane_microkernel = microkernel.plane();

    #[comptime]
    let sharer = match query_gradient {
        ComptimeOption::Some(sum) => ComptimeOption::new_Some(QueryGradientSharer::new(
            sum,
            sharing.expect("a shared sum comes with its product").0,
            sharing.expect("a shared sum comes with its scratch").1,
        )),
        ComptimeOption::None => ComptimeOption::<QueryGradientSharer>::new_None(),
    };
    let heads = cube.walk();

    // Every head has the first's shape: the stages and windows are placed once, by its walk.
    let first_head = heads.region(0usize);
    let shape = first_head.walk();
    let windows = ScoreWindows::held_or_open::<EA, ES>(
        &shape,
        comptime!(vec![S, Q]),
        plane_microkernel.holder(),
    );

    #[comptime]
    let left = match &sharer {
        ComptimeOption::Some(_) => ScoreWindows::share_window::<ES>(
            &shape,
            plane_microkernel.holder(),
            plane_microkernel.score(),
        ),
        ComptimeOption::None => ComptimeOption::<Tile>::new_None(),
    };

    let sums = plane_microkernel.runtime().open_sums::<EA>(
        key_gradient,
        value_gradient,
        &ScoreWindows::cast_box::<EA>(&windows, &shape, comptime!(vec![S, Q]), key),
        &query.at(&first_head),
        &out_gradient.at(&first_head),
    );

    // The keys and the values span no query: staged once for every plane, before the walk.
    let storage = comptime!(ScoreWindows::stage_storage(
        plane_microkernel.holder(),
        plane_microkernel.score()
    ));
    let mut staged_key = key.stage_for(&shape, storage.clone(), None);
    staged_key.copy_from(key);
    let mut staged_value = value.stage_for(&shape, storage.clone(), None);
    staged_value.copy_from(value);

    sync_cube();

    // A runtime loop over the heads: one ring of stages, filled from each head's queries in turn.
    for g in 0..heads.total() {
        let head = heads.region(g);
        let queries = head.walk();

        let mut stages = Stages::smem(
            &queries,
            &query.at(&head),
            &out_gradient.at(&head),
            storage.clone(),
            pipelining,
            None,
        );

        stages.walk(
            queries.range(steps.first_step, steps.step_count),
            |slot, stage| {
                slot.consume(|query, out_gradient| {
                    // Read through windows, the planes meet on their parts of the query's
                    // gradient; held, they add theirs by rows once every plane has stepped.
                    #[comptime]
                    let mut share = match (&sharer, &left) {
                        (ComptimeOption::Some(share), ComptimeOption::None) => {
                            ComptimeOption::new_Some(share.open::<EA>(stage))
                        }
                        _ => ComptimeOption::<QueryGradientAdder<EA>>::new_None(),
                    };

                    for plane in stage {
                        let windows = ScoreWindows::held_at(&windows, &plane);
                        let left = ScoreWindows::window_at(&left, &plane);
                        let key = staged_key.at(&plane);
                        plane_microkernel.runtime().step::<EA, ES>(
                            &plane,
                            &sums.at(&plane),
                            &windows,
                            &left,
                            &key,
                            &staged_value.at(&plane),
                            &query.at(&plane),
                            &out_gradient.at(&plane),
                            &bias.at(&plane),
                            &logsumexp.at(&plane),
                            &delta.at(&plane),
                            scale,
                            microkernel.score_levels(),
                            microkernel.score_gradient_levels(),
                            pipelining.fragments,
                        );

                        // The step leaves the score's gradient cast in its window: its product
                        // with the keys is this plane's part of the stage's query gradient.
                        #[comptime]
                        match &share {
                            ComptimeOption::Some(share) => share.add(
                                &plane,
                                &ScoreWindows::cast_of(&windows),
                                &key,
                                scale,
                                microkernel.seq_q(),
                                pipelining.fragments,
                            ),
                            ComptimeOption::None => {}
                        }
                    }

                    #[comptime]
                    match share {
                        ComptimeOption::Some(ref mut share) => share.write(),
                        ComptimeOption::None => {}
                    }

                    // Every plane left its part of the score's gradient in the window: each adds
                    // its rows of the stage's queries over all the cube's keys, and the window is
                    // free again once all have read it.
                    #[comptime]
                    match (&sharer, &left) {
                        (ComptimeOption::Some(share), ComptimeOption::Some(left)) => share
                            .share_stage::<EA>(
                                stage,
                                left,
                                &staged_key,
                                scale,
                                microkernel.plane_count(),
                                microkernel.seq_q(),
                                pipelining.fragments,
                            ),
                        (ComptimeOption::Some(_), ComptimeOption::None)
                        | (ComptimeOption::None, _) => {}
                    }
                });
            },
        );
    }

    for plane in cube.planes() {
        let sums = sums.at(&plane);
        plane_microkernel.runtime().store::<EA>(
            &sums.key,
            &sums.value,
            &key_gradient.at(&plane),
            &value_gradient.at(&plane),
            scale,
        );
    }
}
