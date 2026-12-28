use crate::dual_contract::plane::{LhsHolder, PlaneFragmentDualContractMicrokernel};
use crate::dual_contract::walkers::{
    PlaneFragmentDualContract, StageScore, StagedCache, query_for_planes,
};
use crate::dual_contract::{Q, StepRange};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Region, StageStorage, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's rows: the plane stages its query once and its keys and values a stage at a time,
/// the keys without the scale the softmax takes out of them ([`StagedCache`]), holding as many
/// stages in flight as `pipelining` says, runs the plane fragment microkernel on every stage of
/// `steps`, drains its rows into `out` normalized under the values' scale, and writes each row's
/// logsumexp where the caller asks for it. `out`, `logsumexp`, `query`, `key`, `value` and `bias`
/// are windowed to `rows`; `planes` is how many planes along the queries share the cube, which a
/// score read through windows is placed under.
#[cube]
pub fn plane_fragment_dual_contract_microkernel<EA: Float, EV: Float>(
    rows: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &Tile,
    steps: StepRange,
    scale: EA,
    #[comptime] microkernel: PlaneFragmentDualContractMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] planes: usize,
) {
    let walk = rows.walk().range(steps.first_step, steps.step_count);
    let decoded = comptime!(Some(microkernel.decoded_stage()));
    let staged = query_for_planes(query, &walk, microkernel, StageStorage::STRIDED);
    if microkernel.query_holder() == LhsHolder::Stage {
        sync_plane();
    }

    let score = StageScore::open::<EA, EV>(&walk, &staged, microkernel);
    let query = match microkernel.query_holder() {
        LhsHolder::Stage => staged,
        LhsHolder::Registers => {
            let mut held = score.held_query(&staged, microkernel);
            held.copy_cast_from(&staged);
            held
        }
    };
    let mut softmax = score.softmax::<EA>(microkernel);
    let cache = StagedCache::new(key, value);
    let mut sum =
        PlaneFragmentDualContract::<EA, EV>::open_sum(out, &score, &cache.value, microkernel);

    let mut stages = Stages::smem(
        &walk,
        &cache.key,
        &cache.value,
        StageStorage::STRIDED,
        pipelining,
        decoded,
    );

    stages.walk(walk, |slot, stage| {
        let bias_stage = bias.at(stage);
        slot.consume(|key, value| {
            score.step::<EA, EV>(
                stage,
                &mut sum,
                &mut softmax,
                &query,
                key,
                &cache.key_scale,
                value,
                &bias_stage,
                scale,
                microkernel.score_levels(&[(Q, planes)]),
                pipelining.fragments,
                microkernel.score(),
                microkernel.value(),
            );
        });
    });

    score.rescale::<EA>(&sum, &softmax.recip_l());
    sum.drained_into(out);

    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => {
            softmax.store_logsumexp(&score.scores(), &mut logsumexp.clone())
        }
        ComptimeOption::None => {}
    }
}
