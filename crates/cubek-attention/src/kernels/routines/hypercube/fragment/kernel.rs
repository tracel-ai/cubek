use cubecl::tile::{Partitioning, StageStorage, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::hypercube::HypercubeStagedAttentionMicrokernel;
use cubek_microkernel::attention::{AttentionVisibility, S, VisibleKeys};

/// Every cube walking its run of its box with plane fragments that read its stage, over the keys
/// its queries see, each plane leaving its partial in its slot
/// ([`HypercubeStagedAttentionMicrokernel::attention_partial`]), for the split-keys merge. The
/// output is read for the shape of what its planes sum into.
///
/// - `query`, `key`, `value`, `mask`, `distance_bias`, `len`, `queries`, `keys`, `scale`: as
///   `unit_attention_kernel`'s.
/// - `out`: the output, read only for the shape of what the planes sum into.
/// - `slot_out`, `slot_max`, `slot_sum`: as `hypercube_last_arrival_shuffle_attention_kernel`'s.
/// - `cubes`: the cubes that split each box's keys, a slot each.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the query and keys' stage element is defined from them at launch, which the kernel \
              is compiled for"
)]
#[cube(launch_unchecked)]
pub fn hypercube_fragment_partial_attention_kernel<EA: Float, ES: Float, EV: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    mask: ComptimeOption<&TileTensor<'static>>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeStagedAttentionMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] storage: StageStorage,
    #[define(EA, ES, EV)] _elements: [ElemType; 3],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));

    // The cube level's walk, this cube's run of the steps of keys: once for the staging ring,
    // once for where the slots lie.
    let run = partitioning.walk();
    let first_step = run.region(0);
    let visible = VisibleKeys::new(
        len,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
        keys,
        &mask,
        visibility,
    )
    .with_distance_bias(&distance_bias);

    let q = query.tile(&partitioning);
    let k = key
        .tile(&partitioning)
        .within(S, 0, visible.attended() as usize);
    let v = value
        .tile(&partitioning)
        .within(S, 0, visible.attended() as usize);
    let o = out.tile_mut(&partitioning);
    let bias = visible.step_bias::<EA>(
        &partitioning,
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
    );

    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
        cubes,
    );

    // The query and the output span no key: their box is the first step's.
    let _ = microkernel.runtime().attention_partial::<EA, EV>(
        &partitioning,
        &o.at(&first_step),
        &q.at(&first_step),
        &k,
        &v,
        &bias,
        turn,
        EA::cast_from(scale),
        slot_out,
        slot_max,
        slot_sum,
        cubes,
        storage,
    );
}
