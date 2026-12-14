use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::hypercube::HypercubeUnstagedAttentionMicrokernel;
use cubek_microkernel::attention::plane::{PackedStepReads, TileStepReads};
use cubek_microkernel::attention::{AttentionVisibility, VisibleKeys};

/// Every cube walking its run of its box over the keys its queries see, its planes reading the
/// keys and values from tiles, leaving its partial in its slot for the split-keys merge. Each
/// operand is read in its own element and widened into the sum, `EA`: the query in `EQ`, the keys
/// in `EK`, the values in `EV`. The output, which the merge writes, is not read here.
///
/// - `query`, `key`, `value`, `mask`, `distance_bias`, `len`, `queries`, `keys`, `scale`: as
///   `unit_attention_kernel`'s.
/// - `slot_out`, `slot_max`, `slot_sum`: as `hypercube_last_arrival_shuffle_attention_kernel`'s.
/// - `cubes`: the cubes that split each box's keys, a slot each; `val_dim`: elements of a value.
#[cube(launch_unchecked)]
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "every operand's element is defined, as the routine names them, the output's too"
)]
pub fn hypercube_shuffle_partial_attention_kernel<
    EA: Float,
    EQ: Float,
    EK: Float,
    EV: Float,
    EO: Float,
    N: Size,
>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    mask: ComptimeOption<&TileTensor<'static>>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeUnstagedAttentionMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] val_dim: usize,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA, EQ, EK, EV, EO)] _elements: [ElemType; 5],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let key = TileStepReads::<EK>::from_tile(&key.tile(&partitioning));
    let value = TileStepReads::<EV>::from_tile(&value.tile(&partitioning));

    // The cube level's walk: this cube's run of the steps, or pages, of keys.
    let run = partitioning.walk();
    let first_step = run.region(0);
    let q = query.tile(&partitioning);

    let visible = VisibleKeys::new(
        len,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
        keys,
        &mask,
        visibility,
    )
    .with_distance_bias(
        &distance_bias,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
    );
    let steps = visible.steps(
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        cubes,
    );

    let _ = microkernel
        .runtime()
        .attention_partial::<EA, EQ, N, TileStepReads<EK>, TileStepReads<EV>>(
            run,
            // The query spans no key: its box is the first step's.
            &q.at(&first_step),
            &key,
            &value,
            &visible,
            steps,
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            cubes,
            val_dim,
        );
}

/// [`hypercube_shuffle_partial_attention_kernel`] over a packed cache, its planes decoding the keys and
/// values as they read them ([`PackedStepReads`]).
///
/// - `query`, `key`, `value`, `slot_out`, `slot_max`, `slot_sum`, `mask`, `distance_bias`, `len`,
///   `queries`, `keys`, `scale`, `cubes`, `val_dim`: as [`hypercube_shuffle_partial_attention_kernel`]'s, the keys and
///   values packed.
/// - `key_fixup`: the keys' QJL fix-up, where the cache carries one.
#[cube(launch_unchecked)]
pub fn hypercube_shuffle_partial_attention_packed_kernel<EA: Float, E: Float, N: Size>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    key_fixup: ComptimeOption<&TileTensor<'static>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    mask: ComptimeOption<&TileTensor<'static>>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeUnstagedAttentionMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] val_dim: usize,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let key = PackedStepReads {
        tile: key.tile(&partitioning),
        fixup: key_fixup.map(|fixup| fixup.tile(&partitioning)),
    };
    let value = PackedStepReads {
        tile: value.tile(&partitioning),
        fixup: ComptimeOption::new_None(),
    };

    // The cube level's walk: this cube's run of the steps, or pages, of keys.
    let run = partitioning.walk();
    let first_step = run.region(0);
    let q = query.tile(&partitioning);

    let visible = VisibleKeys::new(
        len,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
        keys,
        &mask,
        visibility,
    )
    .with_distance_bias(
        &distance_bias,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
    );
    let steps = visible.steps(
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        cubes,
    );

    let _ = microkernel
        .runtime()
        .attention_partial::<EA, E, N, PackedStepReads, PackedStepReads>(
            run,
            // The query spans no key: its box is the first step's.
            &q.at(&first_step),
            &key,
            &value,
            &visible,
            steps,
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            cubes,
            val_dim,
        );
}
