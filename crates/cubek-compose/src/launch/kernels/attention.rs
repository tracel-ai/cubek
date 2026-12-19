//! Shared `#[cube]` execution helpers for forward attention routines, split-keys merge,
//! block-pages composition, and query conversion across the four scope composition kernels.

use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Dimension, Partitioning, Region, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::cube::{
    CubeStagedAttentionMicrokernel, CubeUnstagedAttentionMicrokernel,
};
use cubek_microkernel::attention::hypercube::{
    HypercubeStagedAttentionMicrokernel, HypercubeUnstagedAttentionMicrokernel,
};
use cubek_microkernel::attention::plane::{PackedStepReads, TileStepReads};
use cubek_microkernel::attention::unit::UnitAttentionMicrokernel;
use cubek_microkernel::attention::{
    AttentionVisibility, B, G, InterleavedStepTurn, KV, Q, S, VisibleKeys,
};
use cubek_microkernel::split_keys_merge::SlotBox;
use cubek_microkernel::split_keys_merge::hypercube::HypercubeSplitKeysMergeMicrokernel;
use cubek_microkernel::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;

use crate::launch::kernels::packed_route::PackedTileRoute;
use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;

/// Dimension 0 of the single-axis unit helper spaces (`UnitBlockPages` and `UnitConvertQuery`).
const HELPER_DIM: Dimension = Dimension(0);

/// Returns the compile-time [`ElemType`] of a kernel element parameter `E` so nested `#[cube]`
/// calls can re-bind it with `let define!(F) = elem_of::<E>();` under a stricter trait bound such
/// as [`Float`].
#[cube]
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "E is read inside the intrinsic body to extract its compile-time ElemType"
)]
pub fn elem_of<E: Numeric>() -> comptime_type!(ElemType) {
    intrinsic!(|scope| E::elem_type(scope))
}

#[cube]
fn visible_keys_from_operands(
    operands: &KernelOperands,
    mask: &ComptimeOption<Tile>,
    distance_bias: &ComptimeOption<Tile>,
    owner: &Region,
    queries: u32,
    keys: u32,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] with_query_ends: bool,
) -> VisibleKeys {
    let len = operands.raw_in0.as_ref().unwrap().as_tensor::<u32>();
    if comptime!(with_query_ends) {
        let query_ends: ComptimeOption<&Tensor<u32>> =
            operands.raw_in1.as_ref().map(|raw| raw.as_tensor::<u32>());
        VisibleKeys::new(len, &query_ends, owner, queries, keys, mask, visibility)
            .with_distance_bias(distance_bias)
    } else {
        VisibleKeys::new(
            len,
            &ComptimeOption::new_None(),
            owner,
            queries,
            keys,
            mask,
            visibility,
        )
        .with_distance_bias(distance_bias)
    }
}

/// Runs [`UnitBlockPages`](crate::planning::MapMicrokernel::UnitBlockPages).
#[cube]
pub fn run_unit_block_pages(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
) {
    let blocks = operands.raw_in0.as_ref().unwrap().as_tensor::<u32>();
    let pages = operands.raw_in1.as_ref().unwrap().as_tensor::<u32>();
    let mut block_pages = raw_outputs
        .as_mut()
        .unwrap()
        .raw0
        .as_mut()
        .unwrap()
        .as_owned::<u32>();
    let listed = operands.u32_scalar(0usize);
    let blocks_per_page = operands.u32_scalar(1usize);
    let page_blocks = operands.u32_scalar(2usize);
    let last_page = operands.u32_scalar(3usize);
    let total = block_pages.len();

    for unit in partitioning {
        let entry = unit.origin(HELPER_DIM);
        if entry < total {
            let entry_u32 = entry as u32;
            let sequence = (entry_u32 / listed) as usize;
            let slot = (entry_u32 % listed) as usize;
            let block = blocks[sequence * blocks.stride(0) + slot * blocks.stride(1)];
            let column = ((block / blocks_per_page) as usize).min(pages.shape(1) - 1);
            let within = block % blocks_per_page;
            let page = pages[sequence * pages.stride(0) + column * pages.stride(1)].min(last_page);
            let at = sequence * block_pages.stride(0) + slot * block_pages.stride(1);
            block_pages[at] = page * page_blocks + within;
        }
    }
}

/// Runs [`UnitConvertQuery`](crate::planning::MapMicrokernel::UnitConvertQuery).
#[cube]
pub fn run_unit_convert_query<ES: Numeric, ED: Numeric>(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
) {
    let define!(Src) = elem_of::<ES>();
    let define!(Dst) = elem_of::<ED>();
    let src = operands.raw_in0.as_ref().unwrap().as_tensor::<Src>();
    let mut dst = raw_outputs
        .as_mut()
        .unwrap()
        .raw0
        .as_mut()
        .unwrap()
        .as_owned::<Dst>();
    let elements = operands.u32_scalar(0usize) as usize;
    convert_query_loop::<Src, Dst>(src, &mut dst, elements, partitioning);
}

#[cube]
fn convert_query_loop<Src: Float, Dst: Float>(
    src: &Tensor<Src>,
    dst: &mut Tensor<Dst>,
    elements: usize,
    partitioning: &Partitioning,
) {
    for unit in partitioning {
        let element = unit.origin(HELPER_DIM);
        if element < elements {
            let rank = dst.rank();
            let mut remainder = element;
            let mut src_at = 0usize;
            for step in 0..rank {
                let axis = rank - 1 - step;
                let coordinate = remainder % dst.shape(axis);
                remainder /= dst.shape(axis);
                src_at += coordinate * src.stride(axis);
            }
            dst[element] = Dst::cast_from(src[src_at]);
        }
    }
}

/// Runs unit-scope forward attention.
#[cube]
pub fn run_unit_attention<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    logsumexp: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitAttentionMicrokernel,
    #[comptime] visibility: AttentionVisibility,
) {
    let define!(Sum) = elem_of::<EA>();
    run_unit_attention_typed::<Sum, D>(
        operands,
        served,
        logsumexp,
        partitioning,
        microkernel,
        visibility,
    );
}

#[cube]
fn run_unit_attention_typed<Sum: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    lse: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitAttentionMicrokernel,
    #[comptime] visibility: AttentionVisibility,
) {
    let q = operands.input0_tile(partitioning);
    let key = operands.input1_tile(partitioning);
    let value = operands.input2_tile(partitioning);
    let mask = operands.in4.as_ref().map(|t| t.tile(partitioning));
    let distance_bias = operands.in5.as_ref().map(|t| t.tile(partitioning));
    let o = served.tile();
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);

    for unit in partitioning {
        let visible = visible_keys_from_operands(
            operands,
            &mask,
            &distance_bias,
            &unit,
            queries,
            keys,
            visibility,
            false,
        );
        let k = key.within(S, 0, visible.attended() as usize);
        let v = value.within(S, 0, visible.attended() as usize);
        let bias = visible.bias::<Sum>(partitioning);
        let steps = visible.key_steps(&unit, microkernel.seq_q(), microkernel.seq_kv());

        microkernel.runtime().attention::<Sum>(
            &unit,
            &o.at(&unit),
            &lse.clone().map(|tile| tile.at(&unit)),
            &q.at(&unit),
            &k.at(&unit),
            &v.at(&unit),
            &bias.at(&unit),
            steps,
            Sum::cast_from(scale),
        );
    }
}

/// Runs plane-scope split-keys merge.
#[cube]
pub fn run_plane_split_keys_merge<EA: Numeric, E: Numeric, N: Size>(
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
) {
    let define!(Sum) = elem_of::<EA>();
    let define!(Out) = elem_of::<E>();
    let raw = raw_outputs.as_mut().unwrap();
    let size!(NO) = raw.raw3.as_ref().unwrap().vector_size();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();
    let mut out = raw.raw3.as_mut().unwrap().as_owned::<Vector<Out, NO>>();
    let has_lse = comptime!(raw.raw4.is_some());

    if comptime!(has_lse) {
        let mut lse = raw.raw4.as_mut().unwrap().as_owned::<Sum>();
        run_plane_merge_typed::<Sum, Out, N, NO>(
            &mut out,
            ComptimeOption::new_Some(&mut lse),
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            partitioning,
            merge,
        );
    } else {
        run_plane_merge_typed::<Sum, Out, N, NO>(
            &mut out,
            ComptimeOption::new_None(),
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            partitioning,
            merge,
        );
    }
}

#[cube]
fn run_plane_merge_typed<Sum: Float, Out: Float, N: Size, NO: Size>(
    out: &mut Tensor<Vector<Out, NO>>,
    logsumexp: ComptimeOption<&mut Tensor<Sum>>,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    partitioning: &Partitioning,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
) {
    let cube = partitioning.walk().region(0);
    let slot_box = SlotBox::new::<Sum>(
        slot_max,
        cube.origin(B),
        cube.origin(KV),
        cube.origin(G),
        cube.origin(Q),
        merge.queries(),
    );
    merge.runtime().merge::<Sum, Out, N, NO>(
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        &slot_box,
        merge.splits(),
    );
}

/// Runs cube-scope staged forward attention.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards staged attention operands, visibility, compaction flag, and stage storage"
)]
pub fn run_cube_staged_attention<EA: Numeric, ER: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    logsumexp: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] compact: bool,
    #[comptime] storage: StageStorage,
) {
    let define!(Sum) = elem_of::<EA>();
    let define!(Prob) = elem_of::<ER>();
    run_cube_staged_entry::<Sum, Prob, D>(
        operands,
        served,
        logsumexp,
        partitioning,
        microkernel,
        storage,
        visibility,
        compact,
    );
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards staged attention operands, storage, visibility, and compaction flag"
)]
fn run_cube_staged_entry<Sum: Float, Prob: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    lse: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] compact: bool,
) {
    let q = operands.input0_tile(partitioning);
    let key = operands.input1_tile(partitioning);
    let value = operands.input2_tile(partitioning);
    let mask = operands.in4.as_ref().map(|t| t.tile(partitioning));
    let distance_bias = operands.in5.as_ref().map(|t| t.tile(partitioning));
    let o = served.tile();
    let queries = operands.u32_scalar(0usize);
    let max_q_blocks = operands.u32_scalar(1usize);
    let keys = operands.u32_scalar(2usize);
    let scale = operands.f32_scalar(0usize);
    let has_query_ends = comptime!(operands.raw_in1.is_some());

    if comptime!(compact) {
        let query_ends: ComptimeOption<&Tensor<u32>> =
            operands.raw_in1.as_ref().map(|raw| raw.as_tensor::<u32>());
        let route = PackedTileRoute::from_partitioning(
            partitioning,
            &query_ends,
            queries,
            max_q_blocks,
            microkernel.seq_q(),
        );
        if route.valid {
            for sequence in partitioning.walk().routed(B, route.sequence) {
                for head in sequence {
                    for cube in head.walk().routed(Q, route.q_block) {
                        run_cube_staged_one::<Sum, Prob>(
                            operands,
                            &cube,
                            partitioning,
                            &q,
                            &key,
                            &value,
                            &o,
                            lse,
                            &mask,
                            &distance_bias,
                            queries,
                            keys,
                            scale,
                            microkernel,
                            storage.clone(),
                            visibility,
                            false,
                        );
                    }
                }
            }
        }
    } else {
        for sequence in partitioning {
            for cube in sequence {
                run_cube_staged_one::<Sum, Prob>(
                    operands,
                    &cube,
                    partitioning,
                    &q,
                    &key,
                    &value,
                    &o,
                    lse,
                    &mask,
                    &distance_bias,
                    queries,
                    keys,
                    scale,
                    microkernel,
                    storage.clone(),
                    visibility,
                    has_query_ends,
                );
            }
        }
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards per-cube staged attention tiles, visibility tables, and storage"
)]
fn run_cube_staged_one<Sum: Float, Prob: Float>(
    operands: &KernelOperands,
    cube: &Region,
    partitioning: &Partitioning,
    q: &Tile,
    key: &Tile,
    value: &Tile,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    distance_bias: &ComptimeOption<Tile>,
    queries: u32,
    keys: u32,
    scale: f32,
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] check_box_in_bounds: bool,
) {
    let visible = visible_keys_from_operands(
        operands,
        mask,
        distance_bias,
        cube,
        queries,
        keys,
        visibility,
        true,
    );
    if comptime!(check_box_in_bounds) {
        if u32::cast_from(cube.origin(Q)) < visible.seq_q() {
            run_cube_staged_active::<Sum, Prob>(
                cube,
                partitioning,
                q,
                key,
                value,
                o,
                lse,
                &visible,
                scale,
                microkernel,
                storage,
            );
        }
    } else {
        run_cube_staged_active::<Sum, Prob>(
            cube,
            partitioning,
            q,
            key,
            value,
            o,
            lse,
            &visible,
            scale,
            microkernel,
            storage,
        );
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards active cube staged attention tiles and stage storage"
)]
fn run_cube_staged_active<Sum: Float, Prob: Float>(
    cube: &Region,
    partitioning: &Partitioning,
    q: &Tile,
    key: &Tile,
    value: &Tile,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    visible: &VisibleKeys,
    scale: f32,
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] storage: StageStorage,
) {
    let k = key.within(S, 0, visible.attended() as usize);
    let v = value.within(S, 0, visible.attended() as usize);
    let bias = visible.step_bias::<Sum>(
        partitioning,
        cube,
        microkernel.seq_q(),
        microkernel.seq_kv(),
    );
    let steps = visible.key_steps(cube, microkernel.seq_q(), microkernel.seq_kv());
    microkernel.runtime().attention::<Sum, Prob>(
        cube,
        &o.at(cube),
        &lse.clone().map(|tile| tile.at(cube)),
        &q.at(cube),
        &k.at(cube),
        &v.at(cube),
        &bias.at(cube),
        steps,
        Sum::cast_from(scale),
        storage,
    );
}

/// Runs cube-scope unstaged shuffle forward attention.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards shuffle attention operands, dimensions, visibility, and compaction flag"
)]
pub fn run_cube_shuffle_attention<
    EA: Numeric,
    EL: Numeric,
    ER: Numeric,
    E: Numeric,
    N: Size,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    logsumexp: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] value_dim: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] compact: bool,
) {
    let define!(Sum) = elem_of::<EA>();
    let define!(Eq) = elem_of::<EL>();
    let define!(Ek) = elem_of::<ER>();
    let define!(Ev) = operands.input2_element();
    let define!(Eo) = elem_of::<E>();
    run_cube_shuffle_entry::<Sum, Eq, Ek, Ev, Eo, N, D>(
        operands,
        served,
        logsumexp,
        partitioning,
        microkernel,
        value_dim,
        visibility,
        compact,
    );
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards shuffle attention operands, dimensions, visibility, and compaction flag"
)]
fn run_cube_shuffle_entry<
    Sum: Float,
    Eq: Float,
    Ek: Float,
    Ev: Float,
    Eo: Float,
    N: Size,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    lse: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] value_dim: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] compact: bool,
) {
    let q = operands.input0_tile(partitioning);
    let k = TileStepReads::<Ek>::from_tile(&operands.input1_tile(partitioning));
    let v = TileStepReads::<Ev>::from_tile(&operands.input2_tile(partitioning));
    let mask = operands.in4.as_ref().map(|t| t.tile(partitioning));
    let distance_bias = operands.in5.as_ref().map(|t| t.tile(partitioning));
    let o = served.tile();
    let queries = operands.u32_scalar(0usize);
    let max_q_blocks = operands.u32_scalar(1usize);
    let keys = operands.u32_scalar(2usize);
    let scale = operands.f32_scalar(0usize);
    let has_query_ends = comptime!(operands.raw_in1.is_some());

    if comptime!(compact) {
        let query_ends: ComptimeOption<&Tensor<u32>> =
            operands.raw_in1.as_ref().map(|raw| raw.as_tensor::<u32>());
        let route = PackedTileRoute::from_partitioning(
            partitioning,
            &query_ends,
            queries,
            max_q_blocks,
            microkernel.seq_q(),
        );
        if route.valid {
            for sequence in partitioning.walk().routed(B, route.sequence) {
                for head in sequence {
                    for cube in head.walk().routed(Q, route.q_block) {
                        run_cube_shuffle_one::<Sum, Eq, Ek, Ev, Eo, N>(
                            operands,
                            &cube,
                            &q,
                            &k,
                            &v,
                            &o,
                            lse,
                            &mask,
                            &distance_bias,
                            queries,
                            keys,
                            scale,
                            microkernel,
                            value_dim,
                            visibility,
                            false,
                        );
                    }
                }
            }
        }
    } else {
        for sequence in partitioning {
            for cube in sequence {
                run_cube_shuffle_one::<Sum, Eq, Ek, Ev, Eo, N>(
                    operands,
                    &cube,
                    &q,
                    &k,
                    &v,
                    &o,
                    lse,
                    &mask,
                    &distance_bias,
                    queries,
                    keys,
                    scale,
                    microkernel,
                    value_dim,
                    visibility,
                    has_query_ends,
                );
            }
        }
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards per-cube shuffle attention readers, visibility tables, and dimensions"
)]
fn run_cube_shuffle_one<Sum: Float, Eq: Float, Ek: Float, Ev: Float, Eo: Float, N: Size>(
    operands: &KernelOperands,
    cube: &Region,
    q: &Tile,
    k: &TileStepReads<Ek>,
    v: &TileStepReads<Ev>,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    distance_bias: &ComptimeOption<Tile>,
    queries: u32,
    keys: u32,
    scale: f32,
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] value_dim: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] check_box_in_bounds: bool,
) {
    let visible = visible_keys_from_operands(
        operands,
        mask,
        distance_bias,
        cube,
        queries,
        keys,
        visibility,
        true,
    );
    if comptime!(check_box_in_bounds) {
        if u32::cast_from(cube.origin(Q)) < visible.seq_q() {
            let steps = visible.key_steps(cube, microkernel.seq_q(), microkernel.region_keys());
            microkernel
                .runtime()
                .attention::<Sum, Eq, Eo, N, TileStepReads<Ek>, TileStepReads<Ev>>(
                    cube,
                    &o.at(cube),
                    &lse.clone().map(|tile| tile.at(cube)),
                    &q.at(cube),
                    k,
                    v,
                    &visible,
                    steps,
                    Sum::cast_from(scale),
                    value_dim,
                );
        }
    } else {
        let steps = visible.key_steps(cube, microkernel.seq_q(), microkernel.region_keys());
        microkernel
            .runtime()
            .attention::<Sum, Eq, Eo, N, TileStepReads<Ek>, TileStepReads<Ev>>(
                cube,
                &o.at(cube),
                &lse.clone().map(|tile| tile.at(cube)),
                &q.at(cube),
                k,
                v,
                &visible,
                steps,
                Sum::cast_from(scale),
                value_dim,
            );
    }
}

/// Runs hypercube-scope last-arrival shuffle attention (float or packed+QJL).
///
/// Idle cubes (`turn.cube_slot >= turn.active_cube_count`) execute neither `attention_partial` nor
/// `merge` and fall through uniformly so every cube reaches `served.finish()`.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards hypercube attention operands, writable slots, and arrival counters"
)]
pub fn run_hypercube_last_arrival_shuffle_attention<
    EA: Numeric,
    EL: Numeric,
    ER: Numeric,
    E: Numeric,
    N: Size,
>(
    operands: &KernelOperands,
    raw: &mut RawOutputs,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeUnstagedAttentionMicrokernel,
    #[comptime] merge: HypercubeSplitKeysMergeMicrokernel,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] packed: bool,
) {
    let define!(Sum) = elem_of::<EA>();
    let define!(Eq) = elem_of::<EL>();
    let define!(Eo) = elem_of::<E>();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();
    let mut out = raw
        .raw3
        .as_mut()
        .unwrap()
        .as_owned::<Vector<Eo, Const<1>>>();

    if comptime!(packed) {
        let key = PackedStepReads {
            tile: operands.input1_tile(partitioning),
            fixup: operands.in3.as_ref().map(|t| t.tile(partitioning)),
        };
        let value = PackedStepReads {
            tile: operands.input2_tile(partitioning),
            fixup: ComptimeOption::new_None(),
        };
        run_hypercube_last_arrival_reads::<Sum, Eq, Eo, N, PackedStepReads, PackedStepReads>(
            operands,
            &key,
            &value,
            &mut out,
            ComptimeOption::new_None(),
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            arrivals,
            partitioning,
            microkernel,
            merge,
            visibility,
        );
    } else {
        let define!(Ek) = elem_of::<ER>();
        let define!(Ev) = operands.input2_element();
        let key = TileStepReads::<Ek>::from_tile(&operands.input1_tile(partitioning));
        let value = TileStepReads::<Ev>::from_tile(&operands.input2_tile(partitioning));
        let has_lse = comptime!(raw.raw4.is_some());
        if comptime!(has_lse) {
            let mut lse = raw.raw4.as_mut().unwrap().as_owned::<Sum>();
            run_hypercube_last_arrival_reads::<Sum, Eq, Eo, N, TileStepReads<Ek>, TileStepReads<Ev>>(
                operands,
                &key,
                &value,
                &mut out,
                ComptimeOption::new_Some(&mut lse),
                &mut slot_out,
                &mut slot_max,
                &mut slot_sum,
                arrivals,
                partitioning,
                microkernel,
                merge,
                visibility,
            );
        } else {
            run_hypercube_last_arrival_reads::<Sum, Eq, Eo, N, TileStepReads<Ek>, TileStepReads<Ev>>(
                operands,
                &key,
                &value,
                &mut out,
                ComptimeOption::new_None(),
                &mut slot_out,
                &mut slot_max,
                &mut slot_sum,
                arrivals,
                partitioning,
                microkernel,
                merge,
                visibility,
            );
        }
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards typed step readers, partial slots, and arrival counters to the microkernel"
)]
fn run_hypercube_last_arrival_reads<
    Sum: Float,
    Eq: Float,
    Eo: Float,
    N: Size,
    K: cubek_microkernel::attention::plane::StepReads<N>,
    V: cubek_microkernel::attention::plane::StepReads<N>,
>(
    operands: &KernelOperands,
    key: &K,
    value: &V,
    out: &mut Tensor<Vector<Eo, Const<1>>>,
    logsumexp: ComptimeOption<&mut Tensor<Sum>>,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeUnstagedAttentionMicrokernel,
    #[comptime] merge: HypercubeSplitKeysMergeMicrokernel,
    #[comptime] visibility: AttentionVisibility,
) {
    let mask = operands.in4.as_ref().map(|t| t.tile(partitioning));
    let distance_bias = operands.in5.as_ref().map(|t| t.tile(partitioning));
    let packed_queries = comptime!(operands.raw_in1.is_some());
    let run = query_run_walk(partitioning, packed_queries);
    let first_step = run.region(0);
    let q = operands.input0_tile(partitioning);
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);

    let visible = visible_keys_from_operands(
        operands,
        &mask,
        &distance_bias,
        &first_step,
        queries,
        keys,
        visibility,
        packed_queries,
    );
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        merge.plane().splits(),
    );
    if !cube_is_idle(&first_step, &visible, &turn, packed_queries) {
        let slot_box = microkernel.runtime().attention_partial::<Sum, Eq, N, K, V>(
            run.range(turn.walk_start, turn.step_count),
            turn.cube_slot,
            &q.at(&first_step),
            key,
            value,
            &visible,
            Sum::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            merge.plane().splits(),
            merge.plane().val_dim(),
        );
        let slot_box = output_slot_box(slot_box, &visible, packed_queries);
        merge.runtime().merge::<Sum, Eo, N, Const<1>>(
            &slot_box,
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            arrivals,
            turn.active_cube_count,
        );
    }
}

#[cube]
fn query_run_walk(partitioning: &Partitioning, #[comptime] packed_queries: bool) -> Walk {
    if packed_queries {
        partitioning.walk().region(0).walk()
    } else {
        partitioning.walk()
    }
}

#[cube]
fn cube_is_idle(
    first_step: &Region,
    visible: &VisibleKeys,
    turn: &InterleavedStepTurn,
    #[comptime] packed_queries: bool,
) -> bool {
    let turn_idle = turn.cube_slot >= turn.active_cube_count;
    if packed_queries {
        first_step.origin(Q) >= visible.seq_q() as usize || turn_idle
    } else {
        turn_idle
    }
}

#[cube]
fn output_slot_box(
    slot_box: SlotBox,
    visible: &VisibleKeys,
    #[comptime] packed_queries: bool,
) -> SlotBox {
    if packed_queries {
        slot_box.in_output_run(visible.first_query() as usize, visible.seq_q() as usize)
    } else {
        slot_box
    }
}

/// Runs hypercube-scope partial shuffle attention (float or packed+QJL).
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards hypercube partial shuffle operands, slots, and split dimensions"
)]
pub fn run_hypercube_shuffle_partial_attention<EA: Numeric, EL: Numeric, ER: Numeric, N: Size>(
    operands: &KernelOperands,
    raw: &mut RawOutputs,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeUnstagedAttentionMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] val_dim: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] packed: bool,
) {
    let define!(Sum) = elem_of::<EA>();
    let define!(Eq) = elem_of::<EL>();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();

    if comptime!(packed) {
        let key = PackedStepReads {
            tile: operands.input1_tile(partitioning),
            fixup: operands.in3.as_ref().map(|t| t.tile(partitioning)),
        };
        let value = PackedStepReads {
            tile: operands.input2_tile(partitioning),
            fixup: ComptimeOption::new_None(),
        };
        run_hypercube_partial_reads::<Sum, Eq, N, PackedStepReads, PackedStepReads>(
            operands,
            &key,
            &value,
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            partitioning,
            microkernel,
            cubes,
            val_dim,
            visibility,
        );
    } else {
        let define!(Ek) = elem_of::<ER>();
        let define!(Ev) = operands.input2_element();
        let key = TileStepReads::<Ek>::from_tile(&operands.input1_tile(partitioning));
        let value = TileStepReads::<Ev>::from_tile(&operands.input2_tile(partitioning));
        run_hypercube_partial_reads::<Sum, Eq, N, TileStepReads<Ek>, TileStepReads<Ev>>(
            operands,
            &key,
            &value,
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            partitioning,
            microkernel,
            cubes,
            val_dim,
            visibility,
        );
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards typed step readers and partial slots to attention_partial"
)]
fn run_hypercube_partial_reads<
    Sum: Float,
    Eq: Float,
    N: Size,
    K: cubek_microkernel::attention::plane::StepReads<N>,
    V: cubek_microkernel::attention::plane::StepReads<N>,
>(
    operands: &KernelOperands,
    key: &K,
    value: &V,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeUnstagedAttentionMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] val_dim: usize,
    #[comptime] visibility: AttentionVisibility,
) {
    let mask = operands.in4.as_ref().map(|t| t.tile(partitioning));
    let distance_bias = operands.in5.as_ref().map(|t| t.tile(partitioning));
    let run = partitioning.walk();
    let first_step = run.region(0);
    let q = operands.input0_tile(partitioning);
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);

    let visible = visible_keys_from_operands(
        operands,
        &mask,
        &distance_bias,
        &first_step,
        queries,
        keys,
        visibility,
        false,
    );
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        cubes,
    );
    let _ = microkernel.runtime().attention_partial::<Sum, Eq, N, K, V>(
        run.range(turn.walk_start, turn.step_count),
        turn.cube_slot,
        &q.at(&first_step),
        key,
        value,
        &visible,
        Sum::cast_from(scale),
        slot_out,
        slot_max,
        slot_sum,
        cubes,
        val_dim,
    );
}

/// Runs hypercube-scope partial staged fragment attention.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards hypercube fragment partial operands, slots, and stage storage"
)]
pub fn run_hypercube_fragment_partial_attention<EA: Numeric, ER: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    raw: &mut RawOutputs,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedAttentionMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] storage: StageStorage,
) {
    let define!(Sum) = elem_of::<EA>();
    let define!(Prob) = elem_of::<ER>();
    let size!(N) = raw.raw0.as_ref().unwrap().vector_size();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();
    run_hypercube_fragment_partial_typed::<Sum, Prob, N, D>(
        operands,
        served,
        &mut slot_out,
        &mut slot_max,
        &mut slot_sum,
        partitioning,
        microkernel,
        cubes,
        visibility,
        storage,
    );
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards typed partial slots and stage storage to hypercube staged attention_partial"
)]
fn run_hypercube_fragment_partial_typed<Sum: Float, Prob: Float, N: Size, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedAttentionMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] storage: StageStorage,
) {
    let mask = operands.in4.as_ref().map(|t| t.tile(partitioning));
    let distance_bias = operands.in5.as_ref().map(|t| t.tile(partitioning));
    let run = partitioning.walk();
    let first_step = run.region(0);
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);
    let visible = visible_keys_from_operands(
        operands,
        &mask,
        &distance_bias,
        &first_step,
        queries,
        keys,
        visibility,
        false,
    );
    let q = operands.input0_tile(partitioning);
    let k = operands
        .input1_tile(partitioning)
        .within(S, 0, visible.attended() as usize);
    let v = operands
        .input2_tile(partitioning)
        .within(S, 0, visible.attended() as usize);
    let o = served.tile();
    let bias = visible.step_bias::<Sum>(
        partitioning,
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
    let _ = microkernel.runtime().attention_partial::<Sum, Prob, N>(
        partitioning,
        &o.at(&first_step),
        &q.at(&first_step),
        &k,
        &v,
        &bias,
        turn,
        Sum::cast_from(scale),
        slot_out,
        slot_max,
        slot_sum,
        cubes,
        storage,
    );
}

/// Runs hypercube-scope streaming staged fragment attention.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards hypercube stream fragment operands, slots, arrivals, and stage storage"
)]
pub fn run_hypercube_stream_fragment_attention<
    EA: Numeric,
    ER: Numeric,
    E: Numeric,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    logsumexp: &ComptimeOption<Tile>,
    raw: &mut RawOutputs,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedAttentionMicrokernel,
    #[comptime] splits: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] storage: StageStorage,
) {
    let define!(Sum) = elem_of::<EA>();
    let define!(Prob) = elem_of::<ER>();
    let define!(Out) = elem_of::<E>();
    let size!(N) = raw.raw0.as_ref().unwrap().vector_size();
    let mut slot_out = raw.raw0.as_mut().unwrap().as_owned::<Vector<Sum, N>>();
    let mut slot_max = raw.raw1.as_mut().unwrap().as_owned::<Sum>();
    let mut slot_sum = raw.raw2.as_mut().unwrap().as_owned::<Sum>();
    run_hypercube_stream_fragment_typed::<Sum, Prob, Out, N, D>(
        operands,
        served,
        logsumexp,
        &mut slot_out,
        &mut slot_max,
        &mut slot_sum,
        arrivals,
        partitioning,
        microkernel,
        splits,
        visibility,
        storage,
    );
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards typed stream fragment slots, arrivals, and storage to attention_shared"
)]
fn run_hypercube_stream_fragment_typed<
    Sum: Float,
    Prob: Float,
    Out: Float,
    N: Size,
    D: ServedDestination,
>(
    operands: &KernelOperands,
    served: &D,
    lse: &ComptimeOption<Tile>,
    slot_out: &mut Tensor<Vector<Sum, N>>,
    slot_max: &mut Tensor<Sum>,
    slot_sum: &mut Tensor<Sum>,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeStagedAttentionMicrokernel,
    #[comptime] splits: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] storage: StageStorage,
) {
    let mask = operands.in4.as_ref().map(|t| t.tile(partitioning));
    let distance_bias = operands.in5.as_ref().map(|t| t.tile(partitioning));
    let q = operands.input0_tile(partitioning);
    let key = operands.input1_tile(partitioning);
    let value = operands.input2_tile(partitioning);
    let o = served.tile();
    let len = operands.raw_in0.as_ref().unwrap().as_tensor::<u32>();
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);
    let keys_per_step = microkernel.cube().seq_kv();

    let mut longest = 1usize;
    for b in 0..len.shape(0) {
        let attended = VisibleKeys::attended_length(len, b, keys) as usize;
        longest = longest.max(VisibleKeys::max_key_steps(
            attended,
            microkernel.cube().seq_q(),
            keys_per_step,
            visibility,
        ));
    }

    let portion = partitioning.walk().portion_of(longest);
    for i in 0..portion.touched() {
        let cube = portion.region(i);
        let (from, steps) = portion.nth_steps(i);
        let (first, holders) = portion.nth_holders(i);

        let visible = visible_keys_from_operands(
            operands,
            &mask,
            &distance_bias,
            &cube,
            queries,
            keys,
            visibility,
            false,
        );
        let k = key.within(S, 0, visible.attended() as usize);
        let v = value.within(S, 0, visible.attended() as usize);
        let bias = visible.step_bias::<Sum>(
            partitioning,
            &cube,
            microkernel.cube().seq_q(),
            keys_per_step,
        );
        let taken = visible
            .key_steps(&cube, microkernel.cube().seq_q(), keys_per_step)
            .slice(from, steps);

        microkernel.runtime().attention_shared::<Sum, Prob, Out, N>(
            &cube,
            taken,
            &o.at(&cube),
            &lse.clone().map(|tile| tile.at(&cube)),
            &q.at(&cube),
            &k.at(&cube),
            &v.at(&cube),
            &bias.at(&cube),
            Sum::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            portion.nth_index(i),
            portion.run() - first,
            holders,
            splits,
            storage.clone(),
        );
    }
}
