//! Hypercube-scope composition launch function ([`hypercube_composition_kernel`]).

use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::{Partitioning, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulResolved;
use cubek_microkernel::radix_top_k::hypercube::HypercubeRadixTopKMicrokernel;
use cubek_microkernel::reduce::hypercube::{
    HypercubeAtomicReduceMicrokernel, HypercubeLastArrivalReduceMicrokernel,
};
use cubek_microkernel::reduce::{
    BATCH, IndexedReduceCarrierFamily, REDUCED, ReduceCarrier, ReduceCarrierFamily,
    TopKReduceCarrierFamily, TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
use cubek_microkernel::row_reduce::window_optional;

use crate::blueprint::CompositionBlueprint;
use crate::launch::boxed_tile::BoxedTileTensor;
use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;
use crate::planning::{
    AttentionBackwardMicrokernel, AttentionMicrokernel, ContractMicrokernel,
    HypercubeShuffleContractNode, MicrokernelNode, ReduceMicrokernel,
};
use crate::routines::attention::{
    run_hypercube_fragment_partial_attention, run_hypercube_last_arrival_shuffle_attention,
    run_hypercube_shuffle_partial_attention, run_hypercube_stream_fragment_attention,
};
use crate::routines::attention_backward::run_hypercube_attention_backward;
use crate::routines::reduce_input::{serve_reduce_input, split_place};

/// Runs a hypercube-scope [`CompositionBlueprint`] over `operands`, coordinating split reduction
/// partials through optional `slots` and `arrivals` and delivering each completed output tile
/// through destination `O` at vector width `VO`.
///
/// Every unit of every cube reaches `O::serve` before entering the node expansion and `dest.finish`
/// once afterward, preserving uniform control flow with no early termination on idle cubes. Cubes
/// whose run touches no tile execute zero iterations and skip incrementing `arrivals`.
///
/// # Operand Leaves
///
/// - `operands.in0`: left-hand or primary input tile tensor (buffer or TMA descriptor) bound
///   through `partitioning`.
/// - `operands.in1`: right-hand or auxiliary input tile tensor (buffer or TMA descriptor) bound
///   through `partitioning`.
/// - `operands.f32_scalar`, `operands.u32_scalar0`, `operands.u32_scalar1`, `operands.extra`:
///   optional runtime scalar leaves and boxed extended operand bundle (`in2..in5`,
///   `raw_in0..raw_in1`, `u32_scalars`).
/// - `unbound_in`: optional caller-bound [`TileOperand`] input used by fused reduction launches.
/// - `dest`: destination operand `O::Arg<E>` served at vector width `VO`; must not alias any input
///   operand, `slots`, or `arrivals`.
/// - `aux_out0`: optional auxiliary writable output tensor (such as reduction indices).
/// - `aux_out1`: optional second auxiliary writable output tensor (such as partial reduction
///   indices).
/// - `raw_outputs`: optional writable raw tensor and atomic output bundle.
/// - `slots`: optional caller-owned scratch partial tile tensor sized to at least the
///   partitioning's arrival slots in `EA`.
/// - `arrivals`: optional caller-owned zero-initialized `Atomic<u32>` slice sized to at least the
///   partitioning's arrival counters; absent for atomic-only hypercube launches.
/// - `partitioning`: runtime partitioning carrying dynamic extents and strides.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::needless_range_loop,
    reason = "each element is defined from its operand at launch, and unsized atomic arrivals are passed directly"
)]
#[cube(launch_unchecked)]
pub fn hypercube_composition_kernel<
    EA: Numeric,
    EL: Numeric,
    ER: Numeric,
    E: Numeric,
    VO: Size,
    O: Destination,
    I: TileOperand,
>(
    operands: &KernelOperands,
    unbound_in: &ComptimeOption<I::Arg>,
    dest: &mut O::Arg<E>,
    aux_out0: ComptimeOption<&mut BoxedTileTensor>,
    aux_out1: ComptimeOption<&mut BoxedTileTensor>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    slots: &mut ComptimeOption<TileTensor<'static>>,
    arrivals: ComptimeOption<&[Atomic<u32>]>,
    partitioning: Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[define(EA, EL, ER, E)] _elements: [ElemType; 4],
) {
    let served = O::serve::<E, VO>(dest, &partitioning);
    let aux0: ComptimeOption<Tile> = aux_out0.map(|tensor| tensor.tile_mut(&partitioning));
    let aux1: ComptimeOption<Tile> = aux_out1.map(|tensor| tensor.tile_mut(&partitioning));
    let node_count = blueprint.step_count();

    #[unroll]
    for node_index in 0..node_count {
        match blueprint.step_at(node_index) {
            MicrokernelNode::Contract(ContractMicrokernel::HypercubeStaged(walk)) => {
                let slot_tensor = slots.as_mut().unwrap();
                let arrival_slice = arrivals.unwrap();
                run_hypercube_staged::<EA, VO, O::Served<E>>(
                    operands,
                    &served,
                    slot_tensor,
                    arrival_slice,
                    &partitioning,
                    *walk,
                    blueprint.storage().clone(),
                );
            }
            MicrokernelNode::Contract(ContractMicrokernel::HypercubeShuffle(node)) => {
                let slot_tensor = slots.as_mut().unwrap();
                let arrival_slice = arrivals.unwrap();
                run_hypercube_shuffle::<EA, VO, O::Served<E>>(
                    operands,
                    &served,
                    slot_tensor,
                    arrival_slice,
                    &partitioning,
                    *node,
                );
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeLastArrival(microkernel)) => {
                let slot_tensor = slots.as_mut().unwrap();
                let arrival_slice = arrivals.unwrap();
                run_hypercube_last_arrival_reduce::<EL, EA, E, ER, VO, O::Served<E>, I>(
                    operands,
                    unbound_in,
                    &served,
                    &aux0,
                    &aux1,
                    slot_tensor,
                    arrival_slice,
                    &partitioning,
                    microkernel,
                );
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeAtomic(microkernel)) => {
                run_hypercube_atomic_reduce::<EL, EA, E, VO, O::Served<E>, I>(
                    operands,
                    unbound_in,
                    &served,
                    &partitioning,
                    microkernel,
                );
            }
            MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeRadixTopK(microkernel)) => {
                let slot_tensor = slots.as_mut().unwrap();
                let arrival_slice = arrivals.unwrap();
                run_hypercube_radix_top_k::<EL, E, ER, O::Served<E>, I>(
                    operands,
                    unbound_in,
                    &served,
                    &aux0,
                    &aux1,
                    slot_tensor,
                    arrival_slice,
                    &partitioning,
                    *microkernel,
                );
            }
            MicrokernelNode::Attention(attention) => match *attention {
                AttentionMicrokernel::HypercubeLastArrivalShuffle {
                    microkernel,
                    merge,
                    visibility,
                    packed,
                } => {
                    let raw = raw_outputs.as_mut().unwrap();
                    let arrival_slice = arrivals.unwrap();
                    run_hypercube_last_arrival_shuffle_attention::<EA, EL, ER, E, VO>(
                        operands,
                        raw,
                        arrival_slice,
                        &partitioning,
                        microkernel,
                        merge,
                        visibility,
                        packed,
                    );
                }
                AttentionMicrokernel::HypercubeShufflePartial {
                    microkernel,
                    cube_count,
                    value_dim_count,
                    visibility,
                    packed,
                } => {
                    let raw = raw_outputs.as_mut().unwrap();
                    run_hypercube_shuffle_partial_attention::<EA, EL, ER, VO>(
                        operands,
                        raw,
                        &partitioning,
                        microkernel,
                        cube_count,
                        value_dim_count,
                        visibility,
                        packed,
                    );
                }
                AttentionMicrokernel::HypercubeFragmentPartial {
                    microkernel,
                    cube_count,
                    visibility,
                } => {
                    let raw = raw_outputs.as_mut().unwrap();
                    run_hypercube_fragment_partial_attention::<EA, ER, O::Served<E>>(
                        operands,
                        &served,
                        raw,
                        &partitioning,
                        microkernel,
                        cube_count,
                        visibility,
                        blueprint.storage().clone(),
                    );
                }
                AttentionMicrokernel::HypercubeStreamFragment {
                    microkernel,
                    split_count,
                    visibility,
                } => {
                    let raw = raw_outputs.as_mut().unwrap();
                    let arrival_slice = arrivals.unwrap();
                    run_hypercube_stream_fragment_attention::<EA, ER, E, O::Served<E>>(
                        operands,
                        &served,
                        &aux0,
                        raw,
                        arrival_slice,
                        &partitioning,
                        microkernel,
                        split_count,
                        visibility,
                        blueprint.storage().clone(),
                    );
                }
                _ => {}
            },
            MicrokernelNode::AttentionBackward(node) => {
                if let AttentionBackwardMicrokernel::HypercubeKeyGradient {
                    microkernel,
                    pipelining,
                    visibility,
                    atomic_kv,
                } = *node
                {
                    run_hypercube_attention_backward::<EA, EL, O::Served<E>>(
                        operands,
                        &served,
                        &aux0,
                        raw_outputs,
                        &partitioning,
                        microkernel,
                        pipelining,
                        visibility,
                        atomic_kv,
                    );
                }
            }
            _ => {}
        }
    }

    served.finish();
}

#[cube]
fn run_hypercube_staged<EA: Numeric, VO: Size, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    slots: &mut TileTensor<'_>,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] walk: HypercubeStagedMatmulResolved,
    #[comptime] storage: StageStorage,
) {
    let a = operands.input0_tile(partitioning);
    let b = operands.input1_tile(partitioning);

    let stages = comptime!(partitioning.levels()[1].clone());
    let portion = partitioning.walk().portion(stages.clone());

    for i in 0..portion.touched() {
        let tile = portion.region(i);
        let (from, steps) = portion.nth_steps(i);

        let merge = slots.last_arrival::<VO>(partitioning, &portion, i, arrivals);
        walk.runtime().matmul::<EA, D>(
            tile.over(&stages).range(from, steps),
            &a.at(&tile),
            &b.at(&tile),
            merge,
            served,
            storage.clone(),
        );
    }
}

#[cube]
fn run_hypercube_shuffle<EA: Numeric, VO: Size, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    slots: &mut TileTensor<'_>,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] node: HypercubeShuffleContractNode,
) {
    let a = operands.input0_tile(partitioning);
    let b = operands.input1_tile(partitioning);

    let stages = comptime!(partitioning.levels()[1].clone());
    let portion = partitioning.walk().portion(stages.clone());

    for i in 0..portion.touched() {
        let tile = portion.region(i);
        let (from, steps) = portion.nth_steps(i);

        let merge = slots.last_arrival::<VO>(partitioning, &portion, i, arrivals);
        node.microkernel.runtime().matmul_portion::<EA, D>(
            tile.over(&stages).range(from, steps),
            &a.at(&tile),
            &b.at(&tile),
            merge,
            served,
            node.reads,
        );
    }
}

#[cube]
fn run_hypercube_last_arrival_reduce<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    D: ServedDestination,
    I: TileOperand,
>(
    operands: &KernelOperands,
    unbound_in: &ComptimeOption<I::Arg>,
    served: &D,
    indices: &ComptimeOption<Tile>,
    partial_indices: &ComptimeOption<Tile>,
    partials: &mut TileTensor<'_>,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeLastArrivalReduceMicrokernel,
) {
    let item = microkernel.item();
    let size!(K) = item.operation.written_per_row();
    let carrier = item.operation.carrier();
    let x = serve_reduce_input::<In, I>(operands, unbound_in, partitioning);
    let o = served.tile();
    let p = partials.tile_mut(partitioning);
    let part_count = operands.u32_scalar0();
    let value_count = operands.u32_scalar1();

    match carrier {
        ReduceCarrier::Values => {
            run_hypercube_last_arrival_carrier::<In, Acc, Out, Idx, N, K, ValuesReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                &p,
                partial_indices,
                arrivals,
                part_count,
                value_count,
                partitioning,
            );
        }
        ReduceCarrier::Indexed => {
            run_hypercube_last_arrival_carrier::<In, Acc, Out, Idx, N, K, IndexedReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                &p,
                partial_indices,
                arrivals,
                part_count,
                value_count,
                partitioning,
            );
        }
        ReduceCarrier::TopK { .. } => {
            run_hypercube_last_arrival_carrier::<In, Acc, Out, Idx, N, K, TopKReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                &p,
                partial_indices,
                arrivals,
                part_count,
                value_count,
                partitioning,
            );
        }
        ReduceCarrier::TopValues { .. } => {
            run_hypercube_last_arrival_carrier::<
                In,
                Acc,
                Out,
                Idx,
                N,
                K,
                TopValuesReduceCarrierFamily,
            >(
                microkernel,
                &x,
                &o,
                indices,
                &p,
                partial_indices,
                arrivals,
                part_count,
                value_count,
                partitioning,
            );
        }
    }
}

#[cube]
fn run_hypercube_last_arrival_carrier<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    K: Size,
    F: ReduceCarrierFamily,
>(
    #[comptime] microkernel: HypercubeLastArrivalReduceMicrokernel,
    x: &Tile,
    o: &Tile,
    indices: &ComptimeOption<Tile>,
    partials: &Tile,
    partial_indices: &ComptimeOption<Tile>,
    arrivals: &[Atomic<u32>],
    part_count: u32,
    value_count: u32,
    partitioning: &Partitioning,
) {
    let item = microkernel.item();
    for cube in partitioning {
        let place = split_place::<N>(&cube, item);
        microkernel
            .runtime()
            .reduce::<In, Acc, Out, Idx, N, F::Carrier<Acc, N, K>>(
                &x.at(&cube),
                &mut o.at(&cube),
                &window_optional(indices, &cube),
                &mut partials.at(&cube),
                &window_optional(partial_indices, &cube),
                arrivals,
                place.counter,
                place.part,
                part_count as usize,
                place.first_line,
                value_count as usize,
            );
    }
}

#[cube]
fn run_hypercube_radix_top_k<
    In: Numeric,
    Out: Numeric,
    Idx: Numeric,
    D: ServedDestination,
    I: TileOperand,
>(
    operands: &KernelOperands,
    unbound_in: &ComptimeOption<I::Arg>,
    served: &D,
    indices: &ComptimeOption<Tile>,
    partial_indices: &ComptimeOption<Tile>,
    partials: &mut TileTensor<'_>,
    arrivals: &[Atomic<u32>],
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeRadixTopKMicrokernel,
) {
    let x = serve_reduce_input::<In, I>(operands, unbound_in, partitioning);
    let o = served.tile();
    let p = partials.tile_mut(partitioning);
    let pi = partial_indices.as_ref().unwrap();
    let part_count = operands.u32_scalar0() as usize;
    let runtime_k = operands.optional_u32_scalar1();

    for cube in partitioning {
        let mut o_cube = o.at(&cube);
        let k = if comptime!(runtime_k.is_some()) {
            runtime_k.unwrap()
        } else {
            o_cube.flat::<Out, Const<1>>().shape() as u32
        };
        microkernel.runtime().top_k::<In, Out, Idx>(
            &x.at(&cube),
            &mut o_cube,
            &window_optional(indices, &cube),
            &mut p.at(&cube),
            &mut pi.at(&cube),
            arrivals,
            cube.coord(BATCH),
            cube.coord(REDUCED),
            part_count,
            cube.origin(REDUCED),
            k,
        );
    }
}

#[cube]
fn run_hypercube_atomic_reduce<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    N: Size,
    D: ServedDestination,
    I: TileOperand,
>(
    operands: &KernelOperands,
    unbound_in: &ComptimeOption<I::Arg>,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeAtomicReduceMicrokernel,
) {
    let x = serve_reduce_input::<In, I>(operands, unbound_in, partitioning);
    let o = served.tile();
    for cube in partitioning {
        microkernel
            .runtime()
            .reduce::<In, Acc, Out, N, Vector<Acc, N>>(&cube, &x, &o);
    }
}
