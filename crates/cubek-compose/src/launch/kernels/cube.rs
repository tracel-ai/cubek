//! Cube-scope composition launch function ([`cube_composition_kernel`]).

use cubecl::std::tensor::layout::CoordsDyn;
use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand, TileOperand};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Partitioning, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::{CubeShuffleMatmulResolved, CubeStagedMatmulResolved};
use cubek_microkernel::matmul::{MatmulOperands, MatmulRead};
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernel;
use cubek_microkernel::reduce::{
    IndexedReduceCarrierFamily, ReduceCarrier, ReduceCarrierFamily, TopKReduceCarrierFamily,
    TopValuesReduceCarrierFamily, ValuesReduceCarrierFamily,
};
use cubek_microkernel::rms_norm::R;
use cubek_microkernel::rms_norm::cube::{CubeGroupsRmsNormMicrokernel, CubeRmsNormMicrokernel};
use cubek_microkernel::row_store::CubeStage;
use cubek_microkernel::swiglu::cube::CubeSwigluMicrokernel;

use crate::blueprint::CompositionBlueprint;
use crate::launch::kernels::attention::{
    run_optional_cube_shuffle_attention, run_optional_cube_staged_attention,
};
use crate::launch::kernels::attention_backward::run_optional_cube_attention_backward;
use crate::launch::kernels::reduce_input::serve_reduce_input;
use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;

/// Runs a cube-scope [`CompositionBlueprint`] over `operands`, delivering its output through
/// destination `O` at vector width `VO`.
///
/// Every unit of every cube reaches `O::serve` before entering the node expansion and `dest.finish`
/// once afterward, preserving uniform control flow with no early termination on idle cubes.
///
/// # Operand Leaves
///
/// - `operands.in0`: left-hand input tile tensor (plain buffer, packed block-scaled tensor, or TMA
///   descriptor) bound through `partitioning`.
/// - `operands.in1`: right-hand input tile tensor (plain buffer, slab stack, packed block-scaled
///   tensor, or TMA descriptor) bound through `partitioning`.
/// - `operands.in2`..`operands.in7`, `operands.out0`..`operands.out3`, `operands.atomic_out`,
///   `operands.u32_scalars`, `operands.f32_scalars`: optional composition operand slots and runtime
///   scalar leaves.
/// - `dest`: destination operand `O::Arg<E>` (buffer, TMA store descriptor, external sink, or
///   region handoff) served at vector width `VO`; must not alias any input operand.
/// - `raw_outputs`: optional writable raw tensor and atomic output bundle.
/// - `partitioning`: runtime partitioning carrying dynamic extents and strides.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
pub fn cube_composition_kernel<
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
    aux_out: ComptimeOption<&mut TileTensor<'static>>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: Partitioning,
    #[comptime] blueprint: CompositionBlueprint,
    #[define(EA, EL, ER, E)] _elements: [ElemType; 4],
) {
    let served = O::serve::<E, VO>(dest, &partitioning);
    let aux0: ComptimeOption<Tile> = aux_out.map(|tensor| tensor.tile_mut(&partitioning));
    let node_count = comptime!(blueprint.composition.nodes.len());

    #[unroll]
    for node_index in 0..node_count {
        let maybe_walk = comptime!(blueprint.cube_staged_at(node_index));
        let storage = comptime!(blueprint.storage.clone());
        run_optional_cube_staged::<EA, O::Served<E>>(
            operands,
            &served,
            &partitioning,
            maybe_walk,
            storage,
        );
        let maybe_shuffle = comptime!(blueprint.cube_shuffle_at(node_index));
        run_optional_cube_shuffle::<EA, O::Served<E>>(
            operands,
            &served,
            &partitioning,
            maybe_shuffle,
        );
        let maybe_rms_norm =
            comptime!(blueprint.cube_rms_norm_at(node_index).map(|(mk, store)| {
                let stage = store.cube_stage(&blueprint.partitioning.box_of(ComputeScope::Cube));
                (mk, stage)
            }));
        run_optional_cube_rms_norm::<O::Served<E>>(
            operands,
            &served,
            &partitioning,
            maybe_rms_norm,
        );
        let maybe_groups_rms_norm = comptime!(blueprint.cube_groups_rms_norm_at(node_index).map(
            |(mk, store)| {
                let cube_box = blueprint.partitioning.box_of(ComputeScope::Cube);
                let groups = cube_box.extent(R);
                let stage = store.cube_stage(&cube_box);
                (mk, groups, stage)
            }
        ));
        run_optional_cube_groups_rms_norm::<O::Served<E>>(
            operands,
            &served,
            &partitioning,
            maybe_groups_rms_norm,
        );
        let maybe_swiglu = comptime!(blueprint.cube_swiglu_at(node_index).map(|(mk, store)| {
            let stage = store.cube_stage(&blueprint.partitioning.box_of(ComputeScope::Cube));
            (mk, stage)
        }));
        run_optional_cube_swiglu::<O::Served<E>>(operands, &served, &partitioning, maybe_swiglu);
        let maybe_reduce = comptime!(blueprint.cube_staged_reduce_at(node_index));
        run_optional_cube_reduce::<EL, EA, E, ER, VO, O::Served<E>, I>(
            operands,
            unbound_in,
            &served,
            &aux0,
            &partitioning,
            maybe_reduce,
        );
        let is_relayout = comptime!(blueprint.is_cube_relayout_at(node_index));
        run_optional_cube_relayout::<E, VO, O::Served<E>>(
            operands,
            &served,
            &partitioning,
            is_relayout,
        );
        let maybe_staged_attn = comptime!(blueprint.cube_staged_attention_at(node_index));
        let attn_storage = comptime!(blueprint.storage.clone());
        run_optional_cube_staged_attention::<EA, ER, O::Served<E>>(
            operands,
            &served,
            &aux0,
            &partitioning,
            maybe_staged_attn,
            attn_storage,
        );
        let maybe_shuffle_attn = comptime!(blueprint.cube_shuffle_attention_at(node_index));
        run_optional_cube_shuffle_attention::<EA, EL, ER, E, VO, O::Served<E>>(
            operands,
            &served,
            &aux0,
            &partitioning,
            maybe_shuffle_attn,
        );
        let maybe_bwd = comptime!(blueprint.attention_backward_at(node_index));
        run_optional_cube_attention_backward::<EA, EL, O::Served<E>>(
            operands,
            &served,
            &aux0,
            raw_outputs,
            &partitioning,
            maybe_bwd,
        );
    }

    served.finish();
}

#[cube]
fn run_optional_cube_staged<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_walk: Option<CubeStagedMatmulResolved>,
    #[comptime] storage: StageStorage,
) {
    if comptime!(maybe_walk.is_some()) {
        let walk = comptime!(maybe_walk.unwrap());
        let a = operands.input0_tile(partitioning);
        let b = operands.input1_tile(partitioning);

        for cube in partitioning {
            let b_cube = b.at(&cube);
            walk.runtime().matmul::<EA, D>(
                cube.walk_within(&b_cube),
                &a.at(&cube),
                &b_cube,
                served,
                &cube,
                storage.clone(),
            );
        }
    }
}

#[cube]
fn run_optional_cube_shuffle<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_shuffle: Option<(
        CubeShuffleMatmulResolved,
        MatmulOperands<MatmulRead>,
        bool,
    )>,
) {
    if comptime!(maybe_shuffle.is_some()) {
        let (microkernel, reads, persistent) = comptime!(maybe_shuffle.unwrap());
        let a = operands.input0_tile(partitioning);
        let b = operands.input1_tile(partitioning);

        let cubes = if comptime!(persistent) {
            partitioning.walk().portion_of(1usize).regions()
        } else {
            partitioning.walk()
        };
        for cube in cubes {
            microkernel
                .runtime()
                .matmul::<EA, D>(&cube, served, &a.at(&cube), &b.at(&cube), reads);
        }
    }
}

#[cube]
fn run_optional_cube_rms_norm<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_node: Option<(CubeRmsNormMicrokernel, CubeStage)>,
) {
    if comptime!(maybe_node.is_some()) {
        let (microkernel, stage) = comptime!(maybe_node.clone().unwrap());
        let define!(EF) = operands.input0_element();
        let x = operands.input0_tile(partitioning);
        let w = operands.input1_tile(partitioning);
        let o = served.tile();
        let epsilon = operands.f32_scalar(0usize);

        for cube in partitioning {
            microkernel.runtime().rms_norm::<EF>(
                &cube,
                &x.at(&cube),
                &w.at(&cube),
                &o.at(&cube),
                epsilon,
                stage.clone(),
            );
        }
    }
}

#[cube]
fn run_optional_cube_groups_rms_norm<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_node: Option<(CubeGroupsRmsNormMicrokernel, usize, CubeStage)>,
) {
    if comptime!(maybe_node.is_some()) {
        let (microkernel, groups, stage) = comptime!(maybe_node.clone().unwrap());
        let define!(EF) = operands.input0_element();
        let x = operands.input0_tile(partitioning);
        let w = operands.input1_tile(partitioning);
        let o = served.tile();
        let epsilon = operands.f32_scalar(0usize);

        for cube in partitioning {
            microkernel.runtime().rms_norm::<EF>(
                &cube,
                &x.at(&cube),
                &w.at(&cube),
                &o.at(&cube),
                epsilon,
                groups,
                stage.clone(),
            );
        }
    }
}

#[cube]
fn run_optional_cube_swiglu<D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] maybe_node: Option<(CubeSwigluMicrokernel, CubeStage)>,
) {
    if comptime!(maybe_node.is_some()) {
        let (microkernel, stage) = comptime!(maybe_node.clone().unwrap());
        let define!(EF) = operands.input0_element();
        let x = operands.input0_tile(partitioning);
        let o = served.tile();

        for cube in partitioning {
            microkernel
                .runtime()
                .swiglu::<EF>(&cube, &x.at(&cube), &o.at(&cube), stage.clone());
        }
    }
}

#[cube]
fn run_optional_cube_reduce<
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
    partitioning: &Partitioning,
    #[comptime] maybe_microkernel: Option<CubeStagedReduceMicrokernel>,
) {
    if comptime!(maybe_microkernel.is_some()) {
        let microkernel = comptime!(maybe_microkernel.unwrap());
        let item = comptime!(microkernel.item());
        let size!(K) = comptime!(item.operation.written_per_row());
        let carrier = comptime!(item.operation.carrier());
        let x = serve_reduce_input::<In, I>(operands, unbound_in, partitioning);
        let o = served.tile();

        if comptime!(matches!(carrier, ReduceCarrier::Values)) {
            run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, ValuesReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        if comptime!(matches!(carrier, ReduceCarrier::Indexed)) {
            run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, IndexedReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        if comptime!(matches!(carrier, ReduceCarrier::TopK { .. })) {
            run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, TopKReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
        if comptime!(matches!(carrier, ReduceCarrier::TopValues { .. })) {
            run_cube_reduce_carrier::<In, Acc, Out, Idx, N, K, TopValuesReduceCarrierFamily>(
                microkernel,
                &x,
                &o,
                indices,
                partitioning,
            );
        }
    }
}

#[cube]
fn run_cube_reduce_carrier<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    K: Size,
    F: ReduceCarrierFamily,
>(
    #[comptime] microkernel: CubeStagedReduceMicrokernel,
    x: &Tile,
    o: &Tile,
    indices: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
) {
    for cube in partitioning {
        microkernel
            .runtime()
            .reduce::<In, Acc, Out, Idx, N, F::Carrier<Acc, N, K>>(&cube, x, o, indices);
    }
}

#[cube]
fn run_optional_cube_relayout<E: Numeric, V: Size, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
    #[comptime] is_relayout: bool,
) {
    if comptime!(is_relayout) {
        let src = operands.input0_tile(partitioning);
        let dst = served.tile();
        let rank = comptime!(partitioning.space().rank());
        let level = comptime!(partitioning.levels()[0].clone());
        for cube in partitioning.over(&level) {
            let s = src.at(&cube);
            let mut d = dst.at(&cube);
            let r = s.view::<E, V>();
            let mut w = d.view_mut::<E, V>();
            let shape = r.shape();
            let mut total = 1u32;
            #[unroll]
            for p in 0..rank {
                total *= shape[p];
            }
            let mut i = UNIT_POS;
            while i < total {
                let mut pos = CoordsDyn::new();
                #[unroll]
                for p in 0..rank {
                    let mut finer = 1u32;
                    #[unroll]
                    for q in p + 1..rank {
                        finer *= shape[q];
                    }
                    pos.push((i / finer) % shape[p]);
                }
                w.write(pos.clone(), r.read(pos));
                i += CUBE_DIM;
            }
        }
    }
}
