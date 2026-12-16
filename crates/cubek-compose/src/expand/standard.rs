//! [`StandardMicrokernelSet`] dispatching all five elementary [`StandardCall`] families to
//! `cubek-microkernel`.

use cubecl::prelude::*;
use cubecl::tile::{Dimension, Monoid, Region, Semiring, Tile};
use cubek_microkernel::contract::{
    cube_staged_contract_microkernel, plane_fragment_contract_microkernel,
    plane_shuffle_contract_microkernel, plane_shuffle_walked_contract_microkernel,
    unit_registers_contract_microkernel,
};
use cubek_microkernel::map::{cube_map_microkernel, plane_map_microkernel, unit_map_microkernel};
use cubek_microkernel::reduce::{
    CubeFlashAttentionMicrokernel, cube_flash_attention_microkernel,
    cube_online_softmax_product_microkernel, cube_reduce_microkernel,
    plane_online_softmax_product_microkernel, plane_reduce_microkernel,
    unit_online_softmax_product_microkernel, unit_reduce_microkernel,
};
use cubek_microkernel::scan::{cube_scan_microkernel, plane_scan_microkernel, unit_scan_microkernel};
use cubek_microkernel::scatter::unit_scatter_microkernel;
use cubek_std::expr::{ExprTree, ReductionAlgebra};
use cubek_std::scope::Scope as ExecScope;

use crate::expand::{MicrokernelSet, TileTable};
use crate::plan::{ContractMicrokernelKind, MicrokernelCall, StandardCall};
use crate::problem::ValueId;

/// Default [`MicrokernelSet`] implementing `Contract`, `Map`, `Reduce`, `Scan`, and `Scatter`
/// via `cubek-microkernel`.
///
/// # Assumptions
///
/// Only receives [`MicrokernelCall::Standard`] calls (no domain `Extension`s).
///
/// # Guarantees
///
/// Expands every standard elementary call at compile time without GPU runtime branching.
#[derive(Debug, Clone, Copy, Default)]
pub struct StandardMicrokernelSet;

#[cube]
impl MicrokernelSet<()> for StandardMicrokernelSet {
    fn call(#[comptime] call: MicrokernelCall<()>, region: &Region, tiles: &mut TileTable) {
        match comptime!(call) {
            MicrokernelCall::Standard(standard) => dispatch_standard(standard, region, tiles),
            MicrokernelCall::Extension { .. } => {
                comptime!(panic!(
                    "StandardMicrokernelSet cannot expand Extension calls; provide a custom MicrokernelSet"
                ));
            }
        }
    }
}

#[cube]
fn dispatch_standard(#[comptime] call: StandardCall, region: &Region, tiles: &mut TileTable) {
    match comptime!(call) {
        StandardCall::Contract {
            variant,
            semiring,
            dims,
            lhs,
            rhs,
            out,
        } => dispatch_contract(region, tiles, variant, semiring, dims, lhs, rhs, out),
        StandardCall::StreamedAttention {
            q,
            k,
            v,
            out,
            lse_out,
            config,
        } => dispatch_streamed_attention(region, tiles, q, k, v, out, lse_out, config),
        StandardCall::Map {
            scope: exec_scope,
            inputs,
            expr,
            out,
        } => dispatch_map(region, tiles, exec_scope, inputs, expr, out),
        StandardCall::Reduce {
            scope: exec_scope,
            algebra,
            dims,
            input,
            auxiliary,
            out,
        } => dispatch_reduce(tiles, exec_scope, algebra, dims, input, auxiliary, out),
        StandardCall::Scan {
            scope: exec_scope,
            algebra,
            dim,
            inclusive,
            input,
            out,
        } => dispatch_scan(tiles, exec_scope, algebra, dim, inclusive, input, out),
        StandardCall::Scatter {
            algebra,
            index_inputs,
            input,
            out,
        } => dispatch_scatter(tiles, algebra, index_inputs, input, out),
    }
}

#[allow(clippy::too_many_arguments)]
#[cube]
fn dispatch_contract(
    region: &Region,
    tiles: &mut TileTable,
    #[comptime] variant: ContractMicrokernelKind,
    #[comptime] semiring: Semiring,
    #[comptime] dims: Vec<Dimension>,
    #[comptime] lhs: ValueId,
    #[comptime] rhs: ValueId,
    #[comptime] out: ValueId,
) {
    let lhs_tile = tiles.tile_cloned(lhs);
    let rhs_tile = tiles.tile_cloned(rhs);
    let out_tile = tiles.tile_mut(out);
    match comptime!(variant) {
        ContractMicrokernelKind::UnitRegisters { use_register_mma } => {
            unit_registers_contract_microkernel(
                &lhs_tile,
                &rhs_tile,
                out_tile,
                semiring,
                dims,
                use_register_mma,
            );
        }
        ContractMicrokernelKind::PlaneShuffle => {
            plane_shuffle_contract_microkernel(&lhs_tile, &rhs_tile, out_tile, semiring, dims);
        }
        ContractMicrokernelKind::PlaneShuffleWalked { multi_plane } => {
            plane_shuffle_walked_contract_microkernel(
                region,
                &lhs_tile,
                &rhs_tile,
                out_tile,
                semiring,
                multi_plane,
            );
        }
        ContractMicrokernelKind::PlaneFragment { use_hardware_mma } => {
            plane_fragment_contract_microkernel(
                &lhs_tile,
                &rhs_tile,
                out_tile,
                semiring,
                dims,
                use_hardware_mma,
            );
        }
        ContractMicrokernelKind::CubeStaged(config) => {
            cube_staged_contract_microkernel(region, &lhs_tile, &rhs_tile, out_tile, config);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cube]
fn dispatch_streamed_attention(
    region: &Region,
    tiles: &mut TileTable,
    #[comptime] q: ValueId,
    #[comptime] k: ValueId,
    #[comptime] v: ValueId,
    #[comptime] out: ValueId,
    #[comptime] lse_out: Option<ValueId>,
    #[comptime] config: CubeFlashAttentionMicrokernel,
) {
    let q_tile = tiles.tile_cloned(q);
    let k_tile = tiles.tile_cloned(k);
    let v_tile = tiles.tile_cloned(v);
    let scalars = tiles.scalars().clone();
    let mut out_tile = tiles.tile_cloned(out);
    let mut lse_tile = if comptime!(lse_out.is_some()) {
        tiles.tile_cloned(comptime!(lse_out.unwrap()))
    } else {
        out_tile.clone()
    };
    cube_flash_attention_microkernel(
        region,
        &q_tile,
        &k_tile,
        &v_tile,
        &scalars,
        &mut out_tile,
        &mut lse_tile,
        config,
    );
}

#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
fn dispatch_map(
    region: &Region,
    tiles: &mut TileTable,
    #[comptime] exec_scope: ExecScope,
    #[comptime] inputs: Vec<ValueId>,
    #[comptime] expr: ExprTree,
    #[comptime] out: ValueId,
) {
    let mut in_seq = Sequence::<Tile>::new();
    let count = comptime!(inputs.len());
    #[unroll]
    for i in 0..count {
        let vid = comptime!(inputs[i]);
        in_seq.push(tiles.tile_cloned(vid));
    }
    let scalars = tiles.scalars().clone();
    let out_tile = tiles.tile_mut(out);
    match comptime!(exec_scope) {
        ExecScope::Unit | ExecScope::UnitGroup(_) => {
            unit_map_microkernel(region, &in_seq, &scalars, out_tile, expr);
        }
        ExecScope::Plane | ExecScope::PlaneGroup(_) => {
            plane_map_microkernel(region, &in_seq, &scalars, out_tile, expr);
        }
        ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
            cube_map_microkernel(region, &in_seq, &scalars, out_tile, expr);
        }
    }
}

#[cube]
fn dispatch_reduce(
    tiles: &mut TileTable,
    #[comptime] exec_scope: ExecScope,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
    #[comptime] input: ValueId,
    #[comptime] auxiliary: Option<ValueId>,
    #[comptime] out: ValueId,
) {
    let is_coupled =
        comptime!(matches!(algebra, ReductionAlgebra::OnlineSoftmaxProduct) && auxiliary.is_some());
    if comptime!(is_coupled) {
        dispatch_coupled_softmax_reduce(
            tiles,
            exec_scope,
            dims,
            input,
            comptime!(auxiliary.unwrap()),
            out,
        );
    } else {
        dispatch_plain_reduce(tiles, exec_scope, algebra, dims, input, out);
    }
}

#[cube]
fn dispatch_coupled_softmax_reduce(
    tiles: &mut TileTable,
    #[comptime] exec_scope: ExecScope,
    #[comptime] dims: Vec<Dimension>,
    #[comptime] scores: ValueId,
    #[comptime] values: ValueId,
    #[comptime] out: ValueId,
) {
    let scores_tile = tiles.tile_cloned(scores);
    let values_tile = tiles.tile_cloned(values);
    let out_tile = tiles.tile_mut(out);
    match comptime!(exec_scope) {
        ExecScope::Unit | ExecScope::UnitGroup(_) => {
            unit_online_softmax_product_microkernel(&scores_tile, &values_tile, out_tile, dims);
        }
        ExecScope::Plane | ExecScope::PlaneGroup(_) => {
            plane_online_softmax_product_microkernel(&scores_tile, &values_tile, out_tile, dims);
        }
        ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
            cube_online_softmax_product_microkernel(&scores_tile, &values_tile, out_tile, dims);
        }
    }
}

#[cube]
fn dispatch_plain_reduce(
    tiles: &mut TileTable,
    #[comptime] exec_scope: ExecScope,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
    #[comptime] input: ValueId,
    #[comptime] out: ValueId,
) {
    let in_tile = tiles.tile_cloned(input);
    let out_tile = tiles.tile_mut(out);
    match comptime!(exec_scope) {
        ExecScope::Unit | ExecScope::UnitGroup(_) => {
            unit_reduce_microkernel(&in_tile, out_tile, algebra, dims);
        }
        ExecScope::Plane | ExecScope::PlaneGroup(_) => {
            plane_reduce_microkernel(&in_tile, out_tile, algebra, dims);
        }
        ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
            cube_reduce_microkernel(&in_tile, out_tile, algebra, dims);
        }
    }
}

#[cube]
fn dispatch_scan(
    tiles: &mut TileTable,
    #[comptime] exec_scope: ExecScope,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dim: Dimension,
    #[comptime] inclusive: bool,
    #[comptime] input: ValueId,
    #[comptime] out: ValueId,
) {
    let monoid = comptime!(match algebra {
        ReductionAlgebra::Scalar(m) => m,
        _ => panic!("scan requires a scalar Monoid"),
    });
    let in_tile = tiles.tile_cloned(input);
    let out_tile = tiles.tile_mut(out);
    match comptime!(exec_scope) {
        ExecScope::Unit | ExecScope::UnitGroup(_) => {
            unit_scan_microkernel(&in_tile, out_tile, dim, monoid, inclusive);
        }
        ExecScope::Plane | ExecScope::PlaneGroup(_) => {
            plane_scan_microkernel(&in_tile, out_tile, dim, monoid, inclusive);
        }
        ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
            cube_scan_microkernel(&in_tile, out_tile, dim, monoid, inclusive);
        }
    }
}

#[cube]
fn dispatch_scatter(
    tiles: &mut TileTable,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] index_inputs: Vec<ValueId>,
    #[comptime] input: ValueId,
    #[comptime] out: ValueId,
) {
    let monoid = comptime!(match algebra {
        ReductionAlgebra::Scalar(m) => m,
        _ => Monoid::Sum,
    });
    let in_tile = tiles.tile_cloned(input);
    let idx_tile = tiles.tile_cloned(comptime!(index_inputs[0]));
    let out_tile = tiles.tile_mut(out);
    unit_scatter_microkernel(&in_tile, &idx_tile, out_tile, monoid);
}
