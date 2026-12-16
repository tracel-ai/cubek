//! Plugin trait ([`MicrokernelSet`]) and default [`StandardMicrokernelSet`] dispatching each
//! [`MicrokernelCall`] to its single-task microkernel in `cubek-microkernel` at compile time.

use cubecl::prelude::*;
use cubecl::tile::{Monoid, Region, Tile};
use cubek_std::expr::ReductionAlgebra;
use cubek_std::scope::Scope as ExecScope;

use crate::expand::TileTable;
use crate::plan::{ContractMicrokernelKind, MicrokernelCall};

/// Compile-time dispatch table mapping each [`MicrokernelCall`] of a
/// [`MicrokernelComposition`](crate::plan::MicrokernelComposition) to its `#[cube]` microkernel
/// invocation.
///
/// Downstream crates plug in custom domain-transform microkernels by implementing this trait on a
/// zero-field marker type and delegating standard calls to [`StandardMicrokernelSet`].
///
/// # Assumptions
///
/// Every call passed to [`call`](Self::call) refers to initialized tiles in `tiles` whose shapes
/// match `region`.
///
/// # Guarantees
///
/// Dispatches completely at compile time with zero GPU runtime branching.
#[cube]
pub trait MicrokernelSet<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static = (),
>: Send + Sync + 'static
{
    /// Invoke the single-task microkernel described by `call` on `region` using `tiles`.
    fn call(#[comptime] call: MicrokernelCall<E>, region: &Region, tiles: &mut TileTable);
}

/// Built-in [`MicrokernelSet`] dispatching all standard elementary microkernels in
/// `cubek-microkernel`.
pub struct StandardMicrokernelSet;

#[cube]
impl MicrokernelSet<()> for StandardMicrokernelSet {
    #[allow(
        clippy::needless_range_loop,
        reason = "cube #[unroll] loops require integer range iteration"
    )]
    fn call(#[comptime] call: MicrokernelCall<()>, region: &Region, tiles: &mut TileTable) {
        match comptime!(call) {
            MicrokernelCall::Contract {
                variant,
                semiring,
                dims,
                lhs,
                rhs,
                out,
            } => {
                let a = tiles.tile_cloned(lhs);
                let b = tiles.tile_cloned(rhs);
                let c = tiles.tile_mut(out);
                match comptime!(variant) {
                    ContractMicrokernelKind::UnitRegisters => {
                        cubek_microkernel::contract::contract_unit_registers(
                            region, &a, &b, c, semiring, dims,
                        );
                    }
                    ContractMicrokernelKind::PlaneShuffle => {
                        cubek_microkernel::contract::contract_plane_shuffle(
                            region, &a, &b, c, semiring, dims,
                        );
                    }
                    ContractMicrokernelKind::PlaneFragment => {
                        cubek_microkernel::contract::contract_plane_fragment(
                            region, &a, &b, c, semiring, dims,
                        );
                    }
                }
            }
            MicrokernelCall::Map {
                scope: exec_scope,
                inputs,
                expr,
                out,
            } => {
                let mut in_tiles = Sequence::<Tile>::new();
                let count = comptime!(inputs.len());
                #[unroll]
                for i in 0..count {
                    in_tiles.push(tiles.tile_cloned(comptime!(inputs[i])));
                }
                let scalars = tiles.scalars().clone();
                let dst = tiles.tile_mut(out);
                match comptime!(exec_scope) {
                    ExecScope::Unit | ExecScope::UnitGroup(_) => {
                        cubek_microkernel::map::unit_map_microkernel(
                            region, &in_tiles, &scalars, dst, expr,
                        );
                    }
                    ExecScope::Plane | ExecScope::PlaneGroup(_) => {
                        cubek_microkernel::map::plane_map_microkernel(
                            region, &in_tiles, &scalars, dst, expr,
                        );
                    }
                    ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                        cubek_microkernel::map::cube_map_microkernel(
                            region, &in_tiles, &scalars, dst, expr,
                        );
                    }
                }
            }
            MicrokernelCall::Reduce {
                scope: exec_scope,
                algebra,
                dims,
                input,
                auxiliary,
                out,
            } => {
                let src = tiles.tile_cloned(input);
                if comptime!(
                    algebra == ReductionAlgebra::OnlineSoftmaxProduct && auxiliary.is_some()
                ) {
                    let aux_id = comptime!(auxiliary.expect("checked is_some"));
                    let aux = tiles.tile_cloned(aux_id);
                    let dst = tiles.tile_mut(out);
                    match comptime!(exec_scope) {
                        ExecScope::Unit | ExecScope::UnitGroup(_) => {
                            cubek_microkernel::reduce::elementary::unit_online_softmax_product_microkernel(
                                &src, &aux, dst, dims,
                            );
                        }
                        ExecScope::Plane | ExecScope::PlaneGroup(_) => {
                            cubek_microkernel::reduce::elementary::plane_online_softmax_product_microkernel(
                                &src, &aux, dst, dims,
                            );
                        }
                        ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                            cubek_microkernel::reduce::elementary::cube_online_softmax_product_microkernel(
                                &src, &aux, dst, dims,
                            );
                        }
                    }
                } else {
                    let dst = tiles.tile_mut(out);
                    match comptime!(exec_scope) {
                        ExecScope::Unit | ExecScope::UnitGroup(_) => {
                            cubek_microkernel::reduce::elementary::unit_reduce_microkernel(
                                &src, dst, algebra, dims,
                            );
                        }
                        ExecScope::Plane | ExecScope::PlaneGroup(_) => {
                            cubek_microkernel::reduce::elementary::plane_reduce_microkernel(
                                &src, dst, algebra, dims,
                            );
                        }
                        ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                            cubek_microkernel::reduce::elementary::cube_reduce_microkernel(
                                &src, dst, algebra, dims,
                            );
                        }
                    }
                }
            }
            MicrokernelCall::Scan {
                scope: exec_scope,
                algebra,
                dim,
                inclusive,
                input,
                out,
            } => {
                let monoid = comptime!(match algebra {
                    ReductionAlgebra::Scalar(m) => m,
                    _ => Monoid::Sum,
                });
                let src = tiles.tile_cloned(input);
                let dst = tiles.tile_mut(out);
                match comptime!(exec_scope) {
                    ExecScope::Unit | ExecScope::UnitGroup(_) => {
                        cubek_microkernel::scan::unit_scan_microkernel(
                            &src, dst, dim, monoid, inclusive,
                        );
                    }
                    ExecScope::Plane | ExecScope::PlaneGroup(_) => {
                        cubek_microkernel::scan::plane_scan_microkernel(
                            &src, dst, dim, monoid, inclusive,
                        );
                    }
                    ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                        cubek_microkernel::scan::cube_scan_microkernel(
                            &src, dst, dim, monoid, inclusive,
                        );
                    }
                }
            }
            MicrokernelCall::Scatter {
                scope: exec_scope,
                algebra,
                index: _,
                index_inputs,
                input,
                out,
            } => {
                let monoid = comptime!(match algebra {
                    ReductionAlgebra::Scalar(m) => m,
                    _ => Monoid::Sum,
                });
                let src = tiles.tile_cloned(input);
                let idx_id = comptime!(index_inputs[0]);
                let idx = tiles.tile_cloned(idx_id);
                let dst = tiles.tile_mut(out);
                match comptime!(exec_scope) {
                    ExecScope::Unit
                    | ExecScope::UnitGroup(_)
                    | ExecScope::Plane
                    | ExecScope::PlaneGroup(_) => {
                        cubek_microkernel::scatter::unit_scatter_microkernel(
                            &src, &idx, dst, monoid,
                        );
                    }
                    ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                        cubek_microkernel::scatter::hypercube_atomic_scatter_microkernel(
                            &src, &idx, dst, monoid,
                        );
                    }
                }
            }
            MicrokernelCall::Extension { .. } => {
                comptime!(panic!(
                    "StandardMicrokernelSet: extension call should be handled by a custom MicrokernelSet"
                ));
            }
        }
    }
}
