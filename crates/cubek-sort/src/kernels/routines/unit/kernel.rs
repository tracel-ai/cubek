use cubecl::ir::ElemType;
use cubecl::tile::{Partitioning, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::sort::unit::UnitSortMicrokernel;

/// Every unit of the launch, sorting its row of `input` into `values` and `indices`.
///
/// - `input`: the rows, every dim but the sorted one projected onto `BATCH`.
/// - `values`: the sorted rows, laid out as `input`.
/// - `indices`: where the caller asks for them, each sorted position's place in its row.
/// - `partitioning`: every unit's row.
/// - `microkernel`: what each unit runs.
#[cube(launch_unchecked)]
pub fn unit_sort_kernel<E: Numeric, I: Numeric>(
    input: &TileTensor<'_>,
    values: &mut TileTensor<'_>,
    indices: ComptimeOption<&mut TileTensor<'static>>,
    partitioning: Partitioning,
    #[comptime] microkernel: UnitSortMicrokernel,
    #[define(E, I)] _elements: [ElemType; 2],
) {
    let x = input.tile(&partitioning);
    let v = values.tile_mut(&partitioning);
    let i: ComptimeOption<Tile> = indices.map(|indices| indices.tile_mut(&partitioning));
    for unit in &partitioning {
        microkernel.runtime().sort::<E, I>(
            &x.at(&unit),
            &mut v.at(&unit),
            &i.clone().map(|i| i.at(&unit)),
        );
    }
}
