use crate::attention::D;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};

/// `sum`, a gradient summed over a walk along `D`, its `rows` rows scaled by the attention's
/// `scale`, drained into `gradient`: the query's and the keys' gradients both carry the score's
/// scale, which the walk leaves out of every step.
#[cube]
pub fn drain_scaled<EA: Float>(sum: &Tile, gradient: &Tile, scale: EA, #[comptime] rows: usize) {
    scale_rows::<EA>(sum, scale, rows);
    sum.drained_into(gradient);
}

/// `sum`'s `rows` rows along `D` scaled by the attention's `scale`.
#[cube]
pub fn scale_rows<EA: Float>(sum: &Tile, scale: EA, #[comptime] rows: usize) {
    let mut scales = Array::<EA>::new(rows);
    #[unroll]
    for r in 0..rows {
        scales[r] = scale;
    }

    sum.along(D).mul(&scales);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{Q, S};
    use crate::attention_backward::AttentionBackwardWorkItem;
    use crate::matmul::unit::{
        UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::{Decline, Grid};
    use cubecl::tile::space::UnitCube;
    use cubecl::tile::{
        Dimension, Launcher, Levels, Partitioning, Semiring, Space, TileSpec, TileTensor,
        TileTensorLaunch,
    };
    use cubecl::zspace::shape;
    use cubek_std::Hardware;
    use cubek_std::microkernel::Microkernel;
    use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// The one unit a cube here holds.
    const ONE_UNIT: UnitCube = UnitCube {
        plane_unit_count: 1,
        plane_count: 1,
    };

    /// The sum's rows along `Q`.
    const ROWS: usize = 4;
    /// The sum's columns along `D`.
    const COLUMNS: usize = 4;
    /// The keys along `S` the sum contracts.
    const KEYS: usize = 8;

    /// The attention's scale: its product with every cell is exact in `f32`.
    const SCALE: f32 = 0.5;

    /// A unit's register sum over `gradient`'s cells, opened as the unit facades open theirs and
    /// summed `lhs · rhs` by `product` over the unit's walk of the keys, then
    /// [`drain_scaled`] at `scale` on its `rows` rows.
    ///
    /// # Operands
    ///
    /// - `lhs` `[q, s]`, `rhs` `[s, d]`: what the sum contracts, read.
    /// - `gradient` `[q, d]`: the scaled sum, written.
    /// - `partitioning`: each unit's block, walking the keys.
    /// - `scale`: what every row of the sum is multiplied by as it lands.
    #[cube(launch_unchecked)]
    fn drain_scaled_kernel(
        lhs: &TileTensor<'_>,
        rhs: &TileTensor<'_>,
        gradient: &mut TileTensor<'_>,
        partitioning: Partitioning,
        scale: f32,
        #[comptime] product: UnitRegistersMatmulMicrokernel,
        #[comptime] rows: usize,
    ) {
        let (lhs, rhs) = (lhs.tile(&partitioning), rhs.tile(&partitioning));
        let gradient = gradient.tile_mut(&partitioning);
        for unit in &partitioning {
            let (lhs, rhs) = (lhs.at(&unit), rhs.at(&unit));
            let gradient = gradient.at(&unit);
            let mut sum = gradient.register_accumulator::<f32>(
                &lhs,
                &rhs,
                comptime!(product.software_matmul()),
                Semiring::SumProd,
            );
            sum.zero();
            for step in unit.walk() {
                product.runtime().matmul(&step, &sum, &lhs, &rhs);
            }
            drain_scaled::<f32>(&sum, &gradient, scale, rows);
        }
    }

    /// Distinct eighths, `count` of them, each sum of products of them exact in `f32`.
    fn eighths(count: usize, modulo: usize, offset: f32) -> Vec<f32> {
        (0..count)
            .map(|i| ((i * 37) % modulo) as f32 / 8.0 - offset)
            .collect()
    }

    /// The moduli and offsets seeding the lhs and the rhs: coprime moduli, so no two cells of the
    /// sum and no mirrored pair are equal.
    const LHS_SEED: (usize, f32) = (23, 1.375);
    const RHS_SEED: (usize, f32) = (19, 1.125);

    /// The sum's operands, row-major: `[ROWS, KEYS]` and `[KEYS, COLUMNS]`.
    fn operands() -> [Vec<f32>; 2] {
        let [(lhs_modulo, lhs_offset), (rhs_modulo, rhs_offset)] = [LHS_SEED, RHS_SEED];
        [
            eighths(ROWS * KEYS, lhs_modulo, lhs_offset),
            eighths(KEYS * COLUMNS, rhs_modulo, rhs_offset),
        ]
    }

    /// A unit's sum of distinct cells, scaled and landed in its gradient.
    struct ScaledSum;

    impl ScopeChecker for ScaledSum {
        type Case = ();

        fn launch(&self, client: &Client, _case: &Self::Case) -> Result<Vec<Written>, Decline> {
            let hw = Hardware::from_client(client);
            let item = AttentionBackwardWorkItem {
                element: F32,
                sum: F32,
                group: 1,
                head_dim: COLUMNS,
                val_dim: COLUMNS,
            }
            .query_gradient(F32);
            let settings = UnitRegistersMatmulMicrokernelSettings::DEFAULT;
            let product = UnitRegistersMatmulMicrokernel::best(&hw, &item, &settings)?;
            let block = product.block();
            let space = Space::new(&[(Q, ROWS), (S, KEYS), (D, COLUMNS)]);
            let levels = Levels::leaf(&[
                (Q, block.rows.get()),
                (D, block.columns.get()),
                (S, block.depth.get()),
            ])
            .walk_every(&[S])
            .launch_units(&[Q, D], ONE_UNIT)
            .build();
            let partitioning = Partitioning::new(space.clone(), levels);
            let grid = Grid::Stated {
                cube_count: partitioning.cube_count(),
                cube_dim: partitioning.cube_dim(1),
            };
            let launcher = Launcher::new(client, partitioning, &space, grid)?;
            let tensor = |values: Vec<f32>, shape| {
                TestInput::builder(client.clone(), shape)
                    .dtype(F32)
                    .custom(values)
                    .generate_without_host_data()
            };
            let [lhs, rhs] = operands();
            let lhs = tensor(lhs, shape![ROWS, KEYS]);
            let rhs = tensor(rhs, shape![KEYS, COLUMNS]);
            let gradient = tensor(vec![-7.0; ROWS * COLUMNS], shape![ROWS, COLUMNS]);
            let bound = |arg, dimensions: &[Dimension]| {
                TileTensorLaunch::new(arg, F32, 1, TileSpec::direct(dimensions))
            };
            // SAFETY: every operand is bound through the launcher at the space's own extents, and
            // the kernel indexes no buffer but through its tiles.
            unsafe {
                drain_scaled_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    bound(lhs.binding().into_tensor_arg(), &[Q, S]),
                    bound(rhs.binding().into_tensor_arg(), &[S, D]),
                    bound(gradient.clone().binding().into_tensor_arg(), &[Q, D]),
                    launcher.partitioning_arg(),
                    SCALE,
                    product,
                    block.rows.get(),
                );
            }
            Ok(vec![Written {
                name: "gradient",
                tensor: gradient,
                host: HostDataType::F32,
            }])
        }

        fn reference(&self, _case: &Self::Case) -> Vec<HostData> {
            let [lhs, rhs] = operands();
            let gradient = (0..ROWS * COLUMNS)
                .map(|cell| {
                    let (row, column) = (cell / COLUMNS, cell % COLUMNS);
                    let sum: f32 = (0..KEYS)
                        .map(|key| lhs[row * KEYS + key] * rhs[key * COLUMNS + column])
                        .sum();
                    sum * SCALE
                })
                .collect();
            vec![HostData::row_major(
                HostDataVec::F32(gradient),
                shape![ROWS, COLUMNS],
            )]
        }

        /// Sums of products of eighths, scaled by a half: exact in `f32`.
        fn tolerance(&self, _case: &Self::Case) -> f32 {
            0.0
        }
    }

    /// Every row of a unit's sum is scaled once, and each cell lands in its own place in the
    /// gradient.
    #[test]
    fn the_sum_lands_scaled_in_its_own_cells() {
        ScaledSum.check([()]);
    }
}
