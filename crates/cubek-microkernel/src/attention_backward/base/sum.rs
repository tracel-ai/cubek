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
    use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::{Decline, Grid};
    use cubecl::tile::space::UnitCube;
    use cubecl::tile::{
        Dimension, Launcher, Levels, Partitioning, Semiring, Space, TileSpec, TileTensor,
        TileTensorLaunch,
    };
    use cubecl::zspace::shape;
    use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// The one unit a launch here holds.
    const ONE_UNIT: UnitCube = UnitCube {
        plane_unit_count: 1,
        plane_count: 1,
    };

    /// The sum's rows along `Q`.
    const ROWS: usize = 4;
    /// The sum's columns along `D`.
    const COLUMNS: usize = 8;
    /// The keys along `S` the sum would contract, which only shape its block.
    const KEYS: usize = 4;

    /// Every cell of the sum.
    const CELL: f32 = 0.75;
    /// The attention's scale: its product with a cell is exact in `f32`.
    const SCALE: f32 = 0.5;

    /// What a unit's register sum, every cell of it [`CELL`], goes through before it lands.
    #[derive(Debug, Clone, Copy)]
    enum SumStep {
        /// [`scale_rows`], then a plain drain.
        ScaleRows,
        /// [`drain_scaled`].
        DrainScaled,
    }

    /// A unit's register sum over `gradient`'s cells, opened as the unit facades open theirs on
    /// `lhs · rhs` and set to `cell` everywhere, scaled by `scale` on its `rows` rows and drained.
    ///
    /// # Operands
    ///
    /// - `lhs` `[q, s]`, `rhs` `[s, d]`: what the sum would contract, read for their shape only.
    /// - `gradient` `[q, d]`: the scaled sum, written.
    /// - `partitioning`: one unit over the whole space.
    #[cube(launch_unchecked)]
    fn scale_rows_kernel(
        lhs: &TileTensor<'_>,
        rhs: &TileTensor<'_>,
        gradient: &mut TileTensor<'_>,
        partitioning: Partitioning,
        cell: f32,
        scale: f32,
        #[comptime] rows: usize,
    ) {
        let (lhs, rhs) = (lhs.tile(&partitioning), rhs.tile(&partitioning));
        let gradient = gradient.tile_mut(&partitioning);
        for unit in &partitioning {
            let gradient = gradient.at(&unit);
            let mut sum = gradient.register_accumulator::<f32>(
                &lhs.at(&unit),
                &rhs.at(&unit),
                comptime!(UnitRegistersMatmulMicrokernel::register_budget()),
                Semiring::SumProd,
            );
            sum.init::<f32>(cell);
            scale_rows::<f32>(&sum, scale, rows);
            sum.drained_into(&gradient);
        }
    }

    /// [`scale_rows_kernel`] through [`drain_scaled`].
    ///
    /// # Operands
    ///
    /// As [`scale_rows_kernel`]'s.
    #[cube(launch_unchecked)]
    fn drain_scaled_kernel(
        lhs: &TileTensor<'_>,
        rhs: &TileTensor<'_>,
        gradient: &mut TileTensor<'_>,
        partitioning: Partitioning,
        cell: f32,
        scale: f32,
        #[comptime] rows: usize,
    ) {
        let (lhs, rhs) = (lhs.tile(&partitioning), rhs.tile(&partitioning));
        let gradient = gradient.tile_mut(&partitioning);
        for unit in &partitioning {
            let gradient = gradient.at(&unit);
            let mut sum = gradient.register_accumulator::<f32>(
                &lhs.at(&unit),
                &rhs.at(&unit),
                comptime!(UnitRegistersMatmulMicrokernel::register_budget()),
                Semiring::SumProd,
            );
            sum.init::<f32>(cell);
            drain_scaled::<f32>(&sum, &gradient, scale, rows);
        }
    }

    /// One unit's sum, scaled and landed in its gradient.
    struct ScaledSum;

    impl ScopeChecker for ScaledSum {
        type Case = SumStep;

        fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
            let space = Space::new(&[(Q, ROWS), (S, KEYS), (D, COLUMNS)]);
            let levels = Levels::leaf(&[(Q, ROWS), (D, COLUMNS), (S, KEYS)])
                .launch_units(&[Q], ONE_UNIT)
                .build();
            let partitioning = Partitioning::new(space.clone(), levels);
            let grid = Grid::Stated {
                cube_count: partitioning.cube_count(),
                cube_dim: partitioning.cube_dim(1),
            };
            let launcher = Launcher::new(client, partitioning, &space, grid)?;
            let tensor = |cells: usize, shape| {
                TestInput::builder(client.clone(), shape)
                    .dtype(F32)
                    .custom(vec![-7.0; cells])
                    .generate_without_host_data()
            };
            let lhs = tensor(ROWS * KEYS, shape![ROWS, KEYS]);
            let rhs = tensor(KEYS * COLUMNS, shape![KEYS, COLUMNS]);
            let gradient = tensor(ROWS * COLUMNS, shape![ROWS, COLUMNS]);
            let bound = |arg, dimensions: &[Dimension]| {
                TileTensorLaunch::new(arg, F32, 1, TileSpec::direct(dimensions))
            };
            let (lhs, rhs) = (
                bound(lhs.binding().into_tensor_arg(), &[Q, S]),
                bound(rhs.binding().into_tensor_arg(), &[S, D]),
            );
            let written = bound(gradient.clone().binding().into_tensor_arg(), &[Q, D]);
            let (cube_count, cube_dim) = (launcher.cube_count(), launcher.cube_dim());
            let partitioning = launcher.partitioning_arg();
            // SAFETY: every operand is bound through the launcher at the space's own extents, and
            // the kernel indexes no buffer but through its tiles.
            unsafe {
                match case {
                    SumStep::ScaleRows => scale_rows_kernel::launch_unchecked(
                        client,
                        cube_count,
                        cube_dim,
                        lhs,
                        rhs,
                        written,
                        partitioning,
                        CELL,
                        SCALE,
                        ROWS,
                    ),
                    SumStep::DrainScaled => drain_scaled_kernel::launch_unchecked(
                        client,
                        cube_count,
                        cube_dim,
                        lhs,
                        rhs,
                        written,
                        partitioning,
                        CELL,
                        SCALE,
                        ROWS,
                    ),
                }
            }
            Ok(vec![Written {
                name: "gradient",
                tensor: gradient,
                host: HostDataType::F32,
            }])
        }

        fn reference(&self, _case: &Self::Case) -> Vec<HostData> {
            vec![HostData::row_major(
                HostDataVec::F32(vec![CELL * SCALE; ROWS * COLUMNS]),
                shape![ROWS, COLUMNS],
            )]
        }

        /// One product, exact in `f32`.
        fn tolerance(&self, _case: &Self::Case) -> f32 {
            0.0
        }
    }

    /// Every row of a unit's sum is scaled once, and lands in the gradient as it was scaled.
    #[test]
    fn every_row_of_the_sum_is_scaled() {
        ScaledSum.check([SumStep::ScaleRows]);
    }

    /// The sum drained scaled lands as every cell times the scale.
    #[test]
    fn the_sum_drains_scaled() {
        ScaledSum.check([SumStep::DrainScaled]);
    }
}
