//! The plane split-keys merge on its work item: the slots `splits` workers left for every query of
//! one head, each a running max, a running sum and an unnormalized output, merged by one plane a
//! query into the output and the query's logsumexp.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Launcher, Levels, Partitioning, Space, Tile, TileTensor};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::split_keys_merge::SlotBox;
use cubek_microkernel::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;

/// A plane merge ready to launch over `queries` queries of one head, each merged by `merge`, a
/// query a plane.
#[derive(Debug, Clone, Copy)]
pub struct PlaneMergeLaunch {
    pub merge: PlaneSplitKeysMergeMicrokernel,
    pub queries: usize,
}

impl PlaneMergeLaunch {
    /// `out` `[1, 1, 1, queries, val_dim]` of `out_element` and `logsumexp` `[1, 1, 1, queries]`
    /// merged from `slot_out` `[1, 1, 1, queries, splits, val_dim]` and `slot_max` and `slot_sum`
    /// `[1, 1, 1, queries, splits]`, all of `sum`, all row-major. Where `sinks` is given,
    /// `[1, 1, 1, queries]`, each query takes its logit in once.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        client: &Client,
        out: TensorArg,
        logsumexp: TensorArg,
        sinks: Option<TensorArg>,
        slot_out: TensorArg,
        slot_max: TensorArg,
        slot_sum: TensorArg,
        [sum, out_element]: [ElemType; 2],
    ) {
        // SAFETY: a plane for every query reads that query's slots and writes that query of the
        // output and the logsumexp, at their own strides.
        unsafe {
            plane_merge_kernel::launch_unchecked(
                client,
                CubeCount::new_3d(self.queries as u32, 1, 1),
                CubeDim::new_1d(self.merge.units() as u32),
                1,
                out,
                Some(logsumexp).into(),
                sinks.into(),
                slot_out,
                slot_max,
                slot_sum,
                self.merge,
                [sum, out_element],
            );
        }
    }
}

/// A plane for every query merging the query's slots: the query is `q = x`.
#[cube(launch_unchecked)]
fn plane_merge_kernel<EA: Float, E: Float, N: Size>(
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    sinks: ComptimeOption<&Tensor<EA>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let slot_box = SlotBox::new::<EA>(slot_max, 0, 0, 0, CUBE_POS_X as usize, 1usize);
    merge.runtime().merge::<EA, E, N>(
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        &sinks,
        &slot_box,
        merge.splits(),
    );
}

/// A batch.
const B: Dimension = Dimension(0);
/// A key head.
const KV: Dimension = Dimension(1);
/// A query head of the group sharing one key head.
const G: Dimension = Dimension(2);
/// A query, a row of the plane's tile.
const Q: Dimension = Dimension(3);
/// The value dim, the output's column.
const DV: Dimension = Dimension(4);

/// Which of a plane's row merges a [`PlaneMergeRowsLaunch`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneMergeRows {
    /// [`PlaneSplitKeysMergeMicrokernel::merge_rows`], once for every split's share of the rows.
    Rows,
    /// [`PlaneSplitKeysMergeMicrokernel::merge_slot_rows`], every row from every slot.
    SlotRows,
}

/// One plane merging every query of one head with one of its row merges, the queries the rows of
/// the plane's tile, `merge.queries()` of them.
#[derive(Debug, Clone, Copy)]
pub struct PlaneMergeRowsLaunch {
    pub merge: PlaneSplitKeysMergeMicrokernel,
    pub rows: PlaneMergeRows,
}

impl PlaneMergeRowsLaunch {
    /// `out` `[1, 1, 1, queries, val_dim]` of `out_element` and `logsumexp` `[1, 1, 1, queries]`
    /// merged from `slot_out` `[1, 1, 1, queries, splits, val_dim]` and `slot_max` and `slot_sum`
    /// `[1, 1, 1, queries, splits]`, all of `sum`, all row-major. Where `sinks` is given,
    /// `[1, 1, 1, queries]`, each row takes its logit in once.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot bind the launch.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        client: &Client,
        out: TensorBinding,
        logsumexp: TensorBinding,
        sinks: Option<TensorBinding>,
        slot_out: TensorArg,
        slot_max: TensorArg,
        slot_sum: TensorArg,
        [sum, out_element]: [ElemType; 2],
    ) -> Result<(), Decline> {
        let merge = self.merge;
        let (queries, val_dim) = (merge.queries(), merge.val_dim());
        let space = Space::new(&[(B, 1), (KV, 1), (G, 1), (Q, queries), (DV, val_dim)]);
        let partitioning = Partitioning::new(
            space.clone(),
            Levels::leaf(&[(Q, queries), (G, 1), (DV, val_dim)])
                .launch_planes(
                    &[Q, G, B, KV],
                    PlaneOrder::new(&[(Q, 1)], CubeOrder::RowMajor),
                )
                .build(),
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(merge.units() as u32),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let out = launcher
            .arg(out, out_element)
            .dimensions(&[B, KV, G, Q, DV])
            .vectorize(1)
            .build()?;
        let logsumexp = launcher
            .arg(logsumexp, sum)
            .dimensions(&[B, KV, G, Q])
            .vectorize(1)
            .build()?;
        let sinks = sinks
            .map(|sinks| {
                launcher
                    .arg(sinks, sum)
                    .dimensions(&[B, KV, G, Q])
                    .vectorize(1)
                    .build()
            })
            .transpose()?;
        let sinks = sinks.map(|sinks| sinks.arg());
        let (out, logsumexp) = (out.arg(), Some(logsumexp.arg()).into());
        // SAFETY: the plane reads its queries' slots and writes its rows of the output and the
        // logsumexp, which are bound through the launcher at their own extents.
        unsafe {
            match self.rows {
                PlaneMergeRows::Rows => plane_merge_rows_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    out,
                    logsumexp,
                    sinks.into(),
                    slot_out,
                    slot_max,
                    slot_sum,
                    launcher.partitioning_arg(),
                    merge,
                    [sum, out_element],
                ),
                PlaneMergeRows::SlotRows => plane_merge_slot_rows_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    out,
                    logsumexp,
                    sinks.into(),
                    slot_out,
                    slot_max,
                    slot_sum,
                    launcher.partitioning_arg(),
                    merge,
                    [sum, out_element],
                ),
            }
        }
        Ok(())
    }
}

/// One plane leaving every query of one head merged but undivided
/// ([`PlaneSplitKeysMergeMicrokernel::merge_rows_partial`]), once for every split's share, the
/// queries `merge.queries()` rows.
#[derive(Debug, Clone, Copy)]
pub struct PlaneMergeRowsPartialLaunch {
    pub merge: PlaneSplitKeysMergeMicrokernel,
}

impl PlaneMergeRowsPartialLaunch {
    /// The undivided rows: `out` `[1, 1, 1, queries, val_dim]`, `max` and `sum`
    /// `[1, 1, 1, queries]`, merged from the slots as [`PlaneMergeRowsLaunch::launch`] reads them,
    /// all of `sum_element`, all row-major.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        client: &Client,
        out: TensorArg,
        max: TensorArg,
        sum: TensorArg,
        slot_out: TensorArg,
        slot_max: TensorArg,
        slot_sum: TensorArg,
        sum_element: ElemType,
    ) {
        // SAFETY: the one plane reads every query's slots and writes every query's slot of `out`,
        // `max` and `sum`, at their own strides.
        unsafe {
            plane_merge_rows_partial_kernel::launch_unchecked(
                client,
                CubeCount::new_single(),
                CubeDim::new_1d(self.merge.units() as u32),
                out,
                max,
                sum,
                slot_out,
                slot_max,
                slot_sum,
                self.merge,
                sum_element,
            );
        }
    }
}

/// The one plane merging its rows a split's share at a time
/// ([`PlaneSplitKeysMergeMicrokernel::merge_rows`]).
#[cube(launch_unchecked)]
fn plane_merge_rows_kernel<EA: Float, E: Float>(
    out: &mut TileTensor<'_>,
    logsumexp: ComptimeOption<&mut TileTensor<'static>>,
    sinks: ComptimeOption<&TileTensor<'static>>,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    partitioning: Partitioning,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    let sinks: ComptimeOption<Tile> = sinks.map(|sinks| sinks.tile(&partitioning));
    let splits = merge.splits();
    for plane in &partitioning {
        for split in 0..splits {
            merge.runtime().merge_rows::<EA, E, Const<1>>(
                slot_out,
                slot_max,
                slot_sum,
                &o.at(&plane),
                &lse.clone().map(|lse| lse.at(&plane)),
                &sinks.clone().map(|sinks| sinks.at(&plane)),
                0usize,
                split,
            );
        }
    }
}

/// The one plane merging every row from every slot
/// ([`PlaneSplitKeysMergeMicrokernel::merge_slot_rows`]).
#[cube(launch_unchecked)]
fn plane_merge_slot_rows_kernel<EA: Float, E: Float>(
    out: &mut TileTensor<'_>,
    logsumexp: ComptimeOption<&mut TileTensor<'static>>,
    sinks: ComptimeOption<&TileTensor<'static>>,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    partitioning: Partitioning,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    let sinks: ComptimeOption<Tile> = sinks.map(|sinks| sinks.tile(&partitioning));
    for plane in &partitioning {
        merge.runtime().merge_slot_rows::<EA, E, Const<1>>(
            slot_out,
            slot_max,
            slot_sum,
            &o.at(&plane),
            &lse.clone().map(|lse| lse.at(&plane)),
            &sinks.clone().map(|sinks| sinks.at(&plane)),
            0usize,
            merge.queries(),
            merge.splits(),
        );
    }
}

/// The one plane leaving its rows undivided a split's share at a time, row `r` at slot `r`
/// ([`PlaneSplitKeysMergeMicrokernel::merge_rows_partial`]).
#[cube(launch_unchecked)]
fn plane_merge_rows_partial_kernel<EA: Float>(
    out: &mut Tensor<Vector<EA, Const<1>>>,
    max: &mut Tensor<EA>,
    sum: &mut Tensor<EA>,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
    #[define(EA)] _element: ElemType,
) {
    let splits = merge.splits();
    for split in 0..splits {
        merge.runtime().merge_rows_partial::<EA, Const<1>>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            max,
            sum,
            0usize,
            split,
            0usize,
            1usize,
            merge.queries(),
        );
    }
}
