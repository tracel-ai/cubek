mod microkernel;

use crate::online_softmax_merge::SplitStateBox;
use core::num::NonZeroUsize;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// The merge of the slots that planes or cubes splitting the same queries' keys leave: each
/// query's running max, running sum and output of every split, weighed to their merged max and
/// normalized.
///
/// A query's slots lie side by side, one for each split, and a merged query's work is shared among
/// one plane's units. A query whose every slot saw nothing merges to zeros, its logsumexp the
/// minimum value.
///
/// # Assumptions
///
/// - Every unit of a merging plane calls it together, the plane `units` wide (the device's plane
///   width).
/// - Every slot the merge reads was written before it runs, with a sum of zero and a max of the
///   minimum value for a slot that saw no key.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneOnlineSoftmaxMergeMicrokernel {
    #[cube(comptime)]
    units: usize,
    #[cube(comptime)]
    val_dim: usize,
    #[cube(comptime)]
    splits: usize,
    #[cube(comptime)]
    queries: usize,
}

impl PlaneOnlineSoftmaxMergeMicrokernel {
    /// The merge of `splits` slots a query, `val_dim` elements of a value each, shared among
    /// `units` units, each merging plane holding `queries` queries.
    pub fn new(units: usize, val_dim: usize, splits: NonZeroUsize, queries: NonZeroUsize) -> Self {
        Self {
            units,
            val_dim,
            splits: splits.get(),
            queries: queries.get(),
        }
    }

    /// [`new`](Self::new) over counts its caller holds as plain numbers.
    ///
    /// # Panics
    ///
    /// If `splits` or `queries` is zero: a query has a slot, and a merging plane holds a query.
    pub fn counted(units: usize, val_dim: usize, splits: usize, queries: usize) -> Self {
        let splits = NonZeroUsize::new(splits).expect("a query has a slot");
        let queries = NonZeroUsize::new(queries).expect("a merging plane holds a query");
        Self::new(units, val_dim, splits, queries)
    }

    /// Units of one merging plane.
    pub fn units(&self) -> usize {
        self.units
    }

    /// Slots of one query.
    pub fn splits(&self) -> usize {
        self.splits
    }

    /// Elements of one query's value.
    pub fn val_dim(&self) -> usize {
        self.val_dim
    }

    /// Queries one merging plane holds.
    pub fn queries(&self) -> usize {
        self.queries
    }
}

#[cube]
impl PlaneOnlineSoftmaxMergeMicrokernel {
    /// The slots of `slot_box`'s queries merged into those queries of `out` by one plane, a query
    /// at a time, and each query's logsumexp written where the caller asks for it. The slots lie as
    /// [`SplitStateBox`] states; `out` is `[b, kv, g, q, dv]` and `logsumexp` `[b, kv, g, q]`, each at
    /// its own strides. Issues no barrier.
    ///
    /// # Assumptions
    ///
    /// - `active_splits` is at most the merge's splits, and slots `0..active_splits` of the box are
    ///   written.
    ///
    /// # Guarantees
    ///
    /// - Each query it writes holds its slots `0..active_splits` merged: the slots' outputs, each
    ///   rescaled from its max to their greatest, summed and divided by their sums rescaled alike,
    ///   and its logsumexp, where the caller asks for it, from that greatest max and sum.
    /// - Reads only slots `0..active_splits`, and writes the box's first queries, as many as one
    ///   plane holds, and no other cell.
    #[allow(clippy::too_many_arguments)]
    pub fn merge<EA: Float, E: Float, N: Size, NO: Size>(
        &self,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        out: &mut Tensor<Vector<E, NO>>,
        logsumexp: ComptimeOption<&mut Tensor<EA>>,
        slot_box: &SplitStateBox,
        active_splits: usize,
    ) {
        microkernel::plane_online_softmax_merge_microkernel::<EA, E, N, NO>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            slot_box,
            active_splits,
            comptime!(PlaneOnlineSoftmaxMergeMicrokernel {
                units: self.units,
                val_dim: self.val_dim,
                splits: self.splits,
                queries: self.queries,
            }),
        )
    }

    /// [`merge`](Self::merge) by `plane_count` planes of one cube, plane `plane_index` merging every
    /// `plane_count`-th query from its own. Issues no barrier.
    ///
    /// # Assumptions
    ///
    /// - Those of [`merge`](Self::merge).
    /// - `plane_index < plane_count`, both uniform across the plane.
    ///
    /// # Guarantees
    ///
    /// - Each query it writes holds what [`merge`](Self::merge) writes there.
    /// - Writes only the queries whose remainder by `plane_count` is `plane_index`.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_strided<EA: Float, E: Float, N: Size, NO: Size>(
        &self,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        out: &mut Tensor<Vector<E, NO>>,
        logsumexp: ComptimeOption<&mut Tensor<EA>>,
        slot_box: &SplitStateBox,
        active_splits: usize,
        plane_index: usize,
        plane_count: usize,
    ) {
        microkernel::plane_strided_online_softmax_merge_microkernel::<EA, E, N, NO>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            slot_box,
            active_splits,
            plane_index,
            plane_count,
            comptime!(PlaneOnlineSoftmaxMergeMicrokernel {
                units: self.units,
                val_dim: self.val_dim,
                splits: self.splits,
                queries: self.queries,
            }),
        )
    }

    /// One plane's share of the queries a group of planes split the keys of, merged from the
    /// cube's shared slots and written into `out`, normalized: of the group's queries, which lie
    /// from row `first_row` of the slots, the plane merges each whose remainder by the splits is
    /// `split`. `out`, and `logsumexp` where the caller asks for it, are windowed to the group's
    /// rows. Issues no barrier.
    ///
    /// # Assumptions
    ///
    /// - Every split's slot of the group's rows is written, and `split` is less than the splits.
    ///
    /// # Guarantees
    ///
    /// - Each row it writes holds its every split's slot merged: the slots' outputs, each rescaled
    ///   from its max to their greatest, summed and divided by their sums rescaled alike, and its
    ///   logsumexp, where the caller asks for it, from that greatest max and sum.
    /// - Writes only the plane's share of the group's rows.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_rows<EA: Float, E: Float, N: Size>(
        &self,
        slot_out: &mut [Vector<EA, N>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        first_row: usize,
        split: usize,
    ) {
        microkernel::plane_merge_rows_microkernel::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            first_row,
            split,
            comptime!(PlaneOnlineSoftmaxMergeMicrokernel {
                units: self.units,
                val_dim: self.val_dim,
                splits: self.splits,
                queries: self.queries,
            }),
        )
    }

    /// One plane's rows merged from the slots the cubes that shared their keys left, each from its
    /// first `holders` slots, and written into `out`, normalized: the first `rows` of the plane's
    /// queries, which lie from row `first_row` of the slots. `out`, and `logsumexp` where the
    /// caller asks for it, are windowed to the plane's rows. Issues no barrier.
    ///
    /// # Assumptions
    ///
    /// - Slots `0..holders` of each of those rows are written, `holders` at most the splits.
    ///
    /// # Guarantees
    ///
    /// - Each row it writes holds its slots `0..holders` merged: the slots' outputs, each rescaled
    ///   from its max to their greatest, summed and divided by their sums rescaled alike, and its
    ///   logsumexp, where the caller asks for it, from that greatest max and sum.
    /// - Writes only the plane's first `rows` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_slot_rows<EA: Float, E: Float, N: Size>(
        &self,
        slot_out: &mut [Vector<EA, N>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        first_row: usize,
        rows: usize,
        holders: usize,
    ) {
        microkernel::plane_merge_slot_rows_microkernel::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            first_row,
            rows,
            holders,
            comptime!(PlaneOnlineSoftmaxMergeMicrokernel {
                units: self.units,
                val_dim: self.val_dim,
                splits: self.splits,
                queries: self.queries,
            }),
        )
    }

    /// [`merge_slot_rows`](Self::merge_slot_rows) for a plane owning a contiguous `self.val_dim`
    /// slice starting at `dv_origin` of each `total_val_dim`-wide slot row, writing `logsumexp`
    /// only when `write_logsumexp` holds.
    ///
    /// # Assumptions
    ///
    /// - Slots `0..holders` of each row in `first_row..first_row + rows.min(self.queries)` are
    ///   written with `total_val_dim` elements per slot, `holders <= self.splits`.
    /// - `dv_origin` is a multiple of `N::value()`, `dv_origin + self.val_dim <= total_val_dim`,
    ///   and `out`'s vector width divides `N::value()`.
    ///
    /// # Guarantees
    ///
    /// - Writes each row's merged normalized slice into `out` and, when `write_logsumexp` holds
    ///   and `logsumexp` is `Some`, its row logsumexp.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_slot_slice_rows<EA: Float, E: Float, N: Size>(
        &self,
        slot_out: &mut [Vector<EA, N>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        first_row: usize,
        rows: usize,
        holders: usize,
        dv_origin: usize,
        #[comptime] total_val_dim: usize,
        write_logsumexp: bool,
    ) {
        microkernel::plane_merge_slot_slice_rows_microkernel::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            first_row,
            rows,
            holders,
            dv_origin,
            total_val_dim,
            write_logsumexp,
            comptime!(PlaneOnlineSoftmaxMergeMicrokernel {
                units: self.units,
                val_dim: self.val_dim,
                splits: self.splits,
                queries: self.queries,
            }),
        )
    }

    /// [`merge_rows`](Self::merge_rows), its merged rows left undivided in slots rather than
    /// written: of the first `rows`, row `r`'s output, merged max and sum at slot
    /// `first_slot + r · row_stride` of `out`, `max` and `sum`. Issues no barrier.
    ///
    /// # Assumptions
    ///
    /// - Those of [`merge_rows`](Self::merge_rows).
    ///
    /// # Guarantees
    ///
    /// - Each row it writes holds its every split's slot merged, undivided: the slots' outputs,
    ///   each rescaled from its max to their greatest, summed, in `out`; that greatest max in
    ///   `max`; and the slots' sums rescaled alike and summed in `sum`.
    /// - Writes only the slots of the plane's share of its first `rows` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_rows_partial<EA: Float, N: Size>(
        &self,
        slot_out: &mut [Vector<EA, N>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        out: &mut [Vector<EA, N>],
        max: &mut [EA],
        sum: &mut [EA],
        first_row: usize,
        split: usize,
        first_slot: usize,
        row_stride: usize,
        rows: usize,
    ) {
        microkernel::plane_merge_rows_partial_microkernel::<EA, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            max,
            sum,
            first_row,
            split,
            first_slot,
            row_stride,
            rows,
            comptime!(PlaneOnlineSoftmaxMergeMicrokernel {
                units: self.units,
                val_dim: self.val_dim,
                splits: self.splits,
                queries: self.queries,
            }),
        )
    }
}
