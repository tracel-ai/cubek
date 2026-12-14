//! The plane attention microkernels on one work item: every query one plane's rows.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Launcher, Partitioning, Space, Tile, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::attention::plane::{
    PlaneFragmentAttentionMicrokernel, PlaneFragmentAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::{
    AttentionMicrokernel, AttentionVisibility, AttentionWorkItem, B, D, DV, G, KV, Q, S,
    VisibleKeys,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

use super::{AttentionElements, AttentionLaunch, AttentionLines};
use crate::launch::Lines;

/// One plane fragment attention microkernel ready to launch on one work item: the microkernel the
/// device picks at `settings`, over one plane's queries and `steps` stages of keys, its operands
/// bound as `lines` says.
#[derive(Debug, Clone)]
pub struct PlaneFragmentAttentionLaunch {
    pub microkernel: PlaneFragmentAttentionMicrokernel,
    pub item: AttentionWorkItem,
    /// The queries and the keys.
    pub seq: [usize; 2],
    lines: AttentionLines,
    ring: Pipelining,
    plane_width: u32,
}

impl PlaneFragmentAttentionLaunch {
    /// The best plane fragment attention microkernel `hw` runs at `settings`, with rows of
    /// `head_dim` in the query and key and of `val_dim` in the value, over `steps` stages of keys.
    ///
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        elements: AttentionElements,
        [head_dim, val_dim]: [usize; 2],
        settings: &PlaneFragmentAttentionMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        let item = elements.work_item([head_dim, val_dim]);
        let microkernel = PlaneFragmentAttentionMicrokernel::best(hw, &item, settings)?;
        let plane_width = hw.plane_dim()?;
        let ring = Pipelining::SINGLE;
        Ok(Self {
            lines: AttentionLines::new(hw, lines, &item),
            seq: [microkernel.seq_q(), microkernel.seq_kv() * steps],
            microkernel,
            item,
            ring,
            plane_width,
        })
    }
}

impl AttentionLaunch for PlaneFragmentAttentionLaunch {
    fn item(&self) -> &AttentionWorkItem {
        &self.item
    }

    fn seq(&self) -> [usize; 2] {
        self.seq
    }

    fn launch(
        &self,
        client: &Client,
        query: TensorBinding,
        key: TensorBinding,
        value: TensorBinding,
        out: TensorBinding,
        logsumexp: Option<TensorBinding>,
        sinks: Option<TensorBinding>,
        distance_bias: Option<TensorBinding>,
        lengths: TensorArg,
        scale: f32,
        visibility: AttentionVisibility,
    ) -> Result<(), Decline> {
        if sinks.is_some() {
            return Err(Decline::Unserved {
                why: "the plane fragment microkernel takes no sinks: its cube takes them in",
            });
        }
        let [queries, keys] = self.seq;
        let item = &self.item;
        let space = Space::new(&[
            (B, 1),
            (KV, 1),
            (G, 1),
            (Q, queries),
            (S, keys),
            (D, item.head_dim),
            (DV, item.val_dim),
        ]);
        let partitioning = Partitioning::new(
            space.clone(),
            self.microkernel
                .tiling()
                .walk_every(&[S])
                .launch_planes(
                    &[Q, G, B, KV],
                    PlaneOrder::new(&[(Q, 1)], CubeOrder::RowMajor),
                )
                .build(),
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        // A cube holds one plane, so its box is the plane's.
        let widths = self
            .lines
            .widths(&self.microkernel, &partitioning.box_of(ComputeScope::Plane));
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let served = self.microkernel.served(item);
        let bound = |tensor: TensorBinding, element, width, dimensions: &'static [_]| {
            launcher
                .arg(tensor, element)
                .dimensions(dimensions)
                .vectorize(width)
        };
        let query = bound(
            query,
            served.elements.query,
            widths.query,
            &[B, KV, G, Q, D],
        )
        .build()?;
        let key = bound(key, served.elements.key, widths.key, &[B, KV, S, D]).build()?;
        let value = bound(value, served.elements.value, widths.value, &[B, KV, S, DV]).build()?;
        let out = bound(out, item.elements.out, widths.out, &[B, KV, G, Q, DV]).build()?;
        // A value a query, written by whoever holds its row.
        let logsumexp = logsumexp
            .map(|logsumexp| bound(logsumexp, item.sum, 1, &[B, KV, G, Q]).build())
            .transpose()?;
        // A table of distances over the queries, read a cell a score.
        let distance_bias = distance_bias
            .map(|table| bound(table, item.sum, 1, &[B, KV, G, Q, S]).build())
            .transpose()?;
        // SAFETY: every operand is bound through the launcher at the problem's own extents, the
        // keys and values are read no further than the attended length, and the kernel indexes
        // no buffer but through its tiles and the one entry of the lengths.
        unsafe {
            plane_fragment_attention_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                query.arg(),
                key.arg(),
                value.arg(),
                out.arg(),
                logsumexp.map(|logsumexp| logsumexp.arg()).into(),
                Option::<TileTensorLaunch>::None.into(),
                distance_bias.map(|table| table.arg()).into(),
                lengths,
                queries as u32,
                keys as u32,
                scale,
                launcher.partitioning_arg(),
                self.microkernel,
                self.ring,
                visibility,
                served.kernel_elements(),
            );
        }
        Ok(())
    }
}

/// The one plane running its queries through stages of its own over every key
/// ([`PlaneFragmentAttentionMicrokernel::attention`]).
#[cube(launch_unchecked)]
fn plane_fragment_attention_kernel<EA: Float, ES: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    logsumexp: ComptimeOption<&mut TileTensor<'static>>,
    mask: ComptimeOption<&TileTensor<'static>>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneFragmentAttentionMicrokernel,
    #[comptime] ring: Pipelining,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA, ES)] _elements: [ElemType; 2],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let q = query.tile(&partitioning);
    let key = key.tile(&partitioning);
    let value = value.tile(&partitioning);
    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));

    for plane in &partitioning {
        let visible = VisibleKeys::new(
            len,
            &ComptimeOption::new_None(),
            &plane,
            queries,
            keys,
            &mask,
            visibility,
        )
        .with_distance_bias(&distance_bias);
        let k = key.within(S, 0, visible.attended() as usize);
        let v = value.within(S, 0, visible.attended() as usize);
        let bias = visible.bias::<EA>(&partitioning);
        let steps = visible.steps(&plane, microkernel.seq_q(), microkernel.seq_kv(), 1usize);

        microkernel.runtime().attention::<EA, ES>(
            &plane,
            &o.at(&plane),
            &lse.clone().map(|lse| lse.at(&plane)),
            &q.at(&plane),
            &k.at(&plane),
            &v.at(&plane),
            &bias.at(&plane),
            steps,
            EA::cast_from(scale),
            ring,
            1usize,
        );
    }
}
