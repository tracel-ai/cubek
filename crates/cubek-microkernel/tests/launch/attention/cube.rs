//! The cube attention microkernels on one cube's box: its planes over one box of queries, every key
//! attended. Planes of fragments, or units in their registers, contract stages the cube fills;
//! planes of shuffles read each step's keys where they lie.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{
    Launcher, Partitioning, Space, StageStorage, Tile, TileTensor, TileTensorLaunch,
};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::attention::cube::{
    CubeStagedAttentionMicrokernel, CubeStagedAttentionMicrokernelSettings,
    CubeStagedIntegerAttentionMicrokernel, CubeStagedIntegerAttentionMicrokernelSettings,
    CubeStagedRegistersAttentionMicrokernel, CubeStagedRegistersAttentionMicrokernelSettings,
    CubeUnstagedAttentionMicrokernel, CubeUnstagedAttentionMicrokernelSettings,
};
use cubek_microkernel::attention::plane::TileStepReads;
use cubek_microkernel::attention::{
    AttentionMicrokernel, AttentionVisibility, AttentionWorkItem, B, D, DV, G, KV, Q, S,
    VisibleKeys,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

use super::{AttentionElements, AttentionLaunch, AttentionLines};
use crate::launch::Lines;

/// One staged cube attention microkernel ready to launch on one cube's box of queries, `steps` of
/// its stages of keys, its operands bound as `lines` says.
#[derive(Debug, Clone)]
pub struct CubeStagedAttentionLaunch {
    pub microkernel: CubeStagedAttentionMicrokernel,
    pub item: AttentionWorkItem,
    pub seq: [usize; 2],
    lines: AttentionLines,
    storage: StageStorage,
    plane_width: u32,
}

impl CubeStagedAttentionLaunch {
    /// The staged cube attention microkernel `hw` runs at `settings`, with rows of `head_dim` in
    /// the query and key and of `val_dim` in the value, over `steps` stages of keys.
    ///
    /// # Errors
    ///
    /// Why the device runs none, or it cannot hold its stages in its shared memory.
    pub fn new(
        hw: &Hardware,
        elements: AttentionElements,
        dims: [usize; 2],
        settings: &CubeStagedAttentionMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        let item = elements.work_item(dims);
        let microkernel = CubeStagedAttentionMicrokernel::best(hw, &item, settings)?;
        let seq = [microkernel.seq_q(), microkernel.seq_kv() * steps];
        let [head_dim, val_dim] = dims;
        let stage = Space::new(&[
            (B, 1),
            (KV, 1),
            (G, 1),
            (Q, microkernel.seq_q()),
            (S, microkernel.seq_kv()),
            (D, head_dim),
            (DV, val_dim),
        ]);
        let storage = microkernel.stage_storage(&stage);
        if microkernel.shared_memory(hw, &item, &storage) > hw.shared_memory_budget() {
            return Err(Decline::Unserved {
                why: "the cube's stages hold more shared memory than the device has",
            });
        }
        Ok(Self {
            lines: AttentionLines::new(hw, lines, &item),
            microkernel,
            item,
            seq,
            storage,
            plane_width: hw.plane_dim()?,
        })
    }
}

impl AttentionLaunch for CubeStagedAttentionLaunch {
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
        distance_bias: Option<TensorBinding>,
        lengths: TensorArg,
        scale: f32,
        visibility: AttentionVisibility,
    ) -> Result<(), Decline> {
        let [queries, keys] = self.seq;
        let item = &self.item;
        let microkernel = self.microkernel;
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
            microkernel
                .tiling()
                .walk_every(&[S])
                .cubes(&[Q, G])
                .cubes(&[B, KV])
                .build(),
        );
        debug_assert_eq!(
            partitioning.box_of(ComputeScope::Cube).extent(Q),
            queries,
            "one cube holds every query"
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        let widths = self
            .lines
            .widths(&microkernel, &partitioning.box_of(ComputeScope::Cube));
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let served = microkernel.served(item);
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
        let distance_bias = distance_bias.map(|table| table.arg()).into();
        let logsumexp = logsumexp.map(|logsumexp| logsumexp.arg()).into();
        let no_mask = Option::<TileTensorLaunch>::None.into();
        // SAFETY: every operand is bound through the launcher at the problem's own extents, the
        // keys and values are read no further than the attended length, and the kernel indexes
        // no buffer but through its tiles and the one entry of the lengths; its shared memory is
        // the cube's own stages and the slots its planes merge in.
        unsafe {
            cube_staged_attention_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                query.arg(),
                key.arg(),
                value.arg(),
                out.arg(),
                logsumexp,
                no_mask,
                distance_bias,
                lengths,
                queries as u32,
                keys as u32,
                scale,
                launcher.partitioning_arg(),
                microkernel,
                self.storage.clone(),
                visibility,
                served.kernel_elements(),
            )
        }
        Ok(())
    }
}

/// One cube attention microkernel staging for its units' registers, ready to launch on one cube's
/// box of queries, `steps` of its stages of keys, its operands bound as `lines` says.
#[derive(Debug, Clone)]
pub struct CubeStagedRegistersAttentionLaunch {
    pub microkernel: CubeStagedRegistersAttentionMicrokernel,
    pub item: AttentionWorkItem,
    pub seq: [usize; 2],
    lines: AttentionLines,
    storage: StageStorage,
    plane_width: u32,
}

impl CubeStagedRegistersAttentionLaunch {
    /// The microkernel `hw` runs at `settings`, with rows of `head_dim` in
    /// the query and key and of `val_dim` in the value, over `steps` stages of keys.
    ///
    /// # Errors
    ///
    /// Why the device's cubes hold neither its stages nor its units.
    pub fn new(
        hw: &Hardware,
        elements: AttentionElements,
        dims: [usize; 2],
        settings: &CubeStagedRegistersAttentionMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        let item = elements.work_item(dims);
        let microkernel = CubeStagedRegistersAttentionMicrokernel::best(hw, &item, settings)?;
        let seq = [microkernel.seq_q(), microkernel.seq_kv() * steps];
        let [head_dim, val_dim] = dims;
        let stage = Space::new(&[
            (B, 1),
            (KV, 1),
            (G, 1),
            (Q, microkernel.seq_q()),
            (S, microkernel.seq_kv()),
            (D, head_dim),
            (DV, val_dim),
        ]);
        let storage = microkernel.stage_storage(&stage);
        if microkernel.shared_memory(hw, &item) > hw.shared_memory_budget() {
            return Err(Decline::Unserved {
                why: "the cube's stages hold more shared memory than the device has",
            });
        }
        let units = microkernel.plane_width() * microkernel.layout().planes();
        if units > hw.properties.hardware.max_units_per_cube as usize {
            return Err(Decline::Unserved {
                why: "the cube takes more units than the device's hold",
            });
        }
        Ok(Self {
            lines: AttentionLines::new(hw, lines, &item),
            microkernel,
            item,
            seq,
            storage,
            plane_width: microkernel.plane_width() as u32,
        })
    }
}

impl AttentionLaunch for CubeStagedRegistersAttentionLaunch {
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
        distance_bias: Option<TensorBinding>,
        lengths: TensorArg,
        scale: f32,
        visibility: AttentionVisibility,
    ) -> Result<(), Decline> {
        let [queries, keys] = self.seq;
        let item = &self.item;
        let microkernel = self.microkernel;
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
            microkernel
                .tiling()
                .walk_every(&[S])
                .cubes(&[Q, G])
                .cubes(&[B, KV])
                .build(),
        );
        debug_assert_eq!(
            partitioning.box_of(ComputeScope::Cube).extent(Q),
            queries,
            "one cube holds every query"
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        let widths = self
            .lines
            .widths(&microkernel, &partitioning.box_of(ComputeScope::Cube));
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let served = microkernel.served(item);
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
        let distance_bias = distance_bias.map(|table| table.arg()).into();
        let logsumexp = logsumexp.map(|logsumexp| logsumexp.arg()).into();
        let no_mask = Option::<TileTensorLaunch>::None.into();
        // SAFETY: every operand is bound through the launcher at the problem's own extents, the
        // keys and values are read no further than the attended length, and the kernel indexes
        // no buffer but through its tiles and the one entry of the lengths; its shared memory is
        // the cube's own stages and windows.
        unsafe {
            cube_staged_registers_attention_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                query.arg(),
                key.arg(),
                value.arg(),
                out.arg(),
                logsumexp,
                no_mask,
                distance_bias,
                lengths,
                queries as u32,
                keys as u32,
                scale,
                launcher.partitioning_arg(),
                microkernel,
                self.storage.clone(),
                visibility,
                item.sum,
            )
        }
        Ok(())
    }
}

/// One cube attention microkernel scoring rounded keys, ready to launch on one cube's box of
/// queries, `steps` of its stages of keys, its operands bound as `lines` says.
#[derive(Debug, Clone)]
pub struct CubeStagedIntegerAttentionLaunch {
    pub microkernel: CubeStagedIntegerAttentionMicrokernel,
    pub item: AttentionWorkItem,
    pub seq: [usize; 2],
    lines: AttentionLines,
    plane_width: u32,
}

impl CubeStagedIntegerAttentionLaunch {
    /// The microkernel `hw` runs at `settings`, with rows of `head_dim` in the query and key and of
    /// `val_dim` in the value, over `steps` stages of keys.
    ///
    /// # Errors
    ///
    /// What the device's planes lack, or why its cubes hold neither its stages nor its units.
    pub fn new(
        hw: &Hardware,
        elements: AttentionElements,
        dims: [usize; 2],
        settings: &CubeStagedIntegerAttentionMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        hw.plane_dim()?;
        let item = elements.work_item(dims);
        let microkernel = CubeStagedIntegerAttentionMicrokernel::best(hw, &item, settings)?;
        let seq = [microkernel.seq_q(), microkernel.seq_kv() * steps];
        if microkernel.shared_memory() > hw.shared_memory_budget() {
            return Err(Decline::Unserved {
                why: "the cube's stages hold more shared memory than the device has",
            });
        }
        let units = microkernel.plane_width() * microkernel.layout().planes();
        if units > hw.properties.hardware.max_units_per_cube as usize {
            return Err(Decline::Unserved {
                why: "the cube takes more units than the device's hold",
            });
        }
        Ok(Self {
            lines: AttentionLines::new(hw, lines, &item),
            microkernel,
            item,
            seq,
            plane_width: microkernel.plane_width() as u32,
        })
    }
}

impl AttentionLaunch for CubeStagedIntegerAttentionLaunch {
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
        distance_bias: Option<TensorBinding>,
        lengths: TensorArg,
        scale: f32,
        visibility: AttentionVisibility,
    ) -> Result<(), Decline> {
        let [queries, keys] = self.seq;
        let item = &self.item;
        let microkernel = self.microkernel;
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
            microkernel
                .tiling()
                .walk_every(&[S])
                .cubes(&[Q, G])
                .cubes(&[B, KV])
                .build(),
        );
        debug_assert_eq!(
            partitioning.box_of(ComputeScope::Cube).extent(Q),
            queries,
            "one cube holds every query"
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        let widths = self
            .lines
            .widths(&microkernel, &partitioning.box_of(ComputeScope::Cube));
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let served = microkernel.served(item);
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
        let distance_bias = distance_bias.map(|table| table.arg()).into();
        let logsumexp = logsumexp.map(|logsumexp| logsumexp.arg()).into();
        let no_mask = Option::<TileTensorLaunch>::None.into();
        // SAFETY: every operand is bound through the launcher at the problem's own extents, the
        // keys and values are read no further than the attended length, and the kernel indexes
        // no buffer but through its tiles and the one entry of the lengths; its shared memory is
        // the cube's own stages and windows.
        unsafe {
            cube_staged_integer_attention_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                query.arg(),
                key.arg(),
                value.arg(),
                out.arg(),
                logsumexp,
                no_mask,
                distance_bias,
                lengths,
                queries as u32,
                keys as u32,
                scale,
                launcher.partitioning_arg(),
                microkernel,
                visibility,
                item.sum,
            )
        }
        Ok(())
    }
}

/// One unstaged cube attention microkernel ready to launch on one cube's box of queries, `steps`
/// of its regions of keys, its operands bound as `lines` says.
#[derive(Debug, Clone)]
pub struct CubeUnstagedAttentionLaunch {
    pub microkernel: CubeUnstagedAttentionMicrokernel,
    pub item: AttentionWorkItem,
    pub seq: [usize; 2],
    lines: AttentionLines,
    plane_width: u32,
}

impl CubeUnstagedAttentionLaunch {
    /// The unstaged cube attention microkernel `hw` runs at `settings`, with rows of `head_dim` in
    /// the query and key and of `val_dim` in the value, over `steps` regions of keys.
    ///
    /// # Errors
    ///
    /// Why the device runs none, or it cannot hold its slots in its shared memory.
    pub fn new(
        hw: &Hardware,
        elements: AttentionElements,
        dims: [usize; 2],
        settings: &CubeUnstagedAttentionMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        let item = elements.work_item(dims);
        let microkernel = CubeUnstagedAttentionMicrokernel::best(hw, &item, settings)?;
        let seq = [microkernel.seq_q(), microkernel.region_keys() * steps];
        if microkernel.shared_memory(&item) > hw.shared_memory_budget() {
            return Err(Decline::Unserved {
                why: "the cube's slots hold more shared memory than the device has",
            });
        }
        Ok(Self {
            lines: AttentionLines::new(hw, lines, &item),
            microkernel,
            item,
            seq,
            plane_width: hw.plane_dim()?,
        })
    }
}

impl AttentionLaunch for CubeUnstagedAttentionLaunch {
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
        distance_bias: Option<TensorBinding>,
        lengths: TensorArg,
        scale: f32,
        visibility: AttentionVisibility,
    ) -> Result<(), Decline> {
        let [queries, keys] = self.seq;
        let item = &self.item;
        let microkernel = self.microkernel;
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
            microkernel
                .tiling()
                .walk_every(&[S])
                .cubes(&[Q, G])
                .cubes(&[B, KV])
                .build(),
        );
        debug_assert_eq!(
            partitioning.box_of(ComputeScope::Cube).extent(Q),
            queries,
            "one cube holds every query"
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        let widths = self
            .lines
            .widths(&microkernel, &partitioning.box_of(ComputeScope::Cube));
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let served = microkernel.served(item);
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
        let distance_bias = distance_bias.map(|table| table.arg()).into();
        let logsumexp = logsumexp.map(|logsumexp| logsumexp.arg()).into();
        let no_mask = Option::<TileTensorLaunch>::None.into();
        // SAFETY: every operand is bound through the launcher at the problem's own extents, the
        // keys and values are read no further than the attended length, and the kernel indexes
        // no buffer but through its tiles and the one entry of the lengths; its shared memory is
        // the slots its planes merge in.
        unsafe {
            cube_unstaged_attention_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                // The plane shuffle lines every operand alike.
                widths.query,
                query.arg(),
                key.arg(),
                value.arg(),
                out.arg(),
                logsumexp,
                no_mask,
                distance_bias,
                lengths,
                queries as u32,
                keys as u32,
                scale,
                launcher.partitioning_arg(),
                microkernel,
                item.val_dim,
                visibility,
                item.kernel_elements(),
            )
        }
        Ok(())
    }
}

/// The one cube walking the stages it fills over every key.
#[cube(launch_unchecked)]
fn cube_staged_attention_kernel<EA: Float, ES: Float>(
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
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] storage: StageStorage,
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
    for sequence in &partitioning {
        for cube in sequence {
            let visible = VisibleKeys::new(
                len,
                &ComptimeOption::new_None(),
                &cube,
                queries,
                keys,
                &mask,
                visibility,
            )
            .with_distance_bias(&distance_bias);
            let k = key.within(S, 0, visible.attended() as usize);
            let v = value.within(S, 0, visible.attended() as usize);
            let bias = visible.step_bias::<EA>(
                &partitioning,
                &cube,
                microkernel.seq_q(),
                microkernel.seq_kv(),
            );
            let steps = visible.key_steps(&cube, microkernel.seq_q(), microkernel.seq_kv());
            microkernel.runtime().attention::<EA, ES>(
                &cube,
                &o.at(&cube),
                &lse.clone().map(|lse| lse.at(&cube)),
                &q.at(&cube),
                &k.at(&cube),
                &v.at(&cube),
                &bias.at(&cube),
                steps,
                EA::cast_from(scale),
                storage.clone(),
            );
        }
    }
}

/// The one cube whose units contract the stages it fills in their registers, over every key.
#[cube(launch_unchecked)]
fn cube_staged_registers_attention_kernel<EA: Float>(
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
    #[comptime] microkernel: CubeStagedRegistersAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA)] _sum: ElemType,
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let q = query.tile(&partitioning);
    let key = key.tile(&partitioning);
    let value = value.tile(&partitioning);
    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    for sequence in &partitioning {
        for cube in sequence {
            let visible = VisibleKeys::new(
                len,
                &ComptimeOption::new_None(),
                &cube,
                queries,
                keys,
                &mask,
                visibility,
            )
            .with_distance_bias(&distance_bias);
            let k = key.within(S, 0, visible.attended() as usize);
            let v = value.within(S, 0, visible.attended() as usize);
            let steps = visible.key_steps(&cube, microkernel.seq_q(), microkernel.seq_kv());
            microkernel.runtime().attention::<EA>(
                &cube,
                &o.at(&cube),
                &lse.clone().map(|lse| lse.at(&cube)),
                &q.at(&cube),
                &k.at(&cube),
                &v.at(&cube),
                &visible,
                steps,
                EA::cast_from(scale),
                storage.clone(),
            );
        }
    }
}

/// The one cube whose units score the keys it rounds, over every key.
#[cube(launch_unchecked)]
fn cube_staged_integer_attention_kernel<EA: Float>(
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
    #[comptime] microkernel: CubeStagedIntegerAttentionMicrokernel,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA)] _sum: ElemType,
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let q = query.tile(&partitioning);
    let key = key.tile(&partitioning);
    let value = value.tile(&partitioning);
    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    for sequence in &partitioning {
        for cube in sequence {
            let visible = VisibleKeys::new(
                len,
                &ComptimeOption::new_None(),
                &cube,
                queries,
                keys,
                &mask,
                visibility,
            )
            .with_distance_bias(&distance_bias);
            let k = key.within(S, 0, visible.attended() as usize);
            let v = value.within(S, 0, visible.attended() as usize);
            let steps = visible.key_steps(&cube, microkernel.seq_q(), microkernel.seq_kv());
            microkernel.runtime().attention::<EA>(
                &cube,
                &o.at(&cube),
                &lse.clone().map(|lse| lse.at(&cube)),
                &q.at(&cube),
                &k.at(&cube),
                &v.at(&cube),
                &visible,
                steps,
                EA::cast_from(scale),
            );
        }
    }
}

/// The one cube's planes of shuffles reading every step's keys where they lie.
#[cube(launch_unchecked)]
fn cube_unstaged_attention_kernel<EA: Float, E: Float, N: Size>(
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
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] value_dim: usize,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let q = query.tile(&partitioning);
    let k = TileStepReads::<E>::from_tile(&key.tile(&partitioning));
    let v = TileStepReads::<E>::from_tile(&value.tile(&partitioning));
    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    for sequence in &partitioning {
        for cube in sequence {
            let visible = VisibleKeys::new(
                len,
                &ComptimeOption::new_None(),
                &cube,
                queries,
                keys,
                &mask,
                visibility,
            )
            .with_distance_bias(&distance_bias);
            let steps = visible.key_steps(&cube, microkernel.seq_q(), microkernel.region_keys());
            microkernel
                .runtime()
                .attention::<EA, E, E, N, TileStepReads<E>, TileStepReads<E>>(
                    &cube,
                    &o.at(&cube),
                    &lse.clone().map(|lse| lse.at(&cube)),
                    &q.at(&cube),
                    &k,
                    &v,
                    &visible,
                    steps,
                    EA::cast_from(scale),
                    value_dim,
                );
        }
    }
}
