//! The hypercube attention microkernels on one box of queries whose keys its cubes share: each cube
//! walks its run of the keys, its planes leaving their partials in its slot, and the slots are
//! merged into the output and the logsumexp, by the last cube of the box to arrive or by a second
//! launch.

use core::num::NonZeroUsize;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Launcher, Partitioning, Space, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::codebook::TileStepReader;
use cubek_microkernel::dual_contract::hypercube::{
    HypercubeStagedDualContractMicrokernel, HypercubeStagedDualContractMicrokernelSettings,
    HypercubeUnstagedDualContractMicrokernel, HypercubeUnstagedDualContractMicrokernelSettings,
};
use cubek_microkernel::dual_contract::{
    B, D, DV, DualContractMicrokernel, DualContractWorkItem, G, KV, Q, S, VisibleSteps,
};
use cubek_microkernel::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use cubek_microkernel::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel;
use cubek_std::Hardware;
use cubek_std::band::BandVisibility;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::TestInput;

use super::{AttentionElements, AttentionLaunch, AttentionLines};
use crate::launch::Lines;
use crate::launch::online_softmax_merge::PlaneMergeLaunch;

/// The cubes sharing the box's keys: three, so keys three steps long are cut into three runs whose
/// partials the last arrival merges, and keys one step long leave two cubes nothing to walk.
const CUBES: NonZeroUsize = NonZeroUsize::new(3).unwrap();

/// One unstaged hypercube attention microkernel ready to launch on one box of queries, `steps` of its cube's
/// steps of keys, the keys shared by [`CUBES`] cubes, its operands bound as `lines` says.
#[derive(Debug, Clone)]
pub struct HypercubeAttentionLaunch {
    pub microkernel: HypercubeUnstagedDualContractMicrokernel,
    pub item: DualContractWorkItem,
    pub seq: [usize; 2],
    lines: AttentionLines,
    plane_width: u32,
}

impl HypercubeAttentionLaunch {
    /// The unstaged hypercube attention microkernel `hw` runs at `settings`, with rows of
    /// `head_dim` in the query and key and of `val_dim` in the value, over `steps` steps of keys.
    ///
    /// # Errors
    ///
    /// Why the device runs none: no cube microkernel at `settings`, more shared memory than the
    /// device has, or cubes whose stores do not reach one another within a launch.
    pub fn new(
        hw: &Hardware,
        elements: AttentionElements,
        dims: [usize; 2],
        settings: &HypercubeUnstagedDualContractMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        HypercubeOnlineSoftmaxMergeMicrokernel::runs_on(hw)?;
        let item = elements.work_item(dims);
        let microkernel = HypercubeUnstagedDualContractMicrokernel::best(hw, &item, settings)?;
        // The word a cube learns it came last in, beside its walk's.
        let shared_memory = microkernel.shared_memory(&item) + size_of::<u32>();
        if shared_memory > hw.shared_memory_budget() {
            return Err(Decline::Unserved {
                why: "the cube's walk holds more shared memory than the device has",
            });
        }
        Ok(Self {
            lines: AttentionLines::new(hw, lines, &item),
            seq: [
                microkernel.cube().seq_q(),
                microkernel.cube().region_keys() * steps,
            ],
            microkernel,
            item,
            plane_width: hw.plane_dim()?,
        })
    }
}

impl HypercubeAttentionLaunch {
    /// The box one cube of `partitioning` covers: its queries, and the run of the keys it walks,
    /// as long as the longest cube's, as the routine's partitioning states it.
    fn cube_space(partitioning: &Partitioning) -> Space {
        let step = partitioning.box_of(ComputeScope::Cube);
        let keys = partitioning.space().extent(S);
        let run = keys.div_ceil(step.extent(S)).max(1).div_ceil(CUBES.get()) * step.extent(S);
        Space::new(
            &step
                .extents()
                .map(|(dimension, extent)| (dimension, if dimension == S { run } else { extent }))
                .collect::<Vec<_>>(),
        )
    }

    /// The merge the last arrival runs: a slot for every cube, a box of the cube's queries.
    fn merge(&self) -> HypercubeOnlineSoftmaxMergeMicrokernel {
        let queries =
            NonZeroUsize::new(self.microkernel.cube().seq_q()).expect("a box holds a row");
        self.microkernel.cubes_merge(&self.item, CUBES, queries)
    }
}

impl AttentionLaunch for HypercubeAttentionLaunch {
    fn item(&self) -> &DualContractWorkItem {
        &self.item
    }

    fn seq(&self) -> [usize; 2] {
        self.seq
    }

    /// Twice on the same arrival counters, first on zeros of its own into outputs of its own,
    /// then on the given operands: each box's last arrival must leave its counter at zero, or the
    /// second launch merges early or never.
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
        visibility: BandVisibility,
    ) -> Result<(), Decline> {
        let [queries, keys] = self.seq;
        let item = &self.item;
        let arrivals = TensorHandle::zeros(
            client,
            [queries.div_ceil(self.merge().plane().queries())],
            u32::elem_type_native(),
        );
        let served = self.microkernel.served(item);
        let zeros = |dims: &[usize], element| TensorHandle::zeros(client, dims.to_vec(), element);
        let scratch = AttentionBindings {
            query: zeros(&[1, 1, 1, queries, item.head_dim], served.elements.lhs).binding(),
            key: zeros(&[1, 1, keys, item.head_dim], served.elements.rhs0).binding(),
            value: zeros(&[1, 1, keys, item.val_dim], served.elements.rhs1).binding(),
            out: zeros(&[1, 1, 1, queries, item.val_dim], item.elements.out).binding(),
            logsumexp: logsumexp
                .is_some()
                .then(|| zeros(&[1, 1, 1, queries], item.sum).binding()),
            distance_bias: distance_bias
                .as_ref()
                .map(|table| zeros(table.shape.as_slice(), item.sum).binding()),
            lengths: TensorHandle::new_contiguous(
                [1],
                client.create_from_slice(u32::as_bytes(&[keys as u32])),
                u32::elem_type_native(),
            )
            .into_arg(),
        };
        self.dispatch(client, scratch, scale, visibility, &arrivals)?;
        let given = AttentionBindings {
            query,
            key,
            value,
            out,
            logsumexp,
            distance_bias,
            lengths,
        };
        self.dispatch(client, given, scale, visibility, &arrivals)
    }
}

/// What one launch reads and writes: the operands, the outputs the box's last cube writes, and
/// the attended length.
struct AttentionBindings {
    query: TensorBinding,
    key: TensorBinding,
    value: TensorBinding,
    out: TensorBinding,
    logsumexp: Option<TensorBinding>,
    distance_bias: Option<TensorBinding>,
    lengths: TensorArg,
}

impl HypercubeAttentionLaunch {
    /// The kernel on `bindings`, each query seeing the keys `visibility` says, the boxes counting
    /// in at `arrivals`, the slots holding NaN until a cube stores its partial.
    fn dispatch(
        &self,
        client: &Client,
        bindings: AttentionBindings,
        scale: f32,
        visibility: BandVisibility,
        arrivals: &TensorHandle,
    ) -> Result<(), Decline> {
        let AttentionBindings {
            query,
            key,
            value,
            out,
            logsumexp,
            distance_bias,
            lengths,
        } = bindings;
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
        let tiling = microkernel.cube().tiling();
        let walked = match microkernel.cube().page_steps() {
            Some(steps) => tiling.walk(&[(S, steps.get())]),
            None => tiling,
        };
        let levels = walked
            .cubes(&[Q, G, S])
            .across(S, CUBES.get())
            .interleaved(S)
            .batches(&[B, KV])
            .build();
        let partitioning = Partitioning::new(space.clone(), levels);
        let widths = self
            .lines
            .widths(&microkernel, &Self::cube_space(&partitioning));
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let served = microkernel.served(item);
        let bound = |tensor: TensorBinding, element, width, dimensions: &'static [_]| {
            launcher
                .arg(tensor, element)
                .dimensions(dimensions)
                .vectorize(width)
        };
        let query = bound(query, served.elements.lhs, widths.lhs, &[B, KV, G, Q, D]).build()?;
        let key = bound(key, served.elements.rhs0, widths.rhs0, &[B, KV, S, D]).build()?;
        let value = bound(value, served.elements.rhs1, widths.rhs1, &[B, KV, S, DV]).build()?;
        // A table of distances over the queries, read a cell a score.
        let distance_bias = distance_bias
            .map(|table| bound(table, item.sum, 1, &[B, KV, G, Q, S]).build())
            .transpose()?;
        let merge = self.merge();
        let slots = [1, 1, 1, queries, merge.plane().splits()];
        let poisoned = |dims: Vec<usize>| {
            let cells = dims.iter().product();
            TestInput::builder(client.clone(), dims)
                .dtype(item.sum)
                .custom(vec![f32::NAN; cells])
                .generate_without_host_data()
        };
        let slot_out = poisoned([slots.as_slice(), &[item.val_dim]].concat());
        let slot_max = poisoned(slots.to_vec());
        let slot_sum = poisoned(slots.to_vec());
        // SAFETY: every operand the cubes read is bound through the launcher at the problem's own
        // extents, the keys and values read no further than the attended length; each cube writes
        // its own slots, counts itself in at its box's counter, which arrives holding zero, and the
        // box's last writes the box's queries of the output and the logsumexp at their strides.
        unsafe {
            hypercube_attention_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                // The plane shuffle lines every operand alike.
                widths.lhs,
                query.arg(),
                key.arg(),
                value.arg(),
                out.into_tensor_arg(),
                logsumexp
                    .map(|logsumexp| logsumexp.into_tensor_arg())
                    .into(),
                distance_bias.map(|table| table.arg()).into(),
                slot_out.into_arg(),
                slot_max.into_arg(),
                slot_sum.into_arg(),
                arrivals.clone().into_arg().into_buffer_arg(),
                lengths,
                queries as u32,
                keys as u32,
                scale,
                launcher.partitioning_arg(),
                microkernel,
                merge,
                visibility,
                item.kernel_elements(),
            );
        }
        Ok(())
    }
}

/// Every cube walking its run of the keys into its slot, the box's last arrival merging the slots.
#[cube(launch_unchecked)]
fn hypercube_attention_kernel<EA: Float, E: Float, N: Size>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &mut Tensor<Vector<E, Const<1>>>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeUnstagedDualContractMicrokernel,
    #[comptime] merge: HypercubeOnlineSoftmaxMergeMicrokernel,
    #[comptime] visibility: BandVisibility,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let key = TileStepReader::<E>::from_tile(&key.tile(&partitioning));
    let value = TileStepReader::<E>::from_tile(&value.tile(&partitioning));
    // The cube level's walk: this cube's run of the steps of keys.
    let run = partitioning.walk();
    let first_step = run.region(0);
    let q = query.tile(&partitioning);
    let visible = VisibleSteps::new(
        len,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
        keys,
        &ComptimeOption::new_None(),
        visibility,
    )
    .with_distance_bias(&distance_bias);
    let cubes = merge.plane().splits();
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        cubes,
    );
    if turn.cube_slot >= turn.active_cube_count {
        terminate!();
    }
    let slot_box = microkernel
        .runtime()
        .dual_contract_partial::<EA, E, N, TileStepReader<E>, TileStepReader<E>>(
            run.range(turn.walk_start, turn.step_count),
            turn.cube_slot,
            &q.at(&first_step),
            &key,
            &value,
            &visible,
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            cubes,
            merge.plane().val_dim(),
        );
    merge.runtime().merge::<EA, E, N, Const<1>>(
        &slot_box,
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        arrivals,
        turn.active_cube_count,
    );
}

/// Which task of the staged hypercube a [`HypercubeStagedAttentionLaunch`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HypercubeStagedTask {
    /// [`HypercubeStagedDualContractMicrokernel::attention_partial`]: [`CUBES`] cubes take the box's
    /// steps in turns, each leaving its partial in its slot, and a second launch merges the
    /// slots, as a routine whose cubes do not meet merges them.
    Partial,
    /// [`HypercubeStagedDualContractMicrokernel::attention_shared`]: one cube walks the box in
    /// [`CUBES`] runs that follow each other, a holder each, counting each in at the box's counter,
    /// so its last run merges the slots: what cubes sharing a box run, in one cube, whose stores
    /// reach itself on any device.
    Shared,
    /// [`HypercubeStagedDualContractMicrokernel::attention_last_arrival`]: [`CUBES`] cubes take the
    /// box's steps in interleaved turns, single-cube boxes write directly to `out`, and multi-cube
    /// boxes merge on the last arriving cube and reset their arrival counter to zero.
    LastArrival,
}

/// One staged hypercube attention microkernel ready to launch on one box of queries, `steps` of
/// its cube's stages of keys, the keys shared by [`CUBES`] holders, its operands bound as `lines`
/// says.
#[derive(Debug, Clone)]
pub struct HypercubeStagedAttentionLaunch {
    pub microkernel: HypercubeStagedDualContractMicrokernel,
    pub item: DualContractWorkItem,
    pub seq: [usize; 2],
    task: HypercubeStagedTask,
    lines: AttentionLines,
    storage: StageStorage,
    plane_width: u32,
}

impl HypercubeStagedAttentionLaunch {
    /// The staged hypercube attention microkernel `hw` runs at `settings`, running `task`, with
    /// rows of `head_dim` in the query and key and of `val_dim` in the value, over `steps` stages
    /// of keys.
    ///
    /// # Errors
    ///
    /// Why the device runs none: no cube microkernel at `settings`, or more shared memory than
    /// the device has.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hw: &Hardware,
        elements: AttentionElements,
        dims: [usize; 2],
        settings: &HypercubeStagedDualContractMicrokernelSettings,
        task: HypercubeStagedTask,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        if task == HypercubeStagedTask::LastArrival {
            HypercubeOnlineSoftmaxMergeMicrokernel::runs_on(hw)?;
        }
        let item = elements.work_item(dims);
        let microkernel = HypercubeStagedDualContractMicrokernel::best(hw, &item, settings)?;
        let cube = microkernel.cube();
        let [head_dim, val_dim] = dims;
        let stage = Space::new(&[
            (B, 1),
            (KV, 1),
            (G, 1),
            (Q, cube.seq_q()),
            (S, cube.seq_kv()),
            (D, head_dim),
            (DV, val_dim),
        ]);
        let storage = cube.stage_storage(&stage);
        // The word a holder learns it came last in, beside its walk's.
        let shared_memory = microkernel.shared_memory(hw, &item, &storage) + size_of::<u32>();
        if shared_memory > hw.shared_memory_budget() {
            return Err(Decline::Unserved {
                why: "the cube's walk holds more shared memory than the device has",
            });
        }
        Ok(Self {
            lines: AttentionLines::new(hw, lines, &item),
            seq: [cube.seq_q(), cube.seq_kv() * steps],
            microkernel,
            item,
            task,
            storage,
            plane_width: hw.plane_dim()?,
        })
    }
}

impl AttentionLaunch for HypercubeStagedAttentionLaunch {
    fn item(&self) -> &DualContractWorkItem {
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
        visibility: BandVisibility,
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
        let tiling = microkernel.cube().tiling();
        let levels = match self.task {
            HypercubeStagedTask::Partial | HypercubeStagedTask::LastArrival => tiling
                .cubes(&[Q, G, S])
                .across(S, CUBES.get())
                .interleaved(S)
                .batches(&[B, KV])
                .build(),
            HypercubeStagedTask::Shared => tiling
                .walk_every(&[S])
                .cubes(&[Q, G])
                .cubes(&[B, KV])
                .build(),
        };
        let partitioning = Partitioning::new(space.clone(), levels);
        let cube_space = match self.task {
            HypercubeStagedTask::Partial | HypercubeStagedTask::LastArrival => {
                HypercubeAttentionLaunch::cube_space(&partitioning)
            }
            HypercubeStagedTask::Shared => partitioning.box_of(ComputeScope::Cube),
        };
        let widths = self.lines.widths(&microkernel, &cube_space);
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let served = microkernel.served(item);
        let bound = |tensor: TensorBinding, element, width, dimensions: &'static [_]| {
            launcher
                .arg(tensor, element)
                .dimensions(dimensions)
                .vectorize(width)
        };
        let query = bound(query, served.elements.lhs, widths.lhs, &[B, KV, G, Q, D]).build()?;
        let key = bound(key, served.elements.rhs0, widths.rhs0, &[B, KV, S, D]).build()?;
        let value = bound(value, served.elements.rhs1, widths.rhs1, &[B, KV, S, DV]).build()?;
        // A table of distances over the queries, read a cell a score.
        let distance_bias = distance_bias
            .map(|table| bound(table, item.sum, 1, &[B, KV, G, Q, S]).build())
            .transpose()?;
        let slots = [1, 1, 1, queries, CUBES.get()];
        let poisoned = |dims: Vec<usize>| {
            let cells = dims.iter().product();
            TestInput::builder(client.clone(), dims)
                .dtype(item.sum)
                .custom(vec![f32::NAN; cells])
                .generate_without_host_data()
        };
        let slot_out = poisoned([slots.as_slice(), &[item.val_dim]].concat());
        let slot_max = poisoned(slots.to_vec());
        let slot_sum = poisoned(slots.to_vec());
        match self.task {
            HypercubeStagedTask::Partial => {
                // Read only for the shape of what the planes sum into.
                let shape = bound(
                    out.clone(),
                    item.elements.out,
                    widths.out,
                    &[B, KV, G, Q, DV],
                )
                .build()?;
                // SAFETY: every operand the cubes read is bound through the launcher at the
                // problem's own extents, the keys and values read no further than the attended
                // length; each cube writes its planes' slots and reads the output for its shape.
                unsafe {
                    hypercube_staged_attention_partial_kernel::launch_unchecked(
                        client,
                        launcher.cube_count(),
                        launcher.cube_dim(),
                        query.arg(),
                        key.arg(),
                        value.arg(),
                        shape.arg(),
                        distance_bias.map(|table| table.arg()).into(),
                        slot_out.clone().into_arg(),
                        slot_max.clone().into_arg(),
                        slot_sum.clone().into_arg(),
                        lengths,
                        queries as u32,
                        keys as u32,
                        scale,
                        launcher.partitioning_arg(),
                        microkernel,
                        self.storage.clone(),
                        visibility,
                        served.kernel_elements(),
                    );
                }
                let merge = PlaneOnlineSoftmaxMergeMicrokernel::new(
                    self.plane_width as usize,
                    item.val_dim,
                    CUBES,
                    NonZeroUsize::MIN,
                );
                PlaneMergeLaunch { merge, queries }.launch(
                    client,
                    out.into_tensor_arg(),
                    logsumexp
                        .expect("the merge writes every query's logsumexp")
                        .into_tensor_arg(),
                    slot_out.into_arg(),
                    slot_max.into_arg(),
                    slot_sum.into_arg(),
                    [item.sum, item.elements.out],
                );
            }
            HypercubeStagedTask::Shared => {
                let plane_val_dim = item.val_dim / microkernel.cube().layout().planes_along_values;
                let slot_width = [4usize, 2, 1]
                    .into_iter()
                    .find(|&w| w <= widths.out && plane_val_dim.is_multiple_of(w))
                    .unwrap_or(1);
                let out = bound(out, item.elements.out, slot_width, &[B, KV, G, Q, DV]).build()?;
                // A value a query, written by whoever merges its row.
                let logsumexp = logsumexp
                    .map(|logsumexp| bound(logsumexp, item.sum, 1, &[B, KV, G, Q]).build())
                    .transpose()?;
                let arrivals = TensorHandle::zeros(client, [1], u32::elem_type_native());
                // SAFETY: every operand the cube reads is bound through the launcher at the
                // problem's own extents, the keys and values read no further than the attended
                // length; each holder writes its own slots, counts itself in at the box's counter,
                // which arrives holding zero, and the last writes the box's queries of the output
                // and the logsumexp through their tiles.
                unsafe {
                    hypercube_staged_attention_shared_kernel::launch_unchecked(
                        client,
                        launcher.cube_count(),
                        launcher.cube_dim(),
                        slot_width,
                        query.arg(),
                        key.arg(),
                        value.arg(),
                        out.arg(),
                        logsumexp.map(|logsumexp| logsumexp.arg()).into(),
                        distance_bias.map(|table| table.arg()).into(),
                        slot_out.into_arg(),
                        slot_max.into_arg(),
                        slot_sum.into_arg(),
                        arrivals.into_arg().into_buffer_arg(),
                        lengths,
                        queries as u32,
                        keys as u32,
                        scale,
                        launcher.partitioning_arg(),
                        microkernel,
                        self.storage.clone(),
                        visibility,
                        served.kernel_elements(),
                    );
                }
            }
            HypercubeStagedTask::LastArrival => {
                let plane_val_dim = item.val_dim / microkernel.cube().layout().planes_along_values;
                let slot_width = [4usize, 2, 1]
                    .into_iter()
                    .find(|&w| w <= widths.out && plane_val_dim.is_multiple_of(w))
                    .unwrap_or(1);
                let out = bound(out, item.elements.out, slot_width, &[B, KV, G, Q, DV]).build()?;
                let logsumexp = logsumexp
                    .map(|logsumexp| bound(logsumexp, item.sum, 1, &[B, KV, G, Q]).build())
                    .transpose()?;
                let arrivals = TensorHandle::zeros(client, [1], u32::elem_type_native());
                // SAFETY: every operand the cubes read is bound through the launcher at the
                // problem's own extents, the keys and values read no further than the attended
                // length; inactive cubes terminate, single-cube boxes write directly to `out`, and
                // multi-cube boxes merge on the last arrival and reset the counter to zero.
                unsafe {
                    hypercube_staged_attention_last_arrival_kernel::launch_unchecked(
                        client,
                        launcher.cube_count(),
                        launcher.cube_dim(),
                        slot_width,
                        query.arg(),
                        key.arg(),
                        value.arg(),
                        out.arg(),
                        logsumexp.map(|logsumexp| logsumexp.arg()).into(),
                        distance_bias.map(|table| table.arg()).into(),
                        slot_out.into_arg(),
                        slot_max.into_arg(),
                        slot_sum.into_arg(),
                        arrivals.into_arg().into_buffer_arg(),
                        lengths,
                        queries as u32,
                        keys as u32,
                        scale,
                        launcher.partitioning_arg(),
                        microkernel,
                        self.storage.clone(),
                        visibility,
                        served.kernel_elements(),
                    );
                }
            }
        }
        Ok(())
    }
}

/// Every cube walking its turns of the box's stages with plane fragments, its planes leaving their
/// partials in its slot ([`HypercubeStagedDualContractMicrokernel::attention_partial`]).
#[cube(launch_unchecked)]
fn hypercube_staged_attention_partial_kernel<EA: Float, ES: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &TileTensor<'_>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: BandVisibility,
    #[define(EA, ES)] _elements: [ElemType; 2],
) {
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    // The cube level's walk: this cube's turns of the box's stages.
    let run = partitioning.walk();
    let first_step = run.region(0);
    let visible = VisibleSteps::new(
        len,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
        keys,
        &ComptimeOption::new_None(),
        visibility,
    )
    .with_distance_bias(&distance_bias);
    let q = query.tile(&partitioning);
    let k = key
        .tile(&partitioning)
        .within(S, 0, visible.attended() as usize);
    let v = value
        .tile(&partitioning)
        .within(S, 0, visible.attended() as usize);
    let o = out.tile(&partitioning);
    let bias = visible.step_bias::<EA>(
        &partitioning,
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
    );
    let cubes = comptime!(CUBES.get());
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
        cubes,
    );
    // The query and the output span no key: their box is the first step's.
    let _ = microkernel
        .runtime()
        .dual_contract_partial::<EA, ES, Const<1>>(
            &partitioning,
            &o.at(&first_step),
            &q.at(&first_step),
            &k,
            &v,
            &bias,
            turn,
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            cubes,
            storage,
        );
}

/// The one cube of each box walking it in [`CUBES`] runs that follow each other, each run a holder
/// of the box ([`HypercubeStagedDualContractMicrokernel::attention_shared`]), the last merging them.
#[cube(launch_unchecked)]
fn hypercube_staged_attention_shared_kernel<EA: Float, ES: Float, N: Size>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    logsumexp: ComptimeOption<&mut TileTensor<'static>>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: BandVisibility,
    #[define(EA, ES)] _elements: [ElemType; 2],
) {
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let q = query.tile(&partitioning);
    let key = key.tile(&partitioning);
    let value = value.tile(&partitioning);
    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    let holders = comptime!(CUBES.get());
    for sequence in &partitioning {
        for cube in sequence {
            let visible = VisibleSteps::new(
                len,
                &ComptimeOption::new_None(),
                &cube,
                queries,
                keys,
                &ComptimeOption::new_None(),
                visibility,
            )
            .with_distance_bias(&distance_bias);
            let k = key.within(S, 0, visible.attended() as usize);
            let v = value.within(S, 0, visible.attended() as usize);
            let bias = visible.step_bias::<EA>(
                &partitioning,
                &cube,
                microkernel.cube().seq_q(),
                microkernel.cube().seq_kv(),
            );
            let seen = visible.key_steps(
                &cube,
                microkernel.cube().seq_q(),
                microkernel.cube().seq_kv(),
            );
            let total = cube.walk().total();
            let per = total.div_ceil(holders);
            for holder in 0..holders {
                // A run past the steps the box's rows see walks none of them.
                let taken = seen.slice(holder * per, per);
                microkernel.runtime().dual_contract_shared::<EA, ES, ES, N>(
                    &cube,
                    taken,
                    &o.at(&cube),
                    &lse.clone().map(|lse| lse.at(&cube)),
                    &q.at(&cube),
                    &k.at(&cube),
                    &v.at(&cube),
                    &bias.at(&cube),
                    EA::cast_from(scale),
                    slot_out,
                    slot_max,
                    slot_sum,
                    arrivals,
                    0usize,
                    holder,
                    holders,
                    holders,
                    storage.clone(),
                );
            }
        }
    }
}

/// Every cube walking its interleaved turns of the box's stages with plane fragments, writing
/// directly when one cube is active and merging on the last arrival otherwise
/// ([`HypercubeStagedDualContractMicrokernel::attention_last_arrival`]).
#[cube(launch_unchecked)]
fn hypercube_staged_attention_last_arrival_kernel<EA: Float, ES: Float, N: Size>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    logsumexp: ComptimeOption<&mut TileTensor<'static>>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: BandVisibility,
    #[define(EA, ES)] _elements: [ElemType; 2],
) {
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let run = partitioning.walk();
    let first_step = run.region(0);
    let visible = VisibleSteps::new(
        len,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
        keys,
        &ComptimeOption::new_None(),
        visibility,
    )
    .with_distance_bias(&distance_bias);
    let cubes = comptime!(CUBES.get());
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
        cubes,
    );
    if turn.cube_slot >= turn.active_cube_count {
        terminate!();
    }
    let q = query.tile(&partitioning);
    let k = key
        .tile(&partitioning)
        .within(S, 0, visible.attended() as usize);
    let v = value
        .tile(&partitioning)
        .within(S, 0, visible.attended() as usize);
    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    let bias = visible.step_bias::<EA>(
        &partitioning,
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
    );
    microkernel
        .runtime()
        .dual_contract_last_arrival::<EA, ES, ES, N>(
            &partitioning,
            &o.at(&first_step),
            &lse.map(|lse| lse.at(&first_step)),
            &q.at(&first_step),
            &k,
            &v,
            &bias,
            turn,
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            cubes,
            storage,
        );
}
