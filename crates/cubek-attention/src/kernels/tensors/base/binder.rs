//! How a launch binds the tensors of an attention ([`AttentionBinder`]), and carves its views
//! out of the workspace ([`AttentionWorkspaceView`]).

use super::{AdmittedQueries, AttentionTensors};
use crate::kernels::{
    AttentionBinding, AttentionBlueprint, AttentionCache, AttentionCacheBinding,
    AttentionRoutineProblem, AttentionSlotsShape, AttentionWorkspace, AttentionWorkspaceBytes,
    CacheScales, PreparedQueryRead, QueryLayout, UnitConvertQueryAttentionBlueprint,
    UnitConvertQueryAttentionProblem, UnitConvertQueryAttentionRoutine,
};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::{BufferArg, TensorArg, TensorBinding};
use cubecl::server::Handle;
use cubecl::tile::launch::{Bound, Decline};
use cubecl::tile::layout::PhysicalAxisMap;
use cubecl::tile::{
    Dimension, Indexing, Launcher, Projection, TileSpec, TileTensorLaunch,
    launch::Grid as LaunchGrid,
};
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubecl::zspace::{Shape, Tiling};
use cubek_microkernel::attention::{
    AttentionMicrokernel, AttentionOperand, B, CacheLines, D, DV, G, KV, Q, S,
};
use cubek_std::routine::Grid;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};
use cubek_std::tensor::PlainTensor;

/// What a launch carving its views out of the workspace rests on: its preparation read the
/// workspace's capacity off the same tensors.
const ATTENTION_WORKSPACE_FITS: &str = "the workspace holds the bytes its capacity stated";

/// The views of the workspace one launch reads and writes, carved by [`AttentionBinder`].
#[derive(Clone, Debug)]
pub struct AttentionWorkspaceArgs<K> {
    /// What the launch keeps there: nothing (`()`), its partials ([`AttentionPartialSlots`]), or
    /// its partials and counters ([`AttentionArrivingSlots`]).
    pub kept: K,
    /// The query as the launch reads it.
    pub query: AttentionQueryArg,
}

/// The query a launch reads: where it lies, or converted into the workspace.
#[derive(Clone, Debug)]
pub enum AttentionQueryArg {
    AsStored,
    /// The query at the element its microkernel serves, `[b, kv, g, q, d]` as the query is viewed,
    /// repeated over the dims the query repeats at stride zero.
    Converted(PlainTensor),
}

/// Where the cubes sharing a box of queries leave their partials, in the sum's element.
#[derive(Clone, Debug)]
pub struct AttentionPartialSlots {
    /// Each query's unnormalized output in every slot, `[b, kv, g, q, splits, dv]`.
    pub out: PlainTensor,
    /// Each query's running max in every slot, `[b, kv, g, q, splits]`.
    pub max: PlainTensor,
    /// Each query's running sum of probabilities in every slot, beside the max.
    pub sum: PlainTensor,
}

impl AttentionPartialSlots {
    /// The outputs, the maxes and the sums, as a kernel's launch arguments.
    pub fn to_args(&self) -> [TensorArg; 3] {
        [&self.out, &self.max, &self.sum].map(|slot| slot.binding().clone().into_tensor_arg())
    }
}

/// The partials of the cubes sharing a box, and the `u32` counters they count themselves in at.
#[derive(Clone, Debug)]
pub struct AttentionArrivingSlots {
    pub partials: AttentionPartialSlots,
    /// The counters, `[boxes]`, zeroed when a launch starts and left at zero.
    pub arrivals: PlainTensor,
}

impl AttentionArrivingSlots {
    /// The counters, as a kernel's launch argument.
    pub fn to_arrivals_arg(&self) -> BufferArg {
        self.arrivals
            .binding()
            .clone()
            .into_tensor_arg()
            .into_buffer_arg()
    }
}

/// The plain tensors a merge written by hand reads and writes: the output, `[b, kv, g, q, dv]` at
/// its own strides, each query's logsumexp, `[b, kv, g, q]` at its own, where the attention writes
/// it, and the slots' outputs, maxes and sums.
pub struct AttentionMergeArgs {
    pub out: TensorArg,
    pub logsumexp: Option<TensorArg>,
    pub slots: [TensorArg; 3],
}

/// A launch's views of the caller's workspace, carved from the one shape its routine states: the
/// bytes its preparation checks and the views its bind carves both read that shape.
pub trait AttentionWorkspaceView: Sized {
    /// What the views are counted from.
    type Shape: Copy;

    /// The bytes the views of `shape` take for `problem`, no query converted.
    fn bytes(problem: &AttentionRoutineProblem, shape: Self::Shape) -> AttentionWorkspaceBytes;

    /// The views of `shape` `binder` carves out of the attached workspace, each region where its
    /// offset starts.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the workspace does not hold them: its preparation read the
    /// capacity off the same tensors.
    fn carve(binder: &AttentionBinder, shape: Self::Shape) -> Result<Self, Decline>;
}

/// Nothing kept: a launch whose cube holds its box alone.
impl AttentionWorkspaceView for () {
    type Shape = ();

    fn bytes(_problem: &AttentionRoutineProblem, _shape: ()) -> AttentionWorkspaceBytes {
        AttentionWorkspaceBytes::ZERO
    }

    fn carve(_binder: &AttentionBinder, _shape: ()) -> Result<(), Decline> {
        Ok(())
    }
}

/// The slots a second launch merges.
impl AttentionWorkspaceView for AttentionPartialSlots {
    type Shape = AttentionSlotsShape;

    fn bytes(
        problem: &AttentionRoutineProblem,
        shape: AttentionSlotsShape,
    ) -> AttentionWorkspaceBytes {
        AttentionWorkspaceBytes {
            partials_bytes: shape.partial_starts(problem)[3],
            ..AttentionWorkspaceBytes::ZERO
        }
    }

    fn carve(binder: &AttentionBinder, shape: AttentionSlotsShape) -> Result<Self, Decline> {
        let workspace = binder.workspace_holding(Self::bytes(&binder.tensors.problem, shape))?;
        Ok(binder.partial_slots(workspace, shape))
    }
}

/// The slots and the counters of a launch whose last cube to arrive at a box merges it.
impl AttentionWorkspaceView for AttentionArrivingSlots {
    type Shape = AttentionSlotsShape;

    fn bytes(
        problem: &AttentionRoutineProblem,
        shape: AttentionSlotsShape,
    ) -> AttentionWorkspaceBytes {
        AttentionWorkspaceBytes {
            arrivals_bytes: (shape.arrival_count(problem) * size_of::<u32>()) as u64,
            ..AttentionPartialSlots::bytes(problem, shape)
        }
    }

    fn carve(binder: &AttentionBinder, shape: AttentionSlotsShape) -> Result<Self, Decline> {
        let problem = &binder.tensors.problem;
        let workspace = binder.workspace_holding(Self::bytes(problem, shape))?;
        Ok(Self {
            partials: binder.partial_slots(workspace, shape),
            arrivals: carve(
                &workspace.arrivals,
                0,
                vec![shape.arrival_count(problem)],
                AttentionTensors::COUNTER,
            ),
        })
    }
}

/// Binds the tensors of one attention as a launch reads them, and carves the views a launch keeps
/// in the caller's workspace.
pub struct AttentionBinder<'a> {
    tensors: &'a AttentionTensors,
}

impl<'a> AttentionBinder<'a> {
    /// Binds `tensors`.
    pub fn new(tensors: &'a AttentionTensors) -> Self {
        Self { tensors }
    }

    /// The tensors it binds.
    pub fn tensors(&self) -> &'a AttentionTensors {
        self.tensors
    }

    /// The output, the logsumexp and `slots` bound as plain tensors: what a merge that writes the
    /// output by hand addresses.
    pub fn merge_args(&self, slots: &AttentionPartialSlots) -> AttentionMergeArgs {
        AttentionMergeArgs {
            out: self.tensors.out_view.binding().clone().into_tensor_arg(),
            logsumexp: self
                .tensors
                .logsumexp
                .as_ref()
                .map(|view| view.binding().clone().into_tensor_arg()),
            slots: slots.to_args(),
        }
    }

    /// The operands bound as `blueprint` states them, on `grid`: under its partitioning, at its
    /// widths, the keys in the order its microkernel reads them, and the query, the keys and the
    /// values read at the element its microkernel serves them in
    /// ([`AttentionMicrokernel::served`]), each side of a float cache under its per-tensor scale
    /// ([`CacheScales`]). A packed cache binds no tile: its kernel decodes it as it reads it.
    ///
    /// The query is read as `query` says: where it lies, or converted into the workspace. The
    /// scale each dot product takes before the softmax is read off the keys' head dim, not the
    /// query's, which the QJL fix-up widens.
    ///
    /// # Assumptions
    ///
    /// `blueprint` and `grid` were prepared for [`problem`](AttentionTensors::problem).
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    pub fn bind<M: AttentionMicrokernel, SM>(
        &self,
        blueprint: &AttentionBlueprint<M, SM>,
        grid: &Grid,
        query: &AttentionQueryArg,
    ) -> Result<AttentionBinding, Decline> {
        let partitioning = &blueprint.partitioning;
        let launcher = Launcher::new(
            &self.tensors.client,
            partitioning.kernel().clone(),
            partitioning.as_tile().space(),
            LaunchGrid::Stated {
                cube_count: grid.launch.cube_count.clone(),
                cube_dim: grid.launch.cube_dim,
            },
        )
        .or_broken(ADMITTED_PLAN_RUNS)?;
        let widths = blueprint.widths;
        let problem = &self.tensors.problem;
        let read = blueprint.microkernel.served(&problem.work_item()).elements;
        // Read at another element than the float it is stored in, a side of the cache is bound as
        // its u32 words, which its stage decodes at the read element as it fills: the cache is
        // read once a launch, where it lies. A decoding fill passes the words through the units'
        // registers, so such an operand moves into its stage per unit, whatever the microkernel
        // plans for the others; the stages meet on a barrier where two operands' moves differ.
        // The query is bound so only where each of its values is a word of its own. A query of
        // narrower values is a few megabytes against a cache of gigabytes: it is converted ahead
        // into the workspace ([`PreparedQueryRead`]) and moves into its stage as the microkernel
        // plans.
        // Decoded by its stage instead, Devstral Small 2's 128k prompt over an `e4m3` cache took
        // 24.1 s to its first token on an RTX PRO 6000, against 22.1 s converted ahead, under the
        // same tuned routine.
        let words = |operand: AttentionOperand| match problem.elements.get(operand) {
            stored @ ElemType::Float(kind)
                if read.get(operand) != stored
                    && (operand != AttentionOperand::Query
                        || stored.size() == u32::BITS as usize / 8) =>
            {
                Some(kind)
            }
            _ => None,
        };
        let arg = |tensor: &PlainTensor,
                   dimensions: &'static [Dimension],
                   width: usize,
                   element: ElemType| {
            launcher
                .arg(tensor.binding().clone(), element)
                .dimensions(dimensions)
                .vectorize(width)
        };
        let read_operand =
            |tensor: &PlainTensor,
             dimensions: &'static [Dimension],
             width: usize,
             operand: AttentionOperand| match words(operand) {
                Some(kind) => {
                    arg(tensor, dimensions, width, ElemType::UInt(UIntKind::U32)).packed(kind)
                }
                None => arg(tensor, dimensions, width, read.get(operand)),
            };
        // Where the queries lie end to end, the query and the output each read the run of their
        // sequence: its entry of the cumulative counts, keyed by the batch, places it along `Q`.
        let runs = |bound: TileTensorLaunch| match &self.tensors.queries {
            AdmittedQueries::EndToEnd { ends, .. } => bound
                .indexed(
                    TileTensorLaunch::new(
                        ends.binding().clone().into_tensor_arg(),
                        AttentionTensors::COUNTER,
                        1,
                        TileSpec::direct(&[B]),
                    ),
                    Indexing::Run(Q),
                )
                .or_broken(ADMITTED_PLAN_RUNS),
            AdmittedQueries::Dense => Ok(bound),
        };
        // A side of a float cache bound under the launcher as its microkernel plans its moves.
        let read_side = |tensor: &PlainTensor,
                         dimensions: &'static [Dimension],
                         width: usize,
                         operand: AttentionOperand|
         -> Result<TileTensorLaunch, Decline> {
            Ok(read_operand(tensor, dimensions, width, operand)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)?
                .arg())
        };
        let cache = match &self.tensors.kv.cache {
            AttentionCache::Float {
                key, value, scales, ..
            } => self.bind_float_cache(key, value, scales, blueprint, &read_side)?,
            AttentionCache::Packed(cache) => {
                AttentionCacheBinding::Packed(cache.bind(&launcher, &self.tensors.kv)?)
            }
        };
        let out = runs(
            arg(
                &self.tensors.out_view,
                &[B, KV, G, Q, DV],
                widths.out,
                problem.elements.out,
            )
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?
            .arg(),
        )?;
        // A value a query, written by whoever holds its row.
        let logsumexp = self
            .tensors
            .logsumexp
            .as_ref()
            .map(|view| {
                arg(view, &[B, KV, G, Q], 1, AttentionRoutineProblem::SUM)
                    .build()
                    .or_broken(ADMITTED_PLAN_RUNS)
                    .map(Bound::arg)
            })
            .transpose()?;
        // A cell a read: a mask broadcast over a dim lies there at stride zero.
        let mask = self
            .tensors
            .mask
            .as_ref()
            .map(|mask| {
                arg(mask, &[B, KV, G, Q, S], 1, mask.elem())
                    .build()
                    .or_broken(ADMITTED_PLAN_RUNS)
                    .map(Bound::arg)
            })
            .transpose()?;
        // The query last: one read at another element was converted into the workspace.
        let query = match query {
            AttentionQueryArg::AsStored => &self.tensors.query,
            AttentionQueryArg::Converted(converted) => converted,
        };
        let query = runs(
            read_operand(
                query,
                &[B, KV, G, Q, D],
                widths.query,
                AttentionOperand::Query,
            )
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?
            .arg(),
        )?;
        Ok(AttentionBinding {
            launcher,
            query,
            cache,
            out,
            logsumexp,
            mask,
            lengths: self.tensors.lengths.binding().clone().into_tensor_arg(),
            query_ends: match &self.tensors.queries {
                AdmittedQueries::EndToEnd { ends, .. } => {
                    Some(ends.binding().clone().into_tensor_arg())
                }
                AdmittedQueries::Dense => None,
            },
            query_count: self.query_count() as u32,
            scale: self
                .tensors
                .scoring
                .scale
                .value_for_head_dim(self.tensors.kv.key_dim()),
        })
    }

    /// The query as a launch reading it as `query` says reads it, where it lies or its view in
    /// the workspace, and the conversion into that view, to run once every launch is bound: it
    /// runs nothing where the query is read as stored.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the workspace does not hold the converted query: its preparation
    /// read the capacity off these tensors.
    pub fn query_arg<'q>(
        &'q self,
        query: &'q PreparedQueryRead,
    ) -> Result<(AttentionQueryArg, impl FnOnce() + 'q), Decline> {
        let converted = match query {
            PreparedQueryRead::AsStored => None,
            PreparedQueryRead::Converted(conversion) => Some(self.converted_query(conversion)?),
        };
        let arg = match &converted {
            None => AttentionQueryArg::AsStored,
            Some((view, _)) => AttentionQueryArg::Converted(view.clone()),
        };
        let convert = move || {
            if let Some((_, convert)) = converted {
                convert();
            }
        };
        Ok((arg, convert))
    }
}

impl AttentionBinder<'_> {
    /// The query's view in the workspace `conversion` converts it into, and the conversion's
    /// launch into it, to run once every launch is bound.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the workspace does not hold the converted query, or the device
    /// refuses the conversion's grid.
    fn converted_query(
        &self,
        (conversion, launch): &(
            UnitConvertQueryAttentionProblem,
            (UnitConvertQueryAttentionBlueprint, Grid),
        ),
    ) -> Result<(PlainTensor, impl FnOnce() + '_), Decline> {
        let workspace = self.workspace_holding(conversion.workspace_bytes())?;
        let (client, query) = (&self.tensors.client, &self.tensors.query);
        let view =
            UnitConvertQueryAttentionRoutine::converted_view(&workspace.query, query, conversion);
        let convert =
            UnitConvertQueryAttentionRoutine::bind(client, conversion, launch, query, &view)?;
        Ok((view, convert))
    }

    /// The attached workspace, where it holds `required`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where none is attached, or the attached one is too small.
    fn workspace_holding(
        &self,
        required: AttentionWorkspaceBytes,
    ) -> Result<&AttentionWorkspace, Decline> {
        match &self.tensors.workspace {
            Some(workspace) if workspace.capacity().fits(required) => Ok(workspace),
            _ => Result::broken(ATTENTION_WORKSPACE_FITS),
        }
    }

    /// The outputs, the maxes and the sums of `slots`' partials, carved out of `workspace`.
    fn partial_slots(
        &self,
        workspace: &AttentionWorkspace,
        shape: AttentionSlotsShape,
    ) -> AttentionPartialSlots {
        let problem = &self.tensors.problem;
        let rows = vec![
            problem.batch_count,
            problem.kv_head_count,
            problem.group_count,
            problem.query_count,
            shape.split_count,
        ];
        let [out, max, sum, _] = shape.partial_starts(problem);
        let element = AttentionRoutineProblem::SUM;
        let mut out_shape = rows.clone();
        out_shape.push(problem.value_dim_count);
        AttentionPartialSlots {
            out: carve(&workspace.partials, out, out_shape, element),
            max: carve(&workspace.partials, max, rows.clone(), element),
            sum: carve(&workspace.partials, sum, rows, element),
        }
    }

    /// The queries a sequence has, or, where they lie end to end, all of them.
    fn query_count(&self) -> usize {
        match self.tensors.problem.queries {
            QueryLayout::EndToEnd { total_count } => total_count,
            QueryLayout::Dense { .. } => self.tensors.problem.query_count,
        }
    }

    /// The float `key` and `value` bound as `blueprint` states them, each side read by `read_side`
    /// over the dimensions its buffer steps, or with its keys innermost where its microkernel reads
    /// it so, under its per-tensor scale where it has one, and through the page table where the
    /// cache lies in pages ([`KvSource::to_page_table`](crate::kernels::KvSource::to_page_table)).
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    fn bind_float_cache<M: AttentionMicrokernel, SM>(
        &self,
        key: &PlainTensor,
        value: &PlainTensor,
        scales: &CacheScales,
        blueprint: &AttentionBlueprint<M, SM>,
        read_side: &impl Fn(
            &PlainTensor,
            &'static [Dimension],
            usize,
            AttentionOperand,
        ) -> Result<TileTensorLaunch, Decline>,
    ) -> Result<AttentionCacheBinding, Decline> {
        // A side's scale is one value over the whole side, read at no coordinate: bound over the
        // side's head dim alone, which no page moves, it broadcasts to every value. The keys' is
        // the softmax's to apply; the values' is applied where the microkernel's sum and its
        // decode split it.
        let per_tensor = |scale: &PlainTensor, head: Dimension| {
            TileTensorLaunch::new(
                scale.binding().clone().into_tensor_arg(),
                scale.elem(),
                1,
                TileSpec::new(Projection::new(&[head], &[PhysicalAxisMap::broadcast()])),
            )
        };
        let order = blueprint.microkernel.cache_order();
        // The side's scale is stated before its table, so the table places the values under it.
        let bind = |tensor: &PlainTensor,
                    stored: &'static [Dimension],
                    along_keys: &'static [Dimension],
                    width: usize,
                    operand: AttentionOperand,
                    scale: Option<&PlainTensor>,
                    head: Dimension| {
            let arg = match operand.lines(order) {
                CacheLines::AsStored => read_side(tensor, stored, width, operand)?,
                CacheLines::AlongKeys => {
                    read_side(&tensor.transposed(), along_keys, width, operand)?
                }
            };
            let arg = match scale {
                Some(scale) => arg.scales(per_tensor(scale, head)),
                None => arg,
            };
            match self.tensors.kv.to_page_table() {
                Some(table) => arg
                    .indexed_covering(table, Indexing::Coordinate(B))
                    .or_broken(ADMITTED_PLAN_RUNS),
                None => Ok(arg),
            }
        };
        let widths = &blueprint.widths;
        let key = bind(
            key,
            &[B, KV, S, D],
            &[B, KV, D, S],
            widths.key,
            AttentionOperand::Key,
            scales.key.as_ref(),
            D,
        )?;
        let value = bind(
            value,
            &[B, KV, S, DV],
            &[B, KV, DV, S],
            widths.value,
            AttentionOperand::Value,
            scales.value.as_ref(),
            DV,
        )?;
        Ok(AttentionCacheBinding::Tiles { key, value })
    }
}

/// The contiguous `shape` of `element` starting `start` bytes into `handle`.
///
/// # Assumptions
///
/// `handle` holds the region: its bytes reach `start` plus the region's.
fn carve(handle: &Handle, start: u64, shape: Vec<usize>, element: ElemType) -> PlainTensor {
    let bytes = (shape.iter().product::<usize>() * element.size()) as u64;
    let used = handle.size_in_used();
    let region = handle
        .clone()
        .offset_start(start)
        .offset_end(used - start - bytes);
    let binding = TensorBinding {
        handle: region.binding(),
        strides: row_major_contiguous_strides(&shape),
        shape: Shape::from(shape),
        tiling: Tiling::UNTILED,
    };
    PlainTensor::new(binding, element)
}
