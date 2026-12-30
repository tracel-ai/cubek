//! How a launch binds the tensors of an attention ([`AttentionBinder`]) and carves its views
//! out of the caller's workspace.

use super::{AdmittedQueries, AttentionTensors};
use crate::kernels::setting_launcher::AttentionSettingLauncher;
use crate::kernels::{
    AttentionBinding, AttentionCache, AttentionCacheBinding, AttentionQueryCastProblem,
    AttentionRace, AttentionRoutineProblem, AttentionSlotsShape, AttentionWorkspace,
    AttentionWorkspaceBytes, CacheScales, QueryLayout,
};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::{TensorArg, TensorBinding};
use cubecl::server::Handle;
use cubecl::tile::launch::{Bound, Decline};
use cubecl::tile::layout::PhysicalAxisMap;
use cubecl::tile::{Dimension, Indexing, Projection, TileSpec, TileTensorLaunch};
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubecl::zspace::{Shape, Tiling};
use cubek_compose::settings::{B, CacheLines, D, DV, DualContractOperand, G, KV, Q, S};
use cubek_compose::{DualContractBindMeta, DualContractOperandBinding, PreparedLaunch};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};
use cubek_std::tensor::PlainTensor;

/// What a launch carving its views out of the workspace rests on: its preparation read the
/// workspace's capacity off the same tensors.
const ATTENTION_WORKSPACE_FITS: &str = "the workspace holds the bytes its capacity stated";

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

/// The plain tensors a merge written by hand reads and writes: the output, `[b, kv, g, q, dv]` at
/// its own strides, each query's logsumexp, `[b, kv, g, q]` at its own, where the attention writes
/// it, and the slots' outputs, maxes and sums.
pub struct AttentionMergeArgs {
    pub out: TensorArg,
    pub logsumexp: Option<TensorArg>,
    pub slots: [TensorArg; 3],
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

    /// The admitted query tensor view.
    pub fn query(&self) -> &'a PlainTensor {
        &self.tensors.query
    }

    /// Carves the partial-attention slots of `shape` out of the attached workspace holding at
    /// least `required`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the workspace does not hold `required`.
    pub fn carve_partial_slots(
        &self,
        required: AttentionWorkspaceBytes,
        shape: AttentionSlotsShape,
    ) -> Result<AttentionPartialSlots, Decline> {
        let workspace = self.workspace_holding(required)?;
        Ok(self.partial_slots(workspace, shape))
    }

    /// Carves `arrival_count` arrival counters out of the attached workspace holding at least
    /// `required`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the workspace does not hold `required`.
    pub fn carve_arrivals(
        &self,
        required: AttentionWorkspaceBytes,
        arrival_count: usize,
    ) -> Result<PlainTensor, Decline> {
        let workspace = self.workspace_holding(required)?;
        Ok(carve(
            &workspace.arrivals,
            0,
            vec![arrival_count],
            AttentionTensors::COUNTER,
        ))
    }

    /// Carves the workspace view holding the query converted for `problem`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the workspace does not hold `problem`'s converted query bytes.
    pub fn carve_converted_query(
        &self,
        problem: &AttentionQueryCastProblem,
    ) -> Result<PlainTensor, Decline> {
        let workspace = self.workspace_holding(problem.workspace_bytes())?;
        Ok(AttentionSettingLauncher::converted_view(
            &workspace.query,
            &self.tensors.query,
            problem,
        ))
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

    /// Binds every operand of this attention for a prepared `cubek-compose` [`PreparedLaunch`]
    /// using its settled [`DualContractBindMeta`].
    ///
    /// # Assumptions
    ///
    /// `prepared` and `meta` were prepared for [`problem`](AttentionTensors::problem).
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what preparation settled.
    pub fn bind_prepared(
        &self,
        prepared: &PreparedLaunch,
        meta: &DualContractBindMeta,
        query: &AttentionQueryArg,
    ) -> Result<AttentionBinding, Decline> {
        let launcher = prepared
            .launcher(&self.tensors.client)
            .or_broken(ADMITTED_PLAN_RUNS)?;
        self.bind_with_launcher(launcher, meta, query)
    }

    /// Binds every operand of `prepared` using a caller-supplied `grid` (used by IR-expansion
    /// tests that prepare against a synthetic target device while building tensor handles on the
    /// test client).
    #[cfg(test)]
    pub fn bind_for_grid(
        &self,
        prepared: &PreparedLaunch,
        grid: &cubek_std::routine::Grid,
        meta: &DualContractBindMeta,
        query: &AttentionQueryArg,
    ) -> Result<AttentionBinding, Decline> {
        let launcher = grid
            .launcher(&self.tensors.client, || {
                (
                    prepared.blueprint().partitioning().clone(),
                    prepared.concrete_space().clone(),
                )
            })
            .or_broken(ADMITTED_PLAN_RUNS)?;
        self.bind_with_launcher(launcher, meta, query)
    }

    fn bind_with_launcher(
        &self,
        launcher: cubecl::tile::Launcher,
        meta: &DualContractBindMeta,
        query: &AttentionQueryArg,
    ) -> Result<AttentionBinding, Decline> {
        let widths = meta.widths;
        let problem = &self.tensors.problem;
        let arg = |tensor: &PlainTensor,
                   dimensions: &'static [Dimension],
                   width: usize,
                   element: ElemType| {
            launcher
                .arg(tensor.binding().clone(), element)
                .dimensions(dimensions)
                .vectorize(width)
        };
        let read_operand = |tensor: &PlainTensor,
                            dimensions: &'static [Dimension],
                            width: usize,
                            operand: DualContractOperand| {
            match meta.bindings.get(operand) {
                DualContractOperandBinding::PackedWords(kind) => {
                    arg(tensor, dimensions, width, ElemType::UInt(UIntKind::U32)).packed(kind)
                }
                DualContractOperandBinding::Plain(elem)
                | DualContractOperandBinding::ConvertedLhs(elem) => {
                    arg(tensor, dimensions, width, elem)
                }
            }
        };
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
        let read_side = |tensor: &PlainTensor,
                         dimensions: &'static [Dimension],
                         width: usize,
                         operand: DualContractOperand|
         -> Result<TileTensorLaunch, Decline> {
            Ok(read_operand(tensor, dimensions, width, operand)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)?
                .arg())
        };
        let cache = match &self.tensors.kv.cache {
            AttentionCache::Float {
                key, value, scales, ..
            } => self.bind_float_cache(key, value, scales, meta, &read_side)?,
            AttentionCache::Packed(cache) => {
                AttentionCacheBinding::Packed(cache.bind(&launcher, &self.tensors.kv)?)
            }
        };
        let out = arg(
            &self.tensors.out_view,
            &[B, KV, G, Q, DV],
            widths.out,
            problem.elements.out,
        )
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
        let out = match &self.tensors.queries {
            AdmittedQueries::EndToEnd { ends, .. } => out
                .indexed(
                    TileTensorLaunch::new(
                        ends.binding().clone().into_tensor_arg(),
                        AttentionTensors::COUNTER,
                        1,
                        TileSpec::direct(&[B]),
                    ),
                    Indexing::Run(Q),
                )
                .or_broken(ADMITTED_PLAN_RUNS)?,
            AdmittedQueries::Dense => out,
        };
        let logsumexp = self
            .tensors
            .logsumexp
            .as_ref()
            .map(|view| {
                runs(
                    arg(view, &[B, KV, G, Q], 1, AttentionRoutineProblem::SUM)
                        .build()
                        .or_broken(ADMITTED_PLAN_RUNS)?
                        .arg(),
                )
            })
            .transpose()?;
        let score_table = |table: &Option<PlainTensor>| {
            table
                .as_ref()
                .map(|table| {
                    arg(table, &[B, KV, G, Q, S], 1, table.elem())
                        .build()
                        .or_broken(ADMITTED_PLAN_RUNS)
                        .map(Bound::arg)
                })
                .transpose()
        };
        let mask = score_table(&self.tensors.mask)?.into();
        let distance_bias = score_table(&self.tensors.distance_bias)?.into();
        let query = match query {
            AttentionQueryArg::AsStored => &self.tensors.query,
            AttentionQueryArg::Converted(converted) => converted,
        };
        let query = runs(
            read_operand(
                query,
                &[B, KV, G, Q, D],
                widths.lhs,
                DualContractOperand::Lhs,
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
            distance_bias,
            lengths: self.tensors.lengths.binding().clone().into_tensor_arg(),
            query_ends: match &self.tensors.queries {
                AdmittedQueries::EndToEnd { ends, .. } => {
                    Some(ends.binding().clone().into_tensor_arg())
                }
                AdmittedQueries::Dense => None,
            },
            lookahead: self
                .tensors
                .lookahead
                .as_ref()
                .map(|counts| counts.binding().clone().into_tensor_arg()),
            query_count: self.query_count() as u32,
            scale: self
                .tensors
                .scoring
                .scale
                .value_for_head_dim(self.tensors.kv.key_dim()),
        })
    }
}

impl AttentionBinder<'_> {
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

    /// Binds float `key` and `value` according to `meta`'s cache order, widths, per-tensor
    /// scales, and optional page table.
    fn bind_float_cache(
        &self,
        key: &PlainTensor,
        value: &PlainTensor,
        scales: &CacheScales,
        meta: &DualContractBindMeta,
        read_side: &impl Fn(
            &PlainTensor,
            &'static [Dimension],
            usize,
            DualContractOperand,
        ) -> Result<TileTensorLaunch, Decline>,
    ) -> Result<AttentionCacheBinding, Decline> {
        // A side's scale is one value over the whole side, read at no coordinate: bound over the
        // side's head dim alone, which no page moves, it broadcasts to every value. The keys' is
        // the softmax's to apply; the values' is applied to the microkernel's sum.
        let per_tensor = |scale: &PlainTensor, head: Dimension| {
            TileTensorLaunch::new(
                scale.binding().clone().into_tensor_arg(),
                scale.elem(),
                1,
                TileSpec::new(Projection::new(&[head], &[PhysicalAxisMap::broadcast()])),
            )
        };
        let order = meta.cache_order;
        let streaming_cache =
            AttentionRace::from_problem(&self.tensors.problem) == AttentionRace::OneQuery;
        let bind = |tensor: &PlainTensor,
                    stored: &'static [Dimension],
                    along_keys: &'static [Dimension],
                    width: usize,
                    operand: DualContractOperand,
                    scale: Option<&PlainTensor>,
                    head: Dimension| {
            let arg = match operand.lines(order) {
                CacheLines::AsStored => read_side(tensor, stored, width, operand)?,
                CacheLines::AlongSteps => {
                    read_side(&tensor.transposed(), along_keys, width, operand)?
                }
            };
            let arg = match scale {
                Some(scale) => arg.scales(per_tensor(scale, head)),
                None => arg,
            };
            let arg = match self.tensors.kv.to_page_table() {
                Some(table) => arg
                    .indexed_covering(table, Indexing::Coordinate(B))
                    .or_broken(ADMITTED_PLAN_RUNS)?,
                None => arg,
            };
            Ok::<_, Decline>(arg.with_streaming(streaming_cache))
        };
        let widths = &meta.widths;
        let key = bind(
            key,
            &[B, KV, S, D],
            &[B, KV, D, S],
            widths.rhs0,
            DualContractOperand::Rhs0,
            scales.key.as_ref(),
            D,
        )?;
        let value = bind(
            value,
            &[B, KV, S, DV],
            &[B, KV, DV, S],
            widths.rhs1,
            DualContractOperand::Rhs1,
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
