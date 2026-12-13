//! How a launch binds the tensors of an attention, and carves its views out of the workspace
//! ([`AttentionBinder`]).

use super::AttentionTensors;
use crate::kernels::conversion::{convert, converted_view};
use crate::kernels::{
    ATTENTION_WORKSPACE_FITS, AttentionBinding, AttentionBlueprint, AttentionCache,
    AttentionCacheBinding, AttentionPartialSlots, AttentionRoutineProblem, AttentionWorkspaceArgs,
    AttentionWorkspaceBytes, AttentionWorkspaceSlots, PreparedQueryRead, QueryLayout, page_table,
};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::{TensorArg, TensorBinding};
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

/// What a launch reading its query at another element than stored rests on.
const QUERY_CONVERTED: &str =
    "a query read at another element than it is stored in is converted before the launch";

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

    /// The scale each dot product takes before the softmax: a launch argument, no part of the
    /// problem a routine plans.
    pub fn scale(&self) -> f32 {
        self.tensors.scoring.scale.value()
    }

    /// The output, `[b, kv, g, q, dv]` at its own strides, bound as a plain tensor: what a kernel
    /// that writes it by hand addresses.
    pub fn out_arg(&self) -> TensorArg {
        self.tensors.out_view.binding().clone().into_tensor_arg()
    }

    /// Each query's logsumexp, `[b, kv, g, q]` at its own strides, bound as a plain tensor where
    /// the attention writes it: what a kernel that writes it by hand addresses.
    pub fn logsumexp_arg(&self) -> Option<TensorArg> {
        self.tensors
            .logsumexp
            .as_ref()
            .map(|view| view.binding().clone().into_tensor_arg())
    }

    /// The operands bound as `blueprint` states them, on `grid`: under its partitioning, at its
    /// widths, the keys in the order its microkernel reads them, and the query, the keys and the
    /// values read at the element its microkernel serves them in
    /// ([`AttentionMicrokernel::served`]), each side of a float cache under its per-tensor scale
    /// ([`KvSource::scales`]). A packed cache binds no tile: its kernel decodes it as it reads it
    /// ([`AttentionCacheBinding::Packed`]).
    ///
    /// A query read at another element than stored is read from `args`, where the launch
    /// converted it.
    ///
    /// # Assumptions
    ///
    /// `blueprint` and `grid` were prepared for [`problem`](AttentionTensors::problem).
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared, or where the
    /// query is read at another element and `args` hold no converted one.
    pub fn bind<M: AttentionMicrokernel, SM>(
        &self,
        blueprint: &AttentionBlueprint<M, SM>,
        grid: &Grid,
        args: &AttentionWorkspaceArgs,
    ) -> Result<AttentionBinding, Decline> {
        let partitioning = &blueprint.partitioning;
        let launcher = Launcher::new(
            &self.tensors.client,
            partitioning.kernel(),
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
        let runs = |bound: TileTensorLaunch| match &self.tensors.query_runs {
            Some((ends, _)) => bound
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
            None => Ok(bound),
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
            AttentionCache::Float { key, value } => {
                self.bind_float_cache(key, value, blueprint, &read_side)?
            }
            AttentionCache::Packed(cache) => AttentionCacheBinding::Packed(
                cache.bind(&launcher, self.tensors.kv.pages.as_ref())?,
            ),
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
        let query = match (
            PreparedQueryRead::of(problem, read.get(AttentionOperand::Query)),
            &args.query,
        ) {
            (PreparedQueryRead::AsStored, _) => &self.tensors.query,
            (PreparedQueryRead::Converted { .. }, Some(converted)) => converted,
            (PreparedQueryRead::Converted { .. }, None) => return Result::broken(QUERY_CONVERTED),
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
            query_ends: self
                .tensors
                .query_runs
                .as_ref()
                .map(|(ends, _)| ends.binding().clone().into_tensor_arg()),
            query_count: self.query_count() as u32,
        })
    }

    /// The views of the workspace a launch keeping `slots` and reading its query as `query`
    /// says reads and writes: the partials, each region where its offset starts, the counters,
    /// and the converted query, repeated over the dims the query repeats at stride zero.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the workspace does not hold what the launch keeps: its
    /// preparation read the capacity off these tensors.
    pub fn workspace_args(
        &self,
        slots: AttentionWorkspaceSlots,
        query: PreparedQueryRead,
    ) -> Result<AttentionWorkspaceArgs, Decline> {
        let problem = &self.tensors.problem;
        let required = AttentionWorkspaceBytes {
            query_bytes: query.bytes(problem),
            ..slots.bytes(problem)
        };
        if required == AttentionWorkspaceBytes::ZERO {
            return Ok(AttentionWorkspaceArgs::NONE);
        }
        let Some(workspace) = &self.tensors.workspace else {
            return Result::broken(ATTENTION_WORKSPACE_FITS);
        };
        let capacity = workspace.capacity();
        if !capacity.fits(required) {
            return Result::broken(ATTENTION_WORKSPACE_FITS);
        }
        let rows = [
            problem.batch_count,
            problem.kv_head_count,
            problem.group_count,
            problem.query_count,
            slots.split_count,
        ];
        let [out, max, sum, _] = slots.partial_starts(problem);
        let carve = |handle: &Handle, start: u64, shape: Vec<usize>, element: ElemType| {
            let bytes = (shape.iter().product::<usize>() * element.size()) as u64;
            let used = handle.size_in_used();
            let region = handle
                .clone()
                .offset_start(start)
                .offset_end(used - start - bytes);
            let strides = row_major_contiguous_strides(&shape);
            let binding = TensorBinding {
                handle: region.binding(),
                strides,
                shape: Shape::from(shape),
                tiling: Tiling::UNTILED,
            };
            PlainTensor::new(binding, element)
        };
        let sum_element = AttentionRoutineProblem::SUM;
        let partials = (slots.split_count > 0).then(|| AttentionPartialSlots {
            out: carve(
                &workspace.partials,
                out,
                [rows.as_slice(), &[problem.value_dim_count]].concat(),
                sum_element,
            ),
            max: carve(&workspace.partials, max, rows.to_vec(), sum_element),
            sum: carve(&workspace.partials, sum, rows.to_vec(), sum_element),
        });
        let arrivals = (slots.arrival_count > 0).then(|| {
            carve(
                &workspace.arrivals,
                0,
                vec![slots.arrival_count],
                AttentionTensors::COUNTER,
            )
        });
        let query = query
            .served()
            .map(|served| converted_view(&workspace.query, &self.tensors.query, served));
        Ok(AttentionWorkspaceArgs {
            partials,
            arrivals,
            query,
        })
    }

    /// The query converted into `args`' converted query, where the launch reads one.
    pub fn convert_query(&self, args: &AttentionWorkspaceArgs) {
        if let Some(converted) = &args.query {
            convert(&self.tensors.client, &self.tensors.query, converted);
        }
    }
}

impl AttentionBinder<'_> {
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
    /// cache lies in pages ([`page_table`]).
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    fn bind_float_cache<M: AttentionMicrokernel, SM>(
        &self,
        key: &PlainTensor,
        value: &PlainTensor,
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
            match &self.tensors.kv.pages {
                Some(pages) => arg
                    .indexed_covering(page_table(pages), Indexing::Coordinate(B))
                    .or_broken(ADMITTED_PLAN_RUNS),
                None => Ok(arg),
            }
        };
        let (widths, scales) = (&blueprint.widths, &self.tensors.kv.scales);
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
