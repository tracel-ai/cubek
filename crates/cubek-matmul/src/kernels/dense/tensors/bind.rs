//! Tile-DSL operand and output binding for [`MatmulTensors`].

use super::base::{
    MatmulLastArrivalBinding, MatmulTensors, batch_dimensions, blocks, read, table_batches,
};
use crate::kernels::tensor::{PlainTensor, PlainTensorMatmulExt, StoredRead, StoredTensor};
use crate::kernels::{
    MatmulBinding, MatmulBlueprint, MatmulLanding, MatmulOutput, MatmulRegionBinding,
    MatmulRegionOutput, MatmulSinkOutput, TablePlacement,
};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{Arg, Bound, Decline, Labelled, Unbound};
use cubecl::tile::{Dimension, Geometry, Indexing, Launcher, TileSpec, TileTensorLaunch};
use cubecl::zspace::Tiling;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulMicrokernel, MatmulOperand, MatmulOutputWrite, MatmulStatement,
};
use cubek_std::matmul_dimensions::{K, M, N, S};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable, Grid};
use cubek_std::tensor::ArrivalCounters;

/// What should hold of a packed product a routine prepared
/// ([`MatmulRoutineProblem::check_outer_scales`]).
const OUTER_SCALES_CHECKED: &str =
    "the element packed inputs are decoded in holds the outer scales kept in their values";

/// What should hold when binding an admitted 8-bit float decoded stage over packed 8-bit floats.
const FP8_SCALE_SHIFT_CERTIFIED: &str =
    "an admitted 8-bit float decoded stage carries a certified ue8m0 block-scale exponent";

/// Binds validated [`MatmulTensors`] operands and outputs for tile launches.
///
/// # Assumptions
///
/// - `blueprint` and `grid` were prepared for `tensors.problem()` on `tensors.client()`'s
///   hardware.
pub struct MatmulBinder;

impl MatmulBinder {
    pub fn bind_buffer<Mk: MatmulMicrokernel, SM>(
        tensors: &MatmulTensors,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<MatmulBinding<Bound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        match (tensors.lhs.read(), tensors.rhs.read()) {
            (StoredRead::Float, StoredRead::Float) => bind_buffer_float(
                tensors,
                tensors.lhs.values(),
                tensors.rhs.values(),
                blueprint,
                grid,
            ),
            _ => bind_buffer_packed(tensors, blueprint, grid),
        }
    }

    pub fn bind_sink<Mk: MatmulMicrokernel, SM>(
        tensors: &MatmulTensors<MatmulSinkOutput>,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<MatmulBinding<Unbound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        match (tensors.lhs.read(), tensors.rhs.read()) {
            (StoredRead::Float, StoredRead::Float) => bind_sink_float(
                tensors,
                tensors.lhs.values(),
                tensors.rhs.values(),
                blueprint,
                grid,
            ),
            _ => bind_sink_packed(tensors, blueprint, grid),
        }
    }

    pub fn bind_region<Mk: MatmulMicrokernel, SM>(
        tensors: &MatmulTensors<MatmulRegionOutput>,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<(Launcher, MatmulRegionBinding), Decline> {
        let launcher = packed_launcher(tensors, blueprint, grid)?;
        let blks = blocks(tensors);
        let roles = tensors.out.roles.count();
        let columns = blks.n;
        let half = tensors
            .out
            .half
            .as_ref()
            .map(|half| bind_region_half(&launcher, half, &blks, blueprint.widths.out))
            .transpose()?;
        let mut product_dims = blks.restated_dims(M, N, roles * columns);
        let column_dimensions = blks.dimensions(N).map(|(dimension, _)| dimension);
        let first_column = product_dims
            .iter()
            .position(|&(dimension, _, _)| column_dimensions.contains(&dimension))
            .expect("restated dims should keep the columns' inside");
        product_dims.insert(first_column, (S, roles, columns));
        let geometry: Vec<_> = product_dims
            .iter()
            .map(|&(_, extent, stride)| (extent, stride))
            .collect();
        let product_dimensions: Vec<_> = product_dims
            .iter()
            .map(|&(dimension, _, _)| dimension)
            .collect();
        let product = launcher
            .unbound(&Geometry::new(&geometry))
            .dimensions(&product_dimensions)
            .vectorize(blueprint.widths.out)
            .build_spec()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok((launcher, MatmulRegionBinding { product, half }))
    }

    /// Binds the packed/float inputs of `tensors` under `launcher` for a non-TMA launch.
    ///
    /// # Assumptions
    ///
    /// When `launcher.space()` contains `S` and a packed `rhs` uses paired tile order, its block
    /// scales are stored in tiles and bound as fields (not packed `u32` words), and it has no
    /// per-column outer scales.
    pub fn bind_packed_inputs<Out: MatmulLanding, Mk: MatmulMicrokernel, SM, O>(
        tensors: &MatmulTensors<Out>,
        launcher: Launcher,
        blueprint: &MatmulBlueprint<Mk, SM>,
        out: O,
    ) -> Result<MatmulBinding<O, TileTensorLaunch, TileTensorLaunch>, Decline> {
        bind_packed_inputs(tensors, launcher, blueprint, out)
    }

    /// # Assumptions
    ///
    /// - `workspace.arrivals` holds at least `counters * size_of::<u32>()` bytes for the grid's
    ///   arrival counter count, initialized to `0u32`.
    pub fn bind_last_arrival<Out: MatmulLanding + MatmulOutput, Mk: MatmulMicrokernel, SM>(
        tensors: &MatmulTensors<Out>,
        blueprint: &MatmulBlueprint<Mk, SM>,
        launcher: &Launcher,
    ) -> Result<MatmulLastArrivalBinding, Decline> {
        let Some(workspace) = &tensors.workspace else {
            return Result::broken("a last-arrival launch has a caller-owned workspace attached");
        };
        let partitioning = blueprint.partitioning.as_tile();
        let output: Vec<Dimension> = match read(tensors, |view| view.blocks()) {
            None => vec![M, N],
            Some(blks) => blks
                .restated_dims(M, N, 1)
                .into_iter()
                .map(|(dimension, _, _)| dimension)
                .collect(),
        };
        let dimensions: Vec<Dimension> = blueprint
            .partitioning
            .batch_dimensions()
            .iter()
            .copied()
            .chain(output)
            .collect();
        let sum = tensors.problem().sum();
        let slots_shape = partitioning.arrival_slots(&dimensions);
        let counters = partitioning.arrival_counters();
        let required_partials_bytes = slots_shape
            .iter()
            .fold(1u64, |acc, &extent| acc.saturating_mul(extent as u64))
            .saturating_mul(sum.size() as u64);
        if workspace.partials.size_in_used() < required_partials_bytes {
            return Result::broken("workspace partials hold every output box's partial");
        }
        let word_bytes = size_of::<u32>() as u64;
        if !workspace
            .arrivals
            .offset_start
            .unwrap_or(0)
            .is_multiple_of(word_bytes)
        {
            return Result::broken("workspace arrival counters start on a 4-byte boundary");
        }
        let required_arrivals_bytes = (counters as u64).saturating_mul(word_bytes);
        if workspace.arrivals.size_in_used() < required_arrivals_bytes {
            return Result::broken("workspace arrival counters hold every output box's counter");
        }
        let strides = row_major_contiguous_strides(&slots_shape);
        let slots_binding = TensorBinding {
            handle: workspace.partials.clone().binding(),
            strides,
            shape: slots_shape,
            tiling: Tiling::UNTILED,
        };
        Ok(MatmulLastArrivalBinding {
            slots: launcher
                .arg(slots_binding, sum)
                .dimensions(&dimensions)
                .vectorize(blueprint.widths.out)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)?,
            arrivals: ArrivalCounters::new(workspace.arrivals.clone(), counters),
        })
    }

    pub fn planned_reads<Out>(
        tensors: &MatmulTensors<Out>,
        planned: Option<MatmulBlocks>,
    ) -> [StoredRead; 2] {
        [
            (&tensors.lhs, MatmulOperand::Lhs),
            (&tensors.rhs, MatmulOperand::Rhs),
        ]
        .map(|(operand, input)| {
            match (
                operand.read(),
                planned.and_then(|space| space.packings.get(input)),
            ) {
                (StoredRead::Blocks(_), Some(packing)) => StoredRead::Blocks(packing.operand),
                (read, _) => read,
            }
        })
    }
}

fn bind_region_half(
    launcher: &Launcher,
    half: &PlainTensor,
    blks: &MatmulBlocks,
    width: usize,
) -> Result<TileTensorLaunch, Decline> {
    let (half, half_dimensions) = half.restated(blks, M, N, &[]);
    Ok(launcher
        .arg(half.binding().clone(), half.elem())
        .dimensions(&half_dimensions)
        .vectorize(width)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?
        .arg())
}

fn packed_launcher<Out: MatmulLanding, Mk, SM>(
    tensors: &MatmulTensors<Out>,
    blueprint: &MatmulBlueprint<Mk, SM>,
    grid: &Grid,
) -> Result<Launcher, Decline> {
    grid.launcher(tensors.client(), || {
        (
            blueprint
                .partitioning
                .kernel_compiling(&blocks(tensors).scaled_dimensions()),
            blueprint.partitioning.as_tile().space().clone(),
        )
    })
}

fn bind_buffer_float<Mk: MatmulMicrokernel, SM>(
    tensors: &MatmulTensors,
    lhs: &PlainTensor,
    rhs: &PlainTensor,
    blueprint: &MatmulBlueprint<Mk, SM>,
    grid: &Grid,
) -> Result<MatmulBinding<Bound, TileTensorLaunch, TileTensorLaunch>, Decline> {
    let (launcher, [lhs, rhs]) = bind_operands(tensors, lhs, rhs, blueprint, grid)?;
    let batches = batches_of(tensors, MatmulOperand::Out, batch_dimensions(tensors));
    let out = launcher
        .arg(
            tensors.out.plain().binding().clone(),
            tensors.out.plain().elem(),
        )
        .dimensions(&[M, N])
        .batches(&batches)
        .vectorize(blueprint.widths.out)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    let masks = blueprint
        .microkernel
        .output_write(tensors.problem().layouts.out)
        == MatmulOutputWrite::Masked;
    let out = match masks && !out.spec().is_checked() {
        true => masked_rows(out).or_broken(ADMITTED_PLAN_RUNS)?,
        false => out,
    };
    let out = output_through_table(tensors, out)?;
    if !masks {
        blueprint
            .partitioning
            .check_masked_where_overhanging(out.spec())?;
    }
    Ok(MatmulBinding {
        launcher,
        lhs,
        rhs,
        out,
    })
}

fn masked_rows(out: Bound) -> Result<Bound, Decline> {
    let masked: Vec<_> = (out.spec().dimensions().iter())
        .map(|&dimension| (dimension == M).then_some(Boundary::Zero))
        .collect();
    out.with_boundaries(&masked)
}

fn bind_buffer_packed<Mk: MatmulMicrokernel, SM>(
    tensors: &MatmulTensors,
    blueprint: &MatmulBlueprint<Mk, SM>,
    grid: &Grid,
) -> Result<MatmulBinding<Bound, TileTensorLaunch, TileTensorLaunch>, Decline> {
    let launcher = packed_launcher(tensors, blueprint, grid)?;
    let blks = blocks_of(
        tensors,
        MatmulOperand::Out,
        tensors.out.plain(),
        blocks(tensors),
    );
    let batches = batches_of(tensors, MatmulOperand::Out, table_batches(tensors));
    let (out, out_dimensions) = tensors.out.plain().restated(&blks, M, N, &batches);
    let out = launcher
        .arg(out.binding().clone(), out.elem())
        .dimensions(&out_dimensions)
        .batches(&batches)
        .vectorize(blueprint.widths.out)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    let out = output_through_table(tensors, out)?;
    bind_packed_inputs(tensors, launcher, blueprint, out)
}

fn bind_sink_float<Mk: MatmulMicrokernel, SM>(
    tensors: &MatmulTensors<MatmulSinkOutput>,
    lhs: &PlainTensor,
    rhs: &PlainTensor,
    blueprint: &MatmulBlueprint<Mk, SM>,
    grid: &Grid,
) -> Result<MatmulBinding<Unbound, TileTensorLaunch, TileTensorLaunch>, Decline> {
    let (launcher, [lhs, rhs]) = bind_operands(tensors, lhs, rhs, blueprint, grid)?;
    let out = launcher
        .unbound(&tensors.out.geometry)
        .dimensions(&[M, N])
        .batches(&batch_dimensions(tensors))
        .vectorize(blueprint.widths.out)
        .build_spec()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    blueprint
        .partitioning
        .check_masked_where_overhanging(&out.spec)?;
    Ok(MatmulBinding {
        launcher,
        lhs,
        rhs,
        out,
    })
}

fn bind_sink_packed<Mk: MatmulMicrokernel, SM>(
    tensors: &MatmulTensors<MatmulSinkOutput>,
    blueprint: &MatmulBlueprint<Mk, SM>,
    grid: &Grid,
) -> Result<MatmulBinding<Unbound, TileTensorLaunch, TileTensorLaunch>, Decline> {
    let launcher = packed_launcher(tensors, blueprint, grid)?;
    let dims = blocks(tensors).restated_dims(M, N, tensors.rhs.extent([K, N], N));
    let geometry: Vec<_> = dims
        .iter()
        .map(|&(_, extent, stride)| (extent, stride))
        .collect();
    let dimensions: Vec<_> = dims.iter().map(|&(dimension, _, _)| dimension).collect();
    let out = launcher
        .unbound(&Geometry::new(&geometry))
        .dimensions(&dimensions)
        .vectorize(blueprint.widths.out)
        .build_spec()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    bind_packed_inputs(tensors, launcher, blueprint, out)
}

fn bind_packed_inputs<Out: MatmulLanding, Mk: MatmulMicrokernel, SM, O>(
    tensors: &MatmulTensors<Out>,
    launcher: Launcher,
    blueprint: &MatmulBlueprint<Mk, SM>,
    out: O,
) -> Result<MatmulBinding<O, TileTensorLaunch, TileTensorLaunch>, Decline> {
    let blks = blocks(tensors);
    let problem = tensors.problem();
    let statement = blueprint.microkernel.statement();
    problem
        .check_outer_scales()
        .or_broken(OUTER_SCALES_CHECKED)?;
    let values = |operand: MatmulOperand,
                  tensor: &PlainTensor,
                  [rows, columns]: [Dimension; 2],
                  width: usize| {
        let batches = batches_of(tensors, operand, table_batches(tensors));
        let (tensor, dimensions) =
            restated_input(tensors, operand, tensor, blks, [rows, columns], &batches);
        launcher
            .arg(tensor.binding().clone(), tensor.elem())
            .dimensions(&dimensions)
            .batches(&batches)
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)
            .map(Bound::arg)
    };
    let blocks = |which: MatmulOperand, operand: &StoredTensor, planned, width: usize| {
        let scales = blueprint.block_scales.get(which);
        let outer = problem.outer_scale(which, statement.outer_scale);
        let scale_shift = fp8_scale_shift(operand, statement.decoded_stage)?;
        match placement(tensors, which) {
            // Each row its own page, so the table picks a row where it lies.
            Some(TablePlacement::RowPages { .. }) => operand
                .clone()
                .batched(operand.matrix_extent(M), TablePlacement::page_group())?
                .bind_with_scale_shift(&launcher, planned, width, scales, outer, scale_shift),
            _ => {
                operand.bind_with_scale_shift(&launcher, planned, width, scales, outer, scale_shift)
            }
        }
    };
    let bind = |which: MatmulOperand,
                operand: &StoredTensor,
                read: StoredRead,
                dimensions: [Dimension; 2],
                width: usize| match read {
        StoredRead::Float => values(which, operand.values(), dimensions, width),
        StoredRead::ScalesAlong(_) => operand.bind_scales_along(
            &launcher,
            &blocks_of(tensors, which, operand.values(), blks),
            page_of(tensors, which),
            values(which, operand.values(), dimensions, width)?,
        ),
        StoredRead::Blocks(planned) => blocks(which, operand, planned, width),
    };
    let [lhs_read, rhs_read] = MatmulBinder::planned_reads(tensors, statement.planned_space);
    let lhs = bind(
        MatmulOperand::Lhs,
        &tensors.lhs,
        lhs_read,
        [M, K],
        blueprint.widths.lhs,
    )?;
    let rhs = bind(
        MatmulOperand::Rhs,
        &tensors.rhs,
        rhs_read,
        [K, N],
        blueprint.widths.rhs,
    )?;
    let lhs = read_through_table(tensors, MatmulOperand::Lhs, lhs)?;
    let rhs = read_through_table(tensors, MatmulOperand::Rhs, rhs)?;
    Ok(MatmulBinding {
        launcher,
        lhs,
        rhs,
        out,
    })
}

fn bind_operands<Out: MatmulLanding, Mk: MatmulMicrokernel, SM>(
    tensors: &MatmulTensors<Out>,
    lhs: &PlainTensor,
    rhs: &PlainTensor,
    blueprint: &MatmulBlueprint<Mk, SM>,
    grid: &Grid,
) -> Result<(Launcher, [TileTensorLaunch; 2]), Decline> {
    let partitioning = blueprint.partitioning.as_tile();
    let launcher = grid.launcher(tensors.client(), || {
        (
            blueprint.partitioning.kernel(),
            partitioning.space().clone(),
        )
    })?;
    let (batch_dims, widths) = (batch_dimensions(tensors), blueprint.widths);
    let lhs_batches = batches_of(tensors, MatmulOperand::Lhs, batch_dims.clone());
    let MatmulStatement {
        decoded_stage: decoded,
        orders,
        ..
    } = blueprint.microkernel.statement();
    let source = |tensor: &PlainTensor, dimensions: &'static [Dimension]| {
        float_arg(&launcher, tensor, dimensions, decoded)
    };
    let stack_dimensions = tensors
        .table
        .as_ref()
        .and_then(|table| table.index().dimension())
        .map(|(stacked, _)| [stacked, K, N]);
    let rhs_source = match &stack_dimensions {
        Some(dimensions) => float_arg(&launcher, rhs, dimensions, decoded),
        None => source(rhs, &[K, N]).batches(&batch_dims),
    };
    let lhs = match placement(tensors, MatmulOperand::Lhs) {
        Some(TablePlacement::RowPages { rows }) => {
            pool_of_rows_arg(&launcher, lhs, rows, blueprint)?
        }
        _ => orders
            .lhs
            .applied(source(lhs, &[M, K]).batches(&lhs_batches))
            .vectorize(widths.lhs)
            .build()?
            .arg(),
    };
    let rhs = orders
        .rhs
        .applied(rhs_source)
        .vectorize(widths.rhs)
        .build()?;
    let lhs = read_through_table(tensors, MatmulOperand::Lhs, lhs)?;
    let rhs = read_through_table(tensors, MatmulOperand::Rhs, rhs.arg())?;
    Ok((launcher, [lhs, rhs]))
}

fn pool_of_rows_arg<Mk: MatmulMicrokernel, SM>(
    launcher: &Launcher,
    lhs: &PlainTensor,
    rows: Dimension,
    blueprint: &MatmulBlueprint<Mk, SM>,
) -> Result<TileTensorLaunch, Decline> {
    let dimensions = [TablePlacement::page_group(), rows, K];
    let decoded = blueprint.microkernel.statement().decoded_stage;
    Ok(
        float_arg(launcher, &lhs.pool_of_rows(), &dimensions, decoded)
            .vectorize(blueprint.widths.lhs)
            .build()?
            .arg(),
    )
}

fn float_arg<'a>(
    launcher: &'a Launcher,
    tensor: &PlainTensor,
    dimensions: &'a [Dimension],
    decoded: Option<ElemType>,
) -> Arg<'a, Labelled> {
    match (tensor.elem(), decoded) {
        (ElemType::Float(kind), Some(decoded)) if decoded != tensor.elem() => launcher
            .arg(tensor.binding().clone(), ElemType::UInt(UIntKind::U32))
            .dimensions(dimensions)
            .packed(kind),
        _ => launcher
            .arg(tensor.binding().clone(), tensor.elem())
            .dimensions(dimensions),
    }
}

fn read_through_table<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
    bound: TileTensorLaunch,
) -> Result<TileTensorLaunch, Decline> {
    match table_placing(tensors, operand) {
        Some((table, indexing)) => bound
            .indexed_covering(table, indexing)
            .or_broken(ADMITTED_PLAN_RUNS),
        None => Ok(bound),
    }
}

fn output_through_table<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    out: Bound,
) -> Result<Bound, Decline> {
    match table_placing(tensors, MatmulOperand::Out) {
        Some((table, indexing)) => out.indexed(table, indexing).or_broken(ADMITTED_PLAN_RUNS),
        None => Ok(out),
    }
}

fn table_placing<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
) -> Option<(TileTensorLaunch, Indexing)> {
    let table = tensors.table.as_ref()?;
    let placement = placement(tensors, operand)?;
    let tensor = table.buffer(placement.buffer());
    let launch = TileTensorLaunch::new(
        tensor.binding().clone().into_tensor_arg(),
        tensor.elem(),
        1,
        TileSpec::direct(&placement.keys(table_batches(tensors))),
    );
    Some((launch, placement.indexing()))
}

fn placement<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
) -> Option<TablePlacement> {
    *tensors.problem().placements().get_ref(operand)
}

fn batches_of<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
    batches: Vec<Dimension>,
) -> Vec<Dimension> {
    match placement(tensors, operand) {
        Some(TablePlacement::RowRuns { .. } | TablePlacement::RowPages { .. }) => Vec::new(),
        Some(TablePlacement::SlabPerEntry | TablePlacement::RunsOfK) | None => batches,
    }
}

fn restated_input<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
    tensor: &PlainTensor,
    blks: MatmulBlocks,
    [rows, columns]: [Dimension; 2],
    batches: &[Dimension],
) -> (PlainTensor, Vec<Dimension>) {
    match placement(tensors, operand) {
        Some(TablePlacement::RowPages { .. }) => {
            tensor.restated_pool(&blks, [rows, columns], TablePlacement::page_group())
        }
        _ => tensor.restated(
            &blocks_of(tensors, operand, tensor, blks),
            rows,
            columns,
            batches,
        ),
    }
}

/// The dimension the pages of a pool of one-row pages lie along, none for an operand read
/// otherwise.
fn page_of<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
) -> Option<Dimension> {
    match placement(tensors, operand) {
        Some(TablePlacement::RowPages { .. }) => Some(TablePlacement::page_group()),
        _ => None,
    }
}

/// `blks` over the rows `tensor` stores, where a table places groups of them.
fn blocks_of<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    operand: MatmulOperand,
    tensor: &PlainTensor,
    blks: MatmulBlocks,
) -> MatmulBlocks {
    match placement(tensors, operand) {
        Some(TablePlacement::RowRuns { .. } | TablePlacement::RowPages { .. }) => MatmulBlocks {
            m: tensor.shape()[0],
            ..blks
        },
        _ => blks,
    }
}

/// Returns the power-of-two shift applied to a packed 8-bit float operand when decoded into an
/// 8-bit float stage, returning [`Decline::Broken`] if an admitted stage reaches bind without a
/// certified `ue8m0` block-scale exponent.
fn fp8_scale_shift(
    operand: &StoredTensor,
    decoded_stage: Option<ElemType>,
) -> Result<Option<i8>, Decline> {
    let Some(packing) = decoded_stage
        .zip(operand.packing())
        .filter(|&(decoded, packing)| packing.requires_fp8_scale_shift(decoded))
        .map(|(_, packing)| packing)
    else {
        return Ok(None);
    };
    certified_ue8m0_shift(operand, packing).map_or_else(
        || Breakable::broken(FP8_SCALE_SHIFT_CERTIFIED),
        |shift| Ok(Some(shift)),
    )
}

fn certified_ue8m0_shift(
    operand: &StoredTensor,
    packing: cubek_std::layout::stored::Packing,
) -> Option<i8> {
    packing
        .uses_ue8m0_block_scales()
        .then(|| operand.max_block_scale_exp().map(|exp| -exp))
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::UnitRegistersMatmulRoutine;
    use cubecl::ir::FloatKind;
    use cubecl::quant::scheme::{QuantValue, ScaleDtype};
    use cubecl::std::tensor::TensorHandle;
    use cubek_microkernel::matmul::MatmulRowsKind;
    use cubek_std::Hardware;
    use cubek_std::routine::Routine;
    use cubek_test_utils::client;

    fn zeros(shape: &[usize]) -> StoredTensor {
        StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client(),
            shape.to_vec(),
            ElemType::Float(FloatKind::F32),
        )))
    }

    #[test]
    fn bind_sink_binds_float_sink_operands() {
        let client = client();
        let hw = Hardware::from_client(&client);
        let sink = MatmulTensors::sink(
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            MatmulRowsKind::Tiled,
        )
        .expect("dense float sink tensors");
        let (blueprint, grid) =
            UnitRegistersMatmulRoutine::prepare_first_served(&hw, &sink.problem())
                .expect("unit registers prepares small sink");

        let binding = MatmulBinder::bind_sink(&sink, &blueprint, &grid);

        assert!(binding.is_ok());
    }

    #[test]
    fn bind_last_arrival_declines_without_workspace() {
        let client = client();
        let hw = Hardware::from_client(&client);
        let tensors = MatmulTensors::new(
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            MatmulRowsKind::Tiled,
        )
        .expect("dense float tensors");
        let (blueprint, grid) =
            UnitRegistersMatmulRoutine::prepare_first_served(&hw, &tensors.problem())
                .expect("unit registers prepares small product");
        let binding = MatmulBinder::bind_buffer(&tensors, &blueprint, &grid)
            .expect("buffer operands bind cleanly");

        let err = MatmulBinder::bind_last_arrival(&tensors, &blueprint, &binding.launcher).err();

        assert!(matches!(err, Some(Decline::Broken { .. })));
    }

    fn prepare_last_arrival_for_bind(
        tensors: &MatmulTensors,
    ) -> Option<(
        crate::kernels::HypercubeLastArrivalMatmulRoutineBlueprint,
        crate::kernels::MatmulWorkspaceBytes,
    )> {
        use crate::kernels::{
            HypercubeLastArrivalMatmulRoutine, HypercubeLastArrivalMatmulRoutineSettings,
            MatmulWorkspaceCapacity,
        };
        use cubecl::features::MmaConfig;
        use cubek_std::devices;

        let f16 = ElemType::Float(FloatKind::F16);
        let hw = devices::offering_cmma(
            devices::without_matrix_instructions(devices::strix_halo()),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let problem = tensors
            .problem()
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        let settings = HypercubeLastArrivalMatmulRoutineSettings::DEFAULT;
        let (blueprint, _grid) =
            HypercubeLastArrivalMatmulRoutine::prepare(&hw, &problem, &settings).ok()?;
        let required =
            HypercubeLastArrivalMatmulRoutine::workspace_bytes(&hw, &problem, &settings)?;
        Some((blueprint, required))
    }

    fn client_launcher(client: &cubecl::client::Client) -> Launcher {
        let hw = Hardware::from_client(client);
        let tensors = MatmulTensors::new(
            client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            MatmulRowsKind::Tiled,
        )
        .expect("dense float tensors");
        let (blueprint, grid) =
            UnitRegistersMatmulRoutine::prepare_first_served(&hw, &tensors.problem())
                .expect("unit registers prepares small product");
        grid.launcher(client, || {
            (
                blueprint.partitioning.kernel(),
                blueprint.partitioning.as_tile().space().clone(),
            )
        })
        .expect("grid launcher builds")
    }

    fn zeros_f16(shape: &[usize]) -> StoredTensor {
        StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client(),
            shape.to_vec(),
            ElemType::Float(FloatKind::F16),
        )))
    }

    fn bind_last_arrival_with_arrivals(
        make_arrivals: impl FnOnce(&cubecl::client::Client, u64) -> cubecl::server::Handle,
    ) -> Result<MatmulLastArrivalBinding, Decline> {
        use crate::kernels::MatmulWorkspace;

        let client = client();
        let probe = MatmulTensors::new(
            &client,
            zeros_f16(&[64, 128]),
            zeros_f16(&[128, 64]),
            MatmulRowsKind::Tiled,
        )
        .expect("dense f16 tensors");
        let (blueprint, required) =
            prepare_last_arrival_for_bind(&probe).expect("last-arrival prepares f16 product");
        let tensors = probe.with_workspace(MatmulWorkspace {
            partials: client.empty(required.partials_bytes as usize),
            arrivals: make_arrivals(&client, required.arrivals_bytes),
        });
        let launcher = client_launcher(&client);
        MatmulBinder::bind_last_arrival(&tensors, &blueprint, &launcher)
    }

    #[test]
    fn bind_last_arrival_declines_broken_when_arrivals_too_short() {
        let err = bind_last_arrival_with_arrivals(|client, _| client.empty(0)).err();

        assert!(
            matches!(
                err,
                Some(Decline::Broken {
                    condition: "workspace arrival counters hold every output box's counter",
                    ..
                })
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn bind_last_arrival_declines_broken_when_arrivals_misaligned() {
        let err = bind_last_arrival_with_arrivals(|client, arrivals_bytes| {
            client
                .empty((arrivals_bytes as usize).max(1024))
                .offset_start(2)
        })
        .err();

        assert!(
            matches!(
                err,
                Some(Decline::Broken {
                    condition: "workspace arrival counters start on a 4-byte boundary",
                    ..
                })
            ),
            "got {err:?}"
        );
    }

    fn mxfp8_scheme() -> cubecl::quant::scheme::QuantScheme {
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore};
        QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(0))
    }

    fn fp8_rows_and_mxfp8(max_exp: Option<i8>) -> MatmulTensors {
        use cubecl::quant::scheme::{QuantScheme, QuantStore};
        use cubek_std::devices;
        let client = client();
        let hw = devices::rdna4();
        let (m, n, k) = (128, 128, 512);
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let lhs_values = PlainTensor::zeros(&client, &[m, k], [k, 1], e4m3);
        let lhs_scales = PlainTensor::zeros(&client, &[m, 1], [1, 1], f32_elem);
        let lhs = StoredTensor::of_quantized(
            &client,
            &hw,
            lhs_values.into_binding(),
            QuantScheme::fp8_per_row().with_store(QuantStore::Native),
            lhs_scales,
            None,
            [M, K],
        )
        .expect("fp8 per-row lhs");
        let scheme = mxfp8_scheme();
        let words = PlainTensor::zeros(&client, &[n, k / 4], [k / 4, 1], u32_elem);
        let scales = PlainTensor::zeros(
            &client,
            &[n, k / 32],
            [k / 32, 1],
            ElemType::from_scale_dtype(ScaleDtype::UE8M0),
        );
        let rhs = StoredTensor::new(words, scales, None, scheme, K, None, [(N, n), (K, k)])
            .with_max_block_scale_exp(max_exp);
        MatmulTensors::new(&client, lhs, rhs, MatmulRowsKind::Tiled)
            .expect("fp8 x mxfp8 matmul tensors")
    }

    fn prepare_staged_fp8(
        tensors: &MatmulTensors,
    ) -> (crate::kernels::CubeStagedMatmulRoutineBlueprint, Grid) {
        use crate::kernels::CubeStagedMatmulRoutine;
        use cubek_std::devices;
        let hw = devices::rdna4();
        let (blueprint, mut grid) = CubeStagedMatmulRoutine::packed_settings(&hw)
            .into_iter()
            .find_map(|settings| {
                CubeStagedMatmulRoutine::prepare(&hw, &tensors.problem(), &settings).ok()
            })
            .expect("rdna4 admits a staged fp8 setting for mxfp8");
        assert_eq!(
            blueprint.microkernel.statement().decoded_stage,
            Some(ElemType::Float(FloatKind::E4M3))
        );
        grid.launch.cube_dim = cubecl::CubeDim::new_1d(1);
        grid.shared_memory = 0;
        (blueprint, grid)
    }

    #[test]
    fn fp8_decoded_stage_declines_without_certified_scale_exp() {
        use crate::kernels::{CubeStagedMatmulRoutine, MatmulKey};
        use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernel;
        use cubek_std::devices;

        let hw = devices::rdna4();
        let scheme = mxfp8_scheme();
        let certified = fp8_rows_and_mxfp8(Some(-11));
        let certified_key = MatmulKey::from_tensors(&certified);
        let (blueprint, grid) = prepare_staged_fp8(&certified);
        let lead = CubeStagedMatmulRoutine::packed_settings(&hw)
            .into_iter()
            .next()
            .expect("rdna4 lists packed settings");

        for exp in [
            None,
            Some(127),
            Some(-127),
            StoredTensor::max_block_scale_exp_of(&scheme, &[116, 255]),
        ] {
            let tensors = fp8_rows_and_mxfp8(exp);
            let key = MatmulKey::from_tensors(&tensors);
            assert_ne!(
                key, certified_key,
                "tune key must separate uncertified {exp:?} from certified"
            );
            assert_eq!(
                CubeStagedMatmulRoutine::prepare(&hw, &tensors.problem(), &lead).err(),
                Some(CubeStagedMatmulMicrokernel::UNSHIFTED_FP8_SCALES),
                "prepare must decline uncertified exponent {exp:?}"
            );
            let bind_err = MatmulBinder::bind_buffer(&tensors, &blueprint, &grid).err();
            assert!(
                matches!(bind_err, Some(Decline::Broken { .. })),
                "bind of mismatched uncertified tensor must fail Broken, got {bind_err:?}"
            );
        }
    }

    #[test]
    fn fp8_decoded_stage_accepts_certified_shift_and_shares_one_key() {
        use crate::kernels::MatmulKey;
        use cubecl::ir::{AddressType, settings};
        use cubecl::prelude::{KernelLauncher, KernelSettings, LaunchArg};
        use cubecl::tile::TileTensor;
        use cubek_std::devices;

        let hw = devices::rdna4();
        let low = fp8_rows_and_mxfp8(Some(-11));
        let high = fp8_rows_and_mxfp8(Some(118));
        let key = MatmulKey::from_tensors(&low);
        assert_eq!(key, MatmulKey::from_tensors(&high));
        assert!(key.rhs_scale_shifted && !key.lhs_scale_shifted);
        assert_eq!(
            key.to_problem(&hw).map(|p| p.inputs.rhs.scale_shifted),
            Some(true)
        );

        let (blueprint, grid) = prepare_staged_fp8(&low);
        let low_bound = MatmulBinder::bind_buffer(&low, &blueprint, &grid)
            .expect("certified e_max=-11 binds cleanly");
        let high_bound = MatmulBinder::bind_buffer(&high, &blueprint, &grid)
            .expect("certified e_max=118 binds cleanly");

        let ks = KernelSettings::new(
            settings::Dim3::new_single(),
            settings::ExecutionMode::Checked,
            AddressType::U32,
        );
        let mut l1 = KernelLauncher::new(ks.clone());
        let mut l2 = KernelLauncher::new(ks);
        let low_arg = TileTensor::register(low_bound.rhs, &mut l1);
        let high_arg = TileTensor::register(high_bound.rhs, &mut l2);
        assert_eq!(
            low_arg, high_arg,
            "different matrix shifts must compile to one kernel argument"
        );
    }

    #[test]
    fn fp8_decoded_stage_declines_filler_planes_on_tma_hardware() {
        use crate::kernels::CubeStagedFillerMatmulRoutine;
        use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernel;
        use cubek_std::devices;

        let hw = devices::rtx_pro_6000();
        let settings = CubeStagedFillerMatmulRoutine::packed_settings(&hw);
        assert!(
            !settings.is_empty(),
            "rtx_pro_6000 should list filler-plane packed settings"
        );
        let uncertified = fp8_rows_and_mxfp8(None);
        for setting in &settings {
            assert_eq!(
                CubeStagedFillerMatmulRoutine::prepare(&hw, &uncertified.problem(), setting).err(),
                Some(CubeStagedMatmulMicrokernel::UNSHIFTED_FP8_SCALES)
            );
        }
        let certified = fp8_rows_and_mxfp8(Some(-11));
        for setting in &settings {
            let err = CubeStagedFillerMatmulRoutine::prepare(&hw, &certified.problem(), setting)
                .err()
                .expect("TMA filler planes decline decoded fp8 stages");
            assert!(!err.is_broken(), "expected clean decline, got {err:?}");
        }
    }
}
