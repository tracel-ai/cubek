//! Operand admission, shape/stride validation, and constructors for [`MatmulTensors`].

use super::base::{
    MATMUL_BATCHES_DO_NOT_BROADCAST, MATMUL_COLUMN_FIRST_TILES, MATMUL_CONTRACTIONS_DISAGREE,
    MATMUL_ELEMENT_UNVERIFIED, MATMUL_GROUP_ENDS_NOT_ONE_PER_GROUP, MATMUL_OUTPUT_UNREAD,
    MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED, MATMUL_PACKED_ROWS_BESIDE_FLOAT,
    MATMUL_REGION_OUTPUT_MISSHAPEN, MATMUL_REGION_ROLES_UNLAID, MATMUL_SCALED_BESIDE_FLOAT,
    MATMUL_SCALED_ROWS_UNGROUPED, MATMUL_STACK_NOT_THE_TABLES, MATMUL_TABLE_NOT_U32,
    MATMUL_TILED_ROWS_RANKS_DIFFER, MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED, MatmulTensors,
    StatedProblem,
};
use crate::kernels::dense::problem::TablePlacement;
use crate::kernels::dense::workspace::MatmulReading;
use crate::kernels::tensor::{
    ELEMENT_NOT_ON_DEVICE, PACKED_STACK_UNREAD, PlainTensor, PlainTensorMatmulExt, StoredRead,
    StoredTensor,
};
use crate::kernels::{
    GroupedLhs, MATMUL_GATHERED_LHS_ROWS_NOT_CONTIGUOUS, MATMUL_GROUPED_ROWS_OVER_TILED_LHS,
    MATMUL_SOURCE_ROWS_NOT_ONE_PER_GROUP_ROW, MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH, MatmulIndex,
    MatmulIndexTable, MatmulInputs, MatmulOutputBuffer, MatmulRegionOutput, MatmulRoutineProblem,
    MatmulSinkOutput,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Geometry};
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_std::layout::tile_order::TileOrder;
use cubek_std::layout::{ColumnRoles, contiguous};
use cubek_std::matmul_dimensions::{K, M, N};

/// Admits and validates matmul operand tensors for [`MatmulTensors`] constructors.
///
/// # Assumptions
///
/// - All tensors passed to any method taking `client` live on `client`'s device.
pub struct MatmulAdmitter;

impl MatmulAdmitter {
    pub fn admit_new(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<MatmulTensors, Decline> {
        match (lhs.read(), rhs.read()) {
            (StoredRead::Float, StoredRead::Float) => {
                float(client, lhs.into_values(), rhs.into_values(), rows_kind)
            }
            _ => packed_default(client, lhs, rhs),
        }
    }

    pub fn admit_written_in(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: ElemType,
    ) -> Result<MatmulTensors, Decline> {
        packed(client, lhs, rhs, out)
    }

    pub fn admit_writing_into(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: PlainTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<MatmulTensors, Decline> {
        match (lhs.read(), rhs.read()) {
            (StoredRead::Float, StoredRead::Float) => {
                float_into(client, lhs.into_values(), rhs.into_values(), out, rows_kind)
            }
            _ => packed_into(client, lhs, rhs, out),
        }
    }

    pub fn admit_indexed(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        table: MatmulIndexTable,
        out: PlainTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<MatmulTensors, Decline> {
        if table.entries().elem() != ElemType::UInt(UIntKind::U32) || table.entries().is_tiled() {
            return Err(MATMUL_TABLE_NOT_U32);
        }
        admit_grouped_rows(lhs.values(), &table)?;
        match (lhs.read(), rhs.read()) {
            (StoredRead::Float, StoredRead::Float) => indexed_float(
                client,
                lhs.into_values(),
                rhs.into_values(),
                table,
                out,
                rows_kind,
            ),
            (_, StoredRead::Blocks(_)) => indexed_packed(client, lhs, rhs, table, out),
            (StoredRead::Blocks(_), StoredRead::Float) => Err(MATMUL_PACKED_ROWS_BESIDE_FLOAT),
            (StoredRead::ScalesAlong(_), _) | (_, StoredRead::ScalesAlong(_)) => {
                Err(MATMUL_SCALED_BESIDE_FLOAT)
            }
        }
    }

    pub fn admit_beside_packed(
        client: &Client,
        tensor: PlainTensor,
        dimensions: [Dimension; 2],
        k: usize,
    ) -> Result<PlainTensor, Decline> {
        if !MatmulInputs::PACKED_FLOAT_ELEMENTS.contains(&tensor.elem()) {
            return Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
        }
        if !tensor.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        if !contracts(tensor.shape().as_slice(), dimensions, k) {
            return Err(MATMUL_CONTRACTIONS_DISAGREE);
        }
        Ok(tensor.make_contiguous(client))
    }

    pub fn admit_sink(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<MatmulTensors<MatmulSinkOutput>, Decline> {
        sink_with_elem(client, lhs, rhs, None, rows_kind)
    }

    pub fn admit_sink_written_in(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: ElemType,
        rows_kind: MatmulRowsKind,
    ) -> Result<MatmulTensors<MatmulSinkOutput>, Decline> {
        sink_with_elem(client, lhs, rhs, Some(out), rows_kind)
    }

    pub fn admit_sink_into_rows_kind(
        tensors: MatmulTensors<MatmulSinkOutput>,
        rows_kind: MatmulRowsKind,
    ) -> Result<MatmulTensors<MatmulSinkOutput>, Decline> {
        if tensors.is_read_for(rows_kind) {
            return Ok(tensors);
        }
        let mut rebuilt = Self::admit_sink_written_in(
            &tensors.client,
            tensors.lhs,
            tensors.rhs,
            tensors.out.elem,
            rows_kind,
        )?;
        rebuilt.reading = tensors.reading;
        rebuilt.workspace = tensors.workspace;
        Ok(rebuilt)
    }

    pub fn admit_for_region(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        roles: ColumnRoles,
        half: PlainTensor,
    ) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        let (lhs, rhs, [rows, columns]) = region_inputs(client, lhs, rhs, roles)?;
        if half.is_tiled()
            || !half.is_nonoverlapping()
            || half.shape().as_slice() != [rows, columns]
            || !MatmulInputs::PACKED_OUTPUT_ELEMENTS.contains(&half.elem())
        {
            return Err(MATMUL_REGION_OUTPUT_MISSHAPEN);
        }
        if !half.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        let elem = half.elem();
        Ok(MatmulTensors {
            client: client.clone(),
            lhs,
            rhs,
            out: MatmulRegionOutput {
                half: Some(half),
                shape: [rows, columns],
                elem,
                roles,
            },
            rows_kind: MatmulRowsKind::Whole,
            table: None,
            reading: MatmulReading::AsStored,
            workspace: None,
            stated: StatedProblem::default(),
        })
    }

    /// # Assumptions
    ///
    /// - `elem` is supported on `client`'s device.
    pub fn admit_for_region_unbound(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        roles: ColumnRoles,
        elem: ElemType,
    ) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        let (lhs, rhs, shape) = region_inputs(client, lhs, rhs, roles)?;
        Ok(MatmulTensors {
            client: client.clone(),
            lhs,
            rhs,
            out: MatmulRegionOutput {
                half: None,
                shape,
                elem,
                roles,
            },
            rows_kind: MatmulRowsKind::Whole,
            table: None,
            reading: MatmulReading::AsStored,
            workspace: None,
            stated: StatedProblem::default(),
        })
    }

    /// # Assumptions
    ///
    /// - `rhs` has logical rank `>= 1` when `index` is [`MatmulIndex::Slab`].
    pub fn matrix_of(rhs: &PlainTensor, index: MatmulIndex) -> PlainTensor {
        match index {
            MatmulIndex::Slab { .. } => strip_slab_axis(rhs),
            MatmulIndex::RunOfK => rhs.clone(),
        }
    }

    /// Total rows of `lhs` with leading batch dims merged, preserving exact product even when
    /// `k == 0`.
    pub fn rows_of(lhs: &StoredTensor) -> usize {
        match lhs.read().sums_values() {
            true => merged_rows(lhs.values()),
            false => lhs.extent([M, K], M),
        }
    }
}

fn strip_slab_axis(rhs: &PlainTensor) -> PlainTensor {
    let mut slab = rhs.meta();
    slab.remove(0);
    rhs.viewed(slab)
}

fn merged_rows(tensor: &PlainTensor) -> usize {
    let shape = tensor.shape();
    let rank = shape.rank();
    shape.as_slice()[..rank.saturating_sub(1)].iter().product()
}

fn packed_default(
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
) -> Result<MatmulTensors, Decline> {
    let out = packed_output(&lhs, &rhs);
    packed(client, lhs, rhs, out)
}

fn float_into(
    client: &Client,
    lhs: PlainTensor,
    rhs: PlainTensor,
    out: PlainTensor,
    rows_kind: MatmulRowsKind,
) -> Result<MatmulTensors, Decline> {
    let out_shape = Operands::out_shape(&lhs, &rhs, rows_kind)?;
    // Check `out.is_tiled()` BEFORE restriding lone axes so tiled outputs are never stripped.
    if out.is_tiled()
        || !out.is_nonoverlapping()
        || out.shape().as_slice() != out_shape.as_slice()
        || !MatmulInputs::SUPPORTED_ELEMENTS.contains(&out.elem())
    {
        return Err(MATMUL_OUTPUT_UNREAD);
    }
    if !out.runs_on(client) {
        return Err(ELEMENT_NOT_ON_DEVICE);
    }
    let out = match rows_kind {
        MatmulRowsKind::Whole => Operands::with_lone_axes_restrided(&out),
        MatmulRowsKind::Tiled => out,
    };
    if rows_kind == MatmulRowsKind::Whole && !Operands::merges_into_rows(&out) {
        return Err(MATMUL_OUTPUT_UNREAD);
    }
    let operands = Operands::read(client, lhs, rhs, rows_kind)?;
    let bound = operands.bound_out(&out);
    Ok(MatmulTensors {
        client: client.clone(),
        lhs: StoredTensor::plain(operands.lhs),
        rhs: StoredTensor::plain(operands.rhs),
        out: MatmulOutputBuffer::new(None, bound),
        rows_kind,
        table: None,
        reading: MatmulReading::AsStored,
        workspace: None,
        stated: StatedProblem::default(),
    })
}

fn sink_with_elem(
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
    elem: Option<ElemType>,
    rows_kind: MatmulRowsKind,
) -> Result<MatmulTensors<MatmulSinkOutput>, Decline> {
    match (lhs.read(), rhs.read()) {
        (StoredRead::Float, StoredRead::Float) => sink_float(
            client,
            lhs.into_values(),
            rhs.into_values(),
            elem,
            rows_kind,
        ),
        _ => sink_packed(client, lhs, rhs, elem),
    }
}

fn region_inputs(
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
    roles: ColumnRoles,
) -> Result<(StoredTensor, StoredTensor, [usize; 2]), Decline> {
    let laid = rhs
        .packing()
        .and_then(|packing| packing.operand.tile_order())
        .map(TileOrder::roles);
    if laid != Some(roles) {
        return Err(MATMUL_REGION_ROLES_UNLAID);
    }
    let (lhs, rhs, _k) = stored_inputs(client, lhs, rhs)?;
    let rows = MatmulAdmitter::rows_of(&lhs);
    let columns = roles
        .role_width(rhs.extent([K, N], N))
        .ok_or(MATMUL_REGION_ROLES_UNLAID)?;
    Ok((lhs, rhs, [rows, columns]))
}

fn packed_output(lhs: &StoredTensor, rhs: &StoredTensor) -> ElemType {
    [lhs, rhs]
        .into_iter()
        .find(|input| input.read() == StoredRead::Float)
        .map_or(MatmulRoutineProblem::PACKED, |input| input.values().elem())
}

fn stored_inputs(
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
) -> Result<(StoredTensor, StoredTensor, usize), Decline> {
    let k = rhs.extent([K, N], K);
    let Some(packing) = rhs.packing().or_else(|| lhs.packing()) else {
        return Err(MATMUL_SCALED_BESIDE_FLOAT);
    };
    let block = packing.operand.grouping(K, k);
    Ok((
        stored_beside_packed(client, lhs, [M, K], k, block)?,
        stored_beside_packed(client, rhs, [K, N], k, block)?,
        k,
    ))
}

fn sink_float(
    client: &Client,
    lhs: PlainTensor,
    rhs: PlainTensor,
    elem: Option<ElemType>,
    rows_kind: MatmulRowsKind,
) -> Result<MatmulTensors<MatmulSinkOutput>, Decline> {
    if let Some(out) = elem
        && !MatmulInputs::SUPPORTED_ELEMENTS.contains(&out)
    {
        return Err(MATMUL_OUTPUT_UNREAD);
    }
    Operands::out_shape(&lhs, &rhs, rows_kind)?;
    if lhs.elem() != rhs.elem() || !MatmulInputs::SUPPORTED_ELEMENTS.contains(&lhs.elem()) {
        return Err(MATMUL_ELEMENT_UNVERIFIED);
    }
    if let Some(out) = elem
        && matches!(lhs.elem(), ElemType::Int(_)) != matches!(out, ElemType::Int(_))
    {
        return Err(MATMUL_OUTPUT_UNREAD);
    }
    if let Some(out) = elem
        && !PlainTensor::elem_runs_on(client, out)
    {
        return Err(ELEMENT_NOT_ON_DEVICE);
    }
    let operands = Operands::read(client, lhs, rhs, rows_kind)?;
    let geometry = Geometry::row_major(&operands.sink_shape());
    let elem = elem.unwrap_or_else(|| operands.lhs.elem());
    let out = MatmulSinkOutput { geometry, elem };
    Ok(MatmulTensors {
        client: client.clone(),
        lhs: StoredTensor::plain(operands.lhs),
        rhs: StoredTensor::plain(operands.rhs),
        out,
        rows_kind,
        table: None,
        reading: MatmulReading::AsStored,
        workspace: None,
        stated: StatedProblem::default(),
    })
}

fn sink_packed(
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
    elem: Option<ElemType>,
) -> Result<MatmulTensors<MatmulSinkOutput>, Decline> {
    let elem = elem.unwrap_or_else(|| packed_output(&lhs, &rhs));
    if !MatmulInputs::PACKED_FLOAT_ELEMENTS.contains(&elem) {
        return Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
    }
    if rhs.packing().is_none() && lhs.packing().is_none() {
        return Err(MATMUL_SCALED_BESIDE_FLOAT);
    }
    if !PlainTensor::elem_runs_on(client, elem) {
        return Err(ELEMENT_NOT_ON_DEVICE);
    }
    let (lhs, rhs, _k) = stored_inputs(client, lhs, rhs)?;
    let geometry = Geometry::row_major(&[MatmulAdmitter::rows_of(&lhs), rhs.extent([K, N], N)]);
    let out = MatmulSinkOutput { geometry, elem };
    Ok(MatmulTensors {
        client: client.clone(),
        lhs,
        rhs,
        out,
        rows_kind: MatmulRowsKind::Whole,
        table: None,
        reading: MatmulReading::AsStored,
        workspace: None,
        stated: StatedProblem::default(),
    })
}

fn admit_grouped_rows(lhs: &PlainTensor, table: &MatmulIndexTable) -> Result<(), Decline> {
    let MatmulIndexTable::Slab {
        entries,
        groups: Some(groups),
        ..
    } = table
    else {
        return Ok(());
    };
    if lhs.is_tiled() {
        return Err(MATMUL_GROUPED_ROWS_OVER_TILED_LHS);
    }
    let ends = &groups.ends;
    if ends.is_tiled() || ends.elem() != ElemType::UInt(UIntKind::U32) {
        return Err(MATMUL_TABLE_NOT_U32);
    }
    if ends.shape() != entries.shape() || entries.shape().rank() != 1 {
        return Err(MATMUL_GROUP_ENDS_NOT_ONE_PER_GROUP);
    }
    let Some(source_rows) = &groups.source_rows else {
        return Ok(());
    };
    if source_rows.is_tiled() || source_rows.elem() != ElemType::UInt(UIntKind::U32) {
        return Err(MATMUL_TABLE_NOT_U32);
    }
    let shape = [entries.shape()[0], groups.max_rows.get()];
    if source_rows.shape().as_slice() != shape.as_slice() {
        return Err(MATMUL_SOURCE_ROWS_NOT_ONE_PER_GROUP_ROW);
    }
    match lhs.binding().strides.last() {
        Some(1) => Ok(()),
        _ => Err(MATMUL_GATHERED_LHS_ROWS_NOT_CONTIGUOUS),
    }
}

fn indexed_float(
    client: &Client,
    lhs: PlainTensor,
    rhs: PlainTensor,
    table: MatmulIndexTable,
    out: PlainTensor,
    rows_kind: MatmulRowsKind,
) -> Result<MatmulTensors, Decline> {
    admit_stack(&rhs, table.index())?;
    if lhs.is_tiled_column_first() || rhs.is_tiled_column_first() {
        return Err(MATMUL_COLUMN_FIRST_TILES);
    }
    let matrix_shape = MatmulAdmitter::matrix_of(&rhs, table.index()).shape();
    let out = indexed_output(
        client,
        lhs.shape().as_slice(),
        lhs.elem(),
        matrix_shape[0],
        matrix_shape[1],
        &table,
        out,
    )?;
    let (lhs, rhs) = MatmulInputs::new(client, lhs, rhs)?
        .addressable(client)
        .into_parts();
    Ok(MatmulTensors {
        client: client.clone(),
        lhs: StoredTensor::plain(lhs),
        rhs: StoredTensor::plain(rhs),
        out,
        rows_kind,
        table: Some(table),
        reading: MatmulReading::AsStored,
        workspace: None,
        stated: StatedProblem::default(),
    })
}

fn indexed_packed(
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
    table: MatmulIndexTable,
    out: PlainTensor,
) -> Result<MatmulTensors, Decline> {
    let k = stacked_k(&rhs, &table)?;
    let block = rhs
        .packing()
        .and_then(|packing| packing.operand.grouping(K, k));
    let lhs = stored_beside_packed(client, lhs, [M, K], k, block)?;
    admit_table_rows(&lhs, &table)?;
    let elem = indexed_element(&lhs, &out)?;
    let shape = match lhs.read().sums_values() {
        true => lhs.values().shape().to_vec(),
        false => vec![lhs.matrix_extent(M), lhs.matrix_extent(K)],
    };
    let out = indexed_output(client, &shape, elem, k, rhs.matrix_extent(N), &table, out)?;
    Ok(MatmulTensors {
        client: client.clone(),
        lhs,
        rhs,
        out,
        rows_kind: MatmulRowsKind::Whole,
        table: Some(table),
        reading: MatmulReading::AsStored,
        workspace: None,
        stated: StatedProblem::default(),
    })
}

fn stacked_k(rhs: &StoredTensor, table: &MatmulIndexTable) -> Result<usize, Decline> {
    let MatmulIndex::Slab { slabs, .. } = table.index() else {
        return Err(PACKED_STACK_UNREAD);
    };
    if rhs.slabs() != Some(slabs) {
        return Err(MATMUL_STACK_NOT_THE_TABLES);
    }
    Ok(rhs.matrix_extent(K))
}

/// Declines rows `table` cannot place where they lie.
fn admit_table_rows(lhs: &StoredTensor, table: &MatmulIndexTable) -> Result<(), Decline> {
    match (lhs.read(), table.index().grouped_lhs()) {
        (StoredRead::ScalesAlong(_), None) => Err(MATMUL_SCALED_ROWS_UNGROUPED),
        // A row group is placed along rows, which tiles do not lay alone.
        (StoredRead::Blocks(operand), Some(_)) if operand.tile_order().is_some() => {
            Err(MATMUL_GROUPED_ROWS_OVER_TILED_LHS)
        }
        // Gathered rows are read as a pool, a row a page.
        (StoredRead::Blocks(_), Some(GroupedLhs::Gathered)) => lhs
            .clone()
            .batched(lhs.matrix_extent(M), TablePlacement::page_group())
            .map(drop),
        _ => Ok(()),
    }
}

/// The element a product of `lhs` through a table is written in: a float lhs's own, and the one
/// `out` states for an lhs that names none.
fn indexed_element(lhs: &StoredTensor, out: &PlainTensor) -> Result<ElemType, Decline> {
    match lhs.read() {
        StoredRead::Float => Ok(lhs.values().elem()),
        _ if MatmulInputs::PACKED_FLOAT_ELEMENTS.contains(&out.elem()) => Ok(out.elem()),
        _ => Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED),
    }
}

fn indexed_output(
    client: &Client,
    shape: &[usize],
    elem: ElemType,
    k: usize,
    n: usize,
    table: &MatmulIndexTable,
    out: PlainTensor,
) -> Result<MatmulOutputBuffer, Decline> {
    let rank = shape.len();
    if rank < 2 || shape[rank - 1] != k {
        return Err(MATMUL_CONTRACTIONS_DISAGREE);
    }
    let out_shape = match table.index().grouped_lhs() {
        Some(GroupedLhs::Gathered) => gathered_output_shape(shape, &out, n)?,
        Some(GroupedLhs::Runs) => flat_output_shape(shape, n)?,
        None => broadcast_indexed_shape(shape, table, n)?,
    };
    if out.is_tiled()
        || !out.is_nonoverlapping()
        || out.shape().as_slice() != out_shape.as_slice()
        || out.elem() != elem
    {
        return Err(MATMUL_OUTPUT_UNREAD);
    }
    if !out.runs_on(client) {
        return Err(ELEMENT_NOT_ON_DEVICE);
    }
    Ok(MatmulOutputBuffer::new(None, out))
}

fn broadcast_indexed_shape(
    shape: &[usize],
    table: &MatmulIndexTable,
    n: usize,
) -> Result<Vec<usize>, Decline> {
    let rank = shape.len();
    let table_batches = table.entries().shape();
    let lhs_batches = &shape[..rank - 2];
    if lhs_batches.len() > table_batches.len() {
        return Err(MATMUL_BATCHES_DO_NOT_BROADCAST);
    }
    // Right-aligned check: each lhs batch dim must equal the corresponding table batch
    // dim or be 1 (broadcast to the table's batch grid).
    let pad = table_batches.len() - lhs_batches.len();
    for (&l, &t) in lhs_batches.iter().zip(&table_batches.as_slice()[pad..]) {
        if l != t && l != 1 {
            return Err(MATMUL_BATCHES_DO_NOT_BROADCAST);
        }
    }
    Ok([table_batches.as_slice(), &[shape[rank - 2], n]].concat())
}

fn flat_output_shape(shape: &[usize], n: usize) -> Result<Vec<usize>, Decline> {
    match shape {
        [rows, _] => Ok(vec![*rows, n]),
        _ => Err(MATMUL_CONTRACTIONS_DISAGREE),
    }
}

fn gathered_output_shape(
    shape: &[usize],
    out: &PlainTensor,
    n: usize,
) -> Result<Vec<usize>, Decline> {
    match (shape, out.shape().as_slice()) {
        ([_, _], [rows, _]) => Ok(vec![*rows, n]),
        ([_, _], _) => Err(MATMUL_OUTPUT_UNREAD),
        _ => Err(MATMUL_CONTRACTIONS_DISAGREE),
    }
}

fn admit_stack(rhs: &PlainTensor, index: MatmulIndex) -> Result<(), Decline> {
    match (index, rhs.shape().as_slice()) {
        (MatmulIndex::Slab { slabs, .. }, [stacked, _, _])
            if *stacked == slabs && rhs.binding().tiling.fragments(3)[0] == 1 =>
        {
            Ok(())
        }
        (MatmulIndex::RunOfK, [_, _]) => Ok(()),
        _ => Err(MATMUL_STACK_NOT_THE_TABLES),
    }
}

fn stored_beside_packed(
    client: &Client,
    operand: StoredTensor,
    dimensions: [Dimension; 2],
    k: usize,
    block: Option<usize>,
) -> Result<StoredTensor, Decline> {
    match operand.read() {
        StoredRead::Float => {
            MatmulAdmitter::admit_beside_packed(client, operand.into_values(), dimensions, k)
                .map(StoredTensor::plain)
        }
        StoredRead::ScalesAlong(_) => scaled_beside_packed(client, operand, dimensions, k, block),
        StoredRead::Blocks(_) => Ok(operand),
    }
}

fn scaled_beside_packed(
    client: &Client,
    tensor: StoredTensor,
    dimensions: [Dimension; 2],
    k: usize,
    block: Option<usize>,
) -> Result<StoredTensor, Decline> {
    if !contracts(tensor.values().shape().as_slice(), dimensions, k) {
        return Err(MATMUL_CONTRACTIONS_DISAGREE);
    }
    let values = tensor.values().clone().readable_in_blocks(client, block);
    Ok(tensor.with_values(values))
}

fn contracts(shape: &[usize], dimensions: [Dimension; 2], k: usize) -> bool {
    let contracted = dimensions
        .iter()
        .position(|&dimension| dimension == K)
        .expect("dimensions holds K");
    shape.len() >= 2 && shape[shape.len() - 2 + contracted] == k
}

fn float(
    client: &Client,
    lhs: PlainTensor,
    rhs: PlainTensor,
    rows_kind: MatmulRowsKind,
) -> Result<MatmulTensors, Decline> {
    let operands = Operands::read(client, lhs, rhs, rows_kind)?;
    let (tensor, out) = PlainTensor::empty(
        client,
        operands.out_shape.clone().into(),
        operands.lhs.elem(),
    );
    let bound = operands.bound_out(&out);
    Ok(MatmulTensors {
        client: client.clone(),
        lhs: StoredTensor::plain(operands.lhs),
        rhs: StoredTensor::plain(operands.rhs),
        out: MatmulOutputBuffer::new(Some(tensor), bound),
        rows_kind,
        table: None,
        reading: MatmulReading::AsStored,
        workspace: None,
        stated: StatedProblem::default(),
    })
}

fn packed(
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
    out: ElemType,
) -> Result<MatmulTensors, Decline> {
    if !MatmulInputs::PACKED_OUTPUT_ELEMENTS.contains(&out) {
        return Err(MATMUL_OUTPUT_UNREAD);
    }
    let (lhs, rhs, shape) = beside_packed_inputs(client, lhs, rhs)?;
    let (tensor, bound) = PlainTensor::empty(client, shape.into(), out);
    if !bound.runs_on(client) {
        return Err(ELEMENT_NOT_ON_DEVICE);
    }
    Ok(MatmulTensors {
        client: client.clone(),
        lhs,
        rhs,
        out: MatmulOutputBuffer::new(Some(tensor), bound),
        rows_kind: MatmulRowsKind::Whole,
        table: None,
        reading: MatmulReading::AsStored,
        workspace: None,
        stated: StatedProblem::default(),
    })
}

fn packed_into(
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
    out: PlainTensor,
) -> Result<MatmulTensors, Decline> {
    // Check tiled and non-overlapping before restriding lone axes or copying inputs.
    if out.is_tiled()
        || !out.is_nonoverlapping()
        || !MatmulInputs::PACKED_OUTPUT_ELEMENTS.contains(&out.elem())
    {
        return Err(MATMUL_OUTPUT_UNREAD);
    }
    if !out.runs_on(client) {
        return Err(ELEMENT_NOT_ON_DEVICE);
    }
    let (lhs, rhs, shape) = beside_packed_inputs(client, lhs, rhs)?;
    let out = Operands::with_lone_axes_restrided(&out);
    if out.shape().as_slice() != shape.as_slice() || !Operands::merges_into_rows(&out) {
        return Err(MATMUL_OUTPUT_UNREAD);
    }
    Ok(MatmulTensors {
        client: client.clone(),
        lhs,
        rhs,
        out: MatmulOutputBuffer::new(None, out),
        rows_kind: MatmulRowsKind::Whole,
        table: None,
        reading: MatmulReading::AsStored,
        workspace: None,
        stated: StatedProblem::default(),
    })
}

fn beside_packed_inputs(
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
) -> Result<(StoredTensor, StoredTensor, Vec<usize>), Decline> {
    let (lhs, rhs, k) = stored_inputs(client, lhs, rhs)?;
    let mut shape = match lhs.read().sums_values() {
        true => lhs.values().shape().to_vec(),
        false => vec![lhs.extent([M, K], M), k],
    };
    *shape.last_mut().expect("the lhs has a rank") = rhs.extent([K, N], N);
    Ok((lhs, rhs, shape))
}

/// The operands as a launch holding rows one way binds them, and the output it allocates.
struct Operands {
    pub lhs: PlainTensor,
    pub rhs: PlainTensor,
    pub out_shape: Vec<usize>,
    pub rows_kind: MatmulRowsKind,
}

impl Operands {
    fn read(
        client: &Client,
        lhs: PlainTensor,
        rhs: PlainTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        match rows_kind {
            MatmulRowsKind::Tiled => Self::tiled(client, lhs, rhs),
            MatmulRowsKind::Whole => Self::whole(client, lhs, rhs),
        }
    }

    fn tiled(client: &Client, lhs: PlainTensor, rhs: PlainTensor) -> Result<Self, Decline> {
        let out_shape = Self::product_shape(&lhs, &rhs)?;
        if lhs.is_tiled_column_first() || rhs.is_tiled_column_first() {
            return Err(MATMUL_COLUMN_FIRST_TILES);
        }
        let (lhs, rhs) = MatmulInputs::new(client, lhs, rhs)?
            .addressable(client)
            .into_parts();
        Ok(Self {
            lhs,
            rhs,
            out_shape,
            rows_kind: MatmulRowsKind::Tiled,
        })
    }

    fn whole(client: &Client, lhs: PlainTensor, rhs: PlainTensor) -> Result<Self, Decline> {
        let (lhs, rhs) = MatmulInputs::new(client, lhs, rhs)?.into_parts();
        let (weight, out_shape) = Self::whole_weight(&lhs, &rhs)?;
        let lhs = Self::with_mergeable_rows(client, lhs);
        let k = weight.shape()[0];
        let lhs_shape = lhs.shape();
        let m: usize = lhs_shape.as_slice()[..lhs_shape.rank().saturating_sub(1)]
            .iter()
            .product();
        Ok(Self {
            lhs: lhs.as_rows(m, k),
            rhs: weight,
            out_shape,
            rows_kind: MatmulRowsKind::Whole,
        })
    }

    fn whole_weight(
        lhs: &PlainTensor,
        rhs: &PlainTensor,
    ) -> Result<(PlainTensor, Vec<usize>), Decline> {
        let rhs_shape = rhs.shape();
        if rhs_shape.as_slice()[..rhs_shape.rank().saturating_sub(2)]
            .iter()
            .any(|&dim| dim > 1)
        {
            return Err(MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH);
        }
        let weight =
            Self::one_weight_matrix(rhs).ok_or(MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED)?;
        let weight_shape = weight.shape();
        let [weight_k, n] = [weight_shape[0], weight_shape[1]];
        let mut out_shape = lhs.shape().to_vec();
        match out_shape.last_mut() {
            Some(k) if *k == weight_k => *k = n,
            _ => return Err(MATMUL_CONTRACTIONS_DISAGREE),
        }
        Ok((weight, out_shape))
    }

    fn out_shape(
        lhs: &PlainTensor,
        rhs: &PlainTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Vec<usize>, Decline> {
        match rows_kind {
            MatmulRowsKind::Tiled => Self::product_shape(lhs, rhs),
            MatmulRowsKind::Whole => Self::whole_weight(lhs, rhs).map(|(_, shape)| shape),
        }
    }

    fn out_rows(&self) -> Option<[usize; 2]> {
        match self.rows_kind {
            MatmulRowsKind::Whole => Some([self.lhs.shape()[0], self.rhs.shape()[1]]),
            MatmulRowsKind::Tiled => None,
        }
    }

    fn bound_out(&self, out: &PlainTensor) -> PlainTensor {
        match self.out_rows() {
            Some([rows, line]) => out.as_rows(rows, line),
            None => out.clone(),
        }
    }

    fn sink_shape(&self) -> Vec<usize> {
        match self.out_rows() {
            Some(rows) => rows.to_vec(),
            None => self.out_shape.clone(),
        }
    }

    fn one_weight_matrix(rhs: &PlainTensor) -> Option<PlainTensor> {
        rhs.as_one_matrix()
            .filter(|matrix| contiguous(&matrix.meta(), [K, N]).is_some())
    }

    fn with_mergeable_rows(client: &Client, lhs: PlainTensor) -> PlainTensor {
        match Self::merges_into_rows(&lhs) {
            true => lhs,
            false => lhs.make_contiguous(client),
        }
    }

    fn with_lone_axes_restrided(tensor: &PlainTensor) -> PlainTensor {
        if tensor.is_tiled() {
            return tensor.clone();
        }
        let shape = tensor.binding().shape.to_vec();
        let mut strides = tensor.binding().strides.to_vec();
        for dim in (0..shape.len().saturating_sub(2)).rev() {
            if shape[dim] == 1 {
                strides[dim] = shape[dim + 1] * strides[dim + 1];
            }
        }
        tensor.viewed(Metadata::new(shape, strides))
    }

    fn merges_into_rows(tensor: &PlainTensor) -> bool {
        if tensor.is_tiled() || !tensor.is_nonoverlapping() {
            return false;
        }
        let (shape, strides) = (tensor.shape(), &tensor.binding().strides);
        let rank = shape.rank();
        rank >= 1
            && (shape[rank - 1] <= 1 || strides[rank - 1] == 1)
            && (0..rank.saturating_sub(2))
                .all(|dim| strides[dim] == shape[dim + 1] * strides[dim + 1])
    }

    fn product_shape(lhs: &PlainTensor, rhs: &PlainTensor) -> Result<Vec<usize>, Decline> {
        let (lhs_shape, rhs_shape) = (lhs.shape(), rhs.shape());
        let rank = lhs_shape.num_dims();
        if rank != rhs_shape.num_dims() {
            return Err(MATMUL_TILED_ROWS_RANKS_DIFFER);
        }
        if rank < 2 || lhs_shape[rank - 1] != rhs_shape[rank - 2] {
            return Err(MATMUL_CONTRACTIONS_DISAGREE);
        }
        let broadcast = |dim: usize| match (lhs_shape[dim], rhs_shape[dim]) {
            (l, r) if l == r => Some(l),
            (1, r) => Some(r),
            (l, 1) => Some(l),
            _ => None,
        };
        let batches: Option<Vec<usize>> = (0..rank - 2).map(broadcast).collect();
        let batches = batches.ok_or(MATMUL_BATCHES_DO_NOT_BROADCAST)?;
        Ok(batches
            .into_iter()
            .chain([lhs_shape[rank - 2], rhs_shape[rank - 1]])
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{FloatKind, IntKind, UIntKind};
    use cubecl::std::tensor::TensorHandle;
    use cubek_std::layout::tile_order::nvfp4_row_scheme;
    use cubek_test_utils::client;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F64: ElemType = ElemType::Float(FloatKind::F64);
    const I32: ElemType = ElemType::Int(IntKind::I32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    fn zeros(client: &Client, shape: &[usize], elem: ElemType) -> PlainTensor {
        PlainTensor::from_handle(TensorHandle::zeros(client, shape.to_vec(), elem))
    }

    fn nvfp4_operand(client: &Client, across: Dimension, rows: usize, k: usize) -> StoredTensor {
        let scheme = nvfp4_row_scheme();
        let words = zeros(client, &[rows, k / scheme.num_quants()], U32);
        let block_scales = zeros(client, &[rows, k / 16 / 4], U32);
        StoredTensor::new(
            words,
            block_scales,
            Some(zeros(client, &[1, 1], U32)),
            scheme,
            K,
            None,
            [(across, rows), (K, k)],
        )
    }

    fn supported_float_override(client: &Client) -> Option<ElemType> {
        [F16, BF16]
            .into_iter()
            .find(|&elem| PlainTensor::elem_runs_on(client, elem))
    }

    #[test]
    fn packed_product_declines_f64_output() {
        let client = client();
        let declined = MatmulAdmitter::admit_written_in(
            &client,
            nvfp4_operand(&client, M, 4, 64),
            nvfp4_operand(&client, N, 16, 64),
            F64,
        )
        .err();

        assert_eq!(declined, Some(MATMUL_OUTPUT_UNREAD));
    }

    #[test]
    fn sink_written_in_sets_explicit_output_element_for_float() {
        let client = client();
        let Some(out_elem) = supported_float_override(&client) else {
            return;
        };
        let sink = MatmulAdmitter::admit_sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            out_elem,
            MatmulRowsKind::Tiled,
        )
        .expect("supported float output element is admitted");

        assert_eq!(sink.out().elem, out_elem);
        assert_eq!(sink.problem().elements.out, out_elem);
    }

    #[test]
    fn sink_written_in_sets_explicit_output_element_for_packed() {
        let client = client();
        let Some(out_elem) = supported_float_override(&client) else {
            return;
        };
        let sink = MatmulAdmitter::admit_sink_written_in(
            &client,
            nvfp4_operand(&client, M, 4, 64),
            nvfp4_operand(&client, N, 16, 64),
            out_elem,
            MatmulRowsKind::Whole,
        )
        .expect("supported float output element is admitted for packed inputs");

        assert_eq!(sink.out().elem, out_elem);
        assert_eq!(sink.problem().elements.out, out_elem);
    }

    #[test]
    fn sink_written_in_declines_unsupported_output_element() {
        let client = client();
        let declined = MatmulAdmitter::admit_sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            U32,
            MatmulRowsKind::Tiled,
        )
        .err();

        assert_eq!(declined, Some(MATMUL_OUTPUT_UNREAD));
    }

    #[test]
    fn sink_written_in_declines_unsupported_device_element() {
        let client = client();
        let Some(unsupported) = MatmulInputs::SUPPORTED_ELEMENTS
            .into_iter()
            .filter(ElemType::is_float)
            .find(|&elem| !PlainTensor::elem_runs_on(&client, elem))
        else {
            return;
        };
        let declined = MatmulAdmitter::admit_sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            unsupported,
            MatmulRowsKind::Tiled,
        )
        .err();

        assert_eq!(declined, Some(ELEMENT_NOT_ON_DEVICE));
    }

    #[test]
    fn admit_sink_written_in_declines_unsupported_device_element_for_packed() {
        let client = client();
        let Some(unsupported) = MatmulInputs::PACKED_FLOAT_ELEMENTS
            .into_iter()
            .find(|&elem| !PlainTensor::elem_runs_on(&client, elem))
        else {
            return;
        };
        let declined = MatmulAdmitter::admit_sink_written_in(
            &client,
            nvfp4_operand(&client, M, 4, 64),
            nvfp4_operand(&client, N, 16, 64),
            unsupported,
            MatmulRowsKind::Whole,
        )
        .err();

        assert_eq!(declined, Some(ELEMENT_NOT_ON_DEVICE));
    }

    #[test]
    fn sink_written_in_declines_integer_output_for_packed_inputs() {
        let client = client();
        let declined = MatmulAdmitter::admit_sink_written_in(
            &client,
            nvfp4_operand(&client, M, 4, 64),
            nvfp4_operand(&client, N, 16, 64),
            I32,
            MatmulRowsKind::Whole,
        )
        .err();

        assert_eq!(declined, Some(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED));
    }

    #[test]
    fn sink_written_in_declines_cross_family_output_for_float_inputs() {
        let client = client();
        let declined = MatmulAdmitter::admit_sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            I32,
            MatmulRowsKind::Tiled,
        )
        .err();

        assert_eq!(declined, Some(MATMUL_OUTPUT_UNREAD));
    }

    #[test]
    fn sink_written_in_declines_cross_family_output_for_integer_inputs() {
        let client = client();
        let declined = MatmulAdmitter::admit_sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], I32)),
            StoredTensor::plain(zeros(&client, &[8, 16], I32)),
            BF16,
            MatmulRowsKind::Tiled,
        )
        .err();

        assert_eq!(declined, Some(MATMUL_OUTPUT_UNREAD));
    }

    #[test]
    fn sink_into_rows_kind_preserves_output_element() {
        let client = client();
        let Some(out_elem) = supported_float_override(&client) else {
            return;
        };
        let tiled = MatmulAdmitter::admit_sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            out_elem,
            MatmulRowsKind::Tiled,
        )
        .expect("supported float output element is admitted");

        let whole = MatmulAdmitter::admit_sink_into_rows_kind(tiled, MatmulRowsKind::Whole)
            .expect("converting rows kind preserves explicit output element");

        assert_eq!(whole.rows_kind(), MatmulRowsKind::Whole);
        assert_eq!(whole.out().elem, out_elem);
        assert_eq!(whole.problem().elements.out, out_elem);
    }

    #[test]
    fn sink_into_rows_kind_keeps_compatible_tensors() {
        let client = client();
        let out_elem = supported_float_override(&client).unwrap_or(F32);
        let tiled = MatmulAdmitter::admit_sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            out_elem,
            MatmulRowsKind::Tiled,
        )
        .expect("supported float output element is admitted");

        let kept = MatmulAdmitter::admit_sink_into_rows_kind(tiled, MatmulRowsKind::Tiled)
            .expect("compatible rows kind returns tensors unchanged");

        assert_eq!(kept.rows_kind(), MatmulRowsKind::Tiled);
        assert_eq!(kept.out().elem, out_elem);
    }

    #[test]
    fn admit_sink_into_rows_kind_declines_batched_rhs_for_whole_rows() {
        let client = client();
        let tiled = MatmulAdmitter::admit_sink(
            &client,
            StoredTensor::plain(zeros(&client, &[2, 4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[2, 8, 16], F32)),
            MatmulRowsKind::Tiled,
        )
        .expect("batched tiled sink is admitted");

        let declined =
            MatmulAdmitter::admit_sink_into_rows_kind(tiled, MatmulRowsKind::Whole).err();

        assert_eq!(declined, Some(MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH));
    }
}
