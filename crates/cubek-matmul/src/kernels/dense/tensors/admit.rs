//! Operand admission, shape/stride validation, and constructors for [`MatmulTensors`].

use super::base::{
    GATED_HALF_MISSHAPEN, MATMUL_BATCHES_DO_NOT_BROADCAST, MATMUL_COLUMN_FIRST_TILES,
    MATMUL_CONTRACTIONS_DISAGREE, MATMUL_GROUP_ENDS_NOT_ONE_PER_GROUP, MATMUL_OUTPUT_UNREAD,
    MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED, MATMUL_REGION_ROLES_UNLAID, MATMUL_SCALED_BESIDE_FLOAT,
    MATMUL_STACK_NOT_THE_TABLES, MATMUL_TABLE_NOT_U32, MATMUL_TILED_ROWS_RANKS_DIFFER,
    MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED, MatmulTensors, StatedProblem,
};
use crate::kernels::dense::workspace::MatmulReading;
use crate::kernels::tensor::{
    ELEMENT_NOT_ON_DEVICE, PACKED_STACK_UNREAD, PlainTensor, PlainTensorMatmulExt, StoredRead,
    StoredTensor,
};
use crate::kernels::{
    GroupedLhs, MATMUL_GATHERED_LHS_ROWS_NOT_CONTIGUOUS, MATMUL_GROUPED_ROWS_OVER_TILED_LHS,
    MATMUL_SOURCE_ROWS_NOT_ONE_PER_GROUP_ROW, MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH, MatmulIndex,
    MatmulIndexTable, MatmulInputs, MatmulOutputBuffer, MatmulRegionOutput, MatmulRoutineProblem,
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

impl MatmulTensors {
    /// The product of `lhs` and `rhs`, both on `client`'s device, its output allocated in a float
    /// input's element.
    pub fn new(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        match (lhs, rhs) {
            (lhs, rhs) if lhs.read() == StoredRead::Float && rhs.read() == StoredRead::Float => {
                let (lhs, rhs) = (lhs.into_values(), rhs.into_values());
                Self::float(client, lhs, rhs, rows_kind)
            }
            (lhs, rhs) => {
                let out = Self::packed_output(&lhs, &rhs);
                Self::packed(client, lhs, rhs, out)
            }
        }
    }

    /// [`new`](Self::new) into an output of `out`: what a product whose lhs is packed, and
    /// so names no float element, is written in.
    pub fn written_in(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: ElemType,
    ) -> Result<Self, Decline> {
        Self::packed(client, lhs, rhs, out)
    }

    /// The product of `lhs` and `rhs`, both on `client`'s device, written into `out`.
    pub fn writing_into(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: PlainTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        let (lhs, rhs) = match (lhs, rhs) {
            (lhs, rhs) if lhs.read() == StoredRead::Float && rhs.read() == StoredRead::Float => {
                (lhs.into_values(), rhs.into_values())
            }
            (lhs, rhs) => return Self::packed_into(client, lhs, rhs, out),
        };
        let out_shape = Operands::out_shape(&lhs, &rhs, rows_kind)?;
        // Check `out.is_tiled()` BEFORE restriding lone axes so tiled outputs are never stripped.
        if out.is_tiled()
            || !out.is_nonoverlapping()
            || out.shape().as_slice() != out_shape.as_slice()
            || !MatmulInputs::VERIFIED.contains(&out.elem())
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
        Ok(Self {
            client: client.clone(),
            lhs: StoredTensor::plain(operands.lhs),
            rhs: StoredTensor::plain(operands.rhs),
            out: MatmulOutputBuffer {
                tensor: None,
                bound,
            },
            rows_kind,
            table: None,
            reading: MatmulReading::AsStored,
            workspace: None,
            stated: StatedProblem::default(),
        })
    }

    /// The float `lhs` against `rhs`, every batch reading its entry of `table`, written into
    /// `out`.
    pub fn indexed(
        client: &Client,
        lhs: PlainTensor,
        rhs: StoredTensor,
        table: MatmulIndexTable,
        out: PlainTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        if table.entries().elem() != ElemType::UInt(UIntKind::U32) || table.entries().is_tiled() {
            return Err(MATMUL_TABLE_NOT_U32);
        }
        Self::admit_grouped_rows(&lhs, &table)?;
        match rhs.read() {
            StoredRead::Float => {
                Self::indexed_float(client, lhs, rhs.into_values(), table, out, rows_kind)
            }
            StoredRead::ScalesAlong(_) => Err(MATMUL_SCALED_BESIDE_FLOAT),
            StoredRead::Blocks(_) => Self::indexed_packed(client, lhs, rhs, table, out),
        }
    }

    /// `tensor`, a float operand over `dimensions`, as a product beside a packed input reads it.
    pub fn beside_packed(
        client: &Client,
        tensor: PlainTensor,
        dimensions: [Dimension; 2],
        k: usize,
    ) -> Result<PlainTensor, Decline> {
        if !MatmulInputs::FLOATS.contains(&tensor.elem()) {
            return Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
        }
        if !tensor.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        if !Self::contracts(tensor.shape().as_slice(), dimensions, k) {
            return Err(MATMUL_CONTRACTIONS_DISAGREE);
        }
        Ok(tensor.make_contiguous(client))
    }
}

impl MatmulTensors<Geometry> {
    /// The product of `lhs` and `rhs`, handed to a sink the caller binds.
    pub fn sink(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        match (lhs, rhs) {
            (lhs, rhs) if lhs.read() == StoredRead::Float && rhs.read() == StoredRead::Float => {
                let (lhs, rhs) = (lhs.into_values(), rhs.into_values());
                Self::float(client, lhs, rhs, rows_kind)
            }
            (lhs, rhs) => Self::packed(client, lhs, rhs),
        }
    }

    fn float(
        client: &Client,
        lhs: PlainTensor,
        rhs: PlainTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        let operands = Operands::read(client, lhs, rhs, rows_kind)?;
        let out = Geometry::row_major(&operands.sink_shape());
        Ok(Self {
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

    fn packed(client: &Client, lhs: StoredTensor, rhs: StoredTensor) -> Result<Self, Decline> {
        let (lhs, rhs, _k) = MatmulTensors::stored_inputs(client, lhs, rhs)?;
        let out = Geometry::row_major(&[MatmulTensors::rows_of(&lhs), rhs.extent([K, N], N)]);
        Ok(Self {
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
}

impl MatmulTensors<MatmulRegionOutput> {
    /// The product of `lhs` and the packed weight `rhs`, whose columns hold `roles`, each cube's
    /// Region of it handed whole to a destination writing `half`.
    pub fn for_region(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        roles: ColumnRoles,
        half: PlainTensor,
    ) -> Result<Self, Decline> {
        let laid = rhs
            .packing()
            .and_then(|packing| packing.operand.tile_order())
            .map(TileOrder::roles);
        if laid != Some(roles) {
            return Err(MATMUL_REGION_ROLES_UNLAID);
        }
        let (lhs, rhs, _k) = MatmulTensors::stored_inputs(client, lhs, rhs)?;
        let rows = MatmulTensors::rows_of(&lhs);
        let columns = roles
            .role_width(rhs.extent([K, N], N))
            .ok_or(MATMUL_REGION_ROLES_UNLAID)?;
        if half.is_tiled()
            || !half.is_nonoverlapping()
            || half.shape().as_slice() != [rows, columns]
            || !MatmulInputs::VERIFIED.contains(&half.elem())
        {
            return Err(GATED_HALF_MISSHAPEN);
        }
        if !half.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        Ok(Self {
            client: client.clone(),
            lhs,
            rhs,
            out: MatmulRegionOutput { half, roles },
            rows_kind: MatmulRowsKind::Whole,
            table: None,
            reading: MatmulReading::AsStored,
            workspace: None,
            stated: StatedProblem::default(),
        })
    }
}

impl MatmulTensors {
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
    ) -> Result<Self, Decline> {
        Self::admit_stack(&rhs, table.index())?;
        if lhs.is_tiled_column_first() || rhs.is_tiled_column_first() {
            return Err(MATMUL_COLUMN_FIRST_TILES);
        }
        let matrix_shape = Self::matrix_of(&rhs, table.index()).shape();
        let out =
            Self::indexed_output(client, &lhs, matrix_shape[0], matrix_shape[1], &table, out)?;
        let (lhs, rhs) = MatmulInputs::new(client, lhs, rhs)?
            .addressable(client)
            .into_parts();
        Ok(Self {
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
        lhs: PlainTensor,
        rhs: StoredTensor,
        table: MatmulIndexTable,
        out: PlainTensor,
    ) -> Result<Self, Decline> {
        let MatmulIndex::Slab { slabs, .. } = table.index() else {
            return Err(PACKED_STACK_UNREAD);
        };
        if rhs.slabs() != Some(slabs) {
            return Err(MATMUL_STACK_NOT_THE_TABLES);
        }
        let k = rhs.matrix_extent(K);
        let lhs = Self::beside_packed(client, lhs, [M, K], k)?;
        let out = Self::indexed_output(client, &lhs, k, rhs.matrix_extent(N), &table, out)?;
        Ok(Self {
            client: client.clone(),
            lhs: StoredTensor::plain(lhs),
            rhs,
            out,
            rows_kind: MatmulRowsKind::Whole,
            table: Some(table),
            reading: MatmulReading::AsStored,
            workspace: None,
            stated: StatedProblem::default(),
        })
    }

    fn indexed_output(
        client: &Client,
        lhs: &PlainTensor,
        k: usize,
        n: usize,
        table: &MatmulIndexTable,
        out: PlainTensor,
    ) -> Result<MatmulOutputBuffer, Decline> {
        let shape = lhs.shape();
        let rank = shape.rank();
        if rank < 2 || shape[rank - 1] != k {
            return Err(MATMUL_CONTRACTIONS_DISAGREE);
        }
        let out_shape = match table.index().grouped_lhs() {
            Some(GroupedLhs::Gathered) => Self::gathered_output_shape(shape.as_slice(), &out, n)?,
            Some(GroupedLhs::Runs) => Self::flat_output_shape(shape.as_slice(), n)?,
            None => {
                let table_batches = table.entries().shape();
                let lhs_batches = &shape.as_slice()[..rank - 2];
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
                [table_batches.as_slice(), &[shape[rank - 2], n]].concat()
            }
        };
        if out.is_tiled()
            || !out.is_nonoverlapping()
            || out.shape().as_slice() != out_shape.as_slice()
            || out.elem() != lhs.elem()
        {
            return Err(MATMUL_OUTPUT_UNREAD);
        }
        if !out.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        Ok(MatmulOutputBuffer {
            tensor: None,
            bound: out,
        })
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

    pub(super) fn matrix_of(rhs: &PlainTensor, index: MatmulIndex) -> PlainTensor {
        match index {
            MatmulIndex::Slab { .. } => {
                let mut slab = rhs.meta();
                slab.remove(0);
                rhs.viewed(slab)
            }
            MatmulIndex::RunOfK => rhs.clone(),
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
            StoredRead::Float => Self::beside_packed(client, operand.into_values(), dimensions, k)
                .map(StoredTensor::plain),
            StoredRead::ScalesAlong(_) => {
                Self::scaled_beside_packed(client, operand, dimensions, k, block)
            }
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
        if !Self::contracts(tensor.values().shape().as_slice(), dimensions, k) {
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

    /// Total rows of `lhs` with leading batch dims merged, preserving exact product even when
    /// `k == 0`.
    pub(super) fn rows_of(lhs: &StoredTensor) -> usize {
        match lhs.read().sums_values() {
            true => {
                let shape = lhs.values().shape();
                let rank = shape.rank();
                shape.as_slice()[..rank.saturating_sub(1)].iter().product()
            }
            false => lhs.extent([M, K], M),
        }
    }

    pub(crate) fn packed_output(lhs: &StoredTensor, rhs: &StoredTensor) -> ElemType {
        [lhs, rhs]
            .into_iter()
            .find(|input| input.read() == StoredRead::Float)
            .map_or(MatmulRoutineProblem::PACKED, |input| input.values().elem())
    }

    fn float(
        client: &Client,
        lhs: PlainTensor,
        rhs: PlainTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        let operands = Operands::read(client, lhs, rhs, rows_kind)?;
        let (tensor, out) = PlainTensor::empty(
            client,
            operands.out_shape.clone().into(),
            operands.lhs.elem(),
        );
        let bound = operands.bound_out(&out);
        Ok(Self {
            client: client.clone(),
            lhs: StoredTensor::plain(operands.lhs),
            rhs: StoredTensor::plain(operands.rhs),
            out: MatmulOutputBuffer {
                tensor: Some(tensor),
                bound,
            },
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
    ) -> Result<Self, Decline> {
        if !MatmulInputs::VERIFIED.contains(&out) {
            return Err(MATMUL_OUTPUT_UNREAD);
        }
        let (lhs, rhs, shape) = Self::beside_packed_inputs(client, lhs, rhs)?;
        let (tensor, bound) = PlainTensor::empty(client, shape.into(), out);
        if !bound.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        Ok(Self {
            client: client.clone(),
            lhs,
            rhs,
            out: MatmulOutputBuffer {
                tensor: Some(tensor),
                bound,
            },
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
    ) -> Result<Self, Decline> {
        // Check tiled and non-overlapping before restriding lone axes or copying inputs.
        if out.is_tiled()
            || !out.is_nonoverlapping()
            || !MatmulInputs::VERIFIED.contains(&out.elem())
        {
            return Err(MATMUL_OUTPUT_UNREAD);
        }
        if !out.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        let (lhs, rhs, shape) = Self::beside_packed_inputs(client, lhs, rhs)?;
        let out = Operands::with_lone_axes_restrided(&out);
        if out.shape().as_slice() != shape.as_slice() || !Operands::merges_into_rows(&out) {
            return Err(MATMUL_OUTPUT_UNREAD);
        }
        Ok(Self {
            client: client.clone(),
            lhs,
            rhs,
            out: MatmulOutputBuffer {
                tensor: None,
                bound: out,
            },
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
        let (lhs, rhs, k) = Self::stored_inputs(client, lhs, rhs)?;
        let mut shape = match lhs.read().sums_values() {
            true => lhs.values().shape().to_vec(),
            false => vec![lhs.extent([M, K], M), k],
        };
        *shape.last_mut().expect("the lhs has a rank") = rhs.extent([K, N], N);
        Ok((lhs, rhs, shape))
    }

    pub(super) fn stored_inputs(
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
            Self::stored_beside_packed(client, lhs, [M, K], k, block)?,
            Self::stored_beside_packed(client, rhs, [K, N], k, block)?,
            k,
        ))
    }
}

/// The operands as a launch holding rows one way binds them, and the output it allocates.
struct Operands {
    lhs: PlainTensor,
    rhs: PlainTensor,
    out_shape: Vec<usize>,
    rows_kind: MatmulRowsKind,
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
        let broadcast = |dim: usize| {
            let (l, r) = (lhs_shape[dim], rhs_shape[dim]);
            (l == r || l == 1 || r == 1).then_some(l.max(r))
        };
        let batches: Option<Vec<usize>> = (0..rank - 2).map(broadcast).collect();
        let batches = batches.ok_or(MATMUL_BATCHES_DO_NOT_BROADCAST)?;
        Ok(batches
            .into_iter()
            .chain([lhs_shape[rank - 2], rhs_shape[rank - 1]])
            .collect())
    }
}
