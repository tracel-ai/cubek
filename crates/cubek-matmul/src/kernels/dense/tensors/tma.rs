//! TMA descriptor binding for [`MatmulTensors`] operands and output boxes.

use super::base::{MatmulTensors, blocks, plain, read, rows, table_batches};
use super::bind;
use crate::kernels::tensor::{PlainTensor, PlainTensorMatmulExt, StoredRead, StoredTensor};
use crate::kernels::{MatmulLanding, MatmulOutput};
use core::marker::PhantomData;
use cubecl::prelude::{TensorBinding, TensorMapArg, TensorMapSwizzle};
use cubecl::tile::launch::{Decline, TmaBox, TmaCoordinates, TmaTerm};
use cubecl::tile::{Dimension, Launcher, Space, StageStorage, TileTensorLaunch};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides};
use cubek_microkernel::matmul::{MatmulBlocks, MatmulOperand, MatmulOperands, MatmulStage};
use cubek_std::MatrixLayout;
use cubek_std::launch::tma::{swizzle_span_bytes, tma_meta_tiled, tma_operand, tma_store_operand};
use cubek_std::layout::stored::{BlockScales, Operand};
use cubek_std::layout::{BindingOrder, ColumnRoles, tile_order};
use cubek_std::matmul_dimensions::{K, KB, KI, M, N};
use cubek_std::routine::Breakable;

/// What should hold of a stage the TMA engine fills.
const TMA_FILLS_A_STAGE_A_BOX_LANDS: &str = "the fill delivers by TMA only a stage a box lands";

/// What should hold of the roles of an operand's columns a stage the TMA engine fills holds.
const TMA_FILLS_ONE_ROLE_OR_A_PAIR: &str =
    "a stage the TMA engine fills holds one role of an operand's columns or a pair of them";

/// What should hold of a packed product the TMA engine fills.
const TMA_FILLS_A_PACKED_RHS: &str = "a packed product the TMA engine fills has a packed rhs";

/// What should hold of how a packed product states the output the TMA engine stores.
const TMA_STORES_ROWS_AND_COLUMNS: &str =
    "the TMA engine stores a box of an output stated as one dim of rows and one of columns";

/// What should hold of where the TMA engine stores.
const TMA_STORES_INTO_A_BUFFER: &str =
    "the TMA engine stores a box only into a buffer the launch allocates";

/// What should hold of a float operand the TMA engine fills.
const TMA_OPERAND_IS_ONE_UNTILED_MATRIX: &str = "a TMA float operand holds one untiled matrix";

/// What should hold of a float operand the TMA engine fills in buffer order.
const TMA_IN_BUFFER_ORDER_IS_COL_MAJOR: &str =
    "a TMA float operand bound in buffer order lies contiguous along its first dim";

/// What should hold of an output the TMA engine stores.
const TMA_OUTPUT_IS_ONE_UNTILED_MATRIX: &str = "a TMA output holds one untiled matrix";

/// What should hold of a float lhs filled by TMA beside a packed rhs.
const TMA_FLOAT_LHS_DENSE_BLOCKS: &str = "a TMA float lhs beside a packed rhs must be unbatched, untiled, row-dense, and have KB > 1 dividing its swizzle span";

/// Where a descriptor lands its box.
struct TmaLanding {
    stage: Space,
    swizzle: TensorMapSwizzle,
}

/// The output's tensor map, its descriptor moving `stage`'s box of the output, dense.
pub fn tma_output<Out: MatmulOutput>(
    tensors: &MatmulTensors<Out>,
    stage: &MatmulStage,
) -> Result<TileTensorLaunch, Decline> {
    let output: [Dimension; 2] = match read(tensors, |view| view.blocks()) {
        None => [M, N],
        Some(blks) => match blks.restated_dims(M, N, 1).as_slice() {
            [(rows, ..), (columns, ..)] => [*rows, *columns],
            _ => return Breakable::broken(TMA_STORES_ROWS_AND_COLUMNS),
        },
    };
    let dimensions = stage.dimensions();
    let Some(out) = tensors.out.addressed() else {
        return Breakable::broken(TMA_STORES_INTO_A_BUFFER);
    };
    let Some(matrix) = out.as_one_matrix().filter(|matrix| !matrix.is_tiled()) else {
        return Breakable::broken(TMA_OUTPUT_IS_ONE_UNTILED_MATRIX);
    };
    let (map, transposed) = tma_store_operand(
        tma_row_major_binding(&matrix),
        1,
        MatrixLayout::RowMajor,
        (stage.extent(dimensions.m), stage.extent(dimensions.n)),
        matrix.elem(),
        TensorMapSwizzle::None,
    );
    Ok(TileTensorLaunch::tensor_map(
        map,
        &output,
        TmaBox {
            row_count: rows(tensors) as u32,
            col_count: tensors.problem().n as u32,
            batch: None,
            transposed,
        },
    ))
}

/// The lhs's and the rhs's tensor maps for float inputs.
pub fn tma_operands<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    stage: &MatmulStage,
    storage: &StageStorage,
    orders: MatmulOperands<BindingOrder>,
) -> Result<(TileTensorLaunch, TileTensorLaunch), Decline> {
    let problem = tensors.problem();
    let [lhs, rhs] = plain(tensors);
    let landing = |tensor: &PlainTensor, operand: MatmulOperand| {
        let stage = stage.operand_space(operand, orders);
        let swizzle = storage
            .tma_swizzle(&stage, 1, tensor.elem().size_bits())
            .or_broken(TMA_FILLS_A_STAGE_A_BOX_LANDS)?;
        Ok::<_, Decline>(TmaLanding { stage, swizzle })
    };
    let lhs = tma_operand_binding(
        lhs,
        [(M, rows(tensors)), (K, problem.k)],
        orders.lhs,
        landing(lhs, MatmulOperand::Lhs)?,
    )?;
    let rhs = tma_operand_binding(
        rhs,
        [(K, problem.k), (N, problem.n)],
        orders.rhs,
        landing(rhs, MatmulOperand::Rhs)?,
    )?;
    Ok((lhs, rhs))
}

fn tma_operand_binding(
    tensor: &PlainTensor,
    dims: [(Dimension, usize); 2],
    order: BindingOrder,
    landed: TmaLanding,
) -> Result<TileTensorLaunch, Decline> {
    let Some(matrix) = tensor.as_one_matrix().filter(|matrix| !matrix.is_tiled()) else {
        return Breakable::broken(TMA_OPERAND_IS_ONE_UNTILED_MATRIX);
    };
    match order {
        BindingOrder::Stated => Ok(tma_matrix(&matrix, dims, landed)),
        BindingOrder::InBufferOrder => tma_matrix_in_buffer_order(&matrix, dims, landed),
    }
}

fn tma_matrix_in_buffer_order(
    matrix: &PlainTensor,
    [first, second]: [(Dimension, usize); 2],
    landed: TmaLanding,
) -> Result<TileTensorLaunch, Decline> {
    let (shape, strides) = (matrix.shape(), &matrix.binding().strides);
    let col_major = strides[0] == 1 && (shape[1] <= 1 || strides[1] >= shape[0]);
    if !col_major {
        return Breakable::broken(TMA_IN_BUFFER_ORDER_IS_COL_MAJOR);
    }
    Ok(tma_matrix(&matrix.transposed(), [second, first], landed))
}

/// A packed product's inputs for stages the TMA engine fills.
#[allow(clippy::too_many_arguments)]
pub fn tma_packed_operands<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    launcher: &Launcher,
    stage: &MatmulStage,
    storage: &StageStorage,
    orders: MatmulOperands<BindingOrder>,
    widths: MatmulOperands<usize>,
    scales: BlockScales,
    planned: Option<MatmulBlocks>,
) -> Result<(TileTensorLaunch, TileTensorLaunch), Decline> {
    let [lhs_read, rhs_read] = bind::planned_reads(tensors, planned);
    let StoredRead::Blocks(rhs_planned) = rhs_read else {
        return Breakable::broken(TMA_FILLS_A_PACKED_RHS);
    };
    let packed =
        |tensor: &StoredTensor, planned: Operand, operand: MatmulOperand, across, width| {
            let [rows, ..] = tile_order::values_dimensions(across);
            let Some(roles) = ColumnRoles::from_count(stage.roles_of(operand)) else {
                return Breakable::broken(TMA_FILLS_ONE_ROLE_OR_A_PAIR);
            };
            let values_dimensions = planned.tile_order().map_or_else(
                || tile_order::values_dimensions(across).to_vec(),
                |order| order.in_roles(roles).values_dimensions(across),
            );
            let landed = stage.landed_space(operand, orders, &values_dimensions);
            let values_per_word = tensor
                .scheme()
                .expect("packed tensor has quantization scheme")
                .num_quants();
            let swizzle = storage
                .tma_swizzle(
                    &landed,
                    values_per_word,
                    u32::BITS as usize / values_per_word,
                )
                .or_broken(TMA_FILLS_A_STAGE_A_BOX_LANDS)?;
            tensor.bind_by_tma(
                launcher,
                planned,
                width,
                (landed.extent(rows), roles),
                landed.extent(KB) * landed.extent(KI),
                swizzle,
                scales,
            )
        };
    let lhs = match lhs_read {
        StoredRead::Float => tma_float_lhs(
            tensors,
            tensors.lhs.values(),
            stage,
            storage,
            orders,
            widths.lhs,
        )?,
        StoredRead::ScalesAlong(_) => tensors.lhs.bind_scales_along(
            launcher,
            &blocks(tensors),
            tma_float_lhs(
                tensors,
                tensors.lhs.values(),
                stage,
                storage,
                orders,
                widths.lhs,
            )?,
        )?,
        StoredRead::Blocks(planned) => {
            packed(&tensors.lhs, planned, MatmulOperand::Lhs, M, widths.lhs)?
        }
    };
    let rhs = packed(&tensors.rhs, rhs_planned, MatmulOperand::Rhs, N, widths.rhs)?;
    Ok((lhs, rhs))
}

/// A float lhs beside a packed rhs, for stages the TMA engine fills.
pub fn tma_float_lhs<Out: MatmulLanding>(
    tensors: &MatmulTensors<Out>,
    lhs: &PlainTensor,
    stage: &MatmulStage,
    storage: &StageStorage,
    orders: MatmulOperands<BindingOrder>,
    width: usize,
) -> Result<TileTensorLaunch, Decline> {
    let batches = table_batches(tensors);
    if !batches.is_empty() || lhs.is_tiled() {
        return Breakable::broken(TMA_FLOAT_LHS_DENSE_BLOCKS);
    }
    let blks = blocks(tensors);
    let (lhs, dimensions) = lhs.restated(&blks, M, K, &batches);
    if dimensions.len() != 3 {
        return Breakable::broken(TMA_FLOAT_LHS_DENSE_BLOCKS);
    }
    let lhs_stage = stage.landed_space(MatmulOperand::Lhs, orders, &dimensions);
    let swizzle = storage
        .tma_swizzle(&lhs_stage, 1, lhs.elem().size_bits())
        .or_broken(TMA_FILLS_A_STAGE_A_BOX_LANDS)?;
    let shape = &lhs.binding().shape;
    let strides = &lhs.binding().strides;
    let (rows, k) = (shape[0], shape[1] * shape[2]);
    // Rows must be densely packed (no pitch gaps) and `KB` stride must equal `KI` extent.
    if strides[2] != 1 || strides[1] != shape[2] || strides[0] != k {
        return Breakable::broken(TMA_FLOAT_LHS_DENSE_BLOCKS);
    }
    let depth = lhs_stage.extent(KB) * lhs_stage.extent(KI);
    let row = swizzle_span_bytes(swizzle)
        .map_or(depth, |span| span / lhs.elem().size())
        .min(depth);
    if row == 0 || !k.is_multiple_of(row) || !depth.is_multiple_of(row) {
        return Breakable::broken(TMA_FLOAT_LHS_DENSE_BLOCKS);
    }
    let metadata = Metadata::new(Shape::new([rows, k / row, row]), Strides::new(&[k, row, 1]));
    let map = TensorMapArg {
        tensor: lhs.binding().clone().into_tensor_arg(),
        metadata: tma_meta_tiled(
            metadata,
            Shape::new([lhs_stage.extent(dimensions[0]), depth / row, row]),
            lhs.elem(),
            swizzle,
        ),
        _kind: PhantomData,
    };
    let coordinates = TmaCoordinates {
        axes: vec![
            vec![TmaTerm::dimension(0)],
            vec![
                TmaTerm::dimension(1)
                    .times(lhs_stage.extent(KI) as u32)
                    .over(row as u32),
            ],
            vec![],
        ],
    };
    let extents: Vec<u32> = shape.iter().map(|&e| e as u32).collect();
    Ok(
        TileTensorLaunch::tensor_map_folded(map, &dimensions, &extents, coordinates)
            .served_wide(width),
    )
}

fn tma_row_major_binding(matrix: &PlainTensor) -> TensorBinding {
    let binding = matrix.binding();
    match binding.shape.as_slice() {
        [1, cols] => matrix.bound_as(Metadata::new([1, *cols], [*cols, 1])),
        _ => binding.clone(),
    }
}

fn tma_matrix(
    tensor: &PlainTensor,
    [(rows, row_count), (columns, column_count)]: [(Dimension, usize); 2],
    landing: TmaLanding,
) -> TileTensorLaunch {
    let matrices = 1;
    let (map, transposed) = tma_operand(
        tma_row_major_binding(tensor),
        matrices,
        MatrixLayout::RowMajor,
        (landing.stage.extent(rows), landing.stage.extent(columns)),
        tensor.elem(),
        landing.swizzle,
    );
    TileTensorLaunch::tensor_map(
        map,
        &[rows, columns],
        TmaBox {
            row_count: row_count as u32,
            col_count: column_count as u32,
            batch: None,
            transposed,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::tma_row_major_binding;
    use crate::kernels::tensor::PlainTensor;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::std::tensor::TensorHandle;
    use cubek_test_utils::client;

    #[test]
    fn single_row_binding_normalizes_outer_stride_to_row_width() {
        let f32 = ElemType::Float(FloatKind::F32);
        let column = PlainTensor::from_handle(TensorHandle::zeros(&client(), vec![64, 1], f32));
        let single_row = column.transposed();
        assert_eq!(&single_row.binding().strides[..], &[1, 1]);

        let binding = tma_row_major_binding(&single_row);
        assert_eq!(binding.shape.as_slice(), &[1, 64]);
        assert_eq!(&binding.strides[..], &[64, 1]);
    }
}
