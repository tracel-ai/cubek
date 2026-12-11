//! TMA descriptor binding for [`MatmulTensors`] operands and output boxes.

use super::base::MatmulTensors;
use crate::kernels::tensor::{PlainTensor, PlainTensorMatmulExt, StoredRead, StoredTensor};
use crate::kernels::{MatmulLanding, MatmulOutput};
use core::marker::PhantomData;
use cubecl::prelude::{TensorMapArg, TensorMapSwizzle};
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

/// What should hold of a packed product the TMA engine fills.
const TMA_FILLS_A_PACKED_RHS: &str = "a packed product the TMA engine fills has a packed rhs";

/// What should hold of how a packed product states the output the TMA engine stores.
const TMA_STORES_ROWS_AND_COLUMNS: &str =
    "the TMA engine stores a box of an output stated as one dim of rows and one of columns";

/// What should hold of where the TMA engine stores.
const TMA_STORES_INTO_A_BUFFER: &str =
    "the TMA engine stores a box only into a buffer the launch allocates";

/// What should hold of a float lhs filled by TMA beside a packed rhs.
const TMA_FLOAT_LHS_DENSE_BLOCKS: &str = "a TMA float lhs beside a packed rhs must be unbatched, untiled, row-dense, and have KB > 1 dividing its swizzle span";

/// Where a descriptor lands its box.
struct TmaLanding {
    stage: Space,
    swizzle: TensorMapSwizzle,
}

impl<Out: MatmulOutput> MatmulTensors<Out> {
    /// The output's tensor map, its descriptor moving `stage`'s box of the output, dense.
    pub(crate) fn tma_output(&self, stage: &MatmulStage) -> Result<TileTensorLaunch, Decline> {
        let output: [Dimension; 2] = match self.read(|view| view.blocks()) {
            None => [M, N],
            Some(blocks) => match blocks.restated_dims(M, N, 1).as_slice() {
                [(rows, ..), (columns, ..)] => [*rows, *columns],
                _ => return Breakable::broken(TMA_STORES_ROWS_AND_COLUMNS),
            },
        };
        let dimensions = stage.dimensions();
        let Some(out) = self.out.addressed() else {
            return Breakable::broken(TMA_STORES_INTO_A_BUFFER);
        };
        let (map, transposed) = tma_store_operand(
            out.binding().clone(),
            1,
            MatrixLayout::RowMajor,
            (stage.extent(dimensions.m), stage.extent(dimensions.n)),
            out.elem(),
            TensorMapSwizzle::None,
        );
        Ok(TileTensorLaunch::tensor_map(
            map,
            &output,
            TmaBox {
                row_count: self.rows() as u32,
                col_count: self.problem().n as u32,
                batch: None,
                transposed,
            },
        ))
    }
}

impl<Out: MatmulLanding> MatmulTensors<Out> {
    /// The lhs's and the rhs's tensor maps for float inputs.
    pub(crate) fn tma_operands(
        &self,
        stage: &MatmulStage,
        storage: &StageStorage,
        orders: MatmulOperands<BindingOrder>,
    ) -> Result<(TileTensorLaunch, TileTensorLaunch), Decline> {
        let problem = self.problem();
        let [lhs, rhs] = self.plain();
        let landing = |tensor: &PlainTensor, operand: MatmulOperand| {
            let stage = stage.operand_space(operand, orders);
            let swizzle = storage
                .tma_swizzle(&stage, 1, tensor.elem().size_bits())
                .or_broken(TMA_FILLS_A_STAGE_A_BOX_LANDS)?;
            Ok::<_, Decline>(TmaLanding { stage, swizzle })
        };
        let landed = landing(rhs, MatmulOperand::Rhs)?;
        let lhs = Self::tma_matrix(
            lhs,
            [(M, self.rows()), (K, problem.k)],
            landing(lhs, MatmulOperand::Lhs)?,
        );
        let rhs = match orders.rhs {
            BindingOrder::Stated => Self::tma_matrix(rhs, [(K, problem.k), (N, problem.n)], landed),
            BindingOrder::InBufferOrder => Self::tma_matrix(
                &rhs.clone().in_buffer_order(),
                [(N, problem.n), (K, problem.k)],
                landed,
            ),
        };
        Ok((lhs, rhs))
    }

    /// A packed product's inputs for stages the TMA engine fills.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tma_packed_operands(
        &self,
        launcher: &Launcher,
        stage: &MatmulStage,
        storage: &StageStorage,
        orders: MatmulOperands<BindingOrder>,
        widths: MatmulOperands<usize>,
        scales: BlockScales,
        planned: Option<MatmulBlocks>,
    ) -> Result<(TileTensorLaunch, TileTensorLaunch), Decline> {
        let [lhs_read, rhs_read] = self.planned_reads(planned);
        let StoredRead::Blocks(rhs_planned) = rhs_read else {
            return Breakable::broken(TMA_FILLS_A_PACKED_RHS);
        };
        let packed =
            |tensor: &StoredTensor, planned: Operand, operand: MatmulOperand, across, width| {
                let [rows, ..] = tile_order::values_dimensions(across);
                let roles = match stage.roles_of(operand) {
                    1 => ColumnRoles::Single,
                    _ => ColumnRoles::Pairs,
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
            StoredRead::Float => {
                self.tma_float_lhs(self.lhs.values(), stage, storage, orders, widths.lhs)?
            }
            StoredRead::ScalesAlong(_) => self.lhs.bind_scales_along(
                launcher,
                &self.blocks(),
                self.tma_float_lhs(self.lhs.values(), stage, storage, orders, widths.lhs)?,
            )?,
            StoredRead::Blocks(planned) => {
                packed(&self.lhs, planned, MatmulOperand::Lhs, M, widths.lhs)?
            }
        };
        let rhs = packed(&self.rhs, rhs_planned, MatmulOperand::Rhs, N, widths.rhs)?;
        Ok((lhs, rhs))
    }

    /// A float lhs beside a packed rhs, for stages the TMA engine fills.
    pub(super) fn tma_float_lhs(
        &self,
        lhs: &PlainTensor,
        stage: &MatmulStage,
        storage: &StageStorage,
        orders: MatmulOperands<BindingOrder>,
        width: usize,
    ) -> Result<TileTensorLaunch, Decline> {
        let batches = self.table_batches();
        if !batches.is_empty() || lhs.is_tiled() {
            return Breakable::broken(TMA_FLOAT_LHS_DENSE_BLOCKS);
        }
        let blocks = self.blocks();
        let (lhs, dimensions) = lhs.restated(&blocks, M, K, &batches);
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

    fn tma_matrix(
        tensor: &PlainTensor,
        [(rows, row_count), (columns, column_count)]: [(Dimension, usize); 2],
        landing: TmaLanding,
    ) -> TileTensorLaunch {
        let matrices = 1;
        let (map, transposed) = tma_operand(
            tensor.binding().clone(),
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
}
