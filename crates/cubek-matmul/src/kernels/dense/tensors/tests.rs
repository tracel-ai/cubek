//! Unit tests for [`MatmulTensors`] admission, problem derivation, and binding invariants.

use super::*;
use crate::kernels::tensor::{PlainTensor, StoredTensor, StoredTiles};
use crate::kernels::{MatmulIndexTable, MatmulRoutineProblem, RowGroups};
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Space, StageStorage};
use cubecl::zspace::Tiling;
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::{
    MatmulDimensions, MatmulLayout, MatmulOperand, MatmulOperands, MatmulRowsKind, MatmulStage,
};
use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;
use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
use cubek_std::layout::{BindingOrder, ColumnRoles};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_test_utils::client;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const U32: ElemType = ElemType::UInt(UIntKind::U32);

fn zeros(shape: &[usize], element: ElemType) -> PlainTensor {
    PlainTensor::from_handle(TensorHandle::zeros(&client(), shape.to_vec(), element))
}

#[test]
fn a_stack_aligns_in_buffer_order_as_its_binding_steps() {
    let (k, n, slabs, pitch) = (64, 48, 4, 3);
    let stacks: [[usize; 3]; 6] = [
        [n, slabs * n, 1],
        [k * n, n, 1],
        [n * k, 1, k],
        [k, 1, slabs * k],
        [n, slabs * n + pitch, 1],
        [n * (k + pitch), 1, k + pitch],
    ];
    let shape = [slabs, k, n];
    for strides in stacks {
        let bound = ElemAlignment::in_stride_order(&shape, &strides);
        let derived = MatmulLayout::new(
            &Metadata::new(shape.to_vec(), strides.to_vec()),
            MatmulOperand::Rhs,
        )
        .buffer_alignment(&shape, &strides);
        assert_eq!(bound, derived, "slabs at {strides:?}");
    }
}

#[test]
fn a_matrix_in_tiles_broadcasts_by_its_logical_dims() {
    let tiling = Tiling::from_physical_dims(&[&[0usize, 2][..], &[1, 3]]).expect("listed dims");
    let in_tiles = zeros(&[128 * 96], F32).viewed(
        Metadata::new(vec![16, 12, 8, 8], vec![768, 64, 8, 1])
            .with_tiling(tiling)
            .expect("a matrix in tiles"),
    );
    let broadcast = in_tiles.broadcast_to_rank(4);

    assert_eq!(broadcast.shape().to_vec(), [1, 1, 128, 96]);
    assert!(broadcast.is_tiled());
}

#[test]
fn a_row_rhs_aligns_alike_in_either_order() {
    let (k, n, slabs, pitch) = (64, 48, 4, 3);
    for strides in [[n, 1], [n + pitch, 1]] {
        assert_eq!(
            ElemAlignment::new(&[k, n], &strides),
            ElemAlignment::in_stride_order(&[k, n], &strides),
            "{strides:?}"
        );
    }
    let shape = [slabs, k, n];
    for strides in [[n, slabs * n, 1], [k * n, n, 1], [n, slabs * n + pitch, 1]] {
        assert_eq!(
            ElemAlignment::new(&shape, &strides),
            ElemAlignment::in_stride_order(&shape, &strides),
            "slabs at {strides:?}"
        );
    }
}

fn declined_indexed(
    lhs: &[usize],
    rhs: &[usize],
    table: fn(PlainTensor) -> MatmulIndexTable,
    entries: ElemType,
) -> Option<Decline> {
    let table = table(zeros(&[2], entries));
    MatmulTensors::indexed(
        &client(),
        StoredTensor::plain(zeros(lhs, F32)),
        StoredTensor::plain(zeros(rhs, F32)),
        table,
        zeros(&[2, 1, 16], F32),
        MatmulRowsKind::Whole,
    )
    .err()
}

fn four_slabs(entries: PlainTensor) -> MatmulIndexTable {
    MatmulIndexTable::Slab {
        slabs: 4,
        entries,
        groups: None,
    }
}

#[test]
fn a_stack_storing_its_slab_dim_in_two_dims_declines() {
    let tiling =
        Tiling::from_physical_dims(&[&[0usize, 3][..], &[1, 4], &[2]]).expect("listed dims");
    let stack = zeros(&[4 * 8 * 16], F32).viewed(
        Metadata::new(vec![2, 4, 16, 2, 2], vec![256, 64, 4, 2, 1])
            .with_tiling(tiling)
            .expect("a stack in pieces"),
    );
    let declined = MatmulTensors::indexed(
        &client(),
        StoredTensor::plain(zeros(&[2, 1, 8], F32)),
        StoredTensor::plain(stack),
        four_slabs(zeros(&[2], U32)),
        zeros(&[2, 1, 16], F32),
        MatmulRowsKind::Whole,
    )
    .err();

    assert_eq!(declined, Some(MATMUL_STACK_NOT_THE_TABLES));
}

#[test]
fn a_slab_of_a_stack_in_tiles_aligns_to_its_tile() {
    let tiling =
        Tiling::from_physical_dims(&[&[0usize][..], &[1, 3], &[2, 4]]).expect("listed dims");
    let slabs = zeros(&[2 * 8 * 16], F32).viewed(
        Metadata::new(vec![2, 2, 4, 4, 4], vec![128, 64, 16, 4, 1])
            .with_tiling(tiling)
            .expect("a stack in tiles"),
    );

    let problem = MatmulRoutineProblem::slab(3, F32, &slabs);

    assert_eq!((problem.k, problem.n), (8, 16));
    assert_eq!(problem.buffer_alignments.rhs, slabs.elem_alignment());
}

#[test]
fn a_float_table_declines() {
    let declined = declined_indexed(&[2, 1, 8], &[4, 8, 16], four_slabs, F32);
    assert_eq!(declined, Some(MATMUL_TABLE_NOT_U32));
}

#[test]
fn a_stack_of_other_slabs_than_its_table_declines() {
    let declined = declined_indexed(&[2, 1, 8], &[3, 8, 16], four_slabs, U32);
    assert_eq!(declined, Some(MATMUL_STACK_NOT_THE_TABLES));
}

#[test]
fn runs_of_k_over_a_stack_decline() {
    let declined = declined_indexed(
        &[2, 1, 8],
        &[4, 8, 16],
        |ends| MatmulIndexTable::RunOfK { ends },
        U32,
    );
    assert_eq!(declined, Some(MATMUL_STACK_NOT_THE_TABLES));
}

#[test]
fn an_indexed_lhs_of_another_contraction_declines() {
    let declined = declined_indexed(&[2, 1, 6], &[4, 8, 16], four_slabs, U32);
    assert_eq!(declined, Some(MATMUL_CONTRACTIONS_DISAGREE));
}

#[test]
fn an_indexed_lhs_of_no_rows_declines() {
    let declined = declined_indexed(&[8], &[4, 8, 16], four_slabs, U32);
    assert_eq!(declined, Some(MATMUL_CONTRACTIONS_DISAGREE));
}

#[test]
fn indexed_lhs_with_non_broadcastable_batches_declines() {
    // Table has batch [2], lhs has batch [3] -> cannot broadcast.
    let declined = declined_indexed(&[3, 1, 8], &[4, 8, 16], four_slabs, U32);
    assert_eq!(declined, Some(MATMUL_BATCHES_DO_NOT_BROADCAST));

    // Table has rank 1, lhs has rank 4 (2 batch dims > 1 table batch dim) -> declines instead of panicking.
    let declined = declined_indexed(&[2, 2, 1, 8], &[4, 8, 16], four_slabs, U32);
    assert_eq!(declined, Some(MATMUL_BATCHES_DO_NOT_BROADCAST));
}

fn declined_gathered(source_rows: PlainTensor, lhs: PlainTensor) -> Option<Decline> {
    let table = MatmulIndexTable::Slab {
        slabs: 4,
        entries: zeros(&[2], U32),
        groups: Some(RowGroups {
            ends: zeros(&[2], U32),
            max_rows: core::num::NonZeroUsize::new(4).expect("groups hold rows"),
            source_rows: Some(source_rows),
        }),
    };
    MatmulTensors::indexed(
        &client(),
        StoredTensor::plain(lhs),
        StoredTensor::plain(zeros(&[4, 8, 16], F32)),
        table,
        zeros(&[8, 16], F32),
        MatmulRowsKind::Whole,
    )
    .err()
}

#[test]
fn a_table_of_source_rows_of_another_shape_declines() {
    let declined = declined_gathered(zeros(&[2, 3], U32), zeros(&[6, 8], F32));
    assert_eq!(
        declined,
        Some(crate::kernels::MATMUL_SOURCE_ROWS_NOT_ONE_PER_GROUP_ROW)
    );
}

#[test]
fn gathered_rows_of_an_lhs_laid_along_m_decline() {
    let along_m = zeros(&[8, 6], F32).viewed(Metadata::new(vec![6, 8], vec![1, 6]));
    let declined = declined_gathered(zeros(&[2, 4], U32), along_m);
    assert_eq!(
        declined,
        Some(crate::kernels::MATMUL_GATHERED_LHS_ROWS_NOT_CONTIGUOUS)
    );
}

#[test]
fn grouped_rows_over_a_packed_lhs_stored_in_tiles_decline() {
    let scheme = nvfp4_scheme();
    let (rows, k) = (8, 128);
    let words = cubek_std::Hardware::from_client(&client()).load_values(U32);
    let order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
        .expect("NVFP4 lays a 128 x 8 tile")
        .for_matrix(k, rows);
    let lhs = StoredTensor::new(
        zeros(&[rows, k / scheme.num_quants()], U32),
        zeros(&[rows, k / 16 / 4], U32),
        Some(zeros(&[1, 1], U32)),
        scheme,
        K,
        Some(StoredTiles {
            order,
            across: M,
            words,
        }),
        [(M, rows), (K, k)],
    );
    let table = MatmulIndexTable::Slab {
        slabs: 2,
        entries: zeros(&[2], U32),
        groups: Some(RowGroups {
            ends: zeros(&[2], U32),
            max_rows: core::num::NonZeroUsize::new(4).expect("groups hold rows"),
            source_rows: None,
        }),
    };
    let declined = MatmulTensors::indexed(
        &client(),
        lhs,
        packed_stack_of_two(),
        table,
        zeros(&[rows, 16], F32),
        MatmulRowsKind::Whole,
    )
    .err();
    assert_eq!(
        declined,
        Some(crate::kernels::MATMUL_GROUPED_ROWS_OVER_TILED_LHS)
    );
}

fn nvfp4_rhs_in_rows() -> StoredTensor {
    let scheme = nvfp4_scheme();
    let (n, k) = (16, 64);
    let words = zeros(&[n, k / scheme.num_quants()], U32);
    let block_scales = zeros(&[n, k / 16 / 4], U32);
    StoredTensor::new(
        words,
        block_scales,
        Some(zeros(&[1, 1], U32)),
        scheme,
        K,
        None,
        [(N, n), (K, k)],
    )
}

fn fp8_lhs_per_row() -> StoredTensor {
    let (m, k) = (4, 64);
    StoredTensor::of_quantized(
        &client(),
        &cubek_std::Hardware::from_client(&client()),
        zeros(&[m, k], ElemType::Float(FloatKind::E4M3)).into_binding(),
        QuantScheme::fp8_per_row().with_store(QuantStore::Native),
        zeros(&[m, 1], F32),
        None,
        [M, K],
    )
    .expect("one scale a row over 8-bit floats")
}

fn stated(lhs: StoredTensor, rhs: StoredTensor) -> String {
    match MatmulTensors::new(&client(), lhs, rhs, MatmulRowsKind::Whole) {
        Ok(tensors) => format!("{:?} {:?}", tensors.problem(), tensors.lhs().kind()),
        Err(decline) => format!("declined {decline:?}"),
    }
}

#[test]
fn each_stored_kind_states_its_pinned_problem() {
    let float_lhs = || StoredTensor::plain(zeros(&[4, 64], F32));
    let float_rhs = || StoredTensor::plain(zeros(&[64, 16], F32));
    let cases = [
        (
            "float x float",
            stated(float_lhs(), float_rhs()),
            r#"MatmulRoutineProblem { batches: [], stated_rows: 4, n: 16, k: 64, elements: MatmulOperands { lhs: Float(F32), rhs: Float(F32), out: Float(F32) }, batches_held: MatmulOperands { lhs: 1, rhs: 1, out: 1 }, elem_alignments: MatmulOperands { lhs: ElemAlignment(Dividing(64)), rhs: ElemAlignment(Dividing(16)), out: ElemAlignment(Dividing(16)) }, start_bytes: MatmulOperands { lhs: 0, rhs: 0, out: 0 }, layouts: MatmulOperands { lhs: Row, rhs: Row, out: Row }, buffer_alignments: MatmulOperands { lhs: ElemAlignment(Dividing(64)), rhs: ElemAlignment(Dividing(16)), out: ElemAlignment(Dividing(16)) }, stored_tiles: MatmulOperands { lhs: None, rhs: None, out: None }, destination: Buffer, inputs: MatmulOperands { lhs: StoredInput { values: Elements(Float(F32)), element: Float(F32), operand: Operand { reads: OperandReads { read: MicroTile([None, None]), scale: None, scale_read: MicroTile([None, None]) }, tiles: None }, outer_spread: Absent, scale_shifted: false }, rhs: StoredInput { values: Elements(Float(F32)), element: Float(F32), operand: Operand { reads: OperandReads { read: MicroTile([None, None]), scale: None, scale_read: MicroTile([None, None]) }, tiles: None }, outer_spread: Absent, scale_shifted: false }, out: StoredInput { values: Elements(Float(F32)), element: Float(F32), operand: Operand { reads: OperandReads { read: MicroTile([None, None]), scale: None, scale_read: MicroTile([None, None]) }, tiles: None }, outer_spread: Absent, scale_shifted: false } }, index: None, roles: Single, reading: AsStored, workspace: None } Float"#,
        ),
        (
            "float x nvfp4 rows",
            stated(float_lhs(), nvfp4_rhs_in_rows()),
            r#"MatmulRoutineProblem { batches: [], stated_rows: 4, n: 16, k: 64, elements: MatmulOperands { lhs: Float(F32), rhs: Float(F32), out: Float(F32) }, batches_held: MatmulOperands { lhs: 1, rhs: 1, out: 1 }, elem_alignments: MatmulOperands { lhs: ElemAlignment(Dividing(64)), rhs: ElemAlignment(Dividing(1)), out: ElemAlignment(Dividing(16)) }, start_bytes: MatmulOperands { lhs: 0, rhs: 0, out: 0 }, layouts: MatmulOperands { lhs: Row, rhs: Col, out: Row }, buffer_alignments: MatmulOperands { lhs: ElemAlignment(Dividing(64)), rhs: ElemAlignment(Dividing(1)), out: ElemAlignment(Dividing(16)) }, stored_tiles: MatmulOperands { lhs: None, rhs: None, out: None }, destination: Buffer, inputs: MatmulOperands { lhs: StoredInput { values: Elements(Float(F32)), element: Float(F32), operand: Operand { reads: OperandReads { read: MicroTile([None, None]), scale: None, scale_read: MicroTile([None, None]) }, tiles: None }, outer_spread: Absent, scale_shifted: false }, rhs: StoredInput { values: Packed(QuantScheme { value: E2M1, store: PackedU32(0), levels: [Some(BlockScale { size: BlockSize { extents: [Values(16), Values(1), Values(1), Values(1), Values(1)], rest: Values(1) }, dtype: UE4M3 }), Some(BlockScale { size: BlockSize { extents: [WholeAxis, WholeAxis, WholeAxis, WholeAxis, WholeAxis], rest: WholeAxis }, dtype: F32 }), None, None] }), element: Float(F32), operand: Operand { reads: OperandReads { read: MicroTile([Some((Dimension(2), 8)), None]), scale: Some(MicroTile([Some((Dimension(2), 16)), None])), scale_read: MicroTile([Some((Dimension(2), 4)), None]) }, tiles: None }, outer_spread: Whole, scale_shifted: false }, out: StoredInput { values: Elements(Float(F32)), element: Float(F32), operand: Operand { reads: OperandReads { read: MicroTile([None, None]), scale: None, scale_read: MicroTile([None, None]) }, tiles: None }, outer_spread: Absent, scale_shifted: false } }, index: None, roles: Single, reading: AsStored, workspace: None } Float"#,
        ),
        (
            "fp8 per row x nvfp4 rows",
            stated(fp8_lhs_per_row(), nvfp4_rhs_in_rows()),
            r#"MatmulRoutineProblem { batches: [], stated_rows: 4, n: 16, k: 64, elements: MatmulOperands { lhs: Float(E4M3), rhs: Float(F32), out: Float(F32) }, batches_held: MatmulOperands { lhs: 1, rhs: 1, out: 1 }, elem_alignments: MatmulOperands { lhs: ElemAlignment(Dividing(64)), rhs: ElemAlignment(Dividing(1)), out: ElemAlignment(Dividing(16)) }, start_bytes: MatmulOperands { lhs: 0, rhs: 0, out: 0 }, layouts: MatmulOperands { lhs: Row, rhs: Col, out: Row }, buffer_alignments: MatmulOperands { lhs: ElemAlignment(Dividing(64)), rhs: ElemAlignment(Dividing(1)), out: ElemAlignment(Dividing(16)) }, stored_tiles: MatmulOperands { lhs: None, rhs: None, out: None }, destination: Buffer, inputs: MatmulOperands { lhs: StoredInput { values: Elements(Float(E4M3)), element: Float(E4M3), operand: Operand { reads: OperandReads { read: MicroTile([None, None]), scale: None, scale_read: MicroTile([None, None]) }, tiles: None }, outer_spread: Absent, scale_shifted: false }, rhs: StoredInput { values: Packed(QuantScheme { value: E2M1, store: PackedU32(0), levels: [Some(BlockScale { size: BlockSize { extents: [Values(16), Values(1), Values(1), Values(1), Values(1)], rest: Values(1) }, dtype: UE4M3 }), Some(BlockScale { size: BlockSize { extents: [WholeAxis, WholeAxis, WholeAxis, WholeAxis, WholeAxis], rest: WholeAxis }, dtype: F32 }), None, None] }), element: Float(F32), operand: Operand { reads: OperandReads { read: MicroTile([Some((Dimension(2), 8)), None]), scale: Some(MicroTile([Some((Dimension(2), 16)), None])), scale_read: MicroTile([Some((Dimension(2), 4)), None]) }, tiles: None }, outer_spread: Whole, scale_shifted: false }, out: StoredInput { values: Elements(Float(F32)), element: Float(F32), operand: Operand { reads: OperandReads { read: MicroTile([None, None]), scale: None, scale_read: MicroTile([None, None]) }, tiles: None }, outer_spread: Absent, scale_shifted: false } }, index: None, roles: Single, reading: AsStored, workspace: None } Quantized(QuantScheme { value: E4M3, store: Native, levels: [Some(BlockScale { size: BlockSize { extents: [WholeAxis, Values(1), Values(1), Values(1), Values(1)], rest: Values(1) }, dtype: F32 }), None, None, None] })"#,
        ),
        (
            "fp8 per row x float",
            stated(fp8_lhs_per_row(), float_rhs()),
            r#"declined Unserved { why: "8-bit floats under scales are multiplied with a packed input, as one matrix" }"#,
        ),
    ];
    for (case, stated, pinned) in cases {
        assert_eq!(stated, pinned, "{case}");
    }
}

fn packed_stack_of_two() -> StoredTensor {
    nvfp4_rhs_in_rows()
        .stacked(2, N)
        .expect("two slabs split no read or block")
}

#[test]
fn a_pitched_output_beside_a_packed_rhs_states_real_alignment() {
    // Pitch 17 (odd): `elem_alignment` must reflect pitch 17 (Dividing(1)), NOT dense rows 16!
    let out = zeros(&[4, 17], F32).viewed(Metadata::new(vec![4, 16], vec![17, 1]));

    let tensors = MatmulTensors::writing_into(
        &client(),
        StoredTensor::plain(zeros(&[4, 64], F32)),
        nvfp4_rhs_in_rows(),
        out,
        MatmulRowsKind::Whole,
    )
    .expect("pitched output served");

    assert_eq!(tensors.problem().elem_alignments.out, ElemAlignment::ONE);
}

#[test]
fn tiled_and_overlapping_outputs_decline_in_all_modes() {
    let tiling = Tiling::from_physical_dims(&[&[0usize, 2][..], &[1, 3]]).expect("listed dims");
    let tiled_out = zeros(&[4 * 16], F32).viewed(
        Metadata::new(vec![2, 4, 2, 4], vec![32, 8, 4, 1])
            .with_tiling(tiling)
            .expect("tiled output"),
    );
    let declined = MatmulTensors::writing_into(
        &client(),
        StoredTensor::plain(zeros(&[4, 8], F32)),
        StoredTensor::plain(zeros(&[8, 16], F32)),
        tiled_out.clone(),
        MatmulRowsKind::Whole,
    )
    .err();
    assert_eq!(declined, Some(MATMUL_OUTPUT_UNREAD));

    let declined_packed = MatmulTensors::writing_into(
        &client(),
        StoredTensor::plain(zeros(&[4, 64], F32)),
        nvfp4_rhs_in_rows(),
        tiled_out,
        MatmulRowsKind::Whole,
    )
    .err();
    assert_eq!(declined_packed, Some(MATMUL_OUTPUT_UNREAD));

    // Stride-0 overlapping output declines for both Whole and Tiled modes.
    let stride0 = zeros(&[1, 16], F32).viewed(Metadata::new(vec![4, 16], vec![0, 1]));
    for rows_kind in [MatmulRowsKind::Whole, MatmulRowsKind::Tiled] {
        let declined = MatmulTensors::writing_into(
            &client(),
            StoredTensor::plain(zeros(&[4, 8], F32)),
            StoredTensor::plain(zeros(&[8, 16], F32)),
            stride0.clone(),
            rows_kind,
        )
        .err();
        assert_eq!(declined, Some(MATMUL_OUTPUT_UNREAD), "{rows_kind:?}");
    }
}

#[test]
fn zero_k_whole_rows_preserves_m() {
    let tensors = MatmulTensors::new(
        &client(),
        StoredTensor::plain(zeros(&[2, 4, 0], F32)),
        StoredTensor::plain(zeros(&[0, 16], F32)),
        MatmulRowsKind::Whole,
    )
    .expect("zero-k product admitted");
    assert_eq!(tensors.problem().stated_rows, 8);
    assert_eq!(tensors.problem().k, 0);
    assert_eq!(tensors.problem().n, 16);
}

#[test]
fn a_packed_stack_of_other_slabs_than_its_table_declines() {
    let table = four_slabs(zeros(&[2], U32));
    let declined = MatmulTensors::indexed(
        &client(),
        StoredTensor::plain(zeros(&[2, 1, 64], F32)),
        packed_stack_of_two(),
        table,
        zeros(&[2, 1, 8], F32),
        MatmulRowsKind::Whole,
    )
    .err();
    assert_eq!(declined, Some(MATMUL_STACK_NOT_THE_TABLES));
}

#[test]
fn an_operand_of_another_contraction_beside_a_packed_one_declines() {
    let declined = MatmulTensors::beside_packed(&client(), zeros(&[2, 6], F32), [M, K], 8).err();
    assert_eq!(declined, Some(MATMUL_CONTRACTIONS_DISAGREE));
}

#[test]
fn an_operand_of_no_rows_beside_a_packed_one_declines() {
    let declined = MatmulTensors::beside_packed(&client(), zeros(&[8], F32), [M, K], 8).err();
    assert_eq!(declined, Some(MATMUL_CONTRACTIONS_DISAGREE));
}

fn declined_product(lhs: &[usize], rhs: &[usize], rows_kind: MatmulRowsKind) -> Option<Decline> {
    MatmulTensors::new(
        &client(),
        StoredTensor::plain(zeros(lhs, F32)),
        StoredTensor::plain(zeros(rhs, F32)),
        rows_kind,
    )
    .err()
}

#[test]
fn tiled_operands_of_another_contraction_decline() {
    assert_eq!(
        declined_product(&[4, 8], &[6, 16], MatmulRowsKind::Tiled),
        Some(MATMUL_CONTRACTIONS_DISAGREE)
    );
}

#[test]
fn tiled_operands_of_no_rows_decline() {
    assert_eq!(
        declined_product(&[8], &[8], MatmulRowsKind::Tiled),
        Some(MATMUL_CONTRACTIONS_DISAGREE)
    );
}

#[test]
fn tiled_operands_whose_batches_do_not_broadcast_decline() {
    assert_eq!(
        declined_product(&[2, 4, 8], &[3, 8, 16], MatmulRowsKind::Tiled),
        Some(MATMUL_BATCHES_DO_NOT_BROADCAST)
    );
}

#[test]
fn tiled_zero_against_one_batch_broadcasts_to_zero() {
    let tensors = MatmulTensors::new(
        &client(),
        StoredTensor::plain(zeros(&[0, 4, 8], F32)),
        StoredTensor::plain(zeros(&[1, 8, 4], F32)),
        MatmulRowsKind::Tiled,
    )
    .expect("zero batch broadcasts against singleton batch to zero");
    assert_eq!(tensors.problem().batches, vec![0]);

    let symmetric = MatmulTensors::new(
        &client(),
        StoredTensor::plain(zeros(&[1, 4, 8], F32)),
        StoredTensor::plain(zeros(&[0, 8, 4], F32)),
        MatmulRowsKind::Tiled,
    )
    .expect("singleton batch broadcasts against zero batch to zero");
    assert_eq!(symmetric.problem().batches, vec![0]);
}

#[test]
fn an_output_of_rows_that_do_not_merge_declines_for_every_row_whole() {
    let out = zeros(&[2, 4, 16], F32).viewed(Metadata::new(vec![2, 4, 16], vec![128, 16, 1]));
    let declined = MatmulTensors::writing_into(
        &client(),
        StoredTensor::plain(zeros(&[2, 4, 8], F32)),
        StoredTensor::plain(zeros(&[8, 16], F32)),
        out,
        MatmulRowsKind::Whole,
    )
    .err();
    assert_eq!(declined, Some(MATMUL_OUTPUT_UNREAD));
}

fn declined_output(shape: &[usize], strides: &[usize]) -> Option<Decline> {
    let lhs = [&shape[..shape.len() - 1], &[8]].concat();
    let out = zeros(shape, F32).viewed(Metadata::new(shape.to_vec(), strides.to_vec()));
    MatmulTensors::writing_into(
        &client(),
        StoredTensor::plain(zeros(&lhs, F32)),
        StoredTensor::plain(zeros(&[8, 16], F32)),
        out,
        MatmulRowsKind::Whole,
    )
    .err()
}

#[test]
fn a_dense_output_whose_lone_batch_carries_any_stride_is_served() {
    assert_eq!(declined_output(&[1, 4, 16], &[16, 16, 1]), None);
}

#[test]
fn an_output_whose_batches_overlap_declines() {
    assert_eq!(
        declined_output(&[2, 1, 16], &[16, 1, 1]),
        Some(MATMUL_OUTPUT_UNREAD)
    );
}

#[test]
fn whole_rows_of_another_contraction_decline() {
    assert_eq!(
        declined_product(&[4, 8], &[6, 16], MatmulRowsKind::Whole),
        Some(MATMUL_CONTRACTIONS_DISAGREE)
    );
}

#[test]
fn a_half_of_another_shape_is_unserved() {
    let scheme = nvfp4_scheme();
    let (rows, n, k) = (4, 32, 128);
    let words = cubek_std::Hardware::from_client(&client()).load_values(U32);
    let order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
        .expect("NVFP4 lays a 128 x 8 tile")
        .for_matrix(k, n)
        .in_roles(ColumnRoles::Pairs);
    let rhs = StoredTensor::new(
        zeros(&[n, k / scheme.num_quants()], U32),
        zeros(&[n, k / 16 / 4], U32),
        Some(zeros(&[1, 1], U32)),
        scheme,
        K,
        Some(StoredTiles {
            order,
            across: N,
            words,
        }),
        [(N, n), (K, k)],
    );
    let lhs = StoredTensor::plain(zeros(&[rows, k], F32));
    let declined = |half: [usize; 2]| {
        MatmulTensors::for_region(
            &client(),
            lhs.clone(),
            rhs.clone(),
            ColumnRoles::Pairs,
            zeros(&half, F32),
        )
        .err()
    };

    assert_eq!(declined([rows, n]), Some(MATMUL_REGION_OUTPUT_MISSHAPEN));
    assert!(matches!(
        MATMUL_REGION_OUTPUT_MISSHAPEN,
        Decline::Unserved { .. }
    ));
    assert_ne!(
        declined([rows, n / 2]),
        Some(MATMUL_REGION_OUTPUT_MISSHAPEN)
    );
}

fn tma_stage() -> MatmulStage {
    MatmulStage::new(
        Space::new(&[(M, 32), (N, 32), (K, 32)]),
        MatmulDimensions::MNK,
    )
}

fn tiled_tensors(lhs: PlainTensor, rhs: PlainTensor, out: PlainTensor) -> MatmulTensors {
    MatmulTensors::writing_into(
        &client(),
        StoredTensor::plain(lhs),
        StoredTensor::plain(rhs),
        out,
        MatmulRowsKind::Tiled,
    )
    .expect("tiled tensors admit")
}

fn declined_tma_operands(
    lhs: PlainTensor,
    rhs: PlainTensor,
    out: PlainTensor,
    (lhs_order, rhs_order): (BindingOrder, BindingOrder),
) -> Option<Decline> {
    let orders = MatmulOperands {
        lhs: lhs_order,
        rhs: rhs_order,
        ..MatmulOperands::all(BindingOrder::Stated)
    };
    tiled_tensors(lhs, rhs, out)
        .tma_operands(&tma_stage(), &StageStorage::STRIDED, orders)
        .err()
}

#[test]
fn tma_operands_in_buffer_order_accepts_unit_batch_rank_3_col_rhs() {
    let (m, k, n, padded_k) = (32, 2048, 32, 2112);
    let rhs = zeros(&[1, n, padded_k], F32).viewed(Metadata::new(
        vec![1, k, n],
        vec![padded_k * n, 1, padded_k],
    ));
    let declined = declined_tma_operands(
        zeros(&[1, m, k], F32),
        rhs,
        zeros(&[1, m, n], F32),
        (BindingOrder::Stated, BindingOrder::InBufferOrder),
    );
    assert_eq!(declined, None);
}

#[test]
fn tma_operands_in_buffer_order_accepts_unit_batch_rank_3_col_lhs() {
    let (m, k, n) = (32, 64, 32);
    let lhs = zeros(&[1, k, m], F32).viewed(Metadata::new(vec![1, m, k], vec![k * m, 1, m]));
    let declined = declined_tma_operands(
        lhs,
        zeros(&[1, k, n], F32),
        zeros(&[1, m, n], F32),
        (BindingOrder::InBufferOrder, BindingOrder::Stated),
    );
    assert_eq!(declined, None);
}

#[test]
fn tma_operands_collapse_unit_batch_broadcast_stride() {
    let (m, k, n) = (32, 64, 32);
    let lhs = zeros(&[m, k], F32).viewed(Metadata::new(vec![1, m, k], vec![0, k, 1]));
    let declined = declined_tma_operands(
        lhs,
        zeros(&[1, k, n], F32),
        zeros(&[1, m, n], F32),
        (BindingOrder::Stated, BindingOrder::Stated),
    );
    assert_eq!(declined, None);
}

#[test]
fn tma_output_collapses_unit_batch_dim() {
    let (m, k, n) = (32, 64, 32);
    let tensors = tiled_tensors(
        zeros(&[1, m, k], F32),
        zeros(&[1, k, n], F32),
        zeros(&[m, n], F32).broadcast_to_rank(3),
    );
    assert_eq!(tensors.tma_output(&tma_stage()).err(), None);
}

#[test]
fn tma_output_declines_broken_for_batched_output() {
    let (b, m, k, n) = (2, 32, 64, 32);
    let tensors = tiled_tensors(
        zeros(&[b, m, k], F32),
        zeros(&[b, k, n], F32),
        zeros(&[b, m, n], F32),
    );
    assert!(matches!(
        tensors.tma_output(&tma_stage()),
        Err(Decline::Broken { .. })
    ));
}

#[test]
fn tma_output_merges_multi_batch_packed_output_rows() {
    let (b, m, k, n) = (2, 16, 128, 64);
    let scheme = nvfp4_scheme();
    let rhs = StoredTensor::new(
        zeros(&[n, k / scheme.num_quants()], U32),
        zeros(&[n, k / 16 / 4], U32),
        Some(zeros(&[1, 1], U32)),
        scheme,
        K,
        None,
        [(N, n), (K, k)],
    );
    let tensors = MatmulTensors::writing_into(
        &client(),
        StoredTensor::plain(zeros(&[b, m, k], F32)),
        rhs,
        zeros(&[b, m, n], F32),
        MatmulRowsKind::Whole,
    )
    .expect("batched packed matmul admits");
    assert_eq!(tensors.tma_output(&tma_stage()).err(), None);
}

#[test]
fn tma_operands_declines_broken_for_batched_operand() {
    let (b, m, k, n) = (2, 32, 64, 32);
    let rhs = zeros(&[b, n, k], F32).viewed(Metadata::new(vec![b, k, n], vec![n * k, 1, k]));
    let declined = declined_tma_operands(
        zeros(&[b, m, k], F32),
        rhs,
        zeros(&[b, m, n], F32),
        (BindingOrder::Stated, BindingOrder::InBufferOrder),
    );
    assert!(matches!(declined, Some(Decline::Broken { .. })));
}

#[test]
fn tma_operands_declines_broken_for_row_major_in_buffer_order() {
    let (m, k, n) = (32, 64, 32);
    let declined = declined_tma_operands(
        zeros(&[1, m, k], F32),
        zeros(&[1, k, n], F32),
        zeros(&[1, m, n], F32),
        (BindingOrder::Stated, BindingOrder::InBufferOrder),
    );
    assert!(matches!(declined, Some(Decline::Broken { .. })));
}

#[test]
fn tma_operands_declines_broken_for_single_row_in_buffer_order() {
    let (m, k, n) = (1, 64, 32);
    let lhs = zeros(&[m, k], F32).viewed(Metadata::new(vec![1, m, k], vec![k, 1, 1]));
    let declined = declined_tma_operands(
        lhs,
        zeros(&[1, k, n], F32),
        zeros(&[1, m, n], F32),
        (BindingOrder::InBufferOrder, BindingOrder::Stated),
    );
    assert!(matches!(declined, Some(Decline::Broken { .. })));
}

#[test]
fn tma_operands_declines_broken_for_tiled_operand() {
    let (m, k, n) = (32, 64, 32);
    let tiling = Tiling::from_physical_dims(&[&[0usize, 2][..], &[1, 3]]).expect("listed dims");
    let rhs = zeros(&[k * n], F32)
        .viewed(
            Metadata::new(vec![8, 4, 8, 8], vec![256, 64, 8, 1])
                .with_tiling(tiling)
                .expect("a matrix in tiles"),
        )
        .broadcast_to_rank(3);
    let declined = declined_tma_operands(
        zeros(&[1, m, k], F32),
        rhs,
        zeros(&[1, m, n], F32),
        (BindingOrder::Stated, BindingOrder::InBufferOrder),
    );
    assert!(matches!(declined, Some(Decline::Broken { .. })));
}
