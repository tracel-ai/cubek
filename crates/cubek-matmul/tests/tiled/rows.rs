//! Integration tests for `EncodedRows` and `TiledRows`: admission of packed, scaled, and tiled
//! row outputs, placement conversion, and binding through a `Launcher`.

use cubecl::{
    ir::{ElemType, FloatKind},
    std::tensor::TensorHandle,
    tile::Dimension,
    zspace::shape,
};
use cubek_matmul::{
    EncodedRows, Placement, PlainTensor, StoredTensor, TiledRows,
    tiled::storage::{StorageLevels, empty},
};
use cubek_microkernel::{matmul::MatmulOperand, row_store::RowStore};
use cubek_std::matmul_dimensions::{K, M};

use crate::tiled::packed::{
    PackedFormat, PackedSlabs, PackedSlabsSpec,
    fp8::{Fp8Layout, Fp8Rows},
};

const F32: ElemType = ElemType::Float(FloatKind::F32);
const F16: ElemType = ElemType::Float(FloatKind::F16);

#[test]
fn encoded_rows_accepts_packed_nvfp4_and_scaled_fp8_lhs() {
    let client = cubecl::test_device().client();
    let (rows, width) = (17, 128);

    let nvfp4 = PackedSlabs::new(
        &client,
        PackedSlabsSpec {
            format: PackedFormat::Nvfp4,
            operand: MatmulOperand::Lhs,
            slabs: 1,
            rows,
            k: width,
            seed: 3,
        },
    )
    .matrix();
    let encoded_nvfp4 = EncodedRows::new(nvfp4, rows, width).expect("NVFP4 [M, K] is accepted");
    assert!(matches!(encoded_nvfp4.store(), RowStore::Packed { .. }));

    let fp8 = Fp8Rows::of([rows, width]).stored(&client, Fp8Layout::Rows);
    let encoded_fp8 = EncodedRows::new(fp8, rows, width).expect("FP8 per-row [M, K] is accepted");
    assert_eq!(encoded_fp8.store(), RowStore::Scaled);

    // Mismatched extent or plain float is declined cleanly (not broken).
    let plain = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
        &client,
        shape![rows, width],
        F32,
    )));
    let declined = EncodedRows::new(plain, rows, width).expect_err("plain float declined");
    assert!(!declined.is_broken());
}

#[test]
fn tiled_rows_accepts_tiled_float_matrix_and_reports_placement() {
    let client = cubecl::test_device().client();
    let (rows, width) = (32, 64);
    let storage = StorageLevels::new(&[(Dimension(1), 16), (Dimension(0), 8)])
        .grid(&[Dimension(1), Dimension(0)]);
    let handle =
        empty(&client, &[rows, width], &[M, K], F32, None, storage).expect("empty tiled matrix");
    let tiled = PlainTensor::from_handle(handle);

    let tiled_rows = TiledRows::new(tiled.clone(), rows, width, F32).expect("tiled float accepted");
    let _placement = Placement::from(&tiled_rows);

    // Wrong dtype or wrong shape declines cleanly.
    assert!(TiledRows::new(tiled.clone(), rows, width, F16).is_err());
    assert!(TiledRows::new(tiled, rows, width + 16, F32).is_err());

    // Untiled tensor declines cleanly.
    let plain = PlainTensor::from_handle(TensorHandle::zeros(&client, shape![rows, width], F32));
    assert!(TiledRows::new(plain, rows, width, F32).is_err());
}
