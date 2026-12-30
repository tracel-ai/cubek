//! Component test for [`UnitStridedCastMicrokernel`]: casts elements from a non-contiguous
//! strided source tensor into a contiguous row-major destination tensor.

use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::zspace::Shape;
use cubecl::zspace::metadata::Metadata;
use cubecl::{self as cubecl, cube};
use cubek_microkernel::map::unit::UnitStridedCastMicrokernel;
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::{HostData, HostDataType, TestInput};

const SEQUENCES: usize = 3;
const ROWS: usize = 5;
const HEADS: usize = 4;
const WIDTH: usize = 7;

/// One cube of one unit per element, calling [`UnitStridedCastMicrokernel::strided_cast`].
///
/// # Operands
///
/// - `src`: strided source tensor, read.
/// - `dst`: contiguous destination tensor, written.
#[cube(launch)]
fn unit_strided_cast_harness<S: Float, D: Float>(
    src: &Tensor<S>,
    dst: &mut Tensor<D>,
    #[define(S, D)] _types: [ElemType; 2],
) {
    UnitStridedCastMicrokernel::strided_cast::<S, D>(src, dst, CUBE_POS_X as usize);
}

#[test]
fn unit_strided_cast_matches_host_cast() {
    let client: Client = cubecl::test_device().client();
    let values: Vec<f32> = (0..ROWS * HEADS * WIDTH)
        .map(|i| (i % 61) as f32 - 30.0)
        .collect();
    let packed = PlainTensor::from_handle(
        TestInput::builder(client.clone(), Shape::from(vec![ROWS, HEADS, WIDTH]))
            .dtype(half::f16::elem_type_native())
            .custom(values.clone())
            .generate_without_host_data(),
    );
    let src = packed.viewed(Metadata::new(
        [1, HEADS, ROWS, WIDTH],
        [0, WIDTH, HEADS * WIDTH, 1],
    ));
    let (dst_handle, dst) = PlainTensor::empty_contiguous(
        &client,
        Shape::from(vec![1, HEADS, ROWS, WIDTH]),
        f32::elem_type_native(),
    );
    unit_strided_cast_harness::launch(
        &client,
        CubeCount::Static((HEADS * ROWS * WIDTH) as u32, 1, 1),
        CubeDim::new_single(),
        src.binding().clone().into_tensor_arg(),
        dst.binding().clone().into_tensor_arg(),
        [src.elem(), dst.elem()],
    );

    let read = HostData::from_tensor_handle(&client, dst_handle, HostDataType::F32);
    let _ = SEQUENCES;
    for h in 0..HEADS {
        for r in 0..ROWS {
            for c in 0..WIDTH {
                assert_eq!(
                    read.get_f32(&[0, h, r, c]),
                    values[(r * HEADS + h) * WIDTH + c],
                    "head {h} row {r} col {c}"
                );
            }
        }
    }
}
