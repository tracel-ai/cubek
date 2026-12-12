//! Integration tests for non-zero buffer `offset_start` slices and the pinned atomic hypercube
//! end to end through [`Reduce`].

use cubecl::{
    prelude::*,
    std::tensor::TensorHandle,
    zspace::{Shape, Strides},
};
use cubek_reduce::{Reduce, ReduceElements, ReduceOperation};
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker};

use crate::reduce::it::test_case::{
    HYPERCUBE_ATOMIC, Op, RULE, ReduceScopeChecker, TestCase, is_the_references, ran,
};

/// Slices past the start of a backing buffer by the smallest legal non-zero device offset (one f32
/// on byte-aligned devices, `memory.alignment` on storage-aligned runtimes such as wgpu) and
/// verifies the reduction reads from the sliced start without shifting elements.
#[test]
fn reduces_an_offset_slice_accurately() {
    const ROW_COUNT: usize = 4;
    const ROW_VALUE_COUNT: usize = 16;
    let client = cubecl::test_device().client();
    let f32_dtype = f32::elem_type_native();
    let elem_bytes = size_of::<f32>();
    let offset_bytes = (client.properties().memory.alignment as usize)
        .max(elem_bytes)
        .next_multiple_of(elem_bytes);
    let offset_elems = offset_bytes / elem_bytes;

    let total_backing = offset_elems + ROW_COUNT * ROW_VALUE_COUNT;
    let backing_values: Vec<f32> = (0..total_backing).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let backing_handle = client.create_from_slice(f32::as_bytes(&backing_values));
    let sliced_handle = backing_handle.offset_start(offset_bytes as u64);

    let input =
        TensorHandle::new_contiguous([ROW_COUNT, ROW_VALUE_COUNT], sliced_handle, f32_dtype);
    let out = TensorHandle::empty(&client, [ROW_COUNT, 1], f32_dtype);

    let launched = Reduce::new(RULE).execute(
        &client,
        input.binding(),
        out.clone().binding(),
        1,
        ReduceOperation::Sum,
        ReduceElements::for_operation(ReduceOperation::Sum, f32_dtype, None),
    );
    if !ran(launched) {
        return;
    }

    let expected_input = HostData::row_major(
        HostDataVec::F32(backing_values[offset_elems..].to_vec()),
        Shape::new([ROW_COUNT, ROW_VALUE_COUNT]),
    );
    is_the_references(
        &client,
        out,
        HostDataType::F32,
        &expected_input,
        1,
        ReduceOperation::Sum,
    );
}

/// Exercises the pinned atomic hypercube through the top-level [`Reduce`] facade.
#[test]
fn pinned_atomic_hypercube_sums_long_rows() {
    ReduceScopeChecker.check([TestCase::new::<f32>(
        Shape::new([3, 9000]),
        Strides::new(&[9000, 1]),
        1,
        HYPERCUBE_ATOMIC,
    )
    .reduced_by(Op::Sum)]);
}
