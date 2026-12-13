//! Admission checks that read the caller's buffers on a device.

use crate::kernels::*;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::Shape;
use cubecl::zspace::metadata::Metadata;
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::TestInput;

/// A zeroed buffer of `shape` at `element`, contiguous.
fn zeros(client: &Client, shape: &[usize], element: ElemType) -> PlainTensor {
    PlainTensor::from_handle(
        TestInput::builder(client.clone(), Shape::from(shape.to_vec()))
            .dtype(element)
            .zeros()
            .generate_without_host_data(),
    )
}

/// The attention of one sequence's three queries of four heads over four keys of two heads, of
/// head dim eight, written into `out`, `[1, 3, 4, 8]` at whatever strides it holds.
fn attend_into(client: &Client, out: PlainTensor) -> Result<AttentionTensors, Decline> {
    let f32 = f32::elem_type_native();
    let queries = AttentionQueries::Dense {
        query: zeros(client, &[1, 4, 3, 8], f32),
        lengths: zeros(client, &[1], u32::elem_type_native()),
    };
    let kv = KvSource::new(AttentionCache::float(
        zeros(client, &[1, 2, 4, 8], f32),
        zeros(client, &[1, 2, 4, 8], f32),
    ));
    let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
    AttentionTensors::attention(client, queries, kv, scoring, out)
}

/// An output whose queries all lie at one address declines; the same output with each query a row
/// of its own is admitted.
#[test]
fn an_output_whose_cells_alias_declines() {
    let client: Client = cubecl::test_device().client();
    let out = zeros(&client, &[1, 3, 4, 8], f32::elem_type_native());
    let aliased = out.viewed(Metadata::new([1, 3, 4, 8], [96, 0, 8, 1]));

    assert_eq!(
        attend_into(&client, aliased).err(),
        Some(ATTENTION_OUTPUT_OVERLAPS)
    );
    assert!(attend_into(&client, out).is_ok());
}

/// A logsumexp whose heads and queries step one value apart declines; a contiguous one is
/// admitted.
#[test]
fn a_logsumexp_whose_cells_alias_declines() {
    let client: Client = cubecl::test_device().client();
    let f32 = f32::elem_type_native();
    let tensors = attend_into(&client, zeros(&client, &[1, 3, 4, 8], f32))
        .expect("the attention is admitted");
    let logsumexp = zeros(&client, &[1, 4, 3], f32);
    let aliased = logsumexp.viewed(Metadata::new([1, 4, 3], [12, 1, 1]));

    assert_eq!(
        tensors.clone().with_logsumexp(aliased).err(),
        Some(ATTENTION_OUTPUT_OVERLAPS)
    );
    assert!(tensors.with_logsumexp(logsumexp).is_ok());
}
