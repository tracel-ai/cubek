//! The query conversion microkernel and routine on a device, against the host's cast.

use super::*;
use crate::kernels::AttentionWorkspaceBytes;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::zspace::Shape;
use cubecl::zspace::metadata::Metadata;
use cubecl::{self as cubecl, cube};
use cubek_std::Hardware;
use cubek_std::routine::Routine;
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::{HostData, HostDataType, TestInput};

/// Three sequences of five queries packed end to end, four heads of seven.
const SEQUENCES: usize = 3;
const QUERIES: usize = 5;
const HEADS: usize = 4;
const HEAD: usize = 7;

/// The stored values, `[Σq, h, d]` row after row, each exact in `f16`.
fn values() -> Vec<f32> {
    (0..QUERIES * HEADS * HEAD)
        .map(|i| (i % 61) as f32 - 30.)
        .collect()
}

/// The packed `f16` queries viewed once a sequence, `[sequences, h, Σq, d]`, the sequences at
/// stride zero.
fn query(client: &Client) -> PlainTensor {
    let packed = PlainTensor::from_handle(
        TestInput::builder(client.clone(), Shape::from(vec![QUERIES, HEADS, HEAD]))
            .dtype(half::f16::elem_type_native())
            .custom(values())
            .generate_without_host_data(),
    );
    packed.viewed(Metadata::new(
        [SEQUENCES, HEADS, QUERIES, HEAD],
        [0, HEAD, HEADS * HEAD, 1],
    ))
}

/// Every value of `converted`, read once a sequence through its view, is its stored one.
fn assert_cast(client: &Client, converted: &PlainTensor) {
    let read =
        cubecl::std::tensor::into_contiguous(client, converted.binding().clone(), converted.elem());
    let read = HostData::from_tensor_handle(client, read, HostDataType::F32);
    let data = values();
    for sequence in 0..SEQUENCES {
        for h in 0..HEADS {
            for q in 0..QUERIES {
                for c in 0..HEAD {
                    assert_eq!(
                        read.get_f32(&[sequence, h, q, c]),
                        data[(q * HEADS + h) * HEAD + c],
                        "sequence {sequence} head {h} query {q} [{c}]"
                    );
                }
            }
        }
    }
}

/// One cube of one unit an element, each calling the microkernel alone.
#[cube(launch)]
fn convert_harness<S: Float, D: Float>(
    src: &Tensor<S>,
    dst: &mut Tensor<D>,
    #[define(S, D)] _types: [ElemType; 2],
) {
    UnitConvertQueryMicrokernel::convert::<S, D>(src, dst, CUBE_POS_X as usize);
}

#[test]
fn a_converted_element_is_its_host_cast() {
    let client: Client = cubecl::test_device().client();
    let query = query(&client);
    let problem = UnitConvertQueryAttentionProblem {
        element_count: QUERIES * HEADS * HEAD,
        stored: query.elem(),
        served: f32::elem_type_native(),
        workspace: None,
    };
    let bytes = problem.workspace_bytes().query_bytes as usize;
    let converted =
        UnitConvertQueryAttentionRoutine::converted_view(&client.empty(bytes), &query, &problem);
    let distinct = [1, HEADS, QUERIES, HEAD];
    let source = query.viewed(Metadata::new(distinct, query.binding().strides.clone()));
    let written = converted.viewed(Metadata::new(distinct, converted.binding().strides.clone()));
    convert_harness::launch(
        &client,
        CubeCount::Static((HEADS * QUERIES * HEAD) as u32, 1, 1),
        CubeDim::new_single(),
        source.binding().clone().into_tensor_arg(),
        written.binding().clone().into_tensor_arg(),
        [source.elem(), written.elem()],
    );

    assert_cast(&client, &converted);
}

/// Queries packed end to end and viewed once a sequence convert into a buffer of the packed
/// queries' size, never one copy a sequence, and read back through the same stride-zero batch.
#[test]
fn a_converted_query_is_its_host_cast() {
    let client: Client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let query = query(&client);
    let f32 = f32::elem_type_native();
    let problem = UnitConvertQueryAttentionProblem {
        element_count: UnitConvertQueryAttentionRoutine::distinct_element_count(&query),
        stored: query.elem(),
        served: f32,
        workspace: Some(AttentionWorkspaceBytes::UNBOUNDED),
    };
    let bytes = problem.workspace_bytes().query_bytes;
    let converted = UnitConvertQueryAttentionRoutine::converted_view(
        &client.empty(bytes as usize),
        &query,
        &problem,
    );
    let launch = UnitConvertQueryAttentionRoutine::prepare_first_served(&hw, &problem)
        .expect("the conversion should prepare on any device");
    let convert =
        UnitConvertQueryAttentionRoutine::bind(&client, &problem, &launch, &query, &converted)
            .expect("the device should spawn the grid it was prepared for");

    convert();

    assert_eq!(converted.binding().handle.size_in_used(), bytes);
    assert_eq!(converted.binding().strides[0], 0);
    assert_cast(&client, &converted);
}
