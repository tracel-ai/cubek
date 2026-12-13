//! The devices and problems the host-side tests run against.

use crate::kernels::{
    AttentionKey, AttentionKeyElements, AttentionQueries, AttentionRoutineProblem,
    AttentionScoring, AttentionTensors, AttentionVisibility, AttentionWorkspace, KvSource,
    QueryDimension, QueryLayout, QueryPlacement, ScoreScale,
};
use crate::{Attention, AttentionStrategy};
use cubecl::client::Client;
use cubecl::features::{MmaConfig, TypeUsage};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::AttentionOperands;
use cubek_std::Hardware;
use cubek_std::devices;
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::{HostData, HostDataType};

/// `hw` offering the square `edge`-wide instruction for `f16`, `bf16` and `f32` operands summed in
/// `f32`.
pub(crate) fn offering(hw: Hardware, edge: u32) -> Hardware {
    let square = |element| MmaConfig {
        a_type: element,
        b_type: element,
        cd_type: ElemType::Float(FloatKind::F32),
        m: edge,
        n: edge,
        k: edge,
    };
    devices::offering_cmma(
        hw,
        [
            square(ElemType::Float(FloatKind::F16)),
            square(ElemType::Float(FloatKind::BF16)),
            square(ElemType::Float(FloatKind::F32)),
        ],
    )
}

/// Qwen3-8B's attention at `f16`, 32 heads over 8 of 128: `queries` positions over `keys`, causal
/// past one position.
pub(crate) fn qwen(queries: usize, keys: usize) -> AttentionRoutineProblem {
    AttentionRoutineProblem::try_from(&qwen_key(queries, keys)).expect("an even group")
}

/// A problem of `f16` queries over a cache whose keys are stored as `key` and values as `value`.
pub(crate) fn cached(
    queries: usize,
    keys: usize,
    key: ElemType,
    value: ElemType,
) -> AttentionRoutineProblem {
    let f16 = qwen(queries, keys);
    AttentionRoutineProblem {
        elements: AttentionOperands {
            key,
            value,
            ..f16.elements
        },
        ..f16
    }
}

/// An RTX PRO 6000 offering the manual `mma`'s 16-bit forms and its `e4m3` one, which serves the
/// score and the value alike.
pub(crate) fn offering_fp8() -> Hardware {
    let (f16, f32, e4m3) = (
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::E4M3),
    );
    let form = |a, k| MmaConfig {
        a_type: a,
        b_type: a,
        cd_type: f32,
        m: 16,
        n: 8,
        k,
    };
    storing_fp8(devices::offering_mma(
        devices::rtx_pro_6000(),
        [form(f16, 8), form(f16, 16), form(e4m3, 32)],
    ))
}

/// `hw` storing `e4m3` values and converting them, as a device whose runtime runs FP8 does.
pub(crate) fn storing_fp8(mut hw: Hardware) -> Hardware {
    devices::features(&mut hw).types.elem.insert(
        ElemType::Float(FloatKind::E4M3),
        TypeUsage::Buffer | TypeUsage::Conversion,
    );
    hw
}

/// The key of [`qwen`]'s attention: `queries` positions over `keys`, no mask and no workspace.
pub(crate) fn qwen_key(queries: usize, keys: usize) -> AttentionKey {
    let f16 = ElemType::Float(FloatKind::F16);
    let visibility = AttentionVisibility::new(queries > 1, None, QueryPlacement::Last);
    AttentionKey::new(
        AttentionKeyElements::one(f16),
        32,
        8,
        128,
        128,
        queries,
        keys,
        1,
        visibility,
        ScoreScale::Standard,
        None,
        false,
        QueryLayout::Dense {
            dimension: QueryDimension::new(queries, visibility),
        },
        false,
    )
}

/// A buffer for the output of `queries` over values of `value_dim` elements, at the query's
/// element: `[b, q, h, dv]`, or `[Σ q_b, h, dv]` where the queries lie end to end. A query of
/// another rank gets a buffer of one value, which its admission declines before reading.
pub(crate) fn output_for(
    client: &Client,
    queries: &AttentionQueries,
    value_dim: usize,
) -> (TensorHandle, PlainTensor) {
    let query = match queries {
        AttentionQueries::Dense { query, .. } | AttentionQueries::Packed { query, .. } => query,
    };
    let shape = match (queries, query.shape().as_slice()) {
        (AttentionQueries::Dense { .. }, &[batch, heads, positions, _]) => {
            vec![batch, positions, heads, value_dim]
        }
        (AttentionQueries::Packed { .. }, &[total, heads, _]) => vec![total, heads, value_dim],
        _ => vec![1],
    };
    PlainTensor::empty_contiguous(client, shape.into(), query.elem())
}

/// The tensors of `queries` over `kv`, scored as `scoring` says, written into a buffer of their
/// own ([`output_for`]), and that buffer.
///
/// # Errors
///
/// As [`AttentionTensors::attention`].
pub(crate) fn attention_into(
    client: &Client,
    queries: AttentionQueries,
    kv: KvSource,
    scoring: AttentionScoring,
) -> Result<(AttentionTensors, TensorHandle), Decline> {
    let (handle, out) = output_for(client, &queries, kv.val_dim());
    let tensors = AttentionTensors::attention(client, queries, kv, scoring, out)?;
    Ok((tensors, handle))
}

/// The attention `tensors` state, run as `strategy` says on a workspace that covers it.
///
/// # Errors
///
/// As [`Attention::execute`].
pub(crate) fn execute(
    strategy: AttentionStrategy,
    tensors: AttentionTensors,
) -> Result<(), Decline> {
    let attention = Attention::new(strategy);
    let bytes = attention.workspace_bytes(&tensors);
    let workspace = AttentionWorkspace::allocate(tensors.client(), bytes);
    attention.execute(&tensors.with_workspace(workspace))
}

/// What `strategy` writes for the attention of `queries` over `kv`, scored as `scoring` says,
/// read back as `f32`.
///
/// # Errors
///
/// As [`execute`].
///
/// # Panics
///
/// Where the operands state no attention: a case's tensors are verified.
pub(crate) fn written(
    client: &Client,
    strategy: AttentionStrategy,
    queries: AttentionQueries,
    kv: KvSource,
    scoring: AttentionScoring,
) -> Result<HostData, Decline> {
    let (tensors, out) =
        attention_into(client, queries, kv, scoring).expect("the case's tensors are verified");
    execute(strategy, tensors)?;
    Ok(HostData::from_tensor_handle(client, out, HostDataType::F32))
}
