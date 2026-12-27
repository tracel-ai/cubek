//! The devices, problems and buffers the crate's tests run against.

use crate::kernels::{
    AttentionKey, AttentionKeyElements, AttentionQueries, AttentionRoutine,
    AttentionRoutineProblem, AttentionScoring, AttentionTensors, AttentionVisibility,
    AttentionWorkspace, KvSource, QueryDimension, QueryLayout, QueryPlacement, ScoreScale,
};
use crate::{Attention, AttentionStrategy};
use cubecl::client::Client;
use cubecl::features::{MmaConfig, TypeUsage};
use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};
use cubecl::ir::{FloatKind, TargetProperties};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::Shape;
use cubek_microkernel::attention::{AttentionMicrokernel, AttentionOperands, Q, S};
use cubek_std::Hardware;
use cubek_std::devices;
use cubek_std::routine::Routine;
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::{HostData, HostDataType, TestInput, TestOutcome, ValidationResult};
use std::collections::BTreeSet;

/// `hw` whose only matrix instruction is the square `edge`-wide one of the fragment API, for `f16`,
/// `bf16` and `f32` operands summed in `f32`.
pub fn offering(hw: Hardware, edge: u32) -> Hardware {
    let square = |element| MmaConfig {
        a_type: element,
        b_type: element,
        cd_type: ElemType::Float(FloatKind::F32),
        m: edge,
        n: edge,
        k: edge,
    };
    devices::offering_cmma(
        devices::without_matrix_instructions(hw),
        [
            square(ElemType::Float(FloatKind::F16)),
            square(ElemType::Float(FloatKind::BF16)),
            square(ElemType::Float(FloatKind::F32)),
        ],
    )
}

/// Qwen3-8B's attention at `f16`, 32 heads over 8 of 128: `queries` positions over `keys`, causal
/// past one position.
pub fn qwen(queries: usize, keys: usize) -> AttentionRoutineProblem {
    AttentionRoutineProblem::try_from(&qwen_key(queries, keys)).expect("an even group")
}

/// A problem of `f16` queries over a cache whose keys are stored as `key` and values as `value`.
pub fn cached(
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

/// The manual `mma`'s `16 × 8 × k` form for `element` operands, summed in `f32`.
pub fn manual_mma(element: ElemType, k: u32) -> MmaConfig {
    MmaConfig {
        a_type: element,
        b_type: element,
        cd_type: ElemType::Float(FloatKind::F32),
        m: 16,
        n: 8,
        k,
    }
}

/// An RTX PRO 6000 whose only matrix instructions are the manual `mma`'s 16-bit forms and its
/// `e4m3` one, which serves the score and the value alike, with CUDA's unbounded vector size
/// (`load_width = 128` caps each element to its 128-bit load ceiling).
pub fn offering_fp8() -> Hardware {
    let (f16, e4m3) = (
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::E4M3),
    );
    let mut hw = storing_fp8(devices::offering_mma(
        devices::without_matrix_instructions(devices::rtx_pro_6000()),
        [
            manual_mma(f16, 8),
            manual_mma(f16, 16),
            manual_mma(e4m3, 32),
        ],
    ));
    devices::topology(&mut hw).max_vector_size = usize::MAX;
    hw
}

/// `hw` lacking every feature an attention routine reads: no planes, no stores reaching other
/// cubes within a launch, no atomics, no matrix instruction and no copy engine.
pub fn featureless(hw: Hardware) -> Hardware {
    let mut hw = devices::without_matrix_instructions(devices::lacking_every_feature(hw));
    devices::features(&mut hw).copy_async = false;
    devices::features(&mut hw).matmul.ldmatrix_forms.clear();
    hw
}

/// A decode step, a prompt whose queries divide nothing, a wide group over a long cache, and a
/// head dim of 128 in `f32`, the widest the leads are checked at.
pub fn problems() -> [AttentionRoutineProblem; 4] {
    let (f16, f32) = (
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::F32),
    );
    [
        AttentionRoutineProblem::dense((1, 32, 8), (1, 2048), (128, 128), f16),
        AttentionRoutineProblem::dense((2, 8, 2), (37, 300), (64, 64), f16),
        AttentionRoutineProblem::dense((1, 16, 1), (512, 4096), (128, 128), f16),
        AttentionRoutineProblem::dense((1, 8, 2), (64, 256), (128, 128), f32),
    ]
}

/// The caches an FP8 setting stores, keys and values: `e4m3` keys, `e4m3` values, and both.
pub const FP8_CACHES: [(ElemType, ElemType); 3] = {
    let (f16, e4m3) = (
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::E4M3),
    );
    [(e4m3, f16), (f16, e4m3), (e4m3, e4m3)]
};

/// Whether any setting `R` lists prepares for `problem` on `hw`.
pub fn prepares<R: Routine<Problem = AttentionRoutineProblem>>(
    hw: &Hardware,
    problem: &AttentionRoutineProblem,
) -> bool {
    R::settings(hw)
        .iter()
        .any(|settings| R::prepare(hw, problem, settings).is_ok())
}

/// The keys a step covers and the query positions a cube's box holds, at every setting `R` lists
/// that prepares for `problem` on `hw`.
pub fn reach<M: AttentionMicrokernel, SM, R: AttentionRoutine<M, SM>>(
    hw: &Hardware,
    problem: &AttentionRoutineProblem,
) -> (BTreeSet<usize>, BTreeSet<usize>) {
    let (mut steps, mut queries) = (BTreeSet::new(), BTreeSet::new());
    for settings in R::settings(hw) {
        if let Ok((blueprint, _)) = R::prepare(hw, problem, &settings) {
            steps.insert(blueprint.partitioning.stage().extent(S));
            queries.insert(blueprint.partitioning.cube_space().extent(Q));
        }
    }
    (steps, queries)
}

/// `hw` storing `e4m3` values and converting them, as a device whose runtime runs FP8 does.
pub fn storing_fp8(mut hw: Hardware) -> Hardware {
    devices::features(&mut hw).types.elem.insert(
        ElemType::Float(FloatKind::E4M3),
        TypeUsage::Buffer | TypeUsage::Conversion,
    );
    hw
}

/// The key of [`qwen`]'s attention: `queries` positions over `keys`, no mask and no workspace.
pub fn qwen_key(queries: usize, keys: usize) -> AttentionKey {
    let f16 = ElemType::Float(FloatKind::F16);
    let visibility = AttentionVisibility::new(queries > 1, None, QueryPlacement::Last);
    let biased = false;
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
        biased,
        QueryLayout::Dense {
            dimension: QueryDimension::new(queries, visibility),
        },
        false,
    )
}

/// A buffer for the output of `queries` over values of `value_dim` elements, at the query's
/// element: `[b, q, h, dv]`, or `[Σ q_b, h, dv]` where the queries lie end to end. A query of
/// another rank gets a buffer of one value, which its admission declines before reading.
pub fn output_for(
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
pub fn attention_into(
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
pub fn execute(strategy: AttentionStrategy, tensors: AttentionTensors) -> Result<(), Decline> {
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
pub fn written(
    client: &Client,
    strategy: AttentionStrategy,
    queries: AttentionQueries,
    kv: KvSource,
    scoring: AttentionScoring,
) -> Result<HostData, Decline> {
    written_with(client, strategy, queries, kv, scoring, |tensors| tensors)
}

/// [`written`], over the tensors as `attach` leaves them.
///
/// # Errors
///
/// As [`written`].
///
/// # Panics
///
/// As [`written`].
pub fn written_with(
    client: &Client,
    strategy: AttentionStrategy,
    queries: AttentionQueries,
    kv: KvSource,
    scoring: AttentionScoring,
    attach: impl FnOnce(AttentionTensors) -> AttentionTensors,
) -> Result<HostData, Decline> {
    let (tensors, out) =
        attention_into(client, queries, kv, scoring).expect("the case's tensors are verified");
    execute(strategy, attach(tensors))?;
    Ok(HostData::from_tensor_handle(client, out, HostDataType::F32))
}

/// A zeroed buffer of `shape` at `element` on the test device, contiguous.
pub fn zeros(shape: &[usize], element: ElemType) -> PlainTensor {
    let client: Client = cubecl::test_device().client();
    PlainTensor::from_handle(
        TestInput::builder(client, Shape::from(shape.to_vec()))
            .dtype(element)
            .zeros()
            .generate_without_host_data(),
    )
}

/// A buffer of `shape` at `element` on the test device holding `values` in row-major order.
pub fn holding(shape: &[usize], element: ElemType, values: Vec<f32>) -> PlainTensor {
    let client: Client = cubecl::test_device().client();
    PlainTensor::from_handle(
        TestInput::builder(client, Shape::from(shape.to_vec()))
            .dtype(element)
            .custom(values)
            .generate_without_host_data(),
    )
}

/// `f32` values of `shape` drawn uniformly from `[-1, 1)` under `seed`, on the test device.
pub fn random(shape: &[usize], seed: u64) -> PlainTensor {
    let client: Client = cubecl::test_device().client();
    PlainTensor::from_handle(
        TestInput::builder(client, Shape::from(shape.to_vec()))
            .dtype(f32::elem_type_native())
            .uniform(seed, -1.0, 1.0)
            .generate_without_host_data(),
    )
}

/// Each of `launches` on each of `cases`, `attend` writing the attention of its operands with a
/// value past its range where told so, against the same within range. A launch that declines
/// on this device is a skip, and a broken one fails.
pub fn assert_past_reads_as_within<C: core::fmt::Debug + Copy>(
    launches: &[(String, AttentionStrategy)],
    cases: &[C],
    attend: impl Fn(AttentionStrategy, C, bool) -> Result<HostData, Decline>,
) {
    let (mut wrong, mut declined) = (Vec::new(), Vec::new());
    for (name, launch) in launches {
        for &case in cases {
            let case_name = format!("{name}, {case:?}");
            match (attend(*launch, case, false), attend(*launch, case, true)) {
                (Ok(expected), Ok(actual)) => {
                    let checked = cubek_test_utils::assert_equals_approx(&actual, &expected, 1e-4);
                    if !matches!(checked, ValidationResult::Pass) {
                        wrong.push(format!("{case_name}: {checked:?}"));
                    }
                }
                (Err(decline), _) | (_, Err(decline)) => declined.push((case_name, decline)),
            }
        }
    }
    let broken: Vec<_> = declined.iter().filter(|(_, why)| why.is_broken()).collect();
    assert!(broken.is_empty(), "{broken:#?}");
    assert!(wrong.is_empty(), "{wrong:#?}");
    for (case, why) in declined {
        TestOutcome::refused(&case, &why).enforce();
    }
}

/// A 64 KiB shared-memory device offering 16×16×{16, 32} `f16` and `e4m3` CMMA and manual MMA
/// under RDNA4 WMMA target properties.
pub fn manual_mma_64k_lds() -> Hardware {
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const SHARED_MEMORY_BYTES: usize = 64 * 1024;
    let squares = [F16, E4M3].map(|element| {
        [16, 32].map(|k| MmaConfig {
            a_type: element,
            b_type: element,
            cd_type: F32,
            m: 16,
            n: 16,
            k,
        })
    });
    let squares = squares.as_flattened();
    let hw = devices::offering_cmma(devices::bare_h100(), squares.to_vec());
    let mut hw = storing_fp8(devices::offering_mma(hw, squares.to_vec()));
    devices::topology(&mut hw).max_shared_memory_size = SHARED_MEMORY_BYTES;
    let target = TargetProperties {
        mma: AmdMatrixCore::Wmma(AmdWmma::Rdna4).mma_properties(),
    };
    Hardware::new(hw.properties, &target)
}

/// [`manual_mma_64k_lds`] extended with `16×16×{16, 32}` `bf16` manual MMA configurations.
pub fn manual_mma_64k_lds_with_bf16() -> Hardware {
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    let hw = manual_mma_64k_lds();
    let mut mma = hw.properties.features.matmul.mma.clone();
    mma.extend([16, 32].map(|k| MmaConfig {
        a_type: BF16,
        b_type: BF16,
        cd_type: F32,
        m: 16,
        n: 16,
        k,
    }));
    devices::offering_mma(hw, mma)
}

/// A CubeCL IR expansion launcher and builder configured for `hw` at `cube_dim`.
pub fn expansion_scope(
    hw: &Hardware,
    cube_dim: cubecl::CubeDim,
) -> (KernelLauncher, KernelBuilder) {
    use cubecl::ir::{AddressType, settings};
    let ks = KernelSettings::new(
        settings::Dim3::new_3d(cube_dim.x, cube_dim.y, cube_dim.z),
        settings::ExecutionMode::Checked,
        AddressType::U32,
    );
    let launcher = KernelLauncher::new(ks.clone());
    let builder = KernelBuilder::new(ks);
    builder.scope.device_properties(hw.properties.clone());
    builder.scope.state_mut().target_properties = (*hw.target).clone();
    (launcher, builder)
}

/// Six query heads sharing one key head at head dim 256 over an `e4m3` KV cache with 8 queries
/// and 4096 keys.
pub fn fp8_verify_head_dim_256() -> AttentionRoutineProblem {
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    let heads = (1, 6, 1);
    let positions = (8, 4096);
    let dims = (256, 256);
    let mut problem = AttentionRoutineProblem::dense(heads, positions, dims, F16);
    problem.elements.key = E4M3;
    problem.elements.value = E4M3;
    problem
}
