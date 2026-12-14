//! The devices and problems the family's host-side tests run against.

use crate::kernels::{
    AttentionKey, AttentionKeyElements, AttentionRoutineProblem, AttentionVisibility,
    QueryPlacement, ScoreScale,
};
use cubecl::features::MmaConfig;
use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};
use cubecl::ir::{ElemType, FloatKind, TargetProperties};
use cubek_std::Hardware;
use cubek_std::devices;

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
    let f16 = ElemType::Float(FloatKind::F16);
    let visibility = AttentionVisibility::new(queries > 1, None, QueryPlacement::Last);
    let key = AttentionKey::new(
        AttentionKeyElements::one(f16),
        32,
        8,
        128,
        queries,
        keys,
        1,
        visibility,
        ScoreScale::standard(128),
        None,
        false,
        false,
    );
    AttentionRoutineProblem::try_from(&key).expect("an even group")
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
    let hw = devices::offering_cmma(devices::h100(), squares.to_vec());
    let mut hw = devices::offering_mma(hw, squares.to_vec());
    devices::topology(&mut hw).max_shared_memory_size = SHARED_MEMORY_BYTES;
    let target = TargetProperties {
        mma: AmdMatrixCore::Wmma(AmdWmma::Rdna4).mma_properties(),
    };
    Hardware::new(hw.properties, &target)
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
