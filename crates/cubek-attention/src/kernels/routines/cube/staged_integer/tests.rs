//! Tests of the cube staged integer routine: what it prepares, its declines, and its estimate.

use super::*;
use crate::kernels::test_support::{FP8_CACHES, cached, featureless, storing_fp8};
use crate::kernels::{
    ATTENTION_PACKED_UNREAD, AllowedScoreRounding, AttentionCacheLayout, AttentionRoutineProblem,
    CubeStagedRegistersAttentionRoutine, KeyFixup, KvBitWidths, PackedLayout,
    SCORE_ROUNDING_NOT_ALLOWED,
};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::cube::CubeStagedIntegerAttentionMicrokernel;
use cubek_std::microkernel::{ArithmeticInstruction, KernelEstimate, Microkernel};
use cubek_std::routine::{Grid, Routine};
use cubek_std::{Hardware, devices};

type Prepared = Result<(CubeStagedIntegerAttentionRoutineBlueprint, Grid), Decline>;

const BF16: ElemType = ElemType::Float(FloatKind::BF16);

fn at_its_default(hw: &Hardware, problem: &AttentionRoutineProblem) -> Prepared {
    let settings = CubeStagedIntegerAttentionRoutineSettings::DEFAULT;
    CubeStagedIntegerAttentionRoutine::prepare(hw, problem, &settings)
}

/// A prompt chunk of `bf16` rows of `dim` over 8 key heads, four query heads each, that allows
/// 8-bit rows.
fn rounded(dim: usize) -> AttentionRoutineProblem {
    AttentionRoutineProblem {
        allowed_rounding: AllowedScoreRounding::EightBits,
        ..AttentionRoutineProblem::dense((1, 32, 8), (500, 8192), (dim, dim), BF16)
    }
}

/// A device whose cubes hold `kibibytes` of shared memory.
fn with_shared_memory(kibibytes: usize) -> Hardware {
    let mut hw = devices::h100();
    devices::topology(&mut hw).max_shared_memory_size = kibibytes * 1024;
    hw
}

/// What the lead of routine `R` is estimated to cost on `problem`.
fn estimated<R: Routine<Problem = AttentionRoutineProblem>>(
    hw: &Hardware,
    problem: &AttentionRoutineProblem,
) -> KernelEstimate {
    let settings = R::settings(hw).swap_remove(0);
    let (blueprint, grid) =
        R::prepare(hw, problem, &settings).unwrap_or_else(|why| panic!("{settings}: {why}"));
    let mut estimate = KernelEstimate::from(&grid);
    R::estimate(problem, &blueprint, &grid, &mut estimate);
    estimate
}

/// Every setting over a float cache and over every FP8 one, at both head dims.
#[test]
fn every_setting_prepares_where_the_rounding_is_allowed() {
    let hw = storing_fp8(devices::h100());
    let fp8 = FP8_CACHES.map(|(key, value)| AttentionRoutineProblem {
        allowed_rounding: AllowedScoreRounding::EightBits,
        ..cached(512, 8192, key, value)
    });
    for problem in [rounded(64), rounded(128)].iter().chain(&fp8) {
        for settings in CubeStagedIntegerAttentionRoutine::settings(&hw) {
            let prepared = CubeStagedIntegerAttentionRoutine::prepare(&hw, problem, &settings);
            assert!(prepared.is_ok(), "{settings}: {prepared:?}");
        }
    }
}

/// A caller that allows no rounding is declined with that for its cause, whatever the device.
#[test]
fn rounding_the_caller_does_not_allow_is_declined() {
    let exact = AttentionRoutineProblem {
        allowed_rounding: AllowedScoreRounding::None,
        ..rounded(64)
    };
    for hw in [devices::h100(), featureless(devices::h100())] {
        assert_eq!(
            at_its_default(&hw, &exact).err(),
            Some(SCORE_ROUNDING_NOT_ALLOWED)
        );
    }
}

/// The units of a plane share the keys of a row: a device lacking every feature is declined for its
/// plane operations.
#[test]
fn a_device_lacking_every_feature_is_declined_for_its_planes() {
    let lacking = featureless(devices::h100());
    assert_eq!(
        at_its_default(&lacking, &rounded(64)).err(),
        Some(Decline::PlanesUnavailable)
    );
}

/// It needs no matrix instruction.
#[test]
fn a_device_without_matrix_instructions_is_served() {
    let prepared = at_its_default(&devices::bare_h100(), &rounded(64));
    assert!(prepared.is_ok(), "{prepared:?}");
}

/// A cube holds as many planes as its shared memory leaves room for, down to one, whose stages past
/// the device's memory are declined.
#[test]
fn a_cube_holds_the_planes_its_shared_memory_has_room_for() {
    let planes = |kibibytes| {
        at_its_default(&with_shared_memory(kibibytes), &rounded(128))
            .map(|(blueprint, _)| blueprint.microkernel.layout().planes())
    };
    assert_eq!([48, 20, 16].map(planes), [Ok(4), Ok(2), Ok(1)]);
    assert!(
        matches!(planes(8), Err(Decline::SharedMemoryPastDevice { .. })),
        "{:?}",
        planes(8)
    );
}

/// The planes of a cube each hold a head of the group, as many as let whole cubes share it, and lie
/// along the queries of those where it has fewer.
#[test]
fn planes_lie_over_the_heads_of_a_group_then_along_their_queries() {
    let layout = |group: usize| {
        let problem = AttentionRoutineProblem {
            allowed_rounding: AllowedScoreRounding::EightBits,
            ..AttentionRoutineProblem::dense((1, 2 * group, 2), (500, 8192), (64, 64), BF16)
        };
        let (blueprint, _) = at_its_default(&devices::h100(), &problem).expect("it is served");
        let layout = blueprint.microkernel.layout();
        (layout.heads, layout.planes_along_queries)
    };
    let groups = [8, 4, 6, 3, 1];
    assert_eq!(groups.map(layout), [(4, 1), (4, 1), (2, 2), (1, 4), (1, 4)]);
}

/// A head dim that leaves a scale short of values is declined for it, and one whose values a plane
/// cannot cut into parts for the planes of the device.
#[test]
fn a_head_dim_no_plane_cuts_is_declined() {
    let hw = devices::h100();
    for dim in [32, 64, 128, 256] {
        assert!(at_its_default(&hw, &rounded(dim)).is_ok(), "{dim}");
    }
    let why = |dim| match at_its_default(&hw, &rounded(dim)) {
        Err(Decline::Unserved { why }) => why,
        other => panic!("{dim}: {other:?}"),
    };
    for dim in [16, 40, 48] {
        assert!(why(dim).contains("the head dim is no multiple of"), "{dim}");
    }
    for dim in [96, 512] {
        assert_eq!(why(dim), CubeStagedIntegerAttentionMicrokernel::DECLINE);
    }
}

#[test]
fn a_packed_cache_is_declined() {
    let bits = KvBitWidths {
        key_bits: 4,
        value_bits: 4,
    };
    let fixup = KeyFixup::RoundOnly;
    let packed = AttentionRoutineProblem {
        cache: AttentionCacheLayout::Packed(PackedLayout { bits, fixup }),
        ..rounded(64)
    };
    assert_eq!(
        at_its_default(&devices::h100(), &packed).err(),
        Some(ATTENTION_PACKED_UNREAD)
    );
}

/// Its scores are priced as packed dots and its values as vector arithmetic.
#[test]
fn its_estimate_prices_the_scores_apart_from_the_values() {
    let wide_values = AttentionRoutineProblem {
        value_dim_count: 128,
        ..rounded(64)
    };
    let estimate = estimated::<CubeStagedIntegerAttentionRoutine>(&devices::h100(), &wide_values);
    assert_eq!(
        estimate.work.map(|work| work.instruction),
        Some(ArithmeticInstruction::PackedDotAndVector {
            packed_dot_count: 64,
            vector_count: 128,
        })
    );
}

/// Where packed dots run no faster than vector arithmetic it is predicted no faster than the exact
/// kernel of the same shape: it computes as much, and moves as much through either memory.
#[test]
fn it_is_estimated_to_save_nothing_but_the_rate_of_its_scores() {
    let hw = storing_fp8(devices::bare_h100());
    // Whole boxes of both kernels, so that neither covers cells past the queries' end.
    for problem in [rounded(64), rounded(128)].map(|problem| AttentionRoutineProblem {
        query_count: 480,
        ..problem
    }) {
        let [integer, exact] = [
            estimated::<CubeStagedIntegerAttentionRoutine>(&hw, &problem),
            estimated::<CubeStagedRegistersAttentionRoutine>(&hw, &problem),
        ]
        .map(|estimate| {
            let cubes = estimate.cubes.expect("a static grid") as f64;
            let staging = estimate.staging.expect("a staged launch");
            let read: u64 = staging.reads.iter().map(|stream| stream.bytes).sum();
            let staged = staging.shared_reads + staging.shared_writes;
            [staging.operations, read as f64, staged as f64].map(|count| cubes * count)
        });
        for (integer, exact) in integer.into_iter().zip(exact) {
            assert!(integer >= exact, "{integer} < {exact}");
        }
    }
}
