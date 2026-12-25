//! Tests of the cube staged registers routine: what it prepares, and its declines.

use super::*;
use crate::kernels::test_support::{FP8_CACHES, cached, featureless, problems, qwen, storing_fp8};
use crate::kernels::{
    AttentionCacheLayout, AttentionRoutineProblem, KeyFixup, KvBitWidths, PackedLayout,
    STAGED_FIXUP_UNREAD,
};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::cube::CubeStagedRegistersAttentionMicrokernelSettings;
use cubek_std::routine::{Grid, Routine};
use cubek_std::{Hardware, devices};

type Prepared = Result<(CubeStagedRegistersAttentionRoutineBlueprint, Grid), Decline>;

const BF16: ElemType = ElemType::Float(FloatKind::BF16);

fn at_its_default(hw: &Hardware, problem: &AttentionRoutineProblem) -> Prepared {
    let settings = CubeStagedRegistersAttentionRoutineSettings::DEFAULT;
    CubeStagedRegistersAttentionRoutine::prepare(hw, problem, &settings)
}

/// A device whose cubes hold `kibibytes` of shared memory.
fn with_shared_memory(kibibytes: usize) -> Hardware {
    let mut hw = devices::h100();
    devices::topology(&mut hw).max_shared_memory_size = kibibytes * 1024;
    hw
}

/// It reads no feature: a device lacking every one runs each setting as the device that has them
/// does, over a float cache and, where it stores the codes, over every FP8 one.
#[test]
fn every_setting_prepares_lacking_every_feature() {
    let full = storing_fp8(devices::h100());
    let lacking = featureless(full.clone());
    let fp8 = FP8_CACHES.map(|(key, value)| cached(512, 8192, key, value));
    for problem in problems().iter().chain(&fp8) {
        for settings in CubeStagedRegistersAttentionRoutine::settings(&full) {
            let [with, without] = [&full, &lacking].map(|hw| {
                CubeStagedRegistersAttentionRoutine::prepare(hw, problem, &settings)
                    .unwrap_or_else(|why| panic!("{settings}: {why}"))
                    .0
            });
            assert_eq!(with, without, "{settings}");
        }
    }
}

/// A device whose cubes hold too few units for a box refuses it as unserved.
#[test]
fn a_device_too_small_for_a_box_declines_it() {
    let on_cpu = at_its_default(&devices::cpu_12(), &qwen(512, 8192));
    assert!(
        matches!(on_cpu, Err(ref why) if !why.is_broken()),
        "{on_cpu:?}"
    );
}

/// A cube holds as many heads as its shared memory leaves room for, down to one.
#[test]
fn a_cube_holds_the_heads_its_shared_memory_has_room_for() {
    let problem = AttentionRoutineProblem::dense((1, 32, 8), (512, 8192), (64, 64), BF16);
    for (kibibytes, heads) in [(48, 4), (32, 2), (20, 1)] {
        let hw = with_shared_memory(kibibytes);
        let (blueprint, _) =
            at_its_default(&hw, &problem).unwrap_or_else(|why| panic!("{kibibytes} KiB: {why}"));
        assert_eq!(
            blueprint.microkernel.layout().heads,
            heads,
            "{kibibytes} KiB"
        );
    }
}

/// A cube of one head whose stages take more shared memory than the device gives is refused, and
/// the shorter stages run in the same room.
#[test]
fn stages_past_the_shared_memory_are_declined() {
    let hw = with_shared_memory(12);
    let problem = AttentionRoutineProblem::dense((1, 32, 8), (512, 8192), (64, 64), BF16);
    let default = at_its_default(&hw, &problem);
    assert!(
        matches!(default, Err(Decline::SharedMemoryPastDevice { .. })),
        "{default:?}"
    );
    let short = CubeStagedRegistersAttentionRoutineSettings {
        microkernel: CubeStagedRegistersAttentionMicrokernelSettings::SHORT_STAGES,
        ..CubeStagedRegistersAttentionRoutineSettings::DEFAULT
    };
    let short = CubeStagedRegistersAttentionRoutine::prepare(&hw, &problem, &short);
    assert!(short.is_ok(), "{short:?}");
}

/// A packed cache whose keys carry the fix-up needs a second projection of the query no stage
/// reads; the same cache without it is served.
#[test]
fn only_the_fix_up_of_a_packed_cache_is_declined() {
    let packed = |fixup| {
        let bits = KvBitWidths {
            key_bits: 4,
            value_bits: 4,
        };
        AttentionRoutineProblem {
            cache: AttentionCacheLayout::Packed(PackedLayout { bits, fixup }),
            ..cached(512, 8192, BF16, BF16)
        }
    };
    let hw = devices::h100();
    assert_eq!(
        at_its_default(&hw, &packed(KeyFixup::Qjl)).err(),
        Some(STAGED_FIXUP_UNREAD)
    );
    let round_only = at_its_default(&hw, &packed(KeyFixup::RoundOnly));
    assert!(round_only.is_ok(), "{round_only:?}");
}
