//! Every strategy's steps for every kind of call, against the record kept in `plans.txt`.

use super::*;
use crate::AttentionStrategy;
use crate::kernels::{
    AttentionKernel, AttentionRace, AttentionRoutineSettings, CubeShuffleAttentionRoutineSettings,
    CubeStagedAttentionRoutineSettings, CubeStagedIntegerAttentionRoutineSettings,
    CubeStagedRegistersAttentionRoutineSettings, HypercubeFragmentPartialAttentionRoutineSettings,
    HypercubeLastArrivalFragmentAttentionRoutineSettings,
    HypercubeLastArrivalShuffleAttentionRoutineSettings,
    HypercubeShufflePartialAttentionRoutineSettings,
    HypercubeStreamFragmentAttentionRoutineSettings, UnitAttentionRoutineSettings,
};

const RACES: [(&str, AttentionRace); 2] = [
    ("one query", AttentionRace::OneQuery),
    ("many queries", AttentionRace::ManyQueries),
];
const CACHES: [(&str, CacheKind); 2] = [("float", CacheKind::Float), ("packed", CacheKind::Packed)];

/// Every strategy: the heuristic, every kernel pinned, and every kernel at its default.
fn strategies() -> Vec<AttentionStrategy> {
    let pins = AttentionKernel::ALL.map(AttentionStrategy::Specific);
    let defaults: [AttentionRoutineSettings; 10] = [
        UnitAttentionRoutineSettings::DEFAULT.into(),
        CubeStagedAttentionRoutineSettings::DEFAULT.into(),
        CubeStagedIntegerAttentionRoutineSettings::DEFAULT.into(),
        CubeStagedRegistersAttentionRoutineSettings::DEFAULT.into(),
        CubeShuffleAttentionRoutineSettings::DEFAULT.into(),
        AttentionRoutineSettings::HypercubeLastArrivalShuffle(
            HypercubeLastArrivalShuffleAttentionRoutineSettings::DEFAULT,
        ),
        AttentionRoutineSettings::HypercubeShufflePartial(
            HypercubeShufflePartialAttentionRoutineSettings::DEFAULT,
        ),
        HypercubeLastArrivalFragmentAttentionRoutineSettings::DEFAULT.into(),
        HypercubeFragmentPartialAttentionRoutineSettings::DEFAULT.into(),
        HypercubeStreamFragmentAttentionRoutineSettings::DEFAULT.into(),
    ];
    [AttentionStrategy::Heuristic]
        .into_iter()
        .chain(pins)
        .chain(defaults.map(AttentionStrategy::Configured))
        .collect()
}

/// What `strategy` tries, one line: its steps, or why it refuses.
fn line(strategy: &AttentionStrategy, race: AttentionRace, cache: CacheKind) -> String {
    let name = match strategy {
        AttentionStrategy::Heuristic => "heuristic".to_string(),
        AttentionStrategy::Specific(kernel) => format!("specific({kernel})"),
        AttentionStrategy::Configured(settings) => format!("configured({settings})"),
    };
    let steps = match AttentionExecutor::steps(strategy, race, cache) {
        Ok(steps) => steps
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", "),
        Err(decline) => format!("refused: {decline}"),
    };
    format!("{name}: {steps}\n")
}

/// Every strategy's steps for every kind of call are the ones `plans.txt` records: a line that
/// moves is a kernel that runs where it did not, or stops running where it did. Rewrite the file
/// with `CUBEK_WRITE_PLANS=1` and review the diff.
#[test]
fn every_plan_is_the_one_written_down() {
    let mut written = String::new();
    for (cache_name, cache) in CACHES {
        for (race_name, race) in RACES {
            written.push_str(&format!("# {cache_name} cache, {race_name}\n"));
            for strategy in strategies() {
                written.push_str(&line(&strategy, race, cache));
            }
            written.push('\n');
        }
    }
    if std::env::var_os("CUBEK_WRITE_PLANS").is_some() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/kernels/executor/plans.txt"
        );
        std::fs::write(path, &written).expect("plans.txt should be writable");
        return;
    }
    assert_eq!(
        written,
        include_str!("plans.txt"),
        "a plan changed; rewrite plans.txt with CUBEK_WRITE_PLANS=1 and review the diff"
    );
}
