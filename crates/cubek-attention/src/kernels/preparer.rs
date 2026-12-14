//! The launches one attention kernel at one setting prepared on one device, per problem
//! ([`AttentionLaunchPreparer`]).

use crate::kernels::{
    AttentionExecutor, AttentionPrepared, AttentionRoutineProblem, AttentionRoutineSettings,
};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

/// What [`AttentionExecutor::prepare`] answers: the launches, or why the kernel declines them.
type Prepared = Result<AttentionPrepared, Decline>;

/// The launches one attention kernel at one setting prepared on one device, per problem: what a
/// candidate launching the same problem again and again reads instead of preparing it again.
///
/// Preparing is pure, so the launches prepared once are those every later call of the same problem
/// would prepare. It keeps the [`CAPACITY_COUNT`](Self::CAPACITY_COUNT) problems prepared last.
#[derive(Default)]
pub struct AttentionLaunchPreparer {
    /// The problems prepared last, oldest first, each beside what it prepared: looked up by its
    /// problem (a Keyed Usage, by comparison, a problem being neither hashed nor ordered), and the
    /// oldest dropped first once full (an Arrival Usage).
    recent: Mutex<VecDeque<(AttentionRoutineProblem, Prepared)>>,
}

impl AttentionLaunchPreparer {
    /// The most problems kept: a model's handful of shapes per winner.
    pub const CAPACITY_COUNT: usize = 16;

    /// The launches `settings` prepare for `problem` on `hw`, or why they decline it: the ones kept
    /// for `problem`, or prepared now and kept.
    ///
    /// # Assumptions
    ///
    /// Every call hands the same `settings` and `hw`.
    ///
    /// # Errors
    ///
    /// As [`AttentionExecutor::prepare`].
    pub fn prepare(
        &self,
        hw: &Hardware,
        settings: &AttentionRoutineSettings,
        problem: &AttentionRoutineProblem,
    ) -> Prepared {
        // A panic while the lock was held left the kept launches whole: each is pushed or popped
        // in one step.
        let mut recent = self.recent.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, prepared)) = recent.iter().find(|(kept, _)| kept == problem) {
            return prepared.clone();
        }
        let prepared = AttentionExecutor::prepare(hw, settings, problem);
        if recent.len() == Self::CAPACITY_COUNT {
            recent.pop_front();
        }
        recent.push_back((problem.clone(), prepared.clone()));
        prepared
    }
}

impl core::fmt::Debug for AttentionLaunchPreparer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let recent = self.recent.lock().unwrap_or_else(PoisonError::into_inner);
        f.debug_struct("AttentionLaunchPreparer")
            .field("recent", &recent.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::UnitAttentionRoutineSettings;
    use crate::kernels::test_support::qwen;
    use cubek_std::devices;

    fn unit() -> AttentionRoutineSettings {
        UnitAttentionRoutineSettings::DEFAULT.into()
    }

    /// A problem prepared again is read from the kept launches.
    #[test]
    fn a_kept_problem_is_prepared_once() {
        let (hw, preparer) = (devices::m2_pro(), AttentionLaunchPreparer::default());
        let first = preparer.prepare(&hw, &unit(), &qwen(1, 4096));

        let again = preparer.prepare(&hw, &unit(), &qwen(1, 4096));

        assert_eq!(first, again);
        let kept = preparer.recent.lock().expect("the lock should be whole");
        assert_eq!(kept.len(), 1);
    }

    /// Past its capacity, the problem prepared first is the one dropped.
    #[test]
    fn the_oldest_problem_is_dropped_past_capacity() {
        let (hw, preparer) = (devices::m2_pro(), AttentionLaunchPreparer::default());
        for keys in 1..=AttentionLaunchPreparer::CAPACITY_COUNT + 1 {
            let _ = preparer.prepare(&hw, &unit(), &qwen(1, keys));
        }

        let kept = preparer.recent.lock().expect("the lock should be whole");
        assert_eq!(kept.len(), AttentionLaunchPreparer::CAPACITY_COUNT);
        assert_eq!(kept.front().map(|(problem, _)| problem.key_count), Some(2));
    }
}
