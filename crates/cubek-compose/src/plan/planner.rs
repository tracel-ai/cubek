//! Pure host `Planner` enumerating, preparing, deduplicating, and ranking [`PreparedPlan`]s.

use cubecl::tile::launch::Decline;
use cubecl::tune::Work;
use cubek_std::Hardware;
use cubek_std::workspace::WorkspaceSpec;

use crate::plan::{
    CutEnumerator, FusionCut, LaunchBlueprint, PlanSettings, PreparedLaunch, PreparedPlan,
    ProblemFormats, RoutineSettings,
};
use crate::problem::ProblemComposition;
use crate::routines::{CubeRoutine, PlaneRoutine, UnitRoutine};

/// Default maximum candidate plans retained after deduplication and roofline ranking.
const DEFAULT_MAX_CANDIDATE_COUNT: usize = 32;

/// Pure host planner mapping a validated, normalized [`ProblemComposition`] to ranked
/// [`PreparedPlan`] candidates on `Hardware`.
pub struct Planner;

impl Planner {
    /// Enumerate, prepare, deduplicate, and rank all legal plans for `problem` on `hw`.
    ///
    /// Always preserves at least one `UnitRoutine` floor plan when admitted, even if truncation
    /// trims higher-scope candidates.
    pub fn plan_candidates<E: Clone + PartialEq>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        value_alignment_ceilings: Option<&[usize]>,
    ) -> Result<Vec<PreparedPlan<E>>, Decline> {
        let cuts = CutEnumerator::enumerate(problem, formats);
        let demand = problem.demand(formats);
        let mut plans = Vec::new();

        for cut in &cuts {
            collect_cut_plans(
                hw,
                problem,
                formats,
                cut,
                demand,
                value_alignment_ceilings,
                &mut plans,
            )?;
        }

        if plans.is_empty() {
            return Err(Decline::Unserved {
                why: "no composed plan admitted on this hardware",
            });
        }

        plans.sort_by(|a, b| {
            a.predicted_time_secs(hw)
                .total_cmp(&b.predicted_time_secs(hw))
        });
        Ok(dedup_and_bound_plans(plans, DEFAULT_MAX_CANDIDATE_COUNT))
    }

    /// Prepare one explicit [`PlanSettings`] on `hw` for an already-normalized `problem`.
    pub fn prepare_configured<E: Clone>(
        hw: &Hardware,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        settings: &PlanSettings,
        value_alignment_ceilings: Option<&[usize]>,
    ) -> Result<PreparedPlan<E>, Decline> {
        let cut = CutEnumerator::resolve(problem, formats, settings.cut).ok_or(Decline::Unserved {
            why: "configured cut is not legal for this composition",
        })?;
        if cut.launches.len() != settings.launches.len() {
            return Err(Decline::Unserved {
                why: "configured launch count does not match cut stage count",
            });
        }

        let mut launches = Vec::with_capacity(cut.launches.len());
        let mut workspace = cut.workspace;
        for ((stage, value_map), routine_settings) in cut
            .launches
            .iter()
            .zip(&cut.value_maps)
            .zip(&settings.launches)
        {
            let stage_formats = formats.project_for_stage(problem, stage, value_map);
            let stage_align = map_stage_alignments(value_alignment_ceilings, value_map);
            let prepared =
                prepare_stage(hw, stage, &stage_formats, routine_settings, stage_align.as_deref())?;
            workspace = add_cut_workspace(workspace, prepared.workspace);
            launches.push(prepared);
        }

        Ok(PreparedPlan {
            settings: settings.clone(),
            launches,
            workspace,
            demand: problem.demand(formats),
        })
    }
}

fn collect_cut_plans<E: Clone>(
    hw: &Hardware,
    parent: &ProblemComposition<E>,
    parent_formats: &ProblemFormats,
    cut: &FusionCut<E>,
    demand: cubecl::tune::Work,
    value_alignment_ceilings: Option<&[usize]>,
    out: &mut Vec<PreparedPlan<E>>,
) -> Result<(), Decline> {
    let mut stage_candidates = Vec::with_capacity(cut.launches.len());
    for (stage, value_map) in cut.launches.iter().zip(&cut.value_maps) {
        let stage_formats = parent_formats.project_for_stage(parent, stage, value_map);
        let stage_align = map_stage_alignments(value_alignment_ceilings, value_map);
        let candidates = plan_stage(hw, stage, &stage_formats, stage_align.as_deref())?;
        if candidates.is_empty() {
            return Ok(());
        }
        stage_candidates.push(candidates);
    }

    if stage_candidates.len() == 1 {
        for launch in stage_candidates.into_iter().next().expect("one stage") {
            let settings = PlanSettings {
                cut: cut.choice,
                launches: vec![launch.settings.clone()],
            };
            out.push(PreparedPlan {
                settings,
                workspace: add_cut_workspace(cut.workspace, launch.workspace),
                launches: vec![launch],
                demand,
            });
        }
        return Ok(());
    }

    // Two-launch cut: pick the fastest candidate per stage plus the all-Unit floor combination.
    let best_launches: Vec<PreparedLaunch<E>> = stage_candidates
        .iter()
        .map(|stage_list| {
            stage_list
                .iter()
                .min_by(|a, b| {
                    a.predicted_time_secs(hw)
                        .total_cmp(&b.predicted_time_secs(hw))
                })
                .expect("non-empty stage candidates")
                .clone()
        })
        .collect();
    push_stage_combination(out, cut, best_launches, demand);

    let unit_launches: Option<Vec<PreparedLaunch<E>>> = stage_candidates
        .iter()
        .map(|stage_list| {
            stage_list
                .iter()
                .find(|l| matches!(l.blueprint, crate::plan::LaunchBlueprint::Unit(_)))
                .cloned()
        })
        .collect();
    if let Some(unit_combo) = unit_launches {
        push_stage_combination(out, cut, unit_combo, demand);
    }
    Ok(())
}

fn push_stage_combination<E: Clone>(
    out: &mut Vec<PreparedPlan<E>>,
    cut: &FusionCut<E>,
    launches: Vec<PreparedLaunch<E>>,
    demand: Work,
) {
    let stage_scratch = launches
        .iter()
        .map(|l| l.workspace)
        .fold(WorkspaceSpec::default(), max_workspace);
    let workspace = add_cut_workspace(cut.workspace, stage_scratch);
    let settings = PlanSettings {
        cut: cut.choice,
        launches: launches.iter().map(|l| l.settings.clone()).collect(),
    };
    out.push(PreparedPlan {
        settings,
        launches,
        workspace,
        demand,
    });
}

fn push_admitted<E>(
    launches: &mut Vec<PreparedLaunch<E>>,
    result: Result<PreparedLaunch<E>, Decline>,
) -> Result<(), Decline> {
    match result {
        Ok(prepared) => {
            launches.push(prepared);
            Ok(())
        }
        Err(err @ Decline::Broken { .. }) => Err(err),
        Err(_) => Ok(()),
    }
}

fn plan_stage<E: Clone>(
    hw: &Hardware,
    stage: &ProblemComposition<E>,
    formats: &ProblemFormats,
    alignments: Option<&[usize]>,
) -> Result<Vec<PreparedLaunch<E>>, Decline> {
    let mut launches = Vec::new();
    for settings in UnitRoutine::settings_for(stage) {
        push_admitted(
            &mut launches,
            UnitRoutine::prepare(hw, stage, formats, &settings, alignments),
        )?;
    }
    for settings in PlaneRoutine::settings_for(hw, stage) {
        push_admitted(
            &mut launches,
            PlaneRoutine::prepare(hw, stage, formats, &settings, alignments),
        )?;
    }
    for settings in CubeRoutine::settings_for(hw, stage) {
        push_admitted(
            &mut launches,
            CubeRoutine::prepare(hw, stage, formats, &settings, alignments),
        )?;
    }
    Ok(launches)
}

fn prepare_stage<E: Clone>(
    hw: &Hardware,
    stage: &ProblemComposition<E>,
    formats: &ProblemFormats,
    settings: &RoutineSettings,
    alignments: Option<&[usize]>,
) -> Result<PreparedLaunch<E>, Decline> {
    match settings {
        RoutineSettings::Unit(s) => UnitRoutine::prepare(hw, stage, formats, s, alignments),
        RoutineSettings::Plane(s) => PlaneRoutine::prepare(hw, stage, formats, s, alignments),
        RoutineSettings::Cube(s) => CubeRoutine::prepare(hw, stage, formats, s, alignments),
    }
}

fn map_stage_alignments(
    parent_alignments: Option<&[usize]>,
    value_map: &[crate::problem::ValueId],
) -> Option<Vec<usize>> {
    let parent = parent_alignments?;
    Some(
        value_map
            .iter()
            .map(|&vid| parent.get(usize::from(vid.0)).copied().unwrap_or(usize::MAX))
            .collect(),
    )
}

fn max_workspace(a: WorkspaceSpec, b: WorkspaceSpec) -> WorkspaceSpec {
    WorkspaceSpec {
        scratch_bytes: a.scratch_bytes.max(b.scratch_bytes),
        arrival_counter_count: a.arrival_counter_count.max(b.arrival_counter_count),
    }
}

fn add_cut_workspace(cut_ws: WorkspaceSpec, stage_ws: WorkspaceSpec) -> WorkspaceSpec {
    WorkspaceSpec {
        scratch_bytes: cut_ws.scratch_bytes.saturating_add(stage_ws.scratch_bytes),
        arrival_counter_count: cut_ws
            .arrival_counter_count
            .max(stage_ws.arrival_counter_count),
    }
}

fn dedup_and_bound_plans<E: Clone + PartialEq>(
    plans: Vec<PreparedPlan<E>>,
    max_count: usize,
) -> Vec<PreparedPlan<E>> {
    let mut unique: Vec<PreparedPlan<E>> = Vec::with_capacity(plans.len());
    for plan in plans {
        if !unique.iter().any(|existing| existing.blueprints_eq(&plan)) {
            unique.push(plan);
        }
    }
    if unique.len() <= max_count {
        return unique;
    }
    let has_unit_in_head = unique[..max_count].iter().any(is_unit_floor_plan);
    let fallback_unit = (!has_unit_in_head)
        .then(|| unique.iter().skip(max_count).find(|p| is_unit_floor_plan(p)).cloned())
        .flatten();
    unique.truncate(max_count);
    if let Some(unit_plan) = fallback_unit {
        unique.pop();
        unique.push(unit_plan);
    }
    unique
}

fn is_unit_floor_plan<E>(plan: &PreparedPlan<E>) -> bool {
    plan.launches
        .iter()
        .all(|launch| matches!(launch.blueprint, LaunchBlueprint::Unit(_)))
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Semiring, Space};
    use cubek_std::devices;

    use super::*;

    #[test]
    fn planner_ranks_plane_or_cube_ahead_of_unit_and_preserves_unit_floor() {
        let m = Dimension(0);
        let n = Dimension(1);
        let k = Dimension(2);
        let f32_ty = ElemType::Float(FloatKind::F32);
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(m, 64), (n, 64), (k, 32)]));
        let a = pc.input(&[m, k]);
        let w = pc.input(&[k, n]);
        let out = pc.contract(Semiring::SumProd, &[k], a, w);
        pc.output(out);
        let comp = pc.build().expect("valid");
        let formats = ProblemFormats::uniform(2, 1, f32_ty);

        for hw in [devices::h100(), devices::m2_pro()] {
            let plans = Planner::plan_candidates(&hw, &comp, &formats, None).expect("plans");
            assert!(
                !matches!(plans[0].launches[0].blueprint, LaunchBlueprint::Unit(_)),
                "top candidate on GPU hardware should use Plane or Cube, not 1-unit floor"
            );
            assert!(
                plans.iter().any(is_unit_floor_plan),
                "guaranteed UnitRoutine floor must never be evicted"
            );
        }

        let featureless = devices::lacking_every_feature(devices::h100());
        let floor = Planner::plan_candidates(&featureless, &comp, &formats, None).expect("floor");
        assert!(is_unit_floor_plan(&floor[0]));
    }
}
