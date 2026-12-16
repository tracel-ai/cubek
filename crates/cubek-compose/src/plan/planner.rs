//! Structural microkernel catalog and candidate planner ([`MicrokernelCatalog`], [`plan_candidates`]).

use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::microkernel::{ElementaryKind, MicrokernelContract, Residency};
use cubek_std::routine::EstimatedProblem;
use cubek_std::scope::Scope;

use crate::plan::{
    ContractMicrokernelKind, NodeMicrokernelSetting, PlanSettings, PreparedLaunch, PreparedPlan,
    RoutineSettings, legal_cuts,
};
use crate::problem::{DimensionRole, ProblemComposition, ProblemNode};
use crate::rewrite::rewrite;
use crate::routines::{CubeRoutine, HypercubeRoutine, PlaneRoutine, UnitRoutine};

/// Maximum number of top-ranked distinct plans returned to autotune per composition.
pub const DEFAULT_MAX_CANDIDATES: usize = 32;

/// One registered single-task microkernel entry in [`MicrokernelCatalog`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CatalogEntry {
    pub contract: MicrokernelContract,
    pub setting: NodeMicrokernelSetting,
}

/// Host-side registry of single-task microkernels queried strictly by [`ElementaryKind`] and
/// [`Scope`] (never by Operation name).
#[derive(Debug, Clone, Default)]
pub struct MicrokernelCatalog {
    entries: Vec<CatalogEntry>,
}

impl MicrokernelCatalog {
    /// Build the standard catalog covering all single-task microkernels in `cubek-microkernel`.
    pub fn standard() -> Self {
        let entries = vec![
            // Contraction (3 core algorithms: UnitRegisters, PlaneShuffle, PlaneFragment)
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Contraction,
                    scope: Scope::Unit,
                    input_residency: Residency::Any,
                    output_residency: Residency::Registers,
                },
                setting: NodeMicrokernelSetting::Contract(ContractMicrokernelKind::UnitRegisters),
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Contraction,
                    scope: Scope::Plane,
                    input_residency: Residency::Any,
                    output_residency: Residency::Registers,
                },
                setting: NodeMicrokernelSetting::Contract(ContractMicrokernelKind::PlaneShuffle),
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Contraction,
                    scope: Scope::Plane,
                    input_residency: Residency::Any,
                    output_residency: Residency::Registers,
                },
                setting: NodeMicrokernelSetting::Contract(ContractMicrokernelKind::PlaneFragment),
            },
            // Pointwise Map (Unit, Plane, Cube — accepts any tile backing)
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::PointwiseMap,
                    scope: Scope::Unit,
                    input_residency: Residency::Any,
                    output_residency: Residency::Any,
                },
                setting: NodeMicrokernelSetting::Map,
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::PointwiseMap,
                    scope: Scope::Plane,
                    input_residency: Residency::Any,
                    output_residency: Residency::Any,
                },
                setting: NodeMicrokernelSetting::Map,
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::PointwiseMap,
                    scope: Scope::Cube,
                    input_residency: Residency::Any,
                    output_residency: Residency::Any,
                },
                setting: NodeMicrokernelSetting::Map,
            },
            // Reduction (Unit, Plane, Cube, Hypercube — Monoid-generic)
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Reduction,
                    scope: Scope::Unit,
                    input_residency: Residency::Any,
                    output_residency: Residency::Any,
                },
                setting: NodeMicrokernelSetting::Reduce,
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Reduction,
                    scope: Scope::Plane,
                    input_residency: Residency::Any,
                    output_residency: Residency::Any,
                },
                setting: NodeMicrokernelSetting::Reduce,
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Reduction,
                    scope: Scope::Cube,
                    input_residency: Residency::Any,
                    output_residency: Residency::SharedMemory,
                },
                setting: NodeMicrokernelSetting::Reduce,
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Reduction,
                    scope: Scope::Hypercube,
                    input_residency: Residency::Any,
                    output_residency: Residency::GlobalMemory,
                },
                setting: NodeMicrokernelSetting::Reduce,
            },
            // Scan (Unit, Plane, Cube — Monoid-generic)
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Scan,
                    scope: Scope::Unit,
                    input_residency: Residency::Any,
                    output_residency: Residency::Any,
                },
                setting: NodeMicrokernelSetting::Scan,
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Scan,
                    scope: Scope::Plane,
                    input_residency: Residency::Any,
                    output_residency: Residency::Any,
                },
                setting: NodeMicrokernelSetting::Scan,
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Scan,
                    scope: Scope::Cube,
                    input_residency: Residency::Any,
                    output_residency: Residency::SharedMemory,
                },
                setting: NodeMicrokernelSetting::Scan,
            },
            // Scatter (Unit, Hypercube — Monoid-generic)
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Scatter,
                    scope: Scope::Unit,
                    input_residency: Residency::Any,
                    output_residency: Residency::GlobalMemory,
                },
                setting: NodeMicrokernelSetting::Scatter,
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::Scatter,
                    scope: Scope::Hypercube,
                    input_residency: Residency::Any,
                    output_residency: Residency::GlobalMemory,
                },
                setting: NodeMicrokernelSetting::Scatter,
            },
            // DomainTransform extensions (Unit, Plane, Cube — dispatched by custom MicrokernelSet)
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::DomainTransform,
                    scope: Scope::Unit,
                    input_residency: Residency::Any,
                    output_residency: Residency::Any,
                },
                setting: NodeMicrokernelSetting::Extension,
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::DomainTransform,
                    scope: Scope::Plane,
                    input_residency: Residency::Any,
                    output_residency: Residency::Any,
                },
                setting: NodeMicrokernelSetting::Extension,
            },
            CatalogEntry {
                contract: MicrokernelContract {
                    elementary: ElementaryKind::DomainTransform,
                    scope: Scope::Cube,
                    input_residency: Residency::Any,
                    output_residency: Residency::Any,
                },
                setting: NodeMicrokernelSetting::Extension,
            },
        ];
        Self { entries }
    }

    /// Layer an additional microkernel entry (e.g. a downstream `DomainTransform`).
    pub fn with_entry(mut self, entry: CatalogEntry) -> Self {
        self.entries.push(entry);
        self
    }

    /// Return every registered entry computing `elementary` within `enclosing_scope`.
    pub fn matching(
        &self,
        elementary: ElementaryKind,
        enclosing_scope: Scope,
    ) -> Vec<CatalogEntry> {
        self.entries
            .iter()
            .copied()
            .filter(|entry| entry.contract.matches(elementary, enclosing_scope))
            .collect()
    }
}

/// Enumerate, prepare, deduplicate, and rank candidate [`PreparedPlan`]s for `problem` on `hw`.
pub fn plan_candidates<E: Clone + PartialEq + core::fmt::Debug>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    catalog: &MicrokernelCatalog,
) -> Vec<PreparedPlan<E>> {
    let rewritten = rewrite(problem);
    let cuts = legal_cuts(&rewritten.composition);
    let total_demand = problem.demand();
    let mut plans = Vec::new();

    for (cut_idx, cut) in cuts.iter().enumerate() {
        let stage_lists: Vec<Vec<PreparedLaunch<E>>> = cut
            .launches
            .iter()
            .map(|stage| plan_stage(hw, stage, catalog))
            .collect();

        if stage_lists.iter().any(Vec::is_empty) {
            continue;
        }

        if stage_lists.len() == 1 {
            for launch in stage_lists.into_iter().next().unwrap_or_default() {
                let workspace = cut.workspace.max(launch.workspace);
                let settings = PlanSettings {
                    cut_index: cut_idx as u16,
                    launches: vec![launch.settings.clone()],
                };
                plans.push(PreparedPlan {
                    settings,
                    launches: vec![launch],
                    workspace,
                    demand: total_demand,
                });
            }
        } else {
            // Take top-4 candidates per stage for multi-launch cuts to avoid cartesian blow-up.
            let per_stage_limit = 4usize;
            let trimmed: Vec<Vec<PreparedLaunch<E>>> = stage_lists
                .into_iter()
                .map(|mut list| {
                    list.sort_by(|a, b| {
                        a.predicted_time_secs(hw)
                            .total_cmp(&b.predicted_time_secs(hw))
                    });
                    list.truncate(per_stage_limit);
                    list
                })
                .collect();

            combine_stages(&trimmed, 0, &mut Vec::new(), &mut |combo| {
                let mut workspace = cut.workspace;
                let mut launch_settings = Vec::with_capacity(combo.len());
                for launch in combo {
                    workspace = workspace.max(launch.workspace);
                    launch_settings.push(launch.settings.clone());
                }
                plans.push(PreparedPlan {
                    settings: PlanSettings {
                        cut_index: cut_idx as u16,
                        launches: launch_settings,
                    },
                    launches: combo.to_vec(),
                    workspace,
                    demand: total_demand,
                });
            });
        }
    }

    plans.sort_by(|a, b| {
        a.predicted_time_secs(hw)
            .total_cmp(&b.predicted_time_secs(hw))
    });
    let mut unique: Vec<PreparedPlan<E>> = Vec::with_capacity(plans.len());
    for plan in plans {
        if !unique.iter().any(|existing| existing.blueprints_eq(&plan)) {
            unique.push(plan);
        }
    }
    unique.truncate(DEFAULT_MAX_CANDIDATES);
    unique
}

/// Prepare one specific [`PlanSettings`] on `hw` for `problem`.
///
/// # Errors
///
/// Returns the `Decline` of the failing cut or stage Routine.
pub fn prepare_configured<E: Clone + PartialEq + core::fmt::Debug>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    settings: &PlanSettings,
) -> Result<PreparedPlan<E>, Decline> {
    let rewritten = rewrite(problem);
    let cuts = legal_cuts(&rewritten.composition);
    let cut = cuts
        .get(usize::from(settings.cut_index))
        .ok_or(Decline::Unserved {
            why: "requested fusion cut index is outside legal cuts for this composition",
        })?;
    if cut.launches.len() != settings.launches.len() {
        return Err(Decline::Unserved {
            why: "configured launch count does not match the chosen fusion cut",
        });
    }
    let mut launches = Vec::with_capacity(cut.launches.len());
    let mut workspace = cut.workspace;
    for (stage, launch_settings) in cut.launches.iter().zip(&settings.launches) {
        let prepared = prepare_stage_with(hw, stage, launch_settings)?;
        workspace = workspace.max(prepared.workspace);
        launches.push(prepared);
    }
    Ok(PreparedPlan {
        settings: settings.clone(),
        launches,
        workspace,
        demand: problem.demand(),
    })
}

/// Prepare a single stage subgraph using one specific [`RoutineSettings`].
pub fn prepare_stage_with<E: Clone + PartialEq + core::fmt::Debug>(
    hw: &Hardware,
    stage: &ProblemComposition<E>,
    settings: &RoutineSettings,
) -> Result<PreparedLaunch<E>, Decline> {
    match settings {
        RoutineSettings::Unit(s) => UnitRoutine::prepare_launch(hw, stage, s),
        RoutineSettings::Plane(s) => PlaneRoutine::prepare_launch(hw, stage, s),
        RoutineSettings::Cube(s) => CubeRoutine::prepare_launch(hw, stage, s),
        RoutineSettings::Hypercube(s) => HypercubeRoutine::prepare_launch(hw, stage, s),
    }
}

fn plan_stage<E: Clone + PartialEq + core::fmt::Debug>(
    hw: &Hardware,
    stage: &ProblemComposition<E>,
    catalog: &MicrokernelCatalog,
) -> Vec<PreparedLaunch<E>> {
    let roles = stage.dimension_roles();
    let has_reduced = roles.iter().any(|(_, r)| *r == DimensionRole::Reduced);
    let has_contract = stage
        .nodes
        .iter()
        .any(|n| matches!(n, ProblemNode::Contract { .. }));
    let has_reused_intermediate = stage.nodes.len() > 1;
    let mut out = Vec::new();

    // 1. UnitRoutine (universal floor — always attempted)
    if let Some(microkernels) = pick_microkernels(stage, Scope::Unit, catalog, false) {
        for settings in UnitRoutine::settings_for(hw, &roles, microkernels) {
            if let Ok(prepared) = UnitRoutine::prepare_launch(hw, stage, &settings) {
                out.push(prepared);
            }
        }
    }

    // 2. PlaneRoutine
    for prefer_fragment in [false, true] {
        if prefer_fragment && !has_contract {
            continue;
        }
        if let Some(microkernels) = pick_microkernels(stage, Scope::Plane, catalog, prefer_fragment)
        {
            for settings in PlaneRoutine::settings_for(
                hw,
                &roles,
                microkernels,
                has_reused_intermediate,
            ) {
                if let Ok(prepared) = PlaneRoutine::prepare_launch(hw, stage, &settings) {
                    out.push(prepared);
                }
            }
        }
    }

    // 3. CubeRoutine (multi-plane cubes for coalesced memory maps, reductions, and staged contractions)
    if let Some(microkernels) = pick_microkernels(stage, Scope::Cube, catalog, has_contract) {
        for settings in CubeRoutine::settings_for(
            hw,
            &roles,
            microkernels,
            has_contract,
            has_reused_intermediate,
        ) {
            if let Ok(prepared) = CubeRoutine::prepare_launch(hw, stage, &settings) {
                out.push(prepared);
            }
        }
    }

    // 4. HypercubeRoutine (only when the stage has a reduced dim to split across cubes)
    if has_reduced
        && let Some(microkernels) =
            pick_microkernels(stage, Scope::Hypercube, catalog, has_contract)
    {
        for settings in HypercubeRoutine::settings_for(
            hw,
            &roles,
            microkernels,
            has_contract,
            has_reused_intermediate,
        ) {
            if let Ok(prepared) = HypercubeRoutine::prepare_launch(hw, stage, &settings) {
                out.push(prepared);
            }
        }
    }

    out
}

fn pick_microkernels<E>(
    stage: &ProblemComposition<E>,
    enclosing_scope: Scope,
    catalog: &MicrokernelCatalog,
    prefer_fragment: bool,
) -> Option<Vec<NodeMicrokernelSetting>> {
    let mut chosen = Vec::with_capacity(stage.nodes.len());
    for node in &stage.nodes {
        let matches = catalog.matching(node.elementary(), enclosing_scope);
        if matches.is_empty() {
            return None;
        }
        let picked = match node.elementary() {
            ElementaryKind::Contraction => {
                let desired = if enclosing_scope == Scope::Unit {
                    ContractMicrokernelKind::UnitRegisters
                } else if prefer_fragment {
                    ContractMicrokernelKind::PlaneFragment
                } else {
                    ContractMicrokernelKind::PlaneShuffle
                };
                matches
                    .iter()
                    .find(|e| e.setting == NodeMicrokernelSetting::Contract(desired))
                    .unwrap_or(&matches[0])
                    .setting
            }
            _ => matches.last().expect("non-empty matches").setting,
        };
        chosen.push(picked);
    }
    Some(chosen)
}

fn combine_stages<T: Clone>(
    lists: &[Vec<T>],
    depth: usize,
    current: &mut Vec<T>,
    emit: &mut impl FnMut(&[T]),
) {
    if depth == lists.len() {
        emit(current);
        return;
    }
    for item in &lists[depth] {
        current.push(item.clone());
        combine_stages(lists, depth + 1, current, emit);
        current.pop();
    }
}
