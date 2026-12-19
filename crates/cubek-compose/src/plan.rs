//! Public execution-plan facade ([`ExecutionPlan`]).

use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::operand::OperandBindingSpec;

use crate::planning::StagePlan;
use crate::planning::planner::CompositionPlanner;
use crate::problem::{Composable, ProblemComposition};

/// Planned, deterministic sequence of one or more [`StagePlan`]s for a [`ProblemComposition`].
///
/// # Assumptions
///
/// - The [`Hardware`] supplied to [`plan`](Self::plan) or [`plan_composable`](Self::plan_composable)
///   accurately describes the target device.
///
/// # Guarantees
///
/// - Planning is pure (reads no runtime client) and yields the same stages for identical inputs.
/// - [`stages`](Self::stages) contains at least one stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    /// Planned stages in execution order. Arrival Usage and Position Usage.
    stages: Vec<StagePlan>,
}

impl ExecutionPlan {
    /// Plans `composition` and its physical `bindings` for `hw` into an execution plan.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `composition` fails validation.
    pub fn plan(
        hw: &Hardware,
        composition: ProblemComposition,
        bindings: &[OperandBindingSpec],
    ) -> Result<Self, Decline> {
        let stages = CompositionPlanner::new().plan(hw, composition, bindings)?;
        Ok(Self { stages })
    }

    /// Lowers `problem` through [`Composable`] and plans the resulting composition and bindings
    /// for `hw`.
    ///
    /// # Errors
    ///
    /// Returns any [`Decline`] reported by [`Composable::to_bindings`] or [`Self::plan`].
    pub fn plan_composable(hw: &Hardware, problem: &impl Composable) -> Result<Self, Decline> {
        let composition = problem.to_composition();
        let bindings = problem.to_bindings(&composition)?;
        Self::plan(hw, composition, &bindings)
    }

    /// Borrows the planned stages in execution order.
    pub fn stages(&self) -> &[StagePlan] {
        &self.stages
    }
}

#[cfg(test)]
mod tests {
    use super::ExecutionPlan;
    use crate::planning::{ProblemCompositionParts, ProblemNode};
    use crate::problem::{Composable, ElementaryProblem, MapOp, ProblemComposition};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::Decline;
    use cubecl::tile::{Dimension, Space};
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};

    struct SiluProblem {
        len: usize,
        fail_bindings: bool,
    }

    impl Composable for SiluProblem {
        fn to_composition(&self) -> ProblemComposition {
            const M: Dimension = Dimension(0);
            let mut comp = ProblemComposition::new(Space::new(&[(M, self.len)]));
            let input = comp.input(&[M]);
            let out = comp.map(MapOp::Silu, &[input]);
            comp.output(out);
            comp
        }

        fn to_bindings(
            &self,
            composition: &ProblemComposition,
        ) -> Result<Vec<OperandBindingSpec>, Decline> {
            if self.fail_bindings {
                return Err(Decline::Unserved {
                    why: "binding rejected",
                });
            }
            let [input] = composition.inputs() else {
                return Err(Decline::Broken {
                    condition: "expected one input operand",
                    cause: None,
                });
            };
            let [out] = composition.outputs() else {
                return Err(Decline::Broken {
                    condition: "expected one output operand",
                    cause: None,
                });
            };
            Ok(vec![
                OperandBindingSpec::plain(*input, ElemType::Float(FloatKind::F32)),
                OperandBindingSpec::plain(*out, ElemType::Float(FloatKind::F32)),
            ])
        }
    }

    #[test]
    fn plan_composable_lowers_and_plans_problem() {
        let hw = devices::h100();
        let problem = SiluProblem {
            len: 8,
            fail_bindings: false,
        };
        let plan = ExecutionPlan::plan_composable(&hw, &problem).expect("composable plan");
        assert_eq!(plan.stages().len(), 1);
        assert!(plan.stages()[0].problem.is_pointwise());
    }

    #[test]
    fn plan_composable_propagates_binding_decline() {
        let hw = devices::h100();
        let problem = SiluProblem {
            len: 8,
            fail_bindings: true,
        };
        let err = ExecutionPlan::plan_composable(&hw, &problem).expect_err("declined bindings");
        assert_eq!(
            err,
            Decline::Unserved {
                why: "binding rejected"
            }
        );
    }

    #[test]
    fn plans_deterministically_into_stages() {
        const M: Dimension = Dimension(0);
        let operand = |id| OperandSpec {
            id: TensorId::new(id),
            dims: vec![M],
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        };
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, 8)]),
            operands: vec![operand(0), operand(1)],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Map(MapOp::Silu),
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1)],
                subspace_dims: vec![M],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            dynamic_dims: vec![],
        });
        let hw = devices::h100();
        let first = ExecutionPlan::plan(&hw, comp.clone(), &[]).expect("valid plan");
        let second = ExecutionPlan::plan(&hw, comp, &[]).expect("valid plan");
        assert_eq!(first, second);
        assert_eq!(first.stages().len(), 1);
        assert!(first.stages()[0].problem.is_pointwise());
    }
}
