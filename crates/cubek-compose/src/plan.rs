//! Public execution-plan facade ([`ExecutionPlan`]).

use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::operand::OperandBindingSpec;

use crate::compile::StagePlan;
use crate::compile::compiler::Compiler;
use crate::problem::ProblemComposition;

/// Compiled, deterministic sequence of one or more [`StagePlan`]s for a [`ProblemComposition`].
///
/// # Assumptions
///
/// - The [`Hardware`] supplied to [`compile`](Self::compile) accurately describes the target
///   device.
///
/// # Guarantees
///
/// - Compilation is pure (reads no runtime client) and yields the same stages for identical
///   inputs.
/// - [`stages`](Self::stages) contains at least one stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    /// Compiled stages in execution order. Arrival Usage and Position Usage.
    stages: Vec<StagePlan>,
}

impl ExecutionPlan {
    /// Compiles `composition` and its physical `bindings` for `hw` into an execution plan.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `composition` fails validation.
    pub fn compile(
        hw: &Hardware,
        composition: ProblemComposition,
        bindings: &[OperandBindingSpec],
    ) -> Result<Self, Decline> {
        let stages = Compiler::new().compile(hw, composition, bindings)?;
        Ok(Self { stages })
    }

    /// Borrows the compiled stages in execution order.
    pub fn stages(&self) -> &[StagePlan] {
        &self.stages
    }
}

#[cfg(test)]
mod tests {
    use super::ExecutionPlan;
    use crate::compile::Pattern;
    use crate::problem::{ElementaryProblem, MapOp, ProblemComposition, ProblemNode};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubecl::tile::{Dimension, Space};
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};

    #[test]
    fn compiles_deterministically_into_stages() {
        const M: Dimension = Dimension(0);
        let operand = |id| OperandSpec {
            id: TensorId::new(id),
            scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
            storage_elem: ElemType::Float(FloatKind::F32),
            dims: vec![M],
            codebook: None,
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        };
        let comp = ProblemComposition {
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
        };
        let hw = devices::h100();
        let first = ExecutionPlan::compile(&hw, comp.clone(), &[]).expect("valid plan");
        let second = ExecutionPlan::compile(&hw, comp, &[]).expect("valid plan");
        assert_eq!(first, second);
        assert_eq!(first.stages().len(), 1);
        assert_eq!(first.stages()[0].problem.pattern, Pattern::Pointwise);
    }
}
