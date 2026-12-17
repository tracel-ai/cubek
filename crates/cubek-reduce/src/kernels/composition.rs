//! Elementary [`ProblemComposition`] builder for [`ReduceRoutineProblem`].

use cubecl::ir::ElemType;
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Space;
use cubek_compose::problem::{ElementaryProblem, MapOp, ProblemComposition, ProblemNode};
use cubek_microkernel::reduce::{BATCH, REDUCED, ReduceOperation, SLOTS};
use cubek_std::algebra::Algebra;
use cubek_std::layout::ColumnRoles;
use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};

use crate::kernels::ReduceRoutineProblem;

impl ReduceRoutineProblem {
    /// Expresses this reduction problem as a mechanism-free [`ProblemComposition`] over its
    /// canonical `BATCH`, `REDUCED`, and `SLOTS` space.
    ///
    /// Two-output reductions (`with_indices`) emit two output operands on the reduction node.
    /// `Mean` is lowered into `Reduce(Add)` followed by `Map(Div)` against a scalar count leaf.
    pub fn to_composition(&self) -> ProblemComposition {
        let written = self.operation.written_per_row();
        let space = Space::new(&[
            (BATCH, self.row_count()),
            (REDUCED, self.reduced_extent()),
            (SLOTS, written),
        ]);
        let input_dims = match self.lines_along() == REDUCED {
            true => vec![BATCH, REDUCED],
            false => vec![REDUCED, BATCH],
        };
        let out_dims = match written > 1 {
            true => vec![BATCH, SLOTS],
            false => vec![BATCH],
        };
        let mut operands = vec![
            native_operand(0, &input_dims, self.elements.input, false),
            native_operand(1, &out_dims, self.elements.out, false),
        ];
        let mut inputs = vec![TensorId::new(0)];
        let mut outputs = vec![TensorId::new(1)];

        if let Some(indices) = self.indices {
            operands.push(native_operand(2, &out_dims, indices.element, false));
            outputs.push(TensorId::new(2));
        }

        let nodes = if self.operation == ReduceOperation::Mean {
            operands.push(native_operand(
                3,
                &out_dims,
                self.elements.accumulator,
                false,
            ));
            operands.push(native_operand(4, &[], self.elements.accumulator, true));
            inputs.push(TensorId::new(4));
            vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Reduce {
                        algebra: Algebra::Add,
                        dims: vec![REDUCED],
                        runtime_k_input: None,
                    },
                    inputs: vec![TensorId::new(0)],
                    outputs: vec![TensorId::new(3)],
                    subspace_dims: vec![BATCH, REDUCED],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Map(MapOp::Div),
                    inputs: vec![TensorId::new(3), TensorId::new(4)],
                    outputs: vec![TensorId::new(1)],
                    subspace_dims: out_dims,
                },
            ]
        } else {
            let mut subspace_dims = vec![BATCH, REDUCED];
            if written > 1 {
                subspace_dims.push(SLOTS);
            }
            vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Reduce {
                    algebra: algebra_of(self.operation),
                    dims: vec![REDUCED],
                    runtime_k_input: None,
                },
                inputs: vec![TensorId::new(0)],
                outputs: outputs.clone(),
                subspace_dims,
            }]
        };

        ProblemComposition {
            space,
            operands,
            nodes,
            inputs,
            outputs,
            dynamic_dims: vec![BATCH, REDUCED],
        }
    }
}

fn algebra_of(operation: ReduceOperation) -> Algebra {
    match operation {
        ReduceOperation::Sum | ReduceOperation::Mean => Algebra::Add,
        ReduceOperation::Prod => Algebra::Mul,
        ReduceOperation::Max => Algebra::Max,
        ReduceOperation::Min => Algebra::Min,
        ReduceOperation::MaxAbs => Algebra::MaxAbs,
        ReduceOperation::Any => Algebra::Or,
        ReduceOperation::All => Algebra::And,
        ReduceOperation::ArgMax => Algebra::ArgMax,
        ReduceOperation::ArgMin => Algebra::ArgMin,
        ReduceOperation::TopK { .. } | ReduceOperation::ArgTopK { .. } => Algebra::TopK,
    }
}

fn native_operand(
    id: u16,
    dims: &[cubecl::tile::Dimension],
    elem: ElemType,
    is_scalar: bool,
) -> OperandSpec {
    OperandSpec {
        id: TensorId::new(id),
        scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
        storage_elem: elem,
        dims: dims.to_vec(),
        codebook: None,
        projection: ProjectionKind::Direct,
        roles: ColumnRoles::Single,
        is_scalar,
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_compose::{ExecutionPlan, Pattern};
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;

    use crate::kernels::{ReduceElements, ReduceOutputMode, ReduceRoutineProblem};

    #[test]
    fn every_reduce_operation_compiles_into_one_stage() {
        let hw = devices::h100();
        let f32_elem = ElemType::Float(FloatKind::F32);
        let ops = [
            (ReduceOperation::Sum, Pattern::RowReduction),
            (ReduceOperation::Prod, Pattern::RowReduction),
            (ReduceOperation::Mean, Pattern::RowReduction),
            (ReduceOperation::Max, Pattern::RowReduction),
            (ReduceOperation::Min, Pattern::RowReduction),
            (ReduceOperation::MaxAbs, Pattern::RowReduction),
            (ReduceOperation::Any, Pattern::RowReduction),
            (ReduceOperation::All, Pattern::RowReduction),
            (ReduceOperation::ArgMax, Pattern::RowReduction),
            (ReduceOperation::ArgMin, Pattern::RowReduction),
            (ReduceOperation::TopK { k: 4 }, Pattern::RadixSelect),
            (ReduceOperation::ArgTopK { k: 4 }, Pattern::RadixSelect),
        ];
        for (op, expected_pattern) in ops {
            let elements = ReduceElements::for_operation(op, f32_elem, Some(f32_elem));
            let problem =
                ReduceRoutineProblem::of_shape(&[4, 32], 1, op, elements, ReduceOutputMode::Single);
            let plan = ExecutionPlan::compile(&hw, problem.to_composition(), &[])
                .expect("reduce composition compiles");
            assert_eq!(plan.stages().len(), 1, "{op:?}");
            assert_eq!(plan.stages()[0].problem.pattern, expected_pattern, "{op:?}");
        }
    }

    #[test]
    fn with_indices_compiles_with_two_outputs() {
        let hw = devices::h100();
        let f32_elem = ElemType::Float(FloatKind::F32);
        let elements = ReduceElements::for_operation(ReduceOperation::Max, f32_elem, None);
        let problem = ReduceRoutineProblem::of_shape(
            &[4, 32],
            1,
            ReduceOperation::ArgMax,
            elements,
            ReduceOutputMode::WithIndices,
        );
        let plan = ExecutionPlan::compile(&hw, problem.to_composition(), &[])
            .expect("with-indices composition compiles");
        assert_eq!(plan.stages().len(), 1);
        assert_eq!(plan.stages()[0].problem.outputs.len(), 2);
    }
}
