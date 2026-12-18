//! Validation pass ([`CompositionValidator`]) checking structural invariants of a
//! [`ProblemComposition`].

use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Space};
use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};

use super::id_map::IdMap;
use super::id_set::IdSet;
use super::topological::TopologicalOrderer;
use crate::problem::{
    DomainTransformKind, ElementaryProblem, MapOp, ProblemComposition, ProblemNode,
};

const EMPTY_COMPOSITION: &str = "problem composition must contain at least one node";
const EMPTY_COMPOSITION_OUTPUTS: &str = "problem composition must declare at least one output";
const DUPLICATE_TENSOR_ID: &str = "problem composition declares a duplicate tensor identifier";
const DUPLICATE_NODE_ID: &str = "problem composition declares a duplicate node identifier";
const FOREIGN_DYNAMIC_DIM: &str = "problem composition dynamic dimension is absent from space";
const FOREIGN_OPERAND_DIM: &str = "operand references a dimension absent from composition space";
const SCALAR_HAS_DIMS: &str = "scalar operand must have an empty dimension list";
const UNKNOWN_TENSOR_ID: &str = "problem composition references an undeclared tensor identifier";
const EMPTY_NODE_OUTPUTS: &str = "problem node must declare at least one output operand";
const FOREIGN_NODE_DIM: &str = "problem node references a dimension absent from composition space";
const INPUT_HAS_PRODUCER: &str = "external composition input cannot be produced by a node";
const MULTIPLE_PRODUCERS: &str = "operand tensor is produced by more than one node";
const UNPRODUCED_OUTPUT: &str = "external composition output is neither an input nor produced";
const NO_PRODUCED_OUTPUT: &str = "problem composition must have at least one produced output";
const CYCLE_DETECTED: &str = "problem composition contains a cycle";

/// Validates that a [`ProblemComposition`] is a well-formed DAG over one [`Space`].
#[derive(Debug, Default)]
pub struct CompositionValidator {}

impl CompositionValidator {
    /// Creates a validator instance.
    pub const fn new() -> Self {
        Self {}
    }

    /// Validates all declared operands, dimensions, producers, and acyclicity of `composition`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] on any structural violation.
    pub fn validate(&self, composition: &ProblemComposition) -> Result<(), Decline> {
        if composition.nodes.is_empty() {
            return unserved(EMPTY_COMPOSITION);
        }
        if composition.outputs.is_empty() {
            return unserved(EMPTY_COMPOSITION_OUTPUTS);
        }
        check_dims_in_space(
            &composition.space,
            &composition.dynamic_dims,
            FOREIGN_DYNAMIC_DIM,
        )?;
        let declared = collect_declared_tensors(&composition.space, &composition.operands)?;
        check_projection_refs(&composition.operands, &declared)?;
        check_tensors_declared(&composition.inputs, &declared)?;
        check_tensors_declared(&composition.outputs, &declared)?;
        let inputs: IdSet = composition.inputs.iter().map(TensorId::index).collect();
        let producers = collect_producers(composition, &declared, &inputs)?;
        check_outputs_available(&composition.outputs, &inputs, &producers)?;
        check_acyclic(&composition.nodes, &producers)
    }
}

fn unserved(why: &'static str) -> Result<(), Decline> {
    Err(Decline::Unserved { why })
}

fn check_dims_in_space(
    space: &Space,
    dims: &[Dimension],
    why: &'static str,
) -> Result<(), Decline> {
    for &dim in dims {
        if !space.contains(dim) {
            return unserved(why);
        }
    }
    Ok(())
}

fn collect_declared_tensors(space: &Space, operands: &[OperandSpec]) -> Result<IdSet, Decline> {
    let mut declared = IdSet::new();
    for operand in operands {
        if !declared.insert(operand.id.index()) {
            return Err(Decline::Unserved {
                why: DUPLICATE_TENSOR_ID,
            });
        }
        if operand.is_scalar && !operand.dims.is_empty() {
            return Err(Decline::Unserved {
                why: SCALAR_HAS_DIMS,
            });
        }
        check_dims_in_space(space, &operand.dims, FOREIGN_OPERAND_DIM)?;
    }
    Ok(declared)
}

fn check_projection_refs(operands: &[OperandSpec], declared: &IdSet) -> Result<(), Decline> {
    for operand in operands {
        if let Some(aux) = projection_tensor_ref(&operand.projection) {
            check_tensor_declared(aux, declared)?;
        }
    }
    Ok(())
}

fn projection_tensor_ref(projection: &ProjectionKind) -> Option<TensorId> {
    match projection {
        ProjectionKind::Shifted { offset_input } => Some(*offset_input),
        ProjectionKind::Indexed { table_input } | ProjectionKind::Slabbed { table_input, .. } => {
            Some(*table_input)
        }
        ProjectionKind::Paged {
            page_table_input, ..
        } => Some(*page_table_input),
        ProjectionKind::Direct
        | ProjectionKind::Windowed { .. }
        | ProjectionKind::Resampled { .. } => None,
    }
}

fn check_tensors_declared(tensors: &[TensorId], declared: &IdSet) -> Result<(), Decline> {
    for &tensor in tensors {
        check_tensor_declared(tensor, declared)?;
    }
    Ok(())
}

fn check_tensor_declared(tensor: TensorId, declared: &IdSet) -> Result<(), Decline> {
    if !declared.contains(tensor.index()) {
        return unserved(UNKNOWN_TENSOR_ID);
    }
    Ok(())
}

fn collect_producers(
    composition: &ProblemComposition,
    declared: &IdSet,
    inputs: &IdSet,
) -> Result<IdMap<NodeId>, Decline> {
    let mut node_ids = IdSet::new();
    let mut producers = IdMap::new();
    for node in &composition.nodes {
        validate_node(
            node,
            &composition.space,
            declared,
            inputs,
            &mut node_ids,
            &mut producers,
        )?;
    }
    Ok(producers)
}

fn validate_node(
    node: &ProblemNode,
    space: &Space,
    declared: &IdSet,
    inputs: &IdSet,
    node_ids: &mut IdSet,
    producers: &mut IdMap<NodeId>,
) -> Result<(), Decline> {
    if !node_ids.insert(node.id.index()) {
        return unserved(DUPLICATE_NODE_ID);
    }
    if node.outputs.is_empty() {
        return unserved(EMPTY_NODE_OUTPUTS);
    }
    check_dims_in_space(space, &node.subspace_dims, FOREIGN_NODE_DIM)?;
    check_problem_dims(&node.problem, space)?;
    check_tensors_declared(&node.inputs, declared)?;
    check_tensors_declared(&node.outputs, declared)?;
    check_problem_aux_tensors(&node.problem, declared)?;
    register_node_outputs(node, inputs, producers)
}

fn register_node_outputs(
    node: &ProblemNode,
    inputs: &IdSet,
    producers: &mut IdMap<NodeId>,
) -> Result<(), Decline> {
    for &output in &node.outputs {
        let index = output.index();
        if inputs.contains(index) {
            return unserved(INPUT_HAS_PRODUCER);
        }
        if producers.insert(index, node.id).is_some() {
            return unserved(MULTIPLE_PRODUCERS);
        }
    }
    Ok(())
}

fn check_problem_dims(problem: &ElementaryProblem, space: &Space) -> Result<(), Decline> {
    match problem {
        ElementaryProblem::Map(MapOp::GatedSilu { role_dim }) => {
            check_dims_in_space(space, &[*role_dim], FOREIGN_NODE_DIM)
        }
        ElementaryProblem::Map(_) => Ok(()),
        ElementaryProblem::Reduce { dims, .. }
        | ElementaryProblem::Contract { dims, .. }
        | ElementaryProblem::Scatter { dims, .. } => {
            check_dims_in_space(space, dims, FOREIGN_NODE_DIM)
        }
        ElementaryProblem::Scan { dim, .. } => {
            check_dims_in_space(space, &[*dim], FOREIGN_NODE_DIM)
        }
        ElementaryProblem::DomainTransform(DomainTransformKind::Fft { dim, .. }) => {
            check_dims_in_space(space, &[*dim], FOREIGN_NODE_DIM)
        }
    }
}

fn check_problem_aux_tensors(problem: &ElementaryProblem, declared: &IdSet) -> Result<(), Decline> {
    match problem {
        ElementaryProblem::Map(MapOp::RsqrtEps { eps_input }) => {
            check_tensor_declared(*eps_input, declared)
        }
        ElementaryProblem::Map(MapOp::Rotary {
            device_pos_input: Some(tensor),
        })
        | ElementaryProblem::Map(MapOp::AttentionMask {
            window_input: Some(tensor),
            ..
        })
        | ElementaryProblem::Reduce {
            runtime_k_input: Some(tensor),
            ..
        }
        | ElementaryProblem::Scatter {
            index_input: tensor,
            ..
        } => check_tensor_declared(*tensor, declared),
        _ => Ok(()),
    }
}

fn check_outputs_available(
    outputs: &[TensorId],
    inputs: &IdSet,
    producers: &IdMap<NodeId>,
) -> Result<(), Decline> {
    for &output in outputs {
        let index = output.index();
        if !inputs.contains(index) && !producers.contains_key(index) {
            return unserved(UNPRODUCED_OUTPUT);
        }
    }
    if !outputs
        .iter()
        .any(|output| producers.contains_key(output.index()))
    {
        return unserved(NO_PRODUCED_OUTPUT);
    }
    Ok(())
}

fn check_acyclic(nodes: &[ProblemNode], producers: &IdMap<NodeId>) -> Result<(), Decline> {
    if nodes.len() == 1 {
        let node = &nodes[0];
        if node.inputs.iter().any(|input| node.outputs.contains(input)) {
            return unserved(CYCLE_DETECTED);
        }
        return Ok(());
    }
    if !TopologicalOrderer::new().is_acyclic(nodes, producers) {
        return unserved(CYCLE_DETECTED);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubek_std::layout::ColumnRoles;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const FOREIGN: Dimension = Dimension(9);

    fn f32_operand(id: u16, dims: &[Dimension]) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
            storage_elem: ElemType::Float(FloatKind::F32),
            dims: dims.to_vec(),
            codebook: None,
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        }
    }

    #[test]
    fn rejects_empty_composition() {
        let comp = ProblemComposition {
            space: Space::new(&[(M, 4), (N, 4)]),
            operands: vec![],
            nodes: vec![],
            inputs: vec![],
            outputs: vec![],
            dynamic_dims: vec![],
        };
        assert!(CompositionValidator::new().validate(&comp).is_err());
    }

    #[test]
    fn rejects_cycle() {
        let comp = ProblemComposition {
            space: Space::new(&[(M, 4)]),
            operands: vec![f32_operand(0, &[M]), f32_operand(1, &[M])],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Map(MapOp::Silu),
                    inputs: vec![TensorId::new(1)],
                    outputs: vec![TensorId::new(0)],
                    subspace_dims: vec![M],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Map(MapOp::Exp2),
                    inputs: vec![TensorId::new(0)],
                    outputs: vec![TensorId::new(1)],
                    subspace_dims: vec![M],
                },
            ],
            inputs: vec![],
            outputs: vec![TensorId::new(1)],
            dynamic_dims: vec![],
        };
        assert_eq!(
            CompositionValidator::new().validate(&comp),
            Err(Decline::Unserved {
                why: CYCLE_DETECTED
            })
        );
    }

    #[test]
    fn rejects_foreign_dimension() {
        let comp = ProblemComposition {
            space: Space::new(&[(M, 4)]),
            operands: vec![f32_operand(0, &[M]), f32_operand(1, &[FOREIGN])],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Map(MapOp::Identity),
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1)],
                subspace_dims: vec![M],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            dynamic_dims: vec![],
        };
        assert_eq!(
            CompositionValidator::new().validate(&comp),
            Err(Decline::Unserved {
                why: FOREIGN_OPERAND_DIM
            })
        );
    }

    #[test]
    fn rejects_multiple_producers() {
        let comp = ProblemComposition {
            space: Space::new(&[(M, 4)]),
            operands: vec![f32_operand(0, &[M]), f32_operand(1, &[M])],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Map(MapOp::Silu),
                    inputs: vec![TensorId::new(0)],
                    outputs: vec![TensorId::new(1)],
                    subspace_dims: vec![M],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Map(MapOp::Exp2),
                    inputs: vec![TensorId::new(0)],
                    outputs: vec![TensorId::new(1)],
                    subspace_dims: vec![M],
                },
            ],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            dynamic_dims: vec![],
        };
        assert_eq!(
            CompositionValidator::new().validate(&comp),
            Err(Decline::Unserved {
                why: MULTIPLE_PRODUCERS
            })
        );
    }

    #[test]
    fn accepts_multi_output_composition() {
        let comp = ProblemComposition {
            space: Space::new(&[(M, 4)]),
            operands: vec![
                f32_operand(0, &[M]),
                f32_operand(1, &[M]),
                f32_operand(2, &[M]),
            ],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Map(MapOp::Identity),
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1), TensorId::new(2)],
                subspace_dims: vec![M],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1), TensorId::new(2)],
            dynamic_dims: vec![],
        };
        assert_eq!(CompositionValidator::new().validate(&comp), Ok(()));
    }

    #[test]
    fn rejects_empty_and_input_only_outputs() {
        let mut comp = ProblemComposition {
            space: Space::new(&[(M, 4)]),
            operands: vec![f32_operand(0, &[M]), f32_operand(1, &[M])],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Map(MapOp::Identity),
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1)],
                subspace_dims: vec![M],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![],
            dynamic_dims: vec![],
        };
        assert_eq!(
            CompositionValidator::new().validate(&comp),
            Err(Decline::Unserved {
                why: EMPTY_COMPOSITION_OUTPUTS
            })
        );
        comp.outputs = vec![TensorId::new(0)];
        assert_eq!(
            CompositionValidator::new().validate(&comp),
            Err(Decline::Unserved {
                why: NO_PRODUCED_OUTPUT
            })
        );
    }

    #[test]
    fn rejects_single_node_self_loop() {
        let comp = ProblemComposition {
            space: Space::new(&[(M, 4)]),
            operands: vec![f32_operand(70, &[M])],
            nodes: vec![ProblemNode {
                id: NodeId::new(90),
                problem: ElementaryProblem::Map(MapOp::Silu),
                inputs: vec![TensorId::new(70)],
                outputs: vec![TensorId::new(70)],
                subspace_dims: vec![M],
            }],
            inputs: vec![],
            outputs: vec![TensorId::new(70)],
            dynamic_dims: vec![],
        };
        assert_eq!(
            CompositionValidator::new().validate(&comp),
            Err(Decline::Unserved {
                why: CYCLE_DETECTED
            })
        );
    }

    #[test]
    fn accepts_sparse_high_ids() {
        let comp = ProblemComposition {
            space: Space::new(&[(M, 4)]),
            operands: vec![
                f32_operand(64, &[M]),
                f32_operand(500, &[M]),
                f32_operand(65_000, &[M]),
            ],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(100),
                    problem: ElementaryProblem::Map(MapOp::Silu),
                    inputs: vec![TensorId::new(500)],
                    outputs: vec![TensorId::new(65_000)],
                    subspace_dims: vec![M],
                },
                ProblemNode {
                    id: NodeId::new(200),
                    problem: ElementaryProblem::Map(MapOp::Exp2),
                    inputs: vec![TensorId::new(64)],
                    outputs: vec![TensorId::new(500)],
                    subspace_dims: vec![M],
                },
            ],
            inputs: vec![TensorId::new(64)],
            outputs: vec![TensorId::new(65_000)],
            dynamic_dims: vec![],
        };
        assert_eq!(CompositionValidator::new().validate(&comp), Ok(()));
    }
}
