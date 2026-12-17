//! Elementary [`ProblemComposition`] builders and `cubek-compose` delegation for
//! [`ReduceRoutineProblem`].

use cubecl::ir::ElemType;
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, Partitioning, Space};
use cubek_compose::problem::{ElementaryProblem, MapOp, ProblemComposition, ProblemNode};
use cubek_compose::settings::{ScopeSettings, UnitCompositionSettings};
use cubek_compose::{Candidate, ExecutionPlan, MapMicrokernel, MicrokernelNode};
use cubek_microkernel::reduce::{BATCH, PARTIALS, REDUCED, ReduceOperation, SLOTS};
use cubek_microkernel::zero::unit::UnitDirectZeroMicrokernel;
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::OuterScaleSpread;
use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
use cubek_std::routine::Grid;
use cubek_std::tensor::Placement;
use cubek_std::tune_key::LineAlignment;

use crate::kernels::{
    ReduceBlueprint, ReducePlanner, ReduceRoutineProblem, UNBOUND_LINES_NARROWER,
};

const OUTER_BATCH: Dimension = Dimension(4);
const UNEXPECTED_STAGE_COUNT: &str = "reduction compiled to an unexpected stage count";
const UNEXPECTED_MICROKERNEL: &str = "reduction prepared an unexpected microkernel node";

impl ReduceRoutineProblem {
    /// Reorders `[input, accumulator, out, index]` into the `[EA, EL, ER, E]` slot order expected
    /// by `cubek_compose` kernels.
    pub(crate) fn compose_elements(&self) -> [ElemType; 4] {
        let elements = self.compiled_elements();
        [elements[1], elements[0], elements[3], elements[2]]
    }

    /// Expresses this reduction problem as a mechanism-free [`ProblemComposition`] over its
    /// canonical `BATCH`, `REDUCED`, and `SLOTS` space.
    ///
    /// Two-output reductions (`with_indices`) emit two output operands on the reduction node.
    /// `Mean` is lowered into `Reduce(Add)` followed by `Map(Div)` against a scalar count leaf.
    pub fn to_composition(&self) -> ProblemComposition {
        let written = self.operation.written_per_row();
        let (space, batch_dims, dynamic_dims) = self.canonical_space();
        let input_dims: Vec<Dimension> = match self.lines_along() == REDUCED {
            true => batch_dims.iter().copied().chain([REDUCED]).collect(),
            false => core::iter::once(REDUCED)
                .chain(batch_dims.iter().copied())
                .collect(),
        };
        let out_dims = match written > 1 {
            true => batch_dims.iter().copied().chain([SLOTS]).collect(),
            false => batch_dims,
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
                    subspace_dims: input_dims,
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
            let mut subspace_dims = input_dims;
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
            dynamic_dims,
        }
    }

    pub(crate) fn zero_composition(&self) -> ProblemComposition {
        let (space, batch_dims, dynamic_dims) = self.canonical_space();
        let out_dims: Vec<Dimension> = match self.lines_along() == BATCH {
            true => core::iter::once(SLOTS).chain(batch_dims).collect(),
            false => batch_dims.into_iter().chain([SLOTS]).collect(),
        };
        ProblemComposition {
            space,
            operands: vec![native_operand(1, &out_dims, self.elements.out, false)],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Map(MapOp::Zero),
                inputs: Vec::new(),
                outputs: vec![TensorId::new(1)],
                subspace_dims: out_dims,
            }],
            inputs: Vec::new(),
            outputs: vec![TensorId::new(1)],
            dynamic_dims,
        }
    }

    pub(crate) fn bindings(
        &self,
        extra_input_alignments: [Option<ElemAlignment>; 2],
    ) -> Vec<OperandBindingSpec> {
        let mut input_start = combined_start_bytes(
            self.input_layout.start_bytes,
            self.elements.input,
            extra_input_alignments,
        );
        if self.contiguous.is_none() {
            input_start = self.elements.input.size().max(1) as u64;
        }
        let mut specs = vec![
            binding_spec(0, self.input_layout.elem_alignment, input_start),
            binding_spec(
                1,
                self.out_layout.elem_alignment,
                self.out_layout.start_bytes,
            ),
        ];
        if let Some(indices) = self.indices {
            specs.push(binding_spec(
                2,
                indices.layout.elem_alignment,
                indices.layout.start_bytes,
            ));
        }
        specs
    }

    pub(crate) fn unit_settings_for_planes(
        hw: &Hardware,
        plane_count: usize,
    ) -> UnitCompositionSettings {
        let limits = &hw.properties.hardware;
        let plane_width = hw
            .dispatch_plane_size()
            .min(limits.max_units_per_cube)
            .min(limits.max_cube_dim.0)
            .max(1);
        let planes = u32::try_from(plane_count).unwrap_or(u32::MAX);
        UnitCompositionSettings {
            units_per_cube_count: plane_width.saturating_mul(planes),
            ..UnitCompositionSettings::DEFAULT
        }
    }

    pub(crate) fn prepare_routine<M>(
        &self,
        hw: &Hardware,
        settings: ScopeSettings,
        extra_input_alignments: [Option<ElemAlignment>; 2],
        extract: impl FnOnce(&MicrokernelNode) -> Option<M>,
    ) -> Result<(ReduceBlueprint<M>, Grid), Decline> {
        let bindings = self.bindings(extra_input_alignments);
        let prepared =
            self.prepare_composed(hw, self.to_composition(), &bindings, settings, extract)?;
        if self.contiguous.is_none()
            && self.input_layout.elem_alignment.is_stored_piece()
            && self.input_layout.elem_alignment != ElemAlignment::stored_piece(1)
        {
            return Err(UNBOUND_LINES_NARROWER);
        }
        Ok(prepared)
    }

    pub(crate) fn prepare_zero_routine(
        &self,
        hw: &Hardware,
        settings: ScopeSettings,
    ) -> Result<(ReduceBlueprint<UnitDirectZeroMicrokernel>, Grid), Decline> {
        let out_start = match self.contiguous.is_none() {
            true => self.elements.out.size().max(1) as u64,
            false => self.out_layout.start_bytes,
        };
        let bindings = [binding_spec(1, self.out_layout.elem_alignment, out_start)];
        self.prepare_composed(
            hw,
            self.zero_composition(),
            &bindings,
            settings,
            |node| match node {
                MicrokernelNode::Map(MapMicrokernel::UnitZero(mk)) => Some(*mk),
                _ => None,
            },
        )
    }

    fn canonical_space(&self) -> (Space, Vec<Dimension>, Vec<Dimension>) {
        let rows = self.row_count();
        let reduced = self.reduced_extent();
        let written = self.operation.written_per_row();
        let inner = self.line_stays_in();
        if self.lines_along() == BATCH && inner > 0 && rows > inner && rows.is_multiple_of(inner) {
            (
                Space::new(&[
                    (OUTER_BATCH, rows / inner),
                    (BATCH, inner),
                    (REDUCED, reduced),
                    (SLOTS, written),
                ]),
                vec![OUTER_BATCH, BATCH],
                vec![OUTER_BATCH, BATCH, REDUCED],
            )
        } else {
            (
                Space::new(&[(BATCH, rows), (REDUCED, reduced), (SLOTS, written)]),
                vec![BATCH],
                vec![BATCH, REDUCED],
            )
        }
    }

    fn prepare_composed<M>(
        &self,
        hw: &Hardware,
        composition: ProblemComposition,
        bindings: &[OperandBindingSpec],
        settings: ScopeSettings,
        extract: impl FnOnce(&MicrokernelNode) -> Option<M>,
    ) -> Result<(ReduceBlueprint<M>, Grid), Decline> {
        let plan = ExecutionPlan::compile(hw, composition, bindings)?;
        let [stage] = plan.stages() else {
            return Err(Decline::Broken {
                condition: UNEXPECTED_STAGE_COUNT,
                cause: None,
            });
        };
        let prepared = Candidate::prepare_with_settings(hw, stage, &settings)?;
        let microkernel =
            prepared
                .blueprint()
                .node_at(0)
                .and_then(extract)
                .ok_or(Decline::Broken {
                    condition: UNEXPECTED_MICROKERNEL,
                    cause: None,
                })?;
        let prepared_part = &prepared.blueprint().partitioning;
        let lane_count = prepared.output_shape().width_count;
        let space = match prepared_part.space().contains(PARTIALS) {
            true => {
                let part = prepared_part.box_of(ComputeScope::Cube).extent(REDUCED);
                let partial_count = self.reduced_extent().div_ceil(part)
                    * self.operation.written_per_row()
                    * self.row_value_count_at_lane_count(lane_count);
                ReducePlanner::split_space_with_partial_count(self, partial_count)
            }
            false => self.space(),
        };
        Ok((
            ReduceBlueprint {
                microkernel,
                partitioning: Partitioning::new(space, prepared_part.levels().to_vec()),
                lane_count,
            },
            prepared.grid().clone(),
        ))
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
        ReduceOperation::TopK { .. } => Algebra::TopK,
        ReduceOperation::ArgTopK { .. } => Algebra::ArgTopK,
    }
}

fn binding_spec(id: u16, elem_alignment: ElemAlignment, start_bytes: u64) -> OperandBindingSpec {
    OperandBindingSpec {
        id: TensorId::new(id),
        alignment_bytes: 0,
        tile_order: None,
        placement: Placement {
            elem_alignment,
            start_bytes,
        },
        outer_scale_spread: OuterScaleSpread::Whole,
        static_dims: Vec::new(),
    }
}

fn combined_start_bytes(
    input_start_bytes: u64,
    input_elem: ElemType,
    extra: [Option<ElemAlignment>; 2],
) -> u64 {
    if extra.iter().all(Option::is_none) {
        return input_start_bytes;
    }
    let input_size = input_elem.size().max(1);
    let mut vectorization = Vectorization::new();
    vectorization.require(VectorRequirement::Aligned {
        operand: (),
        alignment: ElemAlignment::at_start(input_start_bytes, input_size),
    });
    for alignment in extra.into_iter().flatten() {
        vectorization.require(VectorRequirement::Aligned {
            operand: (),
            alignment,
        });
    }
    let width = vectorization.width((), |_| LineAlignment::MAX_LANE_COUNT);
    match width == LineAlignment::MAX_LANE_COUNT && input_start_bytes == 0 {
        true => 0,
        false => (width as u64).saturating_mul(input_size as u64),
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

    #[test]
    fn composed_estimate_matches_routine_estimate_across_scopes() {
        use crate::kernels::{
            CubeStagedReduceRoutine, HypercubeAtomicReduceRoutine,
            HypercubeLastArrivalReduceRoutine, PlaneShuffleReduceRoutine, ReduceWorkspaceCapacity,
            UnitDirectReduceRoutine, UnitDirectZeroReduceRoutine,
        };
        use core::num::NonZeroUsize;
        use cubek_compose::Candidate;
        use cubek_compose::settings::{
            CubeCompositionSettings, HypercubeCompositionSettings, HypercubeReduceMode,
            PlaneCompositionSettings, ScopeSettings,
        };
        use cubek_std::Hardware;
        use cubek_std::microkernel::KernelEstimate;
        use cubek_std::routine::Routine;

        fn with_workspace(mut problem: ReduceRoutineProblem) -> ReduceRoutineProblem {
            problem.workspace_capacity = Some(ReduceWorkspaceCapacity::UNBOUNDED);
            problem
        }

        fn assert_parity<R: Routine<Problem = ReduceRoutineProblem>>(
            hw: &Hardware,
            problem: &ReduceRoutineProblem,
            settings: &R::Settings,
            scope_settings: ScopeSettings,
        ) {
            let plan = ExecutionPlan::compile(
                hw,
                problem.to_composition(),
                &problem.bindings([None, None]),
            )
            .expect("compiles");
            let composed =
                Candidate::estimate_with_settings(hw, &plan.stages()[0], &scope_settings);
            match R::prepare(hw, problem, settings) {
                Ok((blueprint, grid)) => {
                    let mut expected = KernelEstimate::from(&grid);
                    R::estimate(problem, &blueprint, &grid, &mut expected);
                    assert!(expected.staging.is_some());
                    assert_eq!(composed, Some(expected), "{problem:?} {scope_settings:?}");
                }
                Err(_) => assert!(composed.is_none(), "{problem:?} {scope_settings:?}"),
            }
        }

        let f16 = ElemType::Float(FloatKind::F16);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let i32_elem = ElemType::Int(cubecl::ir::IntKind::I32);
        let mut misaligned = ReduceRoutineProblem::dense(&[16, 256], 1, ReduceOperation::Sum);
        misaligned.input_layout.start_bytes = 4;
        let f16_sum = ReduceRoutineProblem::of_shape(
            &[4, 1024],
            1,
            ReduceOperation::Sum,
            ReduceElements::for_operation(ReduceOperation::Sum, f16, None),
            ReduceOutputMode::Single,
        );
        let with_indices = ReduceRoutineProblem::of_shape(
            &[8, 512],
            1,
            ReduceOperation::ArgMax,
            ReduceElements::for_operation(ReduceOperation::Max, f32_elem, None),
            ReduceOutputMode::WithIndices,
        );
        let i32_arg_topk = ReduceRoutineProblem::of_shape(
            &[4, 64],
            1,
            ReduceOperation::ArgTopK { k: 4 },
            ReduceElements::for_operation(
                ReduceOperation::ArgTopK { k: 4 },
                i32_elem,
                Some(i32_elem),
            ),
            ReduceOutputMode::Single,
        );
        let problems = [
            with_workspace(ReduceRoutineProblem::dense(
                &[16, 256],
                1,
                ReduceOperation::Sum,
            )),
            with_workspace(ReduceRoutineProblem::dense(
                &[16, 256],
                1,
                ReduceOperation::Mean,
            )),
            with_workspace(ReduceRoutineProblem::dense(
                &[16, 256],
                0,
                ReduceOperation::Max,
            )),
            with_workspace(ReduceRoutineProblem::dense(
                &[2, 4, 2],
                0,
                ReduceOperation::Sum,
            )),
            with_workspace(ReduceRoutineProblem::dense(
                &[4, 64],
                1,
                ReduceOperation::TopK { k: 1 },
            )),
            with_workspace(ReduceRoutineProblem::dense(
                &[4, 64],
                1,
                ReduceOperation::ArgTopK { k: 3 },
            )),
            with_workspace(misaligned),
            with_workspace(f16_sum),
            with_workspace(with_indices),
            with_workspace(i32_arg_topk),
        ];

        for hw in [
            devices::h100(),
            devices::m2_pro(),
            devices::strix_halo(),
            devices::wgpu_no_subgroups(),
        ] {
            for problem in &problems {
                for s in UnitDirectReduceRoutine::settings(&hw) {
                    let scope = ScopeSettings::Unit(
                        ReduceRoutineProblem::unit_settings_for_planes(&hw, s.plane_count),
                    );
                    assert_parity::<UnitDirectReduceRoutine>(&hw, problem, &s, scope);
                }
                for s in UnitDirectZeroReduceRoutine::settings(&hw) {
                    let scope = ScopeSettings::Unit(
                        ReduceRoutineProblem::unit_settings_for_planes(&hw, s.plane_count),
                    );
                    let bindings = [super::binding_spec(
                        1,
                        problem.out_layout.elem_alignment,
                        problem.out_layout.start_bytes,
                    )];
                    let plan = ExecutionPlan::compile(&hw, problem.zero_composition(), &bindings)
                        .expect("zero compiles");
                    let composed =
                        Candidate::estimate_with_settings(&hw, &plan.stages()[0], &scope);
                    match UnitDirectZeroReduceRoutine::prepare(&hw, problem, &s) {
                        Ok((blueprint, grid)) => {
                            let mut expected = KernelEstimate::from(&grid);
                            UnitDirectZeroReduceRoutine::estimate(
                                problem,
                                &blueprint,
                                &grid,
                                &mut expected,
                            );
                            assert_eq!(composed, Some(expected), "zero {problem:?}");
                        }
                        Err(_) => assert!(composed.is_none(), "zero {problem:?}"),
                    }
                }
                for s in PlaneShuffleReduceRoutine::settings(&hw) {
                    let scope = ScopeSettings::Plane(PlaneCompositionSettings {
                        planes_per_cube_count: s.plane_count as u32,
                        ..PlaneCompositionSettings::DEFAULT
                    });
                    assert_parity::<PlaneShuffleReduceRoutine>(&hw, problem, &s, scope);
                }
                for s in CubeStagedReduceRoutine::settings(&hw) {
                    let scope = ScopeSettings::Cube(CubeCompositionSettings {
                        planes_per_cube_count: s.microkernel.plane_count as u32,
                        ..CubeCompositionSettings::DEFAULT
                    });
                    assert_parity::<CubeStagedReduceRoutine>(&hw, problem, &s, scope);
                }
                for s in HypercubeLastArrivalReduceRoutine::settings(&hw) {
                    let scope = ScopeSettings::Hypercube(HypercubeCompositionSettings {
                        cube: CubeCompositionSettings {
                            planes_per_cube_count: s.microkernel.plane_count as u32,
                            lines_per_unit_count: NonZeroUsize::new(s.unit_line_count),
                            ..CubeCompositionSettings::DEFAULT
                        },
                        reduce_mode: HypercubeReduceMode::LastArrival,
                        ..HypercubeCompositionSettings::DEFAULT
                    });
                    assert_parity::<HypercubeLastArrivalReduceRoutine>(&hw, problem, &s, scope);
                }
                for s in HypercubeAtomicReduceRoutine::settings(&hw) {
                    let scope = ScopeSettings::Hypercube(HypercubeCompositionSettings {
                        cube: CubeCompositionSettings {
                            planes_per_cube_count: s.microkernel.plane_count as u32,
                            lines_per_unit_count: NonZeroUsize::new(s.unit_line_count),
                            ..CubeCompositionSettings::DEFAULT
                        },
                        reduce_mode: HypercubeReduceMode::Atomic,
                        ..HypercubeCompositionSettings::DEFAULT
                    });
                    assert_parity::<HypercubeAtomicReduceRoutine>(&hw, problem, &s, scope);
                }
            }
        }
    }
}
