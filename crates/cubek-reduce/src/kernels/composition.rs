//! [`Composable`] implementation and `cubek-compose` preparation ([`ReducePreparer`]) for
//! [`ReduceRoutineProblem`].

use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, Monoid, Partitioning, Space};
use cubek_compose::problem::{MapOp, ProblemComposition};
use cubek_compose::settings::{
    CubeCompositionSettings, HypercubeCompositionSettings, HypercubeReduceMode, ScopeSettings,
    UnitCompositionSettings,
};
use cubek_compose::{
    Candidate, Composable, ExecutionPlan, MapMicrokernel, MicrokernelNode, StagePlan,
};
use cubek_microkernel::reduce::{BATCH, PARTIALS, REDUCED, ReduceOperation, SLOTS};
use cubek_microkernel::zero::unit::UnitDirectZeroMicrokernel;
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::operand::{OperandBindingSpec, TensorId};
use cubek_std::routine::Grid;
use cubek_std::tensor::Placement;
use cubek_std::tune_key::LineAlignment;
use std::borrow::Cow;

use crate::kernels::{
    ReduceBlueprint, ReduceIndices, ReducePlanner, ReduceRoutineProblem, UNBOUND_LINES_NARROWER,
};

const OUTER_BATCH: Dimension = Dimension(4);
const UNEXPECTED_COMPOSITION_SHAPE: &str =
    "reduction composition did not match expected operand arity";
const UNEXPECTED_STAGE_COUNT: &str = "reduction compiled to an unexpected stage count";
const UNEXPECTED_MICROKERNEL: &str = "reduction prepared an unexpected microkernel node";

impl Composable for ReduceRoutineProblem {
    fn to_composition(&self) -> ProblemComposition {
        let has_slots = self.operation.written_per_row() > 1;
        let CanonicalSpace {
            space,
            batch_dims,
            batch_len,
            dynamic_dims,
            dynamic_len,
        } = canonical_space(self);
        let batch = &batch_dims[..batch_len];
        let mut input_buf = [REDUCED; 3];
        let input_len = batch_len + 1;
        match self.lines_along() == REDUCED {
            true => {
                input_buf[..batch_len].copy_from_slice(batch);
                input_buf[batch_len] = REDUCED;
            }
            false => {
                input_buf[0] = REDUCED;
                input_buf[1..1 + batch_len].copy_from_slice(batch);
            }
        }
        let mut out_buf = [SLOTS; 3];
        out_buf[..batch_len].copy_from_slice(batch);
        let out_len = match has_slots {
            true => {
                out_buf[batch_len] = SLOTS;
                batch_len + 1
            }
            false => batch_len,
        };
        let mut pc = ProblemComposition::new(space);
        let input = pc.input(&input_buf[..input_len]);
        let (out, indices) = build_reduce_output(
            &mut pc,
            input,
            self.operation,
            self.indices.is_some(),
            has_slots,
            &out_buf[..out_len],
        );
        pc.output(out);
        if let Some(idx) = indices {
            pc.output(idx);
        }
        pc.dynamic(&dynamic_dims[..dynamic_len]);
        pc
    }

    fn to_bindings(
        &self,
        composition: &ProblemComposition,
    ) -> Result<Vec<OperandBindingSpec>, Decline> {
        let (input, count) = match (
            self.operation == ReduceOperation::Mean,
            composition.inputs(),
        ) {
            (true, [input, count]) => (*input, Some(*count)),
            (false, [input]) => (*input, None),
            _ => {
                return Err(Decline::Broken {
                    condition: UNEXPECTED_COMPOSITION_SHAPE,
                    cause: None,
                });
            }
        };
        let (out, indices_id) = match (self.indices.is_some(), composition.outputs()) {
            (true, [out, idx]) => (*out, Some(*idx)),
            (false, [out]) => (*out, None),
            _ => {
                return Err(Decline::Broken {
                    condition: UNEXPECTED_COMPOSITION_SHAPE,
                    cause: None,
                });
            }
        };
        let input_start = match self.contiguous.is_none() {
            true => non_zero_elem_start_bytes(self.elements.input),
            false => self.input_layout.start_bytes,
        };
        let mut specs = vec![
            OperandBindingSpec::plain(input, self.elements.input).with_placement(Placement {
                elem_alignment: self.input_layout.elem_alignment,
                start_bytes: input_start,
            }),
            OperandBindingSpec::plain(out, self.elements.out)
                .with_accumulator_elem(self.elements.accumulator)
                .with_placement(Placement {
                    elem_alignment: self.out_layout.elem_alignment,
                    start_bytes: self.out_layout.start_bytes,
                }),
        ];
        push_count_binding(&mut specs, count, self.elements.accumulator);
        push_indices_binding(&mut specs, self.indices, indices_id);
        Ok(specs)
    }
}

/// Prepares [`ReduceRoutineProblem`] launches and scope settings through `cubek-compose`.
pub struct ReducePreparer;

impl ReducePreparer {
    /// Reorders `[input, accumulator, out, index]` into the `[EA, EL, ER, E]` slot order expected
    /// by `cubek_compose` kernels.
    pub fn compose_elements(problem: &ReduceRoutineProblem) -> [ElemType; 4] {
        let elements = problem.compiled_elements();
        [elements[1], elements[0], elements[3], elements[2]]
    }

    /// Builds [`UnitCompositionSettings`] covering `plane_count` dispatch planes on `hw`.
    pub fn unit_settings_for_planes(hw: &Hardware, plane_count: usize) -> UnitCompositionSettings {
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

    /// Builds hypercube [`ScopeSettings`] for `plane_count`, `unit_line_count`, and `reduce_mode`.
    pub fn hypercube_settings(
        plane_count: usize,
        unit_line_count: usize,
        reduce_mode: HypercubeReduceMode,
    ) -> ScopeSettings {
        ScopeSettings::Hypercube(HypercubeCompositionSettings {
            cube: CubeCompositionSettings {
                planes_per_cube_count: u32::try_from(plane_count).unwrap_or(u32::MAX),
                lines_per_unit_count: NonZeroUsize::new(unit_line_count),
                ..CubeCompositionSettings::DEFAULT
            },
            reduce_mode,
            ..HypercubeCompositionSettings::DEFAULT
        })
    }

    /// Plans `problem` into its single `cubek-compose` [`StagePlan`] so multiple routines or
    /// settings can prepare against the same stage without re-running composition planning.
    ///
    /// # Errors
    ///
    /// Returns any [`Decline`] raised by [`ExecutionPlan::plan_composable`], or
    /// [`Decline::Broken`] if the reduction does not plan to exactly one stage.
    pub fn plan_stage(hw: &Hardware, problem: &ReduceRoutineProblem) -> Result<StagePlan, Decline> {
        let plan = ExecutionPlan::plan_composable(hw, problem)?;
        let [stage] = plan.stages() else {
            return Err(Decline::Broken {
                condition: UNEXPECTED_STAGE_COUNT,
                cause: None,
            });
        };
        Ok(stage.clone())
    }

    /// Prepares a pre-planned reduction `stage` for `problem` and `settings`, checking unbound
    /// line-width constraints without re-running [`ExecutionPlan::plan_composable`].
    ///
    /// Assumes `stage` was produced by [`plan_stage`](Self::plan_stage) for `problem` on `hw`.
    pub fn prepare_stage<M>(
        problem: &ReduceRoutineProblem,
        hw: &Hardware,
        stage: &StagePlan,
        settings: ScopeSettings,
        extract: impl FnOnce(&MicrokernelNode) -> Option<M>,
    ) -> Result<(ReduceBlueprint<M>, Grid), Decline> {
        let prepared = Self::finish_stage(problem, hw, stage, settings, extract)?;
        check_unbound_non_contiguous(problem)?;
        Ok(prepared)
    }

    /// Plans and prepares `problem` through `cubek-compose` for `settings` and
    /// `extra_input_alignments`, extracting the single prepared microkernel node with `extract`.
    ///
    /// Assumes `problem` has passed routine admission on `hw`.
    pub fn prepare_routine<M>(
        problem: &ReduceRoutineProblem,
        hw: &Hardware,
        settings: ScopeSettings,
        extra_input_alignments: [Option<ElemAlignment>; 2],
        extract: impl FnOnce(&MicrokernelNode) -> Option<M>,
    ) -> Result<(ReduceBlueprint<M>, Grid), Decline> {
        let adjusted = with_extra_input_alignments(problem, extra_input_alignments);
        let prepared = Self::prepare_composed(&adjusted, hw, settings, extract)?;
        check_unbound_non_contiguous(problem)?;
        Ok(prepared)
    }

    /// Returns whether `extra_input_alignments` leaves `problem`'s effective input start alignment
    /// unchanged so a pre-planned [`StagePlan`] for `problem` can be reused directly.
    pub(crate) fn extra_alignments_preserve_start(
        problem: &ReduceRoutineProblem,
        extra: [Option<ElemAlignment>; 2],
    ) -> bool {
        combined_start_bytes(
            problem.input_layout.start_bytes,
            problem.elements.input,
            extra,
        ) == problem.input_layout.start_bytes
    }

    /// Plans and prepares the output-zeroing stage for `problem` through `cubek-compose`.
    ///
    /// Assumes `problem` has passed zero-routine admission on `hw`.
    pub fn prepare_zero_routine(
        problem: &ReduceRoutineProblem,
        hw: &Hardware,
        settings: ScopeSettings,
    ) -> Result<(ReduceBlueprint<UnitDirectZeroMicrokernel>, Grid), Decline> {
        let out_start = match problem.contiguous.is_none() {
            true => non_zero_elem_start_bytes(problem.elements.out),
            false => problem.out_layout.start_bytes,
        };
        let (composition, out_id) = Self::zero_composition(problem);
        let bindings = [
            OperandBindingSpec::plain(out_id, problem.elements.out).with_placement(Placement {
                elem_alignment: problem.out_layout.elem_alignment,
                start_bytes: out_start,
            }),
        ];
        let plan = ExecutionPlan::plan(hw, composition, &bindings)?;
        Self::finish_prepared(problem, hw, &plan, settings, |node| match node {
            MicrokernelNode::Map(MapMicrokernel::UnitZero(mk)) => Some(*mk),
            _ => None,
        })
    }
}

impl ReducePreparer {
    fn zero_composition(problem: &ReduceRoutineProblem) -> (ProblemComposition, TensorId) {
        let CanonicalSpace {
            space,
            batch_dims,
            batch_len,
            dynamic_dims,
            dynamic_len,
        } = canonical_space(problem);
        let batch = &batch_dims[..batch_len];
        let mut out_buf = [SLOTS; 3];
        let out_len = batch_len + 1;
        match problem.lines_along() == BATCH {
            true => {
                out_buf[0] = SLOTS;
                out_buf[1..1 + batch_len].copy_from_slice(batch);
            }
            false => {
                out_buf[..batch_len].copy_from_slice(batch);
                out_buf[batch_len] = SLOTS;
            }
        }
        let mut pc = ProblemComposition::new(space);
        let out = pc.map_into(MapOp::Zero, &[], &out_buf[..out_len]);
        pc.output(out).dynamic(&dynamic_dims[..dynamic_len]);
        (pc, out)
    }

    fn prepare_composed<M>(
        problem: &ReduceRoutineProblem,
        hw: &Hardware,
        settings: ScopeSettings,
        extract: impl FnOnce(&MicrokernelNode) -> Option<M>,
    ) -> Result<(ReduceBlueprint<M>, Grid), Decline> {
        let plan = ExecutionPlan::plan_composable(hw, problem)?;
        Self::finish_prepared(problem, hw, &plan, settings, extract)
    }

    fn finish_prepared<M>(
        problem: &ReduceRoutineProblem,
        hw: &Hardware,
        plan: &ExecutionPlan,
        settings: ScopeSettings,
        extract: impl FnOnce(&MicrokernelNode) -> Option<M>,
    ) -> Result<(ReduceBlueprint<M>, Grid), Decline> {
        let [stage] = plan.stages() else {
            return Err(Decline::Broken {
                condition: UNEXPECTED_STAGE_COUNT,
                cause: None,
            });
        };
        Self::finish_stage(problem, hw, stage, settings, extract)
    }

    fn finish_stage<M>(
        problem: &ReduceRoutineProblem,
        hw: &Hardware,
        stage: &StagePlan,
        settings: ScopeSettings,
        extract: impl FnOnce(&MicrokernelNode) -> Option<M>,
    ) -> Result<(ReduceBlueprint<M>, Grid), Decline> {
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
        let prepared_part = prepared.blueprint().partitioning();
        let lane_count = prepared.output_shape().width_count;
        let space = match prepared_part.space().contains(PARTIALS) {
            true => split_space_for_prepared(problem, prepared_part, lane_count),
            false => problem.space(),
        };
        Ok((
            ReduceBlueprint {
                microkernel,
                partitioning: Partitioning::new(space, prepared_part.levels().to_vec()),
                lane_count,
                composed: prepared.blueprint().clone(),
            },
            prepared.grid().clone(),
        ))
    }
}

fn check_unbound_non_contiguous(problem: &ReduceRoutineProblem) -> Result<(), Decline> {
    if problem.contiguous.is_none()
        && problem.input_layout.elem_alignment.is_stored_piece()
        && problem.input_layout.elem_alignment != ElemAlignment::stored_piece(1)
    {
        return Err(UNBOUND_LINES_NARROWER);
    }
    Ok(())
}

fn with_extra_input_alignments(
    problem: &ReduceRoutineProblem,
    extra: [Option<ElemAlignment>; 2],
) -> Cow<'_, ReduceRoutineProblem> {
    let start_bytes = combined_start_bytes(
        problem.input_layout.start_bytes,
        problem.elements.input,
        extra,
    );
    if start_bytes == problem.input_layout.start_bytes {
        return Cow::Borrowed(problem);
    }
    let mut adjusted = problem.clone();
    adjusted.input_layout.start_bytes = start_bytes;
    Cow::Owned(adjusted)
}

fn non_zero_elem_start_bytes(elem: ElemType) -> u64 {
    elem.size().max(1) as u64
}

fn push_count_binding(
    specs: &mut Vec<OperandBindingSpec>,
    count: Option<TensorId>,
    accumulator: ElemType,
) {
    if let Some(count_id) = count {
        specs.push(OperandBindingSpec::plain(count_id, accumulator));
    }
}

fn push_indices_binding(
    specs: &mut Vec<OperandBindingSpec>,
    indices: Option<ReduceIndices>,
    idx: Option<TensorId>,
) {
    if let (Some(indices), Some(idx_id)) = (indices, idx) {
        specs.push(
            OperandBindingSpec::plain(idx_id, indices.element).with_placement(Placement {
                elem_alignment: indices.layout.elem_alignment,
                start_bytes: indices.layout.start_bytes,
            }),
        );
    }
}

fn build_reduce_output(
    pc: &mut ProblemComposition,
    input: TensorId,
    operation: ReduceOperation,
    has_indices: bool,
    has_slots: bool,
    out_dims: &[Dimension],
) -> (TensorId, Option<TensorId>) {
    match operation == ReduceOperation::Mean {
        true => build_mean_output(pc, input),
        false => build_non_mean_output(
            pc,
            input,
            algebra_of(operation),
            has_indices,
            has_slots,
            out_dims,
        ),
    }
}

fn build_mean_output(pc: &mut ProblemComposition, input: TensorId) -> (TensorId, Option<TensorId>) {
    let sum = pc.reduce(input, Monoid::Sum, &[REDUCED]);
    let count = pc.scalar();
    (pc.map(MapOp::Div, &[sum, count]), None)
}

fn build_non_mean_output(
    pc: &mut ProblemComposition,
    input: TensorId,
    algebra: Algebra,
    has_indices: bool,
    has_slots: bool,
    out_dims: &[Dimension],
) -> (TensorId, Option<TensorId>) {
    match (has_indices, has_slots) {
        (true, _) => build_indexed_reduce_output(pc, input, algebra, out_dims),
        (false, true) => (
            pc.reduce_into(input, algebra, &[REDUCED], out_dims, None),
            None,
        ),
        (false, false) => (pc.reduce(input, algebra, &[REDUCED]), None),
    }
}

fn build_indexed_reduce_output(
    pc: &mut ProblemComposition,
    input: TensorId,
    algebra: Algebra,
    out_dims: &[Dimension],
) -> (TensorId, Option<TensorId>) {
    let (out, idx) = pc.reduce_indexed(input, algebra, &[REDUCED], out_dims, None);
    (out, Some(idx))
}

struct CanonicalSpace {
    space: Space,
    batch_dims: [Dimension; 2],
    batch_len: usize,
    dynamic_dims: [Dimension; 3],
    dynamic_len: usize,
}

fn canonical_space(problem: &ReduceRoutineProblem) -> CanonicalSpace {
    let rows = problem.row_count();
    let reduced = problem.reduced_extent();
    let written = problem.operation.written_per_row();
    let inner = problem.line_stays_in();
    if problem.lines_along() == BATCH && inner > 0 && rows > inner && rows.is_multiple_of(inner) {
        CanonicalSpace {
            space: Space::new(&[
                (OUTER_BATCH, rows / inner),
                (BATCH, inner),
                (REDUCED, reduced),
                (SLOTS, written),
            ]),
            batch_dims: [OUTER_BATCH, BATCH],
            batch_len: 2,
            dynamic_dims: [OUTER_BATCH, BATCH, REDUCED],
            dynamic_len: 3,
        }
    } else {
        CanonicalSpace {
            space: Space::new(&[(BATCH, rows), (REDUCED, reduced), (SLOTS, written)]),
            batch_dims: [BATCH, BATCH],
            batch_len: 1,
            dynamic_dims: [BATCH, REDUCED, REDUCED],
            dynamic_len: 2,
        }
    }
}

fn split_space_for_prepared(
    problem: &ReduceRoutineProblem,
    prepared_part: &Partitioning,
    lane_count: usize,
) -> Space {
    let part = prepared_part.box_of(ComputeScope::Cube).extent(REDUCED);
    let partial_count = problem.reduced_extent().div_ceil(part)
        * problem.operation.written_per_row()
        * problem.row_value_count_at_lane_count(lane_count);
    ReducePlanner::split_space_with_partial_count(problem, partial_count)
}

fn algebra_of(operation: ReduceOperation) -> Algebra {
    match operation {
        ReduceOperation::Sum | ReduceOperation::Mean => Algebra::Monoid(Monoid::Sum),
        ReduceOperation::Prod => Algebra::Monoid(Monoid::Prod),
        ReduceOperation::Max => Algebra::Monoid(Monoid::Max),
        ReduceOperation::Min => Algebra::Monoid(Monoid::Min),
        ReduceOperation::MaxAbs => Algebra::MaxAbs,
        ReduceOperation::Any => Algebra::Or,
        ReduceOperation::All => Algebra::And,
        ReduceOperation::ArgMax => Algebra::ArgMax,
        ReduceOperation::ArgMin => Algebra::ArgMin,
        ReduceOperation::TopK { .. } => Algebra::TopK,
        ReduceOperation::ArgTopK { .. } => Algebra::ArgTopK,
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

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_compose::ExecutionPlan;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;

    use super::ReducePreparer;
    use crate::kernels::{ReduceElements, ReduceOutputMode, ReduceRoutineProblem};

    #[test]
    fn every_reduce_operation_compiles_into_one_stage() {
        let hw = devices::h100();
        let f32_elem = ElemType::Float(FloatKind::F32);
        let ops = [
            (ReduceOperation::Sum, false),
            (ReduceOperation::Prod, false),
            (ReduceOperation::Mean, false),
            (ReduceOperation::Max, false),
            (ReduceOperation::Min, false),
            (ReduceOperation::MaxAbs, false),
            (ReduceOperation::Any, false),
            (ReduceOperation::All, false),
            (ReduceOperation::ArgMax, false),
            (ReduceOperation::ArgMin, false),
            (ReduceOperation::TopK { k: 4 }, true),
            (ReduceOperation::ArgTopK { k: 4 }, true),
        ];
        for (op, is_selection) in ops {
            let elements = ReduceElements::for_operation(op, f32_elem, Some(f32_elem));
            let problem =
                ReduceRoutineProblem::of_shape(&[4, 32], 1, op, elements, ReduceOutputMode::Single);
            let plan =
                ExecutionPlan::plan_composable(&hw, &problem).expect("reduce composition compiles");
            assert_eq!(plan.stages().len(), 1, "{op:?}");
            let stage = &plan.stages()[0].problem;
            assert_eq!(stage.has_selection(), is_selection, "{op:?}");
            assert_eq!(stage.has_reduction(), !is_selection, "{op:?}");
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
        let plan = ExecutionPlan::plan_composable(&hw, &problem)
            .expect("with-indices composition compiles");
        assert_eq!(plan.stages().len(), 1);
        assert_eq!(plan.stages()[0].problem.outputs().len(), 2);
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
            let plan = ExecutionPlan::plan_composable(hw, problem).expect("compiles");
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
                    let scope = ScopeSettings::Unit(ReducePreparer::unit_settings_for_planes(
                        &hw,
                        s.plane_count,
                    ));
                    assert_parity::<UnitDirectReduceRoutine>(&hw, problem, &s, scope);
                }
                for s in UnitDirectZeroReduceRoutine::settings(&hw) {
                    let scope = ScopeSettings::Unit(ReducePreparer::unit_settings_for_planes(
                        &hw,
                        s.plane_count,
                    ));
                    let (composition, out_id) = ReducePreparer::zero_composition(problem);
                    let bindings = [
                        super::OperandBindingSpec::plain(out_id, problem.elements.out)
                            .with_placement(super::Placement {
                                elem_alignment: problem.out_layout.elem_alignment,
                                start_bytes: problem.out_layout.start_bytes,
                            }),
                    ];
                    let plan =
                        ExecutionPlan::plan(&hw, composition, &bindings).expect("zero compiles");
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
