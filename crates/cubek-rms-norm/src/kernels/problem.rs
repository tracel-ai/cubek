//! The problem a routine computes.

use crate::kernels::{RmsNormBlueprint, RmsNormPartitioning};
use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Monoid, Space};
use cubecl::tune::Work;
use cubek_compose::problem::{MapOp, ProblemComposition};
use cubek_compose::settings::ScopeSettings;
use cubek_compose::{Candidate, Composable, ExecutionPlan, MicrokernelNode};
use cubek_microkernel::row_reduce::{
    B, D, R, RowReduceOperand, RowReduceProgram, RowReduceWorkItem,
};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream};
use cubek_std::operand::{OperandBindingSpec, TensorId};
use cubek_std::routine::{EstimatedProblem, Grid};
use cubek_std::tensor::Placement;

const UNEXPECTED_COMPOSITION_SHAPE: &str =
    "RMS normalization composition did not match expected operand arity";
const UNEXPECTED_STAGE_COUNT: &str = "RMS normalization compiled to an unexpected stage count";
const UNEXPECTED_MICROKERNEL: &str = "RMS normalization prepared an unexpected microkernel node";

/// One value per RMS-norm operand (`input`, `weight`, `out`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RmsNormOperands<T> {
    /// Value for the input rows operand.
    pub input: T,
    /// Value for the per-element weight operand.
    pub weight: T,
    /// Value for the output rows operand.
    pub out: T,
}

impl<T: Copy> RmsNormOperands<T> {
    /// Value associated with `operand`.
    pub fn get(&self, operand: RowReduceOperand) -> T {
        match operand {
            RowReduceOperand::Input => self.input,
            RowReduceOperand::Aux => self.weight,
            RowReduceOperand::Out => self.out,
        }
    }
}

/// `out[b, r] = input[b, r] / sqrt(mean(input[b, r]²) + epsilon) · weight` over `batch` entries
/// of `rows` rows of `dim` elements, as the host describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RmsNormRoutineProblem {
    pub batch: usize,
    pub rows: usize,
    pub dim: usize,
    /// The element every operand is stored in.
    pub element: ElemType,
    /// The alignment of each operand's buffer in elements, over the dimensions this kind names.
    pub elem_alignments: RmsNormOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start.
    pub start_bytes: RmsNormOperands<u64>,
    /// How the output's rows are stored.
    pub store: RowStore,
}

impl RmsNormRoutineProblem {
    /// What every microkernel of this problem is handed, its operands bound at most `width` wide.
    ///
    /// # Assumptions
    ///
    /// - `width` is at least one and divides the dim.
    ///
    /// # Guarantees
    ///
    /// - The problem's element, dim, store, and `program`, at `width`.
    pub fn work_item_at_width(&self, program: RowReduceProgram, width: usize) -> RowReduceWorkItem {
        RowReduceWorkItem {
            program,
            element: self.element,
            dim_count: self.dim,
            store: self.store,
            lane_count: width,
        }
    }

    /// The widest width the operands bind at on `hw`: what their binding requires
    /// ([`binding_requirements`](Self::binding_requirements)), each read along the whole row, beside the
    /// others, settled at the device's widest read.
    ///
    /// # Guarantees
    ///
    /// - At least one, at most the device's widest read of the element, and dividing the dim.
    pub fn widest_width(&self, hw: &Hardware) -> usize {
        let mut vectorization = Vectorization::new();
        for requirement in
            RowReduceOperand::along_run(self.dim, true).chain(self.binding_requirements())
        {
            vectorization.require(requirement);
        }
        vectorization.width(RowReduceOperand::Input, |_| hw.vector_ceiling(self.element))
    }

    /// What binding the operands requires of their width: each buffer's alignment and where its
    /// view starts.
    ///
    /// # Guarantees
    ///
    /// - Two alignments for each operand: its buffer's, and its view's start.
    pub fn binding_requirements(
        &self,
    ) -> impl Iterator<Item = VectorRequirement<RowReduceOperand>> + '_ {
        RowReduceOperand::ALL.into_iter().flat_map(move |operand| {
            let start = ElemAlignment::at_start(self.start_bytes.get(operand), self.element.size());
            [self.elem_alignments.get(operand), start]
                .map(|alignment| VectorRequirement::Aligned { operand, alignment })
        })
    }

    /// Every dimension of the problem at its extent, its rows and its dim as the store states them:
    /// what a routine partitions.
    ///
    /// # Guarantees
    ///
    /// - Its rows' dimensions multiply to the problem's rows, and its width's to its dim.
    pub fn space(&self) -> Space {
        let dimensions = [
            vec![(B, self.batch)],
            self.store.rows_dimensions(self.rows),
            self.store.width_dimensions(self.dim),
        ]
        .concat();
        Space::new(&dimensions)
    }

    /// How one cube walks `rows` ([`RmsNormCubeRows`]): every row read once and written once, the
    /// weight read once, in one stage held while it computes.
    ///
    /// # Guarantees
    ///
    /// - One stage, its reads and writes the global streams the cube moves, nothing shared.
    pub fn cube_staging(&self, rows: RmsNormCubeRows) -> CubeStaging {
        let size = self.element.size();
        let stream = |elements: usize| GlobalStream::new((elements * size) as u64, rows.run * size);
        CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: (4 * rows.rows * self.dim) as f64,
            reads: vec![stream(rows.rows * self.dim), stream(self.dim)],
            writes: vec![stream(rows.rows * self.dim)],
            stages: 1,
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: 0,
        }
    }

    /// A problem of dense operands of `element`, their views starting where their buffers do, one
    /// batch entry holding every row: what a key describes, and what a routine's pure tests
    /// prepare against.
    pub fn dense(rows: usize, dim: usize, element: ElemType) -> Self {
        let row = ElemAlignment::dense_rows(dim);
        Self {
            batch: 1,
            rows,
            dim,
            element,
            elem_alignments: RmsNormOperands {
                input: row,
                weight: row,
                out: row,
            },
            start_bytes: RmsNormOperands {
                input: 0,
                weight: 0,
                out: 0,
            },
            store: RowStore::Plain,
        }
    }

    /// This problem, its rows stored as `store` says.
    pub fn stored(self, store: RowStore) -> Self {
        Self { store, ..self }
    }
}

impl RmsNormRoutineProblem {
    /// Plans and prepares this problem through `cubek-compose` for `settings`, extracting the
    /// single prepared microkernel node with `extract` and reusing the prepared launch's settled
    /// vector width and partitioning.
    pub(crate) fn prepare_routine<M>(
        &self,
        hw: &Hardware,
        settings: ScopeSettings,
        extract: impl FnOnce(&MicrokernelNode) -> Option<M>,
    ) -> Result<(RmsNormBlueprint<M>, Grid), Decline> {
        let plan = ExecutionPlan::plan_composable(hw, self)?;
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
        let partitioning = RmsNormPartitioning::from_prepared(
            self.space(),
            prepared.blueprint().partitioning(),
            self.store,
        );
        let stage = self.store.cube_stage(&partitioning.cube_box());
        let blueprint = RmsNormBlueprint {
            microkernel,
            partitioning,
            width: prepared.output_shape().width_count,
            stage,
            composed: Some(prepared.blueprint().clone()),
        };
        Ok((blueprint, prepared.grid().clone()))
    }
}

impl Composable for RmsNormRoutineProblem {
    fn to_composition(&self) -> ProblemComposition {
        let mut pc = ProblemComposition::new(Space::new(&[
            (B, self.batch),
            (R, self.rows),
            (D, self.dim),
        ]));
        let input = pc.input(&[B, R, D]);
        let weight = pc.input(&[D]);
        let eps = pc.scalar();
        let sq = pc.map(MapOp::Mul, &[input, input]);
        let sum = pc.reduce(sq, Monoid::Sum, &[D]);
        let mean = pc.map(MapOp::DivExtent { dim: D }, &[sum]);
        let rsqrt = pc.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = pc.map(MapOp::Mul, &[input, rsqrt]);
        let out = pc.map(MapOp::Mul, &[norm, weight]);
        pc.output(out).dynamic(&[B, R]);
        pc
    }

    fn to_bindings(
        &self,
        composition: &ProblemComposition,
    ) -> Result<Vec<OperandBindingSpec>, Decline> {
        let [input, weight, _eps] = *composition.inputs() else {
            return Err(Decline::Broken {
                condition: UNEXPECTED_COMPOSITION_SHAPE,
                cause: None,
            });
        };
        let [out] = *composition.outputs() else {
            return Err(Decline::Broken {
                condition: UNEXPECTED_COMPOSITION_SHAPE,
                cause: None,
            });
        };
        let out_binding = match self.store.try_into_quant_scheme()? {
            Some((elem, scheme)) => OperandBindingSpec::stored(out, elem, scheme),
            None => OperandBindingSpec::plain(out, self.element),
        };
        Ok(vec![
            placed_binding(
                input,
                self.element,
                self.elem_alignments.input,
                self.start_bytes.input,
            ),
            placed_binding(
                weight,
                self.element,
                self.elem_alignments.weight,
                self.start_bytes.weight,
            ),
            out_binding.with_placement(Placement {
                elem_alignment: self.elem_alignments.out,
                start_bytes: self.start_bytes.out,
            }),
        ])
    }
}

fn placed_binding(
    id: TensorId,
    elem: ElemType,
    elem_alignment: ElemAlignment,
    start_bytes: u64,
) -> OperandBindingSpec {
    OperandBindingSpec::plain(id, elem).with_placement(Placement {
        elem_alignment,
        start_bytes,
    })
}

/// The rows one cube owns whole, and the run of a row each of its planes touches contiguously.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RmsNormCubeRows {
    pub rows: usize,
    /// Consecutive elements of a row one owner reads: the row, or a cube's plane's run of it.
    pub run: usize,
}

impl EstimatedProblem for RmsNormRoutineProblem {
    /// Each row read once and written once, the weight read once, and four operations an element:
    /// the square, its sum, the scale and the weight.
    fn demand(&self) -> Work {
        let elements = self.batch * self.rows * self.dim;
        Work {
            compute_ops: 4 * elements,
            bytes: (2 * elements + self.dim) * self.element.size(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{CubeGroupsRmsNormRoutine, CubeRmsNormRoutine, PlaneRmsNormRoutine};
    use core::num::NonZeroUsize;
    use cubecl::ir::FloatKind;
    use cubek_compose::settings::{
        CubeCompositionSettings, CubeRowNormMode, PlaneCompositionSettings,
    };
    use cubek_std::devices;
    use cubek_std::microkernel::KernelEstimate;
    use cubek_std::routine::Routine;

    fn assert_estimate_parity<M, R>(
        hw: &Hardware,
        problem: &RmsNormRoutineProblem,
        settings: &R::Settings,
        scope_settings: ScopeSettings,
    ) where
        M: Clone + PartialEq + core::fmt::Debug,
        R: Routine<
                Problem = RmsNormRoutineProblem,
                Microkernel = M,
                Blueprint = RmsNormBlueprint<M>,
                Partitioning = RmsNormPartitioning,
            >,
        R::Microkernel: cubek_std::microkernel::Microkernel<Operand = RowReduceOperand>,
    {
        let plan = ExecutionPlan::plan_composable(hw, problem).expect("compiles");
        let stage = &plan.stages()[0];
        let composed = Candidate::estimate_with_settings(hw, stage, &scope_settings);
        match R::prepare(hw, problem, settings) {
            Ok((blueprint, grid)) => {
                let mut vectorization = Vectorization::new();
                R::vectorize(
                    &blueprint.microkernel,
                    &blueprint.partitioning,
                    &mut vectorization,
                );
                let recomputed = RmsNormBlueprint::new(
                    hw,
                    problem,
                    blueprint.microkernel.clone(),
                    blueprint.partitioning.clone(),
                    vectorization,
                );
                assert_eq!(blueprint, recomputed);

                let mut expected = KernelEstimate::from(&grid);
                R::estimate(problem, &blueprint, &grid, &mut expected);
                assert!(expected.staging.is_some());
                assert_eq!(composed, Some(expected));
            }
            Err(_) => assert!(composed.is_none()),
        }
    }

    #[test]
    fn composed_estimate_matches_routine_estimate_across_scopes_and_stores() {
        let f16 = ElemType::Float(FloatKind::F16);
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let mut batched = RmsNormRoutineProblem::dense(16, 256, f16);
        batched.batch = 3;
        let mut misaligned = RmsNormRoutineProblem::dense(8, 256, f16);
        misaligned.start_bytes.input = 2;
        let problems = [
            RmsNormRoutineProblem::dense(1, 2560, f16),
            RmsNormRoutineProblem::dense(128, 128, f16),
            batched,
            misaligned,
            RmsNormRoutineProblem::dense(16, 256, f16).stored(RowStore::Scaled),
            RmsNormRoutineProblem::dense(16, 256, f16).stored(packed),
        ];
        for hw in [
            devices::h100(),
            devices::strix_halo(),
            devices::wgpu_no_subgroups(),
        ] {
            for problem in &problems {
                for s in PlaneRmsNormRoutine::settings(&hw) {
                    let scope = ScopeSettings::Plane(PlaneCompositionSettings {
                        planes_per_cube_count: s.planes.get() as u32,
                        ..PlaneCompositionSettings::DEFAULT
                    });
                    assert_estimate_parity::<_, PlaneRmsNormRoutine>(&hw, problem, &s, scope);
                }
                for s in CubeRmsNormRoutine::settings(&hw) {
                    let scope = ScopeSettings::Cube(CubeCompositionSettings {
                        planes_per_cube_count: s.microkernel.planes.get() as u32,
                        row_norm: CubeRowNormMode::Plane,
                        ..CubeCompositionSettings::DEFAULT
                    });
                    assert_estimate_parity::<_, CubeRmsNormRoutine>(&hw, problem, &s, scope);
                }
                for s in CubeGroupsRmsNormRoutine::settings(&hw) {
                    let scope = ScopeSettings::Cube(CubeCompositionSettings {
                        planes_per_cube_count: s.groups.get() as u32,
                        row_norm: CubeRowNormMode::Groups,
                        units_per_group_count: Some(s.microkernel.units),
                        ..CubeCompositionSettings::DEFAULT
                    });
                    assert_estimate_parity::<_, CubeGroupsRmsNormRoutine>(&hw, problem, &s, scope);
                }
            }
        }
    }
}
