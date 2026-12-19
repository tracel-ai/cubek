//! The problem a routine computes.

use cubecl::ir::ElemType;
use cubecl::tile::Space;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_compose::problem::{MapOp, ProblemComposition};
use cubek_compose::settings::ScopeSettings;
use cubek_compose::{Candidate, Composable, ExecutionPlan, PreparedLaunch};
use cubek_microkernel::map::{MapProgram, MapTileOperand, MapWorkItem};
use cubek_microkernel::row_store::RowStore;
use cubek_microkernel::swiglu::{D, H, R, SwigluOperand, SwigluOperands, SwigluWorkItem};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream};
use cubek_std::operand::{OperandBindingSpec, TensorId};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;

const UNEXPECTED_COMPOSITION_SHAPE: &str =
    "SwiGLU composition did not match expected operand arity";
const UNEXPECTED_STAGE_COUNT: &str = "SwiGLU compiled to an unexpected stage count";

/// `out[r] = silu(gate[r]) ⊙ up[r]` over `rows` rows of `dim` elements, the gate and the up the
/// two halves of each fused row, as the host describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwigluRoutineProblem {
    pub rows: usize,
    /// The width of a half, which the output takes.
    pub dim: usize,
    /// The element every operand is stored in.
    pub element: ElemType,
    /// The alignment of each operand's buffer in elements, over the dimensions this kind names.
    pub elem_alignments: SwigluOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start.
    pub start_bytes: SwigluOperands<u64>,
    /// How the output's rows are stored.
    pub store: RowStore,
}

impl SwigluRoutineProblem {
    /// Whether the problem has no element to gate: no rows, or rows of no width.
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.dim == 0
    }

    /// What every microkernel of this problem is handed, its operands bound at most `width` wide.
    ///
    /// # Assumptions
    ///
    /// - `width` is at least one and divides the dim.
    ///
    /// # Guarantees
    ///
    /// - The problem's element, dim and store, at `width`.
    pub fn work_item_at_width(&self, width: usize) -> SwigluWorkItem {
        SwigluWorkItem {
            element: self.element,
            dim: self.dim,
            store: self.store,
            lane_count: width,
        }
    }

    /// What a map microkernel of this problem is handed, its operands bound at most `width` wide.
    ///
    /// # Assumptions
    ///
    /// - `width` is at least one and divides the dim.
    ///
    /// # Guarantees
    ///
    /// - The problem's element, dim, store, and `program`, at `width`.
    pub fn map_work_item_at_width(&self, program: MapProgram, width: usize) -> MapWorkItem {
        MapWorkItem {
            program,
            element: self.element,
            dim_count: self.dim,
            store: self.store,
            lane_count: width,
        }
    }

    /// The widest width the operands bind at on `hw`: what their binding requires
    /// ([`binding_requirements`](Self::binding_requirements)), each read along the whole half, beside the
    /// other, settled at the device's widest read.
    ///
    /// # Guarantees
    ///
    /// - At least one, at most the device's widest read of the element, and dividing the dim.
    pub fn widest_width(&self, hw: &Hardware) -> usize {
        let mut vectorization = Vectorization::new();
        for requirement in MapTileOperand::along_run(1, self.dim).chain(self.binding_requirements())
        {
            vectorization.require(requirement);
        }
        vectorization.width(MapTileOperand::Out, |_| hw.vector_ceiling(self.element))
    }

    /// What binding the operands requires of their width: each buffer's alignment (the up half
    /// lies a half into its row) and where its view starts.
    ///
    /// # Guarantees
    ///
    /// - Two alignments for each operand: its buffer's, and its view's start.
    pub fn binding_requirements(
        &self,
    ) -> impl Iterator<Item = VectorRequirement<MapTileOperand>> + '_ {
        [
            (SwigluOperand::Input, MapTileOperand::Input(0)),
            (SwigluOperand::Out, MapTileOperand::Out),
        ]
        .into_iter()
        .flat_map(move |(swiglu_op, operand)| {
            let start =
                ElemAlignment::at_start(self.start_bytes.get(swiglu_op), self.element.size());
            [self.elem_alignments.get(swiglu_op), start]
                .map(|alignment| VectorRequirement::Aligned { operand, alignment })
        })
    }

    /// Every dimension of the problem at its extent, its rows and its width as the store states
    /// them: what a routine partitions.
    ///
    /// # Guarantees
    ///
    /// - Its rows' dimensions multiply to the problem's rows, and its width's to its dim.
    pub fn space(&self) -> Space {
        let dimensions = [
            self.store.rows_dimensions(self.rows),
            vec![(H, 2)],
            self.store.width_dimensions(self.dim),
        ]
        .concat();
        Space::new(&dimensions)
    }

    /// How one cube walks its box, `cube_box`, rows by a run of their width: each line of either
    /// half read once and of the output written once, in one stage held while it computes.
    ///
    /// # Guarantees
    ///
    /// - One stage, its reads and writes the global streams the cube moves, nothing shared.
    pub fn cube_staging(&self, cube_box: &Space) -> CubeStaging {
        let rows = cube_box.extent(R);
        let run = cube_box.cells() / rows / 2;
        let size = self.element.size();
        let stream = || GlobalStream::new((rows * run * size) as u64, run * size);
        CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: (Self::OPERATIONS * rows * run) as f64,
            reads: vec![stream(), stream()],
            writes: vec![stream()],
            stages: 1,
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: 0,
        }
    }

    /// A problem of fused rows of `2 · dim` dense elements of `element`, starting where their
    /// buffer does, and an output of dense rows: what a key describes, and what a routine's pure
    /// tests prepare against.
    pub fn dense(rows: usize, dim: usize, element: ElemType) -> Self {
        Self {
            rows,
            dim,
            element,
            elem_alignments: SwigluOperands {
                input: ElemAlignment::new(&[rows, 2, dim], &[2 * dim, dim, 1]),
                out: ElemAlignment::dense_rows(dim),
            },
            start_bytes: SwigluOperands { input: 0, out: 0 },
            store: RowStore::Plain,
        }
    }

    /// This problem, its output's rows stored as `store` says.
    pub fn stored(self, store: RowStore) -> Self {
        Self { store, ..self }
    }
}

impl SwigluRoutineProblem {
    /// Plans and prepares this problem through `cubek-compose` for `settings`.
    pub(crate) fn prepare_composed(
        &self,
        hw: &Hardware,
        settings: ScopeSettings,
    ) -> Result<PreparedLaunch, Decline> {
        let plan = ExecutionPlan::plan_composable(hw, self)?;
        let [stage] = plan.stages() else {
            return Err(Decline::Broken {
                condition: UNEXPECTED_STAGE_COUNT,
                cause: None,
            });
        };
        Candidate::prepare_with_settings(hw, stage, &settings)
    }

    /// The operations an element costs ([`demand`](EstimatedProblem::demand) names them).
    const OPERATIONS: usize = 5;
}

impl Composable for SwigluRoutineProblem {
    fn to_composition(&self) -> ProblemComposition {
        let mut pc = ProblemComposition::new(Space::new(&[(R, self.rows), (H, 2), (D, self.dim)]));
        let input = pc.input(&[R, H, D]);
        let gate = pc.restrict(input, H, 0);
        let up = pc.restrict(input, H, 1);
        let silu = pc.map(MapOp::Silu, &[gate]);
        let out = pc.map(MapOp::Mul, &[silu, up]);
        pc.output(out).dynamic(&[R]);
        pc
    }

    fn to_bindings(
        &self,
        composition: &ProblemComposition,
    ) -> Result<Vec<OperandBindingSpec>, Decline> {
        let [input] = *composition.inputs() else {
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

impl EstimatedProblem for SwigluRoutineProblem {
    /// Each half read once and the output written once, at five operations an element: the
    /// negation, the exponential, the sum, the division and the product.
    fn demand(&self) -> Work {
        let elements = self.rows * self.dim;
        Work {
            compute_ops: Self::OPERATIONS * elements,
            bytes: 3 * elements * self.element.size(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::CubeSwigluRoutine;
    use core::num::NonZeroUsize;
    use cubecl::ir::FloatKind;
    use cubek_compose::settings::CubeCompositionSettings;
    use cubek_std::devices;
    use cubek_std::microkernel::KernelEstimate;
    use cubek_std::routine::Routine;

    #[test]
    fn composed_estimate_matches_routine_estimate_across_stores() {
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let mut misaligned = SwigluRoutineProblem::dense(8, 256, f16);
        misaligned.start_bytes.input = 2;
        let problems = [
            SwigluRoutineProblem::dense(1, 8192, f16),
            SwigluRoutineProblem::dense(4, 1028, f16),
            SwigluRoutineProblem::dense(3, 111, f32),
            misaligned,
            SwigluRoutineProblem::dense(16, 256, f16).stored(RowStore::Scaled),
            SwigluRoutineProblem::dense(16, 256, f16).stored(packed),
        ];
        for hw in [
            devices::h100(),
            devices::strix_halo(),
            devices::wgpu_no_subgroups(),
        ] {
            for problem in &problems {
                let plan = ExecutionPlan::plan_composable(&hw, problem).expect("compiles");
                let stage = &plan.stages()[0];
                for s in CubeSwigluRoutine::settings(&hw) {
                    let scope = ScopeSettings::Cube(CubeCompositionSettings {
                        planes_per_cube_count: s.groups.get() as u32,
                        units_per_group_count: Some(s.microkernel.units),
                        lines_per_unit_count: Some(s.microkernel.lines),
                        ..CubeCompositionSettings::DEFAULT
                    });
                    let composed = Candidate::estimate_with_settings(&hw, stage, &scope);
                    match CubeSwigluRoutine::prepare(&hw, problem, &s) {
                        Ok((blueprint, grid)) => {
                            let mut vectorization = Vectorization::new();
                            CubeSwigluRoutine::vectorize(
                                &blueprint.microkernel,
                                &blueprint.partitioning,
                                &mut vectorization,
                            );
                            let recomputed = crate::kernels::SwigluBlueprint::new(
                                &hw,
                                problem,
                                blueprint.microkernel,
                                blueprint.partitioning.clone(),
                                vectorization,
                            );
                            assert_eq!(blueprint, recomputed);

                            let mut expected = KernelEstimate::from(&grid);
                            CubeSwigluRoutine::estimate(problem, &blueprint, &grid, &mut expected);
                            assert!(expected.staging.is_some());
                            assert_eq!(composed, Some(expected));
                        }
                        Err(_) => assert!(composed.is_none()),
                    }
                }
            }
        }
    }
}
