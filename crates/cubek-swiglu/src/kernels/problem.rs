//! The problem a routine computes.

use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Space};
use cubecl::tune::Work;
use cubek_compose::problem::{ElementaryProblem, MapOp, ProblemComposition, ProblemNode};
use cubek_compose::settings::ScopeSettings;
use cubek_compose::{Candidate, ExecutionPlan, PreparedLaunch};
use cubek_microkernel::row_store::{PACKED_STORE_UNSERVED, RowStore};
use cubek_microkernel::swiglu::{D, H, R, SwigluOperand, SwigluOperands, SwigluWorkItem};
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::OuterScaleSpread;
use cubek_std::microkernel::{CubeStaging, GlobalStream};
use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;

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

    /// The widest width the operands bind at on `hw`: what their binding requires
    /// ([`binding_requirements`](Self::binding_requirements)), each read along the whole half, beside the
    /// other, settled at the device's widest read.
    ///
    /// # Guarantees
    ///
    /// - At least one, at most the device's widest read of the element, and dividing the dim.
    pub fn widest_width(&self, hw: &Hardware) -> usize {
        let mut vectorization = Vectorization::new();
        for requirement in SwigluOperand::along_run(self.dim).chain(self.binding_requirements()) {
            vectorization.require(requirement);
        }
        vectorization.width(SwigluOperand::Input, |_| hw.vector_ceiling(self.element))
    }

    /// What binding the operands requires of their width: each buffer's alignment (the up half
    /// lies a half into its row) and where its view starts.
    ///
    /// # Guarantees
    ///
    /// - Two alignments for each operand: its buffer's, and its view's start.
    pub fn binding_requirements(
        &self,
    ) -> impl Iterator<Item = VectorRequirement<SwigluOperand>> + '_ {
        SwigluOperand::ALL.into_iter().flat_map(move |operand| {
            let start = ElemAlignment::at_start(self.start_bytes.get(operand), self.element.size());
            [self.elem_alignments.get(operand), start]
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
        let stream = || GlobalStream {
            bytes: (rows * run * size) as u64,
            run_bytes: run * size,
        };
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

    /// Builds the elementary [`ProblemComposition`] representing this SwiGLU problem.
    ///
    /// # Errors
    ///
    /// Returns [`PACKED_STORE_UNSERVED`] when `store` cannot be encoded as a quantization scheme.
    pub fn composition(&self) -> Result<ProblemComposition, Decline> {
        let in_scheme = plain_scheme(self.element);
        let (out_elem, out_scheme) = store_scheme(self.store, self.element)?;
        Ok(ProblemComposition {
            space: Space::new(&[(R, self.rows), (H, 2), (D, self.dim)]),
            operands: vec![
                operand_spec(0, &[R, H, D], self.element, in_scheme),
                operand_spec(1, &[R, D], out_elem, out_scheme),
            ],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Map(MapOp::GatedSilu { role_dim: H }),
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1)],
                subspace_dims: vec![R, H, D],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            dynamic_dims: vec![R],
        })
    }

    pub(crate) fn bindings(&self) -> Vec<OperandBindingSpec> {
        vec![
            binding_spec(0, self.elem_alignments.input, self.start_bytes.input),
            binding_spec(1, self.elem_alignments.out, self.start_bytes.out),
        ]
    }

    pub(crate) fn prepare_composed(
        &self,
        hw: &Hardware,
        settings: ScopeSettings,
    ) -> Result<PreparedLaunch, Decline> {
        let plan = ExecutionPlan::compile(hw, self.composition()?, &self.bindings())?;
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

fn operand_spec(id: u16, dims: &[Dimension], elem: ElemType, scheme: QuantScheme) -> OperandSpec {
    OperandSpec {
        id: TensorId::new(id),
        scheme,
        storage_elem: elem,
        dims: dims.to_vec(),
        codebook: None,
        projection: ProjectionKind::Direct,
        roles: ColumnRoles::Single,
        is_scalar: false,
    }
}

fn plain_scheme(element: ElemType) -> QuantScheme {
    let value = match element {
        ElemType::Float(FloatKind::F16) => QuantValue::F16,
        ElemType::Float(FloatKind::BF16) => QuantValue::BF16,
        ElemType::Float(FloatKind::E4M3) => QuantValue::E4M3,
        ElemType::Float(FloatKind::E5M2) => QuantValue::E5M2,
        ElemType::Float(FloatKind::E2M1) => QuantValue::E2M1,
        _ => QuantValue::F32,
    };
    QuantScheme::new(value, QuantStore::Native)
}

fn store_scheme(store: RowStore, element: ElemType) -> Result<(ElemType, QuantScheme), Decline> {
    match store {
        RowStore::Plain => Ok((element, plain_scheme(element))),
        RowStore::Scaled => Ok((ElemType::Float(FloatKind::E4M3), QuantScheme::fp8_per_row())),
        RowStore::Packed {
            block,
            scales_per_word,
        } => {
            let block = u8::try_from(block.get()).map_err(|_| PACKED_STORE_UNSERVED)?;
            let scale = match scales_per_word.get() {
                4 => ScaleDtype::UE8M0,
                2 => ScaleDtype::F16,
                1 => ScaleDtype::F32,
                _ => return Err(PACKED_STORE_UNSERVED),
            };
            Ok((
                ElemType::UInt(UIntKind::U32),
                QuantScheme::new(QuantValue::E4M3, QuantStore::PackedU32(0))
                    .with_levels([BlockScale::per_block([block], scale)]),
            ))
        }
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
                let plan = ExecutionPlan::compile(
                    &hw,
                    problem.composition().expect("valid composition"),
                    &problem.bindings(),
                )
                .expect("compiles");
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
