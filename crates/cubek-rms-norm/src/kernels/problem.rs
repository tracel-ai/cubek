//! The problem a routine computes.

use crate::kernels::{RmsNormBlueprint, RmsNormPartitioning};
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Space};
use cubecl::tune::Work;
use cubek_compose::problem::{ElementaryProblem, MapOp, ProblemComposition, ProblemNode};
use cubek_compose::settings::ScopeSettings;
use cubek_compose::{Candidate, ExecutionPlan, MicrokernelNode};
use cubek_microkernel::rms_norm::{B, D, R, RmsNormOperand, RmsNormOperands, RmsNormWorkItem};
use cubek_microkernel::row_store::{PACKED_STORE_UNSERVED, RowStore};
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::OuterScaleSpread;
use cubek_std::microkernel::{CubeStaging, GlobalStream};
use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
use cubek_std::routine::{EstimatedProblem, Grid};
use cubek_std::tensor::Placement;

const UNEXPECTED_STAGE_COUNT: &str = "RMS normalization compiled to an unexpected stage count";
const UNEXPECTED_MICROKERNEL: &str = "RMS normalization prepared an unexpected microkernel node";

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
    /// - The problem's element, dim and store, at `width`.
    pub fn work_item_at_width(&self, width: usize) -> RmsNormWorkItem {
        RmsNormWorkItem {
            element: self.element,
            dim: self.dim,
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
        for requirement in RmsNormOperand::along_run(self.dim).chain(self.binding_requirements()) {
            vectorization.require(requirement);
        }
        vectorization.width(RmsNormOperand::Input, |_| hw.vector_ceiling(self.element))
    }

    /// What binding the operands requires of their width: each buffer's alignment and where its
    /// view starts.
    ///
    /// # Guarantees
    ///
    /// - Two alignments for each operand: its buffer's, and its view's start.
    pub fn binding_requirements(
        &self,
    ) -> impl Iterator<Item = VectorRequirement<RmsNormOperand>> + '_ {
        RmsNormOperand::ALL.into_iter().flat_map(move |operand| {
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
        let stream = |elements: usize| GlobalStream {
            bytes: (elements * size) as u64,
            run_bytes: rows.run * size,
        };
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

    /// Builds the elementary [`ProblemComposition`] representing this RMS-normalization problem.
    ///
    /// # Errors
    ///
    /// Returns [`PACKED_STORE_UNSERVED`] when `store` cannot be encoded as a quantization scheme.
    pub fn composition(&self) -> Result<ProblemComposition, Decline> {
        let f32_elem = ElemType::Float(FloatKind::F32);
        let (out_elem, out_scheme) = store_scheme(self.store, self.element)?;
        Ok(ProblemComposition {
            space: Space::new(&[(B, self.batch), (R, self.rows), (D, self.dim)]),
            operands: vec![
                plain_operand(0, &[B, R, D], self.element),
                plain_operand(1, &[D], self.element),
                scalar_f32_operand(2),
                plain_operand(3, &[B, R, D], f32_elem),
                plain_operand(4, &[B, R], f32_elem),
                plain_operand(5, &[B, R], f32_elem),
                plain_operand(6, &[B, R, D], self.element),
                operand_spec(7, &[B, R, D], out_elem, out_scheme),
            ],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Map(MapOp::Mul),
                    inputs: vec![TensorId::new(0), TensorId::new(0)],
                    outputs: vec![TensorId::new(3)],
                    subspace_dims: vec![B, R, D],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Reduce {
                        algebra: Algebra::Add,
                        dims: vec![D],
                        runtime_k_input: None,
                    },
                    inputs: vec![TensorId::new(3)],
                    outputs: vec![TensorId::new(4)],
                    subspace_dims: vec![B, R, D],
                },
                ProblemNode {
                    id: NodeId::new(2),
                    problem: ElementaryProblem::Map(MapOp::RsqrtEps {
                        eps_input: TensorId::new(2),
                    }),
                    inputs: vec![TensorId::new(4), TensorId::new(2)],
                    outputs: vec![TensorId::new(5)],
                    subspace_dims: vec![B, R],
                },
                ProblemNode {
                    id: NodeId::new(3),
                    problem: ElementaryProblem::Map(MapOp::Mul),
                    inputs: vec![TensorId::new(0), TensorId::new(5)],
                    outputs: vec![TensorId::new(6)],
                    subspace_dims: vec![B, R, D],
                },
                ProblemNode {
                    id: NodeId::new(4),
                    problem: ElementaryProblem::Map(MapOp::Mul),
                    inputs: vec![TensorId::new(6), TensorId::new(1)],
                    outputs: vec![TensorId::new(7)],
                    subspace_dims: vec![B, R, D],
                },
            ],
            inputs: vec![TensorId::new(0), TensorId::new(1), TensorId::new(2)],
            outputs: vec![TensorId::new(7)],
            dynamic_dims: vec![B, R],
        })
    }

    pub(crate) fn bindings(&self) -> Vec<OperandBindingSpec> {
        vec![
            binding_spec(0, self.elem_alignments.input, self.start_bytes.input),
            binding_spec(1, self.elem_alignments.weight, self.start_bytes.weight),
            binding_spec(7, self.elem_alignments.out, self.start_bytes.out),
        ]
    }

    pub(crate) fn prepare_routine<M>(
        &self,
        hw: &Hardware,
        settings: ScopeSettings,
        extract: impl FnOnce(&MicrokernelNode) -> Option<M>,
        vectorize: impl FnOnce(&M, &RmsNormPartitioning, &mut Vectorization<RmsNormOperand>),
    ) -> Result<(RmsNormBlueprint<M>, Grid), Decline> {
        let plan = ExecutionPlan::compile(hw, self.composition()?, &self.bindings())?;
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
            &prepared.blueprint().partitioning,
            self.store,
        );
        let mut vectorization = Vectorization::new();
        vectorize(&microkernel, &partitioning, &mut vectorization);
        let blueprint = RmsNormBlueprint::new(hw, self, microkernel, partitioning, vectorization);
        Ok((blueprint, prepared.grid().clone()))
    }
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

fn plain_operand(id: u16, dims: &[Dimension], elem: ElemType) -> OperandSpec {
    let value = match elem {
        ElemType::Float(FloatKind::F16) => QuantValue::F16,
        ElemType::Float(FloatKind::BF16) => QuantValue::BF16,
        ElemType::Float(FloatKind::E4M3) => QuantValue::E4M3,
        ElemType::Float(FloatKind::E5M2) => QuantValue::E5M2,
        ElemType::Float(FloatKind::E2M1) => QuantValue::E2M1,
        _ => QuantValue::F32,
    };
    operand_spec(id, dims, elem, QuantScheme::new(value, QuantStore::Native))
}

fn scalar_f32_operand(id: u16) -> OperandSpec {
    OperandSpec {
        id: TensorId::new(id),
        scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
        storage_elem: ElemType::Float(FloatKind::F32),
        dims: Vec::new(),
        codebook: None,
        projection: ProjectionKind::Direct,
        roles: ColumnRoles::Single,
        is_scalar: true,
    }
}

fn store_scheme(store: RowStore, element: ElemType) -> Result<(ElemType, QuantScheme), Decline> {
    match store {
        RowStore::Plain => {
            let spec = plain_operand(0, &[], element);
            Ok((element, spec.scheme))
        }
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
    use cubek_compose::settings::{
        CubeCompositionSettings, CubeRowNormMode, PlaneCompositionSettings,
    };
    use cubek_std::devices;
    use cubek_std::microkernel::KernelEstimate;
    use cubek_std::routine::Routine;

    fn assert_estimate_parity<R: Routine<Problem = RmsNormRoutineProblem>>(
        hw: &Hardware,
        problem: &RmsNormRoutineProblem,
        settings: &R::Settings,
        scope_settings: ScopeSettings,
    ) {
        let plan = ExecutionPlan::compile(
            hw,
            problem.composition().expect("valid composition"),
            &problem.bindings(),
        )
        .expect("compiles");
        let stage = &plan.stages()[0];
        let composed = Candidate::estimate_with_settings(hw, stage, &scope_settings);
        match R::prepare(hw, problem, settings) {
            Ok((blueprint, grid)) => {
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
                    assert_estimate_parity::<PlaneRmsNormRoutine>(&hw, problem, &s, scope);
                }
                for s in CubeRmsNormRoutine::settings(&hw) {
                    let scope = ScopeSettings::Cube(CubeCompositionSettings {
                        planes_per_cube_count: s.microkernel.planes.get() as u32,
                        row_norm: CubeRowNormMode::Plane,
                        ..CubeCompositionSettings::DEFAULT
                    });
                    assert_estimate_parity::<CubeRmsNormRoutine>(&hw, problem, &s, scope);
                }
                for s in CubeGroupsRmsNormRoutine::settings(&hw) {
                    let scope = ScopeSettings::Cube(CubeCompositionSettings {
                        planes_per_cube_count: s.groups.get() as u32,
                        row_norm: CubeRowNormMode::Groups,
                        units_per_group_count: Some(s.microkernel.units),
                        ..CubeCompositionSettings::DEFAULT
                    });
                    assert_estimate_parity::<CubeGroupsRmsNormRoutine>(&hw, problem, &s, scope);
                }
            }
        }
    }
}
