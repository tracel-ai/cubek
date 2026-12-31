//! The RMS-norm problem description ([`RmsNormRoutineProblem`]) and its composable graph lowering.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::Monoid;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_compose::problem::MapOp;
use cubek_compose::{Composable, CompositionRecorder};
use cubek_microkernel::row_reduce::{B, D, R};
use cubek_microkernel::row_store::RowStore;
use cubek_std::algebra::Algebra;
use cubek_std::operand::{OperandBindingSpec, TensorId};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;

use crate::kernels::residual::RmsNormResidualProblem;

/// Per-operand value bundle for an RMS-norm launch (`input`, `weight`, and `out`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RmsNormOperands<T> {
    /// Primary input tensor metadata.
    pub input: T,
    /// Scaling weight tensor metadata.
    pub weight: T,
    /// Output tensor metadata.
    pub out: T,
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
    /// A problem of dense operands of `element`, their views starting where their buffers do, one
    /// batch entry holding every row: what a key describes, and what pure tests prepare against.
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

    /// Whether the problem spans zero elements, so no kernel launch is needed.
    pub fn is_empty(&self) -> bool {
        self.batch == 0 || self.rows == 0 || self.dim == 0
    }
}

impl Composable for RmsNormRoutineProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        self.describe_rows(None, false, recorder);
    }
}

impl RmsNormRoutineProblem {
    /// Records the norm of the input's rows, or of their sum with `residual`, and under `amax`
    /// the output's finite amax.
    #[inline]
    pub(crate) fn describe_rows(
        &self,
        residual: Option<&RmsNormResidualProblem>,
        amax: bool,
        recorder: &mut CompositionRecorder,
    ) {
        let out_scheme = match self.store.try_into_quant_scheme() {
            Ok(scheme) => scheme,
            Err(decline) => {
                recorder.decline(decline);
                return;
            }
        };
        recorder.dims(&[(B, self.batch), (R, self.rows), (D, self.dim)]);
        let input = recorder.input(&[B, R, D]);
        let weight = recorder.input(&[D]);
        let eps = recorder.scalar();
        let row = match residual {
            Some(residual) => residual.record_sum(input, recorder),
            None => input,
        };
        let sq = recorder.map(MapOp::Mul, &[row, row]);
        let sum = recorder.reduce(sq, Monoid::Sum, &[D]);
        let mean = recorder.map(MapOp::DivExtent { dim: D }, &[sum]);
        let rsqrt = recorder.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = recorder.map(MapOp::Mul, &[row, rsqrt]);
        let out = recorder.map(MapOp::Mul, &[norm, weight]);
        recorder.output(out).dynamic(&[B, R]);
        if amax {
            record_amax(out, recorder);
        }

        recorder.bind_placed(
            input,
            self.element,
            Placement {
                elem_alignment: self.elem_alignments.input,
                start_bytes: self.start_bytes.input,
            },
        );
        recorder.bind_placed(
            weight,
            self.element,
            Placement {
                elem_alignment: self.elem_alignments.weight,
                start_bytes: self.start_bytes.weight,
            },
        );
        let out_placement = Placement {
            elem_alignment: self.elem_alignments.out,
            start_bytes: self.start_bytes.out,
        };
        match out_scheme {
            Some((elem, scheme)) => {
                recorder.bind(
                    OperandBindingSpec::stored(out, elem, scheme).with_placement(out_placement),
                );
            }
            None => {
                recorder.bind_placed(out, self.element, out_placement);
            }
        }
    }
}

fn record_amax(out: TensorId, recorder: &mut CompositionRecorder) {
    let amax = recorder.reduce(out, Algebra::FiniteMaxAbs, &[B, R, D]);
    recorder
        .output(amax)
        .bind_plain(amax, ElemType::Float(FloatKind::F32));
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
    use core::num::NonZeroUsize;

    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::Decline;
    use cubek_compose::{MicrokernelNode, PreparedLaunch, ReduceMicrokernel, WorkspacePolicy};
    use cubek_microkernel::row_store::RowStore;
    use cubek_std::devices;

    use super::RmsNormRoutineProblem;
    use crate::kernels::{RmsNormCandidate, RmsNormSettings};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn problems() -> [RmsNormRoutineProblem; 4] {
        [
            RmsNormRoutineProblem::dense(1, 2560, F16),
            RmsNormRoutineProblem::dense(512 * 24, 128, F16),
            RmsNormRoutineProblem::dense(2, 111, F32),
            RmsNormRoutineProblem::dense(1, 4100, F32),
        ]
    }

    #[test]
    fn cube_groups_floor_prepares_everywhere() {
        for hw in [
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
            devices::cdna_wave64(),
            devices::strix_halo(),
            devices::h100(),
            devices::cpu_12(),
        ] {
            for candidate in RmsNormCandidate::list_cube_groups(&hw) {
                for problem in problems() {
                    let prepared = candidate.prepare(&problem);
                    assert!(prepared.is_ok(), "{candidate} on {hw:?}: {prepared:?}");
                }
            }
        }
    }

    #[test]
    fn group_size_and_prime_width_settle_as_expected() {
        let hw = devices::strix_halo();
        let floor = RmsNormCandidate::floor(&hw);
        let units = |dim: usize, element| {
            let prepared = floor
                .prepare(&RmsNormRoutineProblem::dense(1, dim, element))
                .expect("the floor prepares");
            let Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow {
                microkernel, ..
            })) = prepared.blueprint().node_at(0)
            else {
                panic!("expected CubeGroupsRow");
            };
            microkernel.unit_count()
        };
        assert_eq!(units(2560, F16), 256);
        assert_eq!(units(128, F16), 16);
        assert_eq!(units(111, F32), 64);

        let prime = floor
            .prepare(&RmsNormRoutineProblem::dense(2, 111, F32))
            .expect("the floor prepares");
        assert_eq!(prime.width(), 1);
    }

    #[test]
    fn packed_store_fits_shared_memory_and_requires_planes() {
        let store = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let problem = RmsNormRoutineProblem::dense(512, 4096, F16).stored(store);
        let settings = RmsNormSettings::CubeGroups {
            unit_count: NonZeroUsize::new(16).unwrap(),
            group_count: NonZeroUsize::new(64).unwrap(),
        };
        let hw = devices::rdna_range();
        let prepared = PreparedLaunch::prepare_composable_estimated(
            &hw,
            &problem,
            &settings.scope_settings(),
            WorkspacePolicy::Absent,
            None,
        )
        .expect("packed cube groups fit shared memory");
        let Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow { microkernel, .. })) =
            prepared.blueprint().node_at(0)
        else {
            panic!("expected CubeGroupsRow");
        };
        let per_group = 4096 * 2 + microkernel.shared_memory_bytes();
        assert_eq!(
            prepared.grid().planes().count,
            hw.shared_memory_budget() / per_group
        );
        assert!(prepared.estimate().is_some_and(|est| est.staging.is_some()));

        let no_sub = devices::wgpu_no_subgroups();
        let declined = RmsNormCandidate::floor(&no_sub).prepare(&problem).err();
        assert_eq!(declined, Some(Decline::PlanesUnavailable));
    }
}
