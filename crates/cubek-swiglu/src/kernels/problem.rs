//! Standalone SwiGLU problem description ([`SwigluRoutineProblem`]) and its composable graph
//! lowering.

use cubecl::ir::ElemType;
use cubecl::tile::Dimension;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_compose::problem::MapOp;
use cubek_compose::{Composable, CompositionRecorder};
use cubek_microkernel::row_store::{ROWS, RowStore, WIDTH};
use cubek_std::matmul_dimensions::batch_dimension;
use cubek_std::operand::OperandBindingSpec;
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;

/// Row dimension along which fused gate/up rows run independently.
pub const R: Dimension = ROWS;
/// Role dimension indexing the two halves of each fused row (`0` = gate, `1` = up).
pub const H: Dimension = batch_dimension(0);
/// Width of one half (`d_ff`), which the gated output spans.
pub const D: Dimension = WIDTH;

/// Per-operand value bundle for a standalone SwiGLU launch (`input` and `out`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwigluOperands<T> {
    /// Fused `[rows, 2, dim]` input metadata.
    pub input: T,
    /// Gated `[rows, dim]` output metadata.
    pub out: T,
}

/// `out[r] = silu(gate[r]) ⊙ up[r]` over `rows` rows of `dim` elements, the gate and the up the
/// two halves of each fused row, as the host describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwigluRoutineProblem {
    pub rows: usize,
    /// The width of a half, which the output takes.
    pub dim: usize,
    /// The element every operand is stored in.
    pub element: ElemType,
    /// The alignment of each operand's buffer in elements.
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

    /// A problem of fused rows of `2 · dim` dense elements of `element`, starting where their
    /// buffer does, and an output of dense rows: what a key describes, and what pure tests prepare
    /// against.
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

    const OPERATIONS: usize = 5;
}

impl Composable for SwigluRoutineProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let out_scheme = match self.store.try_into_quant_scheme() {
            Ok(scheme) => scheme,
            Err(decline) => {
                recorder.decline(decline);
                return;
            }
        };
        recorder.dims(&[(R, self.rows), (H, 2), (D, self.dim)]);
        let input = recorder.input(&[R, H, D]);
        let gate = recorder.restrict(input, H, 0);
        let up = recorder.restrict(input, H, 1);
        let silu = recorder.map(MapOp::Silu, &[gate]);
        let out = recorder.map(MapOp::Mul, &[silu, up]);
        recorder.output(out).dynamic(&[R]);

        recorder.bind_placed(
            input,
            self.element,
            Placement {
                elem_alignment: self.elem_alignments.input,
                start_bytes: self.start_bytes.input,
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

impl EstimatedProblem for SwigluRoutineProblem {
    /// Each half read once and the output written once, at five operations an element: negation,
    /// exponential, sum, division, and product.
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
    use core::num::NonZeroUsize;

    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::Decline;
    use cubek_compose::{MapMicrokernel, MicrokernelNode, PreparedLaunch, WorkspacePolicy};
    use cubek_microkernel::map::cube::CubeMapMicrokernelSettings;
    use cubek_microkernel::row_store::RowStore;
    use cubek_std::devices;

    use super::SwigluRoutineProblem;
    use crate::kernels::{SwigluCandidate, SwigluSettings};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn problems() -> [SwigluRoutineProblem; 6] {
        [
            SwigluRoutineProblem::dense(1, 8192, F16),
            SwigluRoutineProblem::dense(512 * 4, 2816, F16),
            SwigluRoutineProblem::dense(3, 111, F32),
            SwigluRoutineProblem::dense(2, 1028, F32),
            SwigluRoutineProblem::dense(1, 5003, F32),
            SwigluRoutineProblem::dense(70_000, 128, F16),
        ]
    }

    #[test]
    fn every_setting_prepares_everywhere() {
        for hw in [
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
            devices::cdna_wave64(),
            devices::strix_halo(),
            devices::h100(),
            devices::cpu_12(),
        ] {
            for candidate in SwigluCandidate::list(&hw) {
                for problem in problems() {
                    let prepared = candidate.prepare(&problem);
                    assert!(prepared.is_ok(), "{candidate} on {hw:?}: {prepared:?}");
                }
            }
        }
    }

    #[test]
    fn widths_and_empty_row_grid_behave_as_expected() {
        let hw = devices::strix_halo();
        let floor = SwigluCandidate::floor(&hw);
        assert_eq!(
            floor
                .prepare(&SwigluRoutineProblem::dense(1, 111, F32))
                .expect("prepares")
                .width(),
            1
        );
        assert_eq!(
            floor
                .prepare(&SwigluRoutineProblem::dense(1, 1031 * 2, F32))
                .expect("prepares")
                .width(),
            2
        );
        assert_eq!(
            floor
                .prepare(&SwigluRoutineProblem::dense(4, 1028, F16))
                .expect("prepares")
                .width(),
            4
        );

        for hw in [devices::strix_halo(), devices::cpu_12()] {
            let empty = SwigluRoutineProblem::dense(1, 0, F16);
            for candidate in SwigluCandidate::list(&hw) {
                assert_eq!(
                    candidate.prepare(&empty).err(),
                    Some(Decline::NoCubes),
                    "{candidate}"
                );
            }
        }
    }

    #[test]
    fn rows_past_grid_x_adapt_group_counts_and_units() {
        let problem = SwigluRoutineProblem::dense(70_000, 128, F16);
        assert_eq!(
            SwigluCandidate::floor(&devices::wgpu_no_subgroups())
                .prepare(&problem)
                .expect("prepares")
                .grid()
                .planes()
                .count,
            2
        );
        assert_eq!(
            SwigluCandidate::floor(&devices::h100())
                .prepare(&problem)
                .expect("prepares")
                .grid()
                .planes()
                .count,
            1
        );

        let wgpu = devices::wgpu_no_subgroups();
        let wide = SwigluRoutineProblem::dense(70_000, 8192, F16);
        let prepared = SwigluCandidate::floor(&wgpu)
            .prepare(&wide)
            .expect("floor narrows groups to fit grid x");
        let most = wgpu.properties.hardware.max_cube_count;
        assert!(matches!(
            prepared.grid().launch.cube_count,
            cubecl::CubeCount::Static(x, _, _) if x <= most.0
        ));
    }

    #[test]
    fn settings_deriving_one_launch_prepare_equal_blueprints_and_packed_store_fits_budget() {
        let cpu = devices::cpu_12();
        let problem = SwigluRoutineProblem::dense(1, 8192, F32);
        let a = SwigluCandidate::new(
            SwigluSettings::new(CubeMapMicrokernelSettings::DEFAULT, NonZeroUsize::MIN),
            &cpu,
        )
        .prepare(&problem)
        .expect("prepares");
        let b = SwigluCandidate::new(
            SwigluSettings::new(CubeMapMicrokernelSettings::SHORT_RUNS, NonZeroUsize::MIN),
            &cpu,
        )
        .prepare(&problem)
        .expect("prepares");
        assert_eq!(a.blueprint(), b.blueprint());

        let store = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let rdna = devices::rdna_range();
        for candidate in SwigluCandidate::list(&rdna) {
            for problem in [
                SwigluRoutineProblem::dense(1, 8192, F32).stored(store),
                SwigluRoutineProblem::dense(512, 2816, F16).stored(store),
            ] {
                let prepared = PreparedLaunch::prepare_composable_estimated(
                    &rdna,
                    &problem,
                    &candidate.scope_settings(),
                    WorkspacePolicy::Absent,
                    None,
                )
                .unwrap_or_else(|why| panic!("{candidate}: {why:?}"));
                let Some(MicrokernelNode::Map(MapMicrokernel::Cube { microkernel, .. })) =
                    prepared.blueprint().node_at(0)
                else {
                    panic!("expected MapMicrokernel::Cube");
                };
                let stage_bytes = prepared.grid().planes().count
                    * microkernel.run_element_count()
                    * problem.element.size();
                assert!(
                    stage_bytes <= rdna.shared_memory_budget(),
                    "{candidate}: {stage_bytes} bytes staged"
                );
                assert!(prepared.estimate().is_some_and(|e| e.staging.is_some()));
            }
        }

        let no_sub = devices::wgpu_no_subgroups();
        let declined = SwigluCandidate::floor(&no_sub)
            .prepare(&SwigluRoutineProblem::dense(1, 8192, F32).stored(store))
            .err();
        assert_eq!(declined, Some(Decline::PlanesUnavailable));
    }
}
