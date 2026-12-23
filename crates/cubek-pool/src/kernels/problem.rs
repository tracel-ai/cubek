//! The problem a routine computes.

use crate::kernels::geometry::TileGeometry;
use crate::kernels::space::{
    BATCH, CHANNEL, OUTPUT_H, OUTPUT_W, PoolSpace, TAP_H, TAP_W, WindowDimension,
};
use cubecl::ir::ElemType;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Monoid, Partitioning, Space};
use cubecl::tune::Work;
use cubek_compose::problem::ProblemComposition;
use cubek_compose::settings::ScopeSettings;
use cubek_compose::{Candidate, Composable, ExecutionPlan, PreparedLaunch};
use cubek_microkernel::window_reduce::WindowReduceOperand;
use cubek_std::Hardware;
use cubek_std::operand::{OperandBindingSpec, ProjectionKind};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;

const UNEXPECTED_COMPOSITION_SHAPE: &str =
    "max pool composition did not match expected operand arity";
const UNEXPECTED_STAGE_COUNT: &str = "max pool compiled to an unexpected stage count";

/// An NHWC input max pooled to the output's height and width, as the host describes it.
#[derive(Debug, Clone)]
pub struct PoolRoutineProblem {
    pub batch: usize,
    pub input: [usize; 2],
    pub output: [usize; 2],
    pub channels: usize,
    /// The window along the rows, then along the columns.
    pub windows: [WindowDimension; 2],
    /// The element both tensors are stored in.
    pub element: ElemType,
    /// The alignment of the input's and the output's buffers in elements.
    pub elem_alignments: [ElemAlignment; 2],
}

impl PoolRoutineProblem {
    /// The space `geometry` cuts on planes of `plane_width` units.
    pub fn space(&self, geometry: TileGeometry, plane_width: usize) -> PoolSpace {
        PoolSpace {
            batch: self.batch,
            height: self.output[0],
            width: self.output[1],
            channels: self.channels,
            plane_size: plane_width,
            taps: self.windows.map(|window| window.taps),
            geometry,
        }
    }

    /// Whether every tap of every output position reads inside the input, so the gather's reads
    /// go unchecked.
    pub fn taps_in_bounds(&self) -> bool {
        (0..2).all(|axis| self.windows[axis].in_bounds(self.output[axis], self.input[axis]))
    }

    /// The width both operands bind at on `hw`: to the requirements the routine enqueued in
    /// `vectorization`, the binding adds each buffer's alignment.
    pub fn width(
        &self,
        hw: &Hardware,
        partitioning: &Partitioning,
        mut vectorization: Vectorization<WindowReduceOperand>,
    ) -> usize {
        for (operand, alignment) in [WindowReduceOperand::Input, WindowReduceOperand::Output]
            .into_iter()
            .zip(self.elem_alignments)
        {
            vectorization.require(VectorRequirement::Aligned { operand, alignment });
            if partitioning.overhangs(CHANNEL) {
                vectorization.require(VectorRequirement::Elementwise { operand });
            }
        }
        vectorization.width(WindowReduceOperand::Input, |_| {
            hw.vector_ceiling(self.element)
        })
    }
}

impl PoolRoutineProblem {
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
}

impl Composable for PoolRoutineProblem {
    fn to_composition(&self) -> ProblemComposition {
        let [rows, cols] = self.windows;
        let mut pc = ProblemComposition::new(Space::new(&[
            (BATCH, self.batch),
            (OUTPUT_H, self.output[0]),
            (OUTPUT_W, self.output[1]),
            (TAP_H, rows.taps),
            (TAP_W, cols.taps),
            (CHANNEL, self.channels),
        ]));
        let input = pc.input(&[BATCH, OUTPUT_H, OUTPUT_W, TAP_H, TAP_W, CHANNEL]);
        pc.set_projection(
            input,
            ProjectionKind::Windowed {
                stride_counts: vec![rows.stride, cols.stride],
                dilation_counts: vec![rows.dilation, cols.dilation],
                padding_counts: vec![rows.padding, cols.padding],
            },
        );
        let out = pc.reduce(input, Monoid::Max, &[TAP_H, TAP_W]);
        pc.output(out);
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
        let binding = |id, elem_alignment| {
            OperandBindingSpec::plain(id, self.element).with_placement(Placement {
                elem_alignment,
                start_bytes: 0,
            })
        };
        Ok(vec![
            binding(input, self.elem_alignments[0]),
            binding(out, self.elem_alignments[1]),
        ])
    }
}

impl EstimatedProblem for PoolRoutineProblem {
    /// One comparison a tap, every input read once and every output written once.
    fn demand(&self) -> Work {
        let outputs = self.batch * self.output[0] * self.output[1] * self.channels;
        let taps = self.windows[0].taps * self.windows[1].taps;
        let inputs = self.batch * self.input[0] * self.input[1] * self.channels;
        Work {
            compute_ops: outputs * taps,
            bytes: (inputs + outputs) * self.element.size(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{CubeMaxPoolRoutine, CubeMaxPoolRoutineSettings, space};
    use cubecl::ir::{FloatKind, IntKind};
    use cubek_compose::settings::CubeCompositionSettings;
    use cubek_microkernel::window_reduce::WindowReduceCubeSpace;
    use cubek_microkernel::window_reduce::cube::CubeWindowReduceMicrokernel;
    use cubek_std::devices;
    use cubek_std::microkernel::{KernelEstimate, Microkernel};
    use cubek_std::routine::{CubeResources, Grid, Routine};

    fn nhwc_problem(
        batch: usize,
        input: [usize; 2],
        output: [usize; 2],
        channels: usize,
        windows: [WindowDimension; 2],
        element: ElemType,
    ) -> PoolRoutineProblem {
        let align = |hw: [usize; 2]| {
            ElemAlignment::new(
                &[batch, hw[0], hw[1], channels],
                &[hw[0] * hw[1] * channels, hw[1] * channels, channels, 1],
            )
        };
        PoolRoutineProblem {
            batch,
            input,
            output,
            channels,
            windows,
            element,
            elem_alignments: [align(input), align(output)],
        }
    }

    #[test]
    fn composed_prepare_and_estimate_match_direct_geometry() {
        let win = |taps, stride, padding| WindowDimension {
            taps,
            stride,
            dilation: 1,
            padding,
        };
        let problems = [
            nhwc_problem(
                2,
                [16, 16],
                [8, 8],
                64,
                [win(2, 2, 0); 2],
                ElemType::Float(FloatKind::F32),
            ),
            nhwc_problem(
                1,
                [15, 13],
                [8, 7],
                13,
                [win(3, 2, 1); 2],
                ElemType::Float(FloatKind::F16),
            ),
            nhwc_problem(
                3,
                [7, 9],
                [7, 9],
                4,
                [win(3, 1, 1); 2],
                ElemType::Int(IntKind::I32),
            ),
            nhwc_problem(
                0,
                [8, 8],
                [4, 4],
                16,
                [win(2, 2, 0); 2],
                ElemType::Float(FloatKind::F32),
            ),
        ];
        for hw in [
            devices::h100(),
            devices::strix_halo(),
            devices::wgpu_no_subgroups(),
            devices::cpu_12(),
        ] {
            let plane_width = hw.dispatch_plane_size() as usize;
            for problem in &problems {
                let plan = ExecutionPlan::plan_composable(&hw, problem).expect("compiles");
                let stage = &plan.stages()[0];
                let settings_list = CubeMaxPoolRoutine::settings(&hw);
                for s in settings_list {
                    let geometry = TileGeometry::new(&s, problem.channels, plane_width);
                    let expected_part = problem.space(geometry, plane_width).partitioning();
                    let expected_mk = CubeWindowReduceMicrokernel::best(
                        &hw,
                        &space::work_item(&expected_part),
                        &s.microkernel,
                    )
                    .expect("cube window reduce runs everywhere");
                    let mut vec_req = Vectorization::new();
                    expected_mk.vectorize(
                        &WindowReduceCubeSpace {
                            channel_count: expected_part.leaf().extent(CHANNEL),
                        },
                        &mut vec_req,
                    );
                    let expected_width = problem.width(&hw, &expected_part, vec_req);
                    let expected_grid = Grid::new(
                        &hw,
                        &expected_part,
                        CubeResources {
                            plane_width: plane_width as u32,
                            shared_memory: 0,
                        },
                    );
                    let scope = ScopeSettings::Cube(CubeCompositionSettings {
                        planes_per_cube_count: s.planes as u32,
                        rows_per_plane_count: Some(s.rows_per_plane),
                        cols_per_unit_count: Some(s.cols_per_unit),
                        ..CubeCompositionSettings::DEFAULT
                    });
                    let composed_est = Candidate::estimate_with_settings(&hw, stage, &scope);
                    match (expected_grid, CubeMaxPoolRoutine::prepare(&hw, problem, &s)) {
                        (Ok(exp_grid), Ok((bp, grid))) => {
                            assert_eq!(bp.partitioning, expected_part);
                            assert_eq!(bp.width, expected_width);
                            assert_eq!(bp.checked, !problem.taps_in_bounds());
                            assert_eq!(
                                format!("{:?}", grid.launch.cube_count),
                                format!("{:?}", exp_grid.launch.cube_count)
                            );
                            assert_eq!(grid.launch.cube_dim, exp_grid.launch.cube_dim);
                            assert_eq!(grid.shared_memory, exp_grid.shared_memory);
                            assert_eq!(grid.planes(), exp_grid.planes());
                            let mut expected_est = KernelEstimate::from(&grid);
                            CubeMaxPoolRoutine::estimate(problem, &bp, &grid, &mut expected_est);
                            assert_eq!(composed_est, Some(expected_est));
                        }
                        (Err(exp_err), Err(got_err)) => {
                            assert_eq!(got_err, exp_err);
                            assert!(composed_est.is_none());
                        }
                        (exp, got) => panic!("mismatch for {s}: expected {exp:?}, got {got:?}"),
                    }
                }
                let zero = CubeMaxPoolRoutineSettings::new(0, 2, 1);
                assert!(matches!(
                    CubeMaxPoolRoutine::prepare(&hw, problem, &zero),
                    Err(Decline::Unserved { .. }
                        | Decline::DeviceLacks { .. }
                        | Decline::FormatUnserved { .. }
                        | Decline::ShapeUnserved { .. }
                        | Decline::InputUnserved { .. })
                ));
            }
        }
    }
}
