use crate::kernels::tiled::{
    ConvTensors, CubeStagedConvPrepared, CubeStagedConvPreparer, CubeStagedConvSettings,
    CubeStagedConvTuneKey,
};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;

/// One setting the cube staged routine lists, for the device it was listed on: what a caller that
/// measures the settings identifies a candidate by, and launches again once it is found fastest.
///
/// # Guarantees
///
/// Clones share the launches the candidate prepared, each problem prepared once.
#[derive(Debug, Clone)]
pub struct CubeStagedConvCandidate {
    preparer: CubeStagedConvPreparer,
}

impl CubeStagedConvCandidate {
    /// `settings` on `hw`, having prepared nothing yet.
    pub fn new(settings: CubeStagedConvSettings, hw: &Hardware) -> Self {
        Self {
            preparer: CubeStagedConvPreparer::new(settings, hw),
        }
    }

    /// Every setting the routine lists on `hw`, the first of them the base.
    ///
    /// # Guarantees
    ///
    /// The same settings in the same order for the same `hw`, so a set raced over them checksums
    /// alike.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        CubeStagedConvPreparer::list(hw)
            .into_iter()
            .map(|preparer| Self { preparer })
            .collect()
    }

    /// The settings this candidate launches, which name it.
    pub fn settings(&self) -> &CubeStagedConvSettings {
        self.preparer.settings()
    }

    /// The convolution `tensors` state, at this candidate's settings.
    ///
    /// # Assumptions
    ///
    /// The tensors live on the device `hw` named at [`new`](Self::new), and on one client for the
    /// candidate's life: the grid a candidate keeps settles its launcher on the first client it
    /// binds for.
    ///
    /// # Errors
    ///
    /// Why the device cannot run it at these settings, as [`serves`](Self::serves) says.
    pub fn launch(&self, tensors: ConvTensors) -> Result<(), Decline> {
        self.preparer.launch(tensors)
    }

    /// Whether the device runs `tensors` at these settings: prepared and bound, nothing launched.
    ///
    /// # Assumptions
    ///
    /// As [`launch`](Self::launch).
    ///
    /// # Errors
    ///
    /// The refusal of the routine's preparation, or of the binding at a width its operands cannot
    /// serve.
    pub fn serves(&self, tensors: &ConvTensors) -> Result<(), Decline> {
        self.preparer.serves(tensors)
    }

    /// The launch this candidate prepares for the problem `key` describes, or `None` where the
    /// routine declines it.
    ///
    /// # Guarantees
    ///
    /// Where it is `None`, [`launch`](Self::launch) declines before compiling anything. The launch
    /// is the one [`launch`](Self::launch) compiles for a convolution `key` keys only where its
    /// batch is exact (or not contracted) and its output is dense from its buffer's start: the key
    /// rounds a contracted batch up to a power of two, which sets the stage walk, and omits the
    /// output's layout, which sets the masking and the width it is written at.
    pub fn prepared(&self, key: &CubeStagedConvTuneKey) -> Option<CubeStagedConvPrepared> {
        self.preparer.prepare_keyed(key)
    }

    /// The estimate of the launch this candidate prepares for the problem `key` describes, its
    /// demand the problem's, or `None` where the routine declines it: what a caller that measures
    /// the settings places the candidate by before timing it.
    ///
    /// # Guarantees
    ///
    /// The estimate is of the launch [`prepared`](Self::prepared) returns, so it describes the
    /// launch of a convolution `key` keys under the same two conditions.
    pub fn estimate(&self, key: &CubeStagedConvTuneKey) -> Option<KernelEstimate> {
        self.preparer.estimate_keyed(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::ConvolutionOperation;
    use crate::eval::benchmarks::{Conv2dElement, Conv2dProblem, settings};
    use crate::kernels::tiled::routines::test_support::{
        cmma_8x32_only, dense, nvidia, nvidia_tf32,
    };
    use crate::kernels::tiled::{ConvBias, ConvProblem, ConvRoutine, CubeStagedConvRoutine};
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
    use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings as Fragments;
    use cubek_std::devices::topology;
    use cubek_std::routine::Routine;

    const ROW_COUNT: usize = 8;
    const FRAGMENT_COUNT: usize = 16;

    /// Every grid is wide enough to fill the device, so only the boxes' fit varies, and stays
    /// within the 65535 cubes a device takes along z.
    const WIDE_BATCH_COUNT: usize = 4096;

    fn key(problem: Conv2dProblem) -> CubeStagedConvTuneKey {
        CubeStagedConvTuneKey::of_problem(&ConvProblem::from(&problem), &nvidia())
    }

    /// `WIDE_BATCH_COUNT` batches of a map 56 wide, held by a few rows.
    fn wide_map_56() -> Conv2dProblem {
        Conv2dProblem {
            input_shape: [WIDE_BATCH_COUNT, 64, 12, 58],
            weight_shape: [128, 64, 3, 3],
            ..dense()
        }
    }

    /// `WIDE_BATCH_COUNT` batches of a map 7 wide and 7 tall.
    fn wide_map_7() -> Conv2dProblem {
        Conv2dProblem {
            input_shape: [WIDE_BATCH_COUNT, 64, 9, 9],
            ..dense()
        }
    }

    /// The launch `settings` prepare on `hw` for `key`.
    fn prepared(
        settings: CubeStagedConvSettings,
        hw: &Hardware,
        key: &CubeStagedConvTuneKey,
    ) -> CubeStagedConvPrepared {
        CubeStagedConvCandidate::new(settings, hw)
            .prepared(key)
            .expect("the candidate prepares the key")
    }

    /// A flattened candidate prepares a forward of two spatial dims, as its launch flattens it.
    #[test]
    fn a_flattened_candidate_prepares_a_forward() {
        let flattened = settings::F2X2_P2X2_T16.flattened();
        let candidate = CubeStagedConvCandidate::new(flattened, &nvidia());
        assert!(candidate.prepared(&key(wide_map_7())).is_some());
    }

    /// Seven 8-row instructions cover a map 56 wide whole, and the base's boxes overhang it
    /// little: neither covers twice the map.
    #[test]
    fn a_map_56_wide_is_covered_closely_by_the_56_row_candidate_and_the_base() {
        let (hw, key) = (cmma_8x32_only(), key(wide_map_56()));
        let base = CubeStagedConvSettings::new(
            ROW_COUNT,
            Fragments::grid(2, 2, 1),
            MatmulPlaneLayout::new(2, 2),
        );
        for settings in [settings::F7X1_P1X2_T8, base] {
            let coverage = *prepared(settings, &hw, &key).coverage();
            assert!(
                coverage.covered_cells < 2 * coverage.problem_cells,
                "{settings}"
            );
        }
    }

    /// Boxes of sixteen fragments of rows overhang a map 56 wide by at least twice its cells.
    #[test]
    fn boxes_of_sixteen_fragments_cover_twice_a_map_56_wide() {
        let (hw, key) = (cmma_8x32_only(), key(wide_map_56()));
        let overhanging = CubeStagedConvSettings::new(
            ROW_COUNT,
            Fragments::grid(FRAGMENT_COUNT, 1, 1),
            MatmulPlaneLayout::new(1, 2),
        );
        let coverage = *prepared(overhanging, &hw, &key).coverage();
        assert!(coverage.covered_cells >= 2 * coverage.problem_cells);
    }

    /// One batch of a map 7 wide spawns a cube for each box of its one position across, so its
    /// grid falls short of half what fills the device, where `WIDE_BATCH_COUNT` batches fill it.
    #[test]
    fn one_batch_of_a_map_7_wide_spawns_short_of_half_the_device() {
        let hw = cmma_8x32_only();
        let settings = settings::F1X1_P1X1_T8_A7;
        let short = |problem| {
            let prepared = prepared(settings, &hw, &key(problem));
            let wanted = hw
                .cubes_to_fill(prepared.cube_dim().num_elems())
                .expect("the device states its cores");
            wanted as usize > 2 * prepared.coverage().cube_count
        };
        assert!(short(Conv2dProblem {
            input_shape: [1, 64, 9, 9],
            ..wide_map_7()
        }));
        assert!(!short(wide_map_7()));
    }

    /// A contraction of one stage compiles one launch at either ring, so the round keeps one; one
    /// of many stages keeps both.
    #[test]
    fn a_double_ring_over_one_stage_is_the_single_ring_launch() {
        let hw = nvidia();
        let base = settings::F2X2_P2X2_T16;
        let one_stage = key(Conv2dProblem {
            input_shape: [1, 16, 8, 8],
            weight_shape: [32, 16, 1, 1],
            ..dense()
        });
        assert_eq!(
            prepared(base, &hw, &one_stage),
            prepared(base.double_ring(), &hw, &one_stage)
        );
        let many = key(dense());
        assert_ne!(
            prepared(base, &hw, &many),
            prepared(base.double_ring(), &hw, &many)
        );
    }

    /// The list comes out the same every time it is built, so an autotune over it checksums
    /// alike.
    #[test]
    fn the_list_is_built_in_one_order() {
        let hw = nvidia();
        let names = || {
            CubeStagedConvCandidate::list(&hw)
                .iter()
                .map(|candidate| candidate.settings().to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(), names());
    }

    /// The launch a candidate prepares for a key is the one the real problem prepares, so the
    /// candidate tuned is the one run.
    #[test]
    fn a_candidate_prepares_for_a_key_the_launch_it_prepares_for_the_problem() {
        let hw = nvidia();
        let aligned = ConvProblem::from(&dense());
        let mut shifted = aligned.clone();
        shifted.start_bytes.lhs = 2;
        let biased = ConvProblem::from(&Conv2dProblem {
            bias: ConvBias::PerChannel,
            ..dense()
        });
        let data_grad = ConvProblem::from(&Conv2dProblem {
            operation: ConvolutionOperation::BackwardData,
            ..dense()
        });
        for problem in [aligned, shifted, biased, data_grad] {
            let key = CubeStagedConvTuneKey::of_problem(&problem, &hw);
            for candidate in CubeStagedConvCandidate::list(&hw) {
                let settings = candidate.settings();
                let problem = CubeStagedConvRoutine::flatten_problem(problem.clone(), settings);
                let real = CubeStagedConvRoutine::prepare(&hw, &problem, settings)
                    .ok()
                    .map(|(blueprint, grid)| {
                        CubeStagedConvPrepared::new(&problem, blueprint, grid.launch.cube_dim)
                    });
                assert_eq!(real, candidate.prepared(&key), "{settings}");
            }
        }
    }

    /// An `f32` problem prepares on a tf32 instruction only where its caller asks to be rounded.
    #[test]
    fn an_f32_problem_takes_a_tf32_instruction_only_when_rounded() {
        let hw = nvidia_tf32();
        let exact = ConvProblem::from(&Conv2dProblem {
            element: Conv2dElement::F32,
            ..dense()
        });
        let rounded = ConvProblem {
            converted: Some(ElemType::Float(FloatKind::TF32)),
            ..exact.clone()
        };
        let serves = |problem: &ConvProblem| {
            let key = CubeStagedConvTuneKey::of_problem(problem, &hw);
            CubeStagedConvCandidate::list(&hw)
                .iter()
                .any(|candidate| candidate.prepared(&key).is_some())
        };
        assert!(serves(&rounded));
        assert!(!serves(&exact));
    }

    /// A device whose plane width is a range lists nothing.
    #[test]
    fn a_ranged_plane_width_lists_nothing() {
        let mut hw = nvidia();
        let device = topology(&mut hw);
        (device.plane_size_min, device.plane_size_max) = (32, 64);
        assert!(CubeStagedConvCandidate::list(&hw).is_empty());
    }

    /// An element the device has no matrix instruction for leaves every listed setting declining
    /// the key.
    #[test]
    fn an_f32_problem_without_f32_instructions_is_declined_by_every_listed_setting() {
        let hw = nvidia();
        let key = key(Conv2dProblem {
            element: Conv2dElement::F32,
            ..dense()
        });
        let list = CubeStagedConvCandidate::list(&hw);
        assert!(!list.is_empty());
        assert!(
            list.iter()
                .all(|candidate| candidate.prepared(&key).is_none())
        );
    }
}
