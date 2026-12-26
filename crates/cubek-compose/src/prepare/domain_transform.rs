//! Pure structural extraction and cube/unit launch preparation for domain-transform stages
//! ([`DomainTransformSpecs`], [`DomainTransformPreparer`]).

use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::tile::space::UnitCube;
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubek_microkernel::fft::cube::{
    CubeFftMicrokernel, CubeFftMicrokernelSettings, CubeFftWorkItem,
};
use cubek_microkernel::fft::unit::{
    UnitFftMicrokernel, UnitFftMicrokernelSettings, UnitFftWorkItem,
};
use cubek_microkernel::fft::{FftCubeStage, FftKind, FftUnitStage};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::operand::{FftLayout, FftStageKind};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::planning::{DomainTransformMicrokernel, MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::problem::{DomainTransformKind, ElementaryProblem};
use crate::settings::{CubeCompositionSettings, UnitCompositionSettings};

const UNSUPPORTED_DOMAIN_TRANSFORM: &str =
    "stage does not match a single-node FFT domain transform";
const EXPECTED_CUBE_FFT_STAGE: &str = "domain-transform stage requires unit-scope execution";
const EXPECTED_UNIT_FFT_STAGE: &str = "domain-transform stage requires cube-scope execution";
const ZERO_WORK_COUNT: &str = "FFT stage requires at least one work item";

/// Extracted transform family, stage kind, layout, axis, and work geometry of an FFT
/// domain-transform stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DomainTransformSpecs {
    /// Transform family (complex, real forward, or real inverse).
    pub kind: FftKind,
    /// Specific stage within direct, four-step, or packed-real FFT decomposition.
    pub stage: FftStageKind,
    /// Complex operand memory layout (planar or interleaved).
    pub layout: FftLayout,
    /// Whether the stage uses the inverse twiddle sign.
    pub inverse: bool,
    /// Non-axis work dimension enumerating cubes (cube stages) or elements (unit stages).
    pub work_dim: Dimension,
    /// Number of work items along `work_dim`.
    pub work_count: usize,
    /// Zero-based tensor axis index transformed by the FFT.
    pub axis_dim_index: usize,
    /// Extent along the transform axis dimension (butterfly length for cube stages).
    pub fft_len_count: usize,
    /// Scalar floating-point storage element type.
    pub element: ElemType,
}

impl DomainTransformSpecs {
    /// Structurally extracts a single-node [`DomainTransformKind::Fft`] stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is not a single FFT domain-transform node with a
    /// bound floating-point output over `[work_dim, axis_dim]` (in either order) and non-zero
    /// work count.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_DOMAIN_TRANSFORM)?;
        let ElementaryProblem::DomainTransform(DomainTransformKind::Fft {
            inverse,
            real,
            stage: fft_stage,
            layout,
            dim: axis_dim,
        }) = node.problem
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_DOMAIN_TRANSFORM,
            });
        };
        let Some(&out_id) = node.outputs.first() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_DOMAIN_TRANSFORM,
            });
        };
        let out_op = extractor.extract_operand(out_id, UNSUPPORTED_DOMAIN_TRANSFORM)?;
        let out_binding = out_op.binding_or(UNSUPPORTED_DOMAIN_TRANSFORM)?;
        let work_dim = extract_work_dim(&out_op.spec.dims, axis_dim)?;
        let space = stage.problem.space();
        let work_count = space.extent(work_dim);
        if work_count == 0 {
            return Err(Decline::Unserved {
                why: ZERO_WORK_COUNT,
            });
        }
        let fft_len_count = space.extent(axis_dim);
        let kind = classify_fft_kind(real, inverse);
        Ok(Self {
            kind,
            stage: fft_stage,
            layout,
            inverse,
            work_dim,
            work_count,
            axis_dim_index: usize::from(axis_dim.0),
            fft_len_count,
            element: out_binding.storage_elem,
        })
    }

    /// Returns `true` when this stage lowers to [`CubeFftMicrokernel`].
    pub const fn is_cube_stage(&self) -> bool {
        cube_stage_of(self.stage).is_some()
    }

    /// Returns `true` when this stage lowers to [`UnitFftMicrokernel`].
    pub const fn is_unit_stage(&self) -> bool {
        unit_stage_of(self.stage).is_some()
    }
}

/// Pure launch preparer lowering [`DomainTransformKind::Fft`] stages into
/// [`CubeFftMicrokernel`] or [`UnitFftMicrokernel`] purely from graph structure.
pub(crate) struct DomainTransformPreparer;

impl DomainTransformPreparer {
    /// Prepares a cube-scope radix-2 FFT stage (`Direct`, `FourStepRadix1`, `FourStepRadix2`) on
    /// `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `specs` is not a cube FFT stage, when [`CubeFftMicrokernel`]
    /// declines the transform (including [`Decline::SharedMemoryPastDevice`]), or when the launch
    /// grid or `contract` cannot fit on `hw`.
    pub(crate) fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DomainTransformSpecs,
        _settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let Some(cube_stage) = cube_stage_of(specs.stage) else {
            return Err(Decline::Unserved {
                why: EXPECTED_CUBE_FFT_STAGE,
            });
        };
        let item = CubeFftWorkItem {
            kind: specs.kind,
            stage: cube_stage,
            layout: specs.layout,
            inverse: specs.inverse,
            fft_len_count: specs.fft_len_count,
            axis_dim: specs.axis_dim_index,
            element: specs.element,
        };
        let microkernel =
            CubeFftMicrokernel::best(hw, &item, &CubeFftMicrokernelSettings::default())?;
        let extractor = StageExtractor::new(stage);
        let max_cubes_x = hw.properties.hardware.max_cube_count.0.max(1) as usize;
        let items_per_cube = specs.work_count.div_ceil(max_cubes_x).max(1);
        let partitioning = Partitioning::new(
            Space::new(&[(specs.work_dim, specs.work_count)]),
            Levels::leaf(&[(specs.work_dim, items_per_cube)])
                .cubes(&[specs.work_dim])
                .build(),
        );
        let resources = CubeResources {
            plane_width: microkernel.threads_per_cube_count() as u32,
            shared_memory: microkernel.shared_memory_bytes(),
        };
        extractor.finalize_stage(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning,
                resources,
                lane_count: 1,
                output_element_count: specs.work_count.saturating_mul(specs.fft_len_count),
                out_elem_size_bytes: specs.element.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &[specs.work_dim],
            MicrokernelNode::DomainTransform(Box::new(DomainTransformMicrokernel::CubeFft(
                microkernel,
            ))),
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
            },
        )
    }

    /// Prepares a unit-scope elementwise FFT stage (`FourStepTranspose`, `RealPack`, `RealPost`,
    /// `RealPre`, `RealUnpack`) on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `specs` is not a unit FFT stage, when [`UnitFftMicrokernel`]
    /// declines the work item, or when the launch grid or `contract` cannot fit on `hw`.
    pub(crate) fn prepare_unit(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &DomainTransformSpecs,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let Some(unit_stage) = unit_stage_of(specs.stage) else {
            return Err(Decline::Unserved {
                why: EXPECTED_UNIT_FFT_STAGE,
            });
        };
        let item = UnitFftWorkItem {
            stage: unit_stage,
            layout: specs.layout,
            axis_dim: specs.axis_dim_index,
            element: specs.element,
        };
        let microkernel =
            UnitFftMicrokernel::best(hw, &item, &UnitFftMicrokernelSettings::default())?;
        let extractor = StageExtractor::new(stage);
        let plane_width = UnitCompositionSettings::clamped_dispatch_plane(hw) as usize;
        let max_planes = hw.full_cube_planes().max(1);
        let plane_count = (settings.units_per_cube_count as usize)
            .div_ceil(plane_width)
            .clamp(1, max_planes);
        let units_per_cube = plane_width.saturating_mul(plane_count).max(1);
        let max_cubes_x = hw.properties.hardware.max_cube_count.0.max(1) as usize;
        let max_units_x = max_cubes_x.saturating_mul(units_per_cube).max(1);
        let items_per_unit = specs.work_count.div_ceil(max_units_x).max(1);
        let partitioning = Partitioning::new(
            Space::new(&[(specs.work_dim, specs.work_count)]),
            Levels::leaf(&[(specs.work_dim, items_per_unit)])
                .launch_units(
                    &[specs.work_dim],
                    UnitCube {
                        plane_unit_count: plane_width,
                        plane_count,
                    },
                )
                .build(),
        );
        extractor.finalize_stage(
            hw,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Unit,
                partitioning,
                resources: CubeResources {
                    plane_width: plane_width as u32,
                    shared_memory: 0,
                },
                lane_count: 1,
                output_element_count: specs.work_count,
                out_elem_size_bytes: specs.element.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            &[specs.work_dim],
            MicrokernelNode::DomainTransform(Box::new(DomainTransformMicrokernel::UnitFft(
                microkernel,
            ))),
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
            },
        )
    }
}

fn extract_work_dim(dims: &[Dimension], axis_dim: Dimension) -> Result<Dimension, Decline> {
    match *dims {
        [first, second] if first == axis_dim && second != axis_dim => Ok(second),
        [first, second] if second == axis_dim && first != axis_dim => Ok(first),
        _ => Err(Decline::Unserved {
            why: UNSUPPORTED_DOMAIN_TRANSFORM,
        }),
    }
}

const fn classify_fft_kind(real: bool, inverse: bool) -> FftKind {
    match (real, inverse) {
        (false, _) => FftKind::Complex,
        (true, false) => FftKind::RealForward,
        (true, true) => FftKind::RealInverse,
    }
}

const fn cube_stage_of(stage: FftStageKind) -> Option<FftCubeStage> {
    match stage {
        FftStageKind::Direct => Some(FftCubeStage::Direct),
        FftStageKind::FourStepRadix1 => Some(FftCubeStage::FourStepRadix1),
        FftStageKind::FourStepRadix2 => Some(FftCubeStage::FourStepRadix2),
        FftStageKind::FourStepTranspose
        | FftStageKind::RealPack
        | FftStageKind::RealPost
        | FftStageKind::RealPre
        | FftStageKind::RealUnpack => None,
    }
}

const fn unit_stage_of(stage: FftStageKind) -> Option<FftUnitStage> {
    match stage {
        FftStageKind::FourStepTranspose => Some(FftUnitStage::FourStepTranspose),
        FftStageKind::RealPack => Some(FftUnitStage::RealPack),
        FftStageKind::RealPost => Some(FftUnitStage::RealPost),
        FftStageKind::RealPre => Some(FftUnitStage::RealPre),
        FftStageKind::RealUnpack => Some(FftUnitStage::RealUnpack),
        FftStageKind::Direct | FftStageKind::FourStepRadix1 | FftStageKind::FourStepRadix2 => None,
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Dimension;
    use cubecl::tile::launch::Decline;
    use cubek_std::devices;
    use cubek_std::operand::{FftLayout, FftStageKind};

    use crate::launch::prepared::PreparedLaunch;
    use crate::problem::{Composable, CompositionRecorder, DomainTransformKind};
    use crate::settings::{CubeCompositionSettings, ScopeSettings, UnitCompositionSettings};

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const WORK: Dimension = Dimension(255);

    struct FftTestFixture {
        inverse: bool,
        real: bool,
        stage: FftStageKind,
        layout: FftLayout,
        axis: u8,
        work_count: usize,
        fft_len: usize,
    }

    impl Composable for FftTestFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            let axis_dim = Dimension(self.axis);
            recorder.dims(&[(WORK, self.work_count), (axis_dim, self.fft_len)]);
            let x = recorder.input(&[WORK, axis_dim]);
            let y = recorder.domain_transform(
                DomainTransformKind::Fft {
                    inverse: self.inverse,
                    real: self.real,
                    stage: self.stage,
                    layout: self.layout,
                    dim: axis_dim,
                },
                &[x],
                &[WORK, axis_dim],
            );
            recorder.output(y).dynamic(&[WORK]);
            recorder.bind_plain(x, F32);
            recorder.bind_plain(y, F32);
        }
    }

    #[test]
    fn cube_and_unit_scopes_reject_mismatched_fft_stage_kinds() {
        let hw = devices::rtx_pro_6000();
        let cube_stage = FftTestFixture {
            inverse: false,
            real: false,
            stage: FftStageKind::Direct,
            layout: FftLayout::Planar,
            axis: 1,
            work_count: 8,
            fft_len: 64,
        };
        let unit_stage = FftTestFixture {
            stage: FftStageKind::FourStepTranspose,
            ..cube_stage
        };
        let cube_settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        let unit_settings = ScopeSettings::Unit(UnitCompositionSettings::DEFAULT);

        assert!(PreparedLaunch::prepare_composable(&hw, &cube_stage, &cube_settings).is_ok());
        assert!(PreparedLaunch::prepare_composable(&hw, &cube_stage, &unit_settings).is_err());
        assert!(PreparedLaunch::prepare_composable(&hw, &unit_stage, &unit_settings).is_ok());
        assert!(PreparedLaunch::prepare_composable(&hw, &unit_stage, &cube_settings).is_err());
    }

    #[test]
    fn cube_fft_declines_shared_memory_past_device() {
        let hw = devices::wgpu_no_subgroups();
        let oversized = FftTestFixture {
            inverse: false,
            real: false,
            stage: FftStageKind::Direct,
            layout: FftLayout::Planar,
            axis: 0,
            work_count: 4,
            fft_len: 4096,
        };
        let err = PreparedLaunch::prepare_composable(
            &hw,
            &oversized,
            &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
        )
        .expect_err("4096-point f32 FFT exceeds wgpu 16 KiB shared memory");
        assert!(matches!(err, Decline::SharedMemoryPastDevice { .. }));
    }
}
