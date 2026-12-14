use super::base::{
    self, CubeStagedBoxTaker, CubeStagedMatmulRoutineBlueprint, CubeStagedPlacement,
};
use super::tma_stored::CubeStagedTmaStoredMatmulRoutine;
use crate::kernels::{
    CubeOrderLabel, MatmulBinding, MatmulPartitioning, MatmulRegionBinding, MatmulRegionOutput,
    MatmulRoutineProblem, MatmulTensors,
};
use cubecl::tile::launch::{
    CopyEngine, Decline, DestinationLaunch, VectorRequirement, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tune::Work;
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings,
    CubeStagedStore,
};
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{EstimatedProblem, Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served};

/// Destination requirements supplied up front to [`CubeStagedRegionMatmulRoutine::prepare`] so
/// output vectorization and extra shared-memory reservations are validated before launch rather
/// than mutated on the prepared blueprint or grid afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatmulRegionSpec {
    /// Row-stride alignment of the destination buffer the consumer writes into.
    pub output_alignment: ElemAlignment,
    /// Byte offset where the destination buffer view starts past its allocation's start.
    pub output_start_bytes: u64,
    /// Additional cube shared memory in bytes reserved by the region consumer (e.g., a cube-local
    /// atomic scratch word).
    pub extra_shared_memory_bytes: usize,
}

impl Default for MatmulRegionSpec {
    fn default() -> Self {
        Self {
            output_alignment: ElemAlignment::ONE,
            output_start_bytes: 0,
            extra_shared_memory_bytes: 0,
        }
    }
}

/// Problem accepted by [`CubeStagedRegionMatmulRoutine`]: the underlying matmul problem together
/// with the region consumer's output alignment and extra shared-memory requirements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedRegionProblem {
    pub product: MatmulRoutineProblem,
    pub spec: MatmulRegionSpec,
}

impl EstimatedProblem for CubeStagedRegionProblem {
    fn demand(&self) -> Work {
        self.product.demand()
    }
}

/// `out = lhs · rhs` handing each cube's drained shared-memory region whole to a caller-supplied
/// [`DestinationLaunch`] (such as fused gated SwiGLU) rather than storing it via TMA.
///
/// The stages are filled by the TMA engine, each cube's box drains whole into shared memory laid
/// over rows, column roles, and a role's columns in that order, and the consumer reads the region
/// out of shared memory before writing its own output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedRegionMatmulRoutine;

/// Blueprint of [`CubeStagedRegionMatmulRoutine`].
pub type CubeStagedRegionMatmulRoutineBlueprint = CubeStagedMatmulRoutineBlueprint;

/// Settings of [`CubeStagedRegionMatmulRoutine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegionMatmulRoutineSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    /// Planes set aside to fill the stages beside the planes that contract.
    pub filling_planes: usize,
    pub cube_order: CubeOrder,
}

impl CubeStagedRegionMatmulRoutineSettings {
    fn new(
        microkernel: CubeStagedMatmulMicrokernelSettings,
        filling_planes: usize,
        cube_order: CubeOrder,
    ) -> Self {
        Self {
            microkernel,
            filling_planes,
            cube_order,
        }
    }
}

impl core::fmt::Display for CubeStagedRegionMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-region-matmul {} filling_planes={}{}",
            self.microkernel,
            self.filling_planes,
            CubeOrderLabel(self.cube_order)
        )
    }
}

impl CubeStagedRegionMatmulRoutine {
    /// Block-scaled settings raced by region-handoff launches on `hw`: the boxes
    /// [`CubeStagedTmaStoredMatmulRoutine::block_scaled_settings`] races, each kept where it hands
    /// a region of a product of its own box whole to a destination. None without a bulk tensor
    /// copy.
    pub fn block_scaled_settings(hw: &Hardware) -> Vec<CubeStagedRegionMatmulRoutineSettings> {
        let probe = |product: &MatmulRoutineProblem,
                     setting: &CubeStagedRegionMatmulRoutineSettings| {
            let problem = CubeStagedRegionProblem {
                product: product.clone(),
                spec: MatmulRegionSpec::default(),
            };
            Self::prepare(hw, &problem, setting)
        };
        CubeStagedTmaStoredMatmulRoutine::block_scaled_whole_box_settings(
            hw,
            CubeStagedRegionMatmulRoutineSettings::new,
            probe,
        )
    }

    /// Launches a prepared region-handoff matmul, passing the bound region to `sink` to construct
    /// the destination operand `O`.
    ///
    /// # Assumptions
    ///
    /// `blueprint` and `grid` come from [`prepare`](Routine::prepare) on `tensors`' problem.
    ///
    /// # Guarantees
    ///
    /// Launches once and allocates nothing.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] before launching if `blueprint` does not drain into a shared-memory
    /// box (`CubeStagedStore::Tma`), was prepared for different column roles, does not fill its
    /// stages by TMA, or fails descriptor binding.
    pub fn dispatch<O: DestinationLaunch>(
        tensors: &MatmulTensors<MatmulRegionOutput>,
        blueprint: CubeStagedRegionMatmulRoutineBlueprint,
        grid: Grid,
        sink: impl FnOnce(MatmulRegionBinding) -> O::Operand,
    ) -> Result<(), Decline> {
        if blueprint.microkernel.store() != CubeStagedStore::Tma {
            return Err(MATMUL_REGION_NOT_STORED_IN_BOX);
        }
        let roles = tensors.out().roles.count();
        if blueprint.partitioning.cube_space().roles() != roles {
            return Err(MATMUL_REGION_PREPARED_FOR_OTHER_ROLES);
        }
        let (launcher, region) = tensors.bind_region(&blueprint, &grid)?;
        let Some((lhs, rhs)) = base::bind_tma_inputs(tensors, &launcher, &blueprint)? else {
            return Err(MATMUL_REGION_FILLED_BY_UNITS);
        };
        let binding = MatmulBinding {
            launcher,
            lhs,
            rhs,
            out: sink(region),
        };
        base::launch_through::<O, _>(tensors, binding, blueprint, grid);
        Ok(())
    }
}

impl CubeStagedRegionMatmulRoutine {
    /// Computes the output vector width for the region consumer's destination buffer: the widest
    /// device load admitted by `spec.output_alignment`, `spec.output_start_bytes`, one role's
    /// columns per cube box, and the total per-role column count `product.n`.
    fn region_output_width(
        hw: &Hardware,
        product: &MatmulRoutineProblem,
        spec: MatmulRegionSpec,
        blueprint: &CubeStagedRegionMatmulRoutineBlueprint,
    ) -> usize {
        let out = MatmulOperand::Out;
        let element = product.elements.out;
        let start = ElemAlignment::at_start(spec.output_start_bytes, element.size());
        let mut vectorization = Vectorization::new();
        for alignment in [spec.output_alignment, start] {
            vectorization.require(VectorRequirement::Aligned {
                operand: out,
                alignment,
            });
        }
        vectorization.require(VectorRequirement::Access {
            operand: out,
            elements: blueprint.partitioning.columns() as usize,
        });
        vectorization.require(VectorRequirement::Access {
            operand: out,
            elements: product.n,
        });
        vectorization.width(out, |_| hw.load_values(element))
    }
}

/// What should hold of the blueprint of a region-handoff launch, and it is
/// [`Broken`](Decline::Broken) without: its microkernel drains its box whole into shared memory.
const MATMUL_REGION_NOT_STORED_IN_BOX: Decline = Decline::Broken {
    condition: "a launch of whole Regions drains its box into shared memory",
    cause: None,
};

/// What should hold of the blueprint of a launch handing whole Regions to a destination, and it
/// is [`Broken`](Decline::Broken) without: its cubes hold the tensors' roles.
const MATMUL_REGION_PREPARED_FOR_OTHER_ROLES: Decline = Decline::Broken {
    condition: "a launch of whole Regions was prepared for the tensors' roles",
    cause: None,
};

/// What should hold of the blueprint of a launch handing whole Regions to a destination, and it
/// is [`Broken`](Decline::Broken) without: the TMA engine fills its stages.
const MATMUL_REGION_FILLED_BY_UNITS: Decline = Decline::Broken {
    condition: "a launch of whole Regions fills its stages by the TMA engine",
    cause: None,
};

impl Routine for CubeStagedRegionMatmulRoutine {
    type Problem = CubeStagedRegionProblem;
    type Microkernel = CubeStagedMatmulMicrokernel;
    type Settings = CubeStagedRegionMatmulRoutineSettings;
    type Blueprint = CubeStagedRegionMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// [`CubeStagedTmaStoredMatmulRoutine`]'s float boxes: the `64 × 128` box four steps deep and
    /// the `64 × 64` box, each beside a filling plane. None without a bulk tensor copy.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedTmaStoredMatmulRoutine::whole_box_settings(hw, Self::Settings::new)
    }

    fn prepare_first_served(
        hw: &Hardware,
        problem: &Self::Problem,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let settings = match problem.product.packings() != MatmulOperands::all(None) {
            true => Self::block_scaled_settings(hw),
            false => Self::settings(hw),
        };
        first_served(
            settings
                .iter()
                .map(|settings| Self::prepare(hw, problem, settings)),
            ROUTINE_LISTS_NO_SETTING,
        )
    }

    fn vectorize(
        microkernel: &CubeStagedMatmulMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        base::vectorize(microkernel, partitioning, vectorization);
    }

    fn estimate(
        problem: &CubeStagedRegionProblem,
        blueprint: &CubeStagedRegionMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        base::estimate(&problem.product, blueprint, grid, estimate);
    }

    fn prepare(
        hw: &Hardware,
        problem: &CubeStagedRegionProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        CopyEngine::Tma.runs_on(&hw.properties)?;
        let fill = CubeStagedFill {
            engine: CopyEngine::Tma,
            filling_planes: settings.filling_planes,
        };
        let store = CubeStagedStore::Tma;
        let (read, picked) =
            CubeStagedPlacement::planned(hw, &problem.product, &settings.microkernel, fill, store)?;
        let placement = CubeStagedPlacement::taken_by(
            hw,
            &read,
            &settings.microkernel,
            settings.cube_order,
            fill,
            store,
            picked,
            CubeStagedBoxTaker::Destination,
        )?;
        placement.check_tma_fill(hw)?;
        let (mut blueprint, grid) =
            placement.prepare_with_extra_smem(hw, problem.spec.extra_shared_memory_bytes)?;
        blueprint.widths.out =
            Self::region_output_width(hw, &problem.product, problem.spec, &blueprint);
        Ok((blueprint, grid))
    }
}
