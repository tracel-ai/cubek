use super::base::{
    self, CubeStagedBoxTaker, CubeStagedMatmulRoutineBlueprint, CubeStagedPlacement,
};
use super::block_scaled::{self, StagedShape};
use super::tma_stored::CubeStagedTmaStoredMatmulRoutine;
use super::units::CubeStagedMatmulRoutine;
use crate::kernels::{
    CUBE_STRIPS, CubeOrderLabel, MatmulBinding, MatmulPartitioning, MatmulRegionBinding,
    MatmulRegionOutput, MatmulRoutineProblem, MatmulTensors,
};
use cubecl::tile::launch::{
    CopyEngine, Decline, DestinationLaunch, VectorRequirement, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::{Pipelining, StagedOperands};
use cubecl::tune::Work;
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings,
    CubeStagedStore, CubeStagedTmaDecline, MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands, MatmulStoredTile};
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::OuterScaleSpread;
use cubek_std::layout::tile_order::TileOrder;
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
/// The stages are filled by the TMA engine when available, or by the device's unit/async-copy
/// fill otherwise (`CubeStagedFill::on`). Each cube's box drains whole into shared memory laid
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
    /// [`CubeStagedTmaStoredMatmulRoutine::block_scaled_settings`] races plus compact `16×N` and
    /// `32×N` decode whole-box shapes on TMA-capable devices, or unit-async-copy whole-box shapes
    /// on non-TMA devices with async copy.
    pub fn block_scaled_settings(hw: &Hardware) -> Vec<CubeStagedRegionMatmulRoutineSettings> {
        let probe = |product: &MatmulRoutineProblem,
                     setting: &CubeStagedRegionMatmulRoutineSettings| {
            let problem = CubeStagedRegionProblem {
                product: product.clone(),
                spec: MatmulRegionSpec::default(),
            };
            Self::prepare(hw, &problem, setting)
        };
        let shape = |steps, planes, pipelining| StagedShape {
            steps,
            planes,
            planes_along_k: 1,
            pipelining,
        };
        if hw.bulk_tensor_copy() {
            let mut listed = CubeStagedTmaStoredMatmulRoutine::block_scaled_whole_box_settings(
                hw,
                CubeStagedRegionMatmulRoutineSettings::new,
                probe,
            );
            let (triple, quad) = (Pipelining::TRIPLE, Pipelining::QUAD);
            let decode_shapes = [
                shape((1, 1, 1), (1, 4), quad),
                shape((1, 1, 1), (1, 4), triple),
                shape((1, 2, 1), (1, 4), quad),
                shape((1, 2, 1), (1, 4), triple),
                shape((1, 4, 1), (1, 4), triple),
                shape((2, 2, 1), (1, 4), triple),
                shape((1, 2, 1), (2, 4), triple),
                shape((2, 4, 1), (1, 4), triple),
                shape((1, 4, 1), (2, 4), triple),
            ];
            for setting in block_scaled::block_scaled_settings(
                hw,
                &decode_shapes,
                CubeStagedFill::BY_TMA,
                CubeStagedStore::Tma,
                on_grid,
                probe,
            ) {
                push_unique(&mut listed, setting);
            }
            return listed;
        }
        if !hw.unit_async_copy() {
            return Vec::new();
        }
        let shapes = [
            shape((4, 4, 1), (2, 4), Pipelining::TRIPLE),
            shape((2, 4, 1), (4, 2), Pipelining::DOUBLE),
            shape((1, 1, 4), (1, 4), Pipelining::DOUBLE),
            shape((1, 2, 4), (1, 4), Pipelining::DOUBLE),
            shape((2, 2, 4), (1, 4), Pipelining::DOUBLE),
            shape((1, 4, 4), (1, 4), Pipelining::DOUBLE),
            shape((2, 4, 4), (1, 4), Pipelining::DOUBLE),
        ];
        block_scaled::block_scaled_settings(
            hw,
            &shapes,
            CubeStagedFill::on(hw),
            CubeStagedStore::Tma,
            on_grid,
            probe,
        )
    }

    /// Extended block-scaled settings for dedicated block-scaled region-handoff races on `hw`:
    /// [`block_scaled_settings`](Self::block_scaled_settings) plus the curated `M >= 32` and
    /// large-`M` whole-box shapes (including two-filler and [`CUBE_STRIPS`] variants) from
    /// [`CubeStagedTmaStoredMatmulRoutine::block_scaled_extended_whole_box_settings`].
    pub fn block_scaled_extended_settings(
        hw: &Hardware,
    ) -> Vec<CubeStagedRegionMatmulRoutineSettings> {
        let mut listed = Self::block_scaled_settings(hw);
        if !hw.bulk_tensor_copy() {
            return listed;
        }
        let probe = |product: &MatmulRoutineProblem,
                     setting: &CubeStagedRegionMatmulRoutineSettings| {
            let problem = CubeStagedRegionProblem {
                product: product.clone(),
                spec: MatmulRegionSpec::default(),
            };
            Self::prepare(hw, &problem, setting)
        };
        for setting in CubeStagedTmaStoredMatmulRoutine::block_scaled_extended_whole_box_settings(
            hw,
            CubeStagedRegionMatmulRoutineSettings::new,
            probe,
        ) {
            push_unique(&mut listed, setting);
        }
        listed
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
    /// box (`CubeStagedStore::Tma`), was prepared for different column roles, or fails descriptor
    /// or operand binding.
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
        let out = sink(region);
        let binding = match base::bind_tma_inputs(tensors, &launcher, &blueprint)? {
            Some((lhs, rhs)) => MatmulBinding {
                launcher,
                lhs,
                rhs,
                out,
            },
            None => tensors.bind_packed_inputs(launcher, &blueprint, out)?,
        };
        base::launch_through::<O, _>(tensors, binding, blueprint, grid);
        Ok(())
    }
}

impl CubeStagedRegionMatmulRoutine {
    /// Declined when a non-TMA paired region launch reads a weight whose block scales are not
    /// stored in tiles (so the `S` role axis cannot be indexed directly).
    pub(crate) const SCALES_NOT_IN_TILES: Decline = Decline::Unserved {
        why: "a non-TMA region launch over paired column roles requires block scales stored in tiles",
    };

    /// Declined when a non-TMA paired region launch reads a weight whose outer scales vary by
    /// column (so the `S` role axis is not carried across the outer-scale projection).
    pub(crate) const OUTER_SCALES_BY_COLUMN: Decline = Decline::Unserved {
        why: "a non-TMA region launch over paired column roles does not support per-column outer scales",
    };

    /// Packed (decoded-weight) settings raced by region-handoff launches on devices with matrix
    /// instructions: curated whole-box configurations (`planes_along_k == 1`, even
    /// `planes.along_n` for paired column roles) covering FP8 in-place LHS, stored-as-packed
    /// decoding, and decoded-in-stage boxes (including compact `16×N` and `32×N` decode boxes).
    /// Returns empty on devices without matrix instructions.
    pub(crate) fn packed_settings(hw: &Hardware) -> Vec<CubeStagedRegionMatmulRoutineSettings> {
        if !hw.offers_matrix_instruction() {
            return Vec::new();
        }
        let mut listed = Vec::new();
        in_place_packed_settings(hw, &mut listed);
        stored_packed_settings(hw, &mut listed);
        decoded_packed_settings(&mut listed);
        listed
    }

    /// Every region-handoff setting worth racing on `hw` (float, packed, and block-scaled),
    /// deduplicated in order.
    pub(crate) fn all_settings(hw: &Hardware) -> Vec<CubeStagedRegionMatmulRoutineSettings> {
        let mut listed = Vec::new();
        for setting in Self::settings(hw)
            .into_iter()
            .chain(Self::packed_settings(hw))
            .chain(Self::block_scaled_settings(hw))
        {
            push_unique(&mut listed, setting);
        }
        listed
    }

    /// Prepares a region-handoff launch using a specific stage `fill` engine.
    fn prepare_filled(
        hw: &Hardware,
        problem: &CubeStagedRegionProblem,
        settings: &CubeStagedRegionMatmulRoutineSettings,
        fill: CubeStagedFill,
    ) -> Result<(CubeStagedRegionMatmulRoutineBlueprint, Grid), Decline> {
        let rhs_order = problem
            .product
            .packings()
            .rhs
            .and_then(|packing| packing.operand.tile_order());
        if fill.engine != CopyEngine::Tma {
            Self::check_non_tma_roles(
                problem.product.roles,
                rhs_order,
                problem.product.stored_tiles.rhs,
                problem.product.inputs.rhs.outer_spread,
            )?;
        }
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
        if fill.engine == CopyEngine::Tma {
            placement.check_tma_fill(hw)?;
        }
        let (mut blueprint, grid) =
            placement.prepare_with_extra_smem(hw, problem.spec.extra_shared_memory_bytes)?;
        blueprint.widths.out = Self::region_output_width(
            hw,
            &problem.product,
            problem.spec,
            blueprint.partitioning.columns() as usize,
        );
        Ok((blueprint, grid))
    }

    /// Computes the output vector width for the region consumer's destination buffer: the widest
    /// device load admitted by `spec.output_alignment`, `spec.output_start_bytes`, one role's
    /// columns per cube box (`box_cols`), and the total per-role column count `product.n`.
    pub(crate) fn region_output_width(
        hw: &Hardware,
        product: &MatmulRoutineProblem,
        spec: MatmulRegionSpec,
        box_cols: usize,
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
            elements: box_cols,
        });
        vectorization.require(VectorRequirement::Access {
            operand: out,
            elements: product.n,
        });
        vectorization.width(out, |_| hw.load_values(element))
    }

    /// Checks that a non-TMA paired-role region launch has tiled block scales and no per-column
    /// outer scales so `S` can be addressed directly at bind time.
    pub(crate) fn check_non_tma_roles(
        roles: ColumnRoles,
        rhs_order: Option<TileOrder>,
        rhs_stored_tile: Option<MatmulStoredTile>,
        rhs_outer: OuterScaleSpread,
    ) -> Result<(), Decline> {
        if roles == ColumnRoles::Single {
            return Ok(());
        }
        if matches!(
            rhs_outer,
            OuterScaleSpread::PerRow | OuterScaleSpread::PerSlabRow
        ) {
            return Err(Self::OUTER_SCALES_BY_COLUMN);
        }
        if rhs_stored_tile.is_none() {
            return Err(CubeStagedTmaDecline::RolesApart.into());
        }
        match rhs_order {
            Some(order) if order.roles() == roles && order.scales_in_tiles() => Ok(()),
            Some(order) if order.roles() == roles => Err(Self::SCALES_NOT_IN_TILES),
            _ => Err(CubeStagedTmaDecline::RolesApart.into()),
        }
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

/// Appends FP8 in-place LHS packed settings when `hw` contracts FP8 in registers.
fn in_place_packed_settings(
    hw: &Hardware,
    listed: &mut Vec<CubeStagedRegionMatmulRoutineSettings>,
) {
    if !hw.contracts_fp8_in_registers() {
        return;
    }
    const IN_PLACE_BOXES: [((usize, usize), (usize, usize)); 6] = [
        ((4, 2), (2, 4)),
        ((4, 2), (4, 2)),
        ((2, 4), (4, 2)),
        ((4, 2), (2, 2)),
        ((2, 4), (2, 2)),
        ((4, 2), (1, 4)),
    ];
    let [along_m, _] = CUBE_STRIPS;
    for (steps, planes) in IN_PLACE_BOXES {
        for (pipelining, stage_steps) in [
            (Pipelining::DOUBLE, 2),
            (Pipelining::SINGLE, 2),
            (Pipelining::SINGLE, 4),
        ] {
            let mk = CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                .staging(StagedOperands::Rhs)
                .stage_steps(stage_steps);
            push_unique(listed, on_grid(mk));
            if pipelining == Pipelining::DOUBLE && stage_steps == 2 && planes.0 * planes.1 >= 8 {
                push_unique(
                    listed,
                    CubeStagedRegionMatmulRoutineSettings::new(mk, 0, along_m),
                );
            }
        }
    }
}

/// Appends stored-as-packed region settings when `hw` decodes in registers or offers async unit copy.
fn stored_packed_settings(hw: &Hardware, listed: &mut Vec<CubeStagedRegionMatmulRoutineSettings>) {
    let decodes = CubeStagedMatmulRoutine::decodes_in_registers(hw);
    if !decodes && !hw.unit_async_copy() {
        return;
    }
    let [along_m, _] = CUBE_STRIPS;
    for (fragments, planes) in [
        ((4, 2, 2), (2, 4)),
        ((4, 4, 2), (2, 2)),
        ((4, 2, 2), (2, 2)),
        ((2, 4, 2), (2, 2)),
        ((4, 2, 2), (1, 4)),
    ] {
        let double =
            CubeStagedMatmulRoutine::stored_draining(fragments, planes, Pipelining::DOUBLE);
        push_unique(listed, on_grid(double));
        if planes.0 * planes.1 >= 8 {
            push_unique(
                listed,
                CubeStagedRegionMatmulRoutineSettings::new(double, 0, along_m),
            );
        }
        push_unique(
            listed,
            on_grid(CubeStagedMatmulRoutine::stored_draining(
                fragments,
                planes,
                Pipelining::SINGLE,
            )),
        );
    }
    for mk in [
        CubeStagedMatmulRoutine::STORED[0],
        CubeStagedMatmulRoutine::STORED[1],
    ] {
        push_unique(listed, on_grid(mk));
    }
    if !decodes {
        return;
    }
    push_unique(listed, on_grid(CubeStagedMatmulRoutine::STORED_WIDEST[0]));
}

/// Appends decoded-in-stage packed region settings.
fn decoded_packed_settings(listed: &mut Vec<CubeStagedRegionMatmulRoutineSettings>) {
    const DECODED_BOXES: [((usize, usize), (usize, usize)); 11] = [
        ((4, 2), (2, 4)),
        ((4, 2), (2, 2)),
        ((2, 4), (2, 2)),
        ((4, 2), (1, 4)),
        ((4, 2), (1, 2)),
        ((2, 2), (1, 2)),
        ((1, 2), (1, 2)),
        ((1, 2), (1, 4)),
        ((1, 4), (1, 4)),
        ((2, 2), (1, 4)),
        ((2, 4), (1, 4)),
    ];
    for (steps, planes) in DECODED_BOXES {
        for pipelining in [Pipelining::DOUBLE, Pipelining::SINGLE] {
            push_unique(
                listed,
                on_grid(
                    CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                        .stage_steps(2),
                ),
            );
        }
        if matches!(planes, (1, 4) | (2, 2)) {
            push_unique(
                listed,
                on_grid(
                    CubeStagedMatmulMicrokernelSettings::in_steps(
                        steps,
                        planes,
                        Pipelining::SINGLE,
                    )
                    .stage_steps(4),
                ),
            );
        }
    }
}

fn on_grid(
    microkernel: CubeStagedMatmulMicrokernelSettings,
) -> CubeStagedRegionMatmulRoutineSettings {
    CubeStagedRegionMatmulRoutineSettings::new(microkernel, 0, CubeOrder::RowMajor)
}

fn push_unique(
    listed: &mut Vec<CubeStagedRegionMatmulRoutineSettings>,
    setting: CubeStagedRegionMatmulRoutineSettings,
) {
    if !listed.contains(&setting) {
        listed.push(setting);
    }
}

impl Routine for CubeStagedRegionMatmulRoutine {
    type Problem = CubeStagedRegionProblem;
    type Microkernel = CubeStagedMatmulMicrokernel;
    type Settings = CubeStagedRegionMatmulRoutineSettings;
    type Blueprint = CubeStagedRegionMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// [`CubeStagedTmaStoredMatmulRoutine`]'s float boxes plus compact `16×N` and `32×N` decode
    /// boxes on TMA-capable devices, or compact unit/async-copy whole-box float settings on
    /// non-TMA devices offering matrix instructions.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let boxed = |(along_m, along_n, depth), (planes_m, planes_n), pipelining| {
            let mk = CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::grid(along_m, along_n, depth),
                MatmulPlaneLayout::new(planes_m, planes_n),
            )
            .pipelined(pipelining);
            on_grid(mk)
        };
        if hw.bulk_tensor_copy() {
            let mut listed =
                CubeStagedTmaStoredMatmulRoutine::whole_box_settings(hw, Self::Settings::new);
            for (grid, planes) in [
                ((1, 2, 2), (1, 2)),
                ((1, 2, 2), (1, 4)),
                ((1, 4, 2), (1, 4)),
                ((2, 2, 2), (1, 2)),
                ((2, 2, 2), (1, 4)),
                ((2, 4, 2), (1, 4)),
            ] {
                push_unique(&mut listed, boxed(grid, planes, Pipelining::TRIPLE));
            }
            return listed;
        }
        if !hw.offers_matrix_instruction() {
            return Vec::new();
        }
        [
            ((2, 2, 2), (2, 2)),
            ((2, 4, 2), (2, 2)),
            ((4, 2, 2), (2, 2)),
            ((1, 2, 2), (1, 2)),
            ((1, 2, 2), (1, 4)),
            ((2, 2, 2), (1, 2)),
            ((2, 2, 2), (1, 4)),
        ]
        .into_iter()
        .map(|(grid, planes)| boxed(grid, planes, Pipelining::DOUBLE))
        .collect()
    }

    fn prepare_first_served(
        hw: &Hardware,
        problem: &Self::Problem,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let settings = match problem.product.packings() != MatmulOperands::all(None) {
            true => [Self::block_scaled_settings(hw), Self::packed_settings(hw)].concat(),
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
        if settings.filling_planes > 0 {
            CopyEngine::Tma.runs_on(&hw.properties)?;
            let fill = CubeStagedFill {
                engine: CopyEngine::Tma,
                filling_planes: settings.filling_planes,
            };
            return Self::prepare_filled(hw, problem, settings, fill);
        }
        if hw.bulk_tensor_copy() {
            match Self::prepare_filled(hw, problem, settings, CubeStagedFill::BY_TMA) {
                Ok(prepared) => return Ok(prepared),
                Err(Decline::Unserved { .. }) => {}
                Err(decline) => return Err(decline),
            }
        }
        Self::prepare_filled(hw, problem, settings, CubeStagedFill::on(hw))
    }
}
