use super::CubeStagedConvCandidates;
use super::kernel::cube_staged_conv_kernel;
use crate::kernels::tiled::{
    ConvBinding, ConvDecline, ConvFlatten, ConvPartitioning, ConvProblem, ConvRoutine, ConvStaging,
    ConvTiles, CubeStagedConvSettings, TileConvBlueprint,
};
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::ComputeScope;
use cubek_microkernel::matmul::cube::{
    CubeStagedBox, CubeStagedDepth, CubeStagedFill, CubeStagedMicrokernel, CubeStagedNeighbours,
    CubeStagedWalk,
};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, KernelEstimate, Microkernel, StageLayout};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// A cube owning a box of the output rows and channels, staging the box's window of the input and
/// of the rhs once for its planes, which each own a tile of it: the rhs once per position across
/// where it lies along the dimension across
/// ([`ConvRoles::rhs_across`](crate::kernels::tiled::ConvRoles::rhs_across)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedConvRoutine;

impl Routine for CubeStagedConvRoutine {
    type Problem = ConvProblem;
    type Microkernel = CubeStagedMicrokernel;
    type Settings = CubeStagedConvSettings;
    type Blueprint = TileConvBlueprint<CubeStagedMicrokernel>;
    type Partitioning = ConvPartitioning;

    /// The device's own: [`CubeStagedConvCandidates`].
    fn settings(hw: &Hardware) -> Vec<CubeStagedConvSettings> {
        CubeStagedConvCandidates::on(hw)
            .map(|candidates| candidates.list())
            .unwrap_or_default()
    }

    /// Nothing of its microkernel's: the stage fill's own reads are the partitioning's.
    fn vectorize(
        _microkernel: &CubeStagedMicrokernel,
        partitioning: &ConvPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        partitioning.vectorize(vectorization);
    }

    /// The cube's staging, which its partitioning places, staged through shared memory as its
    /// microkernel reads it, and its planes' work.
    fn estimate(
        problem: &ConvProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let item = problem.work_item();
        let microkernel = &blueprint.microkernel;
        let stage = blueprint.partitioning.block().stage(&problem.roles());
        estimate.staging = Some(CubeStaging {
            slot_count: microkernel.estimated_ring(&item, &stage).slot_count as u32,
            engine: microkernel.stage_engine(&item, &stage),
            fill: microkernel.contraction_fill(&item, &stage),
            ..blueprint
                .partitioning
                .staging(&problem.elements, microkernel.pipelining)
        });
        blueprint
            .microkernel
            .count_shared(&item, blueprint.partitioning.boxes(), estimate);
        blueprint
            .microkernel
            .plane
            .estimate(&item, &(), grid.planes(), estimate);
    }

    /// The cube microkernel over the instruction `settings` ask for, a cube a box of the output,
    /// one plane for every tile of it, the stages held as the partitioning lays them out.
    fn prepare(
        hw: &Hardware,
        problem: &ConvProblem,
        settings: &CubeStagedConvSettings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        if problem.flatten != settings.flatten {
            return Err(ConvDecline::FlattenElsewhere.into());
        }
        if settings.across.get() > 1 && problem.roles().free.across.is_none() {
            return Err(ConvDecline::NothingAcross.into());
        }
        if matches!(
            settings.microkernel.stage_layout,
            StageLayout::Strided | StageLayout::PaddedRows
        ) {
            return Err(ConvDecline::StageNotInTiles.into());
        }
        let plane = settings.plane(hw, problem)?;
        let tiles = ConvTiles::new(problem, &plane, settings);
        let partitioning = ConvPartitioning::cube_staged(hw, problem, &tiles);
        let roles = problem.roles();
        let mut microkernel = CubeStagedMicrokernel::new(
            &settings.microkernel,
            plane,
            CubeStagedDepth::Steps,
            MatmulOperands::AS_BOUND,
        );
        microkernel.fill = CubeStagedFill::on(hw);
        let bounces = microkernel.bounces_masked_output();
        let item = problem.work_item();
        let staging = match bounces || microkernel.masks_output(item.layouts.out) {
            true => ConvStaging::Masked,
            false => ConvStaging::Staged,
        };
        let placed = CubeStagedBox {
            stage: partitioning.block().stage(&roles),
            contracting_planes: settings.planes() * plane.instruction.planes(),
            masks_output: bounces,
            storage: Some(partitioning.storage()),
            neighbours: CubeStagedNeighbours::NONE,
        };
        microkernel.pipelining = partitioning.pipelining(settings.microkernel.pipelining);
        let resolved = microkernel.resolve_in(hw, &item, item.packings(), &placed)?;
        let mut vectorization = Vectorization::new();
        Self::vectorize(&resolved.microkernel, &partitioning, &mut vectorization);
        let cube = CubeResources {
            plane_width: resolved.plane_width,
            shared_memory: resolved.shared_memory_bytes,
        };
        TileConvBlueprint::new(
            hw,
            problem,
            resolved.microkernel,
            partitioning,
            vectorization,
            staging,
            cube,
        )
    }
}

impl ConvRoutine<CubeStagedMicrokernel> for CubeStagedConvRoutine {
    const OWNER_SCOPE: ComputeScope = ComputeScope::Cube;
    const UNIFORM_CONSUME: bool = true;

    fn flatten(settings: &CubeStagedConvSettings) -> ConvFlatten {
        settings.flatten
    }

    /// Every cube staging for its planes, which read the stage.
    fn dispatch_into<O: DestinationLaunch>(
        &self,
        problem: &ConvProblem,
        binding: ConvBinding<O::Operand>,
        blueprint: TileConvBlueprint<CubeStagedMicrokernel>,
    ) {
        let walk = CubeStagedWalk {
            contracted: problem.roles().dimensions().k,
            ..blueprint.microkernel.walk()
        };
        let ConvBinding {
            launcher,
            input,
            rhs,
            out,
            ..
        } = binding;
        // SAFETY: every operand is a tile bound through the launcher, which masks the accesses a
        // box reaches past its tensor; the kernel indexes no buffer but through those tiles.
        unsafe {
            cube_staged_conv_kernel::launch_unchecked::<O>(
                launcher.client(),
                launcher.cube_count(),
                launcher.cube_dim(),
                blueprint.widths.out,
                input,
                rhs,
                O::arg(out),
                launcher.partitioning_arg(),
                walk,
                blueprint.partitioning.storage(),
                problem.kernel_elements(),
            );
        }
    }
}
