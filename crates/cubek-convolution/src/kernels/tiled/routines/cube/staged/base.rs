use super::CubeStagedConvBlueprint;
use super::CubeStagedConvSettingsLister;
use super::kernel::cube_staged_conv_kernel;
use crate::kernels::tiled::{
    ConvBias, ConvBinding, ConvDecline, ConvFlatten, ConvLaunch, ConvPartitioning, ConvPhasing,
    ConvPlacement, ConvProblem, ConvRoles, ConvRoutine, ConvStaging, ConvTiles,
    CubeStagedConvSettings,
};
use cubecl::cmma::MatrixLayout;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubek_microkernel::matmul::cube::{
    CubeStagedBox, CubeStagedDepth, CubeStagedFill, CubeStagedMatmulMicrokernel,
    CubeStagedNeighbours,
};
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernel;
use cubek_microkernel::matmul::{
    MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulOutputWrite, MatmulRead,
};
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
    type Microkernel = CubeStagedMatmulMicrokernel;
    type Settings = CubeStagedConvSettings;
    type Blueprint = CubeStagedConvBlueprint;
    type Partitioning = ConvPartitioning;

    /// The device's own: [`CubeStagedConvSettingsLister`].
    fn settings(hw: &Hardware) -> Vec<CubeStagedConvSettings> {
        CubeStagedConvSettingsLister::on(hw)
            .map(|lister| lister.list())
            .unwrap_or_default()
    }

    /// Nothing of its microkernel's: the stage fill's own reads are the partitioning's, and
    /// `prepare` adds the output's lines.
    fn vectorize(
        _microkernel: &CubeStagedMatmulMicrokernel,
        partitioning: &ConvPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        for requirement in partitioning.fill_requirements() {
            vectorization.require(requirement);
        }
    }

    /// The cube's staging, which its partitioning places, staged through shared memory as its
    /// microkernel reads it, and its planes' work.
    fn estimate(
        problem: &ConvProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let microkernel = &blueprint.microkernel;
        let item = microkernel.contracted(&problem.work_item());
        let partitioning = &blueprint.placement.partitioning;
        let stage = partitioning.block().stage(&problem.roles());
        estimate.staging = Some(CubeStaging {
            slot_count: microkernel.estimated_ring(&item, &stage).slot_count as u32,
            engine: microkernel.stage_engine(&item, &stage),
            fill: microkernel.contraction_fill(&item, &stage),
            ..partitioning.staging(&problem.elements, microkernel.pipelining())
        });
        blueprint
            .microkernel
            .count_shared(&item, partitioning.boxes(), estimate);
        blueprint
            .microkernel
            .plane()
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
        if problem.flatten == ConvFlatten::Flattened && !problem.flattenable() {
            return Err(ConvDecline::Unflattenable.into());
        }
        if problem.roles().grouping.is_depthwise() {
            return Err(ConvDecline::Depthwise.into());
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
        let (plane, reads) = settings.plane(hw, problem)?;
        Self::prepare_on(hw, problem, settings, plane, reads)
    }
}

impl CubeStagedConvRoutine {
    /// What [`prepare`](Routine::prepare) returns once `settings` picked `plane`, whose stages the
    /// fill reads into as `reads` says.
    ///
    /// # Assumptions
    ///
    /// `plane` contracts the inputs in the element `reads` leaves them in.
    pub fn prepare_on(
        hw: &Hardware,
        problem: &ConvProblem,
        settings: &CubeStagedConvSettings,
        plane: PlaneFragmentMatmulMicrokernel,
        reads: MatmulOperands<MatmulRead>,
    ) -> Result<(CubeStagedConvBlueprint, Grid), Decline> {
        let tiles = ConvTiles::new(problem, &plane, settings);
        let partitioning = ConvPartitioning::cube_staged(hw, problem, &tiles);
        let roles = problem.roles();
        // The stages in flight are the partitioning's to settle, within what the settings ask.
        let pipelined = settings
            .microkernel
            .pipelined(partitioning.pipelining(settings.microkernel.pipelining));
        let microkernel =
            CubeStagedMatmulMicrokernel::new(&pipelined, plane, CubeStagedDepth::Steps, reads)
                .with_fill(CubeStagedFill::on(hw));
        let item = microkernel.contracted(&problem.work_item());
        // A fragment that bounces its cells writes them under the mask, whatever the layout.
        let output_write = match microkernel.bounces_masked_output() {
            true => MatmulOutputWrite::Masked,
            false => microkernel.output_write(item.layouts.out),
        };
        let staging = match output_write {
            MatmulOutputWrite::Masked => ConvStaging::Masked,
            MatmulOutputWrite::Direct => ConvStaging::Staged,
        };
        let placed = CubeStagedBox {
            stage: partitioning.block().stage(&roles),
            contracting_planes: settings.planes() * plane.instruction().planes(),
            output_write,
            storage: Some(partitioning.storage()),
            neighbours: CubeStagedNeighbours::NONE,
        };
        let resolved = microkernel.resolve_in(hw, &item, item.packings(), &placed)?;
        let mut vectorization = Vectorization::new();
        Self::vectorize(&resolved.microkernel, &partitioning, &mut vectorization);
        vectorization.require(Self::output_lines(problem, &roles, &resolved.microkernel));
        let cube = CubeResources {
            plane_width: resolved.plane_width,
            shared_memory: resolved.shared_memory_bytes,
        };
        let (placement, grid) = ConvPlacement::new(
            hw,
            problem,
            &roles,
            partitioning,
            vectorization,
            staging,
            cube,
        )?;
        let blueprint = CubeStagedConvBlueprint {
            microkernel: resolved.microkernel,
            placement,
            walk: resolved.walk,
        };
        Ok((blueprint, grid))
    }
}

impl CubeStagedConvRoutine {
    /// The lines a plane writes its tile of the output in: runs of columns, where the output lies
    /// along them. One element wide where phases interleave the output's cells, and where a bias is
    /// added, which reads them back one at a time.
    fn output_lines(
        problem: &ConvProblem,
        roles: &ConvRoles,
        microkernel: &CubeStagedMatmulMicrokernel,
    ) -> VectorRequirement<MatmulOperand> {
        let in_runs = roles.phasing == ConvPhasing::Whole
            && problem.bias == ConvBias::Absent
            && roles.inner.out == roles.dimensions().n;
        let layout = match in_runs {
            true => MatrixLayout::RowMajor,
            false => MatrixLayout::Undefined,
        };
        let cost = microkernel.plane().cost();
        cost.line_requirement(MatmulOperand::Out, layout)
    }
}

impl ConvRoutine for CubeStagedConvRoutine {
    fn flatten(settings: &CubeStagedConvSettings) -> ConvFlatten {
        settings.flatten
    }

    fn placement(blueprint: &CubeStagedConvBlueprint) -> &ConvPlacement {
        &blueprint.placement
    }

    fn converts_inputs(blueprint: &CubeStagedConvBlueprint) -> bool {
        blueprint.microkernel.reads() != MatmulOperands::AS_BOUND
    }

    /// Every cube staging for its planes, which read the stage.
    fn dispatch(launch: ConvLaunch<CubeStagedConvBlueprint>) {
        let (binding, blueprint) = launch.into_parts();
        let walk = blueprint.walk;
        let placement = &blueprint.placement;
        let ConvBinding {
            launcher,
            input,
            rhs,
            out,
            bias,
        } = binding;
        // SAFETY: every operand is a tile bound through the launcher, which masks the accesses a
        // box reaches past its tensor; the kernel indexes no buffer but through those tiles.
        unsafe {
            cube_staged_conv_kernel::launch_unchecked(
                launcher.client(),
                launcher.cube_count(),
                launcher.cube_dim(),
                input,
                rhs,
                out,
                bias.into(),
                launcher.partitioning_arg(),
                walk,
                placement.partitioning.storage(),
                placement.bias.clone(),
                placement.elements,
            );
        }
    }
}
