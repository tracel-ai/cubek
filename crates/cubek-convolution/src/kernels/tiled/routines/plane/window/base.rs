use super::block::{BlockDepth, BlockForm};
use super::blueprint::PlaneWindowConvBlueprint;
use super::deal::{AcrossCounts, PlaneDeal};
use super::kernel::plane_window_conv_kernel;
use super::settings::{PlaneWindowConvSettings, UnitBlock};
use crate::kernels::tiled::{
    ConvBias, ConvBinding, ConvDecline, ConvLaunch, ConvPartitioning, ConvPhasing, ConvPlacement,
    ConvProblem, ConvRoutine, ConvStaging,
};
use core::num::NonZeroUsize;
use cubecl::prelude::SequenceArg;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::ops::matmul::LhsVectorDimension;
use cubecl::tile::stage::Pipelining;
use cubek_matmul::kernels::{UnitRegistersMatmulRoutine, UnitRegistersMatmulRoutineSettings};
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::plane::PlaneWindowMatmulMicrokernel;
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulDim, MatmulOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// Units each owning a block of the output in registers, reading the gathered input and the rhs
/// straight from global memory through every contracted cell. It asks nothing of the hardware: no
/// shared stage, no plane instruction, so it serves a device with neither.
///
/// An operand whose buffer does not run along the dimension a register block reads it in is read
/// one element at a time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneWindowConvRoutine;

impl PlaneWindowConvRoutine {
    /// Where the memory leaf reads the input, `width` elements to a vector, in a block of the
    /// output.
    ///
    /// # Errors
    ///
    /// The leaf's refusal, where it cannot serve the vectors as they are.
    pub fn check_lhs_vector_dimension(
        problem: &ConvProblem,
        width: usize,
    ) -> Result<LhsVectorDimension, Decline> {
        let roles = problem.roles();
        let space = problem.space();
        LhsVectorDimension::of(
            &space.subspace(&roles.lhs),
            &space.subspace(&roles.rhs),
            &space.subspace(&roles.free.in_order().collect::<Vec<_>>()),
            width,
        )
    }

    /// The register block `settings` ask for, sized to `problem`'s form and the device's
    /// registers, and the microkernel `hw` runs it with.
    ///
    /// # Errors
    ///
    /// Why the device runs no microkernel at that block.
    pub fn register_block(
        hw: &Hardware,
        problem: &ConvProblem,
        settings: &PlaneWindowConvSettings,
    ) -> Result<
        (
            UnitRegistersMatmulRoutineSettings,
            UnitRegistersMatmulMicrokernel,
        ),
        Decline,
    > {
        let form = BlockForm::of(&problem.roles());
        let (rows, columns) = form.size(settings.block, hw, problem.sum);
        let along = |count: usize| NonZeroUsize::new(count).unwrap_or(NonZeroUsize::MIN);
        let block = UnitRegistersMatmulRoutineSettings {
            microkernel: UnitRegistersMatmulMicrokernelSettings {
                rows: along(rows),
                columns: along(columns),
                depth: along(BlockDepth::of(hw).size(hw, problem)),
            },
            planes: settings.planes,
            blocks_per_plane: settings.blocks_per_plane,
            cube_order: settings.cube_order,
        };
        let microkernel =
            UnitRegistersMatmulMicrokernel::best(hw, &problem.work_item(), &block.microkernel)?;
        Ok((block, microkernel))
    }

    /// What the block's accesses require of every operand's width, by the dimension the operand
    /// runs along: down the contraction a vector of the block's depth, down the rows or the columns
    /// a vector of them, along neither one element at a time. A rhs running down the contraction is
    /// vectorized together with the input, one along the columns together with the output where
    /// that runs along them too.
    pub fn vectorization(
        problem: &ConvProblem,
        microkernel: &UnitRegistersMatmulMicrokernel,
        partitioning: &ConvPartitioning,
    ) -> Vectorization<MatmulOperand> {
        let mut vectorization = Vectorization::new();
        Self::vectorize(microkernel, partitioning, &mut vectorization);
        let roles = problem.roles();
        let dimensions = roles.dimensions();
        let runs_along = |dimension| dimensions.dim(dimension);
        let lhs_access = (runs_along(roles.inner.lhs) == Some(MatmulDim::K)).then(|| {
            VectorRequirement::Access {
                operand: MatmulOperand::Lhs,
                elements: problem.extent(dimensions.k),
            }
        });
        // A phased input gradient is stored through a shifted gathered map, whose vector lines the
        // launch cannot prove in bounds, so it is written one element at a time.
        let out_beside_rhs = roles.phasing == ConvPhasing::Whole
            && [roles.inner.rhs, roles.inner.out]
                .into_iter()
                .all(|dimension| runs_along(dimension) == Some(MatmulDim::N));
        let out_requirements = match out_beside_rhs {
            true => vec![
                VectorRequirement::Access {
                    operand: MatmulOperand::Out,
                    elements: microkernel.block().columns.get(),
                },
                VectorRequirement::Together {
                    operand: MatmulOperand::Rhs,
                    with: MatmulOperand::Out,
                },
            ],
            false => vec![VectorRequirement::Elementwise {
                operand: MatmulOperand::Out,
            }],
        };
        let rhs_with_lhs = (runs_along(roles.inner.rhs) == Some(MatmulDim::K)).then_some(
            VectorRequirement::Together {
                operand: MatmulOperand::Rhs,
                with: MatmulOperand::Lhs,
            },
        );
        // A depthwise input runs along the columns: the leaf reads one vector of it as a cell.
        let lhs_with_out = (runs_along(roles.inner.lhs) == Some(MatmulDim::N)).then_some(
            VectorRequirement::Together {
                operand: MatmulOperand::Lhs,
                with: MatmulOperand::Out,
            },
        );
        for requirement in lhs_access
            .into_iter()
            .chain(out_requirements)
            .chain(rhs_with_lhs)
            .chain(lhs_with_out)
        {
            vectorization.require(requirement);
        }
        vectorization
    }

    /// `partitioning` over `problem` placed with the widths `vectorization` admits, and the grid
    /// spawning it, each cube holding `cube`. The input is read one value a line where the memory
    /// leaf refuses the width the binding would serve.
    ///
    /// # Errors
    ///
    /// As [`ConvPlacement::new`].
    pub fn place(
        hw: &Hardware,
        problem: &ConvProblem,
        partitioning: &ConvPartitioning,
        vectorization: Vectorization<MatmulOperand>,
        cube: CubeResources,
    ) -> Result<(ConvPlacement, Grid), Decline> {
        let roles = problem.roles();
        let placed = |vectorization| {
            ConvPlacement::new(
                hw,
                problem,
                &roles,
                partitioning.clone(),
                vectorization,
                ConvStaging::Direct,
                cube,
            )
        };
        let (placement, grid) = placed(vectorization.clone())?;
        if Self::check_lhs_vector_dimension(problem, placement.widths.lhs).is_ok() {
            return Ok((placement, grid));
        }
        // The leaf serves a one-wide input in every block, so the setting never declines here.
        let mut narrowed = vectorization;
        narrowed.require(VectorRequirement::Elementwise {
            operand: MatmulOperand::Lhs,
        });
        placed(narrowed)
    }
}

impl PlaneWindowConvRoutine {
    /// How a cube laid out as `planes` takes the tiles of `microkernel`'s blocks, `blocks` along
    /// the columns to a plane, as `hw` runs them.
    fn plane_deal(
        hw: &Hardware,
        problem: &ConvProblem,
        microkernel: &UnitRegistersMatmulMicrokernel,
        blocks: usize,
        planes: MatmulPlaneLayout,
    ) -> PlaneDeal {
        let roles = problem.roles();
        let dimensions = roles.dimensions();
        let tiles = AcrossCounts {
            // The resolved rows, which a work item holding its rows whole sets apart from the
            // settings'.
            row_count: problem
                .extent(dimensions.m)
                .div_ceil(microkernel.block().rows.get()),
            across_count: problem.across_extent(),
        };
        let columns = microkernel.block().columns.get() * blocks;
        let launch_tiles =
            tiles.count() * problem.extent(dimensions.n).div_ceil(columns) * problem.outer_extent();
        PlaneDeal::of(hw.unit_dispatch(), tiles, launch_tiles, planes)
    }
}

impl Routine for PlaneWindowConvRoutine {
    type Problem = ConvProblem;
    type Microkernel = UnitRegistersMatmulMicrokernel;
    type Settings = PlaneWindowConvSettings;
    type Blueprint = PlaneWindowConvBlueprint;
    type Partitioning = ConvPartitioning;

    /// The largest block of the problem's form, then one cell, on the planes, blocks per plane and
    /// cube order the matmul states for a CPU runtime
    /// ([`UnitRegistersMatmulRoutineSettings::cpu_col_rhs`]), which this floor takes on every
    /// device.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let base = UnitRegistersMatmulRoutineSettings::cpu_col_rhs(hw);
        [UnitBlock::Largest, UnitBlock::OneCell]
            .map(|block| Self::Settings {
                block,
                planes: base.planes,
                blocks_per_plane: base.blocks_per_plane,
                cube_order: base.cube_order,
            })
            .to_vec()
    }

    /// The runs the input and the rhs are read in along their contiguous axes: the rest of a
    /// block's accesses depend on the problem, which [`Self::vectorization`] states.
    fn vectorize(
        _: &UnitRegistersMatmulMicrokernel,
        partitioning: &ConvPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        for requirement in partitioning.fill_requirements() {
            vectorization.require(requirement);
        }
    }

    /// What one unit's box moves and computes: its rows of the input and its columns of the rhs
    /// over every contracted cell, read from global memory, and its block written once.
    fn estimate(
        problem: &ConvProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        estimate.staging = Some(
            blueprint
                .placement
                .partitioning
                .staging(&problem.elements, Pipelining::SINGLE),
        );
        blueprint
            .microkernel
            .estimate(&problem.work_item(), &(), grid.planes(), estimate);
    }

    /// The register block `settings` size, a plane of the launch for every box of the output laid
    /// over the rows and the across dimension, its units taking blocks along the columns in turns.
    /// The plane is as wide as the device dispatches, since units cooperate on nothing.
    fn prepare(
        hw: &Hardware,
        problem: &ConvProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let roles = problem.roles();
        if roles.grouping.is_depthwise() && problem.bias == ConvBias::PerChannel {
            return Err(ConvDecline::Depthwise.into());
        }
        let (block, microkernel) = Self::register_block(hw, problem, settings)?;
        let dimensions = roles.dimensions();
        let planes = settings.planes;
        let plane_width = UnitRegistersMatmulRoutine::plane_width(hw, planes.count());
        let blocks = block.fitted_blocks_per_plane(problem.extent(dimensions.n), plane_width);
        let order = Self::plane_deal(hw, problem, &microkernel, blocks, planes).order(
            &roles,
            planes.along_n.get(),
            settings.cube_order,
        );
        let partitioning = ConvPartitioning::unit_registers(problem, &microkernel, blocks, order);
        let vectorization = Self::vectorization(problem, &microkernel, &partitioning);
        let cube = CubeResources {
            plane_width,
            shared_memory: 0,
        };
        let (placement, grid) = Self::place(hw, problem, &partitioning, vectorization, cube)?;
        let blueprint = PlaneWindowConvBlueprint {
            microkernel,
            placement,
            bounded: roles.plane_dimensions().collect(),
        };
        Ok((blueprint, grid))
    }
}

impl ConvRoutine for PlaneWindowConvRoutine {
    fn placement(blueprint: &PlaneWindowConvBlueprint) -> &ConvPlacement {
        &blueprint.placement
    }

    /// Every plane of the launch, its units each on a block of the output.
    fn dispatch(launch: ConvLaunch<PlaneWindowConvBlueprint>) {
        let (binding, blueprint) = launch.into_parts();
        let ConvBinding {
            launcher,
            input,
            rhs,
            out,
            bias,
        } = binding;
        let placement = &blueprint.placement;
        let space = placement.partitioning.space();
        let mut extents = SequenceArg::new();
        for &dimension in &blueprint.bounded {
            extents.push(space.extent(dimension));
        }
        // SAFETY: every operand is a tile bound through the launcher, which masks the accesses a
        // box reaches past its tensor; the kernel indexes no buffer but through those tiles and
        // holds no shared memory.
        unsafe {
            plane_window_conv_kernel::launch_unchecked(
                launcher.client(),
                launcher.cube_count(),
                launcher.cube_dim(),
                input,
                rhs,
                out,
                bias.into(),
                launcher.partitioning_arg(),
                PlaneWindowMatmulMicrokernel::from_block(
                    blueprint.microkernel.software_matmul().split_edge(),
                ),
                blueprint.bounded.clone(),
                placement.bias.clone(),
                extents,
                placement.elements,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::ConvolutionOperation;
    use crate::eval::benchmarks::{Conv2dElement, Conv2dProblem, problems};
    use crate::kernels::tiled::routines::test_support::{cpu, dense, nvidia};
    use crate::kernels::tiled::{B, CO, ConvDimension, ConvProblem};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::space::PlaneOrder;
    use cubek_std::Hardware;
    use cubek_std::devices;
    use cubek_std::routine::Routine;

    const THREAD_COUNT: u32 = 12;
    const CORE_COUNT: u32 = 12;
    const SMT_THREAD_COUNT: u32 = 32;
    const SMT_CORE_COUNT: u32 = 16;
    const ODD_CHANNEL_COUNT: usize = 10;

    /// One image of `f32` through `operation`, over the map and channels the tests share.
    fn on(operation: ConvolutionOperation) -> ConvProblem {
        ConvProblem::from(&Conv2dProblem {
            operation,
            input_shape: [1, 64, 58, 58],
            element: Conv2dElement::F32,
            ..dense()
        })
    }

    /// A `f32` layer of one image over a 9 wide map: `channels_in` channels to 16 under a 3 wide
    /// filter.
    fn layer(operation: ConvolutionOperation, channels_in: usize) -> ConvProblem {
        ConvProblem::from(&Conv2dProblem {
            operation,
            input_shape: [1, channels_in, 9, 9],
            weight_shape: [16, channels_in, 3, 3],
            element: Conv2dElement::F32,
            ..dense()
        })
    }

    /// The `f32` forward of 64 channels over a 9 wide map, each channel under a filter of its own.
    fn depthwise(bias: ConvBias) -> ConvProblem {
        ConvProblem {
            group_count: 64,
            in_channel_count: 1,
            out_channel_count: 1,
            bias,
            ..layer(ConvolutionOperation::Forward, 64)
        }
    }

    /// Every operation prepares at each block setting, at the block its form gives that setting.
    #[test]
    fn every_operation_prepares_at_each_block_setting_on_a_cpu_runtime() {
        let hw = cpu(THREAD_COUNT, CORE_COUNT);
        assert!(!PlaneWindowConvRoutine::settings(&hw).is_empty());
        for operation in [
            ConvolutionOperation::Forward,
            ConvolutionOperation::BackwardData,
            ConvolutionOperation::BackwardWeight,
        ] {
            let problem = on(operation);
            let form = BlockForm::of(&problem.roles());
            for settings in PlaneWindowConvRoutine::settings(&hw) {
                let (blueprint, _) = PlaneWindowConvRoutine::prepare(&hw, &problem, &settings)
                    .unwrap_or_else(|refusal| panic!("{operation:?} at {settings}: {refusal:?}"));
                let block = (
                    blueprint.microkernel.block().rows.get(),
                    blueprint.microkernel.block().columns.get(),
                );
                let expected = form.size(settings.block, &hw, problem.sum);
                assert_eq!(block, expected, "{operation:?} at {settings}");
            }
        }
    }

    #[test]
    fn a_depthwise_forward_prepares_at_each_block_setting_on_a_cpu_runtime() {
        let hw = cpu(THREAD_COUNT, CORE_COUNT);
        let problem = depthwise(ConvBias::Absent);
        for settings in PlaneWindowConvRoutine::settings(&hw) {
            let prepared = PlaneWindowConvRoutine::prepare(&hw, &problem, &settings);
            assert!(prepared.is_ok(), "{settings}: {:?}", prepared.err());
        }
    }

    /// A bias has no output channel of a depthwise forward to read along.
    #[test]
    fn a_depthwise_forward_with_a_bias_is_declined() {
        let problem = depthwise(ConvBias::PerChannel);
        let hw = cpu(THREAD_COUNT, CORE_COUNT);
        let refusal = PlaneWindowConvRoutine::prepare_first_served(&hw, &problem).err();
        assert_eq!(refusal, Some(ConvDecline::Depthwise.into()));
    }

    /// The block's depth is one vector register of the sums: four `f32` on 128-bit registers, eight
    /// on 256, sixteen on 512, and half as many `f64`.
    #[test]
    fn the_block_depth_is_one_register_of_the_sums() {
        let f32_sums = on(ConvolutionOperation::Forward);
        let f64_sums = ConvProblem {
            sum: ElemType::Float(FloatKind::F64),
            ..f32_sums.clone()
        };
        for (load_width, f32_depth) in [(128, 4), (256, 8), (512, 16)] {
            let mut hw = cpu(THREAD_COUNT, CORE_COUNT);
            devices::topology(&mut hw).load_width = load_width;
            assert_eq!(BlockDepth::of(&hw), BlockDepth::OneRegister);
            let depth = |problem: &ConvProblem| BlockDepth::of(&hw).size(&hw, problem);
            assert_eq!(depth(&f32_sums), f32_depth);
            assert_eq!(depth(&f64_sums), f32_depth / 2);
        }
    }

    /// A dot block holds fewer cells than an outer one.
    #[test]
    fn a_dot_block_holds_fewer_cells_than_an_outer_one() {
        let f32 = Conv2dElement::F32.elem_type();
        let hw = cpu(THREAD_COUNT, CORE_COUNT);
        assert_eq!(BlockForm::Dot.largest_block(&hw, f32), (4, 2));
        assert_eq!(BlockForm::Outer.largest_block(&hw, f32), (4, 8));
    }

    /// `f64` sums cost two registers each, so an outer block holds half the columns.
    #[test]
    fn an_f64_sum_costs_two_registers() {
        let f64 = ElemType::Float(FloatKind::F64);
        let hw = cpu(THREAD_COUNT, CORE_COUNT);
        assert_eq!(BlockForm::Dot.largest_block(&hw, f64), (4, 2));
        assert_eq!(BlockForm::Outer.largest_block(&hw, f64), (4, 4));
    }

    /// More registers hold more columns.
    #[test]
    fn more_registers_hold_more_columns() {
        let f32 = Conv2dElement::F32.elem_type();
        let mut hw = cpu(THREAD_COUNT, CORE_COUNT);
        devices::topology(&mut hw).vector_register_count = Some(32);
        assert_eq!(BlockForm::Dot.largest_block(&hw, f32), (4, 4));
        assert_eq!(BlockForm::Outer.largest_block(&hw, f32), (4, 16));
    }

    /// A forward reads its rhs along the channels as wide as its input, and writes its output a value
    /// at a time.
    #[test]
    fn a_forward_reads_its_rhs_as_wide_as_its_input() {
        let hw = cpu(THREAD_COUNT, CORE_COUNT);
        let blueprint = first_served(&hw, &on(ConvolutionOperation::Forward));
        assert!(blueprint.placement.widths.lhs > 1);
        assert_eq!(
            blueprint.placement.widths.rhs,
            blueprint.placement.widths.lhs
        );
        assert_eq!(blueprint.placement.widths.out, 1);
    }

    /// An input vector not dividing the rows is narrowed to one that does, never declined.
    #[test]
    fn an_input_vector_not_dividing_the_rows_is_narrowed_not_declined() {
        let hw = cpu(THREAD_COUNT, CORE_COUNT);
        let problem = layer(ConvolutionOperation::BackwardWeight, ODD_CHANNEL_COUNT);
        for settings in PlaneWindowConvRoutine::settings(&hw) {
            let (blueprint, _) = PlaneWindowConvRoutine::prepare(&hw, &problem, &settings)
                .expect("the setting prepares");
            assert!(
                PlaneWindowConvRoutine::check_lhs_vector_dimension(
                    &problem,
                    blueprint.placement.widths.lhs
                )
                .is_ok()
            );
        }
    }

    /// The catalog problem named `name`, and the layer it states.
    fn catalog_entry_named(name: &str) -> (ConvProblem, Conv2dProblem) {
        problems()
            .into_iter()
            .find_map(|entry| {
                (entry.id == name).then(|| (ConvProblem::from(&entry.value), entry.value))
            })
            .expect("the catalog lists the problem")
    }

    /// Units sweeping every cube take a core each, and the tiles go to them in turns.
    #[test]
    fn units_sweeping_every_cube_take_a_core_each() {
        let (problem, _) = catalog_entry_named("cpu_3x3_c64_56");
        for cores in [32, 16] {
            let hw = cpu(cores, cores);
            let units = units_of(&first_served(&hw, &problem), &problem);
            assert_eq!(units, cores as usize);
        }
    }

    /// A core's second hardware thread adds no unit.
    #[test]
    fn units_number_the_physical_cores_not_the_threads() {
        let (problem, _) = catalog_entry_named("cpu_3x3_c64_56");
        let hw = cpu(SMT_THREAD_COUNT, SMT_CORE_COUNT);
        assert_eq!(units_of(&first_served(&hw, &problem), &problem), 16);
    }

    /// No unit is launched idle: fewer tiles than cores take a unit each.
    #[test]
    fn fewer_tiles_than_cores_take_a_unit_each() {
        let (problem, _) = catalog_entry_named("cpu_narrow_c64_7");
        assert_eq!(
            units_of(
                &first_served(&cpu(SMT_THREAD_COUNT, SMT_CORE_COUNT), &problem),
                &problem
            ),
            14
        );
    }

    /// A GPU spreads its cubes rather than sweeping them, so it keeps the split covering the tiles in
    /// the fewest cubes.
    #[test]
    fn a_gpu_keeps_the_fewest_cubes() {
        let hw = nvidia();
        let (problem, _) = catalog_entry_named("cpu_3x3_c64_56");
        assert_eq!(
            planes_of(&first_served(&hw, &problem), &problem),
            AcrossCounts {
                row_count: 14,
                across_count: 2
            }
        );
    }

    fn first_served(hw: &Hardware, problem: &ConvProblem) -> PlaneWindowConvBlueprint {
        PlaneWindowConvRoutine::prepare_first_served(hw, problem)
            .expect("a setting serves the problem")
            .0
    }

    /// The order of the planes of a cube of the prepared launch.
    fn plane_order_of(blueprint: &PlaneWindowConvBlueprint) -> PlaneOrder {
        (blueprint
            .placement
            .partitioning
            .tile_partitioning()
            .levels()
            .iter())
        .find_map(|level| level.plane_order())
        .expect("the plane window routine launches planes")
        .clone()
    }

    /// The planes a cube of the prepared launch lays along the rows and the across dimension.
    fn planes_of(blueprint: &PlaneWindowConvBlueprint, problem: &ConvProblem) -> AcrossCounts {
        let roles = problem.roles();
        let order = plane_order_of(blueprint);
        AcrossCounts {
            row_count: order.block_along(roles.dimensions().m),
            across_count: (roles.free.across).map_or(1, |across| order.block_along(across)),
        }
    }

    /// The units a cube of the prepared launch holds, which take the launch's tiles in turns: one-unit
    /// planes, each holding one tile of a box of one.
    fn units_of(blueprint: &PlaneWindowConvBlueprint, problem: &ConvProblem) -> usize {
        let order = plane_order_of(blueprint);
        for dimension in problem.roles().plane_dimensions() {
            assert_eq!(order.block_along(dimension), 1, "{dimension:?}");
        }
        order.planes_per_cube()
    }

    /// A device whose plane width is a range lists no cube staged setting, and the plane window
    /// routine still serves it.
    #[test]
    fn the_plane_window_routine_serves_a_ranged_plane_width() {
        let mut hw = nvidia();
        let device = devices::topology(&mut hw);
        (device.plane_size_min, device.plane_size_max) = (32, 64);
        assert!(
            PlaneWindowConvRoutine::prepare_first_served(&hw, &ConvProblem::from(&dense())).is_ok()
        );
    }

    /// An element the device has no matrix instruction for is served by the plane window routine.
    #[test]
    fn the_plane_window_routine_serves_an_f32_problem_without_f32_instructions() {
        let problem = Conv2dProblem {
            element: Conv2dElement::F32,
            ..dense()
        };
        assert!(
            PlaneWindowConvRoutine::prepare_first_served(&nvidia(), &ConvProblem::from(&problem))
                .is_ok()
        );
    }

    /// A depthwise forward needs no matrix instruction either.
    #[test]
    fn the_plane_window_routine_serves_a_depthwise_forward_without_f32_instructions() {
        let problem = depthwise(ConvBias::Absent);
        assert!(PlaneWindowConvRoutine::prepare_first_served(&nvidia(), &problem).is_ok());
    }

    /// The planes are bounded on the rows, the columns, the dimension across and the outer ones, in
    /// that order.
    #[test]
    fn a_plane_window_blueprint_bounds_its_plane_dimensions() {
        let problem = on(ConvolutionOperation::Forward);
        let (blueprint, _) =
            PlaneWindowConvRoutine::prepare_first_served(&nvidia(), &problem).expect("it serves");
        let spatial = |dim| ConvDimension::Out(dim).as_dimension();
        assert_eq!(blueprint.bounded, [spatial(1), CO, spatial(0), B]);
    }
}
