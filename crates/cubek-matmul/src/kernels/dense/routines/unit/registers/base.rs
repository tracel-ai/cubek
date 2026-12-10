use super::kernel::unit_registers_matmul_kernel;
use crate::kernels::{
    CUBE_STRIPS, MATMUL_GROUPED_ROWS_UNREAD, MatmulBinding, MatmulBlueprint, MatmulOutput,
    MatmulPartitioning, MatmulRoutine, MatmulRoutineProblem, MatmulTensors, MatmulView,
    cube_order_name,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, DestinationLaunch, VectorRequirement, Vectorization};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{BaseRegion, Launcher, Space, TileTensorLaunch, VectorRegion};
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::unit::{UnitRegistersMicrokernel, UnitRegistersMicrokernelSettings};
use cubek_microkernel::matmul::{
    MatmulDimensions, MatmulOperand, MatmulOperands, MatmulStagingCount,
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};
use cubek_std::selector::divisor_at_most;

/// `out = lhs · rhs` with every unit owning a block of the output. The floor of both tables: it
/// asks nothing of the hardware, so it runs everywhere.
///
/// A plane's units own neighbouring blocks along `n`, taken in turns, so they read neighbouring
/// columns of the rhs at once; the launch's planes cover the output, one batch each, and the
/// launch groups them in cubes, each cube's planes side by side over a block of the output. How
/// many units a plane has is the launch's, read by the kernel: the blueprint states only how many
/// blocks a plane's units share.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnitRegistersMatmulRoutine;

impl UnitRegistersMatmulRoutine {
    /// Blocks along `n` a plane's units take in turns under `partitioning`, as its units level
    /// states them.
    fn blocks_per_plane(partitioning: &MatmulPartitioning) -> usize {
        partitioning
            .distributed(N)
            .expect("the unit routine distributes its blocks to a plane's units")
    }

    /// The width [`prepare`](Routine::prepare) launches a plane at, beside `planes`
    /// others in a cube.
    pub fn plane_width(hw: &Hardware, planes: usize) -> u32 {
        (hw.properties.hardware.max_units_per_cube / planes as u32)
            .min(hw.dispatch_plane_size())
            .max(1)
    }

    /// The vector region of `problem`, over `space`, on `hw` read as `microkernel` reads it: each
    /// input a register at once, or the widest read below it that its buffer admits and that
    /// divides the problem, along the dimension it is bound innermost along. The output is written
    /// as its rhs is lined, or a value at a time.
    fn vector_region(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        space: &Space,
        microkernel: &UnitRegistersMicrokernel,
    ) -> VectorRegion {
        let orders = microkernel.orders();
        let mut vectorization = Vectorization::new();
        problem.require_reads(orders, &mut vectorization);
        vectorization.require(microkernel.lined());
        for operand in MatmulOperand::ALL {
            vectorization.require(VectorRequirement::masked(
                operand,
                space,
                MatmulDimensions::MNK.of(orders.innermost(operand)),
            ));
        }
        VectorRegion::new(MatmulOperand::INPUTS.map(|input| {
            let read = vectorization.width(input, |operand| {
                hw.register_values(problem.elements.get(operand))
            });
            Space::new(&[(MatmulDimensions::MNK.of(orders.innermost(input)), read)])
        }))
    }

    /// `microkernel` placed by `partitioning`, its widths settled. A register block reads its
    /// operands from global memory and drains cell by cell, so the walk holds no shared memory.
    ///
    /// # Errors
    ///
    /// As [`MatmulBlueprint::new`].
    pub fn blueprint(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        microkernel: UnitRegistersMicrokernel,
        partitioning: MatmulPartitioning,
    ) -> Result<UnitRegistersMatmulRoutineBlueprint, Decline> {
        let mut vectorization = Vectorization::new();
        UnitRegistersMatmulRoutine::vectorize(&microkernel, &partitioning, &mut vectorization);
        MatmulBlueprint::new(hw, problem, microkernel, partitioning, vectorization, ())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRegistersMatmulRoutineSettings {
    pub microkernel: UnitRegistersMicrokernelSettings,
    /// How the planes one cube groups are laid out over the output.
    pub planes: MatmulPlaneLayout,
    /// Blocks along `n` one plane's units take in turns, however many units the plane has.
    pub blocks_per_plane: NonZeroUsize,
    /// The order the cubes take their blocks of planes in.
    pub cube_order: CubeOrder,
}

impl UnitRegistersMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: UnitRegistersMicrokernelSettings::DEFAULT,
        planes: MatmulPlaneLayout::new(4, 1),
        blocks_per_plane: NonZeroUsize::new(32).unwrap(),
        cube_order: CubeOrder::RowMajor,
    };

    /// These settings, each unit's block one `region`.
    fn counting(&self, region: &BaseRegion) -> Self {
        let along = |dimension| {
            NonZeroUsize::new(region.along(dimension)).expect("a region should reach a value")
        };
        Self {
            microkernel: UnitRegistersMicrokernelSettings {
                rows: along(M),
                columns: along(N),
                depth: along(K),
            },
            ..*self
        }
    }

    /// Blocks along `n` per plane. A one-unit plane (CPU runtime) takes the largest divisor of
    /// `n / columns` up to the setting, so no plane's row overhangs `n` and masks its accesses.
    /// Wider planes keep the setting, since fewer blocks would idle their units, as does an `n`
    /// that `columns` does not divide.
    pub fn fitted_blocks_per_plane(&self, n: usize, plane_width: u32) -> usize {
        let columns = self.microkernel.columns.get();
        let setting = self.blocks_per_plane.get();
        match plane_width == 1 && n.is_multiple_of(columns) {
            true => divisor_at_most(n / columns, setting),
            false => setting,
        }
    }

    /// Settings for a CPU runtime, where a plane is one unit on one core. Tuned for a col rhs.
    ///
    /// - Planes: one per core, all along `m`. [`DEFAULT`](Self::DEFAULT) uses 4.
    /// - Block: `3x2`, depth 8. A col rhs is read in `depth`-wide lines along `K` and each cell
    ///   holds one line of partials, so a cell costs `depth` registers. 8 divides the `K` of
    ///   common 1x1 convolutions (24, 56); 16 does not.
    /// - Cubes: strips of 4 along `m`, so the lhs rows of a strip stay in cache across `n`.
    pub fn cpu_col_rhs(hw: &Hardware) -> Self {
        Self {
            microkernel: UnitRegistersMicrokernelSettings {
                rows: NonZeroUsize::new(3).unwrap(),
                columns: NonZeroUsize::new(2).unwrap(),
                depth: NonZeroUsize::new(8).unwrap(),
            },
            planes: MatmulPlaneLayout::new(hw.full_cube_planes(), 1),
            blocks_per_plane: Self::DEFAULT.blocks_per_plane,
            cube_order: CUBE_STRIPS[0],
        }
    }
}

impl core::fmt::Display for UnitRegistersMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "unit-registers-matmul {} {} blocks_per_plane={}{}",
            self.microkernel,
            self.planes,
            self.blocks_per_plane,
            cube_order_name(self.cube_order)
        )
    }
}

pub type UnitRegistersMatmulRoutineBlueprint = MatmulBlueprint<UnitRegistersMicrokernel>;

impl Routine for UnitRegistersMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = UnitRegistersMicrokernel;
    type Settings = UnitRegistersMatmulRoutineSettings;
    type Blueprint = UnitRegistersMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Its microkernel's blocks, each at the routine's default, then a star off the default over
    /// its own knobs: each plane layout, a column of as many planes as a full cube holds
    /// ([`Hardware::full_cube_planes`]) among them, each count of blocks a plane shares, the
    /// strips.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let lead = UnitRegistersMatmulRoutineSettings::DEFAULT;
        let blocks = UnitRegistersMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self::Settings {
                microkernel,
                ..lead
            });
        let planes = [(2, 1), (8, 1), (2, 2), (hw.full_cube_planes(), 1)].map(|(rows, columns)| {
            Self::Settings {
                planes: MatmulPlaneLayout::new(rows, columns),
                ..lead
            }
        });
        let shares = [16, 64].map(|blocks| Self::Settings {
            blocks_per_plane: NonZeroUsize::new(blocks).unwrap(),
            ..lead
        });
        let cube_orders = CUBE_STRIPS.map(|cube_order| Self::Settings { cube_order, ..lead });
        blocks
            .chain(planes)
            .chain(shares)
            .chain(cube_orders)
            .collect()
    }

    /// Nothing of its own: it walks the launch's planes and their units, and its microkernel makes
    /// every access.
    fn vectorize(
        microkernel: &UnitRegistersMicrokernel,
        _: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Its units' steps: each unit reads its own block's rows of the lhs along the whole of `K`,
    /// and, beside the other units of its plane along `n`, its columns of the rhs, straight from
    /// global memory — every unit along `n` reading the same rows and every one along `m` the same
    /// columns — and writes its block the same way. Then its microkernel, for the work.
    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &UnitRegistersMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let (item, partitioning) = (
            MatmulView::new(problem, UnitRegistersMatmulRoutine::ROWS_KIND)
                .expect(MatmulView::PREPARED)
                .work_item(),
            &blueprint.partitioning,
        );
        let (cube, block) = (partitioning.cube_space().space, partitioning.leaf());
        let plane_row = block.extent(N) * Self::blocks_per_plane(partitioning);
        let staging = MatmulStagingCount {
            depth: block.extent(K),
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            runs: MatmulOperands {
                lhs: cube.extent(K),
                rhs: plane_row,
                out: plane_row,
            },
            readers: MatmulOperands {
                lhs: (cube.extent(N) / block.extent(N)) as u64,
                rhs: (cube.extent(M) / block.extent(M)) as u64,
                out: 1,
            },
            drain_atomics: 0,
        };
        staging.count(&item, &cube, estimate);
        blueprint
            .microkernel
            .estimate(&item, &(), grid.planes(), estimate);
    }

    /// The units of a plane cooperate on nothing, so the plane is launched as wide as the device
    /// dispatches one and no wider than the cube's unit budget leaves for each: any width is
    /// correct, since they take their blocks in turns, and this one is always spawnable. The
    /// width sizes the grid, never the blueprint.
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.check_plain()?;
        if problem.grouped_rows().is_some() {
            return Err(MATMUL_GROUPED_ROWS_UNREAD);
        }
        let view = MatmulView::new(problem, UnitRegistersMatmulRoutine::ROWS_KIND)?;
        let item = view.work_item();
        let microkernel = UnitRegistersMicrokernel::best(hw, &item, &settings.microkernel)?;
        let settings = settings.counting(&BaseRegion::new(
            &Self::vector_region(hw, problem, &view.space(), &microkernel),
            microkernel.region(),
        ));
        let microkernel = UnitRegistersMicrokernel::best(hw, &item, &settings.microkernel)?;
        let planes = settings.planes;
        let plane_width = Self::plane_width(hw, planes.count());
        let blocks_per_plane = settings.fitted_blocks_per_plane(problem.n, plane_width);
        let partitioning = view.plane_partitioning(
            microkernel.tiling().units_distributed(N, blocks_per_plane),
            &[M, N],
            PlaneOrder::new(&planes.counts(), settings.cube_order),
        );
        let cube = CubeResources {
            plane_width,
            shared_memory: 0,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let blueprint = Self::blueprint(hw, problem, microkernel, partitioning)?;
        Ok((blueprint, grid))
    }
}

impl MatmulRoutine<UnitRegistersMicrokernel> for UnitRegistersMatmulRoutine {
    /// A unit owns a block of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = ();

    fn bind_extras<Out: MatmulOutput>(
        &self,
        _: &MatmulTensors<Out>,
        _: &Launcher,
        _: &UnitRegistersMatmulRoutineBlueprint,
    ) -> Result<(), Decline> {
        Ok(())
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        &self,
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        _: (),
        blueprint: UnitRegistersMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        let [sum, _, _, out] = tensors.work_item().kernel_elements();
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles; it holds no shared memory.
        unsafe {
            unit_registers_matmul_kernel::launch_unchecked::<O>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.widths.out,
                binding.lhs,
                binding.rhs,
                O::arg(binding.out),
                binding.launcher.partitioning_arg(),
                blueprint.microkernel,
                [sum, out],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};

    use cubek_std::devices;

    /// A register block reads a col rhs along `K`, contracting each line of it with a line of the
    /// lhs into a cell one value wide, so on every device the rhs binds as wide as the lhs and
    /// the output is written a value at a time.
    #[test]
    fn a_col_rhs_contracts_with_the_lhs_into_one_value_cells() {
        use crate::kernels::{MatmulBatching, MatmulShape, OperandKey};
        let col_weight = MatmulRoutineProblem::from(&MatmulShape {
            m: 256,
            n: 512,
            k: 64,
            batch: 1,
            elem: ElemType::Float(FloatKind::F16),
            lhs: OperandKey::float(Some(K), MatmulBatching::Batched),
            rhs: OperandKey::float(Some(K), MatmulBatching::Shared),
            out_alignment: cubek_std::tune_key::LineAlignment::MAX,
        });
        for hw in fixtures() {
            let (blueprint, _) = UnitRegistersMatmulRoutine::prepare(
                &hw,
                &col_weight,
                &UnitRegistersMatmulRoutineSettings::DEFAULT,
            )
            .expect("the floor prepares everywhere");
            assert_eq!(blueprint.widths.rhs, blueprint.widths.lhs, "{hw:?}");
            assert_eq!(blueprint.widths.out, 1, "{hw:?}");
        }
    }

    fn fixtures() -> [Hardware; 7] {
        [
            devices::strix_halo(),
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
            devices::cdna_wave64(),
            devices::m2_pro(),
            devices::h100(),
            devices::cpu_12(),
        ]
    }

    /// The floor holds: every setting it lists prepares on every device described, ragged shapes
    /// included.
    #[test]
    fn every_setting_prepares_on_every_device() {
        let f16 = ElemType::Float(FloatKind::F16);
        for hw in fixtures() {
            for settings in UnitRegistersMatmulRoutine::settings(&hw) {
                for (m, n, k) in [(1, 128, 256), (37, 29, 19), (512, 4096, 4096)] {
                    let problem = MatmulRoutineProblem::dense(m, n, k, f16);
                    let prepared = UnitRegistersMatmulRoutine::prepare(&hw, &problem, &settings);
                    assert!(prepared.is_ok(), "{settings} on {hw:?}: {prepared:?}");
                }
            }
        }
    }

    /// The floor of the memory-bound product too: its default prepares every decode projection,
    /// one to eight rows of `qkv` to `down` against an rhs laid either way, on every device
    /// described, those whose plane width no memory-bound routine can merge across included.
    #[test]
    fn the_default_prepares_every_decode_projection_on_every_device() {
        use crate::kernels::{MatmulBatching, MatmulShape, OperandKey};
        let f16 = ElemType::Float(FloatKind::F16);
        let settings = UnitRegistersMatmulRoutineSettings::DEFAULT;
        for hw in fixtures() {
            for m in 1..=8 {
                for (n, k) in [(4096, 2048), (2048, 2048), (6144, 2048), (2048, 6144)] {
                    for rhs in [K, N] {
                        let problem = MatmulRoutineProblem::from(&MatmulShape {
                            m,
                            n,
                            k,
                            batch: 1,
                            elem: f16,
                            lhs: OperandKey::float(Some(K), MatmulBatching::Batched),
                            rhs: OperandKey::float(Some(rhs), MatmulBatching::Shared),
                            out_alignment: cubek_std::tune_key::LineAlignment::MAX,
                        });
                        let prepared =
                            UnitRegistersMatmulRoutine::prepare(&hw, &problem, &settings);
                        assert!(
                            prepared.is_ok(),
                            "{m}x{k}x{n}, rhs along {rhs:?}, on {hw:?}: {prepared:?}"
                        );
                    }
                }
            }
        }
    }

    /// The plane width sizes the grid and never the blueprint: devices dispatching planes of 32
    /// and of 64 compile the same kernel, and launch it that wide.
    #[test]
    fn the_plane_width_is_the_grids_alone() {
        let problem = MatmulRoutineProblem::dense(512, 4096, 4096, ElemType::Float(FloatKind::F16));
        let settings = UnitRegistersMatmulRoutineSettings::DEFAULT;
        let prepare = |hw: Hardware| {
            UnitRegistersMatmulRoutine::prepare(&hw, &problem, &settings)
                .expect("the floor prepares everywhere")
        };
        let narrow = devices::strix_halo();
        let mut wide = devices::cdna_wave64();
        // A block is as wide as a register, which the two fixtures state differently.
        devices::topology(&mut wide).max_vector_size = narrow.properties.hardware.max_vector_size;
        let (wave32, wave32_grid) = prepare(narrow);
        let (wave64, wave64_grid) = prepare(wide);
        assert_eq!(wave32, wave64);
        assert_eq!(wave32_grid.planes().width, 32);
        assert_eq!(wave64_grid.planes().width, 64);
    }

    /// A unit reads as widely as the device does where that divides the problem, its block a whole
    /// number of those reads; an extent the device's read does not divide narrows it.
    #[test]
    fn the_widths_are_what_the_accesses_and_the_binding_admit() {
        let hw = devices::strix_halo();
        let f16 = ElemType::Float(FloatKind::F16);
        let widths = |m, n, k| {
            let problem = MatmulRoutineProblem::dense(m, n, k, f16);
            let settings = UnitRegistersMatmulRoutineSettings::DEFAULT;
            let (blueprint, _) = UnitRegistersMatmulRoutine::prepare(&hw, &problem, &settings)
                .expect("the floor prepares everywhere");
            let widths = blueprint.widths;
            (widths.lhs, widths.rhs, widths.out)
        };
        assert_eq!(widths(256, 512, 64), (8, 8, 8));
        // The lhs is read along `k`, at a width that divides it.
        assert_eq!(widths(256, 512, 22), (2, 8, 8));
        // The rhs and the output along `n`, likewise.
        assert_eq!(widths(256, 516, 64), (8, 4, 4));
        assert_eq!(widths(256, 514, 64), (8, 2, 2));
    }

    /// `cpu_col_rhs` settings with `n = 1632`: 32 blocks of width 2 per plane would overhang `n`,
    /// so `prepare` fits them to 24, and the col rhs stays vectorized along `K`.
    #[test]
    fn the_cpu_settings_fit_their_planes_to_an_n_their_count_overhangs() {
        use crate::kernels::{MatmulBatching, MatmulShape, OperandKey};
        let hw = devices::cpu_12();
        let col_weight = MatmulRoutineProblem::from(&MatmulShape {
            m: 2304,
            n: 1632,
            k: 272,
            batch: 1,
            elem: ElemType::Float(FloatKind::F32),
            lhs: OperandKey::float(Some(K), MatmulBatching::Batched),
            rhs: OperandKey::float(Some(K), MatmulBatching::Shared),
            out_alignment: cubek_std::tune_key::LineAlignment::MAX,
        });
        let settings = UnitRegistersMatmulRoutineSettings::cpu_col_rhs(&hw);
        let (blueprint, _) = UnitRegistersMatmulRoutine::prepare(&hw, &col_weight, &settings)
            .expect("the cpu settings prepare on a cpu");
        let blocks = UnitRegistersMatmulRoutine::blocks_per_plane(&blueprint.partitioning);
        assert_eq!(blocks, 24);
        assert!(1632usize.is_multiple_of(blocks * settings.microkernel.columns.get()));
        assert_eq!(blueprint.widths.rhs, settings.microkernel.depth.get());
        assert_eq!(blueprint.widths.lhs, blueprint.widths.rhs);
    }

    /// The CPU settings with the block two columns wide and 32 blocks to a plane.
    fn two_columns() -> UnitRegistersMatmulRoutineSettings {
        let defaults = UnitRegistersMatmulRoutineSettings::DEFAULT;
        UnitRegistersMatmulRoutineSettings {
            microkernel: UnitRegistersMicrokernelSettings {
                columns: NonZeroUsize::new(2).unwrap(),
                ..defaults.microkernel
            },
            ..defaults
        }
    }

    #[test]
    fn a_one_unit_plane_takes_a_count_that_divides_n() {
        let settings = two_columns();
        // 816 = 2^4·3·17 and 136 = 2^3·17 blocks of width 2.
        assert_eq!(settings.fitted_blocks_per_plane(1632, 1), 24);
        assert_eq!(settings.fitted_blocks_per_plane(272, 1), 17);
        // A divisor is kept; an `n` of fewer blocks than `setting` takes all of them.
        assert_eq!(settings.fitted_blocks_per_plane(1024, 1), 32);
        assert_eq!(settings.fitted_blocks_per_plane(32, 1), 16);
    }

    #[test]
    fn a_wider_plane_or_a_ragged_n_keeps_the_setting() {
        let settings = two_columns();
        assert_eq!(settings.fitted_blocks_per_plane(1632, 32), 32);
        assert_eq!(settings.fitted_blocks_per_plane(1633, 1), 32);
    }
}
