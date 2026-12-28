//! The cube matmul microkernels on one cube's box: planes sharing `K` and meeting in shared memory,
//! or contracting stages the cube's units fill.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Partitioning, Space, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernel, CubeShuffleMatmulMicrokernelSettings, CubeShuffleMatmulResolved,
    CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings, CubeStagedMatmulResolved,
    CubeStagedNeighbours, CubeStagedRegistersMatmulMicrokernel,
    CubeStagedRegistersMatmulMicrokernelSettings, CubeStagedRegistersMatmulResolution,
    CubeStagedRegistersMatmulResolved,
};
use cubek_microkernel::matmul::{
    MatmulLayout, MatmulLines, MatmulMicrokernel, MatmulOperands, MatmulRead, MatmulRows,
    MatmulStage,
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::Microkernel;

use super::{MatmulElements, MatmulLaunch, OneCube, WholeRows};
use crate::launch::Lines;

/// One cube shuffle microkernel ready to launch on one cube's box, every row held whole, `steps`
/// of the cube's step of `K` deep, its operands `widths` values a line.
#[derive(Debug, Clone)]
pub struct CubeShuffleLaunch {
    pub microkernel: CubeShuffleMatmulMicrokernel,
    pub elements: MatmulElements,
    widths: MatmulOperands<usize>,
    rows: WholeRows,
    one_cube: OneCube,
}

impl CubeShuffleLaunch {
    /// A cube shuffle sums a float rhs laid in columns, a decode step's weight.
    const RHS: MatmulLayout = MatmulLayout::Col;

    /// The cube shuffle microkernel `hw` runs at `settings` over `rows`.
    ///
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        elements: MatmulElements,
        settings: &CubeShuffleMatmulMicrokernelSettings,
        rows: WholeRows,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        let item = elements.work_item_of(MatmulRows::Whole(rows.0), Self::RHS);
        let microkernel = CubeShuffleMatmulMicrokernel::best(hw, &item, settings)?;
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let levels = microkernel.statement().tiling.cubes(&[M, N]).build();
        Ok(Self {
            microkernel,
            elements,
            widths: elements.widths(hw, lines, &vectorization),
            rows,
            one_cube: OneCube::new(levels, ComputeScope::Cube, steps),
        })
    }
}

impl MatmulLaunch for CubeShuffleLaunch {
    fn elements(&self) -> MatmulElements {
        self.elements
    }

    fn rhs_layout(&self) -> MatmulLayout {
        Self::RHS
    }

    fn shape(&self) -> [usize; 3] {
        self.one_cube.shape
    }

    fn launch(
        &self,
        client: &Client,
        lhs: TensorArg,
        rhs: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let microkernel = &self.microkernel;
        let launcher = self
            .one_cube
            .launcher(client, microkernel.plane_width() as u32)?;
        let [lhs, rhs, out] =
            self.elements
                .bound(&launcher, [lhs, rhs, out], self.rhs_layout(), self.widths);
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; its shared memory is the cube's one
        // accumulator, which its planes meet in.
        unsafe {
            cube_shuffle_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                lhs,
                rhs,
                out,
                launcher.partitioning_arg(),
                microkernel.resolved(),
                microkernel.reads(
                    &self
                        .elements
                        .work_item_of(MatmulRows::Whole(self.rows.0), Self::RHS),
                ),
                [self.elements.sum, self.elements.out],
            );
        }
        Ok(())
    }
}

/// The one cube's planes taking `K` in turns and meeting in one accumulator.
///
/// # Operand Leaves
///
/// - `lhs`: float tile tensor bound through `partitioning`, every row held whole.
/// - `rhs`: float tile tensor laid in columns, bound through `partitioning`.
/// - `out`: tile tensor bound through `partitioning`, written once; must not alias `lhs` or `rhs`.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn cube_shuffle_kernel<EA: Numeric, E: Numeric>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let c = out.tile_mut(&partitioning);
    for cube in &partitioning {
        microkernel.runtime().matmul::<E, EA, Tile>(
            &cube,
            &c,
            &a.at(&cube),
            &b.at(&cube),
            reads,
            false,
        );
    }
}

/// One cube staged microkernel ready to launch on one cube's box, `steps` stages of `K` deep: its
/// units fill the stages, its planes drain their fragments into the output; its operands `widths`
/// values a line.
#[derive(Debug, Clone)]
pub struct CubeStagedLaunch {
    pub elements: MatmulElements,
    widths: MatmulOperands<usize>,
    walk: CubeStagedMatmulResolved,
    storage: StageStorage,
    plane_width: u32,
    one_cube: OneCube,
}

impl CubeStagedLaunch {
    /// The first cube staged microkernel `hw` lists at `settings` ([`nth`](Self::nth)).
    ///
    /// # Errors
    ///
    /// As [`nth`](Self::nth).
    pub fn new(
        hw: &Hardware,
        elements: MatmulElements,
        settings: &CubeStagedMatmulMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        Self::nth(hw, elements, settings, lines, steps, 0)
    }

    /// The cube staged microkernel `hw` lists at `settings` in place `nth` of those staging their
    /// inputs as they lie: a stage the fill decodes binds its input as words, which this launch's
    /// plain bindings do not.
    ///
    /// # Errors
    ///
    /// Why the device runs no such candidate, or cannot hold its stages in its shared memory.
    pub fn nth(
        hw: &Hardware,
        elements: MatmulElements,
        settings: &CubeStagedMatmulMicrokernelSettings,
        lines: Lines,
        steps: usize,
        nth: usize,
    ) -> Result<Self, Decline> {
        let item = elements.work_item();
        CubeStagedMatmulMicrokernel::admits(&item)?;
        let microkernel = CubeStagedMatmulMicrokernel::candidates(hw, &item, settings)
            .filter(|candidate| candidate.decoded().is_none())
            .nth(nth)
            .ok_or(Decline::Unserved {
                why: "no cube staged candidate in that place stages its inputs as they lie: the device lists fewer, or they decode their stages, which bind words",
            })?;
        let contracted = microkernel.contracted(&item);
        let placed = OneCube::new(
            microkernel.statement().tiling.cubes(&[M, N]).build(),
            ComputeScope::Cube,
            steps,
        );
        let resolved = microkernel.resolve(
            hw,
            &contracted,
            item.packings(),
            &placed.cube_space(),
            CubeStagedNeighbours::NONE,
        )?;
        if resolved.shared_memory_bytes > hw.shared_memory_budget() {
            return Err(Decline::Unserved {
                why: "the cube's stages hold more shared memory than the device has",
            });
        }
        let microkernel = resolved.microkernel;
        let one_cube = OneCube::new(
            microkernel.launch_tiling().cubes(&[M, N]).build(),
            ComputeScope::Cube,
            steps,
        );
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&one_cube.cube_space(), &mut vectorization);
        Ok(Self {
            elements,
            widths: elements.widths(hw, lines, &vectorization),
            walk: resolved.walk,
            storage: resolved.storage,
            plane_width: resolved.plane_width,
            one_cube,
        })
    }
}

impl MatmulLaunch for CubeStagedLaunch {
    fn elements(&self) -> MatmulElements {
        self.elements
    }

    fn shape(&self) -> [usize; 3] {
        self.one_cube.shape
    }

    fn launch(
        &self,
        client: &Client,
        lhs: TensorArg,
        rhs: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let launcher = self.one_cube.launcher(client, self.plane_width)?;
        let [lhs, rhs, out] =
            self.elements
                .bound(&launcher, [lhs, rhs, out], self.rhs_layout(), self.widths);
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; its shared memory is its stages.
        unsafe {
            cube_staged_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                lhs,
                rhs,
                out,
                launcher.partitioning_arg(),
                self.walk,
                self.storage.clone(),
                [self.elements.sum, self.elements.input],
            );
        }
        Ok(())
    }
}

/// The one cube walking its box's `K` a stage at a time.
///
/// # Operand Leaves
///
/// - `lhs`: float tile tensor bound through `partitioning`.
/// - `rhs`: float tile tensor bound through `partitioning`.
/// - `out`: tile tensor bound through `partitioning`, written once; must not alias `lhs` or `rhs`.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn cube_staged_kernel<EA: Numeric, EL: Numeric>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] walk: CubeStagedMatmulResolved,
    #[comptime] storage: StageStorage,
    #[define(EA, EL)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let c = out.tile_mut(&partitioning);
    for cube in &partitioning {
        let b = b.at(&cube);
        walk.runtime().matmul::<EA, Tile>(
            cube.walk_within(&b),
            &a.at(&cube),
            &b,
            &c,
            &cube,
            storage.clone(),
        );
    }
}

/// One cube staged registers microkernel ready to launch on one cube's box, `steps` stages of `K`
/// deep: its units fill the stages, contract them and drain the cells they sum; its operands
/// `widths` values a line.
#[derive(Debug, Clone)]
pub struct CubeStagedRegistersLaunch {
    pub elements: MatmulElements,
    /// Whether it decodes its inputs out of words rather than stage their elements.
    in_words: bool,
    widths: MatmulOperands<usize>,
    resolution: CubeStagedRegistersMatmulResolution,
    plane_width: u32,
    one_cube: OneCube,
}

impl CubeStagedRegistersLaunch {
    /// The cube staged registers microkernel `hw` lists at `settings` for a row rhs: its first,
    /// which decodes its inputs out of words, where `lines` are as wide as a routine binds them,
    /// and the one staging their elements where they hold one value.
    ///
    /// # Errors
    ///
    /// Why the device cannot hold its units, or its stages in its shared memory.
    pub fn new(
        hw: &Hardware,
        elements: MatmulElements,
        settings: &CubeStagedRegistersMatmulMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        let item = elements.work_item();
        CubeStagedRegistersMatmulMicrokernel::admits(&item)?;
        let in_words = lines == Lines::Widest;
        let stated = match in_words {
            true => MatmulLines::Words,
            false => MatmulLines::AsStored,
        };
        let microkernel = CubeStagedRegistersMatmulMicrokernel::candidates(hw, &item, settings)
            .find(|candidate| {
                let lines = candidate.statement().lines;
                lines.lhs == stated && lines.rhs == stated
            })
            .expect("a float product lists a candidate for either lines of its inputs");
        let one_cube = OneCube::deep(
            microkernel.statement().tiling.cubes(&[M, N]).build(),
            ComputeScope::Cube,
            settings.stage_depth.get() * steps,
        );
        let [m, n, _] = one_cube.shape;
        let stage = Space::new(&[(M, m), (N, n), (K, settings.stage_depth.get())]);
        let resolution = microkernel.resolve(hw, &item, &MatmulStage::new(stage, item.dimensions));
        let units = one_cube
            .partitioning
            .cube_dim(microkernel.plane_width() as u32);
        if resolution.ring.bytes() > hw.shared_memory_budget()
            || units.num_elems() > hw.properties.hardware.max_units_per_cube
        {
            return Err(Decline::Unserved {
                why: "the cube holds more units or more shared memory than the device has",
            });
        }
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&one_cube.cube_space(), &mut vectorization);
        Ok(Self {
            elements,
            in_words,
            widths: elements.widths(hw, lines, &vectorization),
            resolution,
            plane_width: microkernel.plane_width() as u32,
            one_cube,
        })
    }
}

impl MatmulLaunch for CubeStagedRegistersLaunch {
    fn elements(&self) -> MatmulElements {
        self.elements
    }

    fn shape(&self) -> [usize; 3] {
        self.one_cube.shape
    }

    fn launch(
        &self,
        client: &Client,
        lhs: TensorArg,
        rhs: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let launcher = self.one_cube.launcher(client, self.plane_width)?;
        let operands = [lhs, rhs, out];
        let [lhs, rhs, out] = match self.in_words {
            true => self
                .elements
                .bound_in_words(&launcher, operands, self.widths),
            false => self
                .elements
                .bound(&launcher, operands, self.rhs_layout(), self.widths),
        };
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; its shared memory is its stages.
        unsafe {
            cube_staged_registers_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                lhs,
                rhs,
                out,
                launcher.partitioning_arg(),
                self.resolution.walk,
                self.resolution.storage.clone(),
                self.elements.sum,
            );
        }
        Ok(())
    }
}

/// The one cube walking its box's `K` a stage at a time, its units contracting in their registers.
///
/// # Operand Leaves
///
/// - `lhs`: float tile tensor bound through `partitioning`, its elements or the words they lie in.
/// - `rhs`: as `lhs`.
/// - `out`: tile tensor bound through `partitioning`, written once; must not alias `lhs` or `rhs`.
#[cube(launch_unchecked)]
fn cube_staged_registers_kernel<EA: Numeric>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] walk: CubeStagedRegistersMatmulResolved,
    #[comptime] storage: StageStorage,
    #[define(EA)] _sum: ElemType,
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let c = out.tile_mut(&partitioning);
    for cube in &partitioning {
        let b = b.at(&cube);
        walk.runtime().matmul::<EA, Tile>(
            cube.walk_within(&b),
            &a.at(&cube),
            &b,
            &c,
            &cube,
            storage.clone(),
        );
    }
}
