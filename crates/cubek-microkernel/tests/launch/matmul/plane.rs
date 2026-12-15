//! The plane matmul microkernels on one work item.

use cubecl::prelude::*;
use cubecl::tile::launch::{CopyEngine, Decline, Grid, Vectorization};
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::stage::StagedOperands;
use cubecl::tile::{
    Launcher, Partitioning, Region, Scratch, Semiring, Space, StageStorage, Stages, Tile,
    TileTensor,
};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::{
    LhsRunPair, LhsRuns, PlaneFragmentMatmulMicrokernel, PlaneFragmentMatmulMicrokernelSettings,
    PlaneShuffleMatmulMicrokernel, PlaneShuffleMatmulMicrokernelSettings,
    PlaneWindowMatmulMicrokernel,
};
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{
    MatmulDimensions, MatmulLayout, MatmulMicrokernel, MatmulOperands, MatmulRows, MatmulStage,
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::Microkernel;

use super::{MatmulElements, MatmulLaunch, OneCube, WholeRows};
use crate::launch::Lines;

/// One plane fragment microkernel ready to launch on one work item: the microkernel the device
/// picks at `settings`, and the problem one plane's tile wide, `steps` stages deep, its operands
/// `widths` values a line.
#[derive(Debug, Clone)]
pub struct PlaneFragmentLaunch {
    pub microkernel: PlaneFragmentMatmulMicrokernel,
    pub elements: MatmulElements,
    widths: MatmulOperands<usize>,
    /// `m`, `n` and `k` of the problem.
    pub shape: [usize; 3],
    stage: StageStorage,
    ring: Pipelining,
    plane_width: u32,
}

impl PlaneFragmentLaunch {
    /// The best plane fragment microkernel `hw` runs at `settings`, over a problem `steps` stages
    /// of `K` deep, its stages walked through `ring`.
    ///
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        elements: MatmulElements,
        settings: &PlaneFragmentMatmulMicrokernelSettings,
        lines: Lines,
        steps: usize,
        ring: Pipelining,
    ) -> Result<Self, Decline> {
        let item = elements.work_item();
        let microkernel = PlaneFragmentMatmulMicrokernel::best(hw, &item, settings)?;
        let [m, n, k] = [M, N, K].map(|dimension| microkernel.tile_extent(dimension));
        let stage = MatmulStage::new(Space::new(&[(M, m), (N, n), (K, k)]), MatmulDimensions::MNK);
        let plane_width = microkernel.instruction().units(hw)?;
        // The launch stages the plane's operands itself, as a cube staged fill would.
        let mut vectorization = Vectorization::new();
        for requirement in stage.runs(StagedOperands::Both, microkernel.statement().orders) {
            vectorization.require(requirement);
        }
        microkernel.vectorize(&(), &mut vectorization);
        let storage = microkernel.stage_storage(
            CubeStagedMatmulMicrokernelSettings::SWIZZLED,
            CopyEngine::Units,
            &stage,
        );
        Ok(Self {
            microkernel,
            elements,
            widths: elements.widths(hw, lines, &vectorization),
            shape: [m, n, k * steps],
            stage: storage,
            ring,
            plane_width,
        })
    }
}

impl MatmulLaunch for PlaneFragmentLaunch {
    fn elements(&self) -> MatmulElements {
        self.elements
    }

    fn shape(&self) -> [usize; 3] {
        self.shape
    }

    fn launch(
        &self,
        client: &Client,
        lhs: TensorArg,
        rhs: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let [m, n, k] = self.shape;
        let space = Space::new(&[(M, m), (N, n), (K, k)]);
        let partitioning = Partitioning::new(
            space.clone(),
            self.microkernel
                .statement()
                .tiling
                .walk_every(&[K])
                .launch_planes(
                    &[M, N],
                    PlaneOrder::new(&[(M, 1), (N, 1)], CubeOrder::RowMajor),
                )
                .build(),
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let MatmulElements { input, sum, .. } = self.elements;
        let [lhs, rhs, out] =
            self.elements
                .bound(&launcher, [lhs, rhs, out], self.rhs_layout(), self.widths);
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles.
        unsafe {
            plane_fragment_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                lhs,
                rhs,
                out,
                launcher.partitioning_arg(),
                self.microkernel,
                self.stage.clone(),
                self.ring,
                [sum, input],
            );
        }
        Ok(())
    }
}

/// The one plane walking its tile through its own stages
/// ([`plane_fragment_staged_microkernel`]) and draining its fragments into `out`.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn plane_fragment_kernel<EA: Numeric, EL: Numeric>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneFragmentMatmulMicrokernel,
    #[comptime] stage: StageStorage,
    #[comptime] ring: Pipelining,
    #[define(EA, EL)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let c = out.tile_mut(&partitioning);

    for plane in &partitioning {
        let (c, a, b) = (c.at(&plane), a.at(&plane), b.at(&plane));

        let mut sum = c
            .accumulator::<EA>(&a, &b, Semiring::SumProd)
            .with_scratch(Scratch::None);
        sum.zero();

        plane_fragment_staged_microkernel(&plane, &sum, &a, &b, microkernel, stage.clone(), ring);

        sum.drained_into(&c);
    }
}

/// One plane's tile walked through stages of its own: the plane stages its operands a step of its
/// walk at a time, as many stages in flight as `ring` says, and contracts every stage into `sum`
/// with the plane microkernel. `sum`, `a` and `b` are windowed to the plane. A walk below the
/// planes' level is the plane's own, so its stages are too: each plane fills a copy of its own,
/// met on its own barriers.
#[cube]
fn plane_fragment_staged_microkernel(
    plane: &Region,
    sum: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: PlaneFragmentMatmulMicrokernel,
    #[comptime] stage: StageStorage,
    #[comptime] ring: Pipelining,
) {
    let walk = plane.walk();
    let mut stages = Stages::smem(&walk, a, b, stage, ring, None);

    stages.walk(walk, |slot, step| {
        let sum_step = sum.at(step);
        slot.consume(|a_step, b_step| {
            microkernel.runtime().matmul(
                step,
                &sum_step,
                a_step,
                b_step,
                None,
                MatmulOperands::AS_BOUND,
                ring.fragments,
            );
        });
    });
}

/// One plane shuffle microkernel ready to launch on one plane's box, every row held whole: the
/// microkernel the device picks at `settings`, `steps` of its reads of `K` deep, its operands
/// `widths` values a line.
#[derive(Debug, Clone)]
pub struct PlaneShuffleLaunch {
    pub microkernel: PlaneShuffleMatmulMicrokernel,
    pub elements: MatmulElements,
    widths: MatmulOperands<usize>,
    one_cube: OneCube,
}

impl PlaneShuffleLaunch {
    /// A plane shuffle reads a row rhs.
    const RHS: MatmulLayout = MatmulLayout::Row;

    /// The plane shuffle microkernel `hw` runs at `settings` over `rows`.
    ///
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        elements: MatmulElements,
        settings: &PlaneShuffleMatmulMicrokernelSettings,
        rows: WholeRows,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        let item = elements.work_item_of(MatmulRows::Whole(rows.0), Self::RHS);
        let microkernel = PlaneShuffleMatmulMicrokernel::best(hw, &item, settings)?;
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let levels = microkernel
            .statement()
            .tiling
            .launch_planes(&[M, N], PlaneOrder::new(&[(N, 1)], CubeOrder::RowMajor))
            .build();
        Ok(Self {
            microkernel,
            elements,
            widths: elements.widths(hw, lines, &vectorization),
            one_cube: OneCube::new(levels, ComputeScope::Plane, steps),
        })
    }
}

impl MatmulLaunch for PlaneShuffleLaunch {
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
        let launcher = self
            .one_cube
            .launcher(client, self.microkernel.plane_width() as u32)?;
        let [lhs, rhs, out] =
            self.elements
                .bound(&launcher, [lhs, rhs, out], self.rhs_layout(), self.widths);
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; it holds no shared memory.
        unsafe {
            plane_shuffle_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                lhs,
                rhs,
                out,
                launcher.partitioning_arg(),
                self.microkernel,
                [self.elements.sum, self.elements.out],
            );
        }
        Ok(())
    }
}

/// The one plane walking `K` through its own reads, summing in registers and draining into `out`.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn plane_shuffle_kernel<EA: Numeric, E: Numeric>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneShuffleMatmulMicrokernel,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let c = out.tile_mut(&partitioning);
    for plane in &partitioning {
        let (c, a, b) = (c.at(&plane), a.at(&plane), b.at(&plane));
        let mut sum =
            c.register_accumulator::<EA>(&a, &b, microkernel.software_matmul(), Semiring::SumProd);
        sum.zero();
        for k_step in plane.walk_within(&b) {
            microkernel
                .runtime()
                .matmul(&k_step, &sum, &a, &b, MatmulOperands::AS_BOUND);
        }
        sum.drained_into(&c);
    }
}

/// How a plane window launch deals its work: `blocks` blocks along the columns to `units` units,
/// `depth` deep along `K`.
#[derive(Debug, Clone, Copy)]
pub struct PlaneWindowShape {
    pub blocks: usize,
    pub units: u32,
    pub depth: usize,
}

/// One plane window microkernel ready to launch on one plane's block of the output: `blocks` blocks
/// along the columns dealt to `units` units, `depth` deep along `K`, every operand one value a
/// line.
#[derive(Debug, Clone)]
pub struct PlaneWindowLaunch {
    pub microkernel: UnitRegistersMatmulMicrokernel,
    pub elements: MatmulElements,
    units: u32,
    one_cube: OneCube,
}

impl PlaneWindowLaunch {
    /// The launch of the best plane window microkernel `hw` offers for `settings`.
    ///
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        elements: MatmulElements,
        settings: &UnitRegistersMatmulMicrokernelSettings,
        shape: PlaneWindowShape,
    ) -> Result<Self, Decline> {
        let microkernel =
            UnitRegistersMatmulMicrokernel::best(hw, &elements.work_item(), settings)?;
        let levels = microkernel
            .block_tiling()
            .units_distributed(N, shape.blocks)
            .launch_planes(&[M, N], PlaneOrder::new(&[], CubeOrder::RowMajor))
            .build();
        Ok(Self {
            microkernel,
            elements,
            units: shape.units,
            one_cube: OneCube::deep(levels, ComputeScope::Plane, shape.depth),
        })
    }
}

impl MatmulLaunch for PlaneWindowLaunch {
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
        let launcher = self.one_cube.launcher(client, self.units)?;
        let [lhs, rhs, out] = self.elements.bound(
            &launcher,
            [lhs, rhs, out],
            self.rhs_layout(),
            MatmulOperands::all(1),
        );
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; it holds no shared memory.
        unsafe {
            plane_window_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                lhs,
                rhs,
                out,
                launcher.partitioning_arg(),
                PlaneWindowMatmulMicrokernel::from_block(
                    self.microkernel.software_matmul().split_edge(),
                ),
                [self.elements.sum, self.elements.out],
            );
        }
        Ok(())
    }
}

/// The runs a runs launch hands the microkernel: the whole lhs, and where there are three, the
/// lhs read one and two cells further along `K`, zero past its edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SummedRuns {
    One,
    Three,
}

/// [`PlaneWindowLaunch`] through its runs task: `out = Σ lhs · rhs`, summed over its runs.
#[derive(Debug, Clone)]
pub struct RunsPlaneWindowLaunch(pub PlaneWindowLaunch, pub SummedRuns);

impl MatmulLaunch for RunsPlaneWindowLaunch {
    fn elements(&self) -> MatmulElements {
        self.0.elements
    }

    fn shape(&self) -> [usize; 3] {
        self.0.one_cube.shape
    }

    fn launch(
        &self,
        client: &Client,
        lhs: TensorArg,
        rhs: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let window = &self.0;
        let launcher = window.one_cube.launcher(client, window.units)?;
        let [lhs, rhs, out] = window.elements.bound(
            &launcher,
            [lhs, rhs, out],
            self.rhs_layout(),
            MatmulOperands::all(1),
        );
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; it holds no shared memory.
        unsafe {
            plane_window_runs_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                lhs,
                rhs,
                out,
                launcher.partitioning_arg(),
                PlaneWindowMatmulMicrokernel::from_block(
                    window.microkernel.software_matmul().split_edge(),
                ),
                self.1,
                [window.elements.sum, window.elements.out],
            );
        }
        Ok(())
    }
}

/// The plane's units writing their blocks of `out` as the sum over the runs of `lhs`.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn plane_window_runs_kernel<EA: Float, E: Numeric>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneWindowMatmulMicrokernel,
    #[comptime] repeat: SummedRuns,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let c = out.tile_mut(&partitioning);
    let runs = LhsRuns {
        first: a.clone(),
        rest: repeated_runs(&a, repeat),
    };
    for plane in &partitioning {
        microkernel
            .runtime()
            .matmul_runs::<EA>(&plane, &runs, &b, &c);
    }
}

#[cube]
fn repeated_runs(a: &Tile, #[comptime] repeat: SummedRuns) -> ComptimeOption<LhsRunPair> {
    #[comptime]
    match repeat {
        SummedRuns::One => ComptimeOption::new_None(),
        SummedRuns::Three => ComptimeOption::new_Some(shifted_runs(a)),
    }
}

#[cube]
fn shifted_runs(a: &Tile) -> LhsRunPair {
    let depth = comptime!(a.space().extent(K)).runtime();
    let (from, one_cell, two_cells) = (0usize, 1i32, 2i32);
    LhsRunPair {
        second: a.rebased_along(K, from, one_cell, depth),
        third: a.rebased_along(K, from, two_cells, depth),
    }
}

/// The plane's units writing their blocks of `out`.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn plane_window_kernel<EA: Numeric, E: Numeric>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneWindowMatmulMicrokernel,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let c = out.tile_mut(&partitioning);
    for plane in &partitioning {
        microkernel.runtime().matmul(&plane, &a, &b, &c);
    }
}
