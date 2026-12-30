//! The cube matmul microkernels on one cube's box: planes sharing `K` and meeting in shared memory,
//! or contracting stages the cube's units fill.

use cubecl::ir::{FloatKind, UIntKind};
use cubecl::prelude::*;
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::launch::{Decline, Grid, Vectorization};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{
    Dimension, Launcher, Levels, Partitioning, Space, StageStorage, Tile, TileSpec, TileTensor,
    TileTensorLaunch,
};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernel, CubeShuffleMatmulMicrokernelSettings, CubeShuffleMatmulResolved,
    CubeStagedIntegerMatmulMicrokernel, CubeStagedIntegerMatmulMicrokernelSettings,
    CubeStagedIntegerMatmulResolution, CubeStagedIntegerMatmulResolved,
    CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings, CubeStagedMatmulResolved,
    CubeStagedNeighbours, CubeStagedRegistersMatmulMicrokernel,
    CubeStagedRegistersMatmulMicrokernelSettings, CubeStagedRegistersMatmulResolution,
    CubeStagedRegistersMatmulResolved, CubeUnitsMatmulMicrokernel,
    CubeUnitsMatmulMicrokernelSettings, MatmulCubeSpace,
};
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulDimensions, MatmulDimensionsKind, MatmulLayout, MatmulLines,
    MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRead, MatmulRows, MatmulStage,
    MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::matmul_dimensions::{K, KB, KI, M, MB, MI, N, NB, NI};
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

/// One cube staged integer microkernel ready to launch on one cube's box, `steps` stages of `K`
/// deep, over two inputs of signed 8-bit integers under an `f16` scale a block of
/// [`BLOCK_VALUES`](Self::BLOCK_VALUES).
#[derive(Debug, Clone)]
pub struct CubeStagedIntegerLaunch {
    pub partitioning: Partitioning,
    /// Words one line of an input holds.
    width: usize,
    plane_width: u32,
    resolution: CubeStagedIntegerMatmulResolution,
}

/// An input of a [`CubeStagedIntegerLaunch`]: its rows of words along `K`, and theirs of scales.
pub struct CodesArg {
    pub words: TensorArg,
    pub scales: TensorArg,
}

impl CubeStagedIntegerLaunch {
    /// Values of `K` one scale covers.
    pub const BLOCK_VALUES: usize = 32;

    /// Values one word holds.
    const WORD_VALUES: usize = 4;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const WORD: ElemType = ElemType::UInt(UIntKind::U32);

    /// The cube staged integer microkernel `hw` runs at `settings`, its inputs bound as `lines`
    /// says.
    ///
    /// # Errors
    ///
    /// Why the device cannot hold its units, or its stages in its shared memory.
    pub fn new(
        hw: &Hardware,
        settings: &CubeStagedIntegerMatmulMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        let rows = settings.unit_row_count.get() * settings.units.along_m.get();
        let columns = settings.unit_column_count.get() * settings.units.along_n.get();
        let blocks = MatmulBlocks {
            packings: Self::packings(),
            m: rows * settings.planes.along_m.get(),
            n: columns * settings.planes.along_n.get(),
            k: settings.stage_block_count.get() * steps * Self::BLOCK_VALUES,
        };
        let item = Self::work_item(blocks);
        let microkernel = CubeStagedIntegerMatmulMicrokernel::best(hw, &item, settings)?;
        let box_of = |block_count| {
            Space::new(&[
                (MB, 1),
                (MI, blocks.m),
                (NB, 1),
                (NI, blocks.n),
                (KB, block_count),
                (KI, Self::BLOCK_VALUES / Self::WORD_VALUES),
            ])
        };
        let levels = microkernel
            .statement()
            .tiling
            .cubes(&microkernel.box_dimensions())
            .build();
        let partitioning = Partitioning::new(box_of(blocks.k / Self::BLOCK_VALUES), levels);
        let stage = MatmulStage::new(box_of(settings.stage_block_count.get()), item.dimensions);
        let resolution = microkernel.resolve(hw, &item, &stage);
        let plane_width = microkernel.plane_width() as u32;
        let units = partitioning.cube_dim(plane_width).num_elems();
        if resolution.ring.bytes() > hw.shared_memory_budget()
            || units > hw.properties.hardware.max_units_per_cube
        {
            return Err(Decline::Unserved {
                why: "the cube holds more units or more shared memory than the device has",
            });
        }
        let mut vectorization = Vectorization::new();
        let cube_space = MatmulCubeSpace {
            space: partitioning.box_of(ComputeScope::Cube),
            leaf: partitioning.leaf(),
            dimensions_kind: MatmulDimensionsKind::BlockSplit,
            overhangs_output: false,
            batched: false,
        };
        microkernel.vectorize(&cube_space, &mut vectorization);
        let width = lines.width(MatmulOperand::Lhs, &vectorization, |_| {
            hw.vector_ceiling(Self::WORD)
        });
        Ok(Self {
            partitioning,
            width,
            plane_width,
            resolution,
        })
    }

    /// `m`, `n` and `k`, in values.
    pub fn shape(&self) -> [usize; 3] {
        let space = self.partitioning.space();
        [
            space.extent(MI),
            space.extent(NI),
            space.extent(KB) * Self::BLOCK_VALUES,
        ]
    }

    /// `out = lhs · rhs`, `lhs` its rows and `rhs` its columns one after another, `out` `m × n` in
    /// `f32`.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot place the launch.
    pub fn launch(
        &self,
        client: &Client,
        lhs: CodesArg,
        rhs: CodesArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let partitioning = &self.partitioning;
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        let launcher = Launcher::new(client, partitioning.clone(), partitioning.space(), grid)?;
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; its shared memory is its stages.
        unsafe {
            cube_staged_integer_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                self.bound(&launcher, lhs, MI),
                self.bound(&launcher, rhs, NI),
                TileTensorLaunch::new(out, Self::F32, 1, spec(&launcher, &[MI, NI])),
                launcher.partitioning_arg(),
                self.resolution.walk,
                self.resolution.storage.clone(),
                Self::F32,
            );
        }
        Ok(())
    }
}

impl CubeStagedIntegerLaunch {
    /// Both inputs' packings, their words and blocks along `K`.
    fn packings() -> MatmulOperands<Option<Packing>> {
        let packing = |dimensions: [Dimension; 2]| {
            let block = Self::BLOCK_VALUES as u8;
            let (dimension, scales) = match dimensions[0] == K {
                true => (1, BlockScale::per_block([block, 1], ScaleDtype::F16)),
                false => (0, BlockScale::per_block([block], ScaleDtype::F16)),
            };
            let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(dimension))
                .with_levels([scales]);
            let operand = Operand::of_scheme(&scheme, K, dimensions).expect("blocks along K");
            Some(Packing { operand, scheme })
        };
        MatmulOperands {
            lhs: packing([M, K]),
            rhs: packing([K, N]),
            out: None,
        }
    }

    fn work_item(blocks: MatmulBlocks) -> MatmulWorkItem {
        let elements = MatmulElements {
            input: Self::F16,
            sum: Self::F32,
            out: Self::F32,
        };
        MatmulWorkItem {
            blocks: Some(blocks),
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            ..elements.work_item()
        }
    }

    /// `input`, its rows along `rows`, bound as its words under its scales.
    fn bound(&self, launcher: &Launcher, input: CodesArg, rows: Dimension) -> TileTensorLaunch {
        let words = spec(launcher, &[rows, KB, KI]).words(QuantValue::Q8S);
        let scales = spec(launcher, &[rows, KB]);
        TileTensorLaunch::new(input.words, Self::WORD, self.width, words)
            .scales(TileTensorLaunch::new(input.scales, Self::F16, 1, scales))
            .scales(TileTensorLaunch::one())
    }
}

/// An operand over `dimensions` under `launcher`'s cube units.
fn spec(launcher: &Launcher, dimensions: &[Dimension]) -> TileSpec {
    TileSpec::direct(dimensions).cube_units(launcher.cube_dim().num_elems() as usize)
}

/// The one cube walking its box's `K` a stage at a time, its units multiplying the codes it holds.
///
/// # Operand Leaves
///
/// - `lhs`: tile tensor of words of codes bound through `partitioning`, under its block scales.
/// - `rhs`: as `lhs`.
/// - `out`: tile tensor bound through `partitioning`, written once; must not alias `lhs` or `rhs`.
#[cube(launch_unchecked)]
fn cube_staged_integer_kernel<EA: Numeric>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] walk: CubeStagedIntegerMatmulResolved,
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

/// How the operands of a cube units product are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CubeUnitsStorage {
    /// Every operand row-major.
    Rows,
    /// The rhs in columns, the others row-major.
    RhsInColumns,
    /// The lhs and the output in columns, which the cube contracts transposed.
    Transposed,
}

impl CubeUnitsStorage {
    fn layouts(self) -> MatmulOperands<MatmulLayout> {
        let [lhs, rhs, out] = match self {
            Self::Rows => [MatmulLayout::Row; 3],
            Self::RhsInColumns => [MatmulLayout::Row, MatmulLayout::Col, MatmulLayout::Row],
            Self::Transposed => [MatmulLayout::Col, MatmulLayout::Row, MatmulLayout::Col],
        };
        MatmulOperands { lhs, rhs, out }
    }
}

/// One cube units microkernel ready to launch on one cube's box, `stages` stages of `K` deep, its
/// operands `widths` values a line. A transposed one is launched on the host's product transposed,
/// `outᵗ = rhsᵗ · lhsᵗ`, so the host's rows are its columns.
#[derive(Debug, Clone)]
pub struct CubeUnitsLaunch {
    pub elements: MatmulElements,
    microkernel: CubeUnitsMatmulMicrokernel,
    widths: MatmulOperands<usize>,
    storage: CubeUnitsStorage,
    plane_width: u32,
    one_cube: OneCube,
}

impl CubeUnitsLaunch {
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        elements: MatmulElements,
        settings: &CubeUnitsMatmulMicrokernelSettings,
        storage: CubeUnitsStorage,
        lines: Lines,
        stages: usize,
    ) -> Result<Self, Decline> {
        let plane_width = hw.plane_size()?;
        if settings.units.count() != plane_width as usize
            || settings.planes.count() > hw.full_cube_planes()
        {
            return Err(Decline::Unserved {
                why: "the device has no cube of these units",
            });
        }
        let item = MatmulWorkItem {
            layouts: storage.layouts(),
            ..elements.work_item()
        };
        let unit = UnitRegistersMatmulMicrokernel::best(hw, &item, &settings.unit)?;
        let microkernel = CubeUnitsMatmulMicrokernel::new(unit, &item);
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&mut vectorization);
        let block = unit.block();
        let stage_step_count = settings.stage_step_count.get();
        let levels = Levels::leaf(&[
            (M, block.rows.get()),
            (N, block.columns.get()),
            (K, block.depth.get()),
        ])
        .walk(&[(K, stage_step_count)])
        .units(&[
            (M, settings.units.along_m.get()),
            (N, settings.units.along_n.get()),
        ])
        .planes(&[
            (M, settings.planes.along_m.get()),
            (N, settings.planes.along_n.get()),
        ])
        .walk_every(&[K])
        .cubes(&[M, N])
        .build();
        Ok(Self {
            elements,
            microkernel,
            widths: elements.widths(hw, lines, &vectorization),
            storage,
            plane_width,
            one_cube: OneCube::new(levels, ComputeScope::Cube, stages * stage_step_count),
        })
    }
}

impl MatmulLaunch for CubeUnitsLaunch {
    fn elements(&self) -> MatmulElements {
        self.elements
    }

    fn lhs_layout(&self) -> MatmulLayout {
        match self.storage {
            CubeUnitsStorage::Transposed => MatmulLayout::Col,
            _ => MatmulLayout::Row,
        }
    }

    fn rhs_layout(&self) -> MatmulLayout {
        self.storage.layouts().rhs
    }

    fn shape(&self) -> [usize; 3] {
        let [m, n, k] = self.one_cube.shape;
        match self.storage {
            CubeUnitsStorage::Transposed => [n, m, k],
            _ => [m, n, k],
        }
    }

    fn launch(
        &self,
        client: &Client,
        lhs: TensorArg,
        rhs: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let launcher = self.one_cube.launcher(client, self.plane_width)?;
        let [lhs, rhs, out] = match self.storage {
            CubeUnitsStorage::Transposed => {
                let dimensions = MatmulOperands {
                    lhs: &[K, M][..],
                    rhs: &[K, N],
                    out: &[N, M],
                };
                let swapped = [rhs, lhs, out];
                (self.elements).bound_over(&launcher, swapped, dimensions, self.widths)
            }
            _ => (self.elements).bound(&launcher, [lhs, rhs, out], self.rhs_layout(), self.widths),
        };
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; its shared memory is its stages.
        unsafe {
            cube_units_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                lhs,
                rhs,
                out,
                launcher.partitioning_arg(),
                self.microkernel,
                [self.elements.sum, self.elements.input],
            );
        }
        Ok(())
    }
}

/// The one cube walking its box's `K` a stage at a time, each unit its block.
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
fn cube_units_kernel<EA: Numeric, EL: Numeric>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeUnitsMatmulMicrokernel,
    #[define(EA, EL)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let c = out.tile_mut(&partitioning);
    for cube in &partitioning {
        microkernel.runtime().matmul::<EA, Tile>(
            cube.walk(),
            &a.at(&cube),
            &b.at(&cube),
            &c,
            &cube,
            StageStorage::STRIDED,
        );
    }
}
