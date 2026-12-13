use super::microkernel::cube_shuffle_microkernel;
use crate::matmul::cube::MatmulCubeSpace;
use crate::matmul::plane::{
    PlaneFragmentMatmulMicrokernel, PlaneFragmentMatmulMicrokernelSettings,
    PlaneShuffleMatmulMicrokernel, PlaneShuffleMatmulMicrokernelSettings,
};
use crate::matmul::{
    MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRead, MatmulStatement,
    MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type};
use cubecl::tile::launch::{Decline, ServedDestination, VectorRequirement, Vectorization};
use cubecl::tile::{Dimension, LaneMap, Levels, Region, SoftwareMatmul, Space, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::matmul_dimensions::{K, blocked};
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// Every row of a run of the output's columns, owned by one cube: its planes each run their plane
/// microkernel's step on their own slice of every step of `K`, and add their partial sums into
/// one accumulator in shared memory, as the device lets them meet ([`CubeMeet`]).
///
/// What a product whose columns give too few runs to fill the device with planes wants: each run
/// gets a cube's planes rather than one. Its planes run the software plane shuffle, whose units
/// sum their slice in registers, or, against a packed rhs, the tensor-core plane fragment, which
/// contracts fragments over windows of `K`, decoding the rhs as each fragment loads.
///
/// It sums a float rhs in cols only: a float row rhs's step lies along `N`, so each of a
/// unit's cells is a vector of the rhs, and the shared accumulator the planes add their partial
/// sums into takes one element a cell, which the tile DSL does not drain a wider vector into. A
/// plane shuffle reads a float row rhs whole.
///
/// Against a packed rhs its planes split `K`'s scale blocks, each taking whole turns of its
/// plane's units, or whole windows of its fragments, so no two planes share a block's scale. A
/// unit's cell is then a read of the rhs's values along `K` whichever way its words lie, merged
/// on drain as a col rhs's is, so a packed rhs in rows sums too.
///
/// Atomic adds land in no fixed order, and `f32` addition does not associate, so two launches on
/// the same operands may differ in the last bits of a cell.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleMatmulMicrokernel {
    /// What each of its planes runs on its slice of a step.
    #[cube(comptime)]
    plane: CubeShufflePlaneDispatch,
    /// Planes sharing one run of columns, each on its own slice of every step of `K`.
    #[cube(comptime)]
    planes_along_k: NonZeroUsize,
    /// How its planes add their partial sums into one.
    #[cube(comptime)]
    meet: CubeMeet,
    /// How its software planes load a packed rhs.
    #[cube(comptime)]
    rhs_load: CubeShuffleRhsLoad,
}

/// The plane microkernel a cube shuffle's planes run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(
    clippy::large_enum_variant,
    reason = "a setting a kernel compiles, held by value as the cube's other knobs are; the \
              fragment plane holds the Step it hands the tile"
)]
enum CubeShufflePlaneDispatch {
    /// The software plane: its units take `K` in turns, each summing its share in registers.
    Shuffle(PlaneShuffleMatmulMicrokernel),
    /// The tensor-core plane, against a packed rhs: it contracts fragments over windows of
    /// `K`, decoding the rhs as each fragment loads.
    Fragment(PlaneFragmentMatmulMicrokernel),
}

/// How a cube's planes add their partial sums into one accumulator in shared memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeMeet {
    /// Every plane adds its partial atomically, in no fixed order: where the device adds an `f32`
    /// atomically in shared memory.
    Atomic,
    /// Every plane lands its partial in a copy of the box of its own at once, the cube
    /// synchronizes once, and the output adds the copies in plane order: wherever else.
    InSlots,
}

impl CubeMeet {
    /// How `hw`'s cubes meet summing in `sum`: atomically where it adds a `sum` atomically in
    /// shared memory.
    pub fn of(hw: &Hardware, sum: ElemType) -> Self {
        let usage = hw.properties.shared_atomic_type_usage(Type::atomic(sum));
        match usage.contains(AtomicUsage::Add) {
            true => CubeMeet::Atomic,
            false => CubeMeet::InSlots,
        }
    }

    /// Copies of the box the planes meeting this way hold in shared memory, of `planes`.
    pub fn copies(self, planes: usize) -> usize {
        match self {
            CubeMeet::Atomic => 1,
            CubeMeet::InSlots => planes,
        }
    }
}

impl CubeMeet {
    /// Bytes of shared memory `planes` planes meeting this way hold over a box of `cells` of the
    /// output: one `sum` element a cell of each copy of the box ([`copies`](Self::copies)).
    pub(crate) fn shared_memory(self, planes: usize, cells: usize, sum: ElemType) -> usize {
        cells * self.copies(planes) * sum.size()
    }
}

/// How a cube shuffle's software planes load a packed rhs, which its label names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeShuffleRhsLoad {
    /// The load the rhs is stored in, a word of scales a turn: a float rhs, which has no scales,
    /// and a tensor-core plane's too.
    AsStored,
    /// One scale block of one row a load, each unit one block of `K` and its one scale a step
    /// ([`Operand::by_block`](cubek_std::layout::stored::Operand::by_block)): the plane's units
    /// side by side then read one run of a column a load.
    ByBlock,
}

impl CubeShuffleRhsLoad {
    /// The load software planes sized by `settings` take.
    fn of(settings: &PlaneShuffleMatmulMicrokernelSettings) -> Self {
        match settings.by_block {
            true => Self::ByBlock,
            false => Self::AsStored,
        }
    }
}

/// The knobs of a [`CubeShuffleMatmulMicrokernel`]: its planes' own, which say how a software
/// plane loads a packed rhs ([`by_block`](Self::by_block)), and how many planes share a run of
/// columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleMatmulMicrokernelSettings {
    /// What each of its planes runs.
    pub plane: CubeShufflePlaneSettings,
    /// Planes sharing one run of columns, each on its own slice of every step of `K`.
    pub planes_along_k: NonZeroUsize,
}

/// The settings of the plane microkernel a cube shuffle's planes run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeShufflePlaneSettings {
    /// Software planes, their units taking `K` in turns.
    Shuffle(PlaneShuffleMatmulMicrokernelSettings),
    /// Tensor-core planes, against a packed rhs.
    Fragment(PlaneFragmentMatmulMicrokernelSettings),
}

impl CubeShufflePlaneSettings {
    /// These settings with software planes loading a packed rhs a scale block at a time; a
    /// tensor-core plane's, which load it by windows of their fragments, unchanged.
    const fn by_block(self) -> Self {
        match self {
            Self::Shuffle(settings) => Self::Shuffle(settings.by_block()),
            Self::Fragment(settings) => Self::Fragment(settings),
        }
    }

    /// How these settings' planes load a packed rhs.
    fn rhs_load(&self) -> CubeShuffleRhsLoad {
        match self {
            Self::Shuffle(settings) => CubeShuffleRhsLoad::of(settings),
            Self::Fragment(_) => CubeShuffleRhsLoad::AsStored,
        }
    }

    /// These settings as a cube's label names its plane: without the load by block, which the
    /// cube's label writes after its own knobs, so labels stored before keep their order.
    fn labelled(self) -> Self {
        match self {
            Self::Shuffle(settings) => Self::Shuffle(PlaneShuffleMatmulMicrokernelSettings {
                by_block: false,
                ..settings
            }),
            Self::Fragment(settings) => Self::Fragment(settings),
        }
    }
}

impl CubeShuffleMatmulMicrokernelSettings {
    /// The plane microkernel's default at one read deep, four planes a cube. The cube's step of
    /// `K` is its planes' step times their count, and at the plane default's four reads it would
    /// be 8192 `f16` elements on a wave64 plane, which divides no decode projection's `K`; at one
    /// it is 1024 on wave32 and 2048 on wave64.
    pub const DEFAULT: Self = Self::new(
        CubeShufflePlaneSettings::Shuffle(PlaneShuffleMatmulMicrokernelSettings::ONE_READ),
        4,
    );

    /// The lead against a packed rhs: software planes one read a step, four planes a cube.
    pub const PACKED: Self = Self::new(
        CubeShufflePlaneSettings::Shuffle(PlaneShuffleMatmulMicrokernelSettings::stepping(1, None)),
        4,
    );

    /// `plane` on each of `planes_along_k` planes sharing a run.
    ///
    /// # Panics
    ///
    /// On no planes.
    pub const fn new(plane: CubeShufflePlaneSettings, planes_along_k: usize) -> Self {
        Self {
            plane,
            planes_along_k: NonZeroUsize::new(planes_along_k).unwrap(),
        }
    }

    /// These settings with their software planes loading a packed rhs a scale block at a time
    /// ([`CubeShuffleRhsLoad::ByBlock`]): the planes' own settings say so, and a tensor-core
    /// plane's are unchanged.
    pub const fn by_block(self) -> Self {
        Self {
            plane: self.plane.by_block(),
            ..self
        }
    }

    /// How its software planes load a packed rhs.
    pub fn rhs_load(&self) -> CubeShuffleRhsLoad {
        self.plane.rhs_load()
    }
}

impl CubeShuffleMatmulMicrokernelSettings {
    /// The settings [`CubeShuffleMatmulMicrokernel`] lists
    /// ([`Microkernel::settings`](cubek_std::microkernel::Microkernel::settings)).
    fn listed() -> Vec<Self> {
        use CubeShufflePlaneSettings::Shuffle;
        use PlaneShuffleMatmulMicrokernelSettings as Plane;
        vec![
            Self::DEFAULT,
            Self::new(Shuffle(Plane::TWO_READS), 2),
            Self::new(Shuffle(Plane::ONE_READ_ONE_TRANSACTION), 4),
            Self::new(Shuffle(Plane::ONE_READ_ONE_TRANSACTION), 8),
        ]
    }

    /// As [`CubeShuffleMatmulMicrokernel::packed_settings`].
    fn packed(hw: &Hardware) -> Vec<Self> {
        use CubeShufflePlaneSettings::{Fragment, Shuffle};
        use PlaneShuffleMatmulMicrokernelSettings as Plane;
        let cube = Self::new;
        let fragments = |along_n| {
            Fragment(PlaneFragmentMatmulMicrokernelSettings::windowed(
                along_n,
                CubeShuffleMatmulMicrokernel::WINDOW_STEPS,
            ))
        };
        let mut settings = vec![
            Self::PACKED,
            cube(Shuffle(Plane::stepping(1, None)), 8),
            cube(Shuffle(Plane::stepping(2, Some(2))), 2),
            cube(Shuffle(Plane::stepping(2, Some(2))), 4),
            cube(Shuffle(Plane::stepping(4, None)), 8),
            cube(Shuffle(Plane::stepping(4, Some(2))), 4),
            cube(Shuffle(Plane::stepping(4, Some(2))), 8),
            cube(Shuffle(Plane::stepping(1, None)), 16),
        ];
        if PlaneFragmentMatmulMicrokernel::decodes_on(hw) {
            settings.extend([
                cube(fragments(1), 8),
                cube(fragments(2), 8),
                cube(fragments(1), 4),
                cube(fragments(2), 4),
                cube(fragments(1), 16),
            ]);
        }
        settings
    }
}

impl core::fmt::Display for CubeShuffleMatmulMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        cube_label(
            f,
            &self.plane.labelled(),
            self.planes_along_k,
            self.rhs_load(),
        )
    }
}

/// The label a cube shuffle's settings and the microkernel they size both write: their plane's
/// label, then the cube's own knobs.
fn cube_label(
    f: &mut core::fmt::Formatter<'_>,
    plane: &dyn core::fmt::Display,
    planes_along_k: NonZeroUsize,
    rhs_load: CubeShuffleRhsLoad,
) -> core::fmt::Result {
    write!(f, "{plane} planes_along_k={planes_along_k}")?;
    match rhs_load {
        CubeShuffleRhsLoad::AsStored => Ok(()),
        CubeShuffleRhsLoad::ByBlock => write!(f, " by_block"),
    }
}

impl core::fmt::Display for CubeShufflePlaneSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            CubeShufflePlaneSettings::Shuffle(settings) => settings.fmt(f),
            CubeShufflePlaneSettings::Fragment(settings) => settings.fmt(f),
        }
    }
}

impl CubeShuffleMatmulMicrokernel {
    /// What a row rhs is declined with: its step lies along `N`, so each of a unit's cells is
    /// a vector of the rhs, and the shared accumulator the planes add their partial sums into
    /// takes one element a cell, which the tile DSL does not drain a wider vector into.
    pub const ROW_RHS_UNSUPPORTED: Decline = Decline::Unserved {
        why: "the cube shuffle sums a float rhs in cols only: a row rhs's vectors along `N` do not drain into the shared accumulator's one-element cells",
    };

    /// What a cube of tensor-core planes declines.
    pub const FRAGMENT_DECLINE: &'static str = "the cube shuffle's plane fragment needs the device's 16-bit 16x8x16 manual mma on a 32-unit plane, a packed rhs, columns whole fragments of eight, and K whole windows each unit reads in whole loads";

    /// The settings worth racing against a packed rhs, the lead first. The software planes: the
    /// lead, then counts of planes along `K` from two to sixteen, at one to four reads a step. A
    /// cube's planes split `K` for the few long columns a plane alone would leave the device idle
    /// on, and its units take more columns and fewer rows as the rows grow.
    ///
    /// Then the tensor-core planes, one or two fragments a plane on four, eight and sixteen
    /// planes. None on a device that does not offer the plane's decoding instruction: there they
    /// would only be tried and declined.
    pub fn packed_settings(hw: &Hardware) -> Vec<CubeShuffleMatmulMicrokernelSettings> {
        CubeShuffleMatmulMicrokernelSettings::packed(hw)
    }

    /// This microkernel with its planes meeting as `meet` says: a routine whose cubes reuse their
    /// accumulator box after box meets in slots, which open afresh each box.
    pub fn with_meet(self, meet: CubeMeet) -> Self {
        Self { meet, ..self }
    }

    /// Planes sharing one run of columns, each on its own slice of every step of `K`.
    pub fn planes_along_k(&self) -> NonZeroUsize {
        self.planes_along_k
    }

    /// How its planes add their partial sums into one.
    pub fn meet(&self) -> CubeMeet {
        self.meet
    }

    /// The one of the dimensions `N` is split into that its planes' columns land on.
    pub fn column_dimension(&self) -> Dimension {
        self.plane.column_dimension()
    }

    /// Columns one of its planes covers.
    pub fn columns(&self) -> usize {
        self.plane.columns()
    }

    /// Values of `K` one step of a plane covers, `leaf` its step's box: a unit's slice by the
    /// units sharing a step, over both dimensions a packed rhs's `K` is split into, or a
    /// fragment's depth.
    pub fn step_depth(&self, leaf: &Space) -> usize {
        self.plane.step_depth(leaf)
    }

    /// The plane width its planes are compiled for: a tensor-core plane's is the width its
    /// decoding instruction's lane runs are laid over ([`LaneMap::PLANE_UNITS`]).
    pub fn plane_width(&self) -> usize {
        self.plane.plane_width()
    }

    /// How its planes' units read each input of `item`: as bound in software, the units summing a
    /// packed rhs decoded at `f32`; every packed input dequantized at the element it decodes into
    /// on the tensor cores, a fragment's two operands being one element
    /// ([`MatmulWorkItem::decoding_reads`]).
    pub fn reads(&self, item: &MatmulWorkItem) -> MatmulOperands<MatmulRead> {
        self.plane.reads(item)
    }

    /// The dimension its planes split `K` along: `K` itself, or a packed rhs's scale blocks.
    pub fn split(&self) -> Dimension {
        self.plane.split()
    }

    /// Bytes of shared memory one cube holds over a box of `cells` of the output: the accumulator
    /// over its run, one sum per cell of each copy its planes meet in ([`CubeMeet::copies`]). The
    /// tile DSL sizes that buffer itself, dense over the cube's box of the output at one `sum`
    /// element a cell, which is what this counts; its sizing is not exposed to read.
    pub fn shared_memory(&self, item: &MatmulWorkItem, cells: usize) -> usize {
        self.meet
            .shared_memory(self.planes_along_k.get(), cells, item.sum)
    }

    /// The software matmul its planes' sum opens as; `None` where they hold fragments, whose
    /// instruction the tile layer picks.
    pub(crate) fn software_matmul(&self) -> Option<SoftwareMatmul> {
        self.plane.software_matmul()
    }
}

#[cube]
impl CubeShuffleMatmulMicrokernel {
    /// One cube's run of the output: `c = a · b` over `cube`, its planes each summing their slice
    /// of every step in `EA`, adding their partials into one accumulator in shared memory as
    /// they meet, and the total handed to `dest` at `cube` once the cube has synchronized, so a
    /// half-precision cell rounds once. What `factor` takes out of the operands, nothing for
    /// operands decoded as they are read, is applied as each plane adds its partial. The units
    /// read each operand as `reads` says.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `cube`, and `cube` is a region of its
    ///   [`statement`](MatmulMicrokernel::statement)'s tiling.
    /// - Where its planes meet atomically, the device adds an `EA` atomically in shared memory.
    /// - A cube barrier comes between this call's last read of its accumulator and the next
    ///   write into that shared memory.
    ///
    /// # Guarantees
    ///
    /// - `dest` receives the cube's run at `cube` once, after a cube barrier.
    pub fn matmul<EA: Numeric, D: ServedDestination>(
        &self,
        cube: &Region,
        dest: &D,
        a: &Tile,
        b: &Tile,
        #[comptime] reads: MatmulOperands<MatmulRead>,
    ) {
        cube_shuffle_microkernel::<EA, D>(cube, dest, a, b, self.decisions(), reads)
    }

    /// Its knobs, as one value known before its kernel compiles.
    fn decisions(&self) -> comptime_type!(CubeShuffleMatmulMicrokernel) {
        comptime!(CubeShuffleMatmulMicrokernel {
            plane: self.plane,
            planes_along_k: self.planes_along_k,
            meet: self.meet,
            rhs_load: self.rhs_load,
        })
    }
}

impl CubeShuffleMatmulMicrokernel {
    /// The fewest planes a cube holds: a run one plane owns is the plane routine's.
    const FEWEST_PLANES: usize = 2;

    /// Steps of `K` a tensor-core plane's window holds: eight of the decoding instruction's, so
    /// each unit's run of it is thirty-two values, sixteen bytes of codes, and a tile of tile
    /// order's depth.
    const WINDOW_STEPS: usize = 8;

    /// The cubes of software planes `settings` names, for a col float rhs or a packed one.
    /// Against a packed rhs the planes are capped at the turns its plane's units take
    /// ([`PlaneShuffleMatmulMicrokernel::turns`]), and a plane whose units take no turns, or too few
    /// for two planes, is not offered.
    fn shuffle_cubes(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &PlaneShuffleMatmulMicrokernelSettings,
        target: usize,
    ) -> impl Iterator<Item = Self> {
        let col_weight = item.layouts.rhs == MatmulLayout::Col;
        let meet = CubeMeet::of(hw, item.sum);
        let rhs_load = CubeShuffleRhsLoad::of(settings);
        let planes = PlaneShuffleMatmulMicrokernel::admits(item)
            .is_ok()
            .then(|| PlaneShuffleMatmulMicrokernel::candidates(hw, item, settings));
        planes.into_iter().flatten().filter_map(move |plane| {
            let planes = match plane.blocks() {
                None => col_weight.then_some(target)?,
                Some(_) => target.min(plane.turns()?),
            };
            NonZeroUsize::new(planes)
                .filter(|planes| planes.get() >= Self::FEWEST_PLANES)
                .map(|planes_along_k| Self {
                    plane: CubeShufflePlaneDispatch::Shuffle(plane),
                    planes_along_k,
                    meet,
                    rhs_load,
                })
        })
    }

    /// The cubes of tensor-core planes `settings` names, against a packed rhs its plane
    /// admits, the planes capped at the windows of `K` it takes.
    fn fragment_cubes(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &PlaneFragmentMatmulMicrokernelSettings,
        target: usize,
    ) -> impl Iterator<Item = Self> {
        let meet = CubeMeet::of(hw, item.sum);
        let planes = PlaneFragmentMatmulMicrokernel::admits(item)
            .is_ok()
            .then(|| PlaneFragmentMatmulMicrokernel::candidates(hw, item, settings));
        planes.into_iter().flatten().filter_map(move |plane| {
            let windows = item.blocks?.k / plane.tile_extent(plane.dimensions().k);
            Some(Self {
                plane: CubeShufflePlaneDispatch::Fragment(plane),
                planes_along_k: NonZeroUsize::new(target.min(windows))?,
                meet,
                rhs_load: CubeShuffleRhsLoad::AsStored,
            })
        })
    }
}

impl CubeShufflePlaneDispatch {
    /// The levels of one plane's steps through `K`.
    fn step_levels(&self) -> Levels {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => plane.step_levels(),
            CubeShufflePlaneDispatch::Fragment(plane) => plane.step_levels(),
        }
        .expect("candidates hold a plane whose steps walk K")
    }

    /// The one of the dimensions `N` is split into that the plane's columns land on.
    fn column_dimension(&self) -> Dimension {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => plane.column_cut().0,
            CubeShufflePlaneDispatch::Fragment(plane) => plane.dimensions().n,
        }
    }

    /// Columns one plane covers.
    fn columns(&self) -> usize {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => plane.columns(),
            CubeShufflePlaneDispatch::Fragment(plane) => plane.tile_extent(plane.dimensions().n),
        }
    }

    /// Values of `K` one step of the plane covers, `leaf` its step's box: a unit's slice by the
    /// units sharing a step, over both dimensions a packed rhs's `K` is split into, or a fragment's
    /// depth.
    fn step_depth(&self, leaf: &Space) -> usize {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => shuffle_step_depth(plane, leaf),
            CubeShufflePlaneDispatch::Fragment(plane) => plane.tile_extent(plane.dimensions().k),
        }
    }

    /// The plane width the plane is compiled for: the tensor-core plane's, the width its decoding
    /// instruction's lane runs are laid over ([`LaneMap::PLANE_UNITS`]).
    fn plane_width(&self) -> usize {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => plane.plane_width(),
            CubeShufflePlaneDispatch::Fragment(_) => LaneMap::PLANE_UNITS,
        }
    }

    /// The software matmul the plane's sum opens as; `None` where it holds fragments, whose
    /// instruction the tile layer picks.
    fn software_matmul(&self) -> Option<SoftwareMatmul> {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => Some(plane.software_matmul()),
            CubeShufflePlaneDispatch::Fragment(_) => None,
        }
    }

    /// How the plane's units read each input: as bound in software, the units summing a packed
    /// rhs decoded at `f32`; every packed input dequantized at the element it decodes into on
    /// the tensor cores, a fragment's two operands being one element
    /// ([`MatmulWorkItem::decoding_reads`]).
    fn reads(&self, item: &MatmulWorkItem) -> MatmulOperands<MatmulRead> {
        match self {
            CubeShufflePlaneDispatch::Shuffle(_) => MatmulOperands::AS_BOUND,
            CubeShufflePlaneDispatch::Fragment(_) => item.decoding_reads(),
        }
    }
}

impl CubeShufflePlaneDispatch {
    /// The dimension the planes split `K` along: `K` itself, or a packed rhs's scale blocks.
    fn split(&self) -> Dimension {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => match plane.blocks() {
                None => plane.dimensions().k,
                Some(_) => blocked(K).0,
            },
            CubeShufflePlaneDispatch::Fragment(_) => blocked(K).0,
        }
    }

    /// The statement of a cube whose `planes` planes run this plane, split along
    /// [`split`](Self::split): software planes take the steps in turns, tensor-core planes each a
    /// contiguous run ([`MatmulMicrokernel::statement`]).
    fn statement(&self, planes: usize) -> MatmulStatement {
        let split = self.split();
        let levels = self.step_levels().planes_across(split, planes);
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => {
                shuffle_statement(plane, levels.interleaved(split))
            }
            CubeShufflePlaneDispatch::Fragment(plane) => MatmulStatement {
                outer_scale: plane.statement().outer_scale,
                planned_space: plane.blocks(),
                ..MatmulStatement::new(levels, MatmulOperands::all(BindingOrder::Stated))
            },
        }
    }

    /// What the plane asks of the operands' widths ([`Microkernel::vectorize`]).
    fn vectorize(&self, vectorization: &mut Vectorization<MatmulOperand>) {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => {
                shuffle_vectors(plane).for_each(|requirement| vectorization.require(requirement))
            }
            CubeShufflePlaneDispatch::Fragment(plane) => plane.vectorize(&(), vectorization),
        }
    }

    /// The plane's estimate of the work ([`Microkernel::estimate`]).
    fn estimate(&self, item: &MatmulWorkItem, planes: CubePlanes, estimate: &mut KernelEstimate) {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => plane.estimate(item, &(), planes, estimate),
            CubeShufflePlaneDispatch::Fragment(plane) => {
                plane.estimate(item, &(), planes, estimate)
            }
        }
    }
}

/// Values of `K` one step of a software plane covers, `leaf` its step's box: a unit's slice by the
/// units sharing a step, over both dimensions a packed rhs's `K` is split into.
fn shuffle_step_depth(plane: &PlaneShuffleMatmulMicrokernel, leaf: &Space) -> usize {
    let (blocks, inside) = blocked(K);
    let depth = match plane.blocks() {
        None => leaf.extent(plane.dimensions().k),
        Some(_) => leaf.extent(blocks) * leaf.extent(inside),
    };
    depth * plane.units_along_k()
}

/// The statement of a cube of software planes tiled as `tiling`: their orders, outer scale and
/// planned space, the rest a statement's own.
fn shuffle_statement(plane: &PlaneShuffleMatmulMicrokernel, tiling: Levels) -> MatmulStatement {
    let statement = plane.statement();
    MatmulStatement {
        outer_scale: statement.outer_scale,
        planned_space: statement.planned_space,
        ..MatmulStatement::new(tiling, statement.orders)
    }
}

/// What a cube of software planes asks of the operands' widths: each input's step as the plane
/// reads it, a col rhs's merged with the lhs's a vector of each at a time, and the output one
/// element at a time, copied out of the accumulator's atomics. Nothing against a packed rhs,
/// whose packing sets every width.
fn shuffle_vectors(
    plane: &PlaneShuffleMatmulMicrokernel,
) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> {
    let orders = plane.statement().orders;
    let steps = MatmulOperand::INPUTS.map(|operand| VectorRequirement::Access {
        operand,
        elements: plane.leaf_extent(orders.innermost(operand)),
    });
    let merged = [
        VectorRequirement::Together {
            operand: MatmulOperand::Rhs,
            with: MatmulOperand::Lhs,
        },
        VectorRequirement::Elementwise {
            operand: MatmulOperand::Out,
        },
    ];
    let float = plane
        .blocks()
        .is_none()
        .then_some(steps.into_iter().chain(merged));
    float.into_iter().flatten()
}

/// Whether a cube shuffle admits `item` ([`Microkernel::admits`]): of a float rhs on matmul's own
/// dimensions and in cols, or of a packed rhs on its block-split space, either way its words lie,
/// which one of its planes admits.
fn admits_item(item: &MatmulWorkItem) -> Result<(), Decline> {
    let None = item.blocks else {
        let shuffle = PlaneShuffleMatmulMicrokernel::admits(item);
        return match PlaneFragmentMatmulMicrokernel::admits(item) {
            Ok(()) => Ok(()),
            Err(_) => shuffle,
        };
    };
    MatmulCubeSpace::admits(item)?;
    PlaneShuffleMatmulMicrokernel::admits(item)?;
    match item.layouts.rhs {
        MatmulLayout::Row => Err(CubeShuffleMatmulMicrokernel::ROW_RHS_UNSUPPORTED),
        MatmulLayout::Col | MatmulLayout::Strided => Ok(()),
    }
}

impl core::fmt::Display for CubeShufflePlaneDispatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => plane.fmt(f),
            CubeShufflePlaneDispatch::Fragment(plane) => plane.fmt(f),
        }
    }
}

impl Microkernel for CubeShuffleMatmulMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = CubeShuffleMatmulMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the cube shuffle needs a plane width the device commits to, and against a packed rhs one whose scales group K and two turns of K or more for its planes";

    /// Never one plane: a run one plane owns is the plane routine's. Every setting's step of `K`,
    /// its planes' step times their count, divides a decode projection's `K` (2048, 6144) on a
    /// wave32 plane and on a wave64 one: the default, one column one read deep across four planes;
    /// two reads deep across two, the same step of `K` in longer runs; and a transaction's worth of
    /// units beside more columns a cube, with four planes along `K` and eight. Against a packed
    /// rhs a routine races [`packed_settings`](Self::packed_settings).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::listed()
    }

    /// Its planes' items: of a float rhs on matmul's own dimensions and in cols
    /// ([`ROW_RHS_UNSUPPORTED`](Self::ROW_RHS_UNSUPPORTED)), or of a packed rhs on its
    /// block-split space, either way its words lie, which one of its planes admits.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        admits_item(item)
    }

    /// Why a setting's cubes come back empty: its plane's reason.
    fn decline(settings: &Self::Settings) -> &'static str {
        match settings.plane {
            CubeShufflePlaneSettings::Shuffle(_) => Self::DECLINE,
            CubeShufflePlaneSettings::Fragment(_) => Self::FRAGMENT_DECLINE,
        }
    }

    /// Its plane microkernel's at the settings' plane count, its planes meeting as `hw`'s cubes
    /// do ([`CubeMeet::of`]).
    fn candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let target = settings.planes_along_k.get();
        let (shuffle, fragment) = match &settings.plane {
            CubeShufflePlaneSettings::Shuffle(plane) => {
                (Some(Self::shuffle_cubes(hw, item, plane, target)), None)
            }
            CubeShufflePlaneSettings::Fragment(plane) => {
                (None, Some(Self::fragment_cubes(hw, item, plane, target)))
            }
        };
        shuffle
            .into_iter()
            .flatten()
            .chain(fragment.into_iter().flatten())
    }

    /// Its planes read as the plane microkernel's: a col rhs's step down `K`, merged with the
    /// lhs's a vector of each at a time. The cube copies the output out of the accumulator's
    /// atomics one element at a time.
    ///
    /// Nothing against a packed rhs under software planes: every width follows from its
    /// packing. A tensor-core plane states its own.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<MatmulOperand>) {
        self.plane.vectorize(vectorization);
    }

    /// Its planes' microkernel, for the work. The reads and the drain are its routine's to count,
    /// which places its cubes.
    fn estimate(
        &self,
        item: &MatmulWorkItem,
        _: &(),
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.plane.estimate(item, planes, estimate);
    }
}

/// Its planes' microkernel, and how many share a run.
impl core::fmt::Display for CubeShuffleMatmulMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        cube_label(f, &self.plane, self.planes_along_k, self.rhs_load)
    }
}

impl MatmulMicrokernel for CubeShuffleMatmulMicrokernel {
    /// Its tiling is the levels inside one cube's run, which a routine states the cubes around:
    /// its planes' steps through all of `K`, split between the planes along
    /// [`split`](Self::split). Software planes take the steps in turns, plane `p` the steps `p`,
    /// `p + P`, `p + 2P`…, so the cube reads `P` neighbouring steps at once, one run of memory
    /// where the rhs lays its steps of `K` one after another, and the planes need not divide them.
    /// Tensor-core planes take each a contiguous run: they split `K` in windows sized for one.
    ///
    /// Its orders are its planes': a float rhs's as the plane shuffle binds it, a packed rhs's
    /// words over the dimensions the product names. Its outer scale and planned space are its
    /// planes'.
    fn statement(&self) -> MatmulStatement {
        self.plane.statement(self.planes_along_k.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{MatmulDestination, MatmulDimensions, MatmulReading, MatmulRows};
    use cubecl::ir::{ElemType, FloatKind, IntKind};
    use cubek_std::devices;
    use cubek_std::microkernel::OperandSource;

    /// The planes meet by atomics only where the device adds the sum's own element atomically in
    /// shared memory: an `i32` sum on a device that adds only `f32` there meets in slots.
    #[test]
    fn the_planes_meet_by_atomics_only_where_the_sum_adds_atomically() {
        let hw = devices::h100();
        assert_eq!(
            CubeMeet::of(&hw, ElemType::Float(FloatKind::F32)),
            CubeMeet::Atomic
        );
        assert_eq!(
            CubeMeet::of(&hw, ElemType::Int(IntKind::I32)),
            CubeMeet::InSlots
        );
    }

    /// The tensor-core plane's packed settings are listed only where the device offers its
    /// decoding instruction: elsewhere they would only be tried and declined.
    #[test]
    fn tensor_core_planes_only_where_the_instruction_is_offered() {
        for hw in [
            devices::strix_halo(),
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
            devices::cdna_wave64(),
            devices::m2_pro(),
            devices::cpu_12(),
        ] {
            let fragments = CubeShuffleMatmulMicrokernel::packed_settings(&hw)
                .into_iter()
                .any(|settings| matches!(settings.plane, CubeShufflePlaneSettings::Fragment(_)));
            assert_eq!(
                fragments,
                PlaneFragmentMatmulMicrokernel::decodes_on(&hw),
                "{hw:?}"
            );
        }
    }

    /// Software planes take the steps of `K` in turns, and their levels build: the interleaving is
    /// the planes', over the split they share.
    #[test]
    fn software_planes_take_k_in_turns() {
        let f16 = ElemType::Float(FloatKind::F16);
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            sum: ElemType::Float(FloatKind::F32),
            layouts: MatmulOperands {
                rhs: MatmulLayout::Col,
                ..MatmulOperands::all(MatmulLayout::Row)
            },
            blocks: None,
            rows: MatmulRows::Whole(1),
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let hw = devices::m2_pro();
        let settings = CubeShuffleMatmulMicrokernelSettings::DEFAULT;
        let cubes: Vec<_> =
            CubeShuffleMatmulMicrokernel::candidates(&hw, &item, &settings).collect();
        assert!(!cubes.is_empty());
        for cube in cubes {
            assert!(!cube.statement().tiling.build().is_empty(), "{cube}");
        }
    }
}
