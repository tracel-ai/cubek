use super::microkernel::CubeShuffleMatmulResolved;
use crate::matmul::cube::MatmulCubeSpace;
use crate::matmul::plane::{
    PlaneFragmentDecoding, PlaneFragmentMatmulMicrokernel, PlaneFragmentMatmulMicrokernelSettings,
    PlaneFragmentRowsAlong, PlaneShuffleMatmulMicrokernel, PlaneShuffleMatmulMicrokernelSettings,
};
use crate::matmul::{
    MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRead, MatmulRows,
    MatmulStatement, MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type};
use cubecl::tile::launch::{CopyEngine, Decline, VectorRequirement, Vectorization};
use cubecl::tile::{Dimension, LaneMap, Levels, SoftwareMatmul, Space};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::matmul_dimensions::{K, S, blocked};
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};
use cubek_std::selector::divisor_at_most;

/// Every row of a run of the output's columns, owned by one cube: its planes each run their plane
/// microkernel's step on their own slice of every step of `K`, and add their partial sums into
/// one accumulator in shared memory, as the device lets them meet ([`CubeMeet`]).
///
/// What a product whose columns give too few runs to fill the device with planes wants: each run
/// gets a cube's planes rather than one. Its planes run the software plane shuffle, whose units
/// sum their slice in registers, or, against a packed rhs, the tensor-core plane fragment, which
/// contracts fragments over windows of `K`, decoding the rhs as each fragment loads.
///
/// Against a float col rhs, each unit's cell is a scalar sum reduced down `K` and its planes meet
/// atomically where the device adds the sum's element atomically in shared memory, or in slots
/// otherwise. Against a float row rhs, a unit's step lies along `N` in vectors, so its planes
/// always meet in slots ([`CubeMeet::InSlots`]) and drain the output in vectors along `N`.
///
/// Against a packed rhs its planes split `K`'s scale blocks, each taking whole turns of its
/// plane's units, or whole windows of its fragments, so no two planes share a block's scale. A
/// unit's cell is then a read of the rhs's values along `K` whichever way its words lie, merged
/// on drain as a col rhs's is, so a packed rhs in rows sums too.
///
/// Atomic adds land in no fixed order, and `f32` addition does not associate, so two launches on
/// the same operands may differ in the last bits of a cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleMatmulMicrokernel {
    /// What each of its planes runs on its slice of a step.
    plane: CubeShufflePlaneDispatch,
    /// Planes sharing one run of columns, each on its own slice of every step of `K`.
    planes_along_k: NonZeroUsize,
    /// How its planes add their partial sums into one.
    meet: CubeMeet,
    /// How its software planes load a packed rhs, which only its label reads.
    rhs_load: CubeShuffleRhsLoad,
}

/// The plane microkernel a cube shuffle's planes run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
    /// Every plane adds its partial atomically, in no fixed order: where the device adds the sum's
    /// element atomically in shared memory ([`of`](CubeMeet::of)).
    Atomic,
    /// Every plane lands its partial in a copy of the box of its own at once, the cube
    /// synchronizes once, and the output adds the copies in plane order: wherever else.
    InSlots,
}

impl CubeMeet {
    /// Maximum shared-memory bytes per-plane slots may claim before defaulting to shared atomics.
    pub const MAX_SMALL_BOX_SLOT_BYTES: usize = 16384;

    /// How `hw`'s cubes meet summing in `sum`: atomically where it adds a `sum` atomically in
    /// shared memory.
    pub fn of(hw: &Hardware, sum: ElemType) -> Self {
        let usage = hw.properties.shared_atomic_type_usage(Type::atomic(sum));
        match usage.contains(AtomicUsage::Add) {
            true => CubeMeet::Atomic,
            false => CubeMeet::InSlots,
        }
    }

    /// How `hw`'s cubes meet summing in `sum` over a box of `cells` across `planes` planes:
    /// in per-plane slots when the slots fit within [`MAX_SMALL_BOX_SLOT_BYTES`](Self::MAX_SMALL_BOX_SLOT_BYTES)
    /// and one quarter of `hw`'s shared memory budget, avoiding atomic contention and preserving
    /// deterministic reduction order; otherwise as [`of`](Self::of) decides.
    pub fn for_box(hw: &Hardware, sum: ElemType, planes: usize, cells: usize) -> Self {
        let slot_bytes = Self::InSlots.shared_memory(planes, cells, sum);
        if slot_bytes <= Self::MAX_SMALL_BOX_SLOT_BYTES
            && slot_bytes <= hw.shared_memory_budget() / 4
        {
            CubeMeet::InSlots
        } else {
            Self::of(hw, sum)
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
    /// Explicit word vector count for a tile-ordered packed rhs
    /// ([`Operand::by_load`](cubek_std::layout::stored::Operand::by_load)), e.g. `4` for 128-bit
    /// two-block loads along `K`.
    ByLoad(NonZeroUsize),
}

impl CubeShuffleRhsLoad {
    /// The load software planes sized by `settings` take.
    fn of(settings: &PlaneShuffleMatmulMicrokernelSettings) -> Self {
        match (settings.by_block, settings.load_word_count) {
            (true, _) => Self::ByBlock,
            (false, Some(words)) => Self::ByLoad(words),
            (false, None) => Self::AsStored,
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

    /// These settings as a cube's label names its plane: without the load override, which the
    /// cube's label writes after its own knobs, so labels stored before keep their order.
    fn labelled(self) -> Self {
        match self {
            Self::Shuffle(settings) => Self::Shuffle(PlaneShuffleMatmulMicrokernelSettings {
                by_block: false,
                load_word_count: None,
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

    /// `planes_along_k` tensor-core planes of `along_m` by `along_n` fragments each, `depth`
    /// steps of `K` deep, with the instruction's rows laid along `rows_along`.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn fragments_grid(
        along_m: usize,
        along_n: usize,
        depth: usize,
        planes_along_k: usize,
        rows_along: PlaneFragmentRowsAlong,
    ) -> Self {
        Self::new(
            CubeShufflePlaneSettings::Fragment(
                PlaneFragmentMatmulMicrokernelSettings::windowed_grid(along_m, along_n, depth)
                    .rows_along(rows_along),
            ),
            planes_along_k,
        )
    }

    /// `planes_along_k` tensor-core planes of `along_n` fragments each and one along `m`, at
    /// `WINDOW_STEPS` deep, with the instruction's rows laid along `rows_along`.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn fragments(
        along_n: usize,
        planes_along_k: usize,
        rows_along: PlaneFragmentRowsAlong,
    ) -> Self {
        Self::fragments_grid(
            1,
            along_n,
            CubeShuffleMatmulMicrokernel::WINDOW_STEPS,
            planes_along_k,
            rows_along,
        )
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

    /// The settings worth racing against a packed rhs, the lead first. The software planes: the
    /// lead, then counts of planes along `K` from two to sixteen, at one to four reads a step. A
    /// cube's planes split `K` for the few long columns a plane alone would leave the device idle
    /// on, and its units take more columns and fewer rows as the rows grow.
    ///
    /// Then the tensor-core planes, single- and multi-row fragment grids on four, eight and sixteen
    /// planes, with instruction rows laid along `m` and along `n`. None on a device that does not
    /// offer the plane's decoding instruction: there they would only be tried and declined.
    pub fn packed(hw: &Hardware) -> Vec<Self> {
        use CubeShufflePlaneSettings::Shuffle;
        use PlaneShuffleMatmulMicrokernelSettings as Plane;
        let cube = Self::new;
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
        match PlaneFragmentMatmulMicrokernel::decoding_on(hw) {
            PlaneFragmentDecoding::EachCodeOnce => settings.extend(Self::packed_fragments()),
            // A device decoding each code repeated stores its packed weights block by block,
            // which a fragment plane declines: its cubes would race only declines.
            PlaneFragmentDecoding::EachCodeRepeated | PlaneFragmentDecoding::Unoffered => {}
        }
        settings
    }
}

impl CubeShuffleMatmulMicrokernelSettings {
    /// The tensor-core fragment settings raced on devices that decode each code once: single-row
    /// grids first, then multi-row grids along `m` and `n` at full and half window depths.
    fn packed_fragments() -> impl Iterator<Item = Self> {
        use PlaneFragmentRowsAlong as Rows;
        let full_window = CubeShuffleMatmulMicrokernel::WINDOW_STEPS;
        let half_window = full_window / 2;
        [
            // Single-fragment along M (exact existing order).
            (1, 1, full_window, 8, Rows::M),
            (1, 2, full_window, 8, Rows::M),
            (1, 1, full_window, 4, Rows::M),
            (1, 2, full_window, 4, Rows::M),
            (1, 1, full_window, 16, Rows::M),
            (1, 1, full_window, 8, Rows::N),
            (1, 2, full_window, 8, Rows::N),
            (1, 1, full_window, 4, Rows::N),
            (1, 2, full_window, 4, Rows::N),
            (1, 1, full_window, 16, Rows::N),
            (1, 2, full_window, 16, Rows::N),
            // Multi-row Rows::M (along_m = 2, M = 17..=32), full window.
            (2, 1, full_window, 8, Rows::M),
            (2, 2, full_window, 8, Rows::M),
            (2, 1, full_window, 4, Rows::M),
            (2, 2, full_window, 4, Rows::M),
            (2, 1, full_window, 16, Rows::M),
            (2, 2, full_window, 16, Rows::M),
            // Multi-row Rows::M (along_m = 2, M = 17..=32), half window for occupancy.
            (2, 1, half_window, 8, Rows::M),
            (2, 2, half_window, 8, Rows::M),
            (2, 1, half_window, 4, Rows::M),
            (2, 2, half_window, 4, Rows::M),
            // Multi-row Rows::N (along_m = 2, M = 9..=16).
            (2, 1, full_window, 8, Rows::N),
            (2, 2, full_window, 8, Rows::N),
            (2, 1, full_window, 4, Rows::N),
            (2, 1, full_window, 16, Rows::N),
            // Multi-row Rows::N (along_m = 4, M = 17..=32).
            (4, 1, full_window, 8, Rows::N),
            (4, 1, full_window, 4, Rows::N),
            (4, 1, half_window, 8, Rows::N),
            (4, 1, half_window, 4, Rows::N),
            // Single-fragment Rows::M half-window (depth = 4, K_step = 64).
            (1, 1, half_window, 8, Rows::M),
            (1, 2, half_window, 8, Rows::M),
            (1, 1, half_window, 16, Rows::M),
            (1, 2, half_window, 16, Rows::M),
            (1, 1, half_window, 4, Rows::M),
            // Five-plane K splits (exact divisor of 40 windows at K = 5120).
            (1, 1, full_window, 5, Rows::M),
            (1, 2, full_window, 5, Rows::M),
            (2, 1, full_window, 5, Rows::M),
            // Wide along_n = 4 (32 columns per cube) for wide N projections.
            (1, 4, full_window, 8, Rows::M),
            (2, 4, full_window, 8, Rows::M),
            (1, 4, full_window, 4, Rows::M),
            (2, 4, full_window, 4, Rows::M),
            (1, 4, full_window, 2, Rows::M),
            (2, 4, full_window, 2, Rows::M),
            // Low-K-plane and half-window grids for high-occupancy dual-role / wide-N projections.
            (1, 2, full_window, 2, Rows::M),
            (1, 2, half_window, 2, Rows::M),
            (1, 4, half_window, 2, Rows::M),
            (2, 2, full_window, 2, Rows::M),
            (2, 2, half_window, 2, Rows::M),
            (2, 4, half_window, 4, Rows::M),
            (2, 4, half_window, 2, Rows::M),
            // Wide Rows::N (along_n = 2 -> 32 columns per cube) at M = 9..=32 with low K-plane
            // counts for reduced LHS rereads and smaller SmemSlots footprints.
            (2, 2, full_window, 4, Rows::N),
            (2, 2, full_window, 2, Rows::N),
            (4, 2, full_window, 4, Rows::N),
            (4, 2, full_window, 2, Rows::N),
        ]
        .into_iter()
        .map(|(along_m, along_n, depth, planes, rows_along)| {
            Self::fragments_grid(along_m, along_n, depth, planes, rows_along)
        })
    }

    /// The settings [`CubeShuffleMatmulMicrokernel`] lists
    /// ([`Microkernel::settings`](cubek_std::microkernel::Microkernel::settings)).
    fn listed() -> Vec<Self> {
        use CubeShufflePlaneSettings::Shuffle;
        use PlaneShuffleMatmulMicrokernelSettings as Plane;
        vec![
            Self::DEFAULT,
            Self::new(Shuffle(Plane::ONE_READ), 8),
            Self::new(Shuffle(Plane::TWO_READS), 2),
            Self::new(Shuffle(Plane::ONE_READ_ONE_TRANSACTION), 4),
            Self::new(Shuffle(Plane::ONE_READ_ONE_TRANSACTION), 8),
        ]
    }

    /// Why the cubes these settings name come back empty: their plane's reason
    /// ([`Microkernel::decline`]).
    fn decline(&self) -> &'static str {
        match self.plane {
            CubeShufflePlaneSettings::Shuffle(_) => CubeShuffleMatmulMicrokernel::DECLINE,
            CubeShufflePlaneSettings::Fragment(_) => CubeShuffleMatmulMicrokernel::FRAGMENT_DECLINE,
        }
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
        CubeShuffleRhsLoad::ByLoad(words) => write!(f, " load_words={words}"),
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
    /// This microkernel with its planes meeting as `meet` says: a routine whose cubes reuse their
    /// accumulator box after box meets in slots, which open afresh each box.
    ///
    /// # Assumptions
    ///
    /// [`CubeMeet::Atomic`] requires a non-row-major float rhs (or a packed rhs) and hardware
    /// shared-memory atomic add support for the accumulator element.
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

    /// The dimension its planes' matrix instruction lays its rows along;
    /// [`PlaneFragmentRowsAlong::M`] for software planes.
    pub fn rows_along(&self) -> PlaneFragmentRowsAlong {
        self.plane.rows_along()
    }

    /// The one of the dimensions `N` is split into that its planes' columns land on.
    pub fn column_dimension(&self) -> Dimension {
        self.plane.column_dimension()
    }

    /// The row dimension a cube's box cuts when tensor-core planes hold multiple fragments along
    /// `m`, so the cube's box spans the full fragment grid's rows; `None` when one fragment or a
    /// software plane holds every row whole.
    pub fn row_dimension(&self) -> Option<Dimension> {
        self.plane.row_dimension()
    }

    /// Columns one of its planes covers (per unit for software planes; the full fragment grid
    /// width for tensor-core planes).
    pub fn columns(&self) -> usize {
        self.plane.columns()
    }

    /// Total output columns one cube's box covers: all groups side by side along `N` for software
    /// planes, and the fragment grid width for tensor-core planes.
    pub fn box_columns(&self) -> usize {
        self.plane.box_columns()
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

    /// Bytes of shared memory one cube holds over a box of `cells` of the output: the accumulator
    /// over its run, one sum per cell of each copy its planes meet in ([`CubeMeet::copies`]). The
    /// tile DSL sizes that buffer itself, dense over the cube's box of the output at one `sum`
    /// element a cell, which is what this counts; its sizing is not exposed to read.
    pub fn shared_memory(&self, item: &MatmulWorkItem, cells: usize) -> usize {
        self.meet
            .shared_memory(self.planes_along_k.get(), cells, item.sum)
    }

    /// Bytes of shared memory one cube holds over a box of `cells` when its reduced output is
    /// handed on at `out_elem` in lines `out_width` wide: identical to
    /// [`shared_memory`](Self::shared_memory) for atomic meets or scalar widths, and adding the
    /// aligned staging box (plus a packed copy when the device cannot re-view the box directly at
    /// `out_width`) when planes meet in slots and hand on vectorized lines.
    pub fn shared_memory_for_output(
        &self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        cells: usize,
        out_elem: ElemType,
        out_width: usize,
    ) -> usize {
        let base = self.shared_memory(item, cells);
        if self.meet != CubeMeet::InSlots || out_width <= 1 {
            return base;
        }
        let elem_bytes = out_elem.size();
        let staged = cells * elem_bytes + CopyEngine::TMA_STAGE_ALIGNMENT;
        let box_columns = self.box_columns();
        let can_reinterpret = hw.properties.features.memory_reinterpret
            && (hw.properties.features.alignment || hw.properties.features.unaligned_io);
        let widened_width = if can_reinterpret {
            hw.properties
                .io_optimized_vector_sizes(elem_bytes)
                .find(|&width| width > 1 && box_columns.is_multiple_of(width))
                .unwrap_or(1)
        } else {
            1
        };
        let packed = if widened_width == out_width {
            0
        } else {
            cells * elem_bytes
        };
        base + staged + packed
    }

    /// Bytes of shared memory one cube holds over a box of `cells` per role across `roles` column
    /// roles: identical to [`shared_memory`](Self::shared_memory) for a single role, and adding
    /// the whole-box output staging buffer (`roles * cells` output elements plus
    /// [`CopyEngine::TMA_STAGE_ALIGNMENT`]) when multiple roles are staged for a region consumer.
    pub fn shared_memory_for_roles(
        &self,
        item: &MatmulWorkItem,
        cells: usize,
        roles: usize,
    ) -> usize {
        let accumulator = self.shared_memory(item, cells);
        match roles {
            1 => accumulator,
            roles => {
                accumulator
                    + roles * cells * item.elements.out.size()
                    + CopyEngine::TMA_STAGE_ALIGNMENT
            }
        }
    }

    /// Its tiling and operand statement over `roles` column roles: identical to
    /// [`MatmulMicrokernel::statement`] when `roles == 1`, and wrapping its plane level in a walk
    /// of `roles` along [`S`] when `roles > 1` so one cube computes each role in turn into a
    /// shared-memory box.
    pub fn statement_for_roles(&self, roles: usize) -> MatmulStatement {
        self.plane.statement(self.planes_along_k.get(), roles)
    }

    /// Its tiling and operand statement for cross-cube K-sharing (`Walk::portion` / `LastArrival`):
    /// tensor-core fragment planes laid side by side along each cube K-step under a `Coverage::Walk`
    /// over `KB`, leaving `m` open so the enclosing shared cube level cuts both `[m, n]`. `None`
    /// for software planes or float rhs.
    pub fn statement_for_shared_k(&self) -> Option<MatmulStatement> {
        let CubeShufflePlaneDispatch::Fragment(plane) = &self.plane else {
            return None;
        };
        let split = self.split();
        let levels = plane
            .step_levels_open_rows()?
            .planes(&[(split, self.planes_along_k.get())])
            .walk_every(&[split]);
        Some(MatmulStatement {
            outer_scale: plane.statement().outer_scale,
            planned_space: plane.blocks(),
            ..MatmulStatement::new(levels, MatmulOperands::all(BindingOrder::Stated))
        })
    }

    /// Scale blocks along `K` covered by one shared cube K-step (`window_blocks * planes_along_k`),
    /// or `None` when the microkernel is not a packed tensor-core fragment plane.
    pub fn cube_k_step_blocks(&self) -> Option<usize> {
        let CubeShufflePlaneDispatch::Fragment(plane) = &self.plane else {
            return None;
        };
        let _ = plane.blocks()?;
        Some(plane.tile_extent(plane.dimensions().k) * self.planes_along_k.get())
    }

    /// It as its kernel runs it for a single role: only what its device body reads, so its kernel
    /// compiles once for every product it serves alike, whatever the rows.
    pub fn resolved(&self) -> CubeShuffleMatmulResolved {
        self.resolved_for_roles(1)
    }

    /// It as its kernel runs it over `roles` column roles: only what its device body reads.
    pub fn resolved_for_roles(&self, roles: usize) -> CubeShuffleMatmulResolved {
        CubeShuffleMatmulResolved::new(self, roles)
    }
}

impl CubeShuffleMatmulMicrokernel {
    /// What a cube of tensor-core planes declines.
    pub(crate) const FRAGMENT_DECLINE: &'static str =
        "the cube shuffle's fragment planes need a manual mma and extents they cover whole";

    /// What a packed rhs beside more rows than a plane holds whole is declined with.
    pub const PACKED_ROWS_OUT_OF_RANGE: Decline = Decline::ShapeUnserved {
        why: "against a packed rhs these planes hold every row whole, at most 8",
    };

    /// What a tensor-core cube declines a float rhs with.
    pub const FRAGMENT_READS_PACKED: Decline = Decline::InputUnserved {
        why: "the cube shuffle's plane fragment reads a packed rhs, and this one is float",
    };

    /// What a tensor-core cube declines a device without its decoding instruction with.
    pub const FRAGMENT_UNDECODED: Decline = Decline::DeviceLacks {
        why: "the cube shuffle's plane fragment needs the device's 16-bit 16x8x16 manual mma on a \
              32-unit plane",
    };

    /// What a tensor-core cube declines extents its windows do not close with.
    pub const FRAGMENT_UNWHOLE: Decline = Decline::ShapeUnserved {
        why: "columns are not whole eights, or K not whole windows of whole loads",
    };

    /// Why a tensor-core cube comes back empty for `item` on `hw`.
    fn fragment_refusal(hw: &Hardware, item: &MatmulWorkItem) -> Decline {
        if item.blocks.is_none() {
            return Self::FRAGMENT_READS_PACKED;
        }
        if let Err(declined) = PlaneFragmentMatmulMicrokernel::admits(item) {
            return declined;
        }
        match PlaneFragmentMatmulMicrokernel::decodes(hw, item.elements.lhs, item.sum) {
            true => Self::FRAGMENT_UNWHOLE,
            false => Self::FRAGMENT_UNDECODED,
        }
    }

    /// Why a cube of software planes comes back empty for `item` on `hw`: rows past what they
    /// hold only reach here beside a packed rhs the fragment planes admit.
    fn shuffle_refusal(hw: &Hardware, item: &MatmulWorkItem) -> Decline {
        let rows_past = PlaneShuffleMatmulMicrokernel::admits(item)
            == Err(PlaneShuffleMatmulMicrokernel::ROWS_OUT_OF_RANGE);
        match (rows_past, hw.plane_dim()) {
            (true, _) => Self::PACKED_ROWS_OUT_OF_RANGE,
            (false, Err(_)) => Decline::DeviceLacks { why: Self::DECLINE },
            (false, Ok(_)) => Decline::ShapeUnserved { why: Self::DECLINE },
        }
    }

    /// The dimension its planes split `K` along: `K` itself, or a packed rhs's scale blocks.
    pub(crate) fn split(&self) -> Dimension {
        self.plane.split()
    }

    /// The software matmul its planes' sum opens as; `None` where they hold fragments, whose
    /// instruction the tile layer picks.
    pub(crate) fn software_matmul(&self) -> Option<SoftwareMatmul> {
        self.plane.software_matmul()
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
    /// Against a packed rhs the planes snap to the largest divisor of the turns its plane's units
    /// take ([`PlaneShuffleMatmulMicrokernel::turns`]) at most `target` where it meets
    /// [`FEWEST_PLANES`](Self::FEWEST_PLANES), falling back to `target.min(turns)`, and a plane
    /// whose units take too few turns for two planes is not offered.
    fn shuffle_cubes(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &PlaneShuffleMatmulMicrokernelSettings,
        target: usize,
    ) -> impl Iterator<Item = Self> {
        let row_float = item.blocks.is_none() && item.layouts.rhs == MatmulLayout::Row;
        let rhs_load = CubeShuffleRhsLoad::of(settings);
        let rows = match item.rows {
            MatmulRows::Whole(rows) => rows,
            MatmulRows::Tiled => 0,
        };
        let sum = item.sum;
        let planes = PlaneShuffleMatmulMicrokernel::admits(item)
            .is_ok()
            .then(|| PlaneShuffleMatmulMicrokernel::candidates(hw, item, settings));
        flatten_optional(planes).filter_map(move |plane| {
            let planes = match plane.blocks() {
                None => target,
                Some(_) => split_planes(plane.turns()?, target),
            };
            NonZeroUsize::new(planes)
                .filter(|planes| planes.get() >= Self::FEWEST_PLANES)
                .map(|planes_along_k| {
                    let cells = rows * plane.columns() * plane.groups_along_n();
                    let meet = if row_float {
                        CubeMeet::InSlots
                    } else {
                        CubeMeet::for_box(hw, sum, planes_along_k.get(), cells)
                    };
                    Self {
                        plane: CubeShufflePlaneDispatch::Shuffle(plane),
                        planes_along_k,
                        meet,
                        rhs_load,
                    }
                })
        })
    }

    /// The cubes of tensor-core planes `settings` names, against a packed rhs its plane
    /// admits, the planes snapped to the largest divisor of the windows of `K` at most `target`
    /// where it meets [`FEWEST_PLANES`](Self::FEWEST_PLANES), falling back to
    /// `target.min(windows)`.
    fn fragment_cubes(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &PlaneFragmentMatmulMicrokernelSettings,
        target: usize,
    ) -> impl Iterator<Item = Self> {
        let sum = item.sum;
        let planes = PlaneFragmentMatmulMicrokernel::admits(item)
            .is_ok()
            .then(|| PlaneFragmentMatmulMicrokernel::candidates(hw, item, settings));
        flatten_optional(planes).filter_map(move |plane| {
            let windows = item.blocks?.k / plane.tile_extent(plane.dimensions().k);
            let planes_along_k = NonZeroUsize::new(split_planes(windows, target))?;
            let cells =
                plane.tile_extent(plane.dimensions().m) * plane.tile_extent(plane.dimensions().n);
            let meet = CubeMeet::for_box(hw, sum, planes_along_k.get(), cells);
            Some(Self {
                plane: CubeShufflePlaneDispatch::Fragment(plane),
                planes_along_k,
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

    /// The row dimension a cube's box cuts when a fragment plane holds multiple fragments along
    /// `m`, or `None` otherwise.
    fn row_dimension(&self) -> Option<Dimension> {
        match self {
            CubeShufflePlaneDispatch::Shuffle(_) => None,
            CubeShufflePlaneDispatch::Fragment(plane) => {
                (plane.grid().along_m.get() > 1).then_some(plane.dimensions().m)
            }
        }
    }

    /// Columns one plane covers.
    fn columns(&self) -> usize {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => plane.columns() * plane.groups_along_n(),
            CubeShufflePlaneDispatch::Fragment(plane) => plane.tile_extent(plane.dimensions().n),
        }
    }

    /// Total output columns one cube's box covers.
    fn box_columns(&self) -> usize {
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => plane.columns() * plane.groups_along_n(),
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

    /// The dimension the plane's matrix instruction lays its rows along;
    /// [`PlaneFragmentRowsAlong::M`] for software planes.
    fn rows_along(&self) -> PlaneFragmentRowsAlong {
        match self {
            CubeShufflePlaneDispatch::Shuffle(_) => PlaneFragmentRowsAlong::M,
            CubeShufflePlaneDispatch::Fragment(plane) => plane.grid().rows_along,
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
    /// [`split`](Self::split): planes take the steps in turns
    /// ([`MatmulMicrokernel::statement`]), wrapped in a walk over `roles` along [`S`] when
    /// `roles > 1`.
    fn statement(&self, planes: usize, roles: usize) -> MatmulStatement {
        let split = self.split();
        let levels = self
            .step_levels()
            .planes_across(split, planes)
            .interleaved(split);
        let levels = match roles {
            1 => levels,
            roles => levels.walk(&[(S, roles)]),
        };
        match self {
            CubeShufflePlaneDispatch::Shuffle(plane) => shuffle_statement(plane, levels),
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
/// reads it; a col rhs's paired with the lhs's a vector of each at a time and the output written
/// one element at a time; a row rhs's paired with the output's a vector along `N` at a time.
/// Nothing against a packed rhs, whose packing sets every width.
fn shuffle_vectors(
    plane: &PlaneShuffleMatmulMicrokernel,
) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> {
    let orders = plane.statement().orders;
    let steps = MatmulOperand::INPUTS.map(|operand| VectorRequirement::Access {
        operand,
        elements: plane.leaf_extent(orders.innermost(operand)),
    });
    let is_col = orders.rhs == BindingOrder::InBufferOrder;
    let rhs_partner = VectorRequirement::Together {
        operand: MatmulOperand::Rhs,
        with: match is_col {
            true => MatmulOperand::Lhs,
            false => MatmulOperand::Out,
        },
    };
    let out = match is_col {
        true => VectorRequirement::Elementwise {
            operand: MatmulOperand::Out,
        },
        false => VectorRequirement::Access {
            operand: MatmulOperand::Out,
            elements: plane.leaf_extent(orders.innermost(MatmulOperand::Out)),
        },
    };
    let float = plane
        .blocks()
        .is_none()
        .then_some(steps.into_iter().chain([rhs_partner, out]));
    float.into_iter().flatten()
}

/// Planes sharing `steps` along `K`, up to `target`: the largest divisor of `steps` at most
/// `target` where it meets [`CubeShuffleMatmulMicrokernel::FEWEST_PLANES`], else
/// `target.min(steps)`.
fn split_planes(steps: usize, target: usize) -> usize {
    let divisor = divisor_at_most(steps, target);
    if divisor >= CubeShuffleMatmulMicrokernel::FEWEST_PLANES {
        divisor
    } else {
        target.min(steps)
    }
}

/// Flattens an optional iterator by advancing it in place, keeping a single copy
/// of the iterator state.
fn flatten_optional<I: Iterator>(mut iter: Option<I>) -> impl Iterator<Item = I::Item> {
    core::iter::from_fn(move || iter.as_mut()?.next())
}

/// Whether a cube shuffle admits `item` ([`Microkernel::admits`]): of a float rhs on matmul's own
/// dimensions, in cols or in rows, or of a packed rhs on its block-split space, either way its
/// words lie, which one of its planes admits.
fn admits_item(item: &MatmulWorkItem) -> Result<(), Decline> {
    let None = item.blocks else {
        return PlaneFragmentMatmulMicrokernel::admits(item)
            .or_else(|fragment| admits_on_software_planes(item, fragment));
    };
    MatmulCubeSpace::admits(item)?;
    PlaneShuffleMatmulMicrokernel::admits(item)?;
    Ok(())
}

/// A packed item no fragment plane admits, asked of the software planes. Where those refuse only
/// its rows, what the fragments refused is what blocks it.
fn admits_on_software_planes(item: &MatmulWorkItem, fragment: Decline) -> Result<(), Decline> {
    PlaneShuffleMatmulMicrokernel::admits(item).map_err(|software| {
        match software == PlaneShuffleMatmulMicrokernel::ROWS_OUT_OF_RANGE {
            true => fragment,
            false => software,
        }
    })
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

    const DECLINE: &'static str =
        "the cube shuffle needs a fixed plane width, and a packed rhs's K to split across planes";

    /// Never one plane: a run one plane owns is the plane routine's. Every setting's step of `K`,
    /// its planes' step times their count, divides a decode projection's `K` (2048, 6144) on a
    /// wave32 plane and on a wave64 one: the default, one column one read deep across four planes;
    /// two reads deep across two, the same step of `K` in longer runs; and a transaction's worth of
    /// units beside more columns a cube, with four planes along `K` and eight. Against a packed
    /// rhs a routine races [`CubeShuffleMatmulMicrokernelSettings::packed`].
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::listed()
    }

    /// Its planes' items: of a float rhs on matmul's own dimensions, in cols or in rows, or of a
    /// packed rhs on its block-split space, either way its words lie, which one of its planes
    /// admits.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        admits_item(item)
    }

    /// Why a setting's cubes come back empty: its plane's reason.
    fn decline(settings: &Self::Settings) -> &'static str {
        settings.decline()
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
        flatten_optional(shuffle).chain(flatten_optional(fragment))
    }

    fn refusal(hw: &Hardware, item: &MatmulWorkItem, settings: &Self::Settings) -> Decline {
        match &settings.plane {
            CubeShufflePlaneSettings::Fragment(_) => Self::fragment_refusal(hw, item),
            CubeShufflePlaneSettings::Shuffle(_) => Self::shuffle_refusal(hw, item),
        }
    }

    /// Its planes read as the plane microkernel's: a col rhs's step down `K` paired with the
    /// lhs's a vector of each at a time and the output written one element at a time; a row rhs's
    /// step along `N` paired with the output's a vector of each at a time.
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
    /// its planes' steps through all of `K`, split between the planes along `K`.
    /// Both software and tensor-core planes take the steps in turns, plane `p` the steps `p`,
    /// `p + P`, `p + 2P`…, so the cube reads `P` neighbouring steps at once, one run of memory
    /// where the rhs lays its steps of `K` one after another, and the planes need not divide them.
    ///
    /// Its orders are its planes': a float rhs's as the plane shuffle binds it, a packed rhs's
    /// words over the dimensions the product names. Its outer scale and planned space are its
    /// planes'.
    fn statement(&self) -> MatmulStatement {
        self.statement_for_roles(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{MatmulDestination, MatmulDimensions, MatmulReading, MatmulRows};
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;
    use cubek_std::microkernel::OperandSource;

    /// The planes meet by atomics only where the device adds the sum's own element atomically in
    /// shared memory: an H100 adds `f32` there and no `bf16`.
    #[test]
    fn the_planes_meet_by_atomics_only_where_the_sum_adds_atomically() {
        let hw = devices::h100();
        assert_eq!(
            CubeMeet::of(&hw, ElemType::Float(FloatKind::F32)),
            CubeMeet::Atomic
        );
        assert_eq!(
            CubeMeet::of(&hw, ElemType::Float(FloatKind::BF16)),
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
            let fragments = CubeShuffleMatmulMicrokernelSettings::packed(&hw)
                .into_iter()
                .any(|settings| matches!(settings.plane, CubeShufflePlaneSettings::Fragment(_)));
            assert_eq!(
                fragments,
                PlaneFragmentMatmulMicrokernel::decoding_on(&hw)
                    == PlaneFragmentDecoding::EachCodeOnce,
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

    /// `hw` offering the 16-bit `16 × 8 × 16` manual mma instruction for `f16` and `bf16`.
    fn with_nvidia_decoding_mma(hw: Hardware) -> Hardware {
        use cubecl::features::MmaConfig;
        let f32 = ElemType::Float(FloatKind::F32);
        devices::offering_mma(
            hw,
            [FloatKind::F16, FloatKind::BF16].map(|kind| MmaConfig {
                a_type: ElemType::Float(kind),
                b_type: ElemType::Float(kind),
                cd_type: f32,
                m: 16,
                n: 8,
                k: 16,
            }),
        )
    }

    /// `rows` rows of `f16` against an NVFP4 `k × n` rhs laid in tile order `(128, 8)`.
    fn nvfp4_tiled_item(hw: &Hardware, rows: usize, n: usize, k: usize) -> MatmulWorkItem {
        use crate::matmul::MatmulBlocks;
        use cubecl::ir::UIntKind;
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order;
        use cubek_std::matmul_dimensions::N;
        let scheme = tile_order::nvfp4_scheme();
        let words = hw.load_values(ElemType::UInt(UIntKind::U32));
        let operand = Operand::of_scheme(&scheme, K, [K, N])
            .expect("one dimension a block")
            .in_tile_order(
                tile_order::TileOrder::laid(&scheme, tile_order::TileWords::RowByRow, (128, 8))
                    .expect("NVFP4 is tile order"),
                N,
                words,
            )
            .expect("tile order is read");
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: ElemType::Float(FloatKind::F16),
                rhs: ElemType::Float(FloatKind::F32),
                out: ElemType::Float(FloatKind::F16),
            },
            sum: ElemType::Float(FloatKind::F32),
            layouts: MatmulOperands {
                rhs: MatmulLayout::Col,
                ..MatmulOperands::all(MatmulLayout::Row)
            },
            blocks: Some(MatmulBlocks {
                packings: MatmulOperands {
                    rhs: Some(Packing { operand, scheme }),
                    ..MatmulOperands::all(None)
                },
                m: rows,
                n,
                k,
            }),
            rows: MatmulRows::Whole(rows),
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// Turn and window counts along `K` snap to the largest divisor at most `target` when at
    /// least two planes divide evenly, and fall back to `target.min(steps)` on prime counts.
    #[test]
    fn split_planes_quantizes_turns_and_windows_with_prime_fallback() {
        assert_eq!(split_planes(5, 4), 4);
        assert_eq!(split_planes(5, 8), 5);
        assert_eq!(split_planes(1, 4), 1);
        assert_eq!(split_planes(40, 16), 10);
        assert_eq!(split_planes(40, 8), 8);
        assert_eq!(split_planes(40, 32), 20);
        assert_eq!(split_planes(32, 16), 16);
        assert_eq!(split_planes(256, 16), 16);

        let devices = [
            with_nvidia_decoding_mma(devices::rtx_pro_6000()),
            with_nvidia_decoding_mma(devices::h100()),
            devices::rdna4(),
            devices::strix_halo(),
        ];
        let shuffle_16 = CubeShuffleMatmulMicrokernelSettings::new(
            CubeShufflePlaneSettings::Shuffle(
                PlaneShuffleMatmulMicrokernelSettings::stepping(1, None)
                    .by_block()
                    .one_tile(),
            ),
            16,
        );
        let fragment_16 =
            CubeShuffleMatmulMicrokernelSettings::fragments(1, 16, PlaneFragmentRowsAlong::M);

        for hw in &devices {
            for (k, expected_planes) in [(4096, 16), (5120, 10), (32768, 16)] {
                let item = nvfp4_tiled_item(hw, 4, 256, k);
                let shuffle = CubeShuffleMatmulMicrokernel::candidates(hw, &item, &shuffle_16)
                    .next()
                    .unwrap_or_else(|| panic!("shuffle should prepare at k={k}"));
                assert_eq!(
                    shuffle.planes_along_k().get(),
                    expected_planes,
                    "shuffle k={k}"
                );
                if PlaneFragmentMatmulMicrokernel::decoding_on(hw)
                    == PlaneFragmentDecoding::EachCodeOnce
                {
                    let fragment =
                        CubeShuffleMatmulMicrokernel::candidates(hw, &item, &fragment_16)
                            .next()
                            .unwrap_or_else(|| panic!("fragment should prepare at k={k}"));
                    assert_eq!(
                        fragment.planes_along_k().get(),
                        expected_planes,
                        "fragment k={k}"
                    );
                }
            }
        }

        // Prime-turn synthetic shape: k=640 has 5 turns/windows of 128; target=4 falls back to 4.
        let rtx = &devices[0];
        let prime_item = nvfp4_tiled_item(rtx, 4, 256, 640);
        let shuffle_4 = CubeShuffleMatmulMicrokernelSettings::new(
            CubeShufflePlaneSettings::Shuffle(
                PlaneShuffleMatmulMicrokernelSettings::stepping(1, None)
                    .by_block()
                    .one_tile(),
            ),
            4,
        );
        let fragment_4 =
            CubeShuffleMatmulMicrokernelSettings::fragments(1, 4, PlaneFragmentRowsAlong::N);
        assert_eq!(
            CubeShuffleMatmulMicrokernel::candidates(rtx, &prime_item, &shuffle_4)
                .next()
                .expect("prime-turn shuffle falls back cleanly")
                .planes_along_k()
                .get(),
            4
        );
        assert_eq!(
            CubeShuffleMatmulMicrokernel::candidates(rtx, &prime_item, &fragment_4)
                .next()
                .expect("prime-window fragment falls back cleanly")
                .planes_along_k()
                .get(),
            4
        );
    }

    /// `PlaneFragmentRowsAlong::N` in `CubeShuffle` admits 1..=8 rows, declines 9..=16, covers
    /// `16 * along_n` columns, builds an interleaved statement, and keeps distinct display labels.
    #[test]
    fn rows_along_n_fragment_cubes_admit_eight_rows_and_cover_sixteen_columns() {
        let hw = with_nvidia_decoding_mma(devices::rtx_pro_6000());
        let label_m =
            CubeShuffleMatmulMicrokernelSettings::fragments(1, 8, PlaneFragmentRowsAlong::M)
                .to_string();
        let label_n =
            CubeShuffleMatmulMicrokernelSettings::fragments(1, 8, PlaneFragmentRowsAlong::N)
                .to_string();
        assert_eq!(
            label_m,
            "units=1x1x8 fragments_through_stage planes_along_k=8"
        );
        assert_ne!(label_n, label_m);

        for along_n in [1, 2] {
            let settings = CubeShuffleMatmulMicrokernelSettings::fragments(
                along_n,
                8,
                PlaneFragmentRowsAlong::N,
            );
            for m in 1..=8 {
                let item = nvfp4_tiled_item(&hw, m, 256, 4096);
                let cube = CubeShuffleMatmulMicrokernel::candidates(&hw, &item, &settings)
                    .next()
                    .unwrap_or_else(|| panic!("m={m}, along_n={along_n} should prepare"));
                assert_eq!(cube.columns(), 16 * along_n);
                assert_eq!(cube.rows_along(), PlaneFragmentRowsAlong::N);
                assert!(!cube.statement().tiling.build().is_empty());
            }
            for m in 9..=16 {
                let item = nvfp4_tiled_item(&hw, m, 256, 4096);
                assert_eq!(
                    CubeShuffleMatmulMicrokernel::candidates(&hw, &item, &settings).count(),
                    0,
                    "m={m}, along_n={along_n} should decline"
                );
            }
        }
    }

    /// Small boxes default to [`CubeMeet::InSlots`] within 16 KiB and one quarter of device
    /// shared memory; larger boxes or tighter shared-memory budgets fall back to
    /// [`CubeMeet::Atomic`] where supported.
    #[test]
    fn cube_meet_for_box_prefers_in_slots_for_small_boxes_and_atomics_for_large() {
        let f32 = ElemType::Float(FloatKind::F32);
        let h100 = devices::h100();
        // 8 planes × 512 cells × 4 B = 16 KiB == MAX_SMALL_BOX_SLOT_BYTES -> InSlots.
        assert_eq!(CubeMeet::for_box(&h100, f32, 8, 512), CubeMeet::InSlots);
        // 16 planes × 512 cells × 4 B = 32 KiB > MAX_SMALL_BOX_SLOT_BYTES -> Atomic.
        assert_eq!(CubeMeet::for_box(&h100, f32, 16, 512), CubeMeet::Atomic);

        // Tight shared-memory device (16 KiB -> budget/4 = 4096 B) with shared f32 atomics.
        let mut small_smem = devices::h100();
        devices::topology(&mut small_smem).max_shared_memory_size = 16 * 1024;
        assert_eq!(
            CubeMeet::for_box(&small_smem, f32, 8, 128),
            CubeMeet::InSlots
        );
        assert_eq!(
            CubeMeet::for_box(&small_smem, f32, 16, 128),
            CubeMeet::Atomic
        );

        // Device lacking shared f32 atomics always meets in slots, even on large boxes.
        let m2 = devices::m2_pro();
        assert_eq!(CubeMeet::for_box(&m2, f32, 16, 512), CubeMeet::InSlots);
    }

    /// Multi-row fragment cubes admit up to 32 rows across `RowsAlong::M` (`along_m = 2`) and
    /// `RowsAlong::N` (`along_m = 2` for `9..=16`, `along_m = 4` for `17..=32`), expose their row
    /// dimension for cube boxing, and meet in per-plane slots up to 16 KiB.
    #[test]
    fn multi_row_fragment_cubes_admit_up_to_thirty_two_rows() {
        let hw = with_nvidia_decoding_mma(devices::rtx_pro_6000());
        let m_two = CubeShuffleMatmulMicrokernelSettings::fragments_grid(
            2,
            2,
            8,
            8,
            PlaneFragmentRowsAlong::M,
        );
        let n_two = CubeShuffleMatmulMicrokernelSettings::fragments_grid(
            2,
            2,
            8,
            8,
            PlaneFragmentRowsAlong::N,
        );
        let n_four = CubeShuffleMatmulMicrokernelSettings::fragments_grid(
            4,
            1,
            4,
            8,
            PlaneFragmentRowsAlong::N,
        );

        let item_32 = nvfp4_tiled_item(&hw, 32, 256, 4096);
        let cube_m2 = CubeShuffleMatmulMicrokernel::candidates(&hw, &item_32, &m_two)
            .next()
            .expect("along_m=2 Rows::M prepares at M=32");
        assert_eq!(cube_m2.columns(), 16);
        assert!(cube_m2.row_dimension().is_some());
        assert_eq!(cube_m2.meet(), CubeMeet::InSlots);
        assert!(!cube_m2.statement().tiling.build().is_empty());

        let item_16 = nvfp4_tiled_item(&hw, 16, 256, 4096);
        let cube_n2 = CubeShuffleMatmulMicrokernel::candidates(&hw, &item_16, &n_two)
            .next()
            .expect("along_m=2 Rows::N prepares at M=16");
        assert_eq!(cube_n2.columns(), 32);
        assert!(cube_n2.row_dimension().is_some());
        assert_eq!(cube_n2.meet(), CubeMeet::InSlots);

        let cube_n4 = CubeShuffleMatmulMicrokernel::candidates(&hw, &item_32, &n_four)
            .next()
            .expect("along_m=4 Rows::N prepares at M=32");
        assert_eq!(cube_n4.columns(), 16);
        assert!(cube_n4.row_dimension().is_some());
        assert_eq!(cube_n4.meet(), CubeMeet::InSlots);
        assert!(!cube_n4.statement().tiling.build().is_empty());
    }

    /// `statement_for_roles(2)` wraps both tensor-core fragment planes (`Rows::M` and `Rows::N`,
    /// `along_m` in `{1, 2, 4}`) and software shuffle planes in a walk along `S`, and
    /// `shared_memory_for_roles` matches single-role accounting at `roles == 1` while adding the
    /// staged output box for `roles == 2`.
    #[test]
    fn statement_and_shared_memory_for_paired_roles_build_for_fragment_and_shuffle() {
        let hw = with_nvidia_decoding_mma(devices::rtx_pro_6000());
        let fragment_cases = [
            (
                8usize,
                CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    1,
                    1,
                    8,
                    8,
                    PlaneFragmentRowsAlong::M,
                ),
            ),
            (
                32usize,
                CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    2,
                    2,
                    8,
                    8,
                    PlaneFragmentRowsAlong::M,
                ),
            ),
            (
                8usize,
                CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    1,
                    2,
                    8,
                    8,
                    PlaneFragmentRowsAlong::N,
                ),
            ),
            (
                16usize,
                CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    2,
                    1,
                    8,
                    8,
                    PlaneFragmentRowsAlong::N,
                ),
            ),
            (
                32usize,
                CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    4,
                    1,
                    4,
                    8,
                    PlaneFragmentRowsAlong::N,
                ),
            ),
        ];
        for (rows, settings) in fragment_cases {
            let item = nvfp4_tiled_item(&hw, rows, 256, 4096);
            let cube = CubeShuffleMatmulMicrokernel::candidates(&hw, &item, &settings)
                .next()
                .unwrap_or_else(|| panic!("fragment {settings} should prepare at M={rows}"));
            let single = cube.statement_for_roles(1).tiling.build();
            let paired = cube.statement_for_roles(2).tiling.build();
            assert_eq!(paired.len(), single.len() + 1, "{settings}");
            assert_eq!(
                cube.shared_memory_for_roles(&item, 128, 1),
                cube.shared_memory(&item, 128)
            );
            assert_eq!(
                cube.shared_memory_for_roles(&item, 128, 2),
                cube.shared_memory(&item, 128)
                    + 2 * 128 * item.elements.out.size()
                    + CopyEngine::TMA_STAGE_ALIGNMENT
            );
        }

        let shuffle_settings = CubeShuffleMatmulMicrokernelSettings::new(
            CubeShufflePlaneSettings::Shuffle(
                PlaneShuffleMatmulMicrokernelSettings::stepping(1, None)
                    .by_block()
                    .one_tile(),
            ),
            8,
        );
        let item = nvfp4_tiled_item(&hw, 4, 256, 4096);
        let shuffle = CubeShuffleMatmulMicrokernel::candidates(&hw, &item, &shuffle_settings)
            .next()
            .expect("software shuffle should prepare at M=4");
        let single = shuffle.statement_for_roles(1).tiling.build();
        let paired = shuffle.statement_for_roles(2).tiling.build();
        assert_eq!(paired.len(), single.len() + 1);
        assert_eq!(
            shuffle.shared_memory_for_roles(&item, 64, 2),
            shuffle.shared_memory(&item, 64)
                + 2 * 64 * item.elements.out.size()
                + CopyEngine::TMA_STAGE_ALIGNMENT
        );
    }
}
