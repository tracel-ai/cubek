use crate::reduce::columns::RowColumns;
use crate::reduce::cube::{
    CubeColumnsReduceMicrokernel, CubeLineReduceMicrokernel, CubeStridedReduceMicrokernel,
};
use crate::reduce::{Accumulable, ReduceOperand, ReduceWorkItem};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Dimension, Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A row reduced by one cube: its units read the lines in turns, each into a partial of its own; each
/// plane's partials meet in its instructions, then the planes' in
/// shared memory, one slot of the carrier a plane. Where its lines run across the reduced
/// dimension, each plane's units lie across [`lines_across`](Self::lines_across) lines of rows
/// instead, a column of them for each, and a slot a column a plane.
///
/// It runs where the device commits to a plane width, as the plane's does.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedReduceMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
    /// Units of a plane, as wide as the device commits to.
    #[cube(comptime)]
    lanes: usize,
    /// Planes of the cube.
    #[cube(comptime)]
    planes: usize,
    /// Lines of rows each plane's units lie across side by side
    /// ([`across_rows`](Self::across_rows)).
    #[cube(comptime)]
    lines_across: usize,
}

impl CubeStagedReduceMicrokernel {
    /// The work item this microkernel reduces.
    pub const fn item(&self) -> ReduceWorkItem {
        self.item
    }

    /// This microkernel with each plane's units across as many lines of rows, `width` wide, as
    /// one memory transaction of `hw` holds and `hw`'s shared-memory budget fits, where its lines
    /// run across the reduced dimension and `rows` rows there are; one line of rows where its
    /// lines run along it.
    ///
    /// # Assumptions
    ///
    /// - `width` is at least one.
    ///
    /// # Guarantees
    ///
    /// - Its shared memory fits `hw`'s budget wherever one line of rows across fits it; past that,
    ///   one line across, which the launch's placement then declines.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn across_rows(self, hw: &Hardware, width: usize, rows: usize) -> Self {
        let mut lines_across =
            RowColumns::across(hw, &self.item, width, rows.div_ceil(width), self.lanes)
                .column_count;
        let budget = hw.shared_memory_budget();
        while lines_across > 1 && self.item.staged_bytes(self.planes * lines_across, width) > budget
        {
            lines_across /= 2;
        }
        Self {
            lines_across,
            ..self
        }
    }

    /// Lines of rows each plane's units lie across side by side
    /// ([`across_rows`](Self::across_rows)).
    pub fn lines_across(&self) -> usize {
        self.lines_across
    }

    /// The levels below its cube from `owner`, the box of rows one line wide a row's window
    /// holds: the box, read flat by all of the cube's units, or
    /// [`lines_across`](Self::lines_across) of them side by side, each plane's units laid
    /// across them and in turns along the reduced dimension, the planes after one another along
    /// it, every step of which the cube walks.
    pub fn levels(&self, owner: &[(Dimension, usize)]) -> Levels {
        self.row_columns().cube_levels(owner, self.planes)
    }

    /// The units its levels make a plane of the launch: the whole cube where they state no plane,
    /// one line of rows across, and a plane's lanes where they split the units into planes.
    pub fn launch_plane_width(&self) -> usize {
        self.row_columns()
            .launch_plane_width_at_plane_count(self.planes)
    }

    /// Its read of one line of rows into a carrier.
    pub fn as_strided(&self) -> CubeStridedReduceMicrokernel {
        CubeStridedReduceMicrokernel::new(self.item, self.lanes, self.planes)
    }

    /// The units of its cube.
    pub fn units(&self) -> usize {
        self.lanes * self.planes
    }
}

#[cube]
impl CubeStagedReduceMicrokernel {
    /// `cube`'s rows of `input` reduced into `out` and `indices` at the same region, `cube` a
    /// region of the levels [`levels`](CubeStagedReduceMicrokernel::levels) states.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - The cube that runs it holds the planes it was built with, each as wide as the plane the
    ///   device commits to, the width [`best`](Microkernel::best) built it at, a power of two.
    /// - Its shared memory at the launch's width
    ///   ([`shared_memory_bytes_at_lane_count`](Self::shared_memory_bytes_at_lane_count)) fits the
    ///   device's budget.
    ///
    /// # Guarantees
    ///
    /// - Each row's result is in its cells of `out` (`k` for a top-k), and its indices in
    ///   `indices` where the item writes both.
    /// - Its barriers span the cube, every unit of which reaches them.
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the item breaks
    /// [`ReduceWorkItem`](crate::reduce::ReduceWorkItem)'s Assumptions on `indices`: a tile handed
    /// where the item writes no indices, none where it writes them, or writes its operation does
    /// not allow.
    pub fn reduce<
        In: Numeric,
        Acc: Numeric,
        Out: Numeric,
        Idx: Numeric,
        N: Size,
        C: Accumulable<Acc, N> + Clone,
    >(
        &self,
        cube: &Region,
        input: &Tile,
        out: &Tile,
        indices: &ComptimeOption<Tile>,
    ) {
        cube_staged_reduce_microkernel::<In, Acc, Out, Idx, N, C>(
            cube,
            input,
            out,
            indices,
            self.item,
            self.lanes,
            self.planes,
            self.lines_across,
        )
    }
}

/// How many planes a cube runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedReduceMicrokernelSettings {
    pub plane_count: usize,
}

impl CubeStagedReduceMicrokernelSettings {
    /// The planes worth trying: a cube of four, then of eight.
    pub const PLANE_COUNTS: [usize; 2] = [4, 8];
}

impl CubeStagedReduceMicrokernel {
    /// Bytes of shared memory it allocates with its lines `width` lanes wide: one slot of the
    /// carrier a plane and a column of rows, which its planes meet through, and one line in place
    /// of the indices of a carrier that keeps none.
    pub fn shared_memory_bytes_at_lane_count(&self, width: usize) -> usize {
        self.item
            .staged_bytes(self.planes * self.lines_across, width)
    }
}

impl core::fmt::Display for CubeStagedReduceMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "planes={}", self.plane_count)
    }
}

impl core::fmt::Display for CubeStagedReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{:?} {:?} lanes={} planes={} lines_across={}",
            self.item.operation, self.item.lines_along, self.lanes, self.planes, self.lines_across
        )
    }
}

/// The cube microkernel at `settings` on `hw`.
///
/// # Errors
///
/// [`Hardware::plane_dim`]'s Decline where `hw` commits to no plane width, and
/// [`DECLINE`](Microkernel::DECLINE) where a cube of `hw` holds fewer planes than `settings`.
fn candidate_of(
    hw: &Hardware,
    item: ReduceWorkItem,
    settings: &CubeStagedReduceMicrokernelSettings,
) -> Result<CubeStagedReduceMicrokernel, Decline> {
    let lanes = hw.plane_dim()?;
    if settings.plane_count > hw.full_cube_planes() {
        return Err(Decline::DeviceLacks {
            why: CubeStagedReduceMicrokernel::DECLINE,
        });
    }
    Ok(CubeStagedReduceMicrokernel {
        item,
        lanes: lanes as usize,
        planes: settings.plane_count,
        lines_across: 1,
    })
}

impl Microkernel for CubeStagedReduceMicrokernel {
    type WorkItem = ReduceWorkItem;
    type Settings = CubeStagedReduceMicrokernelSettings;
    type Operand = ReduceOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "the cube reduce runs more planes than a cube of the device holds";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedReduceMicrokernelSettings::PLANE_COUNTS
            .map(|plane_count| CubeStagedReduceMicrokernelSettings { plane_count })
            .to_vec()
    }

    fn candidates(
        hw: &Hardware,
        item: &ReduceWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        candidate_of(hw, *item, settings).ok().into_iter()
    }

    /// The cube at `settings`, the device's own Decline coming through where it commits to no
    /// plane width.
    fn best(
        hw: &Hardware,
        item: &ReduceWorkItem,
        settings: &Self::Settings,
    ) -> Result<Self, Decline> {
        candidate_of(hw, *item, settings)
    }

    /// # Panics
    ///
    /// Where its item writes what its operation does not allow
    /// ([`ReduceWorkItem::requirement`]).
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<ReduceOperand>) {
        vectorization.require(self.item.requirement());
    }

    /// Each unit holds its carrier and one line, a lower bound.
    fn estimate(
        &self,
        _item: &ReduceWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(self.item.unit_work());
    }
}

/// One cube's rows, `cube`'s region of `input`, reduced into `out` and `indices` at the same
/// region: read one line of rows wide ([`CubeLineReduceMicrokernel`]), or
/// [`lines_across`](CubeStagedReduceMicrokernel::lines_across) lines of rows wide
/// ([`CubeColumnsReduceMicrokernel`]).
#[cube]
fn cube_staged_reduce_microkernel<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    C: Accumulable<Acc, N> + Clone,
>(
    cube: &Region,
    input: &Tile,
    out: &Tile,
    indices: &ComptimeOption<Tile>,
    #[comptime] item: ReduceWorkItem,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
    #[comptime] lines_across: usize,
) {
    match lines_across == 1 {
        true => comptime!(CubeLineReduceMicrokernel::new(item, lanes, planes))
            .runtime()
            .reduce::<In, Acc, Out, Idx, N, C>(cube, input, out, indices),
        false => comptime!(CubeColumnsReduceMicrokernel::new(
            item,
            lanes,
            planes,
            lines_across
        ))
        .runtime()
        .reduce::<In, Acc, Out, Idx, N, C>(cube, input, out, indices),
    }
}

impl CubeStagedReduceMicrokernel {
    /// The lines of rows its planes lie across.
    fn row_columns(&self) -> RowColumns {
        RowColumns {
            lane_count: self.lanes,
            column_count: self.lines_across,
        }
    }
}

#[cfg(test)]
impl CubeStagedReduceMicrokernel {
    /// The microkernel of `item` on a cube of `planes` planes of `lanes` units, across one line of
    /// rows: what the component tests launch.
    pub(crate) fn new(item: ReduceWorkItem, lanes: usize, planes: usize) -> Self {
        Self {
            item,
            lanes,
            planes,
            lines_across: 1,
        }
    }

    /// Units of each plane: what the component tests launch its planes at.
    pub(crate) fn lanes(&self) -> usize {
        self.lanes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::cube::{CubeStagedReduceMicrokernel, CubeStagedReduceMicrokernelSettings};
    use crate::reduce::testing::CubeStagedMicrokernelLauncher;
    use crate::reduce::{BATCH, ReduceOperation};
    use cubek_std::devices;

    fn item() -> ReduceWorkItem {
        ReduceWorkItem::along_f32(ReduceOperation::ArgMax)
    }

    /// The cube microkernel's first setting.
    fn cube_settings() -> CubeStagedReduceMicrokernelSettings {
        CubeStagedReduceMicrokernelSettings {
            plane_count: CubeStagedReduceMicrokernelSettings::PLANE_COUNTS[0],
        }
    }

    /// The cube declines on a device whose plane width is a range it does not commit to.
    #[test]
    fn the_cube_declines_on_a_range_of_plane_widths() {
        let hw = devices::rdna_range();
        let declined = CubeStagedReduceMicrokernel::best(&hw, &item(), &cube_settings());
        assert!(
            matches!(declined, Err(Decline::ImprecisePlaneDim { .. })),
            "{declined:?}"
        );
    }

    /// The cube's lanes are the width its device commits to.
    #[test]
    fn the_cubes_lanes_are_the_committed_plane_width() {
        let hw = devices::m2_pro();
        let cube = CubeStagedReduceMicrokernel::best(&hw, &item(), &cube_settings())
            .expect("an M2 Pro commits to a plane width");
        assert_eq!(Some(cube.lanes as u32), hw.plane_dim().ok());
    }

    #[test]
    fn a_cube_the_device_cannot_hold_declines() {
        let hw = devices::m2_pro();
        let planes = hw.full_cube_planes() + 1;
        let settings = CubeStagedReduceMicrokernelSettings {
            plane_count: planes,
        };
        assert_eq!(
            CubeStagedReduceMicrokernel::best(&hw, &item(), &settings),
            Err(Decline::DeviceLacks {
                why: CubeStagedReduceMicrokernel::DECLINE
            })
        );
    }

    #[test]
    fn a_cubes_units_are_its_planes_lanes() {
        const LANE_COUNT: usize = 32;
        const PLANE_COUNT: usize = 4;
        let item = ReduceWorkItem::along_f32(ReduceOperation::ArgMax);
        let cube = CubeStagedReduceMicrokernel::new(item, LANE_COUNT, PLANE_COUNT);
        assert_eq!(cube.units(), LANE_COUNT * PLANE_COUNT);
    }

    /// One line of rows wide, its levels make the whole cube a plane of the launch.
    #[test]
    fn one_line_wide_the_plane_of_the_launch_is_the_cube() {
        const LANE_COUNT: usize = 32;
        const PLANE_COUNT: usize = 4;
        let cube = CubeStagedReduceMicrokernel::new(item(), LANE_COUNT, PLANE_COUNT);
        assert_eq!(cube.launch_plane_width(), cube.units());
    }

    /// Several lines of rows wide, its levels split its units into its planes.
    #[test]
    fn several_lines_wide_the_plane_of_the_launch_is_its_planes_lanes() {
        const LANE_COUNT: usize = 32;
        const PLANE_COUNT: usize = 4;
        const LINE_LANE_COUNT: usize = 4;
        const ROW_COUNT: usize = 64;
        let across = ReduceWorkItem {
            lines_along: BATCH,
            ..item()
        };
        let cube = CubeStagedReduceMicrokernel::new(across, LANE_COUNT, PLANE_COUNT).across_rows(
            &devices::m2_pro(),
            LINE_LANE_COUNT,
            ROW_COUNT,
        );
        assert_eq!(cube.launch_plane_width(), LANE_COUNT);
    }

    /// A cube's shared memory is a carrier's slot a plane.
    #[test]
    fn a_cube_holds_a_slot_a_plane() {
        const LANE_COUNT: usize = 32;
        const PLANE_COUNT: usize = 4;
        const LINE_LANE_COUNT: usize = 4;
        let item = ReduceWorkItem::along_f32(ReduceOperation::ArgMax);
        let cube = CubeStagedReduceMicrokernel::new(item, LANE_COUNT, PLANE_COUNT);
        let slot = item
            .operation
            .carrier()
            .bytes(LINE_LANE_COUNT, item.accumulator.size());
        assert_eq!(
            cube.shared_memory_bytes_at_lane_count(LINE_LANE_COUNT),
            PLANE_COUNT * slot
        );
    }

    #[test]
    fn its_settings_are_its_plane_counts() {
        let plane_counts: Vec<usize> = CubeStagedReduceMicrokernel::settings(&devices::m2_pro())
            .iter()
            .map(|settings| settings.plane_count)
            .collect();
        assert_eq!(
            plane_counts,
            CubeStagedReduceMicrokernelSettings::PLANE_COUNTS
        );
    }

    fn sum() -> CubeStagedReduceMicrokernel {
        let item = ReduceWorkItem::along_f32(ReduceOperation::Sum);
        let (lanes, planes) = (32, 4);
        CubeStagedReduceMicrokernel::new(item, lanes, planes)
    }

    #[test]
    fn along_the_row_the_output_is_written_a_cell_at_a_time() {
        let mut vectorization = Vectorization::new();
        sum().vectorize(&(), &mut vectorization);
        assert_eq!(vectorization.width(ReduceOperand::Out, |_| 8), 1);
    }

    estimates_its_items_work!(sum());

    #[test]
    fn it_displays_what_it_compiles() {
        assert_eq!(
            sum().to_string(),
            "Sum Dimension(1) lanes=32 planes=4 lines_across=1"
        );
    }

    /// The cube's rows 37 values long along the reduced dimension, a value a line: fewer values than units.
    mod along_37_long_one_wide {
        use super::*;
        every_operation!(CubeStagedMicrokernelLauncher::new(4), Along, 37, 1);
    }

    /// Rows 4096 values long along the reduced dimension, four values a line.
    mod along_4096_long_four_wide {
        use super::*;
        every_operation!(CubeStagedMicrokernelLauncher::new(4), Along, 4096, 4);
    }

    /// The cube's rows 37 values long across the reduced dimension, a row a line.
    mod across_37_long_one_wide {
        use super::*;
        every_operation!(CubeStagedMicrokernelLauncher::new(4), Across, 37, 1);
    }

    /// The cube's rows 300 values long across the reduced dimension, each lane its own row.
    mod across_300_long_four_wide {
        use super::*;
        every_operation!(CubeStagedMicrokernelLauncher::new(4), Across, 300, 4);
    }

    /// The cube's edge rows, 4096 values long along the reduced dimension, four values a line.
    mod edges_along {
        use super::*;
        edge_rows!(CubeStagedMicrokernelLauncher::new(4), Along, 4096, 4);
    }

    /// The cube's edge rows, 300 values long across the reduced dimension, each lane its own row.
    mod edges_across {
        use super::*;
        edge_rows!(CubeStagedMicrokernelLauncher::new(4), Across, 300, 4);
    }

    #[test]
    fn its_strided_read_is_of_its_own_cube() {
        let cube = sum();
        let strided = CubeStridedReduceMicrokernel::new(cube.item, cube.lanes, cube.planes);
        assert_eq!(cube.as_strided(), strided);
    }

    #[test]
    fn its_settings_display_their_planes() {
        let settings = CubeStagedReduceMicrokernelSettings { plane_count: 4 };
        assert_eq!(settings.to_string(), "planes=4");
    }

    #[test]
    fn across_rows_caps_lines_to_shared_memory_budget() {
        const LANE_COUNT: usize = 32;
        const PLANE_COUNT: usize = 4;
        const LINE_LANE_COUNT: usize = 1;
        const ROW_COUNT: usize = 64;
        let hw = devices::m2_pro();
        let across = ReduceWorkItem {
            lines_along: BATCH,
            ..ReduceWorkItem::along_f32(ReduceOperation::ArgTopK { k: 64 })
        };
        let cube = CubeStagedReduceMicrokernel::new(across, LANE_COUNT, PLANE_COUNT).across_rows(
            &hw,
            LINE_LANE_COUNT,
            ROW_COUNT,
        );
        assert!(
            cube.shared_memory_bytes_at_lane_count(LINE_LANE_COUNT) <= hw.shared_memory_budget()
        );
        assert!(cube.lines_across() > 1);
    }
}
