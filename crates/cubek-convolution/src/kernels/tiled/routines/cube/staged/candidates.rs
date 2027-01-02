use crate::kernels::tiled::{CubeStagedConvSettings, InstructionShape};
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubek_microkernel::matmul::cube::{CubeStagedMatmulMicrokernelSettings, MatmulPlaneLayout};
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_std::{Hardware, Instructions, UNIT_REGISTERS, manual_mma};

/// The share of a unit's registers the accumulators take, the rest left to the operand fragments,
/// the stage reads and the addressing. It stays below the unit's limit.
const ACCUMULATOR_REGISTER_SHARE: usize = 4;

/// The counts every other candidate moves one setting off: two fragments along each dimension on
/// two planes along each.
const BASE_FRAGMENTS: PlaneFragmentMatmulMicrokernelSettings =
    PlaneFragmentMatmulMicrokernelSettings::grid(2, 2, 1);
const BASE_PLANES: MatmulPlaneLayout = MatmulPlaneLayout::new(2, 2);

/// Planes along the rows by along the columns: one by two, and one by one.
const NARROW_PLANES: MatmulPlaneLayout = MatmulPlaneLayout::new(1, 2);
const ONE_PLANE: MatmulPlaneLayout = MatmulPlaneLayout::new(1, 1);

/// Planes down the rows of a tall flattened setting.
const TALL_PLANE_COUNT: usize = 4;

/// The planes a flattened setting holds besides the base's: four down the rows by two and by four
/// along the columns. Flattening the batch into the rows gives a small map enough rows for cubes
/// this tall.
const FLATTENED_PLANES: [MatmulPlaneLayout; 2] = [
    MatmulPlaneLayout::new(TALL_PLANE_COUNT, BASE_PLANES.along_n.get()),
    MatmulPlaneLayout::new(TALL_PLANE_COUNT, TALL_PLANE_COUNT),
];

/// Fragments along each dimension of a wide plane.
const WIDE_FRAGMENT_COUNT: usize = 4;

/// Four fragments along each dimension, the grid the matmul's staged cube leads with: each
/// fragment a plane loads feeds four instructions. Its few planes fill a stage of one step
/// quickly, where a longer one keeps them filling.
const WIDE_FRAGMENTS: PlaneFragmentMatmulMicrokernelSettings =
    PlaneFragmentMatmulMicrokernelSettings::grid(WIDE_FRAGMENT_COUNT, WIDE_FRAGMENT_COUNT, 1);

/// Four planes down the rows, one along the columns: on [`WIDE_FRAGMENTS`], boxes tall enough to
/// share each stage of the rhs widely while covering few output channels.
const COLUMN_PLANES: MatmulPlaneLayout = MatmulPlaneLayout::new(TALL_PLANE_COUNT, 1);

/// Boxes of [`WIDE_FRAGMENT_COUNT`] fragments down the rows covering fewer channels than
/// [`WIDE_FRAGMENTS`] on the base's planes: 64, 32 and 96 on an instruction of 16 columns. A box
/// wider than the output's channels multiplies columns nobody reads.
const NARROW_BOXES: [(PlaneFragmentMatmulMicrokernelSettings, MatmulPlaneLayout); 3] = [
    (WIDE_FRAGMENTS, MatmulPlaneLayout::new(2, 1)),
    (tall_fragments(2), COLUMN_PLANES),
    (tall_fragments(3), BASE_PLANES),
];

/// As many fragments down the rows as [`WIDE_FRAGMENTS`], `columns` along the columns.
const fn tall_fragments(columns: usize) -> PlaneFragmentMatmulMicrokernelSettings {
    PlaneFragmentMatmulMicrokernelSettings::grid(WIDE_FRAGMENT_COUNT, columns, 1)
}

/// One fragment down the rows by the base's along the columns, and one alone.
const SHORTEST_FRAGMENTS: PlaneFragmentMatmulMicrokernelSettings =
    PlaneFragmentMatmulMicrokernelSettings::grid(
        FEWEST_ROW_FRAGMENT_COUNT,
        BASE_FRAGMENTS.along_n.get(),
        1,
    );
/// The smallest box a plane holds, of a gradient too small for several.
const ONE_FRAGMENT: PlaneFragmentMatmulMicrokernelSettings =
    PlaneFragmentMatmulMicrokernelSettings::grid(1, 1, 1);

/// Planes across the taps of a weight gradient whose channels are too few to fill a cube.
const PLANES_ACROSS_TAPS: usize = 2;

/// Instruction steps of a middling stage: a longer stage of wide boxes can take so much shared
/// memory that a processor holds only one cube.
const MIDDLING_STAGE_STEPS: NonZeroUsize = NonZeroUsize::new(2).unwrap();

/// The counts of row fragments tried besides the base's.
const OTHER_ROW_FRAGMENT_COUNTS: [usize; 2] = [FEWEST_ROW_FRAGMENT_COUNT, 4];

/// One fragment down the rows: the shortest boxes, which double the cubes over an output too small
/// to fill the device, such as a weight backward's.
const FEWEST_ROW_FRAGMENT_COUNT: usize = 1;

/// The settings worth measuring on a device: a base setting and, around it, each setting moved off
/// it one at a time (the rows' fragments crossed with the ring, which share one budget; the
/// planes; a plane's fragments grown to the register budget down the rows; planes across the
/// output rows over the instruction of fewest rows; the batch and the output positions flattened
/// into the rows, on the base's planes, on taller grids of them and in the shortest boxes, the
/// rows of those boxes' stages in order too, each flattened setting with and without the ring;
/// the flattened base on [`WIDE_FRAGMENTS`], with stages of the default length, of one step and of
/// two, the last on [`COLUMN_PLANES`] too), then the [`NARROW_BOXES`] of the largest instruction.
/// Other interactions between those moves are not listed. The device prunes the list; the problem
/// only orders it.
#[derive(Debug)]
pub struct CubeStagedConvSettingsLister<'a> {
    hw: &'a Hardware,
    plane_unit_count: usize,
}

impl<'a> CubeStagedConvSettingsLister<'a> {
    /// The list for `hw`, or `None` where it commits to no plane width, which no matrix
    /// instruction runs without.
    pub fn on(hw: &'a Hardware) -> Option<Self> {
        let plane_unit_count = hw.plane_dim().ok()? as usize;
        Some(Self {
            hw,
            plane_unit_count,
        })
    }

    /// Every candidate, the base first: the settings around the base of each instruction the
    /// device offers, then the base of the largest at one element a read and its narrow boxes.
    pub fn list(&self) -> Vec<CubeStagedConvSettings> {
        let instructions: Vec<_> = self.instruction_shapes().collect();
        let narrowest = instructions
            .iter()
            .enumerate()
            .min_by_key(|(_, shape)| shape.row_cells)
            .map(|(position, _)| position);
        let around = instructions
            .iter()
            .enumerate()
            .flat_map(|(position, shape)| {
                let across = narrowest == Some(position);
                self.around(Self::base(shape), shape, across)
                    .into_iter()
                    .map(move |settings| (settings, shape))
            });
        let one_wide = instructions
            .first()
            .map(|largest| (Self::base(largest).width_one(), largest));
        let mut list = Vec::new();
        let narrow = instructions.first().into_iter().flat_map(|largest| {
            NARROW_BOXES
                .map(|(fragments, planes)| (Self::narrow(largest, fragments, planes), largest))
        });
        for (settings, shape) in around.chain(one_wide).chain(narrow) {
            if self.fits(shape, &settings) && !list.contains(&settings) {
                list.push(settings);
            }
        }
        list
    }

    /// The settings measured fastest for some weight gradient cut into parts, those the device
    /// holds of its largest instruction: the flattened base, its shortest boxes, [`WIDE_FRAGMENTS`]
    /// with middling stages, and two planes across the taps for the smallest gradients.
    pub fn list_of_parts(&self) -> Vec<CubeStagedConvSettings> {
        let Some(largest) = self.instruction_shapes().next() else {
            return Vec::new();
        };
        let boxed = |fragments| {
            CubeStagedConvSettings::new(largest.row_cells, fragments, BASE_PLANES).flattened()
        };
        let across = CubeStagedConvSettings::new(largest.row_cells, ONE_FRAGMENT, ONE_PLANE);
        [
            boxed(BASE_FRAGMENTS),
            boxed(SHORTEST_FRAGMENTS),
            Self::narrow(&largest, WIDE_FRAGMENTS, BASE_PLANES),
            across.across(PLANES_ACROSS_TAPS),
        ]
        .into_iter()
        .filter(|settings| self.fits(&largest, settings))
        .collect()
    }
}

impl<'a> CubeStagedConvSettingsLister<'a> {
    /// The instructions the device offers through either set, one for each count of rows of each
    /// triple of elements, the one contracting the most first: a row count's columns and depth
    /// are the triple's own, not those of whichever element's shape came first. Which of them a
    /// problem runs is the tile's pick, so a setting whose rows it passes over is declined.
    fn instruction_shapes(&self) -> impl Iterator<Item = InstructionShape> {
        let configs: Vec<_> = self
            .hw
            .properties
            .features
            .matmul
            .cmma
            .iter()
            .copied()
            .chain(manual_mma(self.hw))
            .largest_first()
            .collect();
        let mut seen: Vec<(ElemType, ElemType, ElemType, u32)> = Vec::new();
        configs
            .into_iter()
            .filter(move |config| {
                let key = (config.a_type, config.b_type, config.cd_type, config.m);
                let fresh = !seen.contains(&key);
                seen.push(key);
                fresh
            })
            .map(|config| InstructionShape {
                row_cells: config.m as usize,
                column_cells: config.n as usize,
                depth_cells: config.k as usize,
            })
    }

    /// The base setting of an instruction of `shape`.
    fn base(shape: &InstructionShape) -> CubeStagedConvSettings {
        CubeStagedConvSettings::new(shape.row_cells, BASE_FRAGMENTS, BASE_PLANES)
    }

    /// Boxes of `fragments` on `planes` of an instruction of `shape`, flattened, with middling stages.
    fn narrow(
        shape: &InstructionShape,
        fragments: PlaneFragmentMatmulMicrokernelSettings,
        planes: MatmulPlaneLayout,
    ) -> CubeStagedConvSettings {
        CubeStagedConvSettings {
            stage_steps: MIDDLING_STAGE_STEPS,
            ..CubeStagedConvSettings::new(shape.row_cells, fragments, planes).flattened()
        }
    }

    /// The settings around `base`, an instruction of `shape`; `across` adds those with the planes
    /// spent across the output rows.
    fn around(
        &self,
        base: CubeStagedConvSettings,
        shape: &InstructionShape,
        across: bool,
    ) -> Vec<CubeStagedConvSettings> {
        let count = |count: usize| NonZeroUsize::new(count).expect("a count is not zero");
        let with = |plane: PlaneFragmentMatmulMicrokernelSettings, planes: MatmulPlaneLayout| {
            CubeStagedConvSettings {
                microkernel: CubeStagedMatmulMicrokernelSettings {
                    plane,
                    planes,
                    ..base.microkernel
                },
                ..base
            }
        };
        let fragments = base.microkernel.plane;
        let planes = base.microkernel.planes;
        let with_rows = |rows: usize| {
            let plane = PlaneFragmentMatmulMicrokernelSettings {
                along_m: count(rows),
                ..fragments
            };
            with(plane, planes)
        };
        let base_rows = fragments.along_m.get();
        let mut around = Vec::new();
        for rows in [base_rows].into_iter().chain(OTHER_ROW_FRAGMENT_COUNTS) {
            around.push(with_rows(rows));
            if rows <= base_rows {
                around.push(with_rows(rows).double_ring());
            }
        }
        for planes in [NARROW_PLANES, ONE_PLANE] {
            around.push(with(fragments, planes));
        }
        let shortest = with_rows(FEWEST_ROW_FRAGMENT_COUNT).flattened();
        let flattened = [planes]
            .into_iter()
            .chain(FLATTENED_PLANES)
            .map(|planes| with(fragments, planes).flattened())
            .chain([shortest, shortest.rows_in_order()]);
        for settings in flattened {
            around.push(settings);
            around.push(settings.double_ring());
        }
        let wide = with(WIDE_FRAGMENTS, planes).flattened();
        around.push(wide);
        around.push(wide.short_stages());
        for settings in [wide, with(WIDE_FRAGMENTS, COLUMN_PLANES).flattened()] {
            around.push(CubeStagedConvSettings {
                stage_steps: MIDDLING_STAGE_STEPS,
                ..settings
            });
        }
        let grown = PlaneFragmentMatmulMicrokernelSettings {
            along_m: count(self.fragments_in_budget(shape)),
            along_n: NonZeroUsize::MIN,
            ..fragments
        };
        around.push(with(grown, NARROW_PLANES));
        around.extend(Self::across_rows(
            &with,
            fragments,
            self.planes_across(),
            across,
        ));
        around
    }

    /// One instruction a plane, the planes spent across the output rows; nothing unless `across`.
    fn across_rows(
        with: &impl Fn(
            PlaneFragmentMatmulMicrokernelSettings,
            MatmulPlaneLayout,
        ) -> CubeStagedConvSettings,
        fragments: PlaneFragmentMatmulMicrokernelSettings,
        planes_across: usize,
        across: bool,
    ) -> Vec<CubeStagedConvSettings> {
        if !across {
            return Vec::new();
        }
        let one = PlaneFragmentMatmulMicrokernelSettings {
            along_m: NonZeroUsize::MIN,
            along_n: NonZeroUsize::MIN,
            ..fragments
        };
        let alone = with(one, ONE_PLANE);
        Self::counts_up_to(planes_across)
            .map(|planes| alone.across(planes))
            .collect()
    }

    /// Registers of a unit the accumulators of a plane grown down the rows take. No runtime reports
    /// a unit's register file, so this assumes the one [`UNIT_REGISTERS`] names for every device.
    fn accumulator_register_budget(&self) -> usize {
        UNIT_REGISTERS as usize / ACCUMULATOR_REGISTER_SHARE
    }

    /// Registers of a unit the accumulators of a listed setting take at most: half, which
    /// [`WIDE_FRAGMENTS`] of the largest instruction fill, the operand fragments and the
    /// addressing in the other.
    fn accumulator_register_limit(&self) -> usize {
        (UNIT_REGISTERS as usize).div_ceil(2)
    }

    /// Registers one fragment of `shape` takes in each unit of a plane.
    fn fragment_registers(&self, shape: &InstructionShape) -> usize {
        (shape.row_cells * shape.column_cells / self.plane_unit_count.max(1)).max(1)
    }

    /// The most fragments of `shape` a plane holds along the rows with one along the columns,
    /// within the register budget.
    fn fragments_in_budget(&self, shape: &InstructionShape) -> usize {
        (self.accumulator_register_budget() / self.fragment_registers(shape)).max(1)
    }

    /// The planes a cube holds along the across dimension at most: the device's count of planes for
    /// a cube of its full units.
    fn planes_across(&self) -> usize {
        let hardware = &self.hw.properties.hardware;
        self.hw.plane_count_per_cube(
            hardware.max_units_per_cube as usize,
            self.plane_unit_count as u32,
        ) as usize
    }

    /// The counts from two to `most` worth trying: the powers of two, and every count in the top
    /// octave, since the extents a map is cut into are rarely powers of two.
    fn counts_up_to(most: usize) -> impl Iterator<Item = usize> {
        (2..=most).filter(move |count| count.is_power_of_two() || *count > most / 2)
    }

    /// The bytes of the widest operand element a stage holds. The list is the device's, before any
    /// problem names its elements, so it assumes none is wider than `f32`: a stage of wider
    /// elements that does not fit is refused when it is prepared.
    fn widest_element_bytes() -> usize {
        ElemType::Float(FloatKind::F32).size()
    }

    /// Whether the device holds `settings` of `shape`: its plane count in a cube, its accumulators
    /// in a unit's registers, and one step of its stages, at the widest element and unpadded, in
    /// shared memory. The rhs counts once: a convolution holding a block of it per position
    /// across is refused by its grid where those do not fit.
    fn fits(&self, shape: &InstructionShape, settings: &CubeStagedConvSettings) -> bool {
        let (fragments, planes) = (&settings.microkernel.plane, &settings.microkernel.planes);
        let (along_m, along_n) = (fragments.along_m.get(), fragments.along_n.get());
        let registers = along_m * along_n * self.fragment_registers(shape);
        let rows = shape.row_cells * along_m * planes.along_m.get();
        let columns = shape.column_cells * along_n * planes.along_n.get();
        let positions = rows * settings.across.get();
        // Every stage in flight in a slot of its own: the most a ring of them holds.
        let step = settings.microkernel.pipelining.stage_count()
            * (positions + columns)
            * shape.depth_cells
            * Self::widest_element_bytes();
        registers <= self.accumulator_register_limit()
            && settings.planes() <= self.hw.full_cube_planes()
            && step <= self.hw.shared_memory_budget()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::tiled::routines::test_support::{cmma_only, nvidia};
    use cubecl::tile::stage::Pipelining;
    use cubek_std::devices::topology;

    fn list(hw: &Hardware) -> Vec<CubeStagedConvSettings> {
        CubeStagedConvSettingsLister::on(hw)
            .expect("the device commits to a plane width")
            .list()
    }

    fn most_across(hw: &Hardware) -> usize {
        list(hw)
            .iter()
            .map(|settings| settings.across.get())
            .max()
            .expect("the device lists settings")
    }

    /// The list holds each setting once: a race never measures the same candidate twice.
    #[test]
    fn the_list_holds_each_setting_once() {
        for hw in [nvidia(), cmma_only()] {
            let listed = list(&hw);
            for (index, settings) in listed.iter().enumerate() {
                assert!(
                    !listed[..index].contains(settings),
                    "{settings} is listed twice"
                );
            }
        }
    }

    /// The base is the first of the list: the largest instruction over 2x2 fragments on 2x2 planes.
    #[test]
    fn the_base_comes_first() {
        let base = list(&nvidia())[0];
        let microkernel = base.microkernel;
        assert_eq!(
            microkernel.plane,
            PlaneFragmentMatmulMicrokernelSettings::grid(2, 2, 1)
        );
        assert_eq!(microkernel.planes, MatmulPlaneLayout::new(2, 2));
        assert_eq!(base.across, NonZeroUsize::MIN);
        assert_eq!(microkernel.pipelining, Pipelining::SINGLE);
    }

    /// A device lists the instructions it offers and no others: without the 8x32 no setting takes
    /// eight rows.
    #[test]
    fn a_device_lists_only_the_instructions_it_offers() {
        let eight = NonZeroUsize::new(8).unwrap();
        assert!(list(&nvidia()).iter().any(|s| s.rows == eight));
        let list = list(&cmma_only());
        assert!(!list.is_empty());
        for settings in list {
            assert_ne!(settings.rows, eight, "{settings}");
        }
    }

    /// A cube of fewer planes drops the large across splits.
    #[test]
    fn a_cube_of_fewer_planes_drops_the_large_across_splits() {
        let mut small = nvidia();
        topology(&mut small).max_units_per_cube = 128;
        assert!(most_across(&small) <= 4);
    }

    /// A full cube lists the splits that cut a map of seven rows and of eight.
    #[test]
    fn a_full_cube_lists_the_splits_that_cut_seven_and_eight_rows() {
        assert!(most_across(&nvidia()) >= 7);
        let across: Vec<_> = list(&nvidia())
            .iter()
            .map(|settings| settings.across.get())
            .collect();
        assert!(across.contains(&7) && across.contains(&8));
    }

    /// Flattened settings are listed with two stages in flight too.
    #[test]
    fn the_flattened_base_is_listed_with_two_stages_in_flight() {
        let list = list(&nvidia());
        assert!(list.contains(&list[0].flattened().double_ring()));
    }

    /// The flattened base is listed on four by four fragments, with stages of one step too.
    #[test]
    fn the_flattened_base_is_listed_on_wide_fragments() {
        let list = list(&nvidia());
        let mut wide = list[0].flattened();
        wide.microkernel.plane = WIDE_FRAGMENTS;
        assert!(list.contains(&wide));
        assert!(list.contains(&wide.short_stages()));
    }

    /// The wide fragments are listed with stages of two steps, on the base's planes and in one
    /// column of them.
    #[test]
    fn the_wide_fragments_are_listed_with_stages_of_two_steps() {
        let list = list(&nvidia());
        let mut middling = list[0].flattened();
        middling.microkernel.plane = WIDE_FRAGMENTS;
        middling.stage_steps = MIDDLING_STAGE_STEPS;
        assert!(list.contains(&middling));
        middling.microkernel.planes = COLUMN_PLANES;
        assert!(list.contains(&middling));
    }

    /// Boxes of 32, 64 and 96 columns are listed, for outputs of few channels.
    #[test]
    fn boxes_of_few_columns_are_listed() {
        let list = list(&nvidia());
        for (fragments, planes) in NARROW_BOXES {
            let mut narrow = list[0].flattened();
            narrow.microkernel.plane = fragments;
            narrow.microkernel.planes = planes;
            narrow.stage_steps = MIDDLING_STAGE_STEPS;
            assert!(list.contains(&narrow), "{narrow}");
        }
    }

    /// Moving one setting at a time off the base keeps the list short.
    #[test]
    fn the_list_stays_short() {
        let len = list(&nvidia()).len();
        assert!((15..=54).contains(&len), "{len} settings");
    }

    /// Each instruction's base is also listed with the output positions flattened into its rows.
    #[test]
    fn every_base_is_listed_flattened() {
        let list = list(&nvidia());
        let bases = list
            .iter()
            .map(|s| CubeStagedConvSettings::new(s.rows.get(), BASE_FRAGMENTS, BASE_PLANES))
            .filter(|base| list.contains(base));
        for base in bases {
            assert!(list.contains(&base.flattened()), "{base}");
        }
    }

    /// Every setting's planes fit in a cube of the device.
    #[test]
    fn every_setting_fits_the_cube() {
        let hw = nvidia();
        for settings in list(&hw) {
            assert!(settings.planes() <= hw.full_cube_planes(), "{settings}");
        }
    }
}
