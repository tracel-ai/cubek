use super::CubeGroupsRmsNormMicrokernelSettings;
use super::microkernel::cube_groups_rms_norm_microkernel;
use crate::rms_norm::{RmsNormOperand, RmsNormWorkItem};
use crate::row_store::{CubeStage, RunShare};
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A cube's rows, each owned by a group of its units that need not be a plane: each unit holds its
/// lines in registers, and a group's partials sum by plane instructions where the device commits
/// to a plane width, else through the cube's shared memory.
///
/// Under a plain store it asks nothing of the hardware: it sums through shared memory where the
/// device has no plane instruction or no width it commits to, and a group of one is a unit owning
/// its row outright, which sums nothing. A packed store's encoding meets through planes
/// ([`RowStore::runs_on`](crate::row_store::RowStore::runs_on)).
///
/// Its units and the row's dim are extents the kernel compiles: each unit sizes its registers by
/// its share of the row, and the autotune key holds the dim exactly.
///
/// # Assumptions
///
/// - Its cube holds groups of [`units`](Self::units) units along `x`, one group a row, the groups
///   along `y`.
///
/// # Guarantees
///
/// - It plans its units' shares at its work item's width, and runs at every narrower width that
///   divides the dim, a unit's share past 16 lines walked in a loop.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeGroupsRmsNormMicrokernel {
    #[cube(comptime)]
    units: usize,
    #[cube(comptime)]
    dim: usize,
    #[cube(comptime)]
    sum: GroupSum,
}

/// How a group's units sum their partials into the row's sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GroupSum {
    /// A group of one: its unit's partial is the row's.
    Alone,
    /// A group within one plane: shuffles between its lanes, no shared memory and no meeting.
    Shuffles,
    /// A group of whole planes, `lanes` units each: each plane sums its lanes, its first lane
    /// leaves the sum in the plane's slot, and every unit adds the group's slots.
    Planes { lanes: usize },
    /// No plane width to count on: one slot a unit, summed in halves, the cube meeting between
    /// every step.
    Halving,
}

impl GroupSum {
    /// How a group of `units` sums on `hw`.
    ///
    /// # Assumptions
    ///
    /// - `units` is a power of two, so a group past a plane is whole planes wherever the plane
    ///   width is a power of two.
    ///
    /// # Guarantees
    ///
    /// - A plane sum only where the device commits to a plane width; [`Halving`](Self::Halving)
    ///   asks nothing of the device.
    pub fn of(hw: &Hardware, units: usize) -> Self {
        match (units, hw.plane_dim()) {
            (1, _) => Self::Alone,
            (units, Ok(lanes)) if units <= lanes as usize => Self::Shuffles,
            (units, Ok(lanes)) if units.is_multiple_of(lanes as usize) => Self::Planes {
                lanes: lanes as usize,
            },
            _ => Self::Halving,
        }
    }

    /// Bytes of shared memory one group of `units` units sums its partials in: one `f32` slot a
    /// plane or a unit, or none.
    pub fn bytes_for_units(&self, units: usize) -> usize {
        let slots = match self {
            Self::Alone | Self::Shuffles => 0,
            Self::Planes { lanes } => units / lanes,
            Self::Halving => units,
        };
        slots * size_of::<f32>()
    }
}

impl CubeGroupsRmsNormMicrokernel {
    /// Units sharing a row.
    ///
    /// # Guarantees
    ///
    /// - A power of two, at most a cube's units and the row's lines at its work item's width.
    pub fn units(&self) -> usize {
        self.units
    }

    /// Bytes of shared memory one group's partials meet in.
    ///
    /// # Guarantees
    ///
    /// - What the kernel allocates for one group, an encoded stage aside.
    pub fn shared_memory(&self) -> usize {
        self.sum.bytes_for_units(self.units)
    }
}

#[cube]
impl CubeGroupsRmsNormMicrokernel {
    /// `out = input / sqrt(mean(input²) + epsilon) · weight` over the cube's rows, a group of its
    /// units each: `input` and `weight` windowed to the cube's `groups` rows, `out` the cube's
    /// window of the output, which its groups write through one store, straight or staged and
    /// encoded as `stage` says, its elements `E`. `cube` is the cube's Region, which it walks
    /// group by group.
    ///
    /// The Scope Instance is one cube: every unit reads its lines of `input` and `weight`, and a
    /// group sums through shuffles or its own run of shared memory. Its barriers span the cube:
    /// none a row under a group of one or within a plane, one a row across planes when
    /// `groups == 1` (two when `groups > 1`), one a step plus one (`groups == 1`) or two
    /// (`groups > 1`) when halving, and two more under an encoded stage.
    ///
    /// # Assumptions
    ///
    /// - `weight` and `out` bind at `input`'s width, and it divides the dim.
    /// - `cube` yields at most one group per unit, so each group's shared reduction slots are
    ///   never reused by a second iteration within the call.
    /// - Every unit of the cube calls `rms_norm` at most once per cube, in uniform control flow.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm<E: Float>(
        &self,
        cube: &Region,
        input: &Tile,
        weight: &Tile,
        out: &Tile,
        epsilon: f32,
        #[comptime] groups: usize,
        #[comptime] stage: CubeStage,
    ) {
        let size!(N) = input.vector_size();
        cube_groups_rms_norm_microkernel::<E, N>(
            cube,
            input,
            weight,
            out,
            epsilon,
            comptime!(RunShare {
                elements: self.dim,
                units: self.units
            }),
            self.sum,
            groups,
            stage,
        )
    }
}

impl CubeGroupsRmsNormMicrokernel {
    /// How a unit's share of the row lies.
    fn share(&self) -> RunShare {
        RunShare {
            elements: self.dim,
            units: self.units,
        }
    }
}

/// Its units.
impl core::fmt::Display for CubeGroupsRmsNormMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={}", self.units)
    }
}

impl Microkernel for CubeGroupsRmsNormMicrokernel {
    type WorkItem = RmsNormWorkItem;
    type Settings = CubeGroupsRmsNormMicrokernelSettings;
    type Operand = RmsNormOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "none: the cube's groups ask nothing of the device, so every device runs one";

    /// Groups of each unit count a round times
    /// ([`TARGETS`](CubeGroupsRmsNormMicrokernelSettings::TARGETS)).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::TARGETS.into()
    }

    /// The group the settings target, each a power of two: grown to keep each unit's share within
    /// 16 lines, bounded by the row's lines and a cube's units, summing by plane instructions
    /// where the device commits to a plane width and through shared memory elsewhere. Where a
    /// cube's units cannot hold the row within that bound, each walks its longer share in a loop:
    /// every device runs it.
    fn candidates(
        hw: &Hardware,
        item: &RmsNormWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let lines = item.lines();
        let max_units = hw.properties.hardware.max_units_per_cube as usize;
        let needed = lines
            .div_ceil(RunShare::MAX_UNROLLED_LINES)
            .next_power_of_two();
        let ceiling = RunShare::units_within(lines.min(max_units));
        let units = RunShare::units_within(settings.units.get())
            .max(needed)
            .min(ceiling);
        core::iter::once(Self {
            units,
            dim: item.dim,
            sum: GroupSum::of(hw, units),
        })
    }

    /// Every operand along the whole row ([`RmsNormOperand::along_run`]).
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RmsNormOperand>) {
        for requirement in RmsNormOperand::along_run(self.dim) {
            vectorization.require(requirement);
        }
    }

    /// Its units hold their share of the row in registers at the item's width. The reads are its
    /// routine's to count, which places its groups.
    fn estimate(
        &self,
        item: &RmsNormWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(item.held_work(self.share()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row_store::RowStore;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    /// A group of one unit sums nothing: the unit owns its row.
    #[test]
    fn a_group_of_one_sums_alone() {
        assert_eq!(GroupSum::of(&devices::m2_pro(), 1), GroupSum::Alone);
    }

    /// A group within one plane sums by shuffles, in no shared memory.
    #[test]
    fn a_group_within_a_plane_sums_by_shuffles() {
        let m2 = devices::m2_pro();
        let lanes = m2.plane_dim().unwrap() as usize;
        assert_eq!(GroupSum::of(&m2, lanes / 2), GroupSum::Shuffles);
        assert_eq!(GroupSum::of(&m2, lanes), GroupSum::Shuffles);
        assert_eq!(GroupSum::Shuffles.bytes_for_units(lanes), 0);
    }

    /// A group of whole planes sums through one `f32` slot a plane.
    #[test]
    fn a_group_of_whole_planes_sums_through_a_slot_a_plane() {
        let m2 = devices::m2_pro();
        let lanes = m2.plane_dim().unwrap() as usize;
        assert_eq!(GroupSum::of(&m2, 8 * lanes), GroupSum::Planes { lanes });
        assert_eq!(GroupSum::Planes { lanes }.bytes_for_units(8 * lanes), 32);
    }

    /// A group halves through one `f32` slot a unit where the device commits to no plane width.
    #[test]
    fn a_group_halves_where_the_device_commits_to_no_plane_width() {
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            assert_eq!(GroupSum::of(&hw, 64), GroupSum::Halving);
        }
        assert_eq!(GroupSum::Halving.bytes_for_units(64), 256);
    }

    /// A row longer than a cube's units hold within their unrolled walk's bound takes every unit
    /// a cube holds, each walking its longer share in a loop, rather than being declined.
    #[test]
    fn a_row_past_what_a_cubes_units_unroll_takes_the_whole_cube() {
        let hw = devices::m2_pro();
        let item = RmsNormWorkItem {
            element: ElemType::Float(FloatKind::F32),
            dim: 262144,
            store: RowStore::Plain,
            lane_count: 4,
        };
        let microkernel = CubeGroupsRmsNormMicrokernel::best(
            &hw,
            &item,
            &CubeGroupsRmsNormMicrokernelSettings::DEFAULT,
        )
        .expect("every device runs the groups");
        let units = hw.properties.hardware.max_units_per_cube as usize;
        assert_eq!(microkernel.units(), units);
        assert!(
            microkernel.share().per_unit_at_width(item.lane_count) > RunShare::MAX_UNROLLED_LINES
        );
    }

    /// A group holds no unit's share past the bound where a cube's units hold the row within it:
    /// it grows past the units its setting targets.
    #[test]
    fn a_group_grows_to_hold_its_row_within_the_bound() {
        let hw = devices::m2_pro();
        let item = RmsNormWorkItem {
            element: ElemType::Float(FloatKind::F32),
            dim: 16384,
            store: RowStore::Plain,
            lane_count: 4,
        };
        let microkernel = CubeGroupsRmsNormMicrokernel::best(
            &hw,
            &item,
            &CubeGroupsRmsNormMicrokernelSettings::with_units(1),
        )
        .unwrap();
        assert_eq!(microkernel.units(), 256);
        assert_eq!(
            microkernel.share().per_unit_at_width(item.lane_count),
            RunShare::MAX_UNROLLED_LINES
        );
    }
}
