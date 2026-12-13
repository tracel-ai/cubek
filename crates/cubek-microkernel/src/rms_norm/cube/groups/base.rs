use super::UnitGroupRmsNormMicrokernelSettings;
use super::microkernel::unit_group_rms_norm_microkernel;
use crate::rms_norm::held_row::HeldRowShape;
use crate::rms_norm::{RmsNormOperand, RmsNormWorkItem};
use crate::row_store::CubeStage;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A cube's rows, each owned by a group of its units that need not be a plane: each unit holds its
/// lines in registers, and a group's partials sum as [`GroupSum`] says, by plane instructions where
/// the device commits to a plane width, else through the cube's shared memory.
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
///   divides the dim, a unit's share past
///   [`MAX_LINES_PER_UNIT`](HeldRowShape::MAX_LINES_PER_UNIT) lines walked in a loop.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitGroupRmsNormMicrokernel {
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
    /// How a group of `units`, a power of two, sums on `hw`.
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

    /// `f32` slots one group of `units` units sums its partials in.
    pub fn slots(&self, units: usize) -> usize {
        match self {
            Self::Alone | Self::Shuffles => 0,
            Self::Planes { lanes } => units / lanes,
            Self::Halving => units,
        }
    }
}

impl UnitGroupRmsNormMicrokernel {
    /// Units sharing a row.
    pub fn units(&self) -> usize {
        self.units
    }

    /// How a group's units sum their partials.
    pub fn sum(&self) -> GroupSum {
        self.sum
    }

    /// Bytes of shared memory one group's partials meet in.
    pub fn shared_memory(&self) -> usize {
        self.sum.slots(self.units) * size_of::<f32>()
    }
}

impl UnitGroupRmsNormMicrokernel {
    /// How a unit's share of the row lies.
    fn held_row(&self) -> HeldRowShape {
        HeldRowShape {
            elements: self.dim,
            units: self.units,
        }
    }
}

#[cube]
impl UnitGroupRmsNormMicrokernel {
    /// `out = input / sqrt(mean(input²) + epsilon) · weight` over the cube's rows, a group of its
    /// units each: `input` and `weight` windowed to the cube's `groups` rows, `out` the cube's
    /// window of the output, which its groups write through one store, straight or staged and
    /// encoded as `stage` says, its lines `N` elements of `E` wide. `cube` is the cube's Region,
    /// which it walks group by group.
    ///
    /// The Scope Instance is one cube: every unit reads its lines of `input` and `weight`, and a
    /// group sums through shuffles or its own run of shared memory ([`GroupSum`]). Its barriers
    /// span the cube: none a row under a group of one or within a plane, two a row across planes,
    /// one a step and two more when halving, and one more under an encoded stage.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm<E: Float, N: Size>(
        &self,
        cube: &Region,
        input: &Tile,
        weight: &Tile,
        out: &Tile,
        epsilon: f32,
        #[comptime] groups: usize,
        #[comptime] stage: CubeStage,
    ) {
        unit_group_rms_norm_microkernel::<E, N>(
            cube,
            input,
            weight,
            out,
            epsilon,
            comptime!(HeldRowShape {
                elements: self.dim,
                units: self.units
            }),
            self.sum,
            self.dim,
            groups,
            stage,
        )
    }
}

/// Its units.
impl core::fmt::Display for UnitGroupRmsNormMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={}", self.units)
    }
}

impl Microkernel for UnitGroupRmsNormMicrokernel {
    type WorkItem = RmsNormWorkItem;
    type Settings = UnitGroupRmsNormMicrokernelSettings;
    type Operand = RmsNormOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the cube's groups ask nothing of the hardware";

    /// The default, then groups of fewer units, down to a unit a row: what a prompt's many rows
    /// want, each short enough for few units to hold.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        [256, 64, 16, 1]
            .map(UnitGroupRmsNormMicrokernelSettings::with_units)
            .into()
    }

    /// The group the settings target, each a power of two: grown to keep each unit's share within
    /// [`MAX_LINES_PER_UNIT`](HeldRowShape::MAX_LINES_PER_UNIT) lines, bounded by the row's lines
    /// and a cube's units, summing as the device allows ([`GroupSum::of`]). Where a cube's units
    /// cannot hold the row within that bound, each walks its longer share in a loop: every device
    /// runs it.
    fn candidates(
        hw: &Hardware,
        item: &RmsNormWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let power_below = |count: usize| 1usize << count.max(1).ilog2();
        let lines = item.lines();
        let needed = lines
            .div_ceil(HeldRowShape::MAX_LINES_PER_UNIT)
            .next_power_of_two();
        let ceiling = power_below(lines).min(power_below(
            hw.properties.hardware.max_units_per_cube as usize,
        ));
        let units = power_below(settings.units.get()).max(needed).min(ceiling);
        core::iter::once(Self {
            units,
            dim: item.dim,
            sum: GroupSum::of(hw, units),
        })
    }

    /// Every operand along the whole row ([`RmsNormOperand::require_along_run`]).
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RmsNormOperand>) {
        RmsNormOperand::require_along_run(self.dim, vectorization);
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
        estimate.work = Some(self.held_row().work_at_width(item.width, item.element));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row_store::RowStore;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    /// A group sums by plane instructions only where the device commits to a plane width: within
    /// one plane by shuffles, across whole planes through one slot a plane, and through one slot
    /// a unit everywhere else.
    #[test]
    fn a_group_sums_by_planes_where_the_device_commits_to_a_width() {
        let m2 = devices::m2_pro();
        let lanes = m2.plane_dim().unwrap() as usize;
        assert_eq!(GroupSum::of(&m2, 1), GroupSum::Alone);
        assert_eq!(GroupSum::of(&m2, lanes / 2), GroupSum::Shuffles);
        assert_eq!(GroupSum::of(&m2, lanes), GroupSum::Shuffles);
        assert_eq!(GroupSum::of(&m2, 8 * lanes), GroupSum::Planes { lanes });
        assert_eq!(GroupSum::Planes { lanes }.slots(8 * lanes), 8);
        assert_eq!(GroupSum::Shuffles.slots(lanes), 0);
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            assert_eq!(GroupSum::of(&hw, 64), GroupSum::Halving);
            assert_eq!(GroupSum::Halving.slots(64), 64);
        }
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
            width: 4,
        };
        let microkernel = UnitGroupRmsNormMicrokernel::best(
            &hw,
            &item,
            &UnitGroupRmsNormMicrokernelSettings::DEFAULT,
        )
        .expect("every device runs the groups");
        let units = hw.properties.hardware.max_units_per_cube as usize;
        assert_eq!(microkernel.units(), units);
        assert!(
            microkernel.held_row().per_unit_at_width(item.width) > HeldRowShape::MAX_LINES_PER_UNIT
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
            width: 4,
        };
        let microkernel = UnitGroupRmsNormMicrokernel::best(
            &hw,
            &item,
            &UnitGroupRmsNormMicrokernelSettings::with_units(1),
        )
        .unwrap();
        assert_eq!(microkernel.units(), 256);
        assert_eq!(
            microkernel.held_row().per_unit_at_width(item.width),
            HeldRowShape::MAX_LINES_PER_UNIT
        );
    }
}
