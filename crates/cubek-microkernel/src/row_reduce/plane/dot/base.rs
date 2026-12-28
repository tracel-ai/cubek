use super::PlaneRowDotMicrokernelSettings;
use super::microkernel::plane_row_dot;
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::{Dimension, Levels, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// Decline returned when [`RowDotWorkItem::reduce_extent_count`] is zero.
pub const ROW_DOT_NO_DIM: Decline = Decline::Unserved {
    why: "the plane row dot product contracts no empty reduction dimension",
};

/// 32-bit registers held per unit: running sum plus one vector line from each input operand.
const ROW_DOT_REGISTER_COUNT: u32 = 3;

/// Operands of [`PlaneRowDotMicrokernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowDotOperand {
    /// First input row buffer.
    Lhs,
    /// Second input row buffer.
    Rhs,
    /// Per-row scalar dot-product output buffer.
    Out,
}

/// Work item describing the dimensions and contracted extent of a unit-per-row dot product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowDotWorkItem {
    /// Dimension indexed across independent rows (one unit per row).
    pub row_dim: Dimension,
    /// Innermost dimension contracted by each row's dot product.
    pub reduce_dim: Dimension,
    /// Optional unit-extent grouping dimension retained in the leaf tiling.
    pub unit_dim: Option<Dimension>,
    /// Number of elements along [`reduce_dim`](Self::reduce_dim).
    pub reduce_extent_count: usize,
}

impl RowDotWorkItem {
    /// Returns the non-zero reduction extent.
    ///
    /// # Errors
    ///
    /// Returns [`ROW_DOT_NO_DIM`] when [`reduce_extent_count`](Self::reduce_extent_count) is zero.
    pub fn reduce_extent(&self) -> Result<NonZeroUsize, Decline> {
        NonZeroUsize::new(self.reduce_extent_count).ok_or(ROW_DOT_NO_DIM)
    }
}

/// Rows owned by one plane, one row per unit, as many rows as the device's committed plane width:
/// each unit computes `Σ_d lhs · rhs` along the whole reduction dimension with zero plane
/// shuffles.
///
/// # Assumptions
///
/// - Every method taking a work item reads the same [`RowDotWorkItem`] passed to
///   [`candidates`](Microkernel::candidates).
///
/// # Guarantees
///
/// - [`row_dot`](Self::row_dot) writes `out = Σ_d lhs · rhs`, summed in `EA`, for every row of
///   the plane, issuing no barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRowDotMicrokernel {
    /// Rows owned by one plane: one row per unit across the committed plane width.
    row_count: NonZeroUsize,
}

#[cube]
impl PlaneRowDotMicrokernel {
    /// Computes one plane's rows, one row per unit, each unit reading its row of `lhs` and `rhs`
    /// and writing `Σ_d lhs · rhs` in `EA` into `out`.
    ///
    /// # Assumptions
    ///
    /// - `plane` is one plane's region of a partitioning holding [`tiling`](Self::tiling) below
    ///   its planes, and every tile is windowed to `plane`.
    ///
    /// # Guarantees
    ///
    /// - Each unit's cell of `out` holds its row's `Σ_d lhs · rhs` summed in `EA`.
    /// - Issues no barrier and performs no plane shuffle.
    pub fn row_dot<EA: Float>(plane: &Region, out: &Tile, lhs: &Tile, rhs: &Tile) {
        plane_row_dot::<EA>(plane, out, lhs, rhs)
    }
}

impl PlaneRowDotMicrokernel {
    /// Returns the levels inside one plane's rows: one row per unit, each spanning the whole
    /// reduction dimension of `item`.
    pub fn tiling(&self, item: &RowDotWorkItem) -> Levels {
        tiling(self, item)
    }

    /// Returns the number of rows owned by one plane (the device's committed plane width).
    pub fn row_count(&self) -> usize {
        self.row_count.get()
    }
}

impl core::fmt::Display for PlaneRowDotMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "rows={}", self.row_count)
    }
}

impl Microkernel for PlaneRowDotMicrokernel {
    type WorkItem = RowDotWorkItem;
    type Settings = PlaneRowDotMicrokernelSettings;
    type Operand = RowDotOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the plane row dot product runs one row per unit on a device \
         that offers plane operations and commits to one plane width";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![Self::Settings::DEFAULT]
    }

    fn admits(item: &RowDotWorkItem) -> Result<(), Decline> {
        item.reduce_extent().map(drop)
    }

    fn candidates(
        hw: &Hardware,
        item: &RowDotWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        item.reduce_extent()
            .ok()
            .and(row_count(hw))
            .map(|row_count| Self { row_count })
            .into_iter()
    }

    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RowDotOperand>) {
        vectorization.require(VectorRequirement::Together {
            operand: RowDotOperand::Lhs,
            with: RowDotOperand::Rhs,
        });
        vectorization.require(VectorRequirement::Elementwise {
            operand: RowDotOperand::Out,
        });
    }

    fn estimate(
        &self,
        _item: &RowDotWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: ROW_DOT_REGISTER_COUNT,
        });
    }
}

/// Builds the per-plane tiling: one unit per row across the committed plane width, each covering
/// the whole reduction dimension.
fn tiling(plane: &PlaneRowDotMicrokernel, item: &RowDotWorkItem) -> Levels {
    let leaf = match item.unit_dim {
        Some(unit_dim) => Levels::leaf(&[
            (item.row_dim, 1),
            (unit_dim, 1),
            (item.reduce_dim, item.reduce_extent_count),
        ]),
        None => Levels::leaf(&[
            (item.row_dim, 1),
            (item.reduce_dim, item.reduce_extent_count),
        ]),
    };
    leaf.units(&[(item.row_dim, plane.row_count.get())])
}

/// Returns the device's committed plane width, or `None` when it commits to none.
fn row_count(hw: &Hardware) -> Option<NonZeroUsize> {
    hw.plane_dim()
        .ok()
        .and_then(|width| NonZeroUsize::new(width as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row_reduce::{D, R};
    use cubek_std::devices;

    fn item(reduce_extent_count: usize) -> RowDotWorkItem {
        RowDotWorkItem {
            row_dim: R,
            reduce_dim: D,
            unit_dim: None,
            reduce_extent_count,
        }
    }

    #[test]
    fn a_plane_owns_as_many_rows_as_its_width() {
        let plane = PlaneRowDotMicrokernel::best(
            &devices::cdna_wave64(),
            &item(64),
            &PlaneRowDotMicrokernelSettings::DEFAULT,
        )
        .expect("a device of 64-wide planes runs the plane row dot product");
        assert_eq!(plane.row_count(), 64);
    }

    #[test]
    fn empty_reduce_dim_declines() {
        let hw = devices::cdna_wave64();
        let settings = PlaneRowDotMicrokernelSettings::DEFAULT;
        assert_eq!(
            PlaneRowDotMicrokernel::best(&hw, &item(0), &settings),
            Err(ROW_DOT_NO_DIM)
        );
    }

    #[test]
    fn a_device_without_one_plane_width_runs_none() {
        for hw in [devices::rdna_range(), devices::wgpu_no_subgroups()] {
            let settings = PlaneRowDotMicrokernelSettings::DEFAULT;
            assert_eq!(
                PlaneRowDotMicrokernel::candidates(&hw, &item(64), &settings).count(),
                0
            );
        }
    }
}
