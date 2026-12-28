use core::fmt::{self, Display};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::{Dimension, Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// 32-bit registers held per unit during plane copy-cast.
const COPY_CAST_REGISTER_COUNT: u32 = 4;

/// Decline returned when [`PlaneCopyCastWorkItem`] has an empty row or column extent.
pub const COPY_CAST_NO_EXTENT: Decline = Decline::Unserved {
    why: "the plane copy-cast microkernel requires non-zero row and column extents",
};

/// Operands of [`PlaneCopyCastMicrokernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneCopyCastOperand {
    /// Primary source tile (typically `f32` accumulation buffer).
    Src0,
    /// Primary destination tile (target element type).
    Dst0,
    /// Optional paired source tile sharing the same row partitioning.
    Src1,
    /// Optional paired destination tile sharing the same row partitioning.
    Dst1,
}

/// Work item describing a 1- or 2-buffer plane tile cast.
///
/// The partitioning omits any head-group dimension so every launched plane copies active rows
/// with zero idle planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneCopyCastWorkItem {
    /// Row dimension partitioned across planes.
    pub row_dim: Dimension,
    /// Primary innermost column dimension.
    pub col0_dim: Dimension,
    /// Number of elements along [`col0_dim`](Self::col0_dim).
    pub col0_extent_count: usize,
    /// Optional second innermost column dimension and extent for paired 2-buffer casts.
    pub col1: Option<(Dimension, usize)>,
}

impl PlaneCopyCastWorkItem {
    /// Validates that all active column extents are non-zero.
    ///
    /// # Errors
    ///
    /// Returns [`COPY_CAST_NO_EXTENT`] when `col0_extent_count == 0` or a paired column extent is
    /// zero.
    pub fn validate(&self) -> Result<(), Decline> {
        if self.col0_extent_count == 0 {
            return Err(COPY_CAST_NO_EXTENT);
        }
        if let Some((_, extent)) = self.col1
            && extent == 0
        {
            return Err(COPY_CAST_NO_EXTENT);
        }
        Ok(())
    }
}

/// Settings for [`PlaneCopyCastMicrokernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneCopyCastMicrokernelSettings {
    /// Rows copied by each plane.
    pub row_count: NonZeroUsize,
}

impl PlaneCopyCastMicrokernelSettings {
    /// Default setting: 16 rows per plane.
    pub const DEFAULT: Self = Self {
        row_count: NonZeroUsize::new(16).expect("non-zero"),
    };
}

impl Default for PlaneCopyCastMicrokernelSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl Display for PlaneCopyCastMicrokernelSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rows={}", self.row_count)
    }
}

/// Plane-scope microkernel casting 1 or 2 floating-point tiles (for example `f32` atomic sum
/// buffers) into target-dtype tiles via [`Tile::copy_cast_from`].
///
/// Its [`tiling`](Self::tiling) covers only the row and column dimensions of the buffers being
/// cast (omitting any head-group dimension), so every launched plane performs active work.
///
/// # Assumptions
///
/// - `plane` is one plane's region of a partitioning holding [`tiling`](Self::tiling) below its
///   planes.
/// - `src0` and `dst0` are windowed to `plane` and share the same vector width; when `src1` and
///   `dst1` are `Some`, they are likewise windowed to `plane` and share one vector width.
/// - `src1` is `Some` if and only if `dst1` is `Some`.
///
/// # Guarantees
///
/// - Every cell of `dst0` in `plane` holds the element cast of `src0`, and when `src1`/`dst1` are
///   present, every cell of `dst1` in `plane` holds the element cast of `src1`.
/// - Issues no barrier and runs on every device with a dispatch plane size.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneCopyCastMicrokernel {
    /// Number of rows copied per plane.
    #[cube(comptime)]
    row_count: NonZeroUsize,
}

impl PlaneCopyCastMicrokernel {
    /// Constructs a plane copy-cast microkernel copying `row_count` rows per plane.
    pub const fn new(row_count: NonZeroUsize) -> Self {
        Self { row_count }
    }

    /// Returns the number of rows copied per plane.
    pub const fn row_count(&self) -> usize {
        self.row_count.get()
    }

    /// Returns the per-plane tiling covering [`row_count`](Self::row_count) rows and the active
    /// column dimension(s) of `item`, omitting any unused head-group axis.
    pub fn tiling(&self, item: &PlaneCopyCastWorkItem) -> Levels {
        match item.col1 {
            Some((col1_dim, col1_extent)) => Levels::leaf(&[
                (item.row_dim, self.row_count.get()),
                (item.col0_dim, item.col0_extent_count),
                (col1_dim, col1_extent),
            ]),
            None => Levels::leaf(&[
                (item.row_dim, self.row_count.get()),
                (item.col0_dim, item.col0_extent_count),
            ]),
        }
    }
}

#[cube]
impl PlaneCopyCastMicrokernel {
    /// Copies and casts `src0` into `dst0` over `plane`, and when `src1`/`dst1` are present,
    /// copies and casts `src1` into `dst1` over the same `plane`.
    pub fn copy_cast(
        &self,
        plane: &Region,
        src0: &Tile,
        dst0: &Tile,
        src1: &ComptimeOption<Tile>,
        dst1: &ComptimeOption<Tile>,
    ) {
        let mut dst0_plane = dst0.at(plane);
        dst0_plane.copy_cast_from(&src0.at(plane));
        if comptime!(src1.is_some() && dst1.is_some()) {
            let mut dst1_plane = dst1.as_ref().unwrap().at(plane);
            dst1_plane.copy_cast_from(&src1.as_ref().unwrap().at(plane));
        }
    }
}

impl Display for PlaneCopyCastMicrokernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rows={}", self.row_count)
    }
}

impl Microkernel for PlaneCopyCastMicrokernel {
    type WorkItem = PlaneCopyCastWorkItem;
    type Settings = PlaneCopyCastMicrokernelSettings;
    type Operand = PlaneCopyCastOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "the plane copy-cast microkernel requires non-zero column extents";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![PlaneCopyCastMicrokernelSettings::DEFAULT]
    }

    fn admits(item: &PlaneCopyCastWorkItem) -> Result<(), Decline> {
        item.validate()
    }

    fn candidates(
        _hw: &Hardware,
        item: &PlaneCopyCastWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        item.validate()
            .ok()
            .map(|()| Self {
                row_count: settings.row_count,
            })
            .into_iter()
    }

    fn vectorize(&self, _space: &(), vectorization: &mut Vectorization<PlaneCopyCastOperand>) {
        vectorization.require(VectorRequirement::Together {
            operand: PlaneCopyCastOperand::Src0,
            with: PlaneCopyCastOperand::Dst0,
        });
        vectorization.require(VectorRequirement::Together {
            operand: PlaneCopyCastOperand::Src1,
            with: PlaneCopyCastOperand::Dst1,
        });
    }

    fn estimate(
        &self,
        _item: &PlaneCopyCastWorkItem,
        _space: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: COPY_CAST_REGISTER_COUNT,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    const ROW: Dimension = Dimension(0);
    const COL0: Dimension = Dimension(1);
    const COL1: Dimension = Dimension(2);

    #[test]
    fn prepares_single_and_paired_items_and_omits_extra_dims() {
        let single = PlaneCopyCastWorkItem {
            row_dim: ROW,
            col0_dim: COL0,
            col0_extent_count: 64,
            col1: None,
        };
        let paired = PlaneCopyCastWorkItem {
            row_dim: ROW,
            col0_dim: COL0,
            col0_extent_count: 64,
            col1: Some((COL1, 128)),
        };
        let hw = devices::wgpu_no_subgroups();
        let settings = PlaneCopyCastMicrokernelSettings::DEFAULT;
        let mk_single = PlaneCopyCastMicrokernel::best(&hw, &single, &settings)
            .expect("single-buffer copy-cast should prepare");
        let mk_paired = PlaneCopyCastMicrokernel::best(&hw, &paired, &settings)
            .expect("paired copy-cast should prepare");
        assert_eq!(mk_single.row_count(), 16);
        assert_eq!(mk_paired.row_count(), 16);
        let single_levels = mk_single
            .tiling(&single)
            .launch_planes(
                &[ROW],
                cubecl::tile::space::PlaneOrder::new(
                    &[(ROW, 1)],
                    cubecl::tile::space::CubeOrder::RowMajor,
                ),
            )
            .build();
        let paired_levels = mk_paired
            .tiling(&paired)
            .launch_planes(
                &[ROW],
                cubecl::tile::space::PlaneOrder::new(
                    &[(ROW, 1)],
                    cubecl::tile::space::CubeOrder::RowMajor,
                ),
            )
            .build();
        assert!(!single_levels.is_empty());
        assert!(!paired_levels.is_empty());
    }

    #[test]
    fn rejects_empty_extents() {
        let hw = devices::h100();
        let settings = PlaneCopyCastMicrokernelSettings::DEFAULT;
        let empty0 = PlaneCopyCastWorkItem {
            row_dim: ROW,
            col0_dim: COL0,
            col0_extent_count: 0,
            col1: None,
        };
        let empty1 = PlaneCopyCastWorkItem {
            row_dim: ROW,
            col0_dim: COL0,
            col0_extent_count: 64,
            col1: Some((COL1, 0)),
        };
        assert_eq!(
            PlaneCopyCastMicrokernel::best(&hw, &empty0, &settings),
            Err(COPY_CAST_NO_EXTENT)
        );
        assert_eq!(
            PlaneCopyCastMicrokernel::best(&hw, &empty1, &settings),
            Err(COPY_CAST_NO_EXTENT)
        );
    }
}
