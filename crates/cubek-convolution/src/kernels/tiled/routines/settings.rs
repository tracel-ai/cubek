use crate::kernels::tiled::ConvFlatten;
use core::num::NonZeroUsize;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeContractSettings, PlaneCompositionSettings, PlaneContractSettings,
    ScopeSettings,
};
use cubek_microkernel::matmul::cube::{CubeStagedMatmulMicrokernelSettings, MatmulPlaneLayout};
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_std::Hardware;
use cubek_std::microkernel::StageLayout;

/// The width the input and the rhs are read at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeStagedConvVectors {
    One,
    /// The widest the layout, the instruction's steps and the padding admit.
    Widest,
}

/// How the output is cut over the planes of a cube and the instructions of a plane, and how the
/// contraction is walked.
///
/// The microkernel's settings hold the grid of fragments a plane holds, the planes along the rows
/// and the columns, and the ring; the rest are the convolution's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedConvSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    /// Rows of the instruction: the largest the device offers of exactly this many.
    pub rows: NonZeroUsize,
    /// Planes a cube holds along the across dimension, each a row group of its own over the one
    /// stage of the rhs the cube's planes share, or over a stage of its own where the rhs lies
    /// along that dimension too (the groups of a flattened grouped convolution). The across
    /// dimension is the last free dimension before the rows and columns, so in a 1D forward it is
    /// the batch.
    pub across: NonZeroUsize,
    /// Instruction steps of the contraction one stage holds at most: fewer where the problem has
    /// fewer, no divisor of its walk reaches this far, or the shared memory a cube holds is short.
    pub stage_steps: NonZeroUsize,
    pub vectors: CubeStagedConvVectors,
    /// Whether the batch and the output positions run flattened into one dimension.
    pub flatten: ConvFlatten,
}

impl CubeStagedConvSettings {
    const STAGE_STEPS: NonZeroUsize = NonZeroUsize::new(4).unwrap();

    /// An instruction of `rows` rows over the grid of `fragments` a plane and `planes`
    /// planes a cube, reading vectors.
    ///
    /// # Assumptions
    ///
    /// `rows` is at least 1, and so is every count of `fragments` and `planes`.
    ///
    /// # Panics
    ///
    /// On a count of zero, against the assumption.
    pub const fn new(
        rows: usize,
        fragments: PlaneFragmentMatmulMicrokernelSettings,
        planes: MatmulPlaneLayout,
    ) -> Self {
        Self {
            microkernel: CubeStagedMatmulMicrokernelSettings::boxed(fragments, planes),
            rows: NonZeroUsize::new(rows).expect("an instruction has a row"),
            across: NonZeroUsize::MIN,
            stage_steps: Self::STAGE_STEPS,
            vectors: CubeStagedConvVectors::Widest,
            flatten: ConvFlatten::Unflattened,
        }
    }

    /// These settings with the batch and the output positions flattened into one dimension.
    pub const fn flattened(mut self) -> Self {
        self.flatten = ConvFlatten::Flattened;
        self
    }

    /// These settings with stages of one instruction step, the shortest.
    pub const fn short_stages(mut self) -> Self {
        self.stage_steps = NonZeroUsize::MIN;
        self
    }

    /// These settings with `planes` planes along the across dimension, a cube then covering that
    /// many of its positions with each weight stage.
    ///
    /// # Assumptions
    ///
    /// `planes` is at least 1.
    ///
    /// # Panics
    ///
    /// On a count of zero, against the assumption.
    pub const fn across(mut self, planes: usize) -> Self {
        self.across = NonZeroUsize::new(planes).expect("a cube holds a plane across");
        self
    }

    /// These settings holding two stages in flight.
    pub const fn double_ring(mut self) -> Self {
        self.microkernel = self.microkernel.pipelined(Pipelining::DOUBLE);
        self
    }

    /// These settings with the rows of their stages in order, unspread over the memory banks: less
    /// shared memory a stage.
    pub const fn rows_in_order(mut self) -> Self {
        self.microkernel.stage_layout = StageLayout::Blocks;
        self
    }

    /// These settings reading one element at a time.
    pub const fn width_one(mut self) -> Self {
        self.vectors = CubeStagedConvVectors::One;
        self
    }

    /// Planes a cube holds: its grid of them along the rows and the columns, times the across.
    pub fn planes(&self) -> usize {
        self.microkernel.planes.count() * self.across.get()
    }

    /// Converts these cube-staged convolution settings into `cubek-compose` [`ScopeSettings`].
    pub(crate) fn to_scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: self.planes() as u32,
            contract: Some(CubeContractSettings {
                microkernel: self.microkernel,
                instruction_row_count: self.rows,
                across_plane_count: self.across,
                stage_step_count: self.stage_steps,
                vector_width_one: matches!(self.vectors, CubeStagedConvVectors::One),
                flatten_spatial: self.flatten == ConvFlatten::Flattened,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

/// Default plane-window convolution [`ScopeSettings`] for `hw` (largest register block, then
/// one-cell fallback).
pub(crate) fn plane_window_scope_settings(hw: &Hardware) -> Vec<ScopeSettings> {
    let planes = MatmulPlaneLayout::new(hw.full_cube_planes(), 1);
    let blocks_per_plane_count = NonZeroUsize::new(32).unwrap();
    [false, true]
        .into_iter()
        .map(|one_cell_block| {
            ScopeSettings::Plane(PlaneCompositionSettings {
                planes_per_cube_count: planes.count() as u32,
                contract: Some(PlaneContractSettings {
                    one_cell_block,
                    planes,
                    blocks_per_plane_count,
                    cube_order: CubeOrder::SwizzleRow(4),
                }),
                ..PlaneCompositionSettings::DEFAULT
            })
        })
        .collect()
}

impl core::fmt::Display for CubeStagedConvSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (fragments, planes) = (&self.microkernel.plane, &self.microkernel.planes);
        write!(
            f,
            "F{}X{}_P{}X{}_T{}",
            fragments.along_m, fragments.along_n, planes.along_m, planes.along_n, self.rows
        )?;
        match self.across.get() {
            1 => {}
            across => write!(f, "_A{across}")?,
        }
        match self.stage_steps {
            Self::STAGE_STEPS => {}
            stage_steps => write!(f, "_S{stage_steps}")?,
        }
        match self.microkernel.pipelining.in_flight_stage_count.get() {
            1 => {}
            stages => write!(f, "_R{stages}")?,
        }
        match self.vectors {
            CubeStagedConvVectors::One => write!(f, "_W1")?,
            CubeStagedConvVectors::Widest => {}
        }
        match self.microkernel.stage_layout {
            StageLayout::SwizzledBlocks => {}
            StageLayout::Strided => write!(f, "_STRIDED")?,
            StageLayout::PaddedRows => write!(f, "_PADROWS")?,
            StageLayout::Blocks => write!(f, "_BLOCKS")?,
            StageLayout::PaddedBlocks => write!(f, "_PADBLOCKS")?,
        }
        match self.flatten {
            ConvFlatten::Unflattened => Ok(()),
            ConvFlatten::Flattened => write!(f, "_FLAT"),
        }
    }
}
