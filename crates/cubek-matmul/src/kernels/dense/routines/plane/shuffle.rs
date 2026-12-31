//! Settings and listing for plane-scope shuffle matmul ([`PlaneShuffleMatmulRoutineSettings`]).

use core::num::NonZeroUsize;
use cubek_compose::settings::{
    PlaneCompositionSettings, PlaneShuffleContractSettings, PlaneStageSettings, ScopeSettings,
};
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernelSettings;
use cubek_std::Hardware;

/// Settings for plane-scope shuffle matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShuffleMatmulRoutineSettings {
    pub microkernel: PlaneShuffleMatmulMicrokernelSettings,
    /// Planes one cube holds, side by side along `n`.
    pub planes: NonZeroUsize,
    /// Against a packed rhs, the most planes the launch holds a compute unit of the device: its
    /// planes then walk the runs of columns, a whole launch apart, rather than each taking one.
    /// A plane for every run where `None`. A device that does not say how many compute units it
    /// has declines it, as does a float rhs, whose planes are laid along `M` and `N` both.
    pub planes_per_worker: Option<NonZeroUsize>,
}

impl PlaneShuffleMatmulRoutineSettings {
    /// A step of 16 read by the whole plane, four planes a cube: between the small steps and few
    /// planes measured best at decode on NVIDIA and the long steps and many planes measured best
    /// on ROCm.
    pub const DEFAULT: Self = Self {
        microkernel: PlaneShuffleMatmulMicrokernelSettings::DEFAULT,
        planes: NonZeroUsize::new(4).unwrap(),
        planes_per_worker: None,
    };

    /// One step a unit, four planes a cube: the lead against a packed rhs, whose decode the
    /// rhs dequantized first (its caller's dequantize routine) places its planes at.
    pub const PACKED: Self = Self {
        microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
        planes: NonZeroUsize::new(4).unwrap(),
        planes_per_worker: None,
    };

    /// [`PACKED`](Self::PACKED) reading the rhs a scale block at a time, which closes a `K` that
    /// is no whole number of words of scales.
    pub const PACKED_BY_BLOCK: Self = Self {
        microkernel: Self::PACKED.microkernel.by_block(),
        ..Self::PACKED
    };

    /// Two columns a unit on four planes, reading the rhs a scale block at a time.
    pub const BY_BLOCK_TWO_COLUMNS: Self = Self {
        microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(2, None).by_block(),
        planes: NonZeroUsize::new(4).unwrap(),
        planes_per_worker: None,
    };

    /// [`PACKED`](Self::PACKED) on a launch of 32 planes a compute unit, its planes walking the
    /// runs of columns.
    pub const PACKED_PERSISTENT: Self = Self {
        planes_per_worker: Some(NonZeroUsize::new(32).unwrap()),
        ..Self::PACKED
    };

    /// Lists every float plane-shuffle configuration worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        use PlaneShuffleMatmulMicrokernelSettings as Block;
        let on = |microkernel, planes| Self {
            microkernel,
            planes: NonZeroUsize::new(planes).unwrap(),
            planes_per_worker: None,
        };
        vec![
            on(Block::DEFAULT, 4),
            on(Block::ONE_READ, 4),
            on(Block::TWO_COLUMNS, 4),
            on(Block::ONE_TRANSACTION, 4),
            on(Block::DEFAULT, 1),
            on(Block::DEFAULT, 8),
            on(Block::EIGHT_READS_ONE_TRANSACTION, 1),
            on(Block::ONE_READ_ONE_TRANSACTION, 4),
            on(Block::TWO_ROW_VECTORS, 1),
            on(Block::TWO_ROW_VECTORS, 4),
            on(Block::FOUR_ROW_VECTORS, 1),
            on(Block::FOUR_ROW_VECTORS, 4),
            on(Block::FOUR_ROW_VECTORS, 8),
            on(Block::TWO_ROWS_A_UNIT, 4),
            on(Block::DEFAULT, hw.full_cube_planes()),
        ]
    }

    /// Lists every packed plane-shuffle configuration worth racing on `hw`.
    ///
    /// # Guarantees
    ///
    /// - Returns a non-empty list with no duplicate settings.
    /// - On devices whose [`Hardware::plane_size`] is `Ok(1)`, every setting uses
    ///   [`Hardware::full_cube_planes`] planes, led by one step a unit, and includes
    ///   [`by_block`](PlaneShuffleMatmulMicrokernelSettings::by_block) variants.
    /// - On all other devices, leads with [`PACKED`](Self::PACKED).
    pub fn packed_list(hw: &Hardware) -> Vec<Self> {
        if hw.plane_size() == Ok(1) {
            single_unit_plane_packed_settings(hw)
        } else {
            wide_plane_packed_settings()
        }
    }

    /// Lists every indexed packed plane-shuffle configuration worth racing on `hw`, including
    /// [`by_block`](PlaneShuffleMatmulMicrokernelSettings::by_block) variants.
    pub fn indexed_packed_list(hw: &Hardware) -> Vec<Self> {
        if hw.plane_size() == Ok(1) {
            Self::packed_list(hw)
        } else {
            [
                Self::packed_list(hw),
                vec![Self::PACKED_BY_BLOCK, Self::BY_BLOCK_TWO_COLUMNS],
            ]
            .concat()
        }
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::ShuffleContract(
                PlaneShuffleContractSettings {
                    microkernel: self.microkernel,
                    plane_count: self.planes,
                    planes_per_worker_count: self.planes_per_worker,
                },
            )),
            ..PlaneCompositionSettings::DEFAULT
        })
    }
}

impl core::fmt::Display for PlaneShuffleMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "plane-shuffle-matmul {} planes={}",
            self.microkernel, self.planes
        )?;
        match self.planes_per_worker {
            Some(per) => write!(f, " planes_per_worker={per}"),
            None => Ok(()),
        }
    }
}

fn single_unit_plane_packed_settings(hw: &Hardware) -> Vec<PlaneShuffleMatmulRoutineSettings> {
    use PlaneShuffleMatmulMicrokernelSettings as Block;
    let planes = NonZeroUsize::new(hw.full_cube_planes()).expect("full_cube_planes is at least 1");
    let on = |microkernel| PlaneShuffleMatmulRoutineSettings {
        microkernel,
        planes,
        planes_per_worker: None,
    };
    vec![
        on(Block::stepping(1, None)),
        on(Block::stepping(2, None)),
        on(Block::stepping(4, None)),
        on(Block::stepping(1, None).by_block()),
        on(Block::stepping(2, None).by_block()),
        on(Block::stepping(4, None).by_block()),
    ]
}

fn wide_plane_packed_settings() -> Vec<PlaneShuffleMatmulRoutineSettings> {
    use PlaneShuffleMatmulMicrokernelSettings as Block;
    let on = |microkernel, planes| PlaneShuffleMatmulRoutineSettings {
        microkernel,
        planes: NonZeroUsize::new(planes).expect("plane count is non-zero"),
        planes_per_worker: None,
    };
    let persistent = |microkernel, planes, per_worker| PlaneShuffleMatmulRoutineSettings {
        planes_per_worker: Some(
            NonZeroUsize::new(per_worker).expect("planes per worker is non-zero"),
        ),
        ..on(microkernel, planes)
    };
    let one_tile_by_block = Block::stepping(1, None).by_block().one_tile();
    vec![
        PlaneShuffleMatmulRoutineSettings::PACKED,
        PlaneShuffleMatmulRoutineSettings::PACKED_PERSISTENT,
        on(Block::stepping(1, None), 1),
        on(Block::stepping(2, None), 4),
        on(Block::stepping(2, Some(2)), 1),
        on(Block::stepping(4, Some(2)), 8),
        on(Block::ONE_READ_ONE_TRANSACTION, 4),
        on(Block::stepping(1, None).one_tile(), 4),
        on(one_tile_by_block, 4),
        on(one_tile_by_block, 8),
        persistent(one_tile_by_block, 4, 32),
        persistent(one_tile_by_block, 4, 48),
        on(Block::stepping(2, None).by_block(), 1),
        on(Block::stepping(4, None).by_block(), 2),
    ]
}
