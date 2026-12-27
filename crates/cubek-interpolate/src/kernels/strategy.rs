//! What a caller can ask interpolate for ([`CubeInterpolateRoutineSettings`],
//! [`InterpolateStrategy`], [`InterpolateKernel`]).

use crate::kernels::InterpolateTensors;
use cubecl::tile::launch::Decline;
use cubek_compose::settings::CubeCompositionSettings;
use cubek_std::Hardware;

/// How a cube covers its output box: its planes, each walking rows, each unit taking columns and a
/// run of channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeInterpolateRoutineSettings {
    pub planes: usize,
    pub rows_per_plane: usize,
    pub cols_per_unit: usize,
    /// The unit's channel run, `None` for the widest line the channels divide. One the channels
    /// do not divide leaves the last block part padding, every read and write in it masked.
    pub channel_block: Option<usize>,
}

impl CubeInterpolateRoutineSettings {
    /// `planes` a cube, each walking `rows_per_plane` rows, each unit `cols_per_unit` columns.
    pub const fn new(planes: usize, rows_per_plane: usize, cols_per_unit: usize) -> Self {
        Self {
            planes,
            rows_per_plane,
            cols_per_unit,
            channel_block: None,
        }
    }

    /// These settings with the unit's channel run pinned at `block`.
    pub const fn with_channel_block(self, block: usize) -> Self {
        Self {
            channel_block: Some(block),
            ..self
        }
    }

    /// Converts these tile geometry knobs into `cubek-compose`'s [`CubeCompositionSettings`].
    pub const fn to_compose_settings(self, stage_input: bool) -> CubeCompositionSettings {
        CubeCompositionSettings {
            planes_per_cube_count: self.planes as u32,
            rows_per_plane_count: Some(self.rows_per_plane),
            cols_per_unit_count: Some(self.cols_per_unit),
            channel_block_count: self.channel_block,
            stage_input,
            ..CubeCompositionSettings::DEFAULT
        }
    }
}

impl core::fmt::Display for CubeInterpolateRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "planes={} rows={} cols={}",
            self.planes, self.rows_per_plane, self.cols_per_unit
        )?;
        match self.channel_block {
            Some(block) => write!(f, " channels={block}"),
            None => Ok(()),
        }
    }
}

/// How an interpolate call picks its kernel: unstaged or staged at the settings the selector reads
/// off the problem and the device ([`select`](super::select)), or one kernel named outright.
///
/// The two strategies differ in how much of a cube one problem occupies and in whether the
/// gathered input is staged, the choice that swings a GPU run by up to 4x either way and is
/// therefore measured rather than modelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InterpolateStrategy {
    /// Unstaged cube composition, its cube wide so more loads are in flight. Runs everywhere: it
    /// stages nothing, so no device refuses it for want of shared memory. The default.
    #[default]
    Cube,
    /// Shared-memory staged cube composition, falling back to unstaged at the same settings when
    /// one tap leaves nothing to stage or the device cannot hold the window.
    CubeStaged,
    /// Run exactly this kernel, for measuring it. One that cannot run the problem is refused,
    /// never replaced.
    Specific(InterpolateKernel),
}

/// The interpolate kernels, each selecting unstaged or staged execution at stated tile geometry
/// settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterpolateKernel {
    /// Unstaged cube windowed contraction.
    Cube(CubeInterpolateRoutineSettings),
    /// Shared-memory staged cube windowed contraction.
    CubeStaged(CubeInterpolateRoutineSettings),
}

impl InterpolateKernel {
    /// `tensors` resampled by this kernel on `hw`.
    ///
    /// # Errors
    ///
    /// Why composition preparation or binding cannot run the problem here.
    pub fn launch(&self, hw: &Hardware, tensors: &InterpolateTensors) -> Result<(), Decline> {
        match self {
            Self::Cube(settings) => tensors.launch(hw, &settings.to_compose_settings(false)),
            Self::CubeStaged(settings) => tensors.launch(hw, &settings.to_compose_settings(true)),
        }
    }
}
