//! Optional writable raw tensor and atomic output bundle ([`RawOutputs`]) passed into composition
//! kernels by `&mut` so CubeCL registers every present buffer as written while absent slots compile
//! away completely.

use cubecl::tile::launch::{Output, OutputArgs};
use cubecl::{self as cubecl, CubeLaunch, CubeType, prelude::*};

use crate::launch::raw_tensor::{RawTensor, RawTensorLaunch};

/// Optional writable raw tensors and atomic `f32` outputs for composition kernels.
#[derive(CubeType, CubeLaunch)]
#[allow(
    clippy::large_enum_variant,
    reason = "kernel argument slots are expanded at compile time; absent slots emit no payload"
)]
pub struct RawOutputs {
    /// Writable raw tensor slot 0 (e.g. `slot_out`, `block_pages`, `dst`, or merged `out`).
    pub raw0: ComptimeOption<RawTensor>,
    /// Writable raw tensor slot 1 (e.g. `slot_max` or merged `logsumexp`).
    pub raw1: ComptimeOption<RawTensor>,
    /// Writable raw tensor slot 2 (e.g. `slot_sum`).
    pub raw2: ComptimeOption<RawTensor>,
    /// Writable raw tensor slot 3 (e.g. `out` for last-arrival shuffle attention).
    pub raw3: ComptimeOption<RawTensor>,
    /// Writable raw tensor slot 4 (e.g. `logsumexp` for last-arrival shuffle attention).
    pub raw4: ComptimeOption<RawTensor>,
    /// First auxiliary atomic `f32` accumulation output.
    pub atomic0: ComptimeOption<Output<'static, f32>>,
    /// Second auxiliary atomic `f32` accumulation output.
    pub atomic1: ComptimeOption<Output<'static, f32>>,
}

impl RawOutputsLaunch {
    /// Builds an empty writable bundle with every slot absent.
    pub fn empty() -> Self {
        Self::new(
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
        )
    }

    /// Builds a bundle containing a single writable raw tensor in `raw0`.
    pub fn one_raw(raw0: RawTensorLaunch) -> Self {
        Self {
            raw0: ComptimeOptionArgs::Some(raw0),
            ..Self::empty()
        }
    }

    /// Builds a bundle containing partial attention slots (`slot_out`, `slot_max`, `slot_sum`)
    /// in `raw0..raw3`, plus optional final `out` (`raw3`) and `logsumexp` (`raw4`).
    pub fn attention_slots(
        slot_out: RawTensorLaunch,
        slot_max: RawTensorLaunch,
        slot_sum: RawTensorLaunch,
        out: Option<RawTensorLaunch>,
        logsumexp: Option<RawTensorLaunch>,
    ) -> Self {
        Self {
            raw0: ComptimeOptionArgs::Some(slot_out),
            raw1: ComptimeOptionArgs::Some(slot_max),
            raw2: ComptimeOptionArgs::Some(slot_sum),
            raw3: out.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
            raw4: logsumexp.map_or(ComptimeOptionArgs::None, ComptimeOptionArgs::Some),
            ..Self::empty()
        }
    }

    /// Builds a bundle containing one atomic `f32` output in `atomic0`.
    pub fn one_atomic(atomic0: OutputArgs<'static, f32>) -> Self {
        Self {
            atomic0: ComptimeOptionArgs::Some(atomic0),
            ..Self::empty()
        }
    }

    /// Builds a bundle containing two atomic `f32` outputs in `atomic0` and `atomic1`.
    pub fn two_atomics(
        atomic0: OutputArgs<'static, f32>,
        atomic1: OutputArgs<'static, f32>,
    ) -> Self {
        Self {
            atomic0: ComptimeOptionArgs::Some(atomic0),
            atomic1: ComptimeOptionArgs::Some(atomic1),
            ..Self::empty()
        }
    }
}
