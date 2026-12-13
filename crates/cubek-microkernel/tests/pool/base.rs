//! What every max pool microkernel computes alone: each output cell the largest tap of its window
//! that lies inside the input.

use crate::launch::pool::PoolLaunch;
use crate::launch::{Channels, WindowDimension};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

pub const F16: ElemType = ElemType::Float(FloatKind::F16);
pub const F32: ElemType = ElemType::Float(FloatKind::F32);

/// A max pool on the host: its NHWC input, distinct eighths from the case's lowest value up, exact
/// in `f16` so every window has one largest tap, NaN where the case says, and what it writes.
struct HostPool {
    input: Vec<f32>,
    launch: PoolLaunch,
}

impl HostPool {
    fn new(launch: PoolLaunch, case: &PoolCase) -> Self {
        let [h, w] = launch.windowed.input;
        let mut input: Vec<f32> = (0..h * w * launch.windowed.channels)
            .map(|i| ((i * 97) % 251) as f32 / 8.0 + case.lowest)
            .collect();
        if let Some(at) = case.nan_tap {
            input[at] = f32::NAN;
        }
        Self { input, launch }
    }

    /// Every output cell's largest tap inside the input, `[1, oh, ow, c]`: NaN where a tap is,
    /// `-inf` where no tap lies inside.
    fn out(&self) -> HostData {
        let launch = &self.launch.windowed;
        let ([h, w], c) = (launch.input, launch.channels);
        let [rows, cols] = launch.windows;
        let [out_h, out_w] = launch.outputs();
        let inside = |window: WindowDimension, output: usize, tap: usize, extent: usize| {
            (output * window.stride + tap * window.dilation)
                .checked_sub(window.padding)
                .filter(|&at| at < extent)
        };
        let mut out = Vec::with_capacity(out_h * out_w * c);
        for oh in 0..out_h {
            for ow in 0..out_w {
                for channel in 0..c {
                    let taps = (0..rows.taps).flat_map(|th| {
                        (0..cols.taps).filter_map(move |tw| {
                            Some((inside(rows, oh, th, h)?, inside(cols, ow, tw, w)?))
                        })
                    });
                    out.push(
                        taps.map(|(ih, iw)| self.input[(ih * w + iw) * c + channel])
                            .fold(f32::NEG_INFINITY, |max, tap| match max.is_nan() {
                                true => max,
                                false if tap.is_nan() => tap,
                                false => max.max(tap),
                            }),
                    );
                }
            }
        }
        HostData::row_major(HostDataVec::F32(out), shape![1, out_h, out_w, c])
    }
}

/// The max pool microkernel `hw` picks for each case.
pub struct Pool {
    pub hw: Hardware,
}

/// An input of `element` pooled under `windows`, a unit `channel_block` channels a step, bound in
/// lines as wide as the microkernel admits up to `widest`.
#[derive(Debug, Clone, Copy)]
pub struct PoolCase {
    pub element: ElemType,
    pub windows: [WindowDimension; 2],
    pub input: [usize; 2],
    /// Channels per unit of the plane: the case has `channel_block · plane · walks` channels.
    pub channel_block: usize,
    pub walks: usize,
    pub widest: usize,
    /// The input's lowest value: it spans 31.25 from there, so a value of -32 or less makes every
    /// tap negative.
    pub lowest: f32,
    /// The index in the NHWC input of a tap made NaN, if any.
    pub nan_tap: Option<usize>,
}

impl Pool {
    /// # Errors
    ///
    /// Why the device runs no max pool microkernel at `case`.
    fn launch_at(&self, case: &PoolCase) -> Result<PoolLaunch, Decline> {
        let per_unit = case.channel_block;
        let count = per_unit * self.hw.dispatch_plane_size() as usize * case.walks;
        PoolLaunch::new(
            &self.hw,
            case.windows,
            case.input,
            Channels { count, per_unit },
            case.widest,
        )
    }
}

impl ScopeChecker for Pool {
    type Case = PoolCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let launch = self.launch_at(case)?;
        let windowed = launch.windowed;
        let ([h, w], c) = (windowed.input, windowed.channels);
        let [out_h, out_w] = windowed.outputs();
        let host = HostPool::new(launch, case);
        let input = TestInput::builder(client.clone(), shape![1, h, w, c])
            .dtype(case.element)
            .custom(host.input)
            .generate_without_host_data();
        let out = TestInput::builder(client.clone(), shape![1, out_h, out_w, c])
            .dtype(case.element)
            .custom(vec![-7.0; out_h * out_w * c])
            .generate_without_host_data();
        launch.launch(
            client,
            input.binding().into_tensor_arg(),
            out.clone().binding().into_tensor_arg(),
            case.element,
        )?;
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let launch = self
            .launch_at(case)
            .unwrap_or_else(|why| panic!("{case:?} launched: {why:?}"));
        vec![HostPool::new(launch, case).out()]
    }

    /// A max picks one of its taps: exact.
    fn tolerance(&self, _case: &Self::Case) -> f32 {
        0.0
    }
}
