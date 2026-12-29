//! Host references and `ScopeChecker` for [`CubeWindowReduceMicrokernel`] across monoids.

use crate::launch::window_reduce::WindowReduceLaunch;
use crate::launch::{Channels, WindowDimension};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::Monoid;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

pub const F16: ElemType = ElemType::Float(FloatKind::F16);
pub const F32: ElemType = ElemType::Float(FloatKind::F32);

const LOWEST: f32 = -32.0;

struct HostWindowReduce {
    input: Vec<f32>,
    launch: WindowReduceLaunch,
    monoid: Monoid,
}

impl HostWindowReduce {
    fn new(launch: WindowReduceLaunch, case: &WindowReduceCase) -> Self {
        let [h, w] = launch.windowed.input;
        let mut input: Vec<f32> = (0..h * w * launch.windowed.channels)
            .map(|i| ((i * 97) % 251) as f32 / 8.0 + LOWEST)
            .collect();
        if let Some(at) = case.nan_tap {
            input[at] = f32::NAN;
        }
        Self {
            input,
            launch,
            monoid: case.monoid,
        }
    }

    fn out(&self) -> HostData {
        let launch = &self.launch.windowed;
        let ([h, w], c) = (launch.input, launch.channels);
        let [rows, cols] = launch.windows;
        let [out_h, out_w] = launch.outputs();
        let mut out = Vec::with_capacity(out_h * out_w * c);
        for oh in 0..out_h {
            for ow in 0..out_w {
                for channel in 0..c {
                    let taps = (0..rows.taps).flat_map(|th| {
                        (0..cols.taps).filter_map(move |tw| {
                            Some((
                                rows.input_position(oh, th, h)?,
                                cols.input_position(ow, tw, w)?,
                            ))
                        })
                    });
                    let values = taps.map(|(ih, iw)| self.input[(ih * w + iw) * c + channel]);
                    let acc = match self.monoid {
                        Monoid::Max => {
                            values.fold(f32::NEG_INFINITY, |acc, v| match acc.is_nan() {
                                true => acc,
                                false if v.is_nan() => v,
                                false => acc.max(v),
                            })
                        }
                        Monoid::Min => values.fold(f32::INFINITY, |acc, v| match acc.is_nan() {
                            true => acc,
                            false if v.is_nan() => v,
                            false => acc.min(v),
                        }),
                        Monoid::Sum => values.fold(0.0f32, |acc, v| acc + v),
                        _ => unreachable!("unsupported test monoid"),
                    };
                    out.push(acc);
                }
            }
        }
        HostData::row_major(HostDataVec::F32(out), shape![1, out_h, out_w, c])
    }
}

pub struct WindowReduceChecker {
    pub hw: Hardware,
}

#[derive(Debug, Clone, Copy)]
pub struct WindowReduceCase {
    pub monoid: Monoid,
    pub element: ElemType,
    pub windows: [WindowDimension; 2],
    pub input: [usize; 2],
    pub channel_block: usize,
    pub walks: usize,
    pub widest: usize,
    pub nan_tap: Option<usize>,
}

impl WindowReduceChecker {
    fn launch_at(&self, case: &WindowReduceCase) -> Result<WindowReduceLaunch, Decline> {
        let per_unit = case.channel_block;
        let count = per_unit * self.hw.dispatch_plane_size() as usize * case.walks;
        WindowReduceLaunch::new(
            &self.hw,
            case.monoid,
            case.windows,
            case.input,
            Channels { count, per_unit },
            case.widest,
        )
    }
}

impl ScopeChecker for WindowReduceChecker {
    type Case = WindowReduceCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let launch = self.launch_at(case)?;
        let windowed = launch.windowed;
        let ([h, w], c) = (windowed.input, windowed.channels);
        let [out_h, out_w] = windowed.outputs();
        let host = HostWindowReduce::new(launch, case);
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
        vec![HostWindowReduce::new(launch, case).out()]
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        match (case.monoid, case.element) {
            (Monoid::Sum, F32) => 1e-4,
            (Monoid::Sum, _) => 1e-1,
            _ => 0.0,
        }
    }
}
