//! The plane window microkernel alone: the units of one plane each writing their block of the
//! output as a memory window over an output that held other values, on a depth of `K` no step of a
//! block divides.

use crate::launch::matmul::{
    MatmulElements, MatmulLaunch, PlaneWindowLaunch, PlaneWindowShape, RunsPlaneWindowLaunch,
    SummedRuns,
};
use crate::matmul::{F16, F32, HostMatmul};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::{HostData, ScopeChecker, Written};

/// A plane of `units` units dealt `blocks` blocks of the output, `depth` deep, of `elements`.
#[derive(Debug, Clone, Copy)]
struct WindowCase {
    elements: MatmulElements,
    settings: UnitRegistersMatmulMicrokernelSettings,
    blocks: usize,
    units: u32,
    depth: usize,
}

struct PlaneWindow {
    hw: Hardware,
}

impl PlaneWindow {
    fn launch_of(&self, case: &WindowCase) -> Result<PlaneWindowLaunch, Decline> {
        PlaneWindowLaunch::new(
            &self.hw,
            case.elements,
            &case.settings,
            PlaneWindowShape {
                blocks: case.blocks,
                units: case.units,
                depth: case.depth,
            },
        )
    }

    /// Every setting the device lists, for `f16` and `f32` inputs summed in `f32`, three blocks
    /// dealt to two units and one to one, over a depth of seven.
    fn every_case(&self) -> Vec<WindowCase> {
        UnitRegistersMatmulMicrokernel::settings(&self.hw)
            .into_iter()
            .flat_map(|settings| {
                [F16, F32].into_iter().flat_map(move |input| {
                    let elements = MatmulElements {
                        input,
                        sum: F32,
                        out: F32,
                    };
                    [(3, 2), (1, 1)].map(|(blocks, units)| WindowCase {
                        elements,
                        settings,
                        blocks,
                        units,
                        depth: 7,
                    })
                })
            })
            .collect()
    }
}

impl ScopeChecker for PlaneWindow {
    type Case = WindowCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        HostMatmul::written_by(&self.launch_of(case)?, client, -1e4)
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let launch = self
            .launch_of(case)
            .unwrap_or_else(|why| panic!("{case:?} launched: {why:?}"));
        vec![HostMatmul::new(launch.shape()).out()]
    }

    /// Whole numbers, whose products and sums stay far below the rounding of every element here.
    fn tolerance(&self, _case: &Self::Case) -> f32 {
        1e-2
    }
}

/// Each cell of `lhs`, `depth` deep, plus the two cells past it along its row.
fn three_runs_summed(lhs: &[f32], depth: usize) -> Vec<f32> {
    lhs.chunks(depth)
        .flat_map(|row| (0..depth).map(|k| row.iter().skip(k).take(3).sum()))
        .collect()
}

/// [`PlaneWindow`] through the runs task, over as many runs as stated.
struct RunsPlaneWindow(PlaneWindow, SummedRuns);

impl ScopeChecker for RunsPlaneWindow {
    type Case = WindowCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let launch = RunsPlaneWindowLaunch(self.0.launch_of(case)?, self.1);
        HostMatmul::written_by(&launch, client, -1e4)
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let launch = self
            .0
            .launch_of(case)
            .unwrap_or_else(|why| panic!("{case:?} launched: {why:?}"));
        let mut host = HostMatmul::new(launch.shape());
        if self.1 == SummedRuns::Three {
            host.lhs = three_runs_summed(&host.lhs, launch.shape()[2]);
        }
        vec![host.out()]
    }

    /// Whole numbers, whose products and sums stay far below the rounding of every element here.
    fn tolerance(&self, _case: &Self::Case) -> f32 {
        1e-2
    }
}

#[test]
fn plane_window_sums_every_unit_block_of_a_plane_once() {
    let window = PlaneWindow {
        hw: Hardware::from_client(&cubecl::test_device().client()),
    };
    let cases = window.every_case();
    RunsPlaneWindow(window, SummedRuns::One).check(cases);
}

#[test]
fn plane_window_sums_three_runs() {
    let window = PlaneWindow {
        hw: Hardware::from_client(&cubecl::test_device().client()),
    };
    let cases = window.every_case();
    RunsPlaneWindow(window, SummedRuns::Three).check(cases);
}

#[test]
fn plane_window_writes_every_unit_block_of_a_plane() {
    let window = PlaneWindow {
        hw: Hardware::from_client(&cubecl::test_device().client()),
    };
    window.check(window.every_case());
}
