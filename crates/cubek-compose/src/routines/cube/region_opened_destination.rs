//! Per-cube opened destination handle ([`RegionMapOpenedDestination`]) for
//! [`RegionMapServedDestination`](super::region_destination::RegionMapServedDestination).

use core::marker::PhantomData;

use cubecl::tile::launch::{OpenedDestination, OpenedDestinationExpand};
use cubecl::tile::{Dimension, Region, Tile};
use cubecl::{self as cubecl, CubeType, cube, prelude::*};
use cubek_microkernel::map::cube::RegionBoxBounds;
use cubek_std::matmul_dimensions::{M, MB, MI, N, NB, NI};

use super::region_destination::{
    AxisLayout, RegionFloatSink, RegionNvfp4Sink, RegionSink, RegionSinkExpand,
};

/// Per-cube opened handle for
/// [`RegionMapServedDestination`](super::region_destination::RegionMapServedDestination).
#[derive(CubeType)]
pub struct RegionMapOpenedDestination<E: Numeric> {
    sink: RegionSink,
    scalar0: ComptimeOption<f32>,
    half_rows: u32,
    half_cols: u32,
    #[cube(comptime)]
    box_row_count: usize,
    #[cube(comptime)]
    box_col_count: usize,
    #[cube(comptime)]
    row_layout: AxisLayout,
    #[cube(comptime)]
    col_layout: AxisLayout,
    #[cube(comptime)]
    _elem: PhantomData<E>,
}

#[cube]
impl<E: Numeric> RegionMapOpenedDestination<E> {
    /// Opens a per-cube handle over `sink` and its logical matrix bounds.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards per-cube sink handle and comptime box geometry from served destination"
    )]
    pub fn new(
        sink: RegionSink,
        scalar0: ComptimeOption<f32>,
        half_rows: u32,
        half_cols: u32,
        #[comptime] box_row_count: usize,
        #[comptime] box_col_count: usize,
        #[comptime] row_layout: AxisLayout,
        #[comptime] col_layout: AxisLayout,
    ) -> Self {
        RegionMapOpenedDestination::<E> {
            sink,
            scalar0,
            half_rows,
            half_cols,
            box_row_count,
            box_col_count,
            row_layout,
            col_layout,
            _elem: PhantomData,
        }
    }
}

#[cube]
impl<E: Numeric> OpenedDestination for RegionMapOpenedDestination<E> {
    fn consume(&mut self, at: &Region, sum: &Tile) {
        sync_cube();
        let wide = sum.widened();
        let bounds = RegionBoxBounds {
            row_origin: axis_origin(at, self.row_layout, M, MB, MI),
            col_origin: axis_origin(at, self.col_layout, N, NB, NI),
            row_count: self.half_rows as usize,
            col_count: self.half_cols as usize,
            box_row_count: self.box_row_count,
            box_col_count: self.box_col_count,
        };
        let mut sink = self.sink.clone();
        match &mut sink {
            RegionSink::Float(float_sink) => {
                consume_float(at, &wide, self.scalar0, bounds, float_sink)
            }
            RegionSink::Nvfp4(nvfp4_sink) => consume_nvfp4(&wide, self.scalar0, bounds, nvfp4_sink),
        }
    }

    fn close(&mut self) {
        sync_cube();
    }
}

#[cube]
fn consume_float(
    at: &Region,
    wide: &Tile,
    scalar0: ComptimeOption<f32>,
    bounds: RegionBoxBounds,
    float_sink: &mut RegionFloatSink,
) {
    let microkernel = float_sink.microkernel;
    let out = float_sink.half.at(at);
    let none = ComptimeOption::new_None();
    #[comptime]
    match float_sink.amax {
        ComptimeOption::Some(amax) => microkernel
            .runtime()
            .map_with_amax(wide, &none, &none, &none, &out, scalar0, amax, bounds),
        ComptimeOption::None => microkernel
            .runtime()
            .map(wide, &none, &none, &none, &out, scalar0),
    }
}

#[cube]
fn consume_nvfp4(
    wide: &Tile,
    scalar0: ComptimeOption<f32>,
    bounds: RegionBoxBounds,
    nvfp4_sink: &mut RegionNvfp4Sink,
) {
    let microkernel = nvfp4_sink.microkernel;
    let none = ComptimeOption::new_None();
    microkernel.runtime().map(
        wide,
        &none,
        &none,
        &none,
        scalar0,
        bounds,
        &nvfp4_sink.bound,
        &nvfp4_sink.layout,
        &mut nvfp4_sink.out_words,
        &mut nvfp4_sink.out_scales,
    );
}

#[cube]
fn axis_origin(
    at: &Region,
    #[comptime] layout: AxisLayout,
    #[comptime] plain: Dimension,
    #[comptime] block: Dimension,
    #[comptime] inner: Dimension,
) -> usize {
    match layout {
        AxisLayout::Plain => at.origin(plain),
        AxisLayout::InnerOnly => at.origin(inner),
        AxisLayout::Split(inner_extent) => at.origin(block) * inner_extent + at.origin(inner),
    }
}
