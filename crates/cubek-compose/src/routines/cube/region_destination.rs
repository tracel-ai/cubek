//! Cube-scope region-handoff destination facade ([`RegionMapServedDestination`]) applying a fused
//! [`RegionEpilogue`] to each cube's drained shared-memory contraction box.

use core::marker::PhantomData;

use cubecl::ir::{ExpandValue, VectorSize};
use cubecl::std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
};
use cubecl::tile::kind::{GlobalOperand, Write};
use cubecl::tile::launch::{
    OpenedDestination, OpenedDestinationExpand, ServedDestination, ServedDestinationExpand,
};
use cubecl::tile::layout::RuntimeGeometry;
use cubecl::tile::{Dimension, Partitioning, Region, Space, Tile, TileSpec};
use cubecl::{self as cubecl, CubeType, cube, prelude::*, unexpanded};
use cubek_microkernel::map::cube::{
    CubeRegionMapMicrokernel, CubeRegionNvfp4MapMicrokernel, RegionBoxBounds,
};
use cubek_microkernel::row_store::{
    BoundScalar, Nvfp4OutputLayout, RowsNvfp4Layout, TileOrderNvfp4Layout,
};
use cubek_std::matmul_dimensions::{K, KB, KI, M, MB, MI, N, NB, NI};

use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;
use crate::planning::{Nvfp4OutputLayoutKind, RegionEpilogue};

/// How a cube's origin along one matrix axis (rows or columns) is computed from its [`Region`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AxisLayout {
    Plain,
    InnerOnly,
    Split(usize),
}

impl AxisLayout {
    fn from_space(space: &Space, block: Dimension, inner: Dimension) -> Self {
        if !space.contains(inner) {
            return Self::Plain;
        }
        let single_block =
            !space.contains(block) || (!space.is_dynamic(block) && space.extent(block) <= 1);
        match space.is_dynamic(inner) || single_block {
            true => Self::InnerOnly,
            false => Self::Split(space.extent(inner)),
        }
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
struct RegionFloatSink {
    half: Tile,
    amax: ComptimeOption<&'static [Atomic<u32>]>,
    #[cube(comptime)]
    microkernel: CubeRegionMapMicrokernel,
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
struct RegionNvfp4Sink {
    out_words: Box<[u32]>,
    out_scales: Box<[u32]>,
    out_global_scale: Box<[f32]>,
    bound: BoundScalar,
    layout: Nvfp4OutputLayout,
    #[cube(comptime)]
    microkernel: CubeRegionNvfp4MapMicrokernel,
}

#[allow(
    dead_code,
    clippy::large_enum_variant,
    reason = "stack-local compile-time sink payload; variants are constructed via CubeType generated constructors"
)]
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
enum RegionSink {
    Float(RegionFloatSink),
    Nvfp4(RegionNvfp4Sink),
}

/// Cube-scope destination facade intercepting each cube's drained shared-memory contraction box and
/// applying a compile-time [`RegionEpilogue`] before writing global outputs.
#[derive(CubeType)]
pub struct RegionMapServedDestination<E: Numeric> {
    product: Tile,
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

/// Per-cube opened handle for [`RegionMapServedDestination`].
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
impl<E: Numeric> RegionMapServedDestination<E> {
    /// Constructs a region-handoff destination wrapping `served` (for float epilogues) or
    /// `raw_outputs` (for `amax` and NVFP4 epilogues) over `partitioning`.
    pub fn new<VO: Size, S: ServedDestination>(
        operands: &KernelOperands,
        served: &S,
        raw_outputs: &mut ComptimeOption<RawOutputs>,
        partitioning: &Partitioning,
        #[comptime] epilogue: RegionEpilogue,
        #[comptime] box_row_count: usize,
        #[comptime] box_col_count: usize,
    ) -> Self {
        let half_rows = operands.u32_scalar(0usize);
        let half_cols = operands.u32_scalar(1usize);
        let space = comptime!(partitioning.space().clone());
        let row_layout = comptime!(AxisLayout::from_space(&space, MB, MI));
        let col_layout = comptime!(AxisLayout::from_space(&space, NB, NI));
        let product = build_unwritten_product_tile::<E, VO>(partitioning, half_rows, half_cols);
        let sink = build_region_sink::<S>(operands, served, raw_outputs, epilogue);
        RegionMapServedDestination::<E> {
            product,
            sink,
            scalar0: operands.optional_f32_scalar(),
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
impl<E: Numeric> ServedDestination for RegionMapServedDestination<E> {
    type Opened = RegionMapOpenedDestination<E>;

    fn tile(&self) -> Tile {
        self.product.clone()
    }

    fn open(&self, _owner: &Region, _sum: &Tile) -> RegionMapOpenedDestination<E> {
        RegionMapOpenedDestination::<E> {
            sink: self.sink.clone(),
            scalar0: self.scalar0,
            half_rows: self.half_rows,
            half_cols: self.half_cols,
            box_row_count: self.box_row_count,
            box_col_count: self.box_col_count,
            row_layout: self.row_layout,
            col_layout: self.col_layout,
            _elem: PhantomData,
        }
    }

    fn finish(&self) {
        let mut sink = self.sink.clone();
        match &mut sink {
            RegionSink::Float(_) => {}
            RegionSink::Nvfp4(nvfp4_sink) => publish_nvfp4_global_scale(nvfp4_sink),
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
fn publish_nvfp4_global_scale(nvfp4_sink: &mut RegionNvfp4Sink) {
    if CUBE_POS == 0usize && UNIT_POS == 0u32 {
        nvfp4_sink.out_global_scale[0usize] = nvfp4_sink.bound.nvfp4_coarse_scale();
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
fn build_region_sink<S: ServedDestination>(
    operands: &KernelOperands,
    served: &S,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    #[comptime] epilogue: RegionEpilogue,
) -> RegionSink {
    match epilogue {
        RegionEpilogue::Float { map, with_amax } => RegionSink::new_Float(RegionFloatSink {
            half: served.tile(),
            amax: extract_atomic_u32(raw_outputs, with_amax),
            microkernel: map,
        }),
        RegionEpilogue::Nvfp4 { map, layout } => {
            build_nvfp4_region_sink(operands, raw_outputs, map, layout)
        }
    }
}

#[cube]
fn build_nvfp4_region_sink(
    operands: &KernelOperands,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    #[comptime] microkernel: CubeRegionNvfp4MapMicrokernel,
    #[comptime] layout_kind: Nvfp4OutputLayoutKind,
) -> RegionSink {
    let raw = raw_outputs.as_mut().unwrap();
    let layout = build_nvfp4_layout(operands, layout_kind);
    RegionSink::new_Nvfp4(RegionNvfp4Sink {
        out_words: raw.buf_u32_0.as_ref().unwrap().clone(),
        out_scales: raw.buf_u32_1.as_ref().unwrap().clone(),
        out_global_scale: raw.buf_f32_0.as_ref().unwrap().clone(),
        bound: operands.nvfp4_bound().clone(),
        layout,
        microkernel,
    })
}

#[cube]
fn extract_atomic_u32(
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    #[comptime] with_amax: bool,
) -> ComptimeOption<&'static [Atomic<u32>]> {
    if with_amax {
        let raw = raw_outputs.as_mut().unwrap();
        raw.atomic_u32
    } else {
        ComptimeOption::new_None()
    }
}

#[cube]
fn build_nvfp4_layout(
    operands: &KernelOperands,
    #[comptime] layout: Nvfp4OutputLayoutKind,
) -> Nvfp4OutputLayout {
    match layout {
        Nvfp4OutputLayoutKind::Rows => Nvfp4OutputLayout::new_Rows(RowsNvfp4Layout {
            row_words: operands.u32_scalar(2usize),
            row_scale_words: operands.u32_scalar(3usize),
        }),
        Nvfp4OutputLayoutKind::TileOrder {
            tile_k_count,
            tile_row_count,
        } => Nvfp4OutputLayout::new_TileOrder(TileOrderNvfp4Layout {
            tile_k: tile_k_count,
            tile_rows: tile_row_count,
            strip_words: operands.u32_scalar(2usize),
            strip_scale_words: operands.u32_scalar(3usize),
        }),
    }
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

fn product_dims_of(space: &Space) -> Vec<Dimension> {
    space
        .dimensions()
        .filter(|&dim| dim != K && dim != KB && dim != KI)
        .collect()
}

#[cube]
fn dim_runtime_extent(
    #[comptime] space: Space,
    #[comptime] dim: Dimension,
    half_rows: u32,
    half_cols: u32,
) -> u32 {
    if !space.is_dynamic(dim) {
        (space.extent(dim) as u32).runtime()
    } else {
        dynamic_dim_extent(space, dim, half_rows, half_cols)
    }
}

#[cube]
fn dynamic_dim_extent(
    #[comptime] space: Space,
    #[comptime] dim: Dimension,
    half_rows: u32,
    half_cols: u32,
) -> u32 {
    match dim {
        M | MI => half_rows,
        MB => half_rows / (space.extent(MI) as u32),
        N | NI => half_cols,
        NB => half_cols / (space.extent(NI) as u32),
        _ => 1u32.runtime(),
    }
}

#[allow(
    clippy::needless_range_loop,
    reason = "CubeCL #[unroll] loops require integer ranges"
)]
#[cube]
fn build_product_geometry(
    #[comptime] space: Space,
    #[comptime] product_dims: Vec<Dimension>,
    half_rows: u32,
    half_cols: u32,
) -> (RuntimeGeometry, u32) {
    let rank = product_dims.len();
    let mut extents = Sequence::<u32>::new();
    let mut elements = 1u32.runtime();
    #[unroll]
    for i in 0..rank {
        let extent = dim_runtime_extent(space.clone(), product_dims[i], half_rows, half_cols);
        extents.push(extent);
        elements *= extent;
    }
    let mut geometry = RuntimeGeometry::new();
    #[unroll]
    for i in 0..rank {
        let mut stride = 1u32.runtime();
        #[unroll]
        for j in (i + 1)..rank {
            stride *= *extents.index(j);
        }
        geometry.push(*extents.index(i), stride);
    }
    (geometry, elements)
}

#[cube]
fn build_unwritten_product_tile<E: Numeric, VO: Size>(
    partitioning: &Partitioning,
    half_rows: u32,
    half_cols: u32,
) -> Tile {
    let space = comptime!(partitioning.space().clone());
    let product_dims = comptime!(product_dims_of(&space));
    let (geometry, elements) =
        build_product_geometry(space.clone(), product_dims.clone(), half_rows, half_cols);
    let unwritten = unwritten_sink::<E, VO>(elements as usize);
    GlobalOperand::sink::<E>(
        unwritten,
        geometry,
        VO::value(),
        space,
        comptime!(TileSpec::direct(&product_dims)),
        Write::Replace,
    )
    .tile::<E>(comptime!(partitioning.levels().to_vec()))
}

#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the line width is read by the expansion, which builds the unwritten backing"
)]
fn unwritten_sink<E: Numeric, N: Size>(_elements: usize) -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

mod unwritten_sink {
    use super::*;

    pub fn expand<E: Numeric, N: Size>(
        _scope: &Scope,
        elements: NativeExpand<usize>,
    ) -> ErasedTensorExpand<E, WriteOnly> {
        ErasedTensorExpand::new(Unwritten::<E, N> {
            elements,
            _element: PhantomData,
        })
    }
}

struct Unwritten<E: Numeric, N: Size> {
    elements: NativeExpand<usize>,
    _element: PhantomData<(E, N)>,
}

impl<E: Numeric, N: Size> ErasedTensorOperationsExpand<E> for Unwritten<E, N> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        <N as Size>::__expand_value(scope)
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        let width = <N as Size>::__expand_value(scope).__expand_runtime_method(scope);
        self.elements.__expand_div_method(scope, width)
    }

    fn __expand_write_line_method(
        &mut self,
        _scope: &Scope,
        _index: NativeExpand<usize>,
        _value: ExpandValue,
    ) {
        panic!(
            "RegionMapServedDestination: contraction wrote directly to its unwritten product tile \
             instead of handing off its drained shared-memory box"
        );
    }
}

impl<E: Numeric, N: Size> WritesLines<E> for Unwritten<E, N> {}

#[cfg(test)]
mod tests {
    use super::{AxisLayout, product_dims_of};
    use cubecl::tile::Space;
    use cubek_std::matmul_dimensions::{K, KB, KI, M, MB, MI, N, NB, NI, S};

    #[test]
    fn axis_layout_matches_plain_single_block_and_split_spaces() {
        let plain = Space::new(&[(M, 37), (N, 96)]);
        assert_eq!(AxisLayout::from_space(&plain, MB, MI), AxisLayout::Plain);
        assert_eq!(AxisLayout::from_space(&plain, NB, NI), AxisLayout::Plain);

        let dyn_inner = Space::new(&[(MB, 1), (MI, 128), (NB, 4), (NI, 128)]).with_dynamic(&[MI]);
        assert_eq!(
            AxisLayout::from_space(&dyn_inner, MB, MI),
            AxisLayout::InnerOnly
        );
        assert_eq!(
            AxisLayout::from_space(&dyn_inner, NB, NI),
            AxisLayout::Split(128)
        );
    }

    #[test]
    fn product_dims_filters_contracted_axes_and_preserves_order() {
        let plain = Space::new(&[(M, 16), (S, 2), (N, 64), (K, 128)]);
        assert_eq!(product_dims_of(&plain), vec![M, S, N]);

        let blocked = Space::new(&[
            (MB, 1),
            (MI, 16),
            (S, 2),
            (NB, 2),
            (NI, 64),
            (KB, 4),
            (KI, 128),
        ]);
        assert_eq!(product_dims_of(&blocked), vec![MB, MI, S, NB, NI]);
    }
}
