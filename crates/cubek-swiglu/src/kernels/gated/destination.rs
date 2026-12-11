//! The destination of a gated product: each cube's Region of the product, drained whole into
//! shared memory, gated into either a float half (optionally recording `amax`) or packed NVFP4
//! buffers directly in registers ([`GatedSwigluDestination`]).

use crate::kernels::GatedNvfp4Output;
use core::marker::PhantomData;
use cubecl::ir::{ElemType, ExpandValue, FloatKind, VectorSize};
use cubecl::std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
};
use cubecl::tile::kind::{GlobalOperand, Write};
use cubecl::tile::launch::{
    Destination, DestinationLaunch, OpenedDestination, OpenedDestinationExpand, ServedDestination,
    ServedDestinationExpand, Unbound,
};
use cubecl::tile::layout::RuntimeGeometry;
use cubecl::tile::{
    Dimension, Partitioning, Region, Space, Tile, TileSpec, TileTensor, TileTensorLaunch,
};
use cubecl::{self as cubecl, CubeLaunch, CubeType, cube, prelude::*, unexpanded};
use cubek_microkernel::swiglu::cube::{
    BoundScalar, BoundScalarArgs, CubeRegionSwigluMicrokernel, CubeRegionSwigluNvfp4Microkernel,
    Nvfp4OutputLayout, SwigluBoxBounds,
};
use cubek_std::matmul_dimensions::{M, MB, MI, N, NB, NI, S};

/// How a cube's origin along one matrix axis (rows or columns) is computed from its [`Region`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AxisLayout {
    /// Plain space (`M` or `N`).
    Plain,
    /// Block-split space whose block dimension has extent `1` (`MI` or `NI` alone, safe when `MI`
    /// is dynamic).
    InnerOnly,
    /// Block-split space with multiple blocks, each `inner_extent` elements wide.
    Split(usize),
}

impl AxisLayout {
    fn from_space(space: &Space, block: Dimension, inner: Dimension) -> Self {
        if !space.contains(inner) {
            return Self::Plain;
        }
        let single_block =
            space.contains(block) && !space.is_dynamic(block) && space.extent(block) <= 1;
        if space.is_dynamic(inner) || single_block {
            Self::InnerOnly
        } else {
            Self::Split(space.extent(inner))
        }
    }
}

/// Widest power-of-two width `<= requested` that divides `innermost_extent`.
fn effective_read_width(requested: usize, innermost_extent: usize) -> usize {
    let mut width = 1usize;
    while width * 2 <= requested && innermost_extent.is_multiple_of(width * 2) {
        width *= 2;
    }
    width
}

/// A product's destination that gates each Region its cubes hand over whole:
/// `silu` of the gate's role times the up's, either into a float half (with optional `amax`
/// reduction) or directly into packed NVFP4 buffers.
pub struct GatedSwigluDestination;

/// Float-half sink launch arguments: the half tensor and an optional 1-word `Atomic<u32>` `amax`.
#[derive(CubeType, CubeLaunch)]
pub struct GatedHalfSinkArg {
    pub half: TileTensor<'static>,
    pub amax: ComptimeOption<&'static [Atomic<u32>]>,
}

/// Packed NVFP4 sink launch arguments: packed `e2m1` words, packed `ue4m3` block scales, `f32`
/// per-tensor scale, calibration bound, and output layout.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct GatedNvfp4SinkArg {
    pub out_words: Box<[u32]>,
    pub out_scales: Box<[u32]>,
    pub out_global_scale: Box<[f32]>,
    pub bound: BoundScalar,
    pub layout: Nvfp4OutputLayout,
}

/// Output sink selected at launch time for [`GatedSwigluDestination`].
#[derive(CubeType, CubeLaunch)]
#[allow(
    dead_code,
    reason = "constructed through CubeLaunch/CubeType expansion"
)]
pub enum GatedSwigluSinkArg {
    Half(GatedHalfSinkArg),
    Nvfp4(GatedNvfp4SinkArg),
}

/// [`GatedSwigluDestination`]'s launch argument: the selected sink, the output's runtime extents,
/// and the product's dense geometry and spec, which the tile no store writes is stated in.
#[derive(CubeType, CubeLaunch)]
pub struct GatedSwigluArg {
    /// Selected sink: float half (with optional `amax`) or packed NVFP4 buffers.
    pub sink: GatedSwigluSinkArg,
    /// Runtime rows of the logical gated output.
    pub half_rows: u32,
    /// Runtime columns of the logical gated output.
    pub half_cols: u32,
    /// The product's extents, one per dimension of its space.
    pub shape: Sequence<u32>,
    /// The product's dense strides, one per dimension of its space.
    pub strides: Sequence<u32>,
    /// The product's cells, over every dimension.
    pub elements: u32,
    /// The width the launch serves the product's tile at.
    #[cube(comptime)]
    pub width: usize,
    /// The dimensions of the product's space.
    #[cube(comptime)]
    pub rank: usize,
    /// The product's spec, which the launch derived for its own output.
    #[cube(comptime)]
    pub spec: TileSpec,
    /// Target vector width for revectorized shared-memory box reads.
    #[cube(comptime)]
    pub read_width: usize,
    /// The cube's float-half gating microkernel.
    #[cube(comptime)]
    pub microkernel: CubeRegionSwigluMicrokernel,
    /// The cube's NVFP4 gating microkernel.
    #[cube(comptime)]
    pub nvfp4_microkernel: CubeRegionSwigluNvfp4Microkernel,
    /// Rows of the gated output one cube's box covers.
    #[cube(comptime)]
    pub box_rows: usize,
    /// Columns of the gated output one cube's box covers.
    #[cube(comptime)]
    pub box_cols: usize,
}

/// Served float-half sink with `half` bound as a `Tile`.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct GatedHalfServed {
    half: Tile,
    amax: ComptimeOption<&'static [Atomic<u32>]>,
}

/// Served output sink held inside [`GatedSwigluServedDestination`] and
/// [`GatedSwigluOpenedDestination`].
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
#[allow(
    dead_code,
    clippy::large_enum_variant,
    reason = "constructed through CubeType expansion; CubeType enums cannot box variants"
)]
pub enum GatedSwigluServedSink {
    Half(GatedHalfServed),
    Nvfp4(GatedNvfp4SinkArg),
}

/// What [`GatedSwigluDestination`] serves a kernel: the product's tile no store writes, the
/// selected sink, and the gating microkernels. `E` is the product's element, the one its box is
/// drained in.
#[derive(CubeType)]
pub struct GatedSwigluServedDestination<E: Numeric> {
    product: Tile,
    sink: GatedSwigluServedSink,
    half_rows: u32,
    half_cols: u32,
    #[cube(comptime)]
    read_width: usize,
    #[cube(comptime)]
    microkernel: CubeRegionSwigluMicrokernel,
    #[cube(comptime)]
    nvfp4_microkernel: CubeRegionSwigluNvfp4Microkernel,
    #[cube(comptime)]
    box_rows: usize,
    #[cube(comptime)]
    box_cols: usize,
    #[cube(comptime)]
    row_layout: AxisLayout,
    #[cube(comptime)]
    col_layout: AxisLayout,
    #[cube(comptime)]
    _box: PhantomData<E>,
}

/// [`GatedSwigluServedDestination`] opened for a cube: where its box, of `E`, is gated into.
#[derive(CubeType)]
pub struct GatedSwigluOpenedDestination<E: Numeric> {
    sink: GatedSwigluServedSink,
    half_rows: u32,
    half_cols: u32,
    #[cube(comptime)]
    read_width: usize,
    #[cube(comptime)]
    microkernel: CubeRegionSwigluMicrokernel,
    #[cube(comptime)]
    nvfp4_microkernel: CubeRegionSwigluNvfp4Microkernel,
    #[cube(comptime)]
    box_rows: usize,
    #[cube(comptime)]
    box_cols: usize,
    #[cube(comptime)]
    row_layout: AxisLayout,
    #[cube(comptime)]
    col_layout: AxisLayout,
    #[cube(comptime)]
    _box: PhantomData<E>,
}

#[cube]
impl Destination for GatedSwigluDestination {
    type Arg<E: Numeric> = GatedSwigluArg;
    type Served<E: Numeric> = GatedSwigluServedDestination<E>;

    #[allow(
        clippy::clone_on_copy,
        reason = "cube macro expands ComptimeOption clone"
    )]
    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> GatedSwigluServedDestination<E> {
        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for dimension in 0..comptime!(arg.rank) {
            geometry.push(*arg.shape.index(dimension), *arg.strides.index(dimension));
        }
        let size!(W) = comptime!(arg.width);
        let unwritten = unwritten_sink::<E, W>(arg.elements as usize);
        let product = GlobalOperand::sink::<E>(
            unwritten,
            geometry,
            comptime!(arg.width),
            comptime!(partitioning.space().clone()),
            comptime!(arg.spec.clone()),
            Write::Replace,
        )
        .tile::<E>(comptime!(partitioning.levels().to_vec()));
        let space = comptime!(partitioning.space().clone());
        let row_layout = comptime!(AxisLayout::from_space(&space, MB, MI));
        let col_layout = comptime!(AxisLayout::from_space(&space, NB, NI));
        let sink = match &mut arg.sink {
            GatedSwigluSinkArg::Half(half_arg) => {
                GatedSwigluServedSink::new_Half(GatedHalfServed {
                    half: half_arg.half.tile_mut(partitioning),
                    amax: half_arg.amax.clone(),
                })
            }
            GatedSwigluSinkArg::Nvfp4(nvfp4_arg) => {
                GatedSwigluServedSink::new_Nvfp4(nvfp4_arg.clone())
            }
        };
        GatedSwigluServedDestination::<E> {
            product,
            sink,
            half_rows: arg.half_rows,
            half_cols: arg.half_cols,
            read_width: comptime!(arg.read_width),
            microkernel: comptime!(arg.microkernel),
            nvfp4_microkernel: comptime!(arg.nvfp4_microkernel),
            box_rows: comptime!(arg.box_rows),
            box_cols: comptime!(arg.box_cols),
            row_layout,
            col_layout,
            _box: PhantomData,
        }
    }
}

#[cube]
impl<E: Numeric> ServedDestination for GatedSwigluServedDestination<E> {
    type Opened = GatedSwigluOpenedDestination<E>;

    fn tile(&self) -> Tile {
        self.product.clone()
    }

    #[allow(
        clippy::clone_on_copy,
        reason = "cube macro expands ComptimeOption clone"
    )]
    fn open(&self, _owner: &Region, _sum: &Tile) -> GatedSwigluOpenedDestination<E> {
        GatedSwigluOpenedDestination::<E> {
            sink: self.sink.clone(),
            half_rows: self.half_rows,
            half_cols: self.half_cols,
            read_width: comptime!(self.read_width),
            microkernel: comptime!(self.microkernel),
            nvfp4_microkernel: comptime!(self.nvfp4_microkernel),
            box_rows: comptime!(self.box_rows),
            box_cols: comptime!(self.box_cols),
            row_layout: comptime!(self.row_layout),
            col_layout: comptime!(self.col_layout),
            _box: PhantomData,
        }
    }

    /// Nothing: each cube met after its last box ([`OpenedDestination::close`]).
    fn finish(&self) {}
}

#[cube]
impl<E: Numeric> GatedSwigluOpenedDestination<E> {
    fn box_bounds(&self, at: &Region) -> SwigluBoxBounds {
        SwigluBoxBounds {
            row_origin: axis_origin(at, comptime!(self.row_layout), M, MB, MI),
            col_origin: axis_origin(at, comptime!(self.col_layout), N, NB, NI),
            rows: self.half_rows as usize,
            cols: self.half_cols as usize,
            box_rows: comptime!(self.box_rows),
            box_cols: comptime!(self.box_cols),
        }
    }

    #[allow(
        clippy::clone_on_copy,
        reason = "cube macro expands ComptimeOption clone"
    )]
    fn consume_half(
        &self,
        at: &Region,
        gate: &Tile,
        up: &Tile,
        bounds: SwigluBoxBounds,
        half_sink: &mut GatedHalfServed,
    ) {
        let microkernel = comptime!(self.microkernel);
        let out = half_sink.half.at(at);
        #[comptime]
        match half_sink.amax.clone() {
            ComptimeOption::Some(amax) => {
                microkernel
                    .runtime()
                    .swiglu_with_amax(gate, up, &out, amax, bounds);
            }
            ComptimeOption::None => microkernel.runtime().swiglu(gate, up, &out),
        }
    }

    fn consume_nvfp4(
        &self,
        gate: &Tile,
        up: &Tile,
        bounds: SwigluBoxBounds,
        nvfp4_sink: &mut GatedNvfp4SinkArg,
    ) {
        let microkernel = comptime!(self.nvfp4_microkernel);
        microkernel.runtime().swiglu_nvfp4(
            gate,
            up,
            bounds,
            &nvfp4_sink.bound,
            &nvfp4_sink.layout,
            &mut nvfp4_sink.out_words,
            &mut nvfp4_sink.out_scales,
            &mut nvfp4_sink.out_global_scale,
        );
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
    #[comptime]
    match layout {
        AxisLayout::Plain => at.origin(plain),
        AxisLayout::InnerOnly => at.origin(inner),
        AxisLayout::Split(inner_extent) => at.origin(block) * inner_extent + at.origin(inner),
    }
}

#[cube]
impl<E: Numeric> OpenedDestination for GatedSwigluOpenedDestination<E> {
    /// `sum`, the box its cube drained whole into shared memory, its gate's role and its up's
    /// revectored for wide shared-memory reads and gated into the selected sink. The cube meets
    /// first, so every plane's drain is visible to every unit that reads it.
    fn consume(&mut self, at: &Region, sum: &Tile) {
        sync_cube();
        let read_width = comptime!(effective_read_width(
            self.read_width,
            sum.space().extent_at(sum.space().rank() - 1),
        ));
        let wide = if read_width > 1 {
            sum.revectored(read_width)
        } else {
            sum.clone()
        };
        let gate = wide.restricted(S, 0usize);
        let up = wide.restricted(S, 1usize);
        let bounds = self.box_bounds(at);
        let mut sink = self.sink.clone();
        match &mut sink {
            GatedSwigluServedSink::Half(half_sink) => {
                self.consume_half(at, &gate, &up, bounds, half_sink);
            }
            GatedSwigluServedSink::Nvfp4(nvfp4_sink) => {
                self.consume_nvfp4(&gate, &up, bounds, nvfp4_sink);
            }
        }
    }

    /// The cube meets again, so nothing writes the box before every unit has read it.
    fn close(&mut self) {
        sync_cube();
    }
}

/// Host-side sink operand for [`GatedSwigluOperand`].
pub enum GatedSwigluSinkOperand {
    Half {
        half: TileTensorLaunch,
        amax: Option<BufferArg>,
    },
    Nvfp4(GatedNvfp4Output),
}

/// What [`GatedSwigluDestination`] launches from: the selected sink, the logical output extents,
/// what the product derived for its own output, the SMEM read width, and the cube's gating.
pub struct GatedSwigluOperand {
    pub sink: GatedSwigluSinkOperand,
    pub half_rows: u32,
    pub half_cols: u32,
    pub product: Unbound,
    pub read_width: usize,
    pub microkernel: CubeRegionSwigluMicrokernel,
    pub nvfp4_microkernel: CubeRegionSwigluNvfp4Microkernel,
    pub box_rows: usize,
    pub box_cols: usize,
}

impl DestinationLaunch for GatedSwigluDestination {
    type Operand = GatedSwigluOperand;

    fn arg<E: Numeric>(operand: GatedSwigluOperand) -> GatedSwigluArgLaunch {
        let Unbound {
            spec,
            vector_value_count,
            geometry,
        } = operand.product;
        let elements = geometry.shape().iter().product::<usize>();
        let sink = match operand.sink {
            GatedSwigluSinkOperand::Half { half, amax } => {
                GatedSwigluSinkArgArgs::Half(GatedHalfSinkArgLaunch::new(half, amax.into()))
            }
            GatedSwigluSinkOperand::Nvfp4(nvfp4) => {
                let bound = match nvfp4.bound_elem {
                    ElemType::Float(FloatKind::F32) => {
                        BoundScalarArgs::F32(unsafe { BufferArg::from_raw_parts(nvfp4.bound, 1) })
                    }
                    ElemType::Float(FloatKind::F16) => {
                        BoundScalarArgs::F16(unsafe { BufferArg::from_raw_parts(nvfp4.bound, 1) })
                    }
                    ElemType::Float(FloatKind::BF16) => {
                        BoundScalarArgs::Bf16(unsafe { BufferArg::from_raw_parts(nvfp4.bound, 1) })
                    }
                    other => {
                        panic!("GatedSwigluDestination: unsupported bound element {other:?}")
                    }
                };
                GatedSwigluSinkArgArgs::Nvfp4(GatedNvfp4SinkArgLaunch::new(
                    unsafe { BufferArg::from_raw_parts(nvfp4.out_words, nvfp4.out_words_len) },
                    unsafe { BufferArg::from_raw_parts(nvfp4.out_scales, nvfp4.out_scales_len) },
                    unsafe { BufferArg::from_raw_parts(nvfp4.out_global_scale, 1) },
                    bound,
                    nvfp4.layout.into_launch_args(),
                ))
            }
        };
        GatedSwigluArgLaunch::new(
            sink,
            operand.half_rows,
            operand.half_cols,
            geometry.shape().iter().map(|&e| e as u32).collect(),
            geometry.strides().iter().map(|&s| s as u32).collect(),
            elements as u32,
            vector_value_count,
            geometry.rank(),
            spec,
            operand.read_width,
            operand.microkernel,
            operand.nvfp4_microkernel,
            operand.box_rows,
            operand.box_cols,
        )
    }
}

/// The write-only erased tensor behind the product's tile, `elements` long in lines of `N`, which
/// nothing writes: the box reaches its output through [`GatedSwigluOpenedDestination`] alone.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the line width is read by the expansion, which builds the backing; this body never runs"
)]
fn unwritten_sink<E: Numeric, N: Size>(_elements: usize) -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

/// The expansion of [`unwritten_sink`], written by hand: an erased tensor's backing is built only
/// at expansion, which a `#[cube]` body cannot reach.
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

/// The backing no store writes. A write through it is a store the destination does not make, so
/// the kernel that would make it fails as it expands.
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
            "GatedSwigluDestination: the product stored into its tile, which a destination \
             handed whole Regions never writes"
        );
    }
}

impl<E: Numeric, N: Size> WritesLines<E> for Unwritten<E, N> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_layout_is_plain_when_inner_dimension_absent() {
        let space = Space::new(&[(M, 37), (N, 96)]);
        assert_eq!(AxisLayout::from_space(&space, MB, MI), AxisLayout::Plain);
        assert_eq!(AxisLayout::from_space(&space, NB, NI), AxisLayout::Plain);
    }

    #[test]
    fn axis_layout_is_inner_only_when_inner_is_dynamic() {
        let space = Space::new(&[(MB, 1), (MI, 128), (NB, 4), (NI, 128)]).with_dynamic(&[MI]);
        assert_eq!(
            AxisLayout::from_space(&space, MB, MI),
            AxisLayout::InnerOnly
        );
        assert_eq!(
            AxisLayout::from_space(&space, NB, NI),
            AxisLayout::Split(128)
        );
    }

    #[test]
    fn axis_layout_is_inner_only_when_single_block() {
        let space = Space::new(&[(MB, 1), (MI, 128), (NB, 2), (NI, 64)]);
        assert_eq!(
            AxisLayout::from_space(&space, MB, MI),
            AxisLayout::InnerOnly
        );
        assert_eq!(
            AxisLayout::from_space(&space, NB, NI),
            AxisLayout::Split(64)
        );
    }

    #[test]
    fn effective_read_width_clamps_to_innermost_divisor() {
        assert_eq!(effective_read_width(8, 64), 8);
        assert_eq!(effective_read_width(8, 12), 4);
        assert_eq!(effective_read_width(8, 6), 2);
        assert_eq!(effective_read_width(8, 5), 1);
    }
}
