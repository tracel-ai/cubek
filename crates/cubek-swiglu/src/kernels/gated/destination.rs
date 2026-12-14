//! The destination of a gated product: each cube's Region of the product, drained whole into
//! shared memory, gated into either a float half (optionally recording `amax`) or packed NVFP4
//! buffers directly in registers ([`GatedSwigluDestination`]).

use crate::kernels::{GATED_NVFP4_BUFFER_MISSTATED, GatedNvfp4Output};
use core::marker::PhantomData;
use cubecl::ir::{ElemType, ExpandValue, FloatKind, VectorSize};
use cubecl::std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
};
use cubecl::tile::kind::{GlobalOperand, Write};
use cubecl::tile::launch::{
    Decline, Destination, DestinationLaunch, OpenedDestination, OpenedDestinationExpand,
    ServedDestination, ServedDestinationExpand, Unbound,
};
use cubecl::tile::layout::RuntimeGeometry;
use cubecl::tile::{
    Dimension, Partitioning, Region, Space, Tile, TileSpec, TileTensor, TileTensorLaunch,
};
use cubecl::{self as cubecl, CubeLaunch, CubeType, cube, prelude::*, unexpanded};
use cubek_microkernel::swiglu::cube::{
    BoundScalar, BoundScalarArgs, CubeRegionNvfp4SwigluMicrokernel, CubeRegionSwigluMicrokernel,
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
            !space.contains(block) || (!space.is_dynamic(block) && space.extent(block) <= 1);
        if space.is_dynamic(inner) || single_block {
            Self::InnerOnly
        } else {
            Self::Split(space.extent(inner))
        }
    }
}

/// A product's destination that gates each Region its cubes hand over whole:
/// `silu` of the gate's role times the up's, either into a float half (with optional `amax`
/// reduction) or directly into packed NVFP4 buffers.
pub struct GatedSwigluDestination;

/// Float-half sink launch arguments: the half tensor, optional 1-word `Atomic<u32>` `amax`, and
/// the cube's float-half gating microkernel.
#[derive(CubeType, CubeLaunch)]
pub struct GatedHalfSinkArg {
    pub half: TileTensor<'static>,
    pub amax: ComptimeOption<&'static [Atomic<u32>]>,
    #[cube(comptime)]
    pub microkernel: CubeRegionSwigluMicrokernel,
}

/// Packed NVFP4 sink launch arguments: packed `e2m1` words, packed `ue4m3` block scales, `f32`
/// per-tensor scale, calibration bound, output layout, and the cube's NVFP4 gating microkernel.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct GatedNvfp4SinkArg {
    pub out_words: Box<[u32]>,
    pub out_scales: Box<[u32]>,
    pub out_global_scale: Box<[f32]>,
    pub bound: BoundScalar,
    pub layout: Nvfp4OutputLayout,
    #[cube(comptime)]
    pub microkernel: CubeRegionNvfp4SwigluMicrokernel,
}

/// Output sink selected at launch time for [`GatedSwigluDestination`].
#[allow(
    dead_code,
    reason = "variants are constructed via CubeLaunch Args and matched inside #[cube] expansion"
)]
#[derive(CubeType, CubeLaunch)]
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
    pub half: Tile,
    pub amax: ComptimeOption<&'static [Atomic<u32>]>,
    #[cube(comptime)]
    pub microkernel: CubeRegionSwigluMicrokernel,
}

/// Served output sink held inside [`GatedSwigluServedDestination`] and
/// [`GatedSwigluOpenedDestination`].
#[allow(
    dead_code,
    reason = "variants are constructed via CubeType generated constructors inside #[cube] expansion"
)]
#[expect(
    clippy::large_enum_variant,
    reason = "stack-local served destination argument; boxing would add a heap allocation per launch"
)]
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub enum GatedSwigluServedSink {
    Half(GatedHalfServed),
    Nvfp4(GatedNvfp4SinkArg),
}

/// What [`GatedSwigluDestination`] serves a kernel: the product's tile no store writes and the
/// selected sink. `E` is the product's element, the one its box is drained in.
#[derive(CubeType)]
pub struct GatedSwigluServedDestination<E: Numeric> {
    product: Tile,
    sink: GatedSwigluServedSink,
    half_rows: u32,
    half_cols: u32,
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
                    microkernel: comptime!(half_arg.microkernel),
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
            box_rows: comptime!(self.box_rows),
            box_cols: comptime!(self.box_cols),
            row_layout: comptime!(self.row_layout),
            col_layout: comptime!(self.col_layout),
            _box: PhantomData,
        }
    }

    /// Publishes the NVFP4 per-tensor scale once from cube 0 unit 0; no-op for float-half sinks.
    fn finish(&self) {
        let mut sink = self.sink.clone();
        match &mut sink {
            GatedSwigluServedSink::Half(_) => (),
            GatedSwigluServedSink::Nvfp4(nvfp4_sink) => publish_nvfp4_global_scale(nvfp4_sink),
        }
    }
}

/// Writes the floored per-tensor NVFP4 coarse scale once per launch from cube 0, unit 0.
#[cube]
fn publish_nvfp4_global_scale(nvfp4_sink: &mut GatedNvfp4SinkArg) {
    if CUBE_POS == 0usize && UNIT_POS == 0u32 {
        nvfp4_sink.out_global_scale[0usize] = nvfp4_sink.bound.nvfp4_coarse_scale();
    }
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
        let microkernel = comptime!(half_sink.microkernel);
        let out = half_sink.half.at(at);
        #[comptime]
        match half_sink.amax.clone() {
            ComptimeOption::Some(amax) => microkernel
                .runtime()
                .swiglu_with_amax(gate, up, &out, amax, bounds),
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
        let microkernel = comptime!(nvfp4_sink.microkernel);
        microkernel.runtime().swiglu_nvfp4(
            gate,
            up,
            bounds,
            &nvfp4_sink.bound,
            &nvfp4_sink.layout,
            &mut nvfp4_sink.out_words,
            &mut nvfp4_sink.out_scales,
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
    /// `sum`, the box its cube drained whole into shared memory, widened via [`Tile::widened`]
    /// for wide shared-memory reads and gated into the selected sink. The cube meets first, so
    /// every plane's drain is visible to every unit that reads it.
    fn consume(&mut self, at: &Region, sum: &Tile) {
        sync_cube();
        let wide = sum.widened();
        let gate = wide.restricted(S, 0usize);
        let up = wide.restricted(S, 1usize);
        let bounds = self.box_bounds(at);
        let mut sink = self.sink.clone();
        match &mut sink {
            GatedSwigluServedSink::Half(half_sink) => {
                self.consume_half(at, &gate, &up, bounds, half_sink)
            }
            GatedSwigluServedSink::Nvfp4(nvfp4_sink) => {
                self.consume_nvfp4(&gate, &up, bounds, nvfp4_sink)
            }
        }
    }

    /// The cube meets again, so nothing writes the box before every unit has read it.
    fn close(&mut self) {
        sync_cube();
    }
}

/// The float element an NVFP4 sink's calibration bound holds, which picks the [`BoundScalar`]
/// its launch binds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundElement {
    F32,
    F16,
    Bf16,
}

impl TryFrom<ElemType> for BoundElement {
    type Error = Decline;

    /// # Errors
    ///
    /// [`GATED_NVFP4_BUFFER_MISSTATED`] for an element other than `f32`, `f16` and `bf16`.
    fn try_from(element: ElemType) -> Result<Self, Decline> {
        match element {
            ElemType::Float(FloatKind::F32) => Ok(Self::F32),
            ElemType::Float(FloatKind::F16) => Ok(Self::F16),
            ElemType::Float(FloatKind::BF16) => Ok(Self::Bf16),
            _ => Err(GATED_NVFP4_BUFFER_MISSTATED),
        }
    }
}

impl From<BoundElement> for ElemType {
    fn from(element: BoundElement) -> Self {
        match element {
            BoundElement::F32 => ElemType::Float(FloatKind::F32),
            BoundElement::F16 => ElemType::Float(FloatKind::F16),
            BoundElement::Bf16 => ElemType::Float(FloatKind::BF16),
        }
    }
}

/// A [`GatedNvfp4Output`] an NVFP4 sink writes, beside the float element the launch binds the
/// output's bound at.
///
/// # Guarantees
///
/// - The element is the one the output's `bound_elem` names.
pub struct GatedNvfp4SinkOutput {
    output: GatedNvfp4Output,
    bound: BoundElement,
}

impl TryFrom<GatedNvfp4Output> for GatedNvfp4SinkOutput {
    type Error = Decline;

    /// # Errors
    ///
    /// [`GATED_NVFP4_BUFFER_MISSTATED`] where the output's bound is stated in an element other
    /// than `f32`, `f16` and `bf16`.
    fn try_from(output: GatedNvfp4Output) -> Result<Self, Decline> {
        let bound = BoundElement::try_from(output.bound_elem)?;
        Ok(Self { output, bound })
    }
}

/// Host-side sink operand for [`GatedSwigluOperand`].
pub enum GatedSwigluSinkOperand {
    Half {
        half: TileTensorLaunch,
        amax: Option<BufferArg>,
        microkernel: CubeRegionSwigluMicrokernel,
    },
    Nvfp4 {
        output: GatedNvfp4SinkOutput,
        microkernel: CubeRegionNvfp4SwigluMicrokernel,
    },
}

/// What [`GatedSwigluDestination`] launches from: the selected sink, the logical output extents,
/// what the product derived for its own output, and the cube's box dimensions.
pub struct GatedSwigluOperand {
    pub sink: GatedSwigluSinkOperand,
    pub half_rows: u32,
    pub half_cols: u32,
    pub product: Unbound,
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
            GatedSwigluSinkOperand::Half {
                half,
                amax,
                microkernel,
            } => GatedSwigluSinkArgArgs::Half(GatedHalfSinkArgLaunch::new(
                half,
                amax.into(),
                microkernel,
            )),
            GatedSwigluSinkOperand::Nvfp4 {
                output,
                microkernel,
            } => nvfp4_sink_arg(output, microkernel),
        };
        GatedSwigluArgLaunch::new(
            sink,
            operand.half_rows,
            operand.half_cols,
            geometry
                .shape()
                .iter()
                .map(|&e| u32::try_from(e).expect("gated product shape fits in u32"))
                .collect(),
            geometry
                .strides()
                .iter()
                .map(|&s| u32::try_from(s).expect("gated product stride fits in u32"))
                .collect(),
            u32::try_from(elements).expect("gated product element count fits in u32"),
            vector_value_count,
            geometry.rank(),
            spec,
            operand.box_rows,
            operand.box_cols,
        )
    }
}

/// Builds a [`GatedSwigluSinkArgArgs::Nvfp4`] from the sink output of a validated
/// [`GatedNvfp4Output`].
fn nvfp4_sink_arg(
    output: GatedNvfp4SinkOutput,
    microkernel: CubeRegionNvfp4SwigluMicrokernel,
) -> GatedSwigluSinkArgArgs {
    let GatedNvfp4SinkOutput {
        output: nvfp4,
        bound,
    } = output;
    // SAFETY: `GatedProductCall::nvfp4_tensors` ran `validate_handles()`, verifying alignment and
    // usable byte capacity for `nvfp4.bound`, `out_words`, `out_scales`, and `out_global_scale`,
    // the bound's for one element of what `nvfp4.bound_elem` names. `bound` is that element, as
    // `GatedNvfp4SinkOutput` guarantees, so the one element bound here lies within those bytes.
    let bound = match bound {
        BoundElement::F32 => {
            BoundScalarArgs::F32(unsafe { BufferArg::from_raw_parts(nvfp4.bound, 1) })
        }
        BoundElement::F16 => {
            BoundScalarArgs::F16(unsafe { BufferArg::from_raw_parts(nvfp4.bound, 1) })
        }
        BoundElement::Bf16 => {
            BoundScalarArgs::Bf16(unsafe { BufferArg::from_raw_parts(nvfp4.bound, 1) })
        }
    };
    GatedSwigluSinkArgArgs::Nvfp4(GatedNvfp4SinkArgLaunch::new(
        unsafe { BufferArg::from_raw_parts(nvfp4.out_words, nvfp4.out_words_len) },
        unsafe { BufferArg::from_raw_parts(nvfp4.out_scales, nvfp4.out_scales_len) },
        unsafe { BufferArg::from_raw_parts(nvfp4.out_global_scale, 1) },
        bound,
        nvfp4.layout.into_launch_args(),
        microkernel,
    ))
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
    use crate::kernels::Nvfp4LayoutSpec;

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
    fn bound_element_reads_the_floats_a_bound_holds() {
        for (element, bound) in [
            (ElemType::Float(FloatKind::F32), BoundElement::F32),
            (ElemType::Float(FloatKind::F16), BoundElement::F16),
            (ElemType::Float(FloatKind::BF16), BoundElement::Bf16),
        ] {
            assert_eq!(BoundElement::try_from(element), Ok(bound));
            assert_eq!(ElemType::from(bound), element);
        }
    }

    #[test]
    fn bound_element_declines_any_other_element_as_misstated() {
        for element in [
            ElemType::Float(FloatKind::F64),
            ElemType::Float(FloatKind::E4M3),
            ElemType::UInt(cubecl::ir::UIntKind::U32),
        ] {
            assert_eq!(
                BoundElement::try_from(element),
                Err(GATED_NVFP4_BUFFER_MISSTATED),
                "{element:?}"
            );
        }
    }

    /// An NVFP4 output whose buffers hold its layout, its bound stated in `bound_elem`.
    fn nvfp4_output(bound_elem: ElemType) -> GatedNvfp4Output {
        let client = cubecl::test_device().client();
        let layout = Nvfp4LayoutSpec::dense_rows(8, 128);
        GatedNvfp4Output {
            out_words: client.empty(layout.min_words().unwrap() * 4),
            out_words_len: layout.min_words().unwrap(),
            out_scales: client.empty(layout.min_scale_words().unwrap() * 4),
            out_scales_len: layout.min_scale_words().unwrap(),
            out_global_scale: client.empty(4),
            bound: client.empty(4),
            bound_elem,
            layout,
        }
    }

    /// The sink output pairs an output with the float its bound is stated in, and the sink's
    /// launch argument binds the bound at that float.
    #[test]
    fn sink_output_binds_the_bound_at_the_float_it_is_stated_in() {
        for element in [
            ElemType::Float(FloatKind::F32),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::BF16),
        ] {
            let output = nvfp4_output(element);
            assert_eq!(output.validate_handles(), Ok(()), "{element:?}");
            let paired = GatedNvfp4SinkOutput::try_from(output).expect("a bound stated in a float");
            assert_eq!(Ok(paired.bound), BoundElement::try_from(element));
            let microkernel = CubeRegionNvfp4SwigluMicrokernel::new(element);
            let GatedSwigluSinkArgArgs::Nvfp4(arg) = nvfp4_sink_arg(paired, microkernel) else {
                panic!("an NVFP4 sink output builds the NVFP4 sink's argument");
            };
            let bound_at = match &arg.bound {
                BoundScalarArgs::F32(_) => ElemType::Float(FloatKind::F32),
                BoundScalarArgs::F16(_) => ElemType::Float(FloatKind::F16),
                BoundScalarArgs::Bf16(_) => ElemType::Float(FloatKind::BF16),
            };
            assert_eq!(bound_at, element);
        }
    }

    /// The sink output declines a bound stated in any other element as misstated.
    #[test]
    fn sink_output_declines_a_bound_in_any_other_element_as_misstated() {
        let output = nvfp4_output(ElemType::UInt(cubecl::ir::UIntKind::U32));
        assert_eq!(
            GatedNvfp4SinkOutput::try_from(output).err(),
            Some(GATED_NVFP4_BUFFER_MISSTATED)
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
}
