//! The destination of a gated product: each cube's Region of the product, drained whole into
//! shared memory, gated into the half ([`GatedSwigluDestination`]).

use core::marker::PhantomData;
use cubecl::ir::{ExpandValue, VectorSize};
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
use cubecl::{self as cubecl, cube, prelude::*, unexpanded};
use cubek_microkernel::swiglu::cube::{CubeRegionSwigluMicrokernel, SwigluBoxBounds};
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

/// A product's destination that gates each Region its cubes hand over whole into the half:
/// `silu` of the gate's role times the up's, at the Region's place in the half.
///
/// It serves the product a tile over the product's own space, its rows, its roles and a role's
/// columns, which no store writes, where the product opens its sums and sizes its box; and the
/// half as a tile over the product's partitioning, which omits the roles.
pub struct GatedSwigluDestination;

/// [`GatedSwigluDestination`]'s launch argument: the half, an optional 1-word `Atomic<u32>`
/// holding the running `f32` bit-pattern of the largest magnitude written to the half, the half's
/// runtime extents, and the product's dense geometry and spec, which the tile no store writes is
/// stated in.
#[derive(CubeType, CubeLaunch)]
pub struct GatedSwigluArg {
    /// The half the cubes gate their Regions into.
    pub half: TileTensor<'static>,
    /// Optional 1-word `Atomic<u32>` buffer raised to the largest magnitude written to `half`.
    pub amax: ComptimeOption<&'static [Atomic<u32>]>,
    /// Runtime rows of `half`.
    pub half_rows: u32,
    /// Runtime columns of `half`.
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
    /// The cube's gating.
    #[cube(comptime)]
    pub microkernel: CubeRegionSwigluMicrokernel,
    /// Rows of `half` one cube's box covers.
    #[cube(comptime)]
    pub box_rows: usize,
    /// Columns of `half` one cube's box covers.
    #[cube(comptime)]
    pub box_cols: usize,
}

/// What [`GatedSwigluDestination`] serves a kernel: the product's tile no store writes, the half,
/// optional `amax` reduction word, and the gating. `E` is the product's element, the one its box
/// is drained in.
#[derive(CubeType)]
pub struct GatedSwigluServedDestination<E: Numeric> {
    product: Tile,
    half: Tile,
    amax: ComptimeOption<&'static [Atomic<u32>]>,
    half_rows: u32,
    half_cols: u32,
    #[cube(comptime)]
    microkernel: CubeRegionSwigluMicrokernel,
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
    half: Tile,
    amax: ComptimeOption<&'static [Atomic<u32>]>,
    half_rows: u32,
    half_cols: u32,
    #[cube(comptime)]
    microkernel: CubeRegionSwigluMicrokernel,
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
        GatedSwigluServedDestination::<E> {
            product,
            half: arg.half.tile_mut(partitioning),
            amax: arg.amax.clone(),
            half_rows: arg.half_rows,
            half_cols: arg.half_cols,
            microkernel: comptime!(arg.microkernel),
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
            half: self.half.clone(),
            amax: self.amax.clone(),
            half_rows: self.half_rows,
            half_cols: self.half_cols,
            microkernel: comptime!(self.microkernel),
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

    fn gate_with_amax(
        &self,
        at: &Region,
        gate: &Tile,
        up: &Tile,
        out: &Tile,
        amax: &[Atomic<u32>],
    ) {
        let microkernel = comptime!(self.microkernel);
        microkernel
            .runtime()
            .swiglu_with_amax(gate, up, out, amax, self.box_bounds(at));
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
    /// gated into the half at the box's place. The cube meets first, so every plane's drain is
    /// visible to every unit that reads it.
    #[allow(
        clippy::clone_on_copy,
        reason = "cube macro expands ComptimeOption clone"
    )]
    fn consume(&mut self, at: &Region, sum: &Tile) {
        sync_cube();
        let microkernel = comptime!(self.microkernel);
        let gate = sum.restricted(S, 0usize);
        let up = sum.restricted(S, 1usize);
        let out = self.half.at(at);
        #[comptime]
        match self.amax.clone() {
            ComptimeOption::Some(amax) => self.gate_with_amax(at, &gate, &up, &out, amax),
            ComptimeOption::None => microkernel.runtime().swiglu(&gate, &up, &out),
        }
    }

    /// The cube meets again, so nothing writes the box before every unit has read it.
    fn close(&mut self) {
        sync_cube();
    }
}

/// What [`GatedSwigluDestination`] launches from: the half bound under the product's launcher,
/// optional `amax` buffer, the half's runtime extents, what the product derived for its own
/// output, and the cube's gating.
pub struct GatedSwigluOperand {
    pub half: TileTensorLaunch,
    pub amax: Option<BufferArg>,
    pub half_rows: u32,
    pub half_cols: u32,
    pub product: Unbound,
    pub microkernel: CubeRegionSwigluMicrokernel,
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
        GatedSwigluArgLaunch::new(
            operand.half,
            operand.amax.into(),
            operand.half_rows,
            operand.half_cols,
            geometry.shape().iter().map(|&e| e as u32).collect(),
            geometry.strides().iter().map(|&s| s as u32).collect(),
            elements as u32,
            vector_value_count,
            geometry.rank(),
            spec,
            operand.microkernel,
            operand.box_rows,
            operand.box_cols,
        )
    }
}

/// The write-only erased tensor behind the product's tile, `elements` long in lines of `N`, which
/// nothing writes: the box reaches the half through [`GatedSwigluOpenedDestination`] alone.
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
}
