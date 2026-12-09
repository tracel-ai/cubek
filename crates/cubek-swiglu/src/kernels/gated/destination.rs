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
use cubecl::tile::{Partitioning, Region, Tile, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube, prelude::*, unexpanded};
use cubek_microkernel::swiglu::cube::CubeRegionSwigluMicrokernel;
use cubek_std::matmul_dimensions::S;

/// A product's destination that gates each Region its cubes hand over whole into the half:
/// `silu` of the gate's role times the up's, at the Region's place in the half.
///
/// It serves the product a tile over the product's own space, its rows, its roles and a role's
/// columns, which no store writes, where the product opens its sums and sizes its box; and the
/// half as a tile over the product's partitioning, which omits the roles.
pub struct GatedSwigluDestination;

/// [`GatedSwigluDestination`]'s launch argument: the half, and the product's dense geometry and
/// spec, which the tile no store writes is stated in.
#[derive(CubeType, CubeLaunch)]
pub struct GatedSwigluArg {
    /// The half the cubes gate their Regions into.
    pub half: TileTensor<'static>,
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
    /// Vector width used to read `gate` and `up` from the shared-memory box.
    #[cube(comptime)]
    pub read_width: usize,
    /// The cube's gating.
    #[cube(comptime)]
    pub microkernel: CubeRegionSwigluMicrokernel,
}

/// What [`GatedSwigluDestination`] serves a kernel: the product's tile no store writes, the half
/// and the gating. `E` is the product's element, the one its box is drained in.
#[derive(CubeType)]
pub struct GatedSwigluServedDestination<E: Numeric> {
    product: Tile,
    half: Tile,
    #[cube(comptime)]
    read_width: usize,
    #[cube(comptime)]
    microkernel: CubeRegionSwigluMicrokernel,
    #[cube(comptime)]
    _box: PhantomData<E>,
}

/// [`GatedSwigluServedDestination`] opened for a cube: where its box, of `E`, is gated into.
#[derive(CubeType)]
pub struct GatedSwigluOpenedDestination<E: Numeric> {
    half: Tile,
    #[cube(comptime)]
    read_width: usize,
    #[cube(comptime)]
    microkernel: CubeRegionSwigluMicrokernel,
    #[cube(comptime)]
    _box: PhantomData<E>,
}

#[cube]
impl Destination for GatedSwigluDestination {
    type Arg<E: Numeric> = GatedSwigluArg;
    type Served<E: Numeric> = GatedSwigluServedDestination<E>;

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
        GatedSwigluServedDestination::<E> {
            product,
            half: arg.half.tile_mut(partitioning),
            read_width: comptime!(arg.read_width),
            microkernel: comptime!(arg.microkernel),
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

    fn open(&self, _owner: &Region, _sum: &Tile) -> GatedSwigluOpenedDestination<E> {
        GatedSwigluOpenedDestination::<E> {
            half: self.half.clone(),
            read_width: comptime!(self.read_width),
            microkernel: comptime!(self.microkernel),
            _box: PhantomData,
        }
    }

    /// Nothing: each cube met after its last box ([`OpenedDestination::close`]).
    fn finish(&self) {}
}

#[cube]
impl<E: Numeric> OpenedDestination for GatedSwigluOpenedDestination<E> {
    /// `sum`, the box its cube drained whole into shared memory, its gate's role and its up's
    /// gated into the half at the box's place. The cube meets first, so every plane's drain is
    /// visible to every unit that reads it.
    fn consume(&mut self, at: &Region, sum: &Tile) {
        sync_cube();
        let microkernel = comptime!(self.microkernel);
        let read_width = comptime!(self.read_width);
        let cols = comptime!(sum.space().extent_at(sum.space().rank() - 1));
        let wide = if comptime!(read_width > 1 && cols.is_multiple_of(read_width)) {
            sum.revectored(read_width)
        } else {
            sum.clone()
        };
        microkernel.runtime().swiglu(
            &wide.restricted(S, 0usize),
            &wide.restricted(S, 1usize),
            &self.half.at(at),
        );
    }

    /// The cube meets again, so nothing writes the box before every unit has read it.
    fn close(&mut self) {
        sync_cube();
    }
}

/// What [`GatedSwigluDestination`] launches from: the half bound under the product's launcher,
/// what the product derived for its own output, and the cube's gating.
pub struct GatedSwigluOperand {
    pub half: TileTensorLaunch,
    pub product: Unbound,
    pub read_width: usize,
    pub microkernel: CubeRegionSwigluMicrokernel,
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
            geometry.shape().iter().map(|&e| e as u32).collect(),
            geometry.strides().iter().map(|&s| s as u32).collect(),
            elements as u32,
            vector_value_count,
            geometry.rank(),
            spec,
            operand.read_width,
            operand.microkernel,
        )
    }
}

/// The write-only erased tensor behind the product's tile, `elements` long in lines of `N`, which
/// nothing writes: the box reaches the half through [`GatedSwigluOpenedDestination`] alone.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the line width is read by the expansion, which builds the backing; this body never runs"
)]
pub(super) fn unwritten_sink<E: Numeric, N: Size>(_elements: usize) -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

/// The expansion of [`unwritten_sink`], written by hand: an erased tensor's backing is built only
/// at expansion, which a `#[cube]` body cannot reach.
pub(super) mod unwritten_sink {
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
