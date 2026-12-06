//! The destination of a product whose columns lie in pairs of runs: each cube's box, drained
//! whole into shared memory, gated into a half-width output ([`SwigluPairsSink`]).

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
use cubecl::tile::{Dimension, Partitioning, Region, Tile, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube, prelude::*, unexpanded};
use cubek_microkernel::swiglu::cube::{CubeBoxedSwigluMicrokernel, cube_boxed_swiglu_microkernel};

/// A product's destination that gates each box its cubes hand over whole into a half-width
/// output: the box's columns lie in pairs of runs, and each pair's `silu(gate) ⊙ up` lands in the
/// half at the box's place, folded along its columns.
///
/// It serves the product a tile over the product's own space that no store writes, where the
/// product opens its sums and sizes its box, and the half output as a tile over the product's
/// partitioning folded along its columns, which every box is written into.
pub struct SwigluPairsSink;

/// [`SwigluPairsSink`]'s launch argument: the half output and the folded partitioning it is bound
/// under, and the product's dense geometry and spec, which the tile no store writes is stated in.
#[derive(CubeType, CubeLaunch)]
pub struct SwigluPairsArg {
    half: TileTensor<'static>,
    folded: Partitioning,
    shape: Sequence<u32>,
    strides: Sequence<u32>,
    elements: u32,
    #[cube(comptime)]
    rank: usize,
    #[cube(comptime)]
    spec: TileSpec,
    #[cube(comptime)]
    columns: Dimension,
    #[cube(comptime)]
    microkernel: CubeBoxedSwigluMicrokernel,
}

/// What [`SwigluPairsSink`] serves a kernel: the product's tile no store writes, and the half
/// output over the folded partitioning. `E` is the product's output element, the one its box is
/// drained in, which the half need not hold.
#[derive(CubeType)]
pub struct ServedSwigluPairs<E: Numeric> {
    product: Tile,
    half: Tile,
    #[cube(comptime)]
    columns: Dimension,
    #[cube(comptime)]
    microkernel: CubeBoxedSwigluMicrokernel,
    #[cube(comptime)]
    _box: PhantomData<E>,
}

/// [`ServedSwigluPairs`] opened for a cube: where its box, of `E`, is gated into.
#[derive(CubeType)]
pub struct OpenedSwigluPairs<E: Numeric> {
    half: Tile,
    #[cube(comptime)]
    columns: Dimension,
    #[cube(comptime)]
    microkernel: CubeBoxedSwigluMicrokernel,
    #[cube(comptime)]
    _box: PhantomData<E>,
}

#[cube]
impl Destination for SwigluPairsSink {
    type Arg<E: Numeric> = SwigluPairsArg;
    type Served<E: Numeric> = ServedSwigluPairs<E>;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> ServedSwigluPairs<E> {
        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for dimension in 0..comptime!(arg.rank) {
            geometry.push(*arg.shape.index(dimension), *arg.strides.index(dimension));
        }
        let unwritten = unwritten_sink::<E, V>(arg.elements as usize);
        let width = V::value();
        let product = GlobalOperand::sink::<E>(
            unwritten,
            geometry,
            width,
            comptime!(partitioning.space().clone()),
            comptime!(arg.spec.clone()),
            Write::Replace,
        )
        .tile::<E>(comptime!(partitioning.levels().to_vec()));
        ServedSwigluPairs::<E> {
            product,
            half: arg.half.tile_mut(&arg.folded),
            columns: comptime!(arg.columns),
            microkernel: comptime!(arg.microkernel),
            _box: PhantomData,
        }
    }
}

#[cube]
impl<E: Numeric> ServedDestination for ServedSwigluPairs<E> {
    type Opened = OpenedSwigluPairs<E>;

    fn tile(&self) -> Tile {
        self.product.clone()
    }

    fn open(&self, _owner: &Region, _sum: &Tile) -> OpenedSwigluPairs<E> {
        OpenedSwigluPairs::<E> {
            half: self.half.clone(),
            columns: comptime!(self.columns),
            microkernel: comptime!(self.microkernel),
            _box: PhantomData,
        }
    }

    fn finish(&self) {}
}

#[cube]
impl<E: Numeric> OpenedDestination for OpenedSwigluPairs<E> {
    /// `sum`, the box its cube drained whole into shared memory, gated into the half at the box's
    /// place folded along its columns. The cube meets before reading it
    /// ([`cube_boxed_swiglu_microkernel`]).
    fn consume(&mut self, at: &Region, sum: &Tile) {
        let window = self
            .half
            .at(&at.folded_along(comptime!(self.columns), 2usize));
        cube_boxed_swiglu_microkernel::<E>(sum, &window, comptime!(self.microkernel));
    }

    /// The cube meets again, so nothing writes the box before every unit has read it.
    fn close(&mut self) {
        sync_cube();
    }
}

/// What [`SwigluPairsSink`] launches from: the half output bound under the product's launcher
/// folded along its columns, that partitioning, what the product derived for its own output, and
/// the cube's gating.
pub struct SwigluPairsOperand {
    pub half: TileTensorLaunch,
    pub folded: <Partitioning as LaunchArg>::RuntimeArg,
    pub product: Unbound,
    /// The product's dense output's element count.
    pub elements: usize,
    pub columns: Dimension,
    pub microkernel: CubeBoxedSwigluMicrokernel,
}

impl DestinationLaunch for SwigluPairsSink {
    type Operand = SwigluPairsOperand;

    fn arg<E: Numeric>(operand: SwigluPairsOperand) -> SwigluPairsArgLaunch {
        let Unbound { spec, geometry, .. } = operand.product;
        SwigluPairsArgLaunch::new(
            operand.half,
            operand.folded,
            geometry.shape().iter().map(|&e| e as u32).collect(),
            geometry.strides().iter().map(|&s| s as u32).collect(),
            operand.elements as u32,
            geometry.rank(),
            spec,
            operand.columns,
            operand.microkernel,
        )
    }
}

/// The write-only erased tensor behind the product's tile, `elements` long in lines of `N`, which
/// nothing writes: the box reaches the half through [`OpenedSwigluPairs`] alone.
#[allow(clippy::extra_unused_type_parameters)]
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

/// The backing no store writes. A write through it is a store the sink does not make, so the
/// kernel that would make it fails as it expands.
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
            "SwigluPairsSink: the product stored into its tile, which a sink handed whole boxes \
             never writes"
        );
    }
}

impl<E: Numeric, N: Size> WritesLines<E> for Unwritten<E, N> {}
