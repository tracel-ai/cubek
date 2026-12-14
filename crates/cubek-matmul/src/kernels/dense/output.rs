use crate::kernels::MatmulRoutineProblem;
use crate::kernels::MatmulTensors;
use crate::kernels::tensor::{PlainTensor, StoredTensor};
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Unbound;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Geometry, TileTensorLaunch};
use cubek_microkernel::matmul::MatmulDestination;
use cubek_std::layout::ColumnRoles;

/// An output buffer, in the operands' element: the tensor the launch hands back where it
/// allocated it, and the view of it the launch binds, its rows merged where the launch reads every
/// row whole.
#[derive(Debug, Clone)]
pub struct MatmulOutputBuffer {
    pub(super) tensor: Option<TensorHandle>,
    pub(super) bound: PlainTensor,
}

impl MatmulOutputBuffer {
    /// Element type of the output buffer.
    pub fn elem(&self) -> ElemType {
        self.bound.elem()
    }

    /// The bound output [`PlainTensor`].
    pub fn plain(&self) -> &PlainTensor {
        &self.bound
    }
}

/// Where a product lands, as the problem it states reads it: a buffer, a sink, or a destination
/// taking whole Regions ([`MatmulRegionOutput`]). A routine's dispatch writes only into an output
/// ([`MatmulOutput`]).
pub trait MatmulLanding {
    /// Where the product lands, as the problem states it.
    const DESTINATION: MatmulDestination;

    /// The product of `lhs` and `rhs` landing here.
    fn problem(&self, lhs: &PlainTensor, rhs: &PlainTensor) -> MatmulRoutineProblem;

    /// The element the product of `lhs` and `rhs` is written in.
    fn element(&self, lhs: &StoredTensor, rhs: &StoredTensor) -> ElemType;

    /// The roles the weight's columns hold, as the product landing here reads them.
    fn roles(&self) -> ColumnRoles;

    /// Bytes the output view starts past its buffer's own start, or `0` for a sink.
    fn start_bytes(&self) -> u64;

    /// Output element alignment for buffers, or `dense_fallback` for a sink.
    fn out_alignment(&self, dense_fallback: ElemAlignment) -> ElemAlignment;
}

/// Where a routine's dispatch writes a product, as a launch that stores its boxes through the TMA
/// engine asks of it: the tensor a buffer the launch allocates is bound as, which a descriptor
/// addresses, and nothing for a sink a caller binds, which has no address.
pub trait MatmulOutput: MatmulLanding {
    /// The tensor the launch binds the product into, where it has one.
    fn addressed(&self) -> Option<&PlainTensor>;
}

impl MatmulOutput for MatmulOutputBuffer {
    fn addressed(&self) -> Option<&PlainTensor> {
        Some(&self.bound)
    }
}

impl MatmulLanding for MatmulOutputBuffer {
    const DESTINATION: MatmulDestination = MatmulDestination::Buffer;

    fn problem(&self, lhs: &PlainTensor, rhs: &PlainTensor) -> MatmulRoutineProblem {
        MatmulRoutineProblem::new(lhs, rhs, &self.bound)
    }

    fn element(&self, _lhs: &StoredTensor, _rhs: &StoredTensor) -> ElemType {
        self.bound.elem()
    }

    fn roles(&self) -> ColumnRoles {
        ColumnRoles::Single
    }

    fn start_bytes(&self) -> u64 {
        self.bound.start_bytes()
    }

    fn out_alignment(&self, _dense_fallback: ElemAlignment) -> ElemAlignment {
        self.bound.elem_alignment()
    }
}

/// Where a product lands when a caller binds its own sink destination: the output geometry, and
/// an optional explicit output element overriding the default inferred from the inputs (so two
/// packed inputs can write directly into `bf16` or `f16` rather than defaulting to `f32`).
#[derive(Debug, Clone)]
pub struct MatmulSinkOutput {
    pub(super) geometry: Geometry,
    pub(super) elem: Option<ElemType>,
}

impl MatmulSinkOutput {
    /// A sink over `geometry` whose output element is inferred from the inputs.
    pub fn new(geometry: Geometry) -> Self {
        Self {
            geometry,
            elem: None,
        }
    }

    /// A sink over `geometry` whose output is written in `elem`.
    pub fn written_in(geometry: Geometry, elem: ElemType) -> Self {
        Self {
            geometry,
            elem: Some(elem),
        }
    }

    /// The output geometry.
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// The output shape.
    pub fn shape(&self) -> &[usize] {
        self.geometry.shape()
    }

    /// The explicit output element, or `None` when inferred from the inputs.
    pub fn elem(&self) -> Option<ElemType> {
        self.elem
    }
}

impl MatmulOutput for MatmulSinkOutput {
    fn addressed(&self) -> Option<&PlainTensor> {
        None
    }
}

impl MatmulLanding for MatmulSinkOutput {
    const DESTINATION: MatmulDestination = MatmulDestination::Sink;

    fn problem(&self, lhs: &PlainTensor, rhs: &PlainTensor) -> MatmulRoutineProblem {
        match self.elem {
            Some(elem) => MatmulRoutineProblem::sink_written_in(lhs, rhs, &self.geometry, elem),
            None => MatmulRoutineProblem::sink(lhs, rhs, &self.geometry),
        }
    }

    fn element(&self, lhs: &StoredTensor, rhs: &StoredTensor) -> ElemType {
        self.elem
            .unwrap_or_else(|| MatmulTensors::packed_output(lhs, rhs))
    }

    fn roles(&self) -> ColumnRoles {
        ColumnRoles::Single
    }

    fn start_bytes(&self) -> u64 {
        0
    }

    fn out_alignment(&self, dense_fallback: ElemAlignment) -> ElemAlignment {
        dense_fallback
    }
}

/// The output of a product whose cubes hand each Region of it, drained whole into shared memory,
/// to a destination: the product over its rows, the roles of the weight's columns and one role's
/// columns, held by no buffer, and the half the destination writes, one role's columns wide. It is
/// no [`MatmulOutput`], so no routine's dispatch takes it: only a launch taking whole Regions does
/// ([`CubeStagedRegionMatmulRoutine::dispatch`](crate::kernels::CubeStagedRegionMatmulRoutine::dispatch)).
#[derive(Debug, Clone)]
pub struct MatmulRegionOutput {
    /// What the destination writes: the product's rows by one role's columns, when bound as a
    /// float tile tensor. `None` when the destination writes directly to its own packed buffers.
    pub half: Option<PlainTensor>,
    /// Shape `[rows, columns_per_role]` of the destination's logical output.
    pub shape: [usize; 2],
    /// Element in which each cube drains its Region into shared memory.
    pub elem: ElemType,
    /// The roles the weight's columns hold.
    pub roles: ColumnRoles,
}

impl MatmulLanding for MatmulRegionOutput {
    /// A cube drains its box as it does into a buffer, whole, and the destination takes it from
    /// there: no line of it is handed out alone.
    const DESTINATION: MatmulDestination = MatmulDestination::Buffer;

    fn problem(&self, lhs: &PlainTensor, rhs: &PlainTensor) -> MatmulRoutineProblem {
        match &self.half {
            Some(half) => MatmulRoutineProblem::new(lhs, rhs, half),
            None => MatmulRoutineProblem::region_unbound(lhs, rhs, self.shape, self.elem),
        }
        .in_roles(self.roles)
    }

    fn element(&self, _lhs: &StoredTensor, _rhs: &StoredTensor) -> ElemType {
        self.elem
    }

    fn roles(&self) -> ColumnRoles {
        self.roles
    }

    fn start_bytes(&self) -> u64 {
        self.half.as_ref().map_or(0, PlainTensor::start_bytes)
    }

    fn out_alignment(&self, dense_fallback: ElemAlignment) -> ElemAlignment {
        self.half
            .as_ref()
            .map_or(dense_fallback, PlainTensor::elem_alignment)
    }
}

/// What a destination of whole Regions is built from, bound under the product's launcher: the
/// product's spec and layout, which no store writes, and the half the destination writes (when
/// bound as a float tile tensor).
pub struct MatmulRegionBinding {
    /// The product over its rows, its roles and one role's columns, one cell a line.
    pub product: Unbound,
    /// The half, at the launch's output width, or `None` when unbound.
    pub half: Option<TileTensorLaunch>,
}
