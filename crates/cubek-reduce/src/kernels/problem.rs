//! The mathematical and layout description of a reduction problem.

use crate::kernels::{ReduceKey, UNBOUND_LINES_NARROWER};
use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{BoundaryPolicy, Decline};
use cubecl::tile::layout::{ElemAlignment, VectorTile};
use cubecl::tile::{Dimension, Geometry, Monoid, Space};
use cubecl::tune::Work;
use cubek_compose::problem::MapOp;
use cubek_compose::{
    Composable, CompositionRecorder, ReduceMicrokernel, WorkspaceBudget, WorkspacePolicy,
};
use cubek_microkernel::reduce::{
    BATCH, REDUCED, ReduceOperation, ReduceWorkItem, ReduceWrites, SLOTS,
};
use cubek_std::algebra::Algebra;
use cubek_std::operand::{OperandBindingSpec, TensorId};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;
use cubek_std::tune_key::LineAlignment;

/// Extra batch dimension used when describing a multi-axis across-the-axis reduction so the
/// innermost contiguous batch extent stays explicit for line vectorization.
const OUTER_BATCH: Dimension = Dimension(4);

/// Why a problem writing indices beside an operation that keeps none declines.
const INDICES_UNKEPT: Decline = Decline::Unserved {
    why: "the operation keeps no indices to write beside its values",
};

/// The elements of a reduction: what the input is stored in, what it accumulates in, and what the
/// output is written in (an index's, where it writes indices).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ReduceElements {
    pub input: ElemType,
    pub accumulator: ElemType,
    pub out: ElemType,
}

impl ReduceElements {
    /// The elements a reduction of `input` by `operation` runs in. It writes `out` where it writes
    /// no value of the input (an index, or the flag of `Any` and `All`), and the input's element
    /// otherwise. A sum, a product or a mean accumulates in widened elements (`f32`, `i32` or `u32`
    /// for a narrower float or integer), every other operation in the input's own: an extremum
    /// gains nothing from a wider carrier, and an index or a flag is carried apart from the values.
    ///
    /// # Assumptions
    ///
    /// - `out` is `Some` when `operation` writes an index or a flag (`ArgMax`, `ArgMin`,
    ///   `ArgTopK`, `Any`, or `All`).
    /// - `input` is a numeric element (float, signed or unsigned integer, or index) when
    ///   `operation` is `Sum`, `Prod`, or `Mean`.
    ///
    /// # Panics
    ///
    /// Where an Assumption is broken.
    pub fn for_operation(
        operation: ReduceOperation,
        input: ElemType,
        out: Option<ElemType>,
    ) -> Self {
        let (accumulator, out) = match operation {
            ReduceOperation::Sum | ReduceOperation::Prod | ReduceOperation::Mean => {
                (widened(input), input)
            }
            ReduceOperation::ArgMax
            | ReduceOperation::ArgMin
            | ReduceOperation::ArgTopK { .. }
            | ReduceOperation::Any
            | ReduceOperation::All => (
                input,
                out.expect(
                    "ArgMax, ArgMin, ArgTopK, Any and All write an element the caller names",
                ),
            ),
            _ => (input, input),
        };
        Self {
            input,
            accumulator,
            out,
        }
    }
}

/// Whether a reduction writes one output tensor or both values and indices in a single launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOutputMode {
    /// One output tensor: values, indices, or flags as determined by the operation.
    Single,
    /// Two output tensors written in one launch: values and their indices beside them.
    WithIndices,
}

/// Per-operand buffer layout metadata relevant to kernel planning: stride/extent alignment, byte
/// offset from the underlying buffer start, and whether the storage uses hardware tiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceOperandLayout {
    pub elem_alignment: ElemAlignment,
    /// Bytes this view starts past its underlying buffer's start.
    pub start_bytes: u64,
    /// Whether the underlying storage is tiled rather than plain strided rows.
    pub is_tiled: bool,
}

impl ReduceOperandLayout {
    pub fn from_binding(binding: &TensorBinding) -> Self {
        Self {
            elem_alignment: ElemAlignment::new(&binding.shape, &binding.strides),
            start_bytes: binding.handle.offset_start.unwrap_or(0),
            is_tiled: binding.tiling.is_tiled(),
        }
    }

    pub fn from_geometry(geometry: &Geometry) -> Self {
        Self {
            elem_alignment: ElemAlignment::new(geometry.shape(), geometry.strides()),
            start_bytes: 0,
            is_tiled: false,
        }
    }

    pub fn dense_rows_of_value_count(row_value_count: usize) -> Self {
        Self {
            elem_alignment: ElemAlignment::dense_rows(row_value_count),
            start_bytes: 0,
            is_tiled: false,
        }
    }

    pub fn stored_piece_at_lane_count(lane_count: usize) -> Self {
        Self {
            elem_alignment: ElemAlignment::stored_piece(lane_count),
            start_bytes: 0,
            is_tiled: false,
        }
    }

    /// Widest power-of-two vector width admitted by both the operand's stride/extent alignment
    /// and its start offset for elements of `elem`.
    pub fn line_alignment(self, elem: ElemType) -> LineAlignment {
        LineAlignment::of(
            self.elem_alignment,
            ElemAlignment::at_start(self.start_bytes, elem.size()),
        )
    }
}

/// What a sum of `input`'s elements accumulates in: `f32` for a float narrower than 64 bits,
/// `i32` or `u32` for a narrower integer, the element itself otherwise.
///
/// # Panics
///
/// Where `input` is a boolean or a complex number, which no reduction sums.
fn widened(input: ElemType) -> ElemType {
    match input {
        ElemType::Float(FloatKind::F64)
        | ElemType::Int(IntKind::I64)
        | ElemType::UInt(UIntKind::U64)
        | ElemType::Index => input,
        ElemType::Float(_) => ElemType::Float(FloatKind::F32),
        ElemType::Int(_) => ElemType::Int(IntKind::I32),
        ElemType::UInt(_) => ElemType::UInt(UIntKind::U32),
        ElemType::Bool | ElemType::Complex(_) => panic!("{input:?} is not reduced"),
    }
}

/// `out = operation(input)` along axis `axis` of an input of `shape`, as the host describes it:
/// the output has the input's shape, with `axis` one wide (`k` wide for a top-k).
///
/// Its space has the same dimensions whatever the rank: `BATCH`, every axis but `axis` as one,
/// `REDUCED`, `axis` itself, and `SLOTS`, the cells a row writes, which the output holds in place
/// of `axis`. Each operand's layout maps its axes onto them.
///
/// # Assumptions
///
/// - `axis < shape.len()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReduceRoutineProblem {
    /// The input's extent along each axis, read by axis (Position Usage) and walked in their order
    /// (Arrival Usage).
    pub shape: Vec<usize>,
    pub axis: usize,
    pub operation: ReduceOperation,
    pub elements: ReduceElements,
    /// The innermost axis where a line runs along it: the buffers a line is read from and written
    /// to whole step one element along it. `None` where none does, and a line holds one value.
    pub contiguous: Option<usize>,
    /// Layout metadata of the input buffer.
    pub input_layout: ReduceOperandLayout,
    /// Layout metadata of the output buffer.
    pub out_layout: ReduceOperandLayout,
    /// The indices written beside the values, to a second output of their shape, where present.
    pub indices: Option<ReduceIndices>,
    /// Caller-supplied scratch buffer capacities, where provided.
    pub workspace_capacity: Option<ReduceWorkspaceCapacity>,
}

/// The indices a reduction writes beside its values: their element and buffer layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceIndices {
    pub element: ElemType,
    pub layout: ReduceOperandLayout,
}

/// Cell capacities of the caller-owned scratch buffers ([`ReduceWorkspace`](crate::kernels::ReduceWorkspace))
/// checked during kernel selection before launching a multi-cube split reduction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReduceWorkspaceCapacity {
    /// Cells available for partial values, in the accumulator's element.
    pub value_count: usize,
    /// Cells available for partial indices, in `u32`, where the carrier keeps indices.
    pub index_count: usize,
    /// Counters available for arrived parts per row box, in `u32`.
    pub arrival_count: usize,
    /// Byte offset past the backing buffer's start for `partials`.
    pub partials_start_bytes: u64,
    /// Byte offset past the backing buffer's start for `partial_indices`.
    pub partial_indices_start_bytes: u64,
    /// Byte offset past the backing buffer's start for `arrivals`.
    pub arrivals_start_bytes: u64,
}

impl ReduceWorkspaceCapacity {
    /// Unbounded capacity used when computing upper bounds or synthetic key problems.
    pub const UNBOUNDED: Self = Self {
        value_count: usize::MAX,
        index_count: usize::MAX,
        arrival_count: usize::MAX,
        partials_start_bytes: 0,
        partial_indices_start_bytes: 0,
        arrivals_start_bytes: 0,
    };

    /// Whether every buffer holds at least the cells `needs` asks of it, with 4-byte-aligned
    /// arrival counters.
    pub fn holds(&self, needs: &Self) -> bool {
        self.value_count >= needs.value_count
            && self.index_count >= needs.index_count
            && self.arrival_count >= needs.arrival_count
            && self
                .arrivals_start_bytes
                .is_multiple_of(size_of::<u32>() as u64)
    }

    /// Component-wise maximum of `self` and `other`.
    pub fn max(self, other: Self) -> Self {
        Self {
            value_count: self.value_count.max(other.value_count),
            index_count: self.index_count.max(other.index_count),
            arrival_count: self.arrival_count.max(other.arrival_count),
            partials_start_bytes: 0,
            partial_indices_start_bytes: 0,
            arrivals_start_bytes: 0,
        }
    }
}

impl ReduceRoutineProblem {
    /// The problem `out = operation(input)` along axis `axis` states, `out` having `input`'s shape
    /// with `axis` as wide as the operation writes per row.
    ///
    /// # Assumptions
    ///
    /// - `axis < input.shape().len()`.
    /// - `out.shape()` matches `input.shape()` with `axis` equal to `operation.written_per_row()`.
    ///
    /// # Panics
    ///
    /// Where an Assumption is broken.
    pub fn stated(
        input: &Geometry,
        out: &Geometry,
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
    ) -> Self {
        let shape = input.shape().to_vec();
        let expected = with_axis_extent(&shape, axis, operation.written_per_row());
        assert_eq!(
            out.shape(),
            expected.as_slice(),
            "a reduction along axis {axis} writes the input's shape with that axis {} wide",
            operation.written_per_row()
        );
        // A line runs along the innermost axis where the operands it is read from and written to
        // step one element along it, past row axes of extent one (which hold no step). A line
        // along the reduced axis is only read: its row goes out as a single cell.
        let inner = (0..shape.len())
            .rev()
            .find(|&d| d == axis || shape[d] > 1)
            .unwrap_or(axis);
        let written_whole = inner == axis || steps_one(out, inner);
        let contiguous = (steps_one(input, inner) && written_whole).then_some(inner);
        Self {
            input_layout: ReduceOperandLayout::from_geometry(input),
            out_layout: ReduceOperandLayout::from_geometry(out),
            shape,
            axis,
            operation,
            elements,
            contiguous,
            indices: None,
            workspace_capacity: None,
        }
    }

    /// The problem `out = operation(input)` along axis `axis` states, capturing each buffer's
    /// alignment, byte offset, and storage tiling.
    ///
    /// # Assumptions
    ///
    /// - Those of [`stated`](Self::stated).
    ///
    /// # Panics
    ///
    /// Where [`stated`](Self::stated) does.
    pub fn of_buffers(
        input: &TensorBinding,
        out: &TensorBinding,
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
    ) -> Self {
        let stated = Self::stated(
            &Geometry::from(input),
            &Geometry::from(out),
            axis,
            operation,
            elements,
        );
        Self {
            input_layout: ReduceOperandLayout::from_binding(input),
            out_layout: ReduceOperandLayout::from_binding(out),
            ..stated
        }
    }

    /// The problem `out = operation(input)` along axis `axis` states, the input bound by the caller
    /// and read at exactly `lane_count`.
    ///
    /// # Assumptions
    ///
    /// - Those of [`stated`](Self::stated).
    /// - `lane_count > 0`.
    ///
    /// # Panics
    ///
    /// Where [`stated`](Self::stated) does.
    pub fn of_unbound(
        input: &Geometry,
        lane_count: usize,
        out: &TensorBinding,
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
    ) -> Self {
        let stated = Self::stated(input, &Geometry::from(out), axis, operation, elements);
        Self {
            input_layout: ReduceOperandLayout::stored_piece_at_lane_count(lane_count),
            out_layout: ReduceOperandLayout::from_binding(out),
            ..stated
        }
    }

    /// This problem with its input layout replaced by `input`'s own geometry layout.
    pub fn with_input_layout(&self, input: &Geometry) -> Self {
        Self {
            input_layout: ReduceOperandLayout::from_geometry(input),
            ..self.clone()
        }
    }

    /// This problem with the indices of its values written beside them in `element` to `indices`:
    /// a line of rows runs along the innermost axis only where `indices` steps one element along
    /// it too.
    pub fn writing_indices(&self, element: ElemType, indices: &TensorBinding) -> Self {
        let indices_geometry = Geometry::from(indices);
        Self {
            contiguous: self
                .contiguous
                .filter(|&inner| inner == self.axis || steps_one(&indices_geometry, inner)),
            indices: Some(ReduceIndices {
                element,
                layout: ReduceOperandLayout::from_binding(indices),
            }),
            ..self.clone()
        }
    }

    /// Whether the output has zero elements, so nothing needs to be read or written.
    pub fn is_empty(&self) -> bool {
        self.row_count() == 0
    }

    /// Whether any operand buffer uses hardware storage tiling.
    pub fn has_tiled_operand(&self) -> bool {
        self.input_layout.is_tiled
            || self.out_layout.is_tiled
            || self.indices.is_some_and(|indices| indices.layout.is_tiled)
    }

    /// `binding`, an operand of the input's axes holding `along` in place of the reduced axis
    /// ([`REDUCED`] for the input, [`SLOTS`] for the output and its indices,
    /// [`PARTIALS`](crate::kernels::PARTIALS) for a hypercube's partials), with the dimension each
    /// of its axes carries.
    pub fn labelled(
        &self,
        mut binding: TensorBinding,
        along: Dimension,
    ) -> (TensorBinding, Vec<Dimension>) {
        let (axes, dimensions) = self.labelled_axes(&binding.shape, &binding.strides, along);
        binding.shape = axes.iter().map(|&(extent, _)| extent).collect();
        binding.strides = axes.iter().map(|&(_, stride)| stride).collect();
        (binding, dimensions)
    }

    /// [`labelled`](Self::labelled) for an operand stated by its `geometry` alone, which the
    /// caller binds.
    pub fn labelled_geometry(
        &self,
        geometry: &Geometry,
        along: Dimension,
    ) -> (Geometry, Vec<Dimension>) {
        let (axes, dimensions) = self.labelled_axes(geometry.shape(), geometry.strides(), along);
        (Geometry::new(&axes), dimensions)
    }

    /// The input's shape with the reduced axis `reduced_count` long.
    pub fn shape_with_reduced_count(&self, reduced_count: usize) -> Vec<usize> {
        with_axis_extent(&self.shape, self.axis, reduced_count)
    }

    /// How the input is checked where a tile reaches past its edge: a read there returns the
    /// identity of the operation's edge monoid ([`ReduceOperation::edge_monoid`]), which leaves
    /// the total unchanged.
    pub fn input_boundary(&self) -> BoundaryPolicy {
        BoundaryPolicy::Overhanging(Boundary::Identity(self.operation.edge_monoid()))
    }

    /// Values a row reduces.
    pub fn reduced_extent(&self) -> usize {
        self.shape[self.axis]
    }

    /// Number of independent rows reduced.
    pub fn row_count(&self) -> usize {
        self.shape.iter().product::<usize>() / self.reduced_extent().max(1)
    }

    /// The dimension the input's lines run along: [`BATCH`] where another axis than the reduced
    /// one is the contiguous one, each lane of a line its own row's; [`REDUCED`] otherwise, a
    /// value a line where no axis is.
    pub fn lines_along(&self) -> Dimension {
        match self.contiguous.is_some_and(|axis| axis != self.axis) {
            true => BATCH,
            false => REDUCED,
        }
    }

    /// How many values the axis a line runs along holds, which the line stays in: one where no axis
    /// is contiguous.
    pub fn line_stays_in(&self) -> usize {
        self.contiguous.map_or(1, |inner| self.shape[inner])
    }

    /// What one load of the input covers, its lines `lane_count` wide: a run along
    /// [`lines_along`](Self::lines_along), the load the input's tile carries on the device.
    pub fn input_load_at_lane_count(&self, lane_count: usize) -> VectorTile {
        VectorTile::run(self.lines_along(), lane_count)
    }

    /// What every microkernel of this problem is handed.
    pub fn work_item(&self) -> ReduceWorkItem {
        ReduceWorkItem {
            operation: self.operation,
            input: self.elements.input,
            accumulator: self.elements.accumulator,
            lines_along: self.lines_along(),
            writes: match self.indices {
                Some(_) => ReduceWrites::Both,
                None => self.operation.writes(),
            },
        }
    }

    /// Every dimension of the problem at its extent: what a routine partitions.
    pub fn space(&self) -> Space {
        Space::new(&self.extents())
    }

    /// The values of one row a line `lane_count` wide holds, as its microkernels count them
    /// ([`ReduceWorkItem::row_lanes_at_lane_count`]).
    pub fn row_value_count_at_lane_count(&self, lane_count: usize) -> usize {
        self.work_item().row_lanes_at_lane_count(lane_count)
    }

    /// The box an owner holds: one row, or `lane_count` rows side by side across the reduced axis,
    /// and the cells it writes. It leaves [`REDUCED`] to the space, so every owner spans its rows
    /// whole.
    pub fn owner_box_at_lane_count(&self, lane_count: usize) -> [(Dimension, usize); 2] {
        [
            (BATCH, self.box_row_count_at_lane_count(lane_count)),
            (SLOTS, self.operation.written_per_row()),
        ]
    }

    /// How many boxes of rows the owners, `lane_count` rows across the reduced axis, take.
    pub fn row_box_count_at_lane_count(&self, lane_count: usize) -> usize {
        self.row_count()
            .div_ceil(self.box_row_count_at_lane_count(lane_count))
    }

    /// Rows an owner holds, and the lanes of a line it writes them in: those one load reaches along
    /// [`BATCH`], `lane_count` side by side across the reduced axis, one along it.
    pub fn box_row_count_at_lane_count(&self, lane_count: usize) -> usize {
        self.input_load_at_lane_count(lane_count)
            .extent_along(BATCH)
    }

    /// Each dimension the problem holds with its extent: the rows, the reduced dim and the cells a
    /// row writes.
    pub fn extents(&self) -> [(Dimension, usize); 3] {
        [
            (BATCH, self.row_count()),
            (REDUCED, self.reduced_extent()),
            (SLOTS, self.operation.written_per_row()),
        ]
    }

    /// The problem this one's Tune Key stands for ([`ReduceKey`]): what the rule picks a routine
    /// from.
    pub fn keyed(&self) -> Self {
        Self::from(&ReduceKey::from(self))
    }

    /// The elements a compose kernel compiles for (`[accumulator, input, index, out]`), using
    /// `out` as the index element when no separate index buffer is written.
    pub fn compiled_compose_elements(&self) -> [ElemType; 4] {
        let ReduceElements {
            input,
            accumulator,
            out,
        } = self.elements;
        let index = self.indices.map_or(out, |indices| indices.element);
        [accumulator, input, index, out]
    }

    /// Maps this problem's caller-supplied scratch capacity into a [`WorkspacePolicy`] for
    /// `cubek-compose` launch preparation.
    pub fn workspace_policy(&self) -> WorkspacePolicy {
        match self.workspace_capacity {
            None => WorkspacePolicy::Absent,
            Some(cap) if cap == ReduceWorkspaceCapacity::UNBOUNDED => WorkspacePolicy::Unbounded,
            Some(cap) => WorkspacePolicy::Bounded(WorkspaceBudget {
                value_count: cap.value_count,
                index_count: cap.index_count,
                arrival_count: cap.arrival_count,
                partials_start_bytes: cap.partials_start_bytes,
                partial_indices_start_bytes: cap.partial_indices_start_bytes,
                arrivals_start_bytes: cap.arrivals_start_bytes,
            }),
        }
    }

    /// Largest `reduced_extent()` admitted for this problem's operation and elements, or `None`
    /// when unbounded on `usize`.
    pub fn max_admitted_row_value_count(&self) -> Option<usize> {
        let index_elem = ReduceMicrokernel::index_output_element(
            self.operation.writes(),
            self.elements.out,
            self.indices.map(|indices| indices.element),
        );
        let indexed_bound = self.operation.carrier().carries_indices().then(|| {
            index_elem
                .and_then(ReduceMicrokernel::integer_max_value)
                .map_or(u32::MAX as u128, |max| {
                    (u32::MAX as u128).min(max.saturating_add(1))
                })
        });
        let count_bound = (self.operation.divides_by_count()
            && self.elements.accumulator.size() >= size_of::<f32>())
        .then(|| ReduceMicrokernel::integer_max_value(self.elements.accumulator))
        .flatten();
        [indexed_bound, count_bound]
            .into_iter()
            .flatten()
            .min()
            .and_then(|limit| usize::try_from(limit).ok())
    }

    /// A dense row-major input of `shape` reduced along `axis` by `operation` in `elements`, its
    /// output dense too, and `u32` indices beside it when `output_mode` is
    /// [`ReduceOutputMode::WithIndices`].
    ///
    /// # Assumptions
    ///
    /// - `axis < shape.len()`.
    ///
    /// # Panics
    ///
    /// Where `axis >= shape.len()`.
    pub fn of_shape(
        shape: &[usize],
        axis: usize,
        operation: ReduceOperation,
        elements: ReduceElements,
        output_mode: ReduceOutputMode,
    ) -> Self {
        let input = Geometry::row_major(shape);
        let out = Geometry::row_major(&with_axis_extent(shape, axis, operation.written_per_row()));
        let stated = Self::stated(&input, &out, axis, operation, elements);
        let out_layout = stated.out_layout;
        Self {
            indices: match output_mode {
                ReduceOutputMode::Single => None,
                ReduceOutputMode::WithIndices => Some(ReduceIndices {
                    element: ElemType::UInt(UIntKind::U32),
                    layout: out_layout,
                }),
            },
            ..stated
        }
    }
}

impl ReduceRoutineProblem {
    /// The `(extent, stride)` of each axis of an operand of `shape` at `strides`, in its order,
    /// and the dimension each carries: `along` for the reduced axis, [`BATCH`] for every other, so
    /// [`BATCH`] spans the row axes, the first coarsest, on either side of the reduced one.
    /// A row axis one long holds no step and is left out. Neighbouring row axes that step as one
    /// (the outer's stride the inner's whole span) merge into one, so a contiguous operand's rows
    /// before and after the reduced axis are one axis each. An operand with no row axis left is
    /// given a row axis of one.
    fn labelled_axes(
        &self,
        shape: &[usize],
        strides: &[usize],
        along: Dimension,
    ) -> (Vec<(usize, usize)>, Vec<Dimension>) {
        let stepping = (0..shape.len()).filter(|&d| d == self.axis || shape[d] != 1);
        let mut labelled: Vec<(Dimension, (usize, usize))> = Vec::new();
        for d in stepping {
            let dimension = match d == self.axis {
                true => along,
                false => BATCH,
            };
            let axis = (shape[d], strides[d]);
            if dimension == BATCH
                && let Some((BATCH, outer)) = labelled.last_mut()
                && let Some(merged) = merged_rows(*outer, axis)
            {
                *outer = merged;
            } else {
                labelled.push((dimension, axis));
            }
        }
        if !labelled.iter().any(|&(dimension, _)| dimension == BATCH) {
            labelled.insert(0, (BATCH, ONE_ROW));
        }
        labelled
            .into_iter()
            .map(|(dimension, axis)| (axis, dimension))
            .unzip()
    }
}

/// The `(extent, stride)` of a row axis that holds one row.
const ONE_ROW: (usize, usize) = (1, 1);

/// Two neighbouring row axes as one, the outer `(extent, stride)` and the inner, where the outer
/// steps the inner's whole span.
fn merged_rows(
    (extent, stride): (usize, usize),
    (inner_extent, inner_stride): (usize, usize),
) -> Option<(usize, usize)> {
    (stride == inner_extent * inner_stride).then_some((extent * inner_extent, inner_stride))
}

impl Composable for ReduceRoutineProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        if self.contiguous.is_none()
            && self.input_layout.elem_alignment.is_stored_piece()
            && self.input_layout.elem_alignment != ElemAlignment::stored_piece(1)
        {
            recorder.decline(UNBOUND_LINES_NARROWER);
            return;
        }
        let has_slots = matches!(
            self.operation,
            ReduceOperation::TopK { .. } | ReduceOperation::ArgTopK { .. }
        );
        let (in_dims, out_dims, dynamic) = describe_space(self, recorder, has_slots);
        let input = recorder.input(in_dims);

        if self.operation == ReduceOperation::Mean && self.indices.is_some() {
            recorder.decline(INDICES_UNKEPT);
            return;
        }
        let (out_id, idx_id) = record_reduce_outputs(
            recorder,
            input,
            self.operation,
            self.indices.is_some(),
            has_slots,
            out_dims,
        );

        recorder.dynamic(dynamic);

        let input_layout = match self.contiguous.is_some() {
            true => self.input_layout,
            false => ReduceOperandLayout {
                elem_alignment: ElemAlignment::dense_rows(1),
                ..self.input_layout
            },
        };
        recorder.bind(binding_spec(input, self.elements.input, input_layout));
        recorder.bind(
            binding_spec(out_id, self.elements.out, self.out_layout)
                .with_accumulator_elem(self.elements.accumulator),
        );
        if let (Some(idx_id), Some(indices)) = (idx_id, self.indices) {
            recorder.bind(binding_spec(idx_id, indices.element, indices.layout));
        }
    }
}

/// Composable zero-fill problem matching a [`ReduceRoutineProblem`]'s output shape and layout,
/// used to zero outputs before launching an atomic hypercube reduction.
pub struct ReduceZeroProblem<'a>(pub &'a ReduceRoutineProblem);

impl Composable for ReduceZeroProblem<'_> {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let problem = self.0;
        let (_, out_dims, dynamic) = describe_space(problem, recorder, true);
        let out = recorder.map_into(MapOp::Zero, &[], out_dims);
        recorder.output(out).dynamic(dynamic);
        recorder.bind(binding_spec(out, problem.elements.out, problem.out_layout));
    }
}

#[inline]
fn record_reduce_outputs(
    recorder: &mut CompositionRecorder,
    input: TensorId,
    operation: ReduceOperation,
    has_indices: bool,
    has_slots: bool,
    out_dims: &[Dimension],
) -> (TensorId, Option<TensorId>) {
    if operation == ReduceOperation::Mean {
        let sum = recorder.reduce(input, Monoid::Sum, &[REDUCED]);
        let mean = recorder.map(MapOp::DivExtent { dim: REDUCED }, &[sum]);
        recorder.output(mean);
        return (mean, None);
    }
    if has_indices {
        let (vals, idxs) = recorder.reduce_indexed(
            input,
            operation_algebra(operation),
            &[REDUCED],
            out_dims,
            None,
        );
        recorder.output(vals).output(idxs);
        return (vals, Some(idxs));
    }
    let out = match has_slots {
        true => recorder.reduce_into(
            input,
            operation_algebra(operation),
            &[REDUCED],
            out_dims,
            None,
        ),
        false => recorder.reduce(input, operation_algebra(operation), &[REDUCED]),
    };
    recorder.output(out);
    (out, None)
}

#[inline]
fn describe_space(
    problem: &ReduceRoutineProblem,
    recorder: &mut CompositionRecorder,
    with_slots: bool,
) -> (
    &'static [Dimension],
    &'static [Dimension],
    &'static [Dimension],
) {
    let row_count = problem.row_count();
    let reduced_count = problem.reduced_extent();
    let written = problem.operation.written_per_row();
    let across_inner = problem.contiguous.filter(|&c| c != problem.axis).map(|c| {
        let inner = problem.shape[c];
        (row_count / inner.max(1), inner)
    });
    match (across_inner, with_slots) {
        (Some((1, inner)), false) => record_space_dims(
            recorder,
            &[(REDUCED, reduced_count), (BATCH, inner)],
            (&[REDUCED, BATCH], &[BATCH], &[BATCH, REDUCED]),
        ),
        (Some((1, inner)), true) => record_space_dims(
            recorder,
            &[(REDUCED, reduced_count), (BATCH, inner), (SLOTS, written)],
            (&[REDUCED, BATCH], &[SLOTS, BATCH], &[BATCH, REDUCED]),
        ),
        (Some((outer, inner)), false) => record_space_dims(
            recorder,
            &[
                (OUTER_BATCH, outer),
                (REDUCED, reduced_count),
                (BATCH, inner),
            ],
            (
                &[OUTER_BATCH, REDUCED, BATCH],
                &[OUTER_BATCH, BATCH],
                &[OUTER_BATCH, BATCH, REDUCED],
            ),
        ),
        (Some((outer, inner)), true) => record_space_dims(
            recorder,
            &[
                (OUTER_BATCH, outer),
                (REDUCED, reduced_count),
                (BATCH, inner),
                (SLOTS, written),
            ],
            (
                &[OUTER_BATCH, REDUCED, BATCH],
                &[OUTER_BATCH, SLOTS, BATCH],
                &[OUTER_BATCH, BATCH, REDUCED],
            ),
        ),
        (None, false) => record_space_dims(
            recorder,
            &[(BATCH, row_count), (REDUCED, reduced_count)],
            (&[BATCH, REDUCED], &[BATCH], &[BATCH, REDUCED]),
        ),
        (None, true) => record_space_dims(
            recorder,
            &[
                (BATCH, row_count),
                (REDUCED, reduced_count),
                (SLOTS, written),
            ],
            (&[BATCH, REDUCED], &[BATCH, SLOTS], &[BATCH, REDUCED]),
        ),
    }
}

#[inline(always)]
fn record_space_dims(
    recorder: &mut CompositionRecorder,
    dims: &[(Dimension, usize)],
    layouts: (
        &'static [Dimension],
        &'static [Dimension],
        &'static [Dimension],
    ),
) -> (
    &'static [Dimension],
    &'static [Dimension],
    &'static [Dimension],
) {
    recorder.dims(dims);
    layouts
}

#[inline]
fn binding_spec(id: TensorId, elem: ElemType, layout: ReduceOperandLayout) -> OperandBindingSpec {
    OperandBindingSpec::plain(id, elem)
        .with_placement(Placement {
            elem_alignment: layout.elem_alignment,
            start_bytes: layout.start_bytes,
        })
        .with_tiled(layout.is_tiled)
}

fn operation_algebra(operation: ReduceOperation) -> Algebra {
    match operation {
        ReduceOperation::Sum | ReduceOperation::Mean => Algebra::Monoid(Monoid::Sum),
        ReduceOperation::Prod => Algebra::Monoid(Monoid::Prod),
        ReduceOperation::Max => Algebra::Monoid(Monoid::Max),
        ReduceOperation::Min => Algebra::Monoid(Monoid::Min),
        ReduceOperation::MaxAbs => Algebra::MaxAbs,
        ReduceOperation::Any => Algebra::Or,
        ReduceOperation::All => Algebra::And,
        ReduceOperation::ArgMax => Algebra::ArgMax,
        ReduceOperation::ArgMin => Algebra::ArgMin,
        ReduceOperation::TopK { .. } => Algebra::TopK,
        ReduceOperation::ArgTopK { .. } => Algebra::ArgTopK,
    }
}

impl EstimatedProblem for ReduceRoutineProblem {
    /// Every value read once and accumulated once, every cell written once, and its index beside
    /// it where the problem writes any.
    ///
    /// # Panics
    ///
    /// Where an Assumption of [`ReduceRoutineProblem`] is broken.
    fn demand(&self) -> Work {
        let values: usize = self.shape.iter().product();
        let cells = self.row_count() * self.operation.written_per_row();
        let index_bytes = self.indices.map_or(0, |indices| indices.element.size());
        Work {
            compute_ops: values,
            bytes: values * self.elements.input.size()
                + cells * (self.elements.out.size() + index_bytes),
        }
    }
}

/// `shape` with `axis` `extent` long.
fn with_axis_extent(shape: &[usize], axis: usize, extent: usize) -> Vec<usize> {
    let mut shape = shape.to_vec();
    shape[axis] = extent;
    shape
}

/// Whether `geometry` steps one element along `axis`, or holds one element there.
fn steps_one(geometry: &Geometry, axis: usize) -> bool {
    geometry.strides()[axis] == 1 || geometry.shape()[axis] == 1
}

#[cfg(test)]
impl ReduceRoutineProblem {
    /// A dense row-major `shape` reduced along `axis` by `operation`, in f32, an index or a flag
    /// in i32: what a routine's Small Tests prepare.
    pub fn dense(shape: &[usize], axis: usize, operation: ReduceOperation) -> Self {
        let f32 = ElemType::Float(FloatKind::F32);
        let i32 = ElemType::Int(IntKind::I32);
        let innermost = shape.len() - 1;
        let layout = ReduceOperandLayout::dense_rows_of_value_count(shape[innermost]);
        Self {
            shape: shape.to_vec(),
            axis,
            operation,
            elements: ReduceElements::for_operation(operation, f32, Some(i32)),
            contiguous: Some(innermost),
            input_layout: layout,
            out_layout: layout,
            indices: None,
            workspace_capacity: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::std::tensor::TensorHandle;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    fn sum_elements() -> ReduceElements {
        ReduceElements {
            input: F32,
            accumulator: F32,
            out: F32,
        }
    }

    fn buffer_at_strides(shape: &[usize], strides: &[usize]) -> TensorBinding {
        let client = cubecl::test_device().client();
        let mut buffer = TensorHandle::empty(&client, shape.to_vec(), F32).binding();
        buffer.strides = strides.iter().copied().collect();
        buffer
    }

    #[test]
    fn a_sum_of_halves_accumulates_in_f32() {
        let elements = ReduceElements::for_operation(ReduceOperation::Sum, F16, None);
        assert_eq!(
            elements,
            ReduceElements {
                input: F16,
                accumulator: F32,
                out: F16
            }
        );
    }

    #[test]
    fn an_extremum_accumulates_in_its_input() {
        let elements = ReduceElements::for_operation(ReduceOperation::Max, F16, Some(U32));
        assert_eq!(
            elements,
            ReduceElements {
                input: F16,
                accumulator: F16,
                out: F16
            }
        );
    }

    #[test]
    fn an_index_is_written_in_the_element_the_caller_names() {
        let elements =
            ReduceElements::for_operation(ReduceOperation::ArgTopK { k: 3 }, F16, Some(U32));
        assert_eq!(
            elements,
            ReduceElements {
                input: F16,
                accumulator: F16,
                out: U32
            }
        );
    }

    #[test]
    fn a_narrow_integer_sum_accumulates_in_i32() {
        let i8 = ElemType::Int(IntKind::I8);
        let elements = ReduceElements::for_operation(ReduceOperation::Mean, i8, None);
        assert_eq!(elements.accumulator, ElemType::Int(IntKind::I32));
    }

    #[test]
    #[should_panic]
    fn a_boolean_input_is_not_reduced() {
        ReduceElements::for_operation(ReduceOperation::Sum, ElemType::Bool, None);
    }

    #[test]
    #[should_panic(expected = "write an element the caller names")]
    fn an_index_without_an_element_to_be_written_in_panics() {
        ReduceElements::for_operation(ReduceOperation::ArgMax, F32, None);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn an_axis_past_the_inputs_rank_panics() {
        let input = Geometry::row_major(&[4, 8]);
        let out = Geometry::row_major(&[4, 1]);
        ReduceRoutineProblem::stated(&input, &out, 2, ReduceOperation::Sum, sum_elements());
    }

    #[test]
    #[should_panic]
    fn a_stated_output_of_another_shape_panics() {
        let input = Geometry::row_major(&[4, 8]);
        let out = Geometry::row_major(&[4, 2]);
        ReduceRoutineProblem::stated(&input, &out, 1, ReduceOperation::Sum, sum_elements());
    }

    #[test]
    fn the_lines_lie_along_a_contiguous_reduced_axis() {
        let along = ReduceRoutineProblem::dense(&[4, 8], 1, ReduceOperation::Sum);
        assert_eq!(along.lines_along(), REDUCED);
    }

    #[test]
    fn the_lines_lie_across_a_strided_reduced_axis() {
        let across = ReduceRoutineProblem::dense(&[4, 8], 0, ReduceOperation::Sum);
        assert_eq!(across.lines_along(), BATCH);
    }

    #[test]
    fn a_line_of_rows_going_out_strided_holds_one_value() {
        let input = Geometry::row_major(&[8, 4]);
        let out = Geometry::new(&[(1, 8), (4, 2)]);
        let problem =
            ReduceRoutineProblem::stated(&input, &out, 0, ReduceOperation::Sum, sum_elements());
        assert_eq!(problem.line_stays_in(), 1);
    }

    #[test]
    fn a_line_along_the_reduced_axis_reads_whole_beside_a_strided_output() {
        const ROW_VALUE_COUNT: usize = 8;
        let input = Geometry::row_major(&[4, ROW_VALUE_COUNT]);
        let out = Geometry::new(&[(4, 1), (2, 4)]);
        let problem = ReduceRoutineProblem::stated(
            &input,
            &out,
            1,
            ReduceOperation::TopK { k: 2 },
            ReduceElements::for_operation(ReduceOperation::TopK { k: 2 }, F32, None),
        );
        assert_eq!(problem.line_stays_in(), ROW_VALUE_COUNT);
    }

    #[test]
    fn the_demand_counts_the_indices_written() {
        const ROW_COUNT: usize = 4;
        const ROW_VALUE_COUNT: usize = 300;
        let problem = ReduceRoutineProblem {
            indices: Some(ReduceIndices {
                element: U32,
                layout: ReduceOperandLayout::dense_rows_of_value_count(1),
            }),
            ..ReduceRoutineProblem::dense(&[ROW_COUNT, ROW_VALUE_COUNT], 1, ReduceOperation::ArgMax)
        };
        let read = ROW_COUNT * ROW_VALUE_COUNT * problem.elements.input.size();
        let written = ROW_COUNT * (problem.elements.out.size() + U32.size());
        assert_eq!(problem.demand().bytes, read + written);
    }

    #[test]
    fn a_work_item_handed_indices_writes_both_halves() {
        let problem = ReduceRoutineProblem {
            indices: Some(ReduceIndices {
                element: U32,
                layout: ReduceOperandLayout::dense_rows_of_value_count(1),
            }),
            ..ReduceRoutineProblem::dense(&[4, 8], 1, ReduceOperation::ArgMax)
        };
        assert_eq!(problem.work_item().writes, ReduceWrites::Both);
    }

    #[test]
    fn a_work_item_without_indices_writes_its_operations_half() {
        let problem = ReduceRoutineProblem::dense(&[4, 8], 1, ReduceOperation::ArgMax);
        assert_eq!(problem.work_item().writes, ReduceWrites::Indices);
    }

    #[test]
    fn an_owner_across_the_axis_holds_a_line_of_rows() {
        const LANE_COUNT: usize = 4;
        const KEPT_COUNT: usize = 3;
        let across =
            ReduceRoutineProblem::dense(&[5, 8], 0, ReduceOperation::TopK { k: KEPT_COUNT });
        assert_eq!(
            across.owner_box_at_lane_count(LANE_COUNT),
            [(BATCH, LANE_COUNT), (SLOTS, KEPT_COUNT)]
        );
    }

    #[test]
    fn an_owner_along_the_axis_holds_one_row() {
        const LANE_COUNT: usize = 4;
        const KEPT_COUNT: usize = 3;
        let along =
            ReduceRoutineProblem::dense(&[5, 8], 1, ReduceOperation::TopK { k: KEPT_COUNT });
        assert_eq!(
            along.owner_box_at_lane_count(LANE_COUNT),
            [(BATCH, 1), (SLOTS, KEPT_COUNT)]
        );
    }

    #[test]
    fn row_boxes_round_up_the_rows_over_an_owner() {
        const LANE_COUNT: usize = 4;
        const ROW_COUNT: usize = 10;
        let across = ReduceRoutineProblem::dense(&[3, ROW_COUNT], 0, ReduceOperation::Sum);
        assert_eq!(across.row_box_count_at_lane_count(LANE_COUNT), 3);
    }

    #[test]
    fn contiguous_row_axes_merge_into_one_dimension() {
        let problem = ReduceRoutineProblem::dense(&[2, 3, 5, 7], 2, ReduceOperation::Sum);
        let (labelled, dims) =
            problem.labelled_geometry(&Geometry::row_major(&[2, 3, 5, 7]), REDUCED);
        assert_eq!(labelled.shape(), &[6, 5, 7]);
        assert_eq!(dims, vec![BATCH, REDUCED, BATCH]);
    }

    #[test]
    fn singleton_row_axes_are_dropped_and_scalar_keeps_one_row() {
        let problem = ReduceRoutineProblem::dense(&[1, 8, 1], 1, ReduceOperation::Sum);
        let (labelled, dims) = problem.labelled_geometry(&Geometry::row_major(&[1, 8, 1]), REDUCED);
        assert_eq!(labelled.shape(), &[1, 8]);
        assert_eq!(dims, vec![BATCH, REDUCED]);
    }

    #[test]
    fn input_boundary_carries_the_operations_edge_monoid() {
        let problem = ReduceRoutineProblem::dense(&[4, 8], 1, ReduceOperation::Sum);
        assert_eq!(
            problem.input_boundary(),
            BoundaryPolicy::Overhanging(Boundary::Identity(ReduceOperation::Sum.edge_monoid()))
        );
    }

    #[test]
    fn of_buffers_captures_start_bytes_and_tiling() {
        let mut input = buffer_at_strides(&[4, 8], &[8, 1]);
        input.handle.offset_start = Some(4);
        let out = buffer_at_strides(&[4, 1], &[1, 1]);
        let problem =
            ReduceRoutineProblem::of_buffers(&input, &out, 1, ReduceOperation::Sum, sum_elements());
        assert_eq!(problem.input_layout.start_bytes, 4);
        assert!(!problem.has_tiled_operand());
    }
}
