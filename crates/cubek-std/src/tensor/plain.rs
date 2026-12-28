//! Plain tensor handle ([`PlainTensor`]) pairing a [`TensorBinding`] with its [`ElemType`], plus
//! pure view transforms and safe contiguity/alignment commands.

use cubecl::client::Client;
use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::std::tensor::{TensorHandle, is_contiguous};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Geometry, Projection};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubecl::zspace::{Shape, Strides, Tiling};

use crate::layout::{Fragments, fragments, is_dense, is_nonoverlapping, one_matrix};
use crate::storage::{Relayout, RelayoutStrategy};

/// A plain tensor operand as routines read it: cubecl's binding of its buffer and the element it
/// holds. Pure view methods read the same buffer under new metadata without allocating.
///
/// # Assumptions
///
/// - Backing handles passed to any Command Function live on the provided [`Client`].
#[derive(Debug, Clone)]
pub struct PlainTensor {
    binding: TensorBinding,
    elem: ElemType,
}

impl PlainTensor {
    /// Creates a plain tensor view from `binding` and `elem`.
    pub fn new(binding: TensorBinding, elem: ElemType) -> Self {
        Self { binding, elem }
    }

    /// Creates a plain tensor view from `handle`.
    pub fn from_handle(handle: TensorHandle) -> Self {
        let elem = handle.dtype;
        Self::new(handle.binding(), elem)
    }

    /// Borrows the underlying [`TensorBinding`].
    pub fn binding(&self) -> &TensorBinding {
        &self.binding
    }

    /// Consumes this tensor and returns its underlying [`TensorBinding`].
    pub fn into_binding(self) -> TensorBinding {
        self.binding
    }

    /// The element type stored in this tensor.
    pub fn elem(&self) -> ElemType {
        self.elem
    }

    /// Allocates an uninitialized tensor of `shape` in `elem` at whatever layout `client`'s
    /// allocator prefers (rows may be pitched).
    pub fn empty(client: &Client, shape: Shape, elem: ElemType) -> (TensorHandle, Self) {
        let layout = client.empty_tensor(shape.clone(), elem.size());
        let handle = TensorHandle::new(layout.memory, shape, layout.strides, elem);
        let plain = Self::from_handle(handle.clone());
        (handle, plain)
    }

    /// Allocates an uninitialized gapless row-major tensor of `shape` in `elem`.
    pub fn empty_contiguous(client: &Client, shape: Shape, elem: ElemType) -> (TensorHandle, Self) {
        let memory = client.empty(shape.num_elements() * elem.size());
        let handle = TensorHandle::new_contiguous(shape, memory, elem);
        let plain = Self::from_handle(handle.clone());
        (handle, plain)
    }

    /// Uploads a zero-filled tensor shaped `shape` in `elem` at `strides`.
    pub fn zeros(
        client: &Client,
        shape: &[usize],
        strides: impl Into<Strides>,
        elem: ElemType,
    ) -> Self {
        let strides: Strides = strides.into();
        let elements = match shape.is_empty() || shape.contains(&0) {
            true => 0,
            false => {
                shape
                    .iter()
                    .zip(strides.iter())
                    .map(|(extent, stride)| (extent - 1) * stride)
                    .sum::<usize>()
                    + 1
            }
        };
        let handle = client.create_from_slice(&vec![0u8; elements * elem.size()]);
        let meta = Metadata::new(Shape::from(shape.to_vec()), strides);
        Self::from_handle(TensorHandle::from_metadata(handle, meta, elem))
    }

    /// Uploads `values` as a row-major `u32` tensor of `shape`.
    pub fn from_u32s(client: &Client, shape: &[usize], values: &[u32]) -> Self {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let handle = client.create_from_slice(&bytes);
        let meta = Metadata::new(
            Shape::from(shape.to_vec()),
            row_major_contiguous_strides(shape),
        );
        Self::from_handle(TensorHandle::from_metadata(
            handle,
            meta,
            ElemType::UInt(UIntKind::U32),
        ))
    }

    /// Bytes of the region this view binds: the handle's range, not the outer allocation.
    pub fn bytes(&self) -> usize {
        let range = self.binding.handle.range();
        (range.end - range.start) as usize
    }

    /// Whether `client`'s runtime supports both arithmetic and buffer storage for `elem`.
    pub fn elem_runs_on(client: &Client, elem: ElemType) -> bool {
        elem_runs_on(client, elem)
    }

    /// Whether `client`'s runtime supports both arithmetic and buffer storage for this element.
    pub fn runs_on(&self, client: &Client) -> bool {
        Self::elem_runs_on(client, self.elem)
    }

    /// The buffer's shape, strides, and tiling.
    pub fn meta(&self) -> Metadata {
        Metadata::new(self.binding.shape.clone(), self.binding.strides.clone())
            .with_tiling(self.binding.tiling)
            .expect("a binding's tiling describes its own rank")
    }

    /// The logical shape (merging physical tiles back into logical dimensions when tiled).
    pub fn shape(&self) -> Shape {
        self.meta()
            .logical_shape()
            .expect("a binding's tiling describes its own rank")
    }

    /// Bytes this view starts past its underlying buffer's start.
    pub fn start_bytes(&self) -> u64 {
        self.binding.handle.offset_start.unwrap_or(0)
    }

    /// Whether the buffer is stored in hardware storage tiles rather than plain rows.
    pub fn is_tiled(&self) -> bool {
        self.binding.tiling.is_tiled()
    }

    /// Whether this tensor is stored in tiles that step down a column first.
    pub fn is_tiled_column_first(&self) -> bool {
        let steps_along_a_row = |meta: &Metadata| {
            let dims = fragments(meta);
            let finest = dims.last().and_then(|dim| dim.last());
            finest.is_some_and(|&(_, stride)| stride == 1)
        };
        self.is_tiled() && !steps_along_a_row(&self.meta())
    }

    /// Layout alignment as seen by a launch binding this tensor.
    pub fn elem_alignment(&self) -> ElemAlignment {
        ElemAlignment::from(&self.binding)
    }

    /// Views this buffer under `meta` without copying.
    pub fn viewed(&self, meta: Metadata) -> Self {
        Self::new(self.bound_as(meta), self.elem)
    }

    /// Broadcasts this view to at least `rank` logical dims by prepending unit dims of extent 1.
    pub fn broadcast_to_rank(&self, rank: usize) -> Self {
        let mut meta = self.meta();
        let held = meta
            .logical_rank()
            .expect("a binding's tiling describes its own rank");
        const LEADING_AXIS: usize = 0;
        const UNIT_EXTENT: usize = 1;
        const UNIT_STRIDE: usize = 1;
        for _ in held..rank {
            meta.insert(LEADING_AXIS, UNIT_EXTENT, UNIT_STRIDE);
        }
        self.viewed(meta)
    }

    /// Swaps the last two dims of an untiled view over the same buffer.
    ///
    /// # Assumptions
    ///
    /// - The view is not storage-tiled and has rank `>= 2`.
    ///
    /// # Panics
    ///
    /// Where the view is storage-tiled or has rank `< 2`.
    pub fn transposed(&self) -> Self {
        assert!(
            !self.is_tiled(),
            "transposed requires an untiled view, got tiled {:?}",
            self.binding.tiling
        );
        let (mut shape, mut strides) = (self.binding.shape.clone(), self.binding.strides.clone());
        let rank = shape.len();
        assert!(rank >= 2, "transposed requires rank >= 2, got {rank}");
        shape.swap(rank - 2, rank - 1);
        strides.swap(rank - 2, rank - 1);
        self.viewed(Metadata::new(shape, strides))
    }

    /// Returns a [`TensorBinding`] referencing the same handle under `meta`.
    pub fn bound_as(&self, meta: Metadata) -> TensorBinding {
        TensorBinding {
            handle: self.binding.handle.clone(),
            strides: meta.strides,
            shape: meta.shape,
            tiling: meta.tiling,
        }
    }

    /// Views this buffer as `[row_count, row_value_count]`, preserving any physical row pitch.
    ///
    /// # Panics
    ///
    /// Where the view is tiled or has an innermost stride other than 1 when `shape.last() != Some(&1)`.
    pub fn as_rows(&self, row_count: usize, row_value_count: usize) -> Self {
        let step = self.row_step().unwrap_or(row_value_count);
        self.viewed(Metadata::new([row_count, row_value_count], [step, 1]))
    }

    /// [`as_rows`](Self::as_rows) as a [`TensorBinding`].
    pub fn rows(&self, row_count: usize, row_value_count: usize) -> TensorBinding {
        self.as_rows(row_count, row_value_count).binding
    }

    /// [`rows`](Self::rows) over a packed buffer whose every stored element holds
    /// `values_per_element` values.
    pub fn rows_unpacked(
        &self,
        row_count: usize,
        row_value_count: usize,
        values_per_element: usize,
    ) -> TensorBinding {
        let step = self
            .row_step()
            .map_or(row_value_count, |step| step * values_per_element);
        TensorBinding {
            handle: self.binding.handle.clone(),
            strides: [step, 1].into(),
            shape: [row_count, row_value_count].into(),
            tiling: Tiling::UNTILED,
        }
    }

    /// Views this buffer as the single 2D matrix held by its last two logical dims, or `None` when
    /// any leading dim has extent `> 1`.
    pub fn as_one_matrix(&self) -> Option<Self> {
        one_matrix(&self.meta()).map(|meta| self.viewed(meta))
    }

    /// Views a `[sources, k]` tensor as a `[sources, 1, k]` pool of one-row pages.
    ///
    /// # Panics
    ///
    /// Where the tensor has rank 0.
    pub fn pool_of_rows(&self) -> Self {
        const ROW_AXIS: usize = 1;
        const ONE_ROW: usize = 1;
        let mut meta = self.meta();
        meta.insert(ROW_AXIS, ONE_ROW, self.binding.strides[0]);
        self.viewed(meta)
    }

    /// Reorders an untiled rank-2 view so the coarser-striding dimension comes first.
    ///
    /// # Panics
    ///
    /// Where the view is tiled, is not rank 2, or cannot be described by a 2D direct projection.
    pub fn in_buffer_order(self) -> Self {
        assert!(
            !self.is_tiled(),
            "in_buffer_order requires an untiled rank-2 view"
        );
        let (shape, strides) = (&self.binding.shape, &self.binding.strides);
        assert!(
            shape.rank() == 2,
            "in_buffer_order requires rank 2, got shape {shape:?} strides {strides:?}"
        );
        const AXIS_ZERO: Dimension = Dimension(0);
        const AXIS_ONE: Dimension = Dimension(1);
        let projection = Projection::direct(&[AXIS_ZERO, AXIS_ONE]);
        let dims = Geometry::new(&[(shape[0], strides[0]), (shape[1], strides[1])]);
        assert!(
            projection.is_addressable(&dims),
            "a rank-2 view this projection can describe, got shape {shape:?} strides {strides:?}"
        );
        let (outer, inner) = match strides[0] >= strides[1] {
            true => (0, 1),
            false => (1, 0),
        };
        let meta = Metadata::new(
            [shape[outer], shape[inner]],
            [strides[outer], strides[inner]],
        );
        self.viewed(meta)
    }

    /// Whether the strides are strictly the row-major contiguous strides for this shape.
    pub fn is_contiguous(&self) -> bool {
        is_contiguous(&self.binding.shape, &self.binding.strides)
    }

    /// Whether the elements are laid out row-major without gaps (ignoring unit dims).
    pub fn is_dense(&self) -> bool {
        is_dense(&self.binding.shape, &self.binding.strides)
    }

    /// Whether each row of this untiled rank-2 view is a run of whole `u32` words no other row
    /// shares: rows may be pitched, and one ending inside a word is read with the rest of it.
    ///
    /// # Guarantees
    ///
    /// - A tiled view, or one of rank other than 2, never is.
    pub fn rows_are_whole_words(&self) -> bool {
        const WORD_BYTES: usize = 4;
        let (shape, strides) = (&self.binding.shape, &self.binding.strides);
        if self.is_tiled() || shape.rank() != 2 {
            return false;
        }
        let row_bytes = (shape[1] * self.elem.size()).next_multiple_of(WORD_BYTES);
        let pitch_bytes = strides[0] * self.elem.size();
        strides[1] == 1
            && row_bytes <= pitch_bytes
            && pitch_bytes.is_multiple_of(WORD_BYTES)
            && self.start_bytes().is_multiple_of(WORD_BYTES as u64)
    }

    /// Step in stored elements between consecutive elements of this untiled view read as one
    /// column, or `None` where two dims are longer than one and the view is not contiguous.
    ///
    /// # Guarantees
    ///
    /// - A contiguous view steps by one, however many of its dims are longer than one.
    /// - A tiled view has no step.
    pub fn column_step(&self) -> Option<usize> {
        if self.is_tiled() {
            return None;
        }
        if self.is_contiguous() {
            return Some(1);
        }
        let (shape, strides) = (&self.binding.shape, &self.binding.strides);
        let mut long = (0..shape.rank()).filter(|&dim| shape[dim] > 1);
        match (long.next(), long.next()) {
            (None, _) => Some(1),
            (Some(dim), None) => Some(strides[dim]),
            (Some(_), Some(_)) => None,
        }
    }

    /// Whether no two logical indices address the same element.
    pub fn is_nonoverlapping(&self) -> bool {
        is_nonoverlapping(&self.binding.shape, &self.binding.strides)
    }

    /// Returns this tensor unchanged if tiled, contiguous, or non-overlapping; otherwise copies it
    /// into a contiguous row-major buffer on `client`.
    pub fn make_addressable(self, client: &Client) -> Self {
        match self.is_tiled() || self.is_contiguous() || self.is_nonoverlapping() {
            true => self,
            false => self.make_contiguous(client),
        }
    }

    /// Returns a gapless row-major tensor on `client`, untiling first if storage-tiled, restriding
    /// if already dense, and using scalar reads when `start_bytes` is misaligned for device
    /// vectorization.
    ///
    /// # Guarantees
    ///
    /// - The result is untiled and row-major contiguous.
    pub fn make_contiguous(self, client: &Client) -> Self {
        let tensor = self.untiled(client);
        if tensor.is_contiguous() {
            return tensor;
        }
        if tensor.is_dense() {
            let shape = tensor.binding.shape.clone();
            let strides = row_major_contiguous_strides(&shape);
            return tensor.viewed(Metadata::new(shape, strides));
        }
        copy_contiguous_safe(client, tensor)
    }

    /// [`make_contiguous`](Self::make_contiguous) where `start_bytes` is a multiple of
    /// `read_bytes`, and otherwise a copy by scalar reads, whether or not the view is dense.
    ///
    /// # Guarantees
    ///
    /// - The result is row-major contiguous and starts on a multiple of `read_bytes`.
    pub fn make_dense_aligned(self, client: &Client, read_bytes: u64) -> Self {
        let alignment = read_bytes.max(1);
        let tensor = self.untiled(client);
        if tensor.start_bytes().is_multiple_of(alignment) {
            return tensor.make_contiguous(client);
        }
        copy_scalar_contiguous(client, tensor)
    }

    /// Views this tensor as `[entries, rows, line_value_count]` rows in evenly stepped batch
    /// entries, or `None` when tiled, rank 0, non-contiguous on the innermost dim, or unevenly
    /// strided.
    pub fn as_batched_rows(&self, line_value_count: usize) -> Option<Self> {
        if self.is_tiled() {
            return None;
        }
        let (shape, strides) = (&self.binding.shape, &self.binding.strides);
        let rank = shape.len();
        if rank == 0
            || shape[rank - 1] != line_value_count
            || (line_value_count > 1 && strides[rank - 1] != 1)
        {
            return None;
        }
        let (mut rows, mut row_end) = (1usize, line_value_count);
        let mut batch: Option<(usize, usize, usize)> = None;
        for (&extent, &stride) in shape[..rank - 1].iter().zip(&strides[..rank - 1]).rev() {
            match (extent, batch.as_mut()) {
                (1, _) => {}
                (0, None) => {
                    rows = 0;
                }
                (0, Some((entries, _, _))) => {
                    *entries = 0;
                }
                (_, None) if rows > 0 && stride == row_end => {
                    rows *= extent;
                    row_end *= extent;
                }
                (_, None) => batch = Some((extent, stride, stride * extent)),
                (_, Some((entries, _, end))) if *entries > 0 && stride == *end => {
                    *entries *= extent;
                    *end *= extent;
                }
                (_, Some(_)) => return None,
            }
        }
        let (entries, entry_stride, _) = batch.unwrap_or((1, row_end, row_end));
        Some(self.viewed(Metadata::new(
            [entries, rows, line_value_count],
            [entry_stride, line_value_count, 1],
        )))
    }

    /// Step between consecutive rows of a row-bound untiled operand in stored elements, or `None`
    /// for a 1D tensor.
    ///
    /// # Panics
    ///
    /// Where the tensor is tiled, has rank 0, or has an innermost extent `> 1` with stride `!= 1`.
    pub fn row_step(&self) -> Option<usize> {
        assert!(!self.is_tiled(), "row_step requires an untiled tensor");
        let (shape, strides) = (&self.binding.shape, &self.binding.strides);
        let rank = strides.len();
        assert!(rank > 0, "row_step requires rank > 0");
        assert!(
            shape[rank - 1] <= 1 || strides[rank - 1] == 1,
            "a row-bound operand's innermost stride must be 1, got shape {shape:?} strides {strides:?}"
        );
        (rank >= 2).then(|| strides[rank - 2])
    }

    /// Splits a dim's `pieces` (coarsest first) into pieces across blocks of `block_value_count`
    /// and pieces within one block, or `None` if they do not close a block evenly.
    pub fn split_pieces(
        pieces: &Fragments,
        block_value_count: usize,
    ) -> Option<(Fragments, Fragments)> {
        let mut across = pieces.clone();
        let mut within = Fragments::new();
        let mut left = block_value_count;
        while left > 1 {
            let (extent, stride) = across.pop()?;
            let taken = extent.min(left);
            if !extent.is_multiple_of(taken) || !left.is_multiple_of(taken) {
                return None;
            }
            within.insert(0, (taken, stride));
            if extent > taken {
                across.push((extent / taken, stride * taken));
            }
            left /= taken;
        }
        Some((across, within))
    }

    /// Whether a block of `block_value_count` values of a dim stored as `pieces` (coarsest first)
    /// lies inside a single storage tile.
    pub fn block_in_one_tile(pieces: &Fragments, block_value_count: usize) -> bool {
        let tile: usize = pieces.iter().skip(1).map(|&(extent, _)| extent).product();
        pieces.len() > 1 && tile.is_multiple_of(block_value_count)
    }

    /// Prepends a unit coarsest piece `(1, extent * stride)` to `pieces`.
    pub fn stated_whole(pieces: Fragments) -> Fragments {
        let (extent, stride) = pieces[0];
        let mut stated = Fragments::new();
        stated.push((1, extent * stride));
        stated.extend(pieces);
        stated
    }
}

impl PlainTensor {
    fn untiled(self, client: &Client) -> Self {
        match self.is_tiled() {
            true => Self::from_handle(
                Relayout::new(RelayoutStrategy::Heuristic)
                    .untile(client, self.binding, self.elem)
                    .expect("a storage-tiled binding describes its own tiles"),
            ),
            false => self,
        }
    }
}

fn elem_runs_on(client: &Client, elem: ElemType) -> bool {
    client
        .properties()
        .features
        .type_usage(elem)
        .is_superset(TypeUsage::Arithmetic | TypeUsage::Buffer)
}

/// Use scalar reads unless the offset is aligned for the widest vector `into_contiguous` can load.
fn copy_contiguous_safe(client: &Client, tensor: PlainTensor) -> PlainTensor {
    let elem_size = tensor.elem.size();
    let max_vec_size = client
        .io_optimized_vector_sizes(elem_size)
        .next()
        .unwrap_or(1);
    let max_vec_bytes = (max_vec_size * elem_size) as u64;
    if tensor.start_bytes().is_multiple_of(max_vec_bytes) {
        return PlainTensor::from_handle(cubecl::std::tensor::into_contiguous(
            client,
            tensor.binding,
            tensor.elem,
        ));
    }
    copy_scalar_contiguous(client, tensor)
}

/// Copies `tensor` element-by-element into a fresh contiguous buffer by appending a trailing
/// extent-1 axis so `cubecl::std::tensor::into_contiguous` uses scalar width 1 regardless of
/// `start_bytes`, then views the copy back in the original shape.
fn copy_scalar_contiguous(client: &Client, tensor: PlainTensor) -> PlainTensor {
    let shape = tensor.binding.shape.clone();
    let mut scalar_shape = shape.to_vec();
    scalar_shape.push(1);
    let mut scalar_strides = tensor.binding.strides.to_vec();
    scalar_strides.push(1);
    let one_a_read = tensor.bound_as(Metadata::new(scalar_shape, scalar_strides));
    let copy = cubecl::std::tensor::into_contiguous(client, one_a_read, tensor.elem);
    PlainTensor::from_handle(copy).viewed(Metadata::new(
        shape.clone(),
        row_major_contiguous_strides(&shape),
    ))
}

#[cfg(test)]
mod tests {
    use super::PlainTensor;
    use crate::layout::Fragments;
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::prelude::CubeElement;
    use cubecl::std::tensor::TensorHandle;
    use cubecl::zspace::Tiling;
    use cubecl::zspace::metadata::Metadata;

    fn tiles_of_8() -> Fragments {
        Fragments::from_slice(&[(8, 128), (8, 1)])
    }

    #[test]
    fn a_piece_holding_a_block_boundary_is_split_in_two() {
        let (across, within) = PlainTensor::split_pieces(&tiles_of_8(), 32).expect("whole blocks");
        assert_eq!(
            (across.to_vec(), within.to_vec()),
            (vec![(2, 512)], vec![(4, 128), (8, 1)])
        );
    }

    #[test]
    fn blocks_that_cut_a_piece_unevenly_are_none() {
        assert!(PlainTensor::split_pieces(&tiles_of_8(), 12).is_none());
    }

    #[test]
    fn make_contiguous_copies_f32_rows_without_padding() {
        let client = cubecl::test_device().client();
        let data = [1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0];
        let handle = client.create_from_slice(f32::as_bytes(&data));
        let elem = ElemType::Float(FloatKind::F32);
        let tensor = PlainTensor::from_handle(TensorHandle::new(handle, [2, 2], [4, 1], elem));

        let copy = tensor.make_contiguous(&client);

        assert!(copy.is_contiguous());
        let bytes =
            client.read_one_unchecked_tensor(copy.into_binding().into_copy_descriptor(elem.size()));
        assert_eq!(f32::from_bytes(&bytes), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn rows_are_whole_words_where_each_starts_a_word_and_reaches_none_of_the_next() {
        let client = cubecl::test_device().client();
        let bytes = ElemType::UInt(UIntKind::U8);
        let whole_words = |shape: [usize; 2], strides: [usize; 2]| {
            PlainTensor::zeros(&client, &shape, strides, bytes).rows_are_whole_words()
        };
        assert!(whole_words([4, 8], [8, 1]));
        assert!(whole_words([4, 10], [16, 1]));
        assert!(!whole_words([4, 10], [10, 1]));
        assert!(!whole_words([4, 8], [9, 1]));
        assert!(!whole_words([4, 10], [8, 1]));
        assert!(!whole_words([8, 4], [1, 8]));

        let mut off_a_word = PlainTensor::zeros(&client, &[5, 8], [8, 1], bytes).into_binding();
        off_a_word.shape = [4, 8].into();
        off_a_word.handle.offset_start = Some(2);
        assert!(!PlainTensor::new(off_a_word, bytes).rows_are_whole_words());
    }

    #[test]
    fn column_step_is_the_one_step_between_elements() {
        let client = cubecl::test_device().client();
        let float = ElemType::Float(FloatKind::F32);
        let step = |shape: [usize; 2], strides: [usize; 2]| {
            PlainTensor::zeros(&client, &shape, strides, float).column_step()
        };
        assert_eq!(step([3, 1], [1, 1]), Some(1));
        assert_eq!(step([3, 1], [16, 1]), Some(16));
        assert_eq!(step([1, 3], [3, 1]), Some(1));
        assert_eq!(step([2, 3], [3, 1]), Some(1));
        assert_eq!(step([2, 3], [16, 1]), None);
    }

    /// A `[4, 4]` matrix of words in `2 × 2` tiles.
    fn tiled_words() -> PlainTensor {
        let client = cubecl::test_device().client();
        let word = ElemType::UInt(UIntKind::U32);
        let tiled = Metadata::new([2, 2, 2, 2], [8, 4, 2, 1])
            .with_tiling(Tiling::new(&[2, 2]).expect("two fragments a dim"))
            .expect("four fragments");
        PlainTensor::zeros(&client, &[4, 4], [4, 1], word).viewed(tiled)
    }

    #[test]
    fn a_tiled_view_has_no_rows_of_words() {
        assert!(!tiled_words().rows_are_whole_words());
    }

    #[test]
    fn a_tiled_view_has_no_column_step() {
        assert_eq!(tiled_words().column_step(), None);
    }

    #[test]
    fn zeros_handles_zero_extent_without_underflow() {
        let client = cubecl::test_device().client();
        let tensor = PlainTensor::zeros(&client, &[0, 4], [4, 1], ElemType::Float(FloatKind::F32));
        assert_eq!(tensor.shape().as_slice(), &[0, 4]);
    }

    #[test]
    fn as_batched_rows_handles_zero_extent_without_merging_stride_zero() {
        let client = cubecl::test_device().client();
        let tensor = PlainTensor::zeros(
            &client,
            &[3, 0, 4],
            [0, 4, 1],
            ElemType::Float(FloatKind::F32),
        );
        let batched = tensor.as_batched_rows(4).expect("valid batched rows");
        assert_eq!(batched.shape().as_slice(), &[3, 0, 4]);
    }
}
