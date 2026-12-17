//! Top-level storage relayout facade ([`Relayout`]) and contiguous-copy helpers.

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Field;
use cubecl::tile::layout::StoragePartitioning;
use cubecl::tile::{Dimension, Geometry};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_std::Hardware;
use cubek_std::routine::Routine;
use cubek_std::storage::{RelayoutGeometry, StorageError, StoredLayout, StoredLayoutSpec};
use cubek_std::tensor::PlainTensor;

use super::routine::{CubeRelayoutRoutine, RelayoutProblem};
use super::strategy::RelayoutStrategy;

/// Storage-tiled tensor relayout facade: tiles row-major tensors into hardware storage tiles,
/// allocates empty storage-tiled buffers, lays storage-tiled tensors back out row-major, and
/// produces contiguous/aligned [`PlainTensor`] views.
///
/// # Assumptions
///
/// - For [`untile_into`](Self::untile_into), `dst` is dense row-major over `src`'s logical shape,
///   disjoint from `src`, and untiled.
///
/// # Guarantees
///
/// - Every device relayout copy launches through [`CubeRelayoutRoutine`] and
///   `cube_composition_kernel`.
/// - Nothing is launched when any logical dimension has zero extent.
#[derive(Debug, Clone, Copy, Default)]
pub struct Relayout {
    strategy: RelayoutStrategy,
}

impl Relayout {
    /// Creates a storage relayout operation configured with `strategy`.
    pub fn new(strategy: RelayoutStrategy) -> Self {
        Self { strategy }
    }

    /// Allocates an uninitialized storage-tiled tensor of `shape`, its trailing dims named by
    /// `dimensions`, stored as `storage` states.
    ///
    /// # Errors
    ///
    /// As [`StoredLayout::new`].
    pub fn allocate_empty(
        &self,
        client: &Client,
        shape: &[usize],
        dimensions: &[Dimension],
        dtype: ElemType,
        packed: Option<Field>,
        storage: StoragePartitioning,
    ) -> Result<TensorHandle, StorageError> {
        RelayoutExecutor::allocate_empty(client, shape, dimensions, dtype, packed, storage)
    }

    /// Stores `src` as `storage` states, its trailing dims named by `dimensions`.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidLayout`] when `src` is already tiled, has mismatched stride rank,
    /// has non-contiguous or non-word-aligned packed strides, or fails [`StoredLayout::new`];
    /// [`StorageError::Declined`] when the routine declines on `client`'s device.
    pub fn tile(
        &self,
        client: &Client,
        src: TensorBinding,
        dimensions: &[Dimension],
        dtype: ElemType,
        packed: Option<Field>,
        storage: StoragePartitioning,
    ) -> Result<TensorHandle, StorageError> {
        RelayoutExecutor::tile(
            self.strategy,
            client,
            src,
            dimensions,
            dtype,
            packed,
            storage,
        )
    }

    /// Lays a plain storage-tiled tensor back out row-major into a newly allocated buffer.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidLayout`] when `src` is not storage-tiled or is a packed tiled handle;
    /// [`StorageError::Declined`] when the routine declines on `client`'s device.
    pub fn untile(
        &self,
        client: &Client,
        src: TensorBinding,
        dtype: ElemType,
    ) -> Result<TensorHandle, StorageError> {
        RelayoutExecutor::untile(self.strategy, client, src, dtype)
    }

    /// Lays a plain storage-tiled tensor back out row-major into caller-allocated `dst`.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidLayout`] when `src` is not storage-tiled, `src` is a packed tiled
    /// handle, or `dst` is tiled or does not match `src`'s logical shape; [`StorageError::Declined`]
    /// when the routine declines on `client`'s device.
    pub fn untile_into(
        &self,
        client: &Client,
        src: TensorBinding,
        dst: TensorBinding,
        dtype: ElemType,
    ) -> Result<(), StorageError> {
        RelayoutExecutor::untile_into(self.strategy, client, src, dst, dtype)
    }

    /// Returns `tensor` unchanged if tiled, contiguous, or non-overlapping; otherwise copies it
    /// into a contiguous row-major buffer on `client`.
    pub fn make_addressable(tensor: PlainTensor, client: &Client) -> PlainTensor {
        match tensor.is_tiled() || tensor.is_contiguous() || tensor.is_nonoverlapping() {
            true => tensor,
            false => Self::make_contiguous(tensor, client),
        }
    }

    /// Returns a gapless row-major tensor on `client`, untiling first if storage-tiled, restriding
    /// if already dense, and using scalar reads when `start_bytes` is misaligned for device
    /// vectorization.
    pub fn make_contiguous(tensor: PlainTensor, client: &Client) -> PlainTensor {
        let tensor = match tensor.is_tiled() {
            true => {
                let elem = tensor.elem();
                PlainTensor::from_handle(
                    Self::new(RelayoutStrategy::Heuristic)
                        .untile(client, tensor.into_binding(), elem)
                        .expect("a storage-tiled binding describes its own tiles"),
                )
            }
            false => tensor,
        };
        if tensor.is_contiguous() {
            return tensor;
        }
        if tensor.is_dense() {
            let shape = tensor.binding().shape.clone();
            let strides = row_major_contiguous_strides(&shape);
            return tensor.viewed(Metadata::new(shape, strides));
        }
        copy_contiguous_safe(client, tensor)
    }

    /// Returns a dense row-major tensor starting on a multiple of `read_bytes` on `client`,
    /// copying with scalar reads whenever the view is not dense or its `start_bytes` is not
    /// aligned to `read_bytes`.
    pub fn make_dense_aligned(
        tensor: PlainTensor,
        client: &Client,
        read_bytes: u64,
    ) -> PlainTensor {
        let alignment = read_bytes.max(1);
        let tensor = match tensor.is_tiled() {
            true => {
                let elem = tensor.elem();
                PlainTensor::from_handle(
                    Self::new(RelayoutStrategy::Heuristic)
                        .untile(client, tensor.into_binding(), elem)
                        .expect("a storage-tiled binding describes its own tiles"),
                )
            }
            false => tensor,
        };
        if tensor.start_bytes().is_multiple_of(alignment) {
            return Self::make_contiguous(tensor, client);
        }
        copy_scalar_contiguous(client, tensor)
    }
}

struct RelayoutExecutor;

impl RelayoutExecutor {
    fn allocate_empty(
        client: &Client,
        shape: &[usize],
        dimensions: &[Dimension],
        dtype: ElemType,
        packed: Option<Field>,
        storage: StoragePartitioning,
    ) -> Result<TensorHandle, StorageError> {
        let stored = StoredLayout::new(shape, dimensions, dtype, packed, storage)?;
        let byte_count = stored
            .element_count
            .checked_mul(dtype.size())
            .ok_or_else(|| {
                StorageError::InvalidLayout("storage allocation size overflows usize".to_string())
            })?;
        let handle = client.empty(byte_count);
        Ok(TensorHandle::from_metadata(handle, stored.values, dtype))
    }

    fn tile(
        strategy: RelayoutStrategy,
        client: &Client,
        src: TensorBinding,
        dimensions: &[Dimension],
        dtype: ElemType,
        packed: Option<Field>,
        storage: StoragePartitioning,
    ) -> Result<TensorHandle, StorageError> {
        if src.tiling.is_tiled() {
            return Err(StorageError::InvalidLayout(
                "tile: the source is already storage-tiled; untile it first".to_string(),
            ));
        }
        if src.strides.len() != src.shape.len() {
            return Err(StorageError::InvalidLayout(
                "tile: source strides length must match shape rank".to_string(),
            ));
        }
        let spec = StoredLayoutSpec::new(&src.shape, dimensions, dtype, packed, &storage, "tile")?;
        let src_words = packed_source_words(src, dimensions, packed, spec.per_word)?;
        let byte_count = spec.word_count.checked_mul(dtype.size()).ok_or_else(|| {
            StorageError::InvalidLayout("tile: buffer size overflows usize".to_string())
        })?;
        let handle = client.empty(byte_count);
        let dst = TensorHandle::from_metadata(handle.clone(), spec.words, dtype);
        if spec.word_count > 0 {
            Self::execute_geometry(
                strategy,
                client,
                src_words,
                dst.binding(),
                dtype,
                spec.geometry,
            )?;
        }
        Ok(TensorHandle::from_metadata(handle, spec.values, dtype))
    }

    fn untile(
        strategy: RelayoutStrategy,
        client: &Client,
        src: TensorBinding,
        dtype: ElemType,
    ) -> Result<TensorHandle, StorageError> {
        let (logical, geometry) = RelayoutGeometry::untiling(&src, dtype)?;
        let dst = TensorHandle::empty(client, logical.clone(), dtype);
        if !logical.contains(&0) {
            Self::execute_geometry(
                strategy,
                client,
                src,
                dst.clone().binding(),
                dtype,
                geometry,
            )?;
        }
        Ok(dst)
    }

    fn untile_into(
        strategy: RelayoutStrategy,
        client: &Client,
        src: TensorBinding,
        dst: TensorBinding,
        dtype: ElemType,
    ) -> Result<(), StorageError> {
        if dst.tiling.is_tiled() {
            return Err(StorageError::InvalidLayout(
                "untile_into: destination must not be storage-tiled".to_string(),
            ));
        }
        let (logical, geometry) = RelayoutGeometry::untiling(&src, dtype)?;
        if dst.shape.as_slice() != logical.as_slice() {
            return Err(StorageError::InvalidLayout(format!(
                "untile_into: destination shape {:?} does not match logical shape {logical:?}",
                dst.shape.as_slice()
            )));
        }
        if !logical.contains(&0) {
            Self::execute_geometry(strategy, client, src, dst, dtype, geometry)?;
        }
        Ok(())
    }

    fn execute_geometry(
        strategy: RelayoutStrategy,
        client: &Client,
        src: TensorBinding,
        dst: TensorBinding,
        dtype: ElemType,
        geometry: RelayoutGeometry,
    ) -> Result<(), StorageError> {
        let problem = RelayoutProblem {
            dtype,
            src_geometry: Geometry::from(&src),
            dst_geometry: Geometry::from(&dst),
            src_start_bytes: src.handle.offset_start.unwrap_or(0),
            dst_start_bytes: dst.handle.offset_start.unwrap_or(0),
            geometry,
        };
        let hw = Hardware::from_client(client);
        let (blueprint, grid) = match strategy {
            RelayoutStrategy::Heuristic => {
                CubeRelayoutRoutine::prepare_first_served(&hw, &problem)?
            }
            RelayoutStrategy::Specific(settings) => {
                CubeRelayoutRoutine::prepare(&hw, &problem, &settings)?
            }
        };
        CubeRelayoutRoutine::launch(client, src, dst, dtype, blueprint, grid)?;
        Ok(())
    }
}

fn packed_source_words(
    mut src: TensorBinding,
    dimensions: &[Dimension],
    packed: Option<Field>,
    per_word: usize,
) -> Result<TensorBinding, StorageError> {
    let rank = src.shape.len();
    if packed.is_some() && src.strides[rank - 1] != 1 {
        return Err(StorageError::InvalidLayout(format!(
            "tile: the words pack along {:?}, which is not the source's contiguous dim",
            dimensions[dimensions.len() - 1]
        )));
    }
    for (d, stride) in src.strides.iter_mut().enumerate() {
        if d + 1 == rank {
            continue;
        }
        if !(*stride).is_multiple_of(per_word) {
            return Err(StorageError::InvalidLayout(format!(
                "tile: packed stride {} on axis {d} is not a multiple of {per_word} values per word",
                *stride
            )));
        }
        *stride /= per_word;
    }
    src.shape[rank - 1] /= per_word;
    Ok(src)
}

/// Use scalar reads unless the offset is aligned for the widest vector `into_contiguous` can load.
fn copy_contiguous_safe(client: &Client, tensor: PlainTensor) -> PlainTensor {
    let elem = tensor.elem();
    let elem_size = elem.size();
    let max_vec_size = client
        .io_optimized_vector_sizes(elem_size)
        .next()
        .unwrap_or(1);
    let max_vec_bytes = (max_vec_size * elem_size) as u64;
    if tensor.start_bytes().is_multiple_of(max_vec_bytes) {
        return PlainTensor::from_handle(cubecl::std::tensor::into_contiguous(
            client,
            tensor.into_binding(),
            elem,
        ));
    }
    copy_scalar_contiguous(client, tensor)
}

/// Copies `tensor` element-by-element into a fresh contiguous buffer by appending a trailing
/// extent-1 axis so `cubecl::std::tensor::into_contiguous` uses scalar width 1 regardless of
/// `start_bytes`, then views the copy back in the original shape.
fn copy_scalar_contiguous(client: &Client, tensor: PlainTensor) -> PlainTensor {
    let elem = tensor.elem();
    let shape = tensor.binding().shape.clone();
    let mut scalar_shape = shape.to_vec();
    scalar_shape.push(1);
    let mut scalar_strides = tensor.binding().strides.to_vec();
    scalar_strides.push(1);
    let one_a_read = tensor.bound_as(Metadata::new(scalar_shape, scalar_strides));
    let copy = cubecl::std::tensor::into_contiguous(client, one_a_read, elem);
    PlainTensor::from_handle(copy).viewed(Metadata::new(
        shape.clone(),
        row_major_contiguous_strides(&shape),
    ))
}

#[cfg(test)]
mod tests {
    use super::Relayout;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::prelude::CubeElement;
    use cubecl::std::tensor::TensorHandle;
    use cubek_std::tensor::PlainTensor;

    #[test]
    fn make_contiguous_copies_f32_rows_without_padding() {
        let client = cubecl::test_device().client();
        let data = [1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0];
        let handle = client.create_from_slice(f32::as_bytes(&data));
        let elem = ElemType::Float(FloatKind::F32);
        let tensor = PlainTensor::from_handle(TensorHandle::new(handle, [2, 2], [4, 1], elem));

        let copy = Relayout::make_contiguous(tensor, &client);

        assert!(copy.is_contiguous());
        let bytes =
            client.read_one_unchecked_tensor(copy.into_binding().into_copy_descriptor(elem.size()));
        assert_eq!(f32::from_bytes(&bytes), &[1.0, 2.0, 3.0, 4.0]);
    }
}
