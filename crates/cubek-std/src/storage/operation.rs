//! Top-level storage relayout Operation ([`Relayout`]) and strategy ([`RelayoutStrategy`]).

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Field;
use cubecl::tile::layout::StoragePartitioning;
use cubecl::tile::{Dimension, Geometry};

use crate::Hardware;
use crate::routine::Routine;

use super::error::StorageError;
use super::layout::{RelayoutGeometry, StoredLayout, StoredLayoutSpec};
use super::routine::{CubeRelayoutRoutine, CubeRelayoutRoutineSettings, RelayoutProblem};

/// Selects how [`Relayout`] prepares its device kernel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum RelayoutStrategy {
    /// Selects the first routine setting accepted on the target device.
    #[default]
    Heuristic,
    /// Pins a specific [`CubeRelayoutRoutineSettings`].
    Specific(CubeRelayoutRoutineSettings),
}

/// Storage-tiled tensor relayout Operation: tiles row-major tensors into hardware storage tiles,
/// allocates empty storage-tiled buffers, and lays storage-tiled tensors back out row-major.
///
/// # Assumptions
///
/// - For [`untile_into`](Self::untile_into), `dst` is dense row-major over `src`'s logical shape,
///   disjoint from `src`, and untiled.
///
/// # Guarantees
///
/// - Every device copy launches through [`CubeRelayoutRoutine`].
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
