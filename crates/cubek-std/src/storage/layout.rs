//! Storage layout metadata calculation ([`StoredLayout`]) and relayout geometry.

use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::tile::kind::Field;
use cubecl::tile::layout::{StorageLevels, StoragePartitioning};
use cubecl::tile::{Dimension, Geometry};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides, Tiling};

use super::StorageError;

/// How a tensor lies stored as a [`StoragePartitioning`] states: what a caller placing it in a
/// shared buffer takes, as a packed tensor keeps its words, scales, and per-tensor scale together.
#[derive(Debug, Clone)]
pub struct StoredLayout {
    /// Its metadata, stated in values as [`Relayout::tile`](super::Relayout::tile)'s result is.
    pub values: Metadata,
    /// The elements of its `dtype` its buffer holds.
    pub element_count: usize,
}

impl StoredLayout {
    /// Computes the storage-tiled layout for `shape`, its trailing dims named by `dimensions`
    /// under `storage`, with optional `packed` word field along the last named dimension.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidLayout`] when `dimensions` is empty or contains duplicates, `shape`
    /// has fewer dims than `dimensions`, `packed` is not `u32` or does not begin with the word
    /// tile, `stagger` is not divisible by 32 bits, `storage` does not close `shape` in whole
    /// tiles, or the element count overflows `usize`.
    pub fn new(
        shape: &[usize],
        dimensions: &[Dimension],
        dtype: ElemType,
        packed: Option<Field>,
        storage: StoragePartitioning,
    ) -> Result<Self, StorageError> {
        let spec = StoredLayoutSpec::new(shape, dimensions, dtype, packed, &storage, "stored")?;
        Ok(Self {
            values: spec.values,
            element_count: spec.word_count,
        })
    }
}

/// Complete host-side description of a storage-tiled tensor and the relayout geometry needed to
/// populate or unpack it.
pub(super) struct StoredLayoutSpec {
    pub(super) values: Metadata,
    pub(super) words: Metadata,
    pub(super) geometry: RelayoutGeometry,
    pub(super) word_count: usize,
    pub(super) per_word: usize,
}

/// Dimensions and outermost tile sizes shared by both tiling and untiling launches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RelayoutGeometry {
    /// Leading batch dims ahead of the named dimensions (Arrival Usage).
    pub(super) batches: Vec<usize>,
    /// Named dimensions and their extents, walked in order (Arrival Usage).
    pub(super) extents: Vec<(Dimension, usize)>,
    /// Outermost stored tile extent along each named dimension, walked in order (Arrival Usage).
    pub(super) tiles: Vec<(Dimension, usize)>,
}

impl StoredLayoutSpec {
    pub(super) fn new(
        shape: &[usize],
        dimensions: &[Dimension],
        dtype: ElemType,
        packed: Option<Field>,
        storage: &StoragePartitioning,
        context: &str,
    ) -> Result<Self, StorageError> {
        let refused = |why: String| StorageError::InvalidLayout(format!("{context}: {why}"));
        if dimensions.is_empty() {
            return Err(refused(
                "a storage-tiled tensor names at least one dimension".to_string(),
            ));
        }
        if has_duplicate_dimension(dimensions) {
            return Err(refused(
                "each named dimension of a storage-tiled tensor must be unique".to_string(),
            ));
        }
        let rank = shape.len();
        let Some(batches) = rank.checked_sub(dimensions.len()) else {
            return Err(refused(format!(
                "a shape of {rank} dims is stated over {} dimensions",
                dimensions.len()
            )));
        };
        let values: Vec<(Dimension, usize)> = dimensions
            .iter()
            .copied()
            .zip(shape[batches..].iter().copied())
            .collect();
        let (per_word, words_storage) =
            unpack_word_storage(dimensions, dtype, packed, storage, &refused)?;
        let word_extents = compute_word_extents(&values, per_word)?;
        let in_values = storage
            .physical(&values)
            .map_err(|why| refused(why.to_string()))?;
        let in_words = words_storage
            .physical(&word_extents)
            .map_err(|why| refused(why.to_string()))?;
        let batch_dims: Vec<usize> = shape[..batches].to_vec();
        let values_meta =
            build_batched_metadata(&in_values, &batch_dims, dimensions.len(), &refused)?;
        let words_meta =
            build_batched_metadata(&in_words, &batch_dims, dimensions.len(), &refused)?;
        let tiles = outermost_tiles(&word_extents, &words_storage);
        let batch_product = checked_product(&batch_dims)
            .ok_or_else(|| refused("batch element count overflows usize".to_string()))?;
        let word_count = padded_len(&in_words)
            .checked_mul(batch_product)
            .ok_or_else(|| refused("storage element count overflows usize".to_string()))?;
        Ok(Self {
            values: values_meta,
            words: words_meta,
            geometry: RelayoutGeometry {
                batches: batch_dims,
                extents: word_extents,
                tiles,
            },
            word_count,
            per_word,
        })
    }
}

impl RelayoutGeometry {
    /// Derives the logical shape and relayout geometry for untiling a plain storage-tiled source.
    pub(super) fn untiling(
        src: &TensorBinding,
        dtype: ElemType,
    ) -> Result<(Vec<usize>, Self), StorageError> {
        let refused = |why: String| StorageError::InvalidLayout(format!("untile: {why}"));
        if !src.tiling.is_tiled() {
            return Err(refused("the source is not storage-tiled".to_string()));
        }
        let metadata = Metadata::new(src.shape.clone(), src.strides.clone())
            .with_tiling(src.tiling)
            .map_err(|e| refused(format!("{e:?}")))?;
        let logical = metadata
            .logical_shape()
            .map_err(|e| refused(format!("{e:?}")))?;
        // Packed tiled handles store values-space shape with u32 dtype, so their required byte span
        // exceeds the backing buffer's actual used bytes by `per_word`.
        check_backing_span(src, dtype, &refused)?;
        let dims = src.tiling.physical_dims(logical.len());
        let batches = (0..dims.len())
            .take_while(|&dim| dims[dim].as_slice() == [dim])
            .count();
        let extents = (batches..logical.len())
            .map(|d| (Dimension(d as u8), logical[d]))
            .collect();
        let tiles = (batches..logical.len())
            .map(|d| {
                let grid_extent = src.shape[dims[d][0]];
                let tile = match grid_extent {
                    0 => 0,
                    grid => logical[d] / grid,
                };
                (Dimension(d as u8), tile)
            })
            .collect();
        let geometry = Self {
            batches: logical[..batches].to_vec(),
            extents,
            tiles,
        };
        Ok((logical.to_vec(), geometry))
    }
}

fn has_duplicate_dimension(dimensions: &[Dimension]) -> bool {
    dimensions
        .iter()
        .enumerate()
        .any(|(i, dim)| dimensions[i + 1..].contains(dim))
}

fn unpack_word_storage(
    dimensions: &[Dimension],
    dtype: ElemType,
    packed: Option<Field>,
    storage: &StoragePartitioning,
    refused: &impl Fn(String) -> StorageError,
) -> Result<(usize, StoragePartitioning), StorageError> {
    let Some(field) = packed else {
        return Ok((1, storage.clone()));
    };
    let packed_dimension = *dimensions
        .last()
        .expect("dimensions checked non-empty before unpack_word_storage");
    if dtype != u32::elem_type_native() {
        return Err(refused(format!(
            "a {field:?} tensor is stored in u32 words, not {dtype:?}"
        )));
    }
    let per_word = field.per_word();
    if storage.tiles().first() != Some(&(packed_dimension, per_word)) {
        return Err(refused(format!(
            "a {field:?} word is {per_word} values along {packed_dimension:?}, so it is \
             the finest stored tile; the statement starts with {:?}",
            storage.tiles().first()
        )));
    }
    let words = StorageLevels::new(&storage.tiles()[1..]).grid(storage.order());
    let words = match storage.stagger() {
        Some((stagger, along)) => {
            let word_stagger = stagger.over(u32::BITS as usize).ok_or_else(|| {
                refused("stagger transaction bits must be a multiple of 32-bit words".to_string())
            })?;
            words.staggered(word_stagger, along)
        }
        None => words,
    };
    Ok((per_word, words))
}

fn compute_word_extents(
    values: &[(Dimension, usize)],
    per_word: usize,
) -> Result<Vec<(Dimension, usize)>, StorageError> {
    let last_index = values.len() - 1;
    values
        .iter()
        .enumerate()
        .map(|(index, &(dimension, extent))| match index == last_index {
            true => {
                if !extent.is_multiple_of(per_word) {
                    return Err(StorageError::InvalidLayout(format!(
                        "packed extent {extent} is not a multiple of {per_word} values per word"
                    )));
                }
                Ok((dimension, extent / per_word))
            }
            false => Ok((dimension, extent)),
        })
        .collect()
}

fn build_batched_metadata(
    stored: &Geometry,
    batch_dims: &[usize],
    named_count: usize,
    refused: &impl Fn(String) -> StorageError,
) -> Result<Metadata, StorageError> {
    let batches = batch_dims.len();
    let mut run = padded_len(stored);
    let mut strides = vec![0; batches];
    for (b, &extent) in batch_dims.iter().enumerate().rev() {
        strides[b] = run;
        run = run
            .checked_mul(extent)
            .ok_or_else(|| refused("batched stride overflows usize".to_string()))?;
    }
    let shape: Vec<usize> = batch_dims.iter().chain(stored.shape()).copied().collect();
    strides.extend_from_slice(stored.strides());
    let ahead = (0..batches).map(|batch| vec![batch]);
    let named = stored.tiling().physical_dims(named_count);
    let named = named
        .iter()
        .map(|dim| dim.iter().map(|&physical| batches + physical).collect());
    let dims: Vec<Vec<usize>> = ahead.chain(named).collect();
    let config = |e| refused(format!("{e:?}"));
    Metadata::new(Shape::from(shape), Strides::from(strides))
        .with_tiling(Tiling::from_physical_dims(&dims).map_err(config)?)
        .map_err(config)
}

fn outermost_tiles(
    word_extents: &[(Dimension, usize)],
    words_storage: &StoragePartitioning,
) -> Vec<(Dimension, usize)> {
    word_extents
        .iter()
        .map(|&(dimension, _)| {
            let tile: usize = words_storage
                .tiles()
                .iter()
                .filter(|&&(a, _)| a == dimension)
                .map(|&(_, count)| count)
                .product();
            (dimension, tile)
        })
        .collect()
}

fn check_backing_span(
    src: &TensorBinding,
    dtype: ElemType,
    refused: &impl Fn(String) -> StorageError,
) -> Result<(), StorageError> {
    if src.shape.contains(&0) {
        return Ok(());
    }
    let max_offset = src
        .shape
        .iter()
        .zip(src.strides.iter())
        .try_fold(0u64, |acc, (&extent, &stride)| {
            let step = u64::try_from(extent - 1)
                .ok()?
                .checked_mul(u64::try_from(stride).ok()?)?;
            acc.checked_add(step)
        })
        .and_then(|offset| offset.checked_add(1))
        .and_then(|elems| elems.checked_mul(dtype.size() as u64))
        .ok_or_else(|| refused("source span overflows u64 bytes".to_string()))?;
    if max_offset > src.handle.size_in_used() {
        return Err(refused(format!(
            "source metadata addresses {max_offset} bytes of {dtype:?} but buffer holds {} bytes \
             (packed tiled tensors cannot be untiled directly)",
            src.handle.size_in_used()
        )));
    }
    Ok(())
}

fn checked_product(dims: &[usize]) -> Option<usize> {
    dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
}

/// Elements one buffer stored as `stored` takes, its padding included.
fn padded_len(stored: &Geometry) -> usize {
    if stored.shape().contains(&0) {
        return 0;
    }
    stored
        .shape()
        .iter()
        .zip(stored.strides())
        .map(|(&extent, &stride)| extent * stride)
        .max()
        .unwrap_or(1)
}
