//! Helpers for building TMA (Tensor Memory Accelerator) descriptors.

use std::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::TensorMapMeta;
pub use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides, Tiling, shape, strides};

use cubecl::tile::launch::TmaLanding;

use crate::{MatrixLayout, TMA_ALIGNMENT_BYTES};

/// Defines the non-contiguous stride alignment in terms of powers of two
pub fn stride_align_bits(strides: &[usize], layout: &MatrixLayout, dtype: &ElemType) -> u32 {
    let exclude_dim = match layout {
        MatrixLayout::RowMajor => strides.len() - 1,
        MatrixLayout::ColMajor => strides.len() - 2,
    };
    strides
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != exclude_dim)
        .map(|(_, it)| (*it * dtype.size_bits()) / 8)
        .map(|it| it.trailing_zeros())
        .min()
        .unwrap_or(31)
}

/// Requests TF32 rounding when loading F32 storage through TMA.
/// Use the resolved type directly when F32 precision must be preserved.
pub fn remap_storage_for_tma(ty: ElemType) -> ElemType {
    if ty == f32::elem_type_native() {
        tf32::elem_type_native()
    } else {
        ty
    }
}

/// TMA assumes the last stride is contiguous and discards it. For ColMajor inputs we therefore
/// swap the inner two dims so the contiguous one ends up last. The tensor's own metadata stays
/// in its original layout: only the TMA descriptor sees the transposed form.
///
/// `shape` and `strides` may have different ranks (the matmul builder constructs them
/// transiently mismatched and aligns them afterwards). Each is swapped on its own inner pair.
///
/// Returns `true` if a swap occurred.
pub fn transpose_inner_for_tma(
    shape: &mut Shape,
    strides: &mut Strides,
    layout: MatrixLayout,
) -> bool {
    if matches!(layout, MatrixLayout::ColMajor) {
        let s_rank = shape.num_dims();
        let t_rank = strides.rank();
        shape.swap(s_rank - 1, s_rank - 2);
        strides.swap(t_rank - 1, t_rank - 2);
        true
    } else {
        false
    }
}

/// One matmul-style operand's tiled tensor map. Collapses the binding to the 3-D
/// `(batch, rows, cols)` the descriptor expects, swaps the inner pair for a col-major
/// operand (TMA discards the last stride) and keeps the batch stride outermost.
/// `box_shape` is the box one bulk copy moves, in logical `(rows, cols)`; it rides the
/// same swap. Returns the arg plus whether the swap occurred.
///
/// F32 storage requests TF32 rounding. Use [`tma_operand_typed`] to pass an
/// already resolved descriptor type without this conversion.
pub fn tma_operand(
    binding: TensorBinding,
    batches: usize,
    layout: MatrixLayout,
    box_shape: (usize, usize),
    storage_ty: ElemType,
    swizzle: TensorMapSwizzle,
) -> (TensorMapArg<Tiled>, bool) {
    tma_operand_typed(
        binding,
        batches,
        layout,
        box_shape,
        remap_storage_for_tma(storage_ty),
        swizzle,
    )
}

/// [`tma_operand`] for a bulk-store target: the descriptor keeps `storage_ty` as it is, since a
/// tf32 descriptor rounds an f32 value to tf32 on its way out.
pub fn tma_store_operand(
    binding: TensorBinding,
    batches: usize,
    layout: MatrixLayout,
    box_shape: (usize, usize),
    storage_ty: ElemType,
    swizzle: TensorMapSwizzle,
) -> (TensorMapArg<Tiled>, bool) {
    tma_operand_typed(binding, batches, layout, box_shape, storage_ty, swizzle)
}

/// [`tma_operand`] with an already resolved descriptor type. In particular, F32
/// stays F32; callers that selected TF32 must pass TF32 explicitly.
pub fn tma_operand_typed(
    binding: TensorBinding,
    batches: usize,
    layout: MatrixLayout,
    box_shape: (usize, usize),
    elem_ty: ElemType,
    swizzle: TensorMapSwizzle,
) -> (TensorMapArg<Tiled>, bool) {
    let rank = binding.shape.len();
    let mut shape = shape![batches, binding.shape[rank - 2], binding.shape[rank - 1]];
    let mut strides: Strides = if rank > 2 {
        binding.strides[rank - 3..].into()
    } else {
        strides![binding.strides[0], binding.strides[1]]
    };
    let transposed = transpose_inner_for_tma(&mut shape, &mut strides, layout);
    align_single_row_stride(&shape, &mut strides, elem_ty);
    // Re-insert the batch stride after the (possible) swap so it stays outermost.
    if strides.len() == 2 {
        let stride = strides[0];
        strides.insert(0, stride);
    }

    let (box_rows, box_cols) = box_shape;
    let tile_size = match transposed {
        true => shape![1, box_cols, box_rows],
        false => shape![1, box_rows, box_cols],
    };
    let meta = tma_meta_tiled(Metadata::new(shape, strides), tile_size, elem_ty, swizzle);
    let arg = TensorMapArg {
        tensor: binding.into_tensor_arg(),
        metadata: meta,
        _kind: PhantomData,
    };
    (arg, transposed)
}

/// Rounds the unreachable outer stride of a single-row TMA descriptor up to 16-byte alignment.
///
/// # Assumptions
///
/// - `shape` has rank 3 (`[batches, rows, cols]`) and `strides` has length 2 or 3.
fn align_single_row_stride(shape: &Shape, strides: &mut Strides, elem_ty: ElemType) {
    if shape[1] != 1 {
        return;
    }
    let align = TMA_ALIGNMENT_BYTES.div_ceil(elem_ty.size().max(1)).max(1);
    let index = strides.len() - 2;
    strides[index] = strides[index].max(shape[2]).max(1).next_multiple_of(align);
}

/// A storage-tiled operand's tensor map, its box `box_shape` landing as `landing` says.
/// `binding` is the operand as stored, `[.., R/tr, C/tc, tr, tc]`, its storage tile the
/// innermost pair. Where [`tma_operand`] collapses a binding to the descriptor's
/// `(batch, rows, cols)` and may swap the inner pair, this one keeps the stored rank: the tile is
/// stored a row at a time, so there is nothing to transpose.
///
/// A tiling's finer levels that the copy engine has no use for, such as a vector read inside a
/// storage tile, `[.., R/tr, C/tc, tr, tc/w, w]`, are merged first wherever they lie contiguous
/// ([`merged_contiguous_fragments`]): the descriptor sees the storage tile alone, and stays within
/// the five dims the engine takes.
///
/// - [`TmaLanding::Tiles`]: the descriptor is the binding as it is, and the box is one whole
///   storage tile, one contiguous run.
/// - [`TmaLanding::Rows`]: the descriptor is the binding as `[R/tr, tr, C/tc, tc]`, the tiles' rows
///   nested inside the tiles' columns, and a box of whole tiles both ways lands its rows one after
///   another, each a run of its tiles' rows, as a row-major operand's box would land them.
///
/// F32 storage requests TF32 rounding. Use [`tma_operand_tiled_typed`] to pass an
/// already resolved descriptor type without this conversion.
///
/// # Panics
///
/// A binding whose tile is not stored a row at a time, or lists its dims otherwise: the descriptor
/// takes the innermost dim to step by one and each row to follow the last, so any other tile would
/// load in silence as the wrong values. Under [`TmaLanding::Tiles`], a box that is not the binding's tile; under
/// [`TmaLanding::Rows`], a binding with batch dims or a box that is not whole tiles along its
/// rows, which would land part of a tile's rows, nor whole tiles or a part dividing one along its
/// columns. The routine's own checks refuse these first.
pub fn tma_operand_tiled(
    binding: TensorBinding,
    box_shape: (usize, usize),
    landing: TmaLanding,
    storage_ty: ElemType,
    swizzle: TensorMapSwizzle,
) -> TensorMapArg<Tiled> {
    tma_operand_tiled_typed(
        binding,
        box_shape,
        landing,
        remap_storage_for_tma(storage_ty),
        swizzle,
    )
}

/// [`tma_operand_tiled`] with an already resolved descriptor type, without
/// automatically converting F32 to TF32.
///
/// # Panics
///
/// Has the same layout requirements as [`tma_operand_tiled`].
pub fn tma_operand_tiled_typed(
    binding: TensorBinding,
    box_shape: (usize, usize),
    landing: TmaLanding,
    elem_ty: ElemType,
    swizzle: TensorMapSwizzle,
) -> TensorMapArg<Tiled> {
    let binding = merged_contiguous_fragments(binding);
    let rank = binding.shape.len();
    let tile = (binding.shape[rank - 2], binding.shape[rank - 1]);
    let inner = (binding.strides[rank - 2], binding.strides[rank - 1]);
    let one_level = [&vec![1; rank.saturating_sub(4)][..], &[2, 2]].concat();
    assert!(
        !binding.tiling.is_tiled() || Tiling::new(&one_level) == Ok(binding.tiling),
        "tma_operand_tiled: a box is over [.., R/tr, C/tc, tr, tc], which {:?} does not list",
        binding.tiling
    );
    assert_eq!(
        inner,
        (tile.1, 1),
        "tma_operand_tiled: a box is one contiguous run only for a tile stored a row at a time, \
         which steps ({}, 1); this one steps {inner:?}",
        tile.1
    );
    let (metadata, box_dims) = match landing {
        TmaLanding::Tiles => {
            assert_eq!(
                box_shape, tile,
                "tma_operand_tiled: the binding is stored in {tile:?} tiles, not the {box_shape:?} \
                 asked for"
            );
            // Unit on every outer dim, the whole tile on the inner pair.
            let mut dims = vec![1usize; rank];
            dims[rank - 2] = tile.0;
            dims[rank - 1] = tile.1;
            let metadata = Metadata::new(binding.shape.clone(), binding.strides.clone());
            (metadata, Shape::from(dims))
        }
        TmaLanding::Rows => {
            assert_eq!(
                rank, 4,
                "tma_operand_tiled: a box landing in rows is over (R/tr, C/tc, tr, tc), unbatched"
            );
            let (box_rows, box_cols) = box_shape;
            // Along its columns a box is whole tiles, or a part of one tile's run dividing it.
            let (tiles_across, run) = match box_cols.is_multiple_of(tile.1) {
                true => (box_cols / tile.1, tile.1),
                false => (1, box_cols),
            };
            assert!(
                box_rows.is_multiple_of(tile.0) && tile.1.is_multiple_of(run),
                "tma_operand_tiled: a box of {box_shape:?} is not whole {tile:?} tiles along its \
                 rows, and whole tiles or a part dividing one along its columns"
            );
            let (shape, strides) = (&binding.shape, &binding.strides);
            let metadata = Metadata::new(
                shape![shape[0], shape[2], shape[1], shape[3]],
                strides![strides[0], strides[2], strides[1], strides[3]],
            );
            let box_dims = shape![box_rows / tile.0, tile.0, tiles_across, run];
            (metadata, box_dims)
        }
    };
    let meta = tma_meta_tiled(metadata, box_dims, elem_ty, swizzle);
    TensorMapArg {
        tensor: binding.into_tensor_arg(),
        metadata: meta,
        _kind: PhantomData,
    }
}

/// A descriptor over block scales laid row by row in tiles, `binding` their `u32` words as
/// [`TileOrder::scale_words_in_tiles`](crate::layout::tile_order::TileOrder::scale_words_in_tiles)
/// states them, `[strips, k_tiles, tile_words]`: a box of `box_strips` strips one tile deep, each
/// tile's words whole. A tile's words are one dense run, so the box's innermost run is a whole
/// tile's scales (64 bytes for NVFP4's `128 × 8` tile), where a box over scales in rows would be
/// one row's few bytes, under the 16 a descriptor's innermost run takes.
///
/// # Panics
///
/// On a binding that is not three dims stepping their tiles' words one at a time.
pub fn tma_scale_words_in_tiles(binding: TensorBinding, box_strips: usize) -> TensorMapArg<Tiled> {
    let (shape, strides) = (&binding.shape, &binding.strides);
    assert!(
        shape.len() == 3 && strides[2] == 1 && strides[1] == shape[2],
        "tma_scale_words_in_tiles: scale words over [strips, k_tiles, tile_words], each tile one \
         run, not shape {shape:?} strides {strides:?}"
    );
    let metadata = Metadata::new(shape.clone(), strides.clone());
    let box_dims = shape![box_strips, 1, shape[2]];
    let meta = tma_meta_tiled(
        metadata,
        box_dims,
        u32::elem_type_native(),
        TensorMapSwizzle::None,
    );
    TensorMapArg {
        tensor: binding.into_tensor_arg(),
        metadata: meta,
        _kind: PhantomData,
    }
}

/// `binding` with each two adjacent physical dims that are fragments of one logical dim and lie
/// contiguous merged into one, its tiling a fragment fewer for each: a level a reader has to find
/// whole, a vector read inside a storage tile say, that a copy of whole tiles does not need.
///
/// The finer of the two is the next of its logical dim's fragments ([`Tiling`]), listed right
/// after it. Fragments of different logical dims are never merged, contiguous or not: the tiles'
/// grid and the tile itself stay apart.
///
/// # Panics
///
/// A tiling that does not fit the binding's rank.
pub fn merged_contiguous_fragments(binding: TensorBinding) -> TensorBinding {
    let rank = binding.shape.len();
    let logical_rank = binding.tiling.logical_rank(rank).unwrap_or_else(|err| {
        panic!("merged_contiguous_fragments: the binding's tiling does not fit it: {err:?}")
    });
    let dims = binding.tiling.physical_dims(logical_rank);
    let mut dims: Vec<Vec<usize>> = dims.into_iter().map(|dim| dim.to_vec()).collect();
    let mut shape = binding.shape.to_vec();
    let mut strides = binding.strides.to_vec();
    for inner in (1..rank).rev() {
        let outer = inner - 1;
        let contiguous = strides[outer] == shape[inner] * strides[inner];
        // Where in its logical dim's fragments the inner one follows the outer.
        let merged = dims.iter_mut().filter(|_| contiguous).find_map(|dim| {
            let at = dim.windows(2).position(|pair| pair == [outer, inner])?;
            Some(dim.remove(at + 1))
        });
        if merged.is_some() {
            merge_into_outer(&mut shape, &mut strides, &mut dims, inner);
        }
    }
    TensorBinding {
        shape: Shape::from(shape),
        strides: Strides::new(&strides),
        tiling: Tiling::from_physical_dims(&dims).expect("a merge only takes fragments away"),
        ..binding
    }
}

/// Physical dim `inner` of `shape` at `strides` taken into the one before it, which it continues,
/// and every later physical dim of `dims` numbered one lower.
fn merge_into_outer(
    shape: &mut Vec<usize>,
    strides: &mut Vec<usize>,
    dims: &mut [Vec<usize>],
    inner: usize,
) {
    let outer = inner - 1;
    shape[outer] *= shape.remove(inner);
    strides[outer] = strides.remove(inner);
    dims.iter_mut()
        .flatten()
        .filter(|physical| **physical > inner)
        .for_each(|physical| *physical -= 1);
}

/// Bytes one row of a box spans in shared memory under `swizzle`: the swizzle's span, which a
/// shorter row is padded to, or `None` where the box is not swizzled and lands as it is.
pub fn swizzle_span_bytes(swizzle: TensorMapSwizzle) -> Option<usize> {
    match swizzle {
        TensorMapSwizzle::B32 => Some(32),
        TensorMapSwizzle::B64 => Some(64),
        TensorMapSwizzle::B128 => Some(128),
        _ => None,
    }
}

/// Build a tiled [`TensorMapMeta`] with the defaults shared by every current call site
/// (no interleave, no prefetch, OOB-fill = zero, elem_stride = `[1; rank]`).
pub fn tma_meta_tiled(
    metadata: Metadata,
    tile_size: Shape,
    elem_ty: ElemType,
    swizzle: TensorMapSwizzle,
) -> TensorMapMeta {
    let rank = metadata.rank();
    TensorMapMeta {
        format: TensorMapFormat::Tiled(TiledArgs { tile_size }),
        metadata,
        elem_stride: Strides::new(&vec![1; rank]),
        interleave: TensorMapInterleave::None,
        swizzle,
        prefetch: TensorMapPrefetch::None,
        oob_fill: OobFill::Zero,
        elem_ty,
    }
}

#[cfg(test)]
mod tests {
    use cubecl::zspace::Tiling;

    use super::*;

    /// A weight tiled to a 32x64 stage: `[256, 512]` stored as `[8, 8, 32, 64]`.
    fn tiled() -> TensorBinding {
        let client = cubecl::test_device().client();
        let shape = shape![8, 8, 32, 64];
        let strides = strides![64 * 32 * 8, 64 * 32, 64, 1];
        TensorBinding {
            handle: client.empty(256 * 512 * 4).binding(),
            strides,
            shape,
            tiling: Tiling::new(&[2, 2]).unwrap(),
        }
    }

    #[test]
    fn typed_descriptors_preserve_f32_and_explicit_tf32() {
        let binding = tiled();
        for elem in [f32::elem_type_native(), tf32::elem_type_native()] {
            let arg = tma_operand_tiled_typed(
                binding.clone(),
                (32, 64),
                TmaLanding::Tiles,
                elem,
                TensorMapSwizzle::None,
            );
            assert_eq!(arg.metadata.elem_ty, elem);

            let mut plain = binding.clone();
            plain.tiling = Tiling::UNTILED;
            let (arg, _) = tma_operand_typed(
                plain,
                64,
                MatrixLayout::RowMajor,
                (32, 64),
                elem,
                TensorMapSwizzle::None,
            );
            assert_eq!(arg.metadata.elem_ty, elem);
        }
    }

    #[test]
    fn a_stored_descriptor_keeps_the_rank_and_boxes_one_storage_tile() {
        let arg = tma_operand_tiled(
            tiled(),
            (32, 64),
            TmaLanding::Tiles,
            f32::elem_type_native(),
            TensorMapSwizzle::None,
        );
        // The descriptor is the buffer as it is stored, not collapsed to (batch, row, col).
        assert_eq!(&arg.metadata.metadata.shape()[..], &[8, 8, 32, 64]);
        assert_eq!(
            &arg.metadata.metadata.strides()[..],
            &[64 * 32 * 8, 64 * 32, 64, 1]
        );
        // One box is one storage tile: unit outside, the whole tile on the inner pair, which is
        // the fastest-varying pair, so the box is one contiguous run.
        let TensorMapFormat::Tiled(TiledArgs { tile_size }) = &arg.metadata.format else {
            panic!("expected a tiled tensor map");
        };
        assert_eq!(&tile_size[..], &[1, 1, 32, 64]);
    }

    #[test]
    fn a_descriptor_landing_in_rows_nests_the_tiles_rows_inside_their_columns() {
        let arg = tma_operand_tiled(
            tiled(),
            (64, 128),
            TmaLanding::Rows,
            f32::elem_type_native(),
            TensorMapSwizzle::None,
        );
        // `[R/tr, C/tc, tr, tc]` restated as `[R/tr, tr, C/tc, tc]`: the same memory.
        assert_eq!(&arg.metadata.metadata.shape()[..], &[8, 32, 8, 64]);
        assert_eq!(
            &arg.metadata.metadata.strides()[..],
            &[64 * 32 * 8, 64, 64 * 32, 1]
        );
        // Two tiles down, two across, each whole.
        let TensorMapFormat::Tiled(TiledArgs { tile_size }) = &arg.metadata.format else {
            panic!("expected a tiled tensor map");
        };
        assert_eq!(&tile_size[..], &[2, 32, 2, 64]);
    }

    /// [`tiled`] with a read width of four along each tile's rows: `[8, 8, 32, 16, 4]`, `n` in
    /// three fragments.
    fn tiled_with_a_read_width() -> TensorBinding {
        let mut binding = tiled();
        binding.shape = shape![8, 8, 32, 16, 4];
        binding.strides = strides![64 * 32 * 8, 64 * 32, 64, 4, 1];
        binding.tiling = Tiling::new(&[2, 3]).unwrap();
        binding
    }

    #[test]
    fn a_read_width_inside_the_tile_merges_into_its_rows() {
        let merged = merged_contiguous_fragments(tiled_with_a_read_width());
        assert_eq!(&merged.shape[..], &[8, 8, 32, 64]);
        assert_eq!(&merged.strides[..], &[64 * 32 * 8, 64 * 32, 64, 1]);
        assert_eq!(merged.tiling, Tiling::new(&[2, 2]).unwrap());
    }

    #[test]
    fn the_tiles_grid_and_the_tile_stay_apart() {
        // `n/tc` and `tr` lie contiguous, but are fragments of different dims.
        let merged = merged_contiguous_fragments(tiled());
        assert_eq!(&merged.shape[..], &[8, 8, 32, 64]);
        assert_eq!(merged.tiling, Tiling::new(&[2, 2]).unwrap());
    }

    /// `[m, k]` listed `[m/32, k/64, k%64/4, m%32, k%4]`: the two finest pieces of `k` are not
    /// listed one after the other, and what is listed after `k/64` is its next piece.
    #[test]
    fn pieces_listed_apart_stay_and_pieces_listed_together_merge() {
        let mut binding = tiled();
        binding.shape = shape![8, 8, 16, 32, 4];
        binding.strides = strides![64 * 32 * 8, 64 * 32, 32 * 4, 4, 1];
        binding.tiling = Tiling::from_physical_dims(&[&[0, 3][..], &[1, 2, 4]]).unwrap();
        let merged = merged_contiguous_fragments(binding);
        assert_eq!(&merged.shape[..], &[8, 128, 32, 4]);
        assert_eq!(merged.tiling, Tiling::new(&[2, 2]).unwrap());
    }

    #[test]
    fn a_read_width_that_does_not_lie_contiguous_stays() {
        let mut binding = tiled_with_a_read_width();
        // Each read padded to eight elements: the reads are not one run.
        binding.strides = strides![128 * 32 * 8, 128 * 32, 128, 8, 1];
        let merged = merged_contiguous_fragments(binding);
        assert_eq!(&merged.shape[..], &[8, 8, 32, 16, 4]);
    }

    #[test]
    fn a_batched_tile_with_a_read_width_lands_in_five_dims() {
        let mut binding = tiled_with_a_read_width();
        // Two matrices: six physical dims, past the engine's five.
        binding.shape = shape![2, 8, 8, 32, 16, 4];
        binding.strides = strides![64 * 32 * 8 * 8, 64 * 32 * 8, 64 * 32, 64, 4, 1];
        binding.tiling = Tiling::new(&[1, 2, 3]).unwrap();
        let arg = tma_operand_tiled(
            binding,
            (32, 64),
            TmaLanding::Tiles,
            f32::elem_type_native(),
            TensorMapSwizzle::None,
        );
        assert_eq!(&arg.metadata.metadata.shape()[..], &[2, 8, 8, 32, 64]);
        let TensorMapFormat::Tiled(TiledArgs { tile_size }) = &arg.metadata.format else {
            panic!("expected a tiled tensor map");
        };
        assert_eq!(&tile_size[..], &[1, 1, 1, 32, 64]);
    }

    #[test]
    fn a_tile_with_a_read_width_lands_in_rows() {
        let arg = tma_operand_tiled(
            tiled_with_a_read_width(),
            (64, 128),
            TmaLanding::Rows,
            f32::elem_type_native(),
            TensorMapSwizzle::None,
        );
        // As [`tiled`] lands: the read width is gone before the rows are nested.
        assert_eq!(&arg.metadata.metadata.shape()[..], &[8, 32, 8, 64]);
        let TensorMapFormat::Tiled(TiledArgs { tile_size }) = &arg.metadata.format else {
            panic!("expected a tiled tensor map");
        };
        assert_eq!(&tile_size[..], &[2, 32, 2, 64]);
    }

    #[test]
    #[should_panic(expected = "stored in (32, 64) tiles, not the (64, 64) asked for")]
    fn a_stored_descriptor_refuses_a_tile_the_buffer_does_not_hold() {
        tma_operand_tiled(
            tiled(),
            (64, 64),
            TmaLanding::Tiles,
            f32::elem_type_native(),
            TensorMapSwizzle::None,
        );
    }

    #[test]
    fn single_row_descriptor_rounds_outer_stride_to_16_byte_alignment() {
        let mut binding = tiled();
        binding.shape = shape![1, 17];
        binding.strides = strides![1, 1];
        binding.tiling = Tiling::UNTILED;
        let (arg, _) = tma_operand_typed(
            binding,
            1,
            MatrixLayout::RowMajor,
            (1, 16),
            f32::elem_type_native(),
            TensorMapSwizzle::None,
        );
        assert_eq!(&arg.metadata.metadata.shape()[..], &[1, 1, 17]);
        assert_eq!(&arg.metadata.metadata.strides()[..], &[20, 20, 1]);
    }

    #[test]
    fn single_row_descriptor_keeps_already_aligned_pitched_stride() {
        let mut binding = tiled();
        binding.shape = shape![1, 17];
        binding.strides = strides![32, 1];
        binding.tiling = Tiling::UNTILED;
        let (arg, _) = tma_operand_typed(
            binding,
            1,
            MatrixLayout::RowMajor,
            (1, 16),
            f32::elem_type_native(),
            TensorMapSwizzle::None,
        );
        assert_eq!(&arg.metadata.metadata.shape()[..], &[1, 1, 17]);
        assert_eq!(&arg.metadata.metadata.strides()[..], &[32, 32, 1]);
    }
}
