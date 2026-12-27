//! Matmul-specific tile queries and storage relayout wrappers delegating to [`cubek_std::storage`].

use cubecl::{
    client::Client,
    ir::{ElemType, UIntKind},
    prelude::*,
    quant::scheme::QuantScheme,
    std::tensor::TensorHandle,
    tile::{Space, kind::Field, layout::Stagger},
    zspace::metadata::Metadata,
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::plane::{PlaneFragmentDecoding, PlaneFragmentMatmulMicrokernel};
use cubek_std::{
    Hardware,
    layout::{
        stored::Operand,
        tile_order::{TileOrder, TileWords},
    },
    matmul_dimensions::K,
    storage::{
        Dimension, Relayout, RelayoutStrategy, StorageLevels, StoragePartitioning, StoredLayout,
        StoredValues,
    },
    value_element,
};

use crate::definition::MatmulSetupError;

/// The order a packed matrix's tiles lie in on `hw` ([`TileWords`]), which its writer stores and
/// every reader binds: row by row where a reader takes a row's run whole, the TMA engine filling
/// a stage or a tensor-core plane decoding each code of one once
/// ([`PlaneFragmentMatmulMicrokernel::decoding_on`]); block by block everywhere else, where
/// software reads the tile a load at a time and a load is then a block of several rows.
pub fn tile_words(hw: &Hardware) -> TileWords {
    match (
        hw.bulk_tensor_copy(),
        PlaneFragmentMatmulMicrokernel::decoding_on(hw),
    ) {
        (true, _) | (false, PlaneFragmentDecoding::EachCodeOnce) => TileWords::RowByRow,
        (false, PlaneFragmentDecoding::EachCodeRepeated | PlaneFragmentDecoding::Unoffered) => {
            TileWords::BlockByBlock
        }
    }
}

/// The tile order a writer lays a matrix of `(k, rows)` values packed under `scheme` in on `hw`,
/// in `tile`: the order the device's readers take ([`tile_words`]), where the tile holds it
/// ([`TileOrder::laid`]), its strips of tiles an odd number of the device's transactions apart
/// where that pads them ([`TileOrder::staggered`], [`TileOrder::for_matrix`]). Readers read it
/// back off the matrix ([`TileOrder::of_matrix`]), never off a device. `None` for a scheme tile
/// order does not store, or a tile not whole blocks of `k`.
pub fn tile_order_on(
    hw: &Hardware,
    scheme: &QuantScheme,
    tile: (usize, usize),
    (k, rows): (usize, usize),
) -> Option<TileOrder> {
    let order = TileOrder::laid(scheme, tile_words(hw), tile)?;
    let transaction = Stagger::new(
        hw.transaction_bytes() * u8::BITS as usize,
        u8::BITS as usize,
    )
    .expect("a byte divides a transaction");
    Some(order.staggered(transaction).for_matrix(k, rows))
}

/// The tile a load stores matmul input `input` in on `hw`, over the input's two dimensions: the
/// step a product against it takes under the largest instruction `hw` offers
/// ([`MatmulOperand::stored_region`]), the other input contracted at `contracted`.
///
/// `None` where no tile is worth storing: no instruction contracts the input on `hw`; codes under
/// a scheme tile order does not store ([`TileOrder::stores`]); or elements on a device whose TMA
/// engine fills the stages, which the fastest float routine fills from rows.
///
/// The tile does not depend on the matrix's extents: a caller stores the input in it where it
/// divides them.
pub fn stored_tile(
    hw: &Hardware,
    input: MatmulOperand,
    values: StoredValues,
    contracted: ElemType,
) -> Option<Space> {
    let (operand, element) = match values {
        StoredValues::Packed(scheme) => {
            if !TileOrder::stores(&scheme) {
                return None;
            }
            let operand = Operand::of_scheme(&scheme, K, input.dimensions())?;
            (operand, value_element(scheme.value)?)
        }
        StoredValues::Elements(_) if hw.bulk_tensor_copy() => return None,
        StoredValues::Elements(element) => (Operand::plain(), element),
    };
    let region = input.stored_region(hw, operand, element, contracted)?;
    Some(Space::new(
        &input
            .dimensions()
            .map(|dimension| (dimension, region.along(dimension))),
    ))
}

/// The tile a load stores matmul input `input` of `k_extent` contracted values in on `hw`, over
/// the input's two dimensions: [`stored_tile`] where it divides `k_extent`, or, for packed codes
/// stored [`TileWords::RowByRow`], the largest power-of-two halving of its contraction edge that
/// divides `k_extent`, stays whole scale blocks, and holds a single device word load within one
/// row.
///
/// # Guarantees
///
/// - Returns `None` whenever [`stored_tile`] returns `None`.
/// - Returns [`stored_tile`] unchanged for float elements, for [`TileWords::BlockByBlock`]
///   devices, whenever [`stored_tile`]'s contraction edge already divides `k_extent`, or when no
///   valid halving divides `k_extent`.
/// - When a halved contraction edge is returned, it divides `k_extent`, is a multiple of the
///   scheme's contraction scale block size, and holds at least one device `u32` load within a
///   single row of the tile.
pub fn stored_tile_for_k(
    hw: &Hardware,
    input: MatmulOperand,
    values: StoredValues,
    contracted: ElemType,
    k_extent: usize,
) -> Option<Space> {
    let preferred = stored_tile(hw, input, values, contracted)?;
    let StoredValues::Packed(scheme) = values else {
        return Some(preferred);
    };
    Some(fit_packed_tile_to_k(
        hw, input, &scheme, preferred, k_extent,
    ))
}

/// Halving divisor applied to a `RowByRow` packed tile's contraction edge when the preferred
/// tile does not divide the matrix's contraction extent.
const TILE_K_HALVING_FACTOR: usize = 2;

/// Packed storage word element type used to size one device load along `K`.
const PACKED_WORD_ELEM: ElemType = ElemType::UInt(UIntKind::U32);

/// Fits a packed operand's preferred storage tile to contraction extent `k_extent` by halving its
/// `K` edge under [`TileWords::RowByRow`] when the preferred edge does not divide `k_extent`.
fn fit_packed_tile_to_k(
    hw: &Hardware,
    input: MatmulOperand,
    scheme: &QuantScheme,
    preferred: Space,
    k_extent: usize,
) -> Space {
    let preferred_k = preferred.extent(K);
    let fitted_k = (!k_extent.is_multiple_of(preferred_k) && tile_words(hw) == TileWords::RowByRow)
        .then(|| packed_k_block(scheme, input))
        .flatten()
        .and_then(|block| {
            let values_per_load = hw.load_values(PACKED_WORD_ELEM) * scheme.num_quants();
            halved_row_by_row_tile_k(preferred_k, k_extent, block, values_per_load)
        });
    match fitted_k {
        Some(tile_k) => tile_with_k(input, &preferred, tile_k),
        None => preferred,
    }
}

/// Scale block extent of `scheme` along `K` when `input` packs down `K`.
fn packed_k_block(scheme: &QuantScheme, input: MatmulOperand) -> Option<usize> {
    Operand::of_scheme(scheme, K, input.dimensions())?.scale(K)
}

/// Largest power-of-two halving of `preferred_k` that divides `k_extent`, stays a multiple of
/// `block`, and holds at least `values_per_load` values in one tile row; `None` if none fits.
fn halved_row_by_row_tile_k(
    preferred_k: usize,
    k_extent: usize,
    block: usize,
    values_per_load: usize,
) -> Option<usize> {
    let min_k = block.max(values_per_load);
    let mut tile_k = preferred_k;
    while tile_k.is_multiple_of(TILE_K_HALVING_FACTOR) {
        tile_k /= TILE_K_HALVING_FACTOR;
        if tile_k < min_k || !tile_k.is_multiple_of(block) {
            return None;
        }
        if k_extent.is_multiple_of(tile_k) {
            return Some(tile_k);
        }
    }
    None
}

/// Copies `tile` over `input`'s dimensions with its `K` edge replaced by `tile_k`.
fn tile_with_k(input: MatmulOperand, tile: &Space, tile_k: usize) -> Space {
    Space::new(&input.dimensions().map(|dimension| {
        let extent = match dimension == K {
            true => tile_k,
            false => tile.extent(dimension),
        };
        (dimension, extent)
    }))
}

/// How a matrix of `element` is stored on `client`'s device in `tile`, a tile over its rows and
/// its columns, `[(rows, extent), (columns, extent)]`, such as [`stored_tile`] gives. A tile's rows
/// lie one after another, each split at the widest read the device serves that the row holds
/// whole, and the tiles lie row-major. A reader takes a stated piece whole, so the matrix is
/// stored for the read it is read in.
pub fn matrix_storage(
    client: &Client,
    element: ElemType,
    [(rows, tile_rows), (columns, tile_columns)]: [(Dimension, usize); 2],
) -> StoragePartitioning {
    let read = client
        .io_optimized_vector_sizes(element.size())
        .filter(|&width| tile_columns.is_multiple_of(width))
        .max()
        .unwrap_or(1);
    // A piece of one is no piece: stated, it would be a dim of the buffer.
    let pieces: Vec<_> = [
        (columns, read),
        (columns, tile_columns / read),
        (rows, tile_rows),
    ]
    .into_iter()
    .filter(|&(_, count)| count > 1)
    .collect();
    StorageLevels::new(&pieces).grid(&[columns, rows])
}

/// How a tensor lies stored as a [`StoragePartitioning`] states, as [`empty`] allocates it: what
/// a caller placing it in a buffer it shares with other parts takes, as a packed tensor keeps its
/// words, scales and per-tensor scale in one.
#[derive(Debug, Clone)]
pub struct StoredStatement {
    /// Its metadata, stated in values as [`tile`]'s result is.
    pub values: Metadata,
    /// The elements of its `dtype` its buffer holds.
    pub elements: usize,
}

impl StoredStatement {
    /// A tensor of `shape` stored as `storage` states, `packed` and the units as [`empty`]'s.
    #[allow(clippy::result_large_err)]
    pub fn new(
        shape: &[usize],
        dimensions: &[Dimension],
        dtype: ElemType,
        packed: Option<Field>,
        storage: StoragePartitioning,
    ) -> Result<Self, MatmulSetupError> {
        let layout = StoredLayout::new(shape, dimensions, dtype, packed, storage)?;
        Ok(Self {
            values: layout.values,
            elements: layout.element_count,
        })
    }
}

/// A fresh storage-tiled tensor of `shape`, its trailing dims named by `dimensions`, stored as
/// `storage` states and as [`tile`] would store a tensor of that shape.
#[allow(clippy::result_large_err)]
pub fn empty(
    client: &Client,
    shape: &[usize],
    dimensions: &[Dimension],
    dtype: ElemType,
    packed: Option<Field>,
    storage: StoragePartitioning,
) -> Result<TensorHandle, MatmulSetupError> {
    Relayout::new(RelayoutStrategy::Heuristic)
        .allocate_empty(client, shape, dimensions, dtype, packed, storage)
        .map_err(Into::into)
}

/// Store a tensor as `storage` states, its trailing dims named by `dimensions`.
#[allow(clippy::result_large_err)]
pub fn tile(
    client: &Client,
    src: TensorBinding,
    dimensions: &[Dimension],
    dtype: ElemType,
    packed: Option<Field>,
    storage: StoragePartitioning,
) -> Result<TensorHandle, MatmulSetupError> {
    Relayout::new(RelayoutStrategy::Heuristic)
        .tile(client, src, dimensions, dtype, packed, storage)
        .map_err(Into::into)
}

/// Lay a storage-tiled tensor of plain values back out row-major into a newly allocated tensor.
#[allow(clippy::result_large_err)]
pub fn untile(
    client: &Client,
    src: TensorBinding,
    dtype: ElemType,
) -> Result<TensorHandle, MatmulSetupError> {
    Relayout::new(RelayoutStrategy::Heuristic)
        .untile(client, src, dtype)
        .map_err(Into::into)
}

/// Lay a storage-tiled tensor of plain values back out row-major into `dst`.
#[allow(clippy::result_large_err)]
pub fn untile_into(
    client: &Client,
    src: TensorBinding,
    dst: TensorBinding,
    dtype: ElemType,
) -> Result<(), MatmulSetupError> {
    Relayout::new(RelayoutStrategy::Heuristic)
        .untile_into(client, src, dst, dtype)
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::tile_words;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, EnumSet, FloatKind};
    use cubek_std::layout::tile_order::TileWords;
    use cubek_std::{Hardware, devices};

    /// The `16 × 8 × 16` mma the tensor-core plane decodes through.
    fn plane_fragment_mma() -> MmaConfig {
        let f16 = ElemType::Float(FloatKind::F16);
        MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 16,
        }
    }

    /// A device whose TMA engine fills stages, or whose tensor-core plane decodes, reads a row's
    /// run whole, so its tiles lie row by row; every other device reads them a load at a time,
    /// block by block.
    #[test]
    fn a_line_reader_keeps_its_tiles_line_by_line() {
        assert_eq!(tile_words(&devices::h100()), TileWords::RowByRow);
        assert_eq!(tile_words(&devices::rtx_pro_6000()), TileWords::RowByRow);
        let mut without_tma = devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [plane_fragment_mma()],
        );
        devices::features(&mut without_tma).tma = EnumSet::empty();
        assert_eq!(
            tile_words(&without_tma),
            TileWords::RowByRow,
            "a tensor-core plane without TMA"
        );
        for software in [
            devices::strix_halo(),
            devices::rdna_range(),
            devices::m2_pro(),
        ] {
            assert_eq!(tile_words(&software), TileWords::BlockByBlock);
        }
    }

    /// RDNA3's planes decode each code of a packed rhs repeated, so its matrices keep their tiles
    /// block by block, as written and as the Tune Key reads them off the matrix; RDNA4's decode
    /// each code once and lay theirs row by row.
    #[test]
    fn a_plane_decoding_each_code_repeated_keeps_its_tiles_block_by_block() {
        let rdna3 = devices::rdna3();
        assert_eq!(tile_words(&rdna3), TileWords::BlockByBlock);
        let scheme = cubek_std::layout::tile_order::nvfp4_scheme();
        let written = super::tile_order_on(&rdna3, &scheme, (128, 8), (512, 288))
            .expect("NVFP4 lays a tile of whole blocks");
        assert_eq!(written.words(), TileWords::BlockByBlock);
        assert_eq!(tile_words(&devices::rdna4()), TileWords::RowByRow);
    }

    /// `stored_tile_for_k` halves `RowByRow` packed `tile_k` for non-128-divisible `K` extents
    /// down to the larger of the scale block size and one device word load, while keeping
    /// preferred tiles when `K` already divides them and leaving `BlockByBlock` devices, float
    /// inputs, and indivisible `K` unchanged.
    #[test]
    fn stored_tile_for_k_halves_row_by_row_packed_tiles_for_non_preferred_k() {
        use super::{StoredValues, stored_tile, stored_tile_for_k, tile_order_on};
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
        use cubek_microkernel::matmul::MatmulOperand;
        use cubek_std::matmul_dimensions::{K, N};

        let mxfp8 = QuantScheme::new(QuantValue::E4M3, QuantStore::PackedU32(1))
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)]);
        let mxfp4 = QuantScheme::new(QuantValue::E2M1, QuantStore::PackedU32(1))
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)]);
        let nvfp4 = cubek_std::layout::tile_order::nvfp4_scheme();
        let bf16 = ElemType::Float(FloatKind::BF16);

        let rdna4 = devices::rdna4();
        let tile_kn = |hw: &Hardware, values: StoredValues, k: usize| {
            stored_tile_for_k(hw, MatmulOperand::Rhs, values, bf16, k)
                .map(|tile| (tile.extent(K), tile.extent(N)))
        };

        // MXFP8 on RDNA4 (RowByRow, preferred 128x16, block=32, 128-bit load=16 values):
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(mxfp8), 2816),
            Some((128, 16))
        );
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(mxfp8), 2112),
            Some((64, 16))
        );
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(mxfp8), 704),
            Some((64, 16))
        );
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(mxfp8), 192),
            Some((64, 16))
        );
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(mxfp8), 96),
            Some((32, 16))
        );
        // Indivisible K returns preferred tile unchanged so callers report Undivided against it.
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(mxfp8), 48),
            Some((128, 16))
        );

        // MXFP8 (64, 16) RowByRow keeps scales in rows (scales_in_tiles == false).
        let order_64 = tile_order_on(&rdna4, &mxfp8, (64, 16), (704, 2816))
            .expect("MXFP8 64x16 RowByRow order");
        assert_eq!(order_64.words(), TileWords::RowByRow);
        assert!(!order_64.scales_in_tiles());
        assert_eq!(order_64.rows_a_load(N, 4), 1);

        // MXFP4 on RDNA4 (preferred 128x16, block=32, load=32 values):
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(mxfp4), 704),
            Some((64, 16))
        );
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(mxfp4), 96),
            Some((32, 16))
        );

        // NVFP4 on RDNA4 (preferred 64x16, block=16, load=32 values -> min_k=32):
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(nvfp4), 704),
            Some((64, 16))
        );
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(nvfp4), 96),
            Some((32, 16))
        );
        // K=48 would require tile_k=16 < 32 (below one 128-bit load), so stays preferred 64x16.
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Packed(nvfp4), 48),
            Some((64, 16))
        );

        // NVFP4 and MXFP8 on Blackwell (RowByRow, preferred 128x8):
        let blackwell = devices::offering_block_scaled(devices::rtx_pro_6000());
        assert_eq!(
            tile_kn(&blackwell, StoredValues::Packed(mxfp8), 704),
            Some((64, 8))
        );
        assert_eq!(
            tile_kn(&blackwell, StoredValues::Packed(nvfp4), 704),
            Some((64, 8))
        );
        assert_eq!(
            tile_kn(&blackwell, StoredValues::Packed(nvfp4), 96),
            Some((32, 8))
        );
        assert_eq!(
            tile_kn(&blackwell, StoredValues::Packed(nvfp4), 48),
            Some((128, 8))
        );

        // Float inputs never halve.
        let float_preferred = stored_tile(
            &rdna4,
            MatmulOperand::Rhs,
            StoredValues::Elements(bf16),
            bf16,
        )
        .map(|tile| (tile.extent(K), tile.extent(N)));
        assert_eq!(
            tile_kn(&rdna4, StoredValues::Elements(bf16), 16),
            float_preferred
        );

        // BlockByBlock devices never halve.
        for block_by_block in [devices::strix_halo(), devices::rdna3(), devices::m2_pro()] {
            let preferred = stored_tile(
                &block_by_block,
                MatmulOperand::Rhs,
                StoredValues::Packed(mxfp8),
                bf16,
            )
            .map(|tile| (tile.extent(K), tile.extent(N)));
            assert_eq!(
                tile_kn(&block_by_block, StoredValues::Packed(mxfp8), 704),
                preferred
            );
        }

        // Devices without matrix instructions return None.
        assert_eq!(
            tile_kn(&devices::cpu_12(), StoredValues::Packed(mxfp8), 704),
            None
        );
    }
}
