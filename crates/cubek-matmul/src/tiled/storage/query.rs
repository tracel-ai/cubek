//! Matmul-specific tile queries and storage relayout wrappers delegating to [`cubek_std::storage`].

use cubecl::{
    client::Client,
    ir::ElemType,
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
    use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernel;
    use cubek_std::devices;
    use cubek_std::layout::tile_order::TileWords;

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
        let mut without_tma =
            devices::offering_mma(devices::rtx_pro_6000(), [plane_fragment_mma()]);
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

    /// An RDNA GPU as ROCm reports it, its target's lanes laid out as `core`'s: planes of 32 and
    /// the 16-bit `16 × 16` matrix cores, sixteen and thirty-two deep.
    fn rocm_rdna(core: cubecl::ir::amd::AmdWmma) -> cubek_std::Hardware {
        use cubecl::ir::amd::AmdMatrixCore;
        use cubecl::ir::{FragmentPositions, TargetProperties};

        let mut hw = devices::rdna_range();
        let topology = devices::topology(&mut hw);
        topology.plane_size_min = 32;
        topology.plane_size_max = 32;
        let f16 = ElemType::Float(FloatKind::F16);
        let shapes = || {
            [16, 32].map(|k| MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k,
            })
        };
        let hw = devices::offering_mma(devices::offering_cmma(hw, shapes()), shapes());
        let mut mma = AmdMatrixCore::Wmma(core).mma_properties();
        mma.fragment_positions = FragmentPositions::AsElementPositions;
        cubek_std::Hardware::new(hw.properties.clone(), &TargetProperties { mma })
    }

    /// RDNA3's planes decode each code of a packed rhs repeated, so its matrices keep their tiles
    /// block by block, as written and as the Tune Key reads them off the matrix; RDNA4's decode
    /// each code once and lay theirs row by row.
    #[test]
    fn a_plane_decoding_each_code_repeated_keeps_its_tiles_block_by_block() {
        use cubecl::ir::amd::AmdWmma;
        use cubek_microkernel::matmul::plane::PlaneFragmentDecoding;

        let rdna3 = rocm_rdna(AmdWmma::Rdna3);
        assert_eq!(
            PlaneFragmentMatmulMicrokernel::decoding_on(&rdna3),
            PlaneFragmentDecoding::EachCodeRepeated
        );
        assert_eq!(tile_words(&rdna3), TileWords::BlockByBlock);
        let scheme = cubek_std::layout::tile_order::nvfp4_scheme();
        let written = super::tile_order_on(&rdna3, &scheme, (128, 8), (512, 288))
            .expect("NVFP4 lays a tile of whole blocks");
        assert_eq!(written.words(), TileWords::BlockByBlock);
        assert_eq!(tile_words(&rocm_rdna(AmdWmma::Rdna4)), TileWords::RowByRow);
    }
}
