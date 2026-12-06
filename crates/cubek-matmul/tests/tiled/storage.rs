//! Storing a tensor in storage tiles and back: the tiled buffer holds the tiles it states,
//! the round trip is the identity, and what cannot be tiled is refused on the host.

use cubecl::tile::{Dimension, Geometry, kind::Field, layout::Stagger};
use cubecl::{
    bytes::Bytes,
    ir::ElemType,
    prelude::*,
    quant::scheme::QuantValue,
    std::tensor::TensorHandle,
    zspace::{Shape, Tiling, metadata::Metadata},
};
use cubek_matmul::{
    definition::MatmulSetupError,
    tiled::storage::{
        StorageLevels, StoragePartitioning, StoredColumns, StoredValues, empty, matrix_storage,
        stored_tile, tile, untile,
    },
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_std::layout::{
    stored::Operand,
    tile_order::{TileOrder, nvfp4_scheme},
};
use cubek_std::{Hardware, matmul_dimensions::K};
use cubek_test_utils::{HostData, HostDataType, TestInput, client};

const ROWS: Dimension = Dimension(0);
const COLS: Dimension = Dimension(1);

/// Tile, check every cell sits in its tile, untile, check every cell is back. `grid` orders the
/// tiles, finest first.
fn round_trip(
    batches: &[usize],
    rows: usize,
    cols: usize,
    (tr, tc): (usize, usize),
    grid: &[Dimension],
) {
    let storage = StorageLevels::new(&[(COLS, tc), (ROWS, tr)]).grid(grid);
    round_trip_as(batches, rows, cols, (tr, tc), storage);
}

/// [`round_trip`] as `storage` states, its tiles `tr` by `tc`.
fn round_trip_as(
    batches: &[usize],
    rows: usize,
    cols: usize,
    (tr, tc): (usize, usize),
    storage: StoragePartitioning,
) {
    let client = client();
    let dtype: ElemType = f32::elem_type_native();
    let shape: Vec<usize> = batches.iter().copied().chain([rows, cols]).collect();
    let total: usize = shape.iter().product();
    let data: Vec<f32> = (0..total).map(|i| i as f32).collect();
    let (src, _) = TestInput::builder(client.clone(), Shape::from(shape.clone()))
        .dtype(dtype)
        .custom(data.clone())
        .generate_with_f32_host_data();

    let tiled = tile(
        &client,
        src.binding(),
        &[ROWS, COLS],
        dtype,
        None,
        storage,
        StoredColumns::AsStored,
    )
    .unwrap();
    let physical: Vec<usize> = batches
        .iter()
        .copied()
        .chain([rows / tr, cols / tc, tr, tc])
        .collect();
    assert_eq!(tiled.shape().as_slice(), &physical[..]);
    assert!(tiled.metadata.is_tiled());
    assert_eq!(
        tiled.metadata.logical_shape().unwrap().as_slice(),
        &shape[..]
    );

    let got = HostData::from_tensor_handle(&client, tiled.clone(), HostDataType::F32);
    let nb: usize = batches.iter().product();
    for b in 0..nb {
        // The batch coordinate, outermost first.
        let mut coord = Vec::with_capacity(batches.len() + 4);
        let mut rest = b;
        for &extent in batches.iter().rev() {
            coord.push(rest % extent);
            rest /= extent;
        }
        coord.reverse();
        for r in 0..rows {
            for c in 0..cols {
                let want = data[(b * rows + r) * cols + c];
                let mut at = coord.clone();
                at.extend([r / tr, c / tc, r % tr, c % tc]);
                let have = got.get_f32(&at);
                assert_eq!(have, want, "batch {b} cell ({r}, {c}) tiled at {at:?}");
            }
        }
    }

    let back = untile(&client, tiled.binding(), dtype).unwrap();
    assert_eq!(back.shape().as_slice(), &shape[..]);
    assert!(!back.metadata.is_tiled());
    let got = HostData::from_tensor_handle(&client, back, HostDataType::F32);
    for b in 0..nb {
        let mut coord = Vec::with_capacity(batches.len() + 2);
        let mut rest = b;
        for &extent in batches.iter().rev() {
            coord.push(rest % extent);
            rest /= extent;
        }
        coord.reverse();
        for r in 0..rows {
            for c in 0..cols {
                let want = data[(b * rows + r) * cols + c];
                let mut at = coord.clone();
                at.extend([r, c]);
                assert_eq!(got.get_f32(&at), want, "batch {b} cell ({r}, {c}) untiled");
            }
        }
    }
}

/// A matrix stored `[m/16, k/16, m%8, k/2%4, k/8%2, m/8%2, k%2]`, as a tensor core takes a tile of
/// sixteen by sixteen, is laid back in rows.
#[test]
fn a_tensor_core_layout_is_untiled() {
    let client = client();
    let dtype: ElemType = f32::elem_type_native();
    let (rows, cols) = (48, 80);
    let mut stored = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let tile = (r / 16 * (cols / 16) + c / 16) * 256;
            let inside = r % 8 * 32 + c / 2 % 4 * 8 + c / 8 % 2 * 4 + r / 8 % 2 * 2 + c % 2;
            stored[tile + inside] = (r * cols + c) as f32;
        }
    }
    let metadata = Metadata::new(
        [rows / 16, cols / 16, 8, 4, 2, 2, 2],
        [cols / 16 * 256, 256, 32, 8, 4, 2, 1],
    )
    .with_tiling(Tiling::from_physical_dims(&[&[0, 5, 2][..], &[1, 4, 3, 6]]).unwrap())
    .unwrap();
    let handle = client.create(Bytes::from_elems(stored));
    let tiled = TensorHandle::from_metadata(handle, metadata, dtype);

    let back = untile(&client, tiled.binding(), dtype).unwrap();
    assert_eq!(back.shape().as_slice(), &[rows, cols]);
    let got = HostData::from_tensor_handle(&client, back, HostDataType::F32);
    for r in 0..rows {
        for c in 0..cols {
            assert_eq!(
                got.get_f32(&[r, c]),
                (r * cols + c) as f32,
                "cell ({r}, {c})"
            );
        }
    }
}

#[test]
fn tiling_stores_one_tile_at_a_time() {
    round_trip(&[], 64, 96, (16, 32), &[COLS, ROWS]);
}

/// A grid ordered rows first puts the next tile down the rows right after this one: the dims are
/// the same, the grid's strides are swapped, and the round trip still holds.
#[test]
fn tiling_orders_the_grid_as_the_storage_states() {
    round_trip(&[], 64, 96, (16, 32), &[ROWS, COLS]);
    let client = client();
    let dtype: ElemType = f32::elem_type_native();
    let (src, _) = TestInput::builder(client.clone(), Shape::from(vec![64, 96]))
        .dtype(dtype)
        .custom((0..64 * 96).map(|i| i as f32).collect())
        .generate_with_f32_host_data();
    let storage = StorageLevels::new(&[(COLS, 32), (ROWS, 16)]).grid(&[ROWS, COLS]);
    let tiled = tile(
        &client,
        src.binding(),
        &[ROWS, COLS],
        dtype,
        None,
        storage,
        StoredColumns::AsStored,
    )
    .unwrap();
    // [64/16, 96/32, 16, 32]: a tile is 512 values, the next down the rows 512 on, across 2048.
    assert_eq!(tiled.metadata.strides().to_vec(), vec![512, 2048, 32, 1]);
}

#[test]
fn tiling_takes_a_narrow_column_run() {
    round_trip(&[], 128, 64, (32, 8), &[COLS, ROWS]);
}

#[test]
fn tiling_keeps_batches_plain() {
    round_trip(&[3], 32, 64, (16, 16), &[COLS, ROWS]);
}

#[test]
fn tiling_keeps_two_batch_dims_plain() {
    round_trip(&[2, 3], 32, 32, (8, 16), &[COLS, ROWS]);
}

#[test]
fn tiling_refuses_a_tile_that_does_not_divide() {
    let client = client();
    let dtype: ElemType = f32::elem_type_native();
    let (src, _) = TestInput::builder(client.clone(), Shape::from(vec![48, 64]))
        .dtype(dtype)
        .custom((0..48 * 64).map(|i| i as f32).collect())
        .generate_with_f32_host_data();
    assert!(matches!(
        tile(
            &client,
            src.binding(),
            &[ROWS, COLS],
            dtype,
            None,
            StorageLevels::new(&[(COLS, 32), (ROWS, 32)]).grid(&[COLS, ROWS]),
            StoredColumns::AsStored
        ),
        Err(MatmulSetupError::InvalidConfig(_))
    ));
}

#[test]
fn tiling_refuses_a_tiled_source_and_untiling_a_plain_one() {
    let client = client();
    let dtype: ElemType = f32::elem_type_native();
    let (src, _) = TestInput::builder(client.clone(), Shape::from(vec![32, 32]))
        .dtype(dtype)
        .custom((0..32 * 32).map(|i| i as f32).collect())
        .generate_with_f32_host_data();
    assert!(matches!(
        untile(&client, src.clone().binding(), dtype),
        Err(MatmulSetupError::InvalidConfig(_))
    ));
    let tiled = tile(
        &client,
        src.binding(),
        &[ROWS, COLS],
        dtype,
        None,
        StorageLevels::new(&[(COLS, 16), (ROWS, 16)]).grid(&[COLS, ROWS]),
        StoredColumns::AsStored,
    )
    .unwrap();
    assert!(matches!(
        tile(
            &client,
            tiled.binding(),
            &[ROWS, COLS],
            dtype,
            None,
            StorageLevels::new(&[(COLS, 16), (ROWS, 16)]).grid(&[COLS, ROWS]),
            StoredColumns::AsStored
        ),
        Err(MatmulSetupError::InvalidConfig(_))
    ));
}

/// Tile as `storage` states, find every cell where `stored_at` says it put it, untile, and
/// read back the matrix it started as; the stored buffer's dims and strides are returned for the
/// caller to check.
fn tiles_and_comes_back(
    storage: cubecl::tile::layout::StoragePartitioning,
    rows: usize,
    cols: usize,
    stored_at: impl Fn(usize, usize) -> Vec<usize>,
) -> (Vec<usize>, Vec<usize>) {
    let client = client();
    let dtype: ElemType = f32::elem_type_native();
    let data: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
    let (src, _) = TestInput::builder(client.clone(), Shape::from(vec![rows, cols]))
        .dtype(dtype)
        .custom(data.clone())
        .generate_with_f32_host_data();
    let tiled = tile(
        &client,
        src.binding(),
        &[ROWS, COLS],
        dtype,
        None,
        storage,
        StoredColumns::AsStored,
    )
    .unwrap();
    let stored = (
        tiled.shape().as_slice().to_vec(),
        tiled.metadata.strides().to_vec(),
    );
    let raw = HostData::from_tensor_handle(&client, tiled.clone(), HostDataType::F32);
    for r in 0..rows {
        for c in 0..cols {
            let at = stored_at(r, c);
            assert_eq!(
                raw.get_f32(&at),
                data[r * cols + c],
                "cell ({r}, {c}) at {at:?}"
            );
        }
    }
    let back = untile(&client, tiled.binding(), dtype).unwrap();
    let got = HostData::from_tensor_handle(&client, back, HostDataType::F32);
    for r in 0..rows {
        for c in 0..cols {
            assert_eq!(got.get_f32(&[r, c]), data[r * cols + c], "cell ({r}, {c})");
        }
    }
    stored
}

/// Two storage levels: 2 x 4 blocks, 4 x 2 of them to a tile, the tiles down the rows first.
/// Each dim is stored in three pieces, listed coarsest first, and the relayout walks one outer
/// tile per cube whatever lies inside it.
#[test]
fn tiling_nests_two_levels() {
    let storage = StorageLevels::new(&[(COLS, 4), (ROWS, 2)])
        .tile(&[(COLS, 2), (ROWS, 4)])
        .grid(&[ROWS, COLS]);
    // rows = grid 4 x 4 x 2, cols = grid 6 x 2 x 4, each dim's pieces listed coarsest first.
    let (shape, strides) = tiles_and_comes_back(storage, 32, 48, |r, c| {
        vec![r / 8, c / 8, r / 2 % 4, c / 4 % 2, r % 2, c % 4]
    });
    assert_eq!(shape, vec![4, 6, 4, 2, 2, 4]);
    // Finest first: cols 4 (1), rows 2 (4), cols 2 (8), rows 4 (16), grid rows 4 (64), cols 6
    // (256), listed back in the tiling's coarsest-first order.
    assert_eq!(strides, vec![64, 256, 16, 8, 4, 1]);
}

/// A tile stored a column at a time: its rows are the finest entry, and only the strides say so.
#[test]
fn tiling_stores_a_tile_column_first() {
    let storage = StorageLevels::new(&[(ROWS, 16), (COLS, 32)]).grid(&[COLS, ROWS]);
    let (shape, strides) =
        tiles_and_comes_back(storage, 64, 96, |r, c| vec![r / 16, c / 32, r % 16, c % 32]);
    assert_eq!(shape, vec![4, 3, 16, 32]);
    assert_eq!(strides, vec![1536, 512, 1, 16]);
}

/// A matrix stored for a product, in 4 x 16 tiles: in memory, a tile's rows lie one after
/// another and the tiles row-major, and the finest piece stated is the widest read the device
/// serves that a row of the tile holds whole.
#[test]
fn a_matrix_is_stored_for_the_read_it_is_read_in() {
    let client = client();
    let dtype: ElemType = f32::elem_type_native();
    let (rows, cols) = (8, 32);
    let data: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
    let (src, _) = TestInput::builder(client.clone(), Shape::from(vec![rows, cols]))
        .dtype(dtype)
        .custom(data.clone())
        .generate_with_f32_host_data();
    let storage = matrix_storage(&client, dtype, [(ROWS, 4), (COLS, 16)]);
    let tiled = tile(
        &client,
        src.binding(),
        &[ROWS, COLS],
        dtype,
        None,
        storage,
        StoredColumns::AsStored,
    )
    .unwrap();

    let read = client
        .io_optimized_vector_sizes(dtype.size())
        .filter(|&width| 16usize.is_multiple_of(width))
        .max()
        .unwrap_or(1);
    // A read of one value is no piece: the tile's row is then the finest.
    let finest = tiled
        .metadata
        .strides()
        .iter()
        .position(|&stride| stride == 1);
    let piece = if read > 1 { read } else { 16 };
    assert_eq!(finest.map(|dim| tiled.shape()[dim]), Some(piece));

    let raw = f32::from_bytes(&client.read_one_unchecked(tiled.handle.clone())).to_vec();
    for r in 0..rows {
        for c in 0..cols {
            let at = (r / 4 * (cols / 16) + c / 16) * 64 + r % 4 * 16 + c % 16;
            assert_eq!(raw[at], data[r * cols + c], "cell ({r}, {c}) at {at}");
        }
    }
    let back = untile(&client, tiled.binding(), dtype).unwrap();
    let got = HostData::from_tensor_handle(&client, back, HostDataType::F32);
    for r in 0..rows {
        for c in 0..cols {
            assert_eq!(got.get_f32(&[r, c]), data[r * cols + c], "cell ({r}, {c})");
        }
    }
}

/// Where the value at `coords` (one per named dimension) sits in a stored tensor, in values: each
/// coordinate split over its dimension's dims, finest last, dotted with their strides.
fn value_offset(stored: &Geometry, dimensions: &[Dimension], coords: &[usize]) -> usize {
    let labels = stored.labels(dimensions).unwrap();
    let mut rest = coords.to_vec();
    let mut offset = 0;
    for d in (0..labels.len()).rev() {
        let a = dimensions.iter().position(|&a| a == labels[d]).unwrap();
        offset += (rest[a] % stored.shape()[d]) * stored.strides()[d];
        rest[a] /= stored.shape()[d];
    }
    offset
}

/// Tile a row-major tensor over `extents` (named dimensions and their sizes) of `field`-wide values
/// packed along the last dimension, as `storage` states, and check every value's field lands where
/// the statement puts its value, the result stated in values.
fn packs_and_lands(field: Field, extents: &[(Dimension, usize)], storage: StoragePartitioning) {
    let client = client();
    let dimensions: Vec<Dimension> = extents.iter().map(|&(dimension, _)| dimension).collect();
    let shape: Vec<usize> = extents.iter().map(|&(_, extent)| extent).collect();
    let total: usize = shape.iter().product();
    let (bits, per_word) = (field.size_bits(), field.per_word());
    let mask = (1u32 << bits) - 1;
    let code = |i: usize| (i as u32 * 7 + 3) & mask;
    let words: Vec<u32> = (0..total)
        .collect::<Vec<_>>()
        .chunks(per_word)
        .map(|word| {
            word.iter()
                .enumerate()
                .fold(0u32, |acc, (j, &i)| acc | (code(i) << (j * bits)))
        })
        .collect();
    let strides: Vec<usize> = (0..shape.len())
        .map(|d| shape[d + 1..].iter().product())
        .collect();
    let src = TensorHandle::new(
        client.create(Bytes::from_elems(words)),
        shape.clone(),
        strides.clone(),
        u32::elem_type_native(),
    );
    let dtype = u32::elem_type_native();
    let tiled = tile(
        &client,
        src.binding(),
        &dimensions,
        dtype,
        Some(field),
        storage.clone(),
        StoredColumns::AsStored,
    )
    .unwrap();
    let stored = Geometry::from(&tiled.clone().binding());
    assert_eq!(stored, storage.physical(extents).unwrap());
    let raw = u32::from_bytes(&client.read_one_unchecked(tiled.handle)).to_vec();
    for i in 0..total {
        let coords: Vec<usize> = (0..shape.len())
            .map(|d| i / strides[d] % shape[d])
            .collect();
        let at = value_offset(&stored, &dimensions, &coords);
        let got = (raw[at / per_word] >> ((at % per_word) * bits)) & mask;
        assert_eq!(got, code(i), "value {coords:?} at {at}");
    }
}

const N: Dimension = Dimension(0);
const KB: Dimension = Dimension(1);
const KI: Dimension = Dimension(2);

/// NVFP4 values, 8 to a word along `KI`, stored for a load of 2 words along `KI` by 2 columns:
/// the words move whole and every value is where the statement puts it, the result stated in
/// values.
#[test]
fn tiling_moves_packed_words_whole() {
    let storage = StorageLevels::new(&[(KI, 8)])
        .tile(&[(KI, 2), (N, 2)])
        .tile(&[(KB, 4), (N, 2)])
        .grid(&[KI, KB, N]);
    packs_and_lands(
        Field::Quant(QuantValue::E2M1),
        &[(N, 8), (KB, 8), (KI, 16)],
        storage,
    );
}

/// Byte-wide scales, 4 to a word along the blocks, stored for a load of 16 blocks of one column
/// and a plane's read of 4 columns by 32 blocks: scales tile the same way values do.
#[test]
fn tiling_moves_packed_scales_whole() {
    let storage = StorageLevels::new(&[(KB, 4)])
        .tile(&[(KB, 4)])
        .tile(&[(N, 4), (KB, 2)])
        .grid(&[KB, N]);
    packs_and_lands(Field::Quant(QuantValue::Q8S), &[(N, 8), (KB, 64)], storage);
}

/// 128-byte transactions over elements of `element_bits`.
fn transactions_of(element_bits: usize) -> Stagger {
    Stagger::new(1024, element_bits).expect("the element divides a 1024-bit transaction")
}

/// Staggered, a tensor's strips of tiles start an odd number of transactions apart, its batches
/// each a whole padded buffer after the last: every cell lands in its tile and comes back.
#[test]
fn tiling_round_trips_a_staggered_tensor() {
    let storage = StorageLevels::new(&[(COLS, 16), (ROWS, 8)])
        .grid(&[COLS, ROWS])
        .staggered(transactions_of(32));
    round_trip_as(&[2], 32, 64, (8, 16), storage);
}

/// Staggered, a batch starts after the last batch's padded strips, not after its last value: four
/// strips of eight 64-value rows, each sixteen 128-byte transactions padded to seventeen.
#[test]
fn a_staggered_tensor_pads_every_batch_whole() {
    let storage = StorageLevels::new(&[(COLS, 16), (ROWS, 8)])
        .grid(&[COLS, ROWS])
        .staggered(transactions_of(32));
    let client = client();
    let dtype: ElemType = f32::elem_type_native();
    let tiled = empty(&client, &[2, 32, 64], &[ROWS, COLS], dtype, None, storage).unwrap();
    let pitch = 17 * 32;
    assert_eq!(tiled.metadata.strides()[0], 4 * pitch);
    assert_eq!(tiled.metadata.strides()[1], pitch);
}

/// Staggered, NVFP4 values and their byte scales each lay their strips of tiles an odd number of
/// 128-byte transactions apart, two transactions dense, and still land where the statement puts
/// them.
#[test]
fn tiling_staggers_packed_values_and_scales_alike() {
    let values = StorageLevels::new(&[(KI, 8)])
        .tile(&[(KI, 2), (N, 2)])
        .tile(&[(KB, 4), (N, 2)])
        .grid(&[KI, KB, N])
        .staggered(transactions_of(4));
    let extents = [(N, 8), (KB, 8), (KI, 16)];
    let strip = values
        .physical(&extents)
        .unwrap()
        .strides()
        .iter()
        .copied()
        .max();
    assert_eq!(
        strip,
        Some(3 * 256),
        "two transactions of values padded to three"
    );
    packs_and_lands(Field::Quant(QuantValue::E2M1), &extents, values);

    let scales = StorageLevels::new(&[(KB, 4)])
        .tile(&[(KB, 4)])
        .tile(&[(N, 4), (KB, 2)])
        .grid(&[KB, N])
        .staggered(transactions_of(8));
    packs_and_lands(Field::Quant(QuantValue::Q8S), &[(N, 8), (KB, 64)], scales);
}

/// A packed tensor moves whole words, so a statement whose finest tile is not the word is
/// refused on the host, naming the word it needed.
#[test]
fn tiling_refuses_packed_values_whose_word_is_not_the_finest_tile() {
    let client = client();
    let src = TensorHandle::new(
        client.create(Bytes::from_elems(vec![0u32; 64])),
        vec![4, 2, 64],
        vec![128, 64, 1],
        u32::elem_type_native(),
    );
    let refused = tile(
        &client,
        src.binding(),
        &[N, KB, KI],
        u32::elem_type_native(),
        Some(Field::Quant(QuantValue::E2M1)),
        StorageLevels::new(&[(KI, 16)]).grid(&[KI, KB, N]),
        StoredColumns::AsStored,
    );
    assert!(matches!(refused, Err(MatmulSetupError::InvalidConfig(_))));
}

/// A shape, its named trailing dimensions, how its values pack and the storage they are stated in:
/// one case of [`an_empty_tensor_lies_as_its_shape_tiled`].
struct StoredCase {
    shape: Vec<usize>,
    dimensions: Vec<Dimension>,
    packed: Option<Field>,
    storage: StoragePartitioning,
    dtype: ElemType,
}

impl StoredCase {
    /// `f32` values over rows and columns, unpacked.
    fn plain(shape: &[usize], storage: StoragePartitioning) -> Self {
        Self {
            shape: shape.to_vec(),
            dimensions: vec![ROWS, COLS],
            packed: None,
            storage,
            dtype: f32::elem_type_native(),
        }
    }
}

/// An empty tensor lies exactly as a tensor of its shape tiled into the same storage: the same
/// shape, strides and tiling, over a buffer of as many bytes, whatever the statement — one tile at
/// a time, batches, two nested levels, a tile stored a column at a time, packed words.
#[test]
fn an_empty_tensor_lies_as_its_shape_tiled() {
    let client = client();
    let cases: Vec<StoredCase> = vec![
        StoredCase::plain(
            &[64, 96],
            StorageLevels::new(&[(COLS, 32), (ROWS, 16)]).grid(&[COLS, ROWS]),
        ),
        StoredCase::plain(
            &[2, 3, 32, 32],
            StorageLevels::new(&[(COLS, 16), (ROWS, 8)]).grid(&[COLS, ROWS]),
        ),
        StoredCase::plain(
            &[32, 48],
            StorageLevels::new(&[(COLS, 4), (ROWS, 2)])
                .tile(&[(COLS, 2), (ROWS, 4)])
                .grid(&[ROWS, COLS]),
        ),
        StoredCase::plain(
            &[64, 96],
            StorageLevels::new(&[(ROWS, 16), (COLS, 32)]).grid(&[COLS, ROWS]),
        ),
        StoredCase {
            shape: vec![8, 8, 16],
            dimensions: vec![N, KB, KI],
            packed: Some(Field::Quant(QuantValue::E2M1)),
            storage: StorageLevels::new(&[(KI, 8)])
                .tile(&[(KI, 2), (N, 2)])
                .tile(&[(KB, 4), (N, 2)])
                .grid(&[KI, KB, N]),
            dtype: u32::elem_type_native(),
        },
    ];
    for StoredCase {
        shape,
        dimensions,
        packed,
        storage,
        dtype,
    } in cases
    {
        let total: usize = shape.iter().product::<usize>() / packed.map_or(1, |f| f.per_word());
        let values: Vec<u32> = (0..total as u32).collect();
        let src = TensorHandle::new_contiguous(
            match packed {
                None => shape.clone(),
                Some(field) => {
                    let mut words = shape.clone();
                    *words.last_mut().unwrap() /= field.per_word();
                    words
                }
            },
            client.create(Bytes::from_elems(values)),
            dtype,
        );
        let mut binding = src.binding();
        if packed.is_some() {
            // A packed binding is stated in values, as `tile` reads it.
            binding.shape = shape.clone().into();
            let rank = shape.len();
            for d in 0..rank - 1 {
                binding.strides[d] = shape[d + 1..].iter().product();
            }
        }
        let tiled = tile(
            &client,
            binding,
            &dimensions,
            dtype,
            packed,
            storage.clone(),
            StoredColumns::AsStored,
        )
        .unwrap();
        let fresh = empty(&client, &shape, &dimensions, dtype, packed, storage).unwrap();
        assert_eq!(fresh.metadata, tiled.metadata, "{shape:?} {packed:?}");
        assert_eq!(
            fresh.handle.size(),
            tiled.handle.size(),
            "{shape:?} {packed:?}"
        );
    }
}

/// What `tile` refuses of a shape, `empty` refuses too: a tile that does not divide its dim.
#[test]
fn an_empty_tensor_refuses_a_tile_that_does_not_divide() {
    let client = client();
    let storage = StorageLevels::new(&[(COLS, 32), (ROWS, 16)]).grid(&[COLS, ROWS]);
    let refused = empty(
        &client,
        &[60, 96],
        &[ROWS, COLS],
        f32::elem_type_native(),
        None,
        storage,
    );
    assert!(matches!(refused, Err(MatmulSetupError::InvalidConfig(_))));
}

/// A shape of fewer dims than the dimensions it is stated over is refused, not read past its end.
#[test]
fn an_empty_tensor_refuses_a_shape_shorter_than_its_dimensions() {
    let client = client();
    let storage = StorageLevels::new(&[(COLS, 32), (ROWS, 16)]).grid(&[COLS, ROWS]);
    let refused = empty(
        &client,
        &[96],
        &[ROWS, COLS],
        f32::elem_type_native(),
        None,
        storage,
    );
    assert!(matches!(refused, Err(MatmulSetupError::InvalidConfig(_))));
}

/// A packed tensor is stored in `u32` words, so packed values of another element are refused
/// before a buffer too small for their words is allocated.
#[test]
fn an_empty_tensor_refuses_packed_values_not_in_words() {
    let client = client();
    let refused = empty(
        &client,
        &[8, 8, 16],
        &[N, KB, KI],
        f32::elem_type_native(),
        Some(Field::Quant(QuantValue::E2M1)),
        StorageLevels::new(&[(KI, 8)]).grid(&[KI, KB, N]),
    );
    assert!(matches!(refused, Err(MatmulSetupError::InvalidConfig(_))));
}

/// A packed tensor packs along the last of its dimensions, so a packed statement over none is
/// refused, as is a packed source of fewer dims than its dimensions, before its contiguous dim is
/// read.
#[test]
fn packed_values_without_their_dimensions_are_refused() {
    let client = client();
    let word = u32::elem_type_native();
    let field = Some(Field::Quant(QuantValue::E2M1));
    let refused = empty(
        &client,
        &[64],
        &[],
        word,
        field,
        StorageLevels::new(&[(KI, 8)]).grid(&[KI]),
    );
    assert!(matches!(refused, Err(MatmulSetupError::InvalidConfig(_))));
    let src = TensorHandle::new(
        client.create(Bytes::from_elems(vec![0u32; 1])),
        Vec::<usize>::new(),
        Vec::<usize>::new(),
        word,
    );
    let refused = tile(
        &client,
        src.binding(),
        &[N, KB, KI],
        word,
        field,
        StorageLevels::new(&[(KI, 8)]).grid(&[KI, KB, N]),
        StoredColumns::AsStored,
    );
    assert!(matches!(refused, Err(MatmulSetupError::InvalidConfig(_))));
}

/// A float input is stored in the step a product against it takes, over its own two dimensions,
/// except on a device whose TMA engine fills the stages from rows.
#[test]
fn elements_are_stored_in_the_step_of_their_product() {
    let hw = Hardware::from_client(&client());
    let f16: ElemType = half::f16::elem_type_native();
    for input in MatmulOperand::INPUTS {
        let tile = stored_tile(&hw, input, StoredValues::Elements(f16), f16);
        if hw.bulk_tensor_copy() {
            assert_eq!(tile, None, "{input:?} stays in rows for the TMA fill");
            continue;
        }
        let step = input.stored_region(&hw, Operand::plain(), f16, f16);
        let want = step.map(|step| {
            input
                .dimensions()
                .map(|dimension| (dimension, step.along(dimension)))
        });
        assert_eq!(
            tile.map(|tile| input
                .dimensions()
                .map(|dimension| (dimension, tile.extent(dimension)))),
            want,
            "{input:?}"
        );
    }
}

/// NVFP4 codes are stored in whole scale blocks along `k`, where a device contracts them.
#[test]
fn packed_codes_are_stored_in_whole_blocks() {
    let hw = Hardware::from_client(&client());
    let f16: ElemType = half::f16::elem_type_native();
    let scheme = nvfp4_scheme();
    for input in MatmulOperand::INPUTS {
        if let Some(tile) = stored_tile(&hw, input, StoredValues::Packed(scheme), f16) {
            assert!(
                tile.extent(K).is_multiple_of(cubek_std::NVFP4_BLOCK),
                "{input:?} tile {tile:?}"
            );
        }
    }
}

/// Codes under a scheme tile order does not store keep the layout they were laid down in.
#[test]
fn codes_tile_order_does_not_store_take_no_tile() {
    use cubecl::quant::scheme::{QuantScheme, QuantStore};
    let hw = Hardware::from_client(&client());
    let f16: ElemType = half::f16::elem_type_native();
    let along_n = QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .with_store(QuantStore::PackedU32(0));
    assert!(!TileOrder::stores(&along_n));
    assert_eq!(
        stored_tile(&hw, MatmulOperand::Rhs, StoredValues::Packed(along_n), f16),
        None
    );
}

/// A weight tiled in pairs of runs of 4 over 24 columns reads back interleaved: tiled column
/// `c · 8 + h · 4 + j` holds source column `h · 12 + c · 4 + j`, a run of the first half then the
/// same run of the second.
#[test]
fn a_weight_tiled_in_pair_runs_reads_back_interleaved() {
    let client = client();
    let dtype: ElemType = f32::elem_type_native();
    let (rows, cols, run) = (8, 24, 4);
    let data: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
    let (src, _) = TestInput::builder(client.clone(), Shape::from(vec![rows, cols]))
        .dtype(dtype)
        .custom(data.clone())
        .generate_with_f32_host_data();
    let storage = StorageLevels::new(&[(COLS, 8), (ROWS, 4)]).grid(&[COLS, ROWS]);

    let tiled = tile(
        &client,
        src.binding(),
        &[ROWS, COLS],
        dtype,
        None,
        storage,
        StoredColumns::PairRuns {
            dimension: COLS,
            run,
        },
    )
    .unwrap();
    let back = untile(&client, tiled.binding(), dtype).unwrap();

    let got = HostData::from_tensor_handle(&client, back, HostDataType::F32);
    for r in 0..rows {
        for column in 0..cols {
            let (pair, half, j) = (column / (2 * run), column / run % 2, column % run);
            let source = half * cols / 2 + pair * run + j;
            assert_eq!(
                got.get_f32(&[r, column]),
                data[r * cols + source],
                "row {r}, column {column}"
            );
        }
    }
}

/// Pairs of runs that do not divide the columns are refused on the host.
#[test]
fn pair_runs_cutting_the_columns_are_refused() {
    let client = client();
    let dtype: ElemType = f32::elem_type_native();
    let src = TestInput::builder(client.clone(), Shape::from(vec![8, 24]))
        .dtype(dtype)
        .zeros()
        .generate_without_host_data();
    let refused = tile(
        &client,
        src.binding(),
        &[ROWS, COLS],
        dtype,
        None,
        StorageLevels::new(&[(COLS, 8), (ROWS, 4)]).grid(&[COLS, ROWS]),
        StoredColumns::PairRuns {
            dimension: COLS,
            run: 5,
        },
    );
    assert!(matches!(refused, Err(MatmulSetupError::InvalidConfig(_))));
}
