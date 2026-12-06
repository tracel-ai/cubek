//! Storing a tensor in storage tiles, and laying it back out.
//!
//! A storage-tiled tensor is stored as the [`StoragePartitioning`] it was stored in states: its
//! tiles, finest first, then the grid of tiles. Its binding carries how many pieces each dim is
//! stored in (its `tiling`) and the order they follow one another in (its strides).
//!
//! Tiling is a relayout on the tile DSL: a space over the named dimensions with one level, the
//! outermost stored tile, one cube per tile. Whichever side is storage-tiled is read or written
//! through its layout, however many levels lie inside that tile.

use cubecl::tile::{
    Geometry, Launcher, Level, Levels, Partitioning, Projection, Space, TileTensor, kind::Field,
    launch::Decline, launch::Grid,
};
use cubecl::{
    client::Client,
    ir::ElemType,
    prelude::*,
    std::tensor::{TensorHandle, layout::CoordsDyn},
    zspace::{Shape, Strides, Tiling, metadata::Metadata},
};

use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::layout::Stagger;
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::plane::PlaneFragmentMicrokernel;
use cubek_std::layout::{
    stored::Operand,
    tile_order::{TileOrder, TileWords},
};
use cubek_std::{Hardware, matmul_dimensions::K, value_element};

use crate::definition::MatmulSetupError;

/// `dst = src` over their logical cells, one cube per region of `level`, the cube's units
/// striding the region's lines. A side inside its storage tile is a run; the other walks its
/// layout.
#[cube(launch)]
fn relayout<E: Numeric, V: Size>(
    src: &TileTensor<'_>,
    dst: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[define(E)] _dtype: ElemType,
) {
    let src = src.tile(&space);
    let dst = dst.tile_mut(&space);
    let rank = comptime!(space.space().rank());
    for cube in space.over(&level) {
        let s = src.at(&cube);
        let mut d = dst.at(&cube);
        let r = s.view::<E, V>();
        let mut w = d.view_mut::<E, V>();
        let shape = r.shape();
        let mut total = 1u32;
        #[unroll]
        for p in 0..rank {
            total *= shape[p];
        }
        let mut i = UNIT_POS;
        while i < total {
            // The cell's coordinates, the last dimension fastest.
            let mut pos = CoordsDyn::new();
            #[unroll]
            for p in 0..rank {
                let mut finer = 1u32;
                #[unroll]
                for q in p + 1..rank {
                    finer *= shape[q];
                }
                pos.push((i / finer) % shape[p]);
            }
            w.write(pos.clone(), r.read(pos));
            i += CUBE_DIM;
        }
    }
}

/// What [`tile`] is told: how the matrix is laid down in memory, stated leaf-up over dimensions the
/// caller names.
pub use cubecl::tile::{
    Dimension,
    layout::{StorageLevels, StoragePartitioning},
};

/// A matmul input's values as they lie, which the tile it is stored in depends on.
pub use cubek_std::layout::stored::StoredValues;

/// The order a packed matrix's tiles lie in on `hw` ([`TileWords`]), which its writer stores and
/// every reader binds: row by row where a reader takes a row's run whole, the TMA engine filling
/// a stage or a tensor-core plane decoding one ([`PlaneFragmentMicrokernel::decodes_on`]); block
/// by block everywhere else, where software reads the tile a load at a time and a load is then a
/// block of several rows.
pub fn tile_words(hw: &Hardware) -> TileWords {
    match hw.bulk_tensor_copy() || PlaneFragmentMicrokernel::decodes_on(hw) {
        true => TileWords::RowByRow,
        false => TileWords::BlockByBlock,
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

/// How a tensor of one shape lies stored as a [`StoragePartitioning`] states: its metadata in
/// values and in the words a packed one moves as, the relayout of its words into storage tiles,
/// and the words it allocates.
struct StoredLayout {
    values: Metadata,
    words: Metadata,
    relayout: Relayout,
    word_count: usize,
    per_word: usize,
}

impl StoredLayout {
    /// The layout of a tensor of `shape`, its trailing dims named by `dimensions` (the dims ahead
    /// stay plain and coarsest, one batch each), stored as `storage` states, `packed` saying the
    /// values sit `field.per_word()` to a `u32` along the last of `dimensions`, so its `dtype` is
    /// `u32`.
    ///
    /// # Errors
    ///
    /// A shape of fewer dims than the dimensions it is stated over, a packed statement over no
    /// dimensions, of words that are not `u32`, or whose word is not its finest stored tile, or a
    /// partitioning that does not close the tensor in whole tiles or is deeper than a tiling
    /// records.
    #[allow(clippy::result_large_err)]
    fn new(
        shape: &[usize],
        dimensions: &[Dimension],
        dtype: ElemType,
        packed: Option<Field>,
        storage: &StoragePartitioning,
        refused: impl Fn(String) -> MatmulSetupError,
    ) -> Result<Self, MatmulSetupError> {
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
        // A packed tensor is relaid out as its words: the same statement with the word dropped,
        // the packed dimension counted in words.
        let (per_word, words_storage) = match packed {
            None => (1, storage.clone()),
            Some(field) => {
                let Some(&packed_dimension) = dimensions.last() else {
                    return Err(refused(
                        "a packed tensor names the dimension it packs along".into(),
                    ));
                };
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
                // The words pad the buffer as the values do: the same bits, counted in words.
                let words = match storage.stagger() {
                    Some(stagger) => words.staggered(
                        stagger
                            .over(u32::BITS as usize)
                            .expect("a word divides the transaction its values divide"),
                    ),
                    None => words,
                };
                (per_word, words)
            }
        };
        let word_extents: Vec<(Dimension, usize)> = values
            .iter()
            .map(
                |&(dimension, extent)| match Some(&dimension) == dimensions.last() {
                    true => (dimension, extent / per_word),
                    false => (dimension, extent),
                },
            )
            .collect();
        let misfit = |misfit: Decline| refused(misfit.to_string());
        let in_values = storage.physical(&values).map_err(misfit)?;
        let in_words = words_storage.physical(&word_extents).map_err(misfit)?;
        let batch_dims: Vec<usize> = shape[..batches].to_vec();
        let config = |e| refused(format!("{e:?}"));
        // Batch dims stay plain and coarsest, each a whole run of what is finer, its padding
        // included: a staggered buffer's batches start a whole padded buffer apart.
        let metadata = |stored: &Geometry| {
            let mut run = padded_len(stored);
            let mut strides = vec![0; batches];
            for (b, &extent) in batch_dims.iter().enumerate().rev() {
                strides[b] = run;
                run *= extent;
            }
            let shape: Vec<usize> = batch_dims.iter().chain(stored.shape()).copied().collect();
            strides.extend_from_slice(stored.strides());
            let ahead = (0..batches).map(|batch| vec![batch]);
            let named = stored.tiling().physical_dims(dimensions.len());
            let named = named
                .iter()
                .map(|dim| dim.iter().map(|&physical| batches + physical).collect());
            let dims: Vec<Vec<usize>> = ahead.chain(named).collect();
            Metadata::new(Shape::from(shape), Strides::from(strides))
                .with_tiling(Tiling::from_physical_dims(&dims).map_err(config)?)
                .map_err(config)
        };
        let tiles: Vec<(Dimension, usize)> = word_extents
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
            .collect();
        let word_count = padded_len(&in_words) * batch_dims.iter().product::<usize>();
        Ok(Self {
            values: metadata(&in_values)?,
            words: metadata(&in_words)?,
            relayout: Relayout {
                batches: batch_dims,
                extents: word_extents,
                tiles,
            },
            word_count,
            per_word,
        })
    }
}

/// Elements one buffer stored as `stored` takes, its padding included: its coarsest dim's
/// extent times its stride, so a staggered buffer's last piece is padded as every other is and
/// what follows it starts a whole number of transactions on. The extents' product where its dims
/// lie back to back; zero for a buffer of no element.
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

/// A fresh storage-tiled tensor of `shape`, its trailing dims named by `dimensions`, stored as
/// `storage` states and as [`tile`] would store a tensor of that shape: the buffer allocated, its
/// contents unwritten. What a kernel writing its output straight into storage tiles is handed, so
/// no relayout of a tensor in rows follows it. `packed` and the result's units are [`tile`]'s.
///
/// # Errors
///
/// As [`tile`], but for a source: a shape of fewer dims than its dimensions, a packed statement
/// over no dimensions, of words that are not `u32`, or whose word is not its finest stored tile, or
/// a partitioning that does not close the tensor in whole tiles or is deeper than a tiling records.
#[allow(clippy::result_large_err)]
pub fn empty(
    client: &Client,
    shape: &[usize],
    dimensions: &[Dimension],
    dtype: ElemType,
    packed: Option<Field>,
    storage: StoragePartitioning,
) -> Result<TensorHandle, MatmulSetupError> {
    let stored = StoredStatement::new(shape, dimensions, dtype, packed, storage)?;
    let handle = client.empty(stored.elements * dtype.size());
    Ok(TensorHandle::from_metadata(handle, stored.values, dtype))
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
    ///
    /// # Errors
    ///
    /// As [`empty`].
    #[allow(clippy::result_large_err)]
    pub fn new(
        shape: &[usize],
        dimensions: &[Dimension],
        dtype: ElemType,
        packed: Option<Field>,
        storage: StoragePartitioning,
    ) -> Result<Self, MatmulSetupError> {
        let refused =
            |why: String| MatmulSetupError::InvalidConfig(Box::new(format!("stored: {why}")));
        let layout = StoredLayout::new(shape, dimensions, dtype, packed, &storage, refused)?;
        Ok(Self {
            values: layout.values,
            elements: layout.word_count,
        })
    }
}

/// How the source's column dimension maps to the stored one ([`tile`]): as stored, or interleaved
/// in pairs of runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StoredColumns {
    /// Each column where the source holds it.
    #[default]
    AsStored,
    /// The source's `[first half | second half]` along `dimension` stored in pairs of runs of
    /// `run`: stored column `c · 2run + h · run + j` holds source column `h · n/2 + c · run + j`,
    /// `n` the extent along `dimension`. What a weight whose columns are a gate then an up is
    /// stored as for a product gated as its boxes drain.
    PairRuns { dimension: Dimension, run: usize },
}

/// Store a tensor as `storage` states, its trailing dims named by `dimensions` (the dims ahead stay
/// plain and coarsest, one batch each). `packed` says the values sit `field.per_word()` to a `u32`
/// along the last of `dimensions`: the word must then be the finest stored tile, and the words move
/// whole. `src` and the result are stated in values, as every packed binding is.
///
/// ```ignore
/// // NVFP4 values [n, k/16, 16], 8 to a word along KI, loaded 16 values by 2 columns.
/// let storage = StorageLevels::new(&[(KI, 8)]).tile(&[(KI, 2), (N, 2)]).grid(&[KI, KB, N]);
/// let stored = tile(&client, w.binding(), &[N, KB, KI], u32, Some(E2M1.into()), storage, AsStored)?;
/// ```
///
/// Under [`StoredColumns::PairRuns`] the source is read along its `dimension` in pairs of runs, as
/// a strided view `[n/(2run), 2, run]` of that dim flattened back into it: no copy beyond the
/// relayout itself.
///
/// # Errors
///
/// A source already storage-tiled or of fewer dims than its dimensions, a packed source over no
/// dimensions, of words that are not `u32`, whose word is not the finest stored tile or whose last
/// named dim is not its contiguous one, or a partitioning that does not close the tensor in whole
/// tiles or is deeper than a tiling records; under [`StoredColumns::PairRuns`], a `2 · run` that
/// does not divide the extent along `dimension`, a `dimension` the words pack along or that
/// `dimensions` does not name, or a source with dims ahead of its named ones.
#[allow(clippy::result_large_err)]
pub fn tile(
    client: &Client,
    src: TensorBinding,
    dimensions: &[Dimension],
    dtype: ElemType,
    packed: Option<Field>,
    storage: StoragePartitioning,
    columns: StoredColumns,
) -> Result<TensorHandle, MatmulSetupError> {
    let refused = |why: String| MatmulSetupError::InvalidConfig(Box::new(format!("tile: {why}")));
    if src.tiling.is_tiled() {
        return Err(refused(
            "the source is already storage-tiled; untile it first".to_string(),
        ));
    }
    let layout = StoredLayout::new(&src.shape, dimensions, dtype, packed, &storage, refused)?;
    // The layout refuses a source of fewer dims than its dimensions, and a packed one over no
    // dimensions.
    let rank = src.shape.len();
    if packed.is_some() && src.strides[rank - 1] != 1 {
        return Err(refused(format!(
            "the words pack along {:?}, which is not the source's contiguous dim",
            dimensions[dimensions.len() - 1]
        )));
    }
    let handle = client.empty(layout.word_count * dtype.size());
    let dst = TensorHandle::from_metadata(handle.clone(), layout.words, dtype);
    let mut src_words = src;
    for (d, stride) in src_words.strides.iter_mut().enumerate() {
        if d + 1 < rank {
            *stride /= layout.per_word;
        }
    }
    src_words.shape[rank - 1] /= layout.per_word;
    let source = match columns {
        StoredColumns::AsStored => Source::AsStored(src_words),
        StoredColumns::PairRuns { dimension, run } => {
            let position = dimensions.iter().position(|&named| named == dimension);
            let (Some(position), true) = (position, rank == dimensions.len()) else {
                return Err(refused(format!(
                    "pairs of runs along {dimension:?} need it named, and no dims ahead of {dimensions:?}"
                )));
            };
            if packed.is_some() && position + 1 == rank {
                return Err(refused(format!(
                    "pairs of runs along {dimension:?}, which the words pack along"
                )));
            }
            let extent = src_words.shape[position];
            if run == 0 || !extent.is_multiple_of(2 * run) {
                return Err(refused(format!(
                    "pairs of runs of {run} do not divide {extent} along {dimension:?}"
                )));
            }
            Source::PairRuns(Box::new(PairRunsSource::new(
                src_words, dimensions, position, run,
            )))
        }
    };
    layout
        .relayout
        .launch(client, source, dst.binding(), dtype)?;
    Ok(TensorHandle::from_metadata(handle, layout.values, dtype))
}

/// Lay a storage-tiled tensor of plain values back out row-major, every logical dim in order.
///
/// # Errors
///
/// A source that is not storage-tiled.
#[allow(clippy::result_large_err)]
pub fn untile(
    client: &Client,
    src: TensorBinding,
    dtype: ElemType,
) -> Result<TensorHandle, MatmulSetupError> {
    let refused = |why: String| MatmulSetupError::InvalidConfig(Box::new(format!("untile: {why}")));
    if !src.tiling.is_tiled() {
        return Err(refused("the source is not storage-tiled".to_string()));
    }
    let logical = Metadata::new(src.shape.clone(), src.strides.clone())
        .with_tiling(src.tiling)
        .and_then(|metadata| metadata.logical_shape())
        .map_err(|e| refused(format!("{e:?}")))?;
    // Leading dims stored in one piece, listed ahead, are batches; the rest are named, each dim's
    // outermost stored tile its extent over its grid's count, the grid being its coarsest piece.
    let dims = src.tiling.physical_dims(logical.len());
    let batches = (0..dims.len())
        .take_while(|&dim| dims[dim].as_slice() == [dim])
        .count();
    let extents: Vec<(Dimension, usize)> = (batches..logical.len())
        .map(|d| (Dimension(d as u8), logical[d]))
        .collect();
    let tiles: Vec<(Dimension, usize)> = (batches..logical.len())
        .map(|d| (Dimension(d as u8), logical[d] / src.shape[dims[d][0]]))
        .collect();
    let relayout = Relayout {
        batches: logical[..batches].to_vec(),
        extents,
        tiles,
    };
    let dst = TensorHandle::empty(client, logical, dtype);
    relayout.launch(client, Source::AsStored(src), dst.clone().binding(), dtype)?;
    Ok(dst)
}

/// What a relayout reads: a binding as it lies, or one read along a dimension in pairs of runs.
enum Source {
    AsStored(TensorBinding),
    PairRuns(Box<PairRunsSource>),
}

/// A source read along one of its named dims in pairs of runs ([`StoredColumns::PairRuns`]): the
/// binding's view `[.., n/(2run), 2, run, ..]` of that dim, and the projection flattening the
/// view's three dims back into it.
struct PairRunsSource {
    view: TensorBinding,
    projection: Projection,
}

impl PairRunsSource {
    /// `src`, whose dims are `dimensions`, read along the one at `position` in pairs of runs of
    /// `run`.
    ///
    /// # Assumptions
    ///
    /// `src` has a dim for each of `dimensions`, and `2 · run` divides the extent at `position`.
    fn new(src: TensorBinding, dimensions: &[Dimension], position: usize, run: usize) -> Self {
        let (extent, stride) = (src.shape[position], src.strides[position]);
        let pairs = extent / (2 * run);
        // Three dimensions no named one takes: the pair, the half and the run.
        let [pair, half, inside]: [Dimension; 3] = (0..=u8::MAX)
            .map(Dimension)
            .filter(|dimension| !dimensions.contains(dimension))
            .take(3)
            .collect::<Vec<_>>()
            .try_into()
            .expect("a byte names more dimensions than a relayout takes");
        let mut view = src;
        let (mut shape, mut strides) = (view.shape.to_vec(), view.strides.to_vec());
        shape.splice(position..=position, [pairs, 2, run]);
        strides.splice(
            position..=position,
            [run * stride, (extent / 2) * stride, stride],
        );
        view.shape = shape.into();
        view.strides = strides.into();
        let axes: Vec<Dimension> = dimensions[..position]
            .iter()
            .copied()
            .chain([pair, half, inside])
            .chain(dimensions[position + 1..].iter().copied())
            .collect();
        let projection = axes
            .iter()
            .fold(Projection::axes(), |builder, &axis| builder.axis(axis))
            .build()
            .flattened(
                dimensions[position],
                &[(pair, pairs), (half, 2), (inside, run)],
            );
        Self { view, projection }
    }
}

/// The relayout both directions share: a space over the named dimensions (and one cell of each
/// batch) cut by one level, the outermost stored tile, a cube of one plane per tile.
struct Relayout {
    /// The batch dims ahead of the named dimensions, plain and coarsest.
    batches: Vec<usize>,
    /// The named dimensions and their extents.
    extents: Vec<(Dimension, usize)>,
    /// The outermost stored tile along each named dimension.
    tiles: Vec<(Dimension, usize)>,
}

impl Relayout {
    /// Launch `dst = src`. Each side's binding says whether it is the tiled one, which decodes the
    /// levels inside that tile.
    fn launch(
        &self,
        client: &Client,
        src: Source,
        dst: TensorBinding,
        dtype: ElemType,
    ) -> Result<(), MatmulSetupError> {
        let Self {
            batches,
            extents,
            tiles,
        } = self;
        let named: Vec<Dimension> = extents.iter().map(|&(dimension, _)| dimension).collect();
        // Batch dimensions the named ones leave free.
        let batch_dimensions: Vec<Dimension> = (0..=u8::MAX)
            .map(Dimension)
            .filter(|dimension| !named.contains(dimension))
            .take(batches.len())
            .collect();
        let batch: Vec<(Dimension, usize)> = batch_dimensions
            .iter()
            .copied()
            .zip(batches.iter().copied())
            .filter(|&(_, b)| b > 1)
            .collect();
        let space = Space::new(&batch.iter().chain(extents).copied().collect::<Vec<_>>());
        let level = Levels::leaf(tiles)
            .cubes(&named)
            .batches(&batch.iter().map(|&(a, _)| a).collect::<Vec<_>>())
            .build()
            .remove(0);
        let partitioning = Partitioning::new(space, vec![level.clone()]);
        let cube_count = partitioning.cube_count();
        let cube_dim = CubeDim::new_1d(client.properties().hardware.plane_size_max);
        let concrete = partitioning.space().clone();
        let launch = Launcher::new(
            client,
            partitioning.all_dynamic(),
            &concrete,
            Grid::Stated {
                cube_count: cube_count.clone(),
                cube_dim,
            },
        )?;
        // A line runs along the innermost named dimension when both sides end with it, and a
        // source read in pairs of runs is read a value at a time.
        let innermost = named[named.len() - 1];
        let dst_geometry = Geometry::from(&dst);
        let dst_labels = dst_geometry.labels(&named)?;
        let v = match &src {
            Source::AsStored(src) => {
                let src_geometry = Geometry::from(src);
                let src_labels = src_geometry.labels(&named)?;
                match (src_labels.last(), dst_labels.last()) {
                    (Some(&s), Some(&d)) if s == innermost && d == innermost => launch.vector_size(
                        innermost,
                        &[(&src_geometry, &src_labels), (&dst_geometry, &dst_labels)],
                        dtype.size(),
                    ),
                    _ => 1,
                }
            }
            Source::PairRuns(_) => 1,
        };
        let bind = |binding| {
            launch
                .arg(binding, dtype)
                .dimensions(&named)
                .batches(&batch_dimensions)
                .vectorize(v)
                .build()
        };
        let s = match src {
            Source::AsStored(src) => bind(src)?,
            Source::PairRuns(source) => launch
                .arg(source.view, dtype)
                .gathered(source.projection)
                .vectorize(v)
                .build()?,
        };
        let d = bind(dst)?;
        relayout::launch(
            client,
            cube_count,
            cube_dim,
            v,
            s.arg(),
            d.arg(),
            launch.partitioning_arg(),
            level,
            dtype,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::tile_words;
    use cubecl::features::MmaConfig;
    use cubecl::ir::EnumSet;
    use cubecl::ir::{ElemType, FloatKind};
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
}
