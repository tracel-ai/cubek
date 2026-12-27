//! TMA descriptor binding for [`StoredTensor`]: packed words and block scales in rows or tile
//! order.

use super::base::{StoredTensor, WORD, block_scale_tensor, packed_ref};
use super::bind;
use super::view;
use core::marker::PhantomData;
use cubecl::prelude::{TensorMapArg, TensorMapSwizzle};
use cubecl::tile::launch::{Decline, TmaCoordinates, TmaTerm};
use cubecl::tile::layout::PhysicalAxisMap;
use cubecl::tile::{Dimension, Launcher, Projection, TileTensorLaunch};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides};
use cubek_std::launch::tma::{swizzle_span_bytes, tma_meta_tiled};
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::{BlockScales, Operand, OuterScale};
use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
use cubek_std::matmul_dimensions::{K, S, blocked};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// What should hold of the words the TMA engine fills from.
const TMA_FILLS_FROM_ROWS: &str =
    "the TMA engine fills from words in rows, or in tiles laid row by row";

/// What should hold of the roles a box lands.
const TMA_LANDS_THE_ROLES_LAID: &str =
    "a box lands a weight's columns in the roles they are laid in, every role of its rows together";

/// What should hold of a stage the TMA engine fills from words in tiles.
const TMA_STAGE_OF_WHOLE_TILES: &str = "a stage the TMA engine fills from words in tiles is whole \
     tiles along its rows, and whole tiles or a part dividing one along k";

/// What should hold of a stage the TMA engine fills from scales in tiles.
const TMA_STAGE_OF_WHOLE_STRIPS: &str =
    "a stage the TMA engine fills from scales in tiles is whole strips of a tile's rows";

/// What should hold of a packed matrix the TMA engine fills from.
const TMA_FILLS_FROM_ONE_SLAB: &str =
    "the TMA engine fills from no stack: a stack is read slab by slab";

/// What should hold of a packed matrix without a dynamic row window when TMA fills from rows.
const TMA_FILLS_UNWINDOWED: &str = "the TMA engine fills from whole rows, not a dynamic row window";

/// What should hold of words in rows the TMA engine fills from.
const TMA_ROWS_DENSE: &str = "rows of words the TMA engine fills from are one dense run each";

/// What should hold of the swizzle row span dividing both total and stage word widths.
const TMA_ROW_SPAN_DIVIDES_STAGE: &str =
    "a TMA swizzle row span must be positive and divide both k words and stage words";

/// What should hold of block scales when a TMA descriptor binds paired column roles.
const PAIRED_ROLES_REQUIRES_TILED_SCALES: &str =
    "binding paired column roles by TMA requires block scales stored in tiles";

/// Where a stage lands in a descriptor over tiles whose strips the roles of a weight's columns
/// share ([`role_axes`]).
struct RoleAxes {
    terms: [Vec<TmaTerm>; 2],
    extents: Vec<u32>,
    blocks_at: usize,
}

/// Binds a packed [`StoredTensor`] under `launcher` using TMA descriptors over rows or row-by-row
/// tiles.
#[expect(
    clippy::too_many_arguments,
    reason = "a descriptor's stage is its rows, its depth and its swizzle, beside the reads"
)]
pub fn bind_by_tma(
    tensor: &StoredTensor,
    launcher: &Launcher,
    operand: Operand,
    width: usize,
    (stage_rows, roles): (usize, ColumnRoles),
    stage_k: usize,
    swizzle: TensorMapSwizzle,
    scales: BlockScales,
) -> Result<TileTensorLaunch, Decline> {
    let packed = packed_ref(tensor);
    let outer = OuterScale::Factored;
    let across = view::other_dimension(tensor, K);
    let values_dimensions = tile_order::values_dimensions(across);
    let order = packed.tiles.map(|tiles| tiles.order);
    let words = match (order, roles) {
        (None, ColumnRoles::Single) => {
            words_by_tma_in_rows(tensor, stage_rows, stage_k, swizzle, &values_dimensions)?
        }
        (None, _) => return Breakable::broken(TMA_LANDS_THE_ROLES_LAID),
        (Some(order), _) if order.words() == TileWords::RowByRow => {
            words_by_tma_in_tiles(tensor, order, (stage_rows, roles), stage_k, swizzle)?
        }
        (Some(_), _) => return Breakable::broken(TMA_FILLS_FROM_ROWS),
    }
    .served_wide(width / packed.scheme.num_quants())
    .packed(packed.scheme.value);
    let lined = packed.lined;
    let rows_along = view::other_dimension(tensor, lined);
    let rows = tensor.matrix_extent(rows_along);
    let words_dimensions = order.map_or(values_dimensions.to_vec(), |order| {
        order.in_roles(roles).values_dimensions(across)
    });
    let tiled_along = operand
        .scaled_along()
        .expect("a block-scaled matrix groups one of its dimensions");
    let (blocks_dimension, inside) = blocked(tiled_along);
    let blocks = tensor.matrix_extent(tiled_along) / launcher.space().extent(inside);
    let scale_rows = PhysicalAxisMap::of(blocked(rows_along).1);
    let by_role = roles != ColumnRoles::Single;
    if (by_role || order.is_some_and(|order| order.roles() != ColumnRoles::Single))
        && !order.is_some_and(TileOrder::scales_in_tiles)
    {
        return Breakable::broken(PAIRED_ROLES_REQUIRES_TILED_SCALES);
    }
    let scales_dimensions = order.map_or_else(
        || tile_order::scales_dimensions(across).to_vec(),
        |order| order.in_roles(roles).scales_dimensions(across),
    );
    let outer_scales = bind::outer_scales(tensor, launcher, &words_dimensions, tiled_along)?;
    match scales {
        BlockScales::Fields if tensor.read_as(operand).reads_scales_alone() => {
            let block_scales = bind::scales_alone(
                tensor,
                launcher,
                (rows, blocks),
                scale_rows,
                blocks_dimension,
                &scales_dimensions,
                by_role,
            )
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?
            .arg();
            Ok(bind::under_scales(words, block_scales, outer_scales, outer))
        }
        BlockScales::Fields => {
            let field = bind::block_scale_field(tensor);
            let block_scales = bind::scale_fields(
                tensor,
                &operand,
                launcher,
                (rows, blocks),
                scale_rows,
                blocks_dimension,
                &scales_dimensions,
                by_role,
            )
            .packed(field)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?
            .arg();
            Ok(bind::under_scales(words, block_scales, outer_scales, outer))
        }
        BlockScales::Words if operand.tile_order().is_some_and(TileOrder::scales_in_tiles) => {
            let order = operand
                .tile_order()
                .expect("scales in tiles are a tile order's");
            let scale_dimensions = [blocked(rows_along).1, blocks_dimension];
            let block_scales = scale_words_by_tma_in_tiles(
                tensor,
                &operand,
                order,
                (stage_rows, roles),
                scale_dimensions,
                blocks,
            )?;
            Ok(bind::under_scales(words, block_scales, outer_scales, outer))
        }
        BlockScales::Words => bind::scale_words(
            tensor,
            &operand,
            launcher,
            scale_rows,
            blocks_dimension,
            blocks,
        )
        .map(|block_scales| bind::under_scales(words, block_scales, outer_scales, outer))
        .or_broken(ADMITTED_PLAN_RUNS),
    }
}

fn words_by_tma_in_tiles(
    tensor: &StoredTensor,
    order: TileOrder,
    (stage_rows, stage_roles): (usize, ColumnRoles),
    stage_k: usize,
    swizzle: TensorMapSwizzle,
) -> Result<TileTensorLaunch, Decline> {
    let packed = packed_ref(tensor);
    if packed.stack.is_some() {
        return Breakable::broken(TMA_FILLS_FROM_ONE_SLAB);
    }
    let (tile_k, tile_rows) = order.tile();
    let across = view::other_dimension(tensor, K);
    let (k, rows_across) = (tensor.matrix_extent(K), tensor.matrix_extent(across));
    if stage_rows == 0
        || stage_k == 0
        || !(stage_k.is_multiple_of(tile_k) || tile_k.is_multiple_of(stage_k))
        || !stage_rows.is_multiple_of(tile_rows)
    {
        return Breakable::broken(TMA_STAGE_OF_WHOLE_TILES);
    }
    let axes = role_axes(order, (stage_rows, stage_roles), rows_across)?;
    let laid = order.roles().count();
    let run = stage_k / order.values_per_word();
    let tile_words = tile_k / order.values_per_word();
    let stored = order.words_in_tiles(k, rows_across);
    let (shape, strides) = (stored.shape(), stored.strides());
    let metadata = Metadata::new(
        [laid, shape[0] / laid, shape[2], shape[1], shape[3]],
        [
            strides[0],
            strides[0] * laid,
            strides[2],
            strides[1],
            strides[3],
        ],
    );
    let (tiles_across, run) = match run.is_multiple_of(tile_words) {
        true => (run / tile_words, tile_words),
        false => (1, run),
    };
    let box_dims = Shape::from([
        stage_roles.count(),
        stage_rows / tile_rows,
        tile_rows,
        tiles_across,
        run,
    ]);
    let map = TensorMapArg {
        tensor: packed.words.bound_as(stored).into_tensor_arg(),
        metadata: tma_meta_tiled(metadata, box_dims, WORD, swizzle),
        _kind: PhantomData,
    };
    let along_k = TmaTerm::dimension(axes.blocks_at).times(order.block() as u32);
    let [role, strip] = axes.terms;
    let coordinates = TmaCoordinates {
        axes: vec![
            role,
            strip,
            vec![],
            vec![along_k.over(tile_k as u32)],
            vec![
                along_k
                    .modulo(tile_k as u32)
                    .over(order.values_per_word() as u32),
            ],
        ],
    };
    Ok(TileTensorLaunch::tensor_map_folded(
        map,
        &order.in_roles(stage_roles).values_dimensions(across),
        &[
            axes.extents.as_slice(),
            &[(k / order.block()) as u32, order.block() as u32],
        ]
        .concat(),
        coordinates,
    ))
}

fn scale_words_by_tma_in_tiles(
    tensor: &StoredTensor,
    operand: &Operand,
    order: TileOrder,
    (stage_rows, stage_roles): (usize, ColumnRoles),
    [rows, blocks_dimension]: [Dimension; 2],
    blocks: usize,
) -> Result<TileTensorLaunch, Decline> {
    if packed_ref(tensor).stack.is_some() {
        return Breakable::broken(TMA_FILLS_FROM_ONE_SLAB);
    }
    let (tile_k, tile_rows) = order.tile();
    if stage_rows == 0 || !stage_rows.is_multiple_of(tile_rows) {
        return Breakable::broken(TMA_STAGE_OF_WHOLE_STRIPS);
    }
    let across = view::other_dimension(tensor, K);
    let (k, rows_across) = (tensor.matrix_extent(K), tensor.matrix_extent(across));
    let axes = role_axes(order, (stage_rows, stage_roles), rows_across)?;
    let laid = order.roles().count();
    let stored = order.scale_words_in_tiles(k, rows_across);
    let (shape, strides) = (stored.shape(), stored.strides());
    let metadata = Metadata::new(
        [laid, shape[0] / laid, shape[1], shape[2]],
        [strides[0], strides[0] * laid, strides[1], strides[2]],
    );
    let box_dims = Shape::from([stage_roles.count(), stage_rows / tile_rows, 1, shape[2]]);
    let map = TensorMapArg {
        tensor: block_scale_tensor(tensor)
            .bound_as(stored)
            .into_tensor_arg(),
        metadata: tma_meta_tiled(metadata, box_dims, WORD, TensorMapSwizzle::None),
        _kind: PhantomData,
    };
    let [role, strip] = axes.terms;
    let coordinates = TmaCoordinates {
        axes: vec![
            role,
            strip,
            vec![TmaTerm::dimension(axes.blocks_at).over((tile_k / order.block()) as u32)],
            vec![],
        ],
    };
    let per_word = operand.scales_per_word();
    let held = match stage_roles {
        ColumnRoles::Single => vec![],
        _ => vec![S],
    };
    let dimensions = [held.as_slice(), &[rows, blocks_dimension]].concat();
    let maps: Vec<_> = dimensions
        .iter()
        .map(|&dimension| match dimension == blocks_dimension {
            true => PhysicalAxisMap::of(dimension).over(per_word),
            false => PhysicalAxisMap::of(dimension),
        })
        .collect();
    Ok(TileTensorLaunch::tensor_map_with_coordinates_through(
        map,
        Projection::new(&dimensions, &maps),
        &[axes.extents.as_slice(), &[blocks as u32]].concat(),
        coordinates,
    )
    .words(bind::block_scale_field(tensor)))
}

fn role_axes(
    order: TileOrder,
    (stage_rows, stage_roles): (usize, ColumnRoles),
    rows_across: usize,
) -> Result<RoleAxes, Decline> {
    if rows_across == 0 || stage_rows == 0 {
        return Breakable::broken(TMA_LANDS_THE_ROLES_LAID);
    }
    let laid = order.roles();
    let tile_rows = order.tile().1 as u32;
    let Some(role_rows) = laid.role_width(rows_across) else {
        return Breakable::broken(TMA_LANDS_THE_ROLES_LAID);
    };
    let strip = |position: usize| TmaTerm::dimension(position).over(tile_rows);
    match (stage_roles, laid) {
        (ColumnRoles::Single, ColumnRoles::Single) => Ok(RoleAxes {
            terms: [vec![], vec![strip(0)]],
            extents: vec![rows_across as u32],
            blocks_at: 1,
        }),
        (ColumnRoles::Single, _) if role_rows.is_multiple_of(stage_rows) => Ok(RoleAxes {
            terms: [
                vec![TmaTerm::dimension(0).over(role_rows as u32)],
                vec![strip(0).modulo(role_rows as u32)],
            ],
            extents: vec![rows_across as u32],
            blocks_at: 1,
        }),
        (held, laid) if held == laid && held != ColumnRoles::Single => Ok(RoleAxes {
            terms: [vec![TmaTerm::dimension(0)], vec![strip(1)]],
            extents: vec![laid.count() as u32, role_rows as u32],
            blocks_at: 2,
        }),
        _ => Breakable::broken(TMA_LANDS_THE_ROLES_LAID),
    }
}

fn words_by_tma_in_rows(
    tensor: &StoredTensor,
    stage_rows: usize,
    stage_k: usize,
    swizzle: TensorMapSwizzle,
    values_dimensions: &[Dimension; 3],
) -> Result<TileTensorLaunch, Decline> {
    let packed = packed_ref(tensor);
    if packed.stack.is_some() {
        return Breakable::broken(TMA_FILLS_FROM_ONE_SLAB);
    }
    if packed.window.is_some() {
        return Breakable::broken(TMA_FILLS_UNWINDOWED);
    }
    let across = view::other_dimension(tensor, K);
    let (k, rows) = (tensor.matrix_extent(K), tensor.matrix_extent(across));
    let per_word = packed.scheme.num_quants();
    let block = tensor
        .operand()
        .scale(K)
        .expect("a block-scaled matrix groups k");
    let words_k = k / per_word;
    if packed.words.row_step().unwrap_or(words_k) != words_k {
        return Breakable::broken(TMA_ROWS_DENSE);
    }
    let stage_words = stage_k / per_word;
    let row = swizzle_span_bytes(swizzle)
        .map_or(stage_words, |span| span / size_of::<u32>())
        .min(stage_words);
    if row == 0 || !words_k.is_multiple_of(row) || !stage_words.is_multiple_of(row) {
        return Breakable::broken(TMA_ROW_SPAN_DIVIDES_STAGE);
    }
    let metadata = Metadata::new(
        Shape::new([rows, words_k / row, row]),
        Strides::new(&[words_k, row, 1]),
    );
    let map = TensorMapArg {
        tensor: packed.words.rows(rows, words_k).into_tensor_arg(),
        metadata: tma_meta_tiled(
            metadata,
            Shape::new([stage_rows, stage_words / row, row]),
            WORD,
            swizzle,
        ),
        _kind: PhantomData,
    };
    let coordinates = TmaCoordinates {
        axes: vec![
            vec![TmaTerm::dimension(0)],
            vec![
                TmaTerm::dimension(1)
                    .times((block / per_word) as u32)
                    .over(row as u32),
            ],
            vec![],
        ],
    };
    Ok(TileTensorLaunch::tensor_map_folded(
        map,
        values_dimensions,
        &[rows as u32, (k / block) as u32, block as u32],
        coordinates,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::super::PlainTensor;
    use super::super::base::StoredTiles;
    use super::*;
    use cubecl::ir::{ElemType, UIntKind};
    use cubek_std::layout::tile_order::nvfp4_scheme;
    use cubek_std::matmul_dimensions::N;
    use cubek_test_utils::client;

    const DEPTH: usize = 256;
    const ROWS: usize = 24;

    fn in_tiles() -> TileOrder {
        TileOrder::laid(&nvfp4_scheme(), TileWords::RowByRow, (128, 8))
            .expect("NVFP4 is tile order")
    }

    fn matrix_in_tiles() -> StoredTensor {
        let client = client();
        let u8s = ElemType::UInt(UIntKind::U8);
        StoredTensor::new(
            PlainTensor::zeros(&client, &[ROWS, DEPTH / 8], [DEPTH / 8, 1], WORD),
            PlainTensor::zeros(&client, &[ROWS, DEPTH / 16], [DEPTH / 16, 1], u8s),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], WORD)),
            nvfp4_scheme(),
            K,
            Some(StoredTiles {
                order: in_tiles(),
                across: N,
                words: 4,
            }),
            [(K, DEPTH), (N, ROWS)],
        )
    }

    #[test]
    fn a_stack_in_tiles_is_landed_by_no_descriptor() {
        let order = in_tiles();
        let stack = matrix_in_tiles().stacked(3, N).expect("whole strips");
        let landed = words_by_tma_in_tiles(
            &stack,
            order,
            (8, ColumnRoles::Single),
            128,
            TensorMapSwizzle::None,
        );
        assert_eq!(
            landed.err(),
            Some(Decline::Broken {
                condition: TMA_FILLS_FROM_ONE_SLAB,
                cause: None,
            })
        );
    }

    #[test]
    fn a_windowed_packed_matrix_is_declined_by_tma_rows() {
        let scheme = cubecl::quant::scheme::QuantScheme::default()
            .with_value(cubecl::quant::scheme::QuantValue::Q4S)
            .with_levels([cubecl::quant::scheme::BlockScale::per_block(
                [32, 1],
                cubecl::quant::scheme::ScaleDtype::F16,
            )])
            .with_store(cubecl::quant::scheme::QuantStore::PackedU32(1));
        let client = client();
        let f16_elem = ElemType::Float(cubecl::ir::FloatKind::F16);
        let windowed = StoredTensor::new(
            PlainTensor::zeros(&client, &[16, 16], [16, 1], WORD),
            PlainTensor::zeros(&client, &[16, 4], [4, 1], f16_elem),
            None,
            scheme,
            K,
            None,
            [(K, 128), (N, 16)],
        )
        .window(4, 8)
        .expect("valid window");
        let dims = tile_order::values_dimensions(N);
        let err = words_by_tma_in_rows(&windowed, 8, 64, TensorMapSwizzle::None, &dims)
            .err()
            .expect("windowed packed matrix should decline TMA rows");
        assert!(matches!(
            err,
            Decline::Broken {
                condition: TMA_FILLS_UNWINDOWED,
                ..
            }
        ));
    }

    #[test]
    fn role_axes_rejects_zero_rows() {
        let order = in_tiles();
        assert!(matches!(
            role_axes(order, (8, ColumnRoles::Single), 0),
            Err(Decline::Broken { .. })
        ));
        assert!(matches!(
            role_axes(order, (0, ColumnRoles::Single), 24),
            Err(Decline::Broken { .. })
        ));
    }

    #[test]
    fn bind_by_tma_rejects_paired_roles_without_tiled_scales() {
        use cubecl::tile::launch::Grid as TileGrid;
        use cubecl::tile::{Levels, Partitioning, Space};
        use cubek_std::matmul_dimensions::{KB, KI, NI};

        let client = client();
        let scheme = nvfp4_scheme();
        let (rows, depth) = (32, 128);
        let order = TileOrder::laid(&scheme, TileWords::RowByRow, (32, 8))
            .expect("NVFP4 lays a 32 x 8 tile")
            .in_roles(ColumnRoles::Pairs);
        assert!(!order.scales_in_tiles());
        let tensor = StoredTensor::new(
            PlainTensor::zeros(&client, &[rows, depth / 8], [depth / 8, 1], WORD),
            PlainTensor::zeros(
                &client,
                &[rows, depth / 16],
                [depth / 16, 1],
                ElemType::UInt(UIntKind::U8),
            ),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], WORD)),
            scheme,
            K,
            Some(StoredTiles {
                order,
                across: N,
                words: 4,
            }),
            [(K, depth), (N, rows)],
        );
        let operand = tensor.operand();
        let space = Space::new(&[(S, 2), (NI, rows / 2), (KB, depth / 16), (KI, 16)]);
        let levels = Levels::leaf(&[(S, 2), (NI, 8), (KB, 2), (KI, 16)])
            .cubes(&[NI])
            .build();
        let partitioning = Partitioning::new(space.clone(), levels);
        let launcher = Launcher::new(&client, partitioning, &space, TileGrid::FromLevels)
            .expect("launcher builds for paired tiled space");
        let err = bind_by_tma(
            &tensor,
            &launcher,
            operand,
            32,
            (8, ColumnRoles::Pairs),
            32,
            TensorMapSwizzle::None,
            BlockScales::Words,
        )
        .err()
        .expect("paired TMA binding must reject untiled scales");
        assert_eq!(
            err,
            Decline::Broken {
                condition: PAIRED_ROLES_REQUIRES_TILED_SCALES,
                cause: None,
            }
        );
    }
}
