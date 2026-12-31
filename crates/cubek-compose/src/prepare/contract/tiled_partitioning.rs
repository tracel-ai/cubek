//! Partitioning wrapper ([`TiledPartitioning`]) carrying cube-box space, distributed batch
//! dimensions, rows kind, grouped-rows metadata, and storage-tile overhang validation.

use cubecl::CubeCount;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Level, Levels, Partitioning, Space};
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::cube::MatmulCubeSpace;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulDimensionsKind, MatmulOperand, MatmulOperands, MatmulRowsKind, MatmulStage,
};
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::BlockScales;
use cubek_std::layout::tile_order::{self, TileOrder};
use cubek_std::matmul_dimensions::{K, KB, KI, M, MB, MI, N, NB, NI, S, blocked};

use crate::prepare::extract::StageExtractor;

use super::specs::{
    MATMUL_BOX_OTHER_THAN_ROW_GROUP, MATMUL_GROUPED_ROWS_SWIZZLED, MATMUL_PACKED_WALK_PAST_K,
    MATMUL_STORAGE_TILE_OVERHANGS, TiledContractProblem, TiledIndex,
};

/// Partitioning wrapper for tiled contractions carrying cube-box space, batch dimensions, rows kind,
/// and grouped-rows metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledPartitioning {
    partitioning: Partitioning,
    cube: Space,
    /// Batch dimensions distributed across the launch grid. Arrival Usage.
    batch_dimensions: Vec<Dimension>,
    rows_kind: MatmulRowsKind,
    dimensions_kind: MatmulDimensionsKind,
    grouped: Option<Dimension>,
}

impl TiledPartitioning {
    /// Creates a [`TiledPartitioning`] over `partitioning` and its cube box `cube`.
    pub fn new(
        partitioning: Partitioning,
        cube: Space,
        batch_dimensions: Vec<Dimension>,
        rows_kind: MatmulRowsKind,
    ) -> Self {
        let dimensions_kind = MatmulDimensionsKind::from_space(partitioning.space());
        Self {
            partitioning,
            cube,
            batch_dimensions,
            rows_kind,
            dimensions_kind,
            grouped: None,
        }
    }

    /// Marks `rows` as a grouped-rows dimension not cut by any level.
    pub fn with_grouped_rows(mut self, rows: Dimension) -> Self {
        self.grouped = Some(rows);
        self
    }

    /// Creates a [`TiledPartitioning`] whose cube box is `partitioning.box_of(ComputeScope::Cube)`.
    pub fn of_cubes(
        partitioning: Partitioning,
        batch_dimensions: Vec<Dimension>,
        rows_kind: MatmulRowsKind,
    ) -> Self {
        let cube = partitioning.box_of(ComputeScope::Cube);
        Self::new(partitioning, cube, batch_dimensions, rows_kind)
    }

    /// Creates a [`TiledPartitioning`] whose outermost level spans launch planes in `order`.
    pub fn of_launch_planes(
        partitioning: Partitioning,
        order: &PlaneOrder,
        batch_dimensions: Vec<Dimension>,
        rows_kind: MatmulRowsKind,
    ) -> Self {
        let plane = partitioning.box_of(ComputeScope::Plane);
        let cube = Space::new(
            &plane
                .extents()
                .map(|(dim, ext)| (dim, ext * order.block_along(dim)))
                .collect::<Vec<_>>(),
        );
        Self::new(partitioning, cube, batch_dimensions, rows_kind)
    }

    /// Returns the underlying tile [`Partitioning`].
    pub fn as_tile(&self) -> &Partitioning {
        &self.partitioning
    }

    /// Consumes `self` and returns the underlying concrete tile [`Partitioning`].
    pub fn into_tile(self) -> Partitioning {
        self.partitioning
    }

    /// Returns the concrete problem [`Space`].
    pub fn space(&self) -> &Space {
        self.partitioning.space()
    }

    /// Returns the innermost leaf box.
    pub fn leaf(&self) -> Space {
        self.partitioning.leaf()
    }

    /// Returns the rows kind (`Tiled` or `Whole`).
    pub const fn rows_kind(&self) -> MatmulRowsKind {
        self.rows_kind
    }

    /// Returns the dimensions kind (`Plain` or `BlockSplit`).
    pub const fn dimensions_kind(&self) -> MatmulDimensionsKind {
        self.dimensions_kind
    }

    /// Returns the distributed batch dimensions.
    pub fn batch_dimensions(&self) -> &[Dimension] {
        &self.batch_dimensions
    }

    /// Returns the [`MatmulCubeSpace`] covered by one cube.
    pub fn cube_space(&self) -> MatmulCubeSpace {
        MatmulCubeSpace {
            space: self.cube.clone(),
            leaf: self.leaf(),
            dimensions_kind: self.dimensions_kind,
            overhangs_output: self.overhangs_output(),
            batched: !self.batch_dimensions.is_empty(),
        }
    }

    /// Returns the output rows covered by one cube.
    pub fn rows(&self) -> u64 {
        self.cube_extent(M, MB, MI)
    }

    /// Returns the output columns covered by one cube (one role's columns).
    pub fn columns(&self) -> u64 {
        self.cube_extent(N, NB, NI)
    }

    /// Returns the contraction run along `K` covered by one cube.
    pub fn k_run(&self) -> u64 {
        self.cube_extent(K, KB, KI)
    }

    /// Returns output cells covered by one cube (`rows * columns`).
    pub fn cells(&self) -> usize {
        (self.rows() * self.columns()) as usize
    }

    /// Returns the `(boxes_m, boxes_n)` box counts per batch.
    pub fn cubes(&self) -> (usize, usize) {
        let space = self.partitioning.space();
        let boxes = |dims: &[Dimension]| -> usize {
            dims.iter()
                .map(|&d| space.extent(d).div_ceil(self.cube.extent(d)))
                .product()
        };
        match self.dimensions_kind {
            MatmulDimensionsKind::Plain => (boxes(&[M]), boxes(&[N])),
            MatmulDimensionsKind::BlockSplit => (boxes(&[MB, MI]), boxes(&[NB, NI])),
        }
    }

    /// Returns the cube traversal order.
    pub fn cube_order(&self) -> CubeOrder {
        match self.partitioning.levels()[0].plane_order() {
            Some(order) => order.block_order(),
            None => self
                .partitioning
                .level_distributed(ComputeScope::Cube)
                .map_or(CubeOrder::RowMajor, Level::order),
        }
    }

    /// Returns the [`MatmulStage`] of the first `K`-walking level inside the cubes.
    pub fn stage(&self) -> MatmulStage {
        let mut enclosing = match self.partitioning.levels()[0].plane_order() {
            Some(_) => self.partitioning.box_of(ComputeScope::Plane),
            None => self.cube.clone(),
        };
        for level in &self.partitioning.levels()[1..] {
            let tile = level.child(&enclosing);
            if level.coverage() == cubecl::tile::space::Coverage::Walk
                && level.tile(self.dimensions_kind.walked()).is_some()
            {
                return MatmulStage::new(tile, self.dimensions_kind.stage_dimensions());
            }
            enclosing = tile;
        }
        panic!("the partitioning walks no `K` inside its cubes")
    }

    /// Whether the partitioning overhangs `dimension`.
    pub fn overhangs(&self, dimension: Dimension) -> bool {
        self.partitioning.overhangs(dimension)
    }

    /// Adds a masked vectorization requirement for `operand` along `dimension` when this
    /// partitioning overhangs `dimension`.
    pub fn require_masked_if_overhanging(
        &self,
        vectorization: &mut Vectorization<MatmulOperand>,
        operand: MatmulOperand,
        dimension: Dimension,
    ) {
        StageExtractor::apply_overhang_masks(
            vectorization,
            &self.partitioning,
            dimension,
            &[operand],
        );
    }

    /// Returns a copy of `space` with `target`'s extent replaced by `extent`.
    pub fn replace_extent(space: &Space, target: Dimension, extent: usize) -> Space {
        let extents: Vec<(Dimension, usize)> = space
            .extents()
            .map(|(dim, ext)| (dim, if dim == target { extent } else { ext }))
            .collect();
        Space::new(&extents)
    }

    /// Checks that a block-split walk does not overhang `KB` or `KI`.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_PACKED_WALK_PAST_K`] when `has_blocks` and either `KB` or `KI` overhangs.
    pub fn check_packed_walk_k(&self, has_blocks: bool) -> Result<(), Decline> {
        if has_blocks && [KB, KI].into_iter().any(|dim| self.overhangs(dim)) {
            return Err(MATMUL_PACKED_WALK_PAST_K);
        }
        Ok(())
    }

    /// Builds the compiled [`Partitioning`] for `problem` and `blocks`.
    pub fn compiled_for(
        &self,
        problem: &TiledContractProblem,
        blocks: Option<&MatmulBlocks>,
    ) -> Partitioning {
        self.kernel_compiling(&problem.compiled_dims(blocks))
    }

    /// Whether the partitioning overhangs the output (or groups rows).
    pub fn overhangs_output(&self) -> bool {
        self.grouped.is_some()
            || self
                .dimensions_kind
                .output_dimensions()
                .into_iter()
                .any(|dim| self.overhangs(dim))
    }

    /// Returns the count of tiles distributed across units along `dimension`.
    pub fn distributed(&self, dimension: Dimension) -> Option<usize> {
        self.partitioning.distributed(dimension)
    }

    /// Whether cubes share boxes as one flat index (persistent / Stream-K).
    pub fn shares_boxes(&self) -> bool {
        self.partitioning
            .levels()
            .iter()
            .any(|level| level.shared_by().is_some())
    }

    /// Builds the compiled [`Partitioning`] stored in the blueprint with `compiled` dims kept
    /// static and remaining dims freed according to `rows_kind` and `dimensions_kind`.
    pub fn kernel_compiling(&self, compiled: &[Dimension]) -> Partitioning {
        let dynamic: Vec<Dimension> = match self.dimensions_kind {
            MatmulDimensionsKind::Plain => self
                .batch_dimensions
                .iter()
                .chain(self.rows_kind.dynamic_dimensions())
                .copied()
                .filter(|dim| !compiled.contains(dim) && Some(*dim) != self.grouped)
                .collect(),
            MatmulDimensionsKind::BlockSplit => {
                let rows_free = self.rows_kind.dynamic_dimensions().contains(&M)
                    && self.grouped.is_none()
                    && self.partitioning.space().extent(MB) == 1
                    && !compiled.contains(&MI);
                rows_free.then_some(MI).into_iter().collect()
            }
        };
        Partitioning::new(
            self.compiled_space().with_dynamic(&dynamic),
            self.partitioning.levels().to_vec(),
        )
    }

    /// Checks that grouped rows are boxed whole under row-major cube ordering.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_GROUPED_ROWS_SWIZZLED`] or [`MATMUL_BOX_OTHER_THAN_ROW_GROUP`].
    pub fn check_groups_boxed(&self, inside: &Levels) -> Result<(), Decline> {
        let Some(rows) = self.grouped else {
            return Ok(());
        };
        if !matches!(self.cube_order().canonicalize(), CubeOrder::RowMajor) {
            return Err(MATMUL_GROUPED_ROWS_SWIZZLED);
        }
        let held = inside.clone().cubes(&[rows]).build()[0]
            .tile(rows)
            .expect("a level naming the rows tiles them");
        if held != self.space().extent(rows) {
            return Err(MATMUL_BOX_OTHER_THAN_ROW_GROUP);
        }
        Ok(())
    }

    /// Checks that no storage-tiled packed input overhangs an addressed dimension while matching a
    /// contiguous storage tile window in the compiled partitioning.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_STORAGE_TILE_OVERHANGS`] when a bind-time storage-tile overhang would fire.
    pub fn check_storage_tiles(
        &self,
        problem: &TiledContractProblem,
        blocks: Option<&MatmulBlocks>,
        widths: MatmulOperands<usize>,
        block_scales: MatmulOperands<BlockScales>,
        cube_count: &CubeCount,
    ) -> Result<(), Decline> {
        let scaled = blocks.map(MatmulBlocks::scaled_dimensions);
        let scaled_dims = scaled.as_deref().unwrap_or(&[]);
        let lhs_overhangs = self.operand_storage_tile_overhangs(
            problem.inputs.lhs.packing(),
            M,
            false,
            widths.lhs,
            block_scales.lhs,
            problem,
            scaled_dims,
            cube_count,
        );
        let rhs_overhangs = self.operand_storage_tile_overhangs(
            problem.inputs.rhs.packing(),
            N,
            true,
            widths.rhs,
            block_scales.rhs,
            problem,
            scaled_dims,
            cube_count,
        );
        if lhs_overhangs || rhs_overhangs {
            return Err(MATMUL_STORAGE_TILE_OVERHANGS);
        }
        Ok(())
    }

    /// Checks storage tiles with field-level block scales on both inputs, delegating to
    /// [`check_storage_tiles`](Self::check_storage_tiles).
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_STORAGE_TILE_OVERHANGS`] when a bind-time storage-tile overhang would fire.
    pub fn check_field_storage_tiles(
        &self,
        problem: &TiledContractProblem,
        blocks: Option<&MatmulBlocks>,
        widths: MatmulOperands<usize>,
        cube_count: &CubeCount,
    ) -> Result<(), Decline> {
        self.check_storage_tiles(
            problem,
            blocks,
            widths,
            MatmulOperands::all(BlockScales::Fields),
            cube_count,
        )
    }
}

impl TiledPartitioning {
    fn cube_extent(&self, plain: Dimension, block: Dimension, inside: Dimension) -> u64 {
        let extent = match self.dimensions_kind {
            MatmulDimensionsKind::Plain => self.cube.extent(plain),
            MatmulDimensionsKind::BlockSplit => self.cube.extent(block) * self.cube.extent(inside),
        };
        extent as u64
    }

    fn compiled_space(&self) -> Space {
        let space = self.partitioning.space();
        match self.rows_kind {
            MatmulRowsKind::Tiled => space.clone(),
            MatmulRowsKind::Whole => {
                let rows = self.dimensions_kind.rows_dimension();
                Self::replace_extent(space, rows, self.cube.extent(rows))
            }
        }
    }

    fn dimension_overhangs(&self, dimension: Dimension, cube_count: &CubeCount) -> bool {
        if self.overhangs(dimension) {
            return true;
        }
        self.partitioning.levels().first().is_some_and(|level| {
            level.tile(dimension).is_some()
                && plane_order_overruns(level, self.partitioning.space(), cube_count)
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal per-operand storage-tile overhang check"
    )]
    fn operand_storage_tile_overhangs(
        &self,
        packing: Option<cubek_std::layout::stored::Packing>,
        across: Dimension,
        is_rhs: bool,
        width: usize,
        block_scale: BlockScales,
        problem: &TiledContractProblem,
        scaled_dimensions: &[Dimension],
        cube_count: &CubeCount,
    ) -> bool {
        let Some(packing) = packing else {
            return false;
        };
        let Some(order) = packing.operand.tile_order() else {
            return false;
        };
        let concrete = self.partitioning.space();
        let (role_rows, rows, slab) = match is_rhs {
            false => lhs_storage_tile_rows(concrete),
            true => (
                problem.n,
                problem.n * problem.roles.count(),
                problem.index.and_then(TiledIndex::dimension),
            ),
        };
        let row_hangs = self.dimension_overhangs(blocked(across).1, cube_count);
        let kb_hangs = self.dimension_overhangs(KB, cube_count);
        let ki_hangs = self.dimension_overhangs(KI, cube_count);
        let (tile_k, tile_rows) = order.tile();
        let slabs = slab.map(|(_, count)| count);
        if (!row_hangs && !kb_hangs && !ki_hangs)
            || [problem.k, rows, slabs.unwrap_or(1)].contains(&0)
            || !problem.k.is_multiple_of(tile_k)
            || !role_rows.is_multiple_of(tile_rows)
        {
            return false;
        }
        let kernel = self.kernel_compiling(scaled_dimensions);
        let total_rows = slabs.unwrap_or(1) * rows;
        let by_role = is_rhs
            && problem.roles == ColumnRoles::Pairs
            && concrete.contains(S)
            && order.roles() == ColumnRoles::Pairs;
        let words_per_load = width / packing.scheme.num_quants();
        let values_dims = match by_role {
            true => order.values_dimensions(across),
            false => tile_order::values_dimensions(across).to_vec(),
        };
        if words_per_load > 0
            && matches_storage_tile(
                concrete,
                &kernel,
                slab,
                &values_dims,
                values_read_meta(
                    order,
                    by_role,
                    problem.k,
                    across,
                    total_rows,
                    words_per_load,
                ),
            )
        {
            return true;
        }
        if block_scale != BlockScales::Fields || (!row_hangs && !kb_hangs) {
            return false;
        }
        let rows_a_read = match packing.reads_scales_alone() {
            true => 1,
            false => packing.operand.scale_read(across),
        };
        let Some(raw) =
            scales_read_meta(order, by_role, problem.k, across, total_rows, rows_a_read)
        else {
            return false;
        };
        let scales_dims = match by_role {
            true => order.scales_dimensions(across),
            false => tile_order::scales_dimensions(across).to_vec(),
        };
        matches_storage_tile(concrete, &kernel, slab, &scales_dims, raw)
    }
}

fn lhs_storage_tile_rows(concrete: &Space) -> (usize, usize, Option<(Dimension, usize)>) {
    let rows = concrete.extent(MB) * concrete.extent(MI);
    (rows, rows, None)
}

fn matches_storage_tile(
    concrete: &Space,
    kernel: &Partitioning,
    slab: Option<(Dimension, usize)>,
    dims: &[Dimension],
    raw: Metadata,
) -> bool {
    let slab_dim = slab.map(|(dim, _)| dim);
    let slabs = slab.map(|(_, count)| count);
    tiled_metadata(raw, slabs).is_some_and(|meta| {
        level_matches_storage_tile(
            concrete,
            kernel.space(),
            kernel.levels(),
            &operand_dimensions(slab_dim, dims),
            &meta,
        )
    })
}

fn values_read_meta(
    order: TileOrder,
    by_role: bool,
    k: usize,
    across: Dimension,
    total_rows: usize,
    words_per_load: usize,
) -> Metadata {
    match by_role {
        true => order.kernel_values_read_by_role(k, (across, total_rows), words_per_load),
        false => order.kernel_values_read(k, (across, total_rows), words_per_load),
    }
}

fn scales_read_meta(
    order: TileOrder,
    by_role: bool,
    k: usize,
    across: Dimension,
    total_rows: usize,
    rows_a_read: usize,
) -> Option<Metadata> {
    match by_role {
        true => order.kernel_scales_read_by_role(k, (across, total_rows), rows_a_read),
        false => order.kernel_scales_read(k, (across, total_rows), rows_a_read),
    }
}

fn plane_order_overruns(level: &Level, space: &Space, cube_count: &CubeCount) -> bool {
    let Some(order) = level.plane_order() else {
        return false;
    };
    let CubeCount::Static(x, y, _) = *cube_count else {
        return false;
    };
    let (total_blocks, block_planes) = space
        .extents()
        .filter_map(|(dimension, extent)| {
            level.tile(dimension).map(|tile| (dimension, extent, tile))
        })
        .fold(
            (1usize, 1usize),
            |(blocks, planes), (dimension, extent, tile)| {
                let block = order.block_along(dimension);
                (
                    blocks.saturating_mul(extent.div_ceil(tile).div_ceil(block)),
                    planes.saturating_mul(block),
                )
            },
        );
    (x as usize)
        .saturating_mul(y as usize)
        .saturating_mul(order.planes_per_cube())
        > total_blocks.saturating_mul(block_planes)
}

fn tiled_metadata(whole: Metadata, slabs: Option<usize>) -> Option<Metadata> {
    match slabs {
        Some(count) => TileOrder::stacked(&whole, count),
        None => Some(whole),
    }
}

fn operand_dimensions(slab_dim: Option<Dimension>, dimensions: &[Dimension]) -> Vec<Dimension> {
    slab_dim
        .into_iter()
        .chain(dimensions.iter().copied())
        .collect()
}

fn axis_dimensions(dims: &[Dimension], meta: &Metadata) -> Vec<Dimension> {
    let mut labels = vec![dims[0]; meta.shape.len()];
    for (dimension, physical) in dims
        .iter()
        .copied()
        .zip(meta.tiling.physical_dims(dims.len()))
    {
        for axis in physical {
            labels[axis] = dimension;
        }
    }
    labels
}

fn contiguous_storage_tiles(dims: &[Dimension], meta: &Metadata) -> Vec<Vec<(Dimension, usize)>> {
    if !meta.tiling.is_tiled() || dims.is_empty() {
        return Vec::new();
    }
    let labels = axis_dimensions(dims, meta);
    let mut axes: Vec<(usize, usize, Dimension)> = meta
        .shape
        .iter()
        .copied()
        .zip(meta.strides.iter().copied())
        .zip(labels)
        .filter_map(|((extent, stride), dimension)| {
            (extent > 1).then_some((stride, extent, dimension))
        })
        .collect();
    axes.sort_by_key(|&(stride, extent, _)| (stride, extent));
    let mut tiles = Vec::new();
    let mut current: Vec<(Dimension, usize)> = Vec::new();
    let mut run = 1usize;
    for (stride, extent, dimension) in axes {
        if stride != run {
            break;
        }
        run *= extent;
        let continues = current.last().is_some_and(|&(last, _)| last == dimension);
        match current.iter_mut().find(|(seen, _)| *seen == dimension) {
            Some(_) if !continues => break,
            Some((_, total)) => *total *= extent,
            None => current.push((dimension, extent)),
        }
        tiles.push(current.clone());
    }
    tiles
}

fn tile_extent_for(tile: &[(Dimension, usize)], dimension: Dimension) -> usize {
    tile.iter()
        .find_map(|&(own, size)| (own == dimension).then_some(size))
        .unwrap_or(1)
}

fn window_matches_tile(
    dims: &[Dimension],
    window: &[(usize, bool)],
    tile: &[(Dimension, usize)],
) -> bool {
    dims.iter()
        .zip(window)
        .all(|(&dimension, &(extent, dynamic))| {
            !dynamic && extent == tile_extent_for(tile, dimension)
        })
}

fn level_matches_storage_tile(
    concrete: &Space,
    kernel_space: &Space,
    levels: &[Level],
    dims: &[Dimension],
    meta: &Metadata,
) -> bool {
    let tiles = contiguous_storage_tiles(dims, meta);
    if tiles.is_empty() {
        return false;
    }
    let mut window: Vec<(usize, bool)> = dims
        .iter()
        .map(|&dimension| {
            (
                concrete.extent(dimension),
                kernel_space.is_dynamic(dimension),
            )
        })
        .collect();
    for level in levels {
        for (&dimension, cut) in dims.iter().zip(window.iter_mut()) {
            if let Some(tile) = level.tile(dimension) {
                *cut = (tile, false);
            }
        }
        if tiles
            .iter()
            .any(|tile| window_matches_tile(dims, &window, tile))
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A packed product of `rows` in `row_blocks` blocks along `M`, its rows tiled.
    fn packed(row_blocks: usize, rows: usize) -> TiledPartitioning {
        let space = Space::new(&[
            (MB, row_blocks),
            (MI, rows),
            (NB, 4),
            (NI, 16),
            (KB, 8),
            (KI, 16),
        ]);
        let levels = Levels::leaf(&[(MI, 16), (NI, 16), (KI, 16)])
            .cubes(&[MI, NI])
            .ordered(CubeOrder::RowMajor)
            .batches(&[])
            .build();
        TiledPartitioning::of_cubes(
            Partitioning::new(space, levels),
            Vec::new(),
            MatmulRowsKind::Tiled,
        )
    }

    /// Tiled rows inside the one block along `M` are read at launch, so every prompt length runs
    /// one kernel; rows over several blocks, which a factor windows along, stay compiled in.
    #[test]
    fn a_packed_kernel_reads_the_rows_of_its_one_block_at_launch() {
        let kernel = |row_blocks, rows| packed(row_blocks, rows).kernel_compiling(&[]);
        assert!(kernel(1, 33).space().is_dynamic(MI));
        assert_eq!(kernel(1, 33), kernel(1, 34));
        assert!(!kernel(2, 33).space().is_dynamic(MI));
        assert!(!packed(1, 33).kernel_compiling(&[MI]).space().is_dynamic(MI));
    }
}
