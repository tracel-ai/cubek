use crate::kernels::{
    CubeBlock, MATMUL_BOX_OTHER_THAN_ROW_GROUP, MATMUL_GROUPED_ROWS_SWIZZLED,
    MATMUL_PACKED_WALK_PAST_K, MATMUL_STORAGE_TILE_OVERHANGS, MatmulIndex, MatmulRoutineProblem,
};
use cubecl::CubeCount;
use cubecl::tile::launch::Decline;
use cubecl::tile::{
    Dimension, Level, Levels, Partitioning, Space, TileSpec,
    space::{ComputeScope, Coverage, CubeOrder, PlaneOrder},
};
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::cube::{
    CubeStagedMatmulMicrokernel, CubeStagedStore, MatmulCubeSpace,
};
use cubek_microkernel::matmul::plane::PlaneFragmentInstruction;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulDimensionsKind, MatmulOperand, MatmulOperands, MatmulRowsKind, MatmulStage,
};
use cubek_std::NVFP4_FORM;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::BlockScales;
use cubek_std::layout::tile_order::{self, TileOrder};
use cubek_std::matmul_dimensions::{EXPERT, K, KB, KI, M, MB, MI, N, NB, NI, S, blocked};
use cubek_std::routine::Breakable;

/// What should hold of a tiled launch's output.
const MASKED_ONLY_WHERE_OVERHANGING: &str =
    "the output's writes are masked only where its tiles overhang it";

/// How a matmul product places its microkernel's work items over a problem: the tile DSL's levels,
/// which the kernel launches and walks, and the box each cube is handed. Each product builds one
/// from its problem; a cube microkernel is handed the space its cube covers
/// ([`cube_space`](Self::cube_space)). Stated along matmul's own `M`, `N` and `K`, or over a packed
/// product's block-split space ([`MatmulDimensionsKind`]).
///
/// Its outermost level is the cubes, and the one inside it the walk a cube takes through its box;
/// or, for a routine whose planes share nothing, the launch's planes, which a plane order groups
/// in cubes. Either way the box one cube covers and the one a step of its walk stages are
/// questions this answers for every routine alike.
///
/// # Assumptions
///
/// Its partitioning hands its cubes a box, or its planes the launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulPartitioning {
    partitioning: Partitioning,
    /// The box one cube covers, its `k` a cube's run of the walk where several share a box.
    cube: Space,
    batch_dimensions: Vec<Dimension>,
    rows_kind: MatmulRowsKind,
    dimensions_kind: MatmulDimensionsKind,
    /// Where a table ends row groups, whose end masks a write.
    grouped: Option<Dimension>,
}

impl MatmulPartitioning {
    /// `partitioning`, its cubes each covering `cube`, one batch along each of `batch_dimensions`,
    /// the rows held as `rows_kind` says.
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

    /// This placement, its rows along `rows` grouped by a table, which no level cuts.
    pub fn with_grouped_rows(self, rows: Dimension) -> Self {
        Self {
            grouped: Some(rows),
            ..self
        }
    }

    /// `partitioning`, its cubes each handed the box its cube level cuts.
    pub fn of_cubes(
        partitioning: Partitioning,
        batch_dimensions: Vec<Dimension>,
        rows_kind: MatmulRowsKind,
    ) -> Self {
        let cube = partitioning.box_of(ComputeScope::Cube);
        Self::new(partitioning, cube, batch_dimensions, rows_kind)
    }

    /// `partitioning`, whose outermost level spans the launch's planes in `order`: a cube's box is
    /// one block of that order, a plane's box wider by the tiles the block holds along each
    /// dimension.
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
                .map(|(dimension, extent)| (dimension, extent * order.block_along(dimension)))
                .collect::<Vec<_>>(),
        );
        Self::new(partitioning, cube, batch_dimensions, rows_kind)
    }

    /// How the launch it places reads the rows.
    pub fn rows_kind(&self) -> MatmulRowsKind {
        self.rows_kind
    }

    /// The partitioning a launch compiles: this one with every extent its rows' kind leaves to the
    /// launch freed, so one kernel serves every product those extents tell apart. A block-split
    /// space compiles its blocks in, and frees only the rows inside the one block no scale cuts
    /// `M` into, where its rows' kind leaves them to the launch: a prompt's rows change with every
    /// call, and no factor is windowed along them. A launch holding every row whole compiles in the
    /// rows its cube's box holds rather than the product's, so every count a box holds alike runs
    /// one kernel, the rows past the product's masked against the lhs and the output as stored.
    pub fn kernel(&self) -> Partitioning {
        self.kernel_compiling(&[])
    }

    /// [`kernel`](Self::kernel) with the extents of `compiled` compiled in rather than freed: what
    /// a launch whose operands carry a factor over blocks of a dimension needs of that dimension,
    /// since the tile engine windows such a factor through extents it knows at expansion. One
    /// kernel a distinct extent of those dimensions.
    pub fn kernel_compiling(&self, compiled: &[Dimension]) -> Partitioning {
        let dynamic: Vec<Dimension> = match self.dimensions_kind {
            MatmulDimensionsKind::Plain => self.dynamic_plain(compiled),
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

    /// The batch dimensions a cube is handed one of: the problem's longer than one.
    pub fn batch_dimensions(&self) -> &[Dimension] {
        &self.batch_dimensions
    }

    /// The space one cube covers: one batch of the output's `m × n` box, and the whole of `k`, or
    /// its run of it where several cubes share the box; with what of this placement a cube
    /// microkernel's declines read.
    pub fn cube_space(&self) -> MatmulCubeSpace {
        MatmulCubeSpace {
            space: self.cube.clone(),
            leaf: self.leaf(),
            dimensions_kind: self.dimensions_kind,
            overhangs_output: self.overhangs_output(),
            batched: !self.batch_dimensions.is_empty(),
        }
    }

    /// The dimensions it is stated over.
    pub fn dimensions_kind(&self) -> MatmulDimensionsKind {
        self.dimensions_kind
    }

    /// The output's cells one cube's box covers: its [`rows`](Self::rows) by its
    /// [`columns`](Self::columns).
    pub fn cells(&self) -> usize {
        (self.rows() * self.columns()) as usize
    }

    /// The output's rows one cube's box covers, over both dimensions `M` is split into in a
    /// block-split space.
    pub fn rows(&self) -> u64 {
        let rows = match self.dimensions_kind {
            MatmulDimensionsKind::Plain => self.cube.extent(M),
            MatmulDimensionsKind::BlockSplit => self.cube.extent(MB) * self.cube.extent(MI),
        };
        rows as u64
    }

    /// The output's columns one cube's box covers, over both dimensions `N` is split into in a
    /// block-split space.
    pub fn columns(&self) -> u64 {
        let columns = match self.dimensions_kind {
            MatmulDimensionsKind::Plain => self.cube.extent(N),
            MatmulDimensionsKind::BlockSplit => self.cube.extent(NB) * self.cube.extent(NI),
        };
        columns as u64
    }

    /// The contraction run along `K` one cube's box covers, over both dimensions `K` is split
    /// into in a block-split space.
    pub fn k_run(&self) -> u64 {
        let k = match self.dimensions_kind {
            MatmulDimensionsKind::Plain => self.cube.extent(K),
            MatmulDimensionsKind::BlockSplit => self.cube.extent(KB) * self.cube.extent(KI),
        };
        k as u64
    }

    /// Output block and `K` run covered by one cube across both plain and block-split spaces.
    pub fn cube_block(&self) -> CubeBlock {
        CubeBlock {
            m_count: self.rows() as usize,
            n_count: self.columns() as usize,
            k_count: self.k_run() as usize,
        }
    }

    /// Boxes of the output the cubes cover along `m` and along `n`, one batch of it, over both
    /// dimensions each is split into in a block-split space.
    pub fn cubes(&self) -> (usize, usize) {
        let (space, cube) = (self.partitioning.space(), self.cube.clone());
        let boxes = |dimensions: &[Dimension]| -> usize {
            dimensions
                .iter()
                .map(|&dimension| space.extent(dimension).div_ceil(cube.extent(dimension)))
                .product()
        };
        match self.dimensions_kind {
            MatmulDimensionsKind::Plain => (boxes(&[M]), boxes(&[N])),
            MatmulDimensionsKind::BlockSplit => (boxes(&[MB, MI]), boxes(&[NB, NI])),
        }
    }

    /// The order the cubes take their boxes in: where the planes span the launch, the order its
    /// blocks are taken in.
    ///
    /// # Panics
    ///
    /// Where its partitioning hands neither its cubes a box nor its planes the launch, against
    /// the type's Assumption.
    pub fn cube_order(&self) -> CubeOrder {
        match self.partitioning.levels()[0].plane_order() {
            Some(order) => order.block_order(),
            None => self
                .partitioning
                .level_distributed(ComputeScope::Cube)
                .expect("every matmul partitioning hands its cubes a box or its planes the launch")
                .order(),
        }
    }

    /// The box one step of the walk through `K` covers: what a staged routine or microkernel
    /// stages at once. The walk is the first level inside the cubes that steps `K` in sequence
    /// (its blocks, in a block-split space):
    /// the cube's own, where it stages for all its planes, or each plane's, where the cube's
    /// planes each stage their own.
    ///
    /// # Assumptions
    ///
    /// The partitioning walks `K` inside its cubes: a staged routine's.
    ///
    /// # Panics
    ///
    /// Where the partitioning walks no `K` inside its cubes, against its Assumption.
    pub fn stage(&self) -> MatmulStage {
        // Where the planes span the launch, the levels inside the outermost cut a plane's box.
        let mut enclosing = match self.partitioning.levels()[0].plane_order() {
            Some(_) => self.partitioning.box_of(ComputeScope::Plane),
            None => self.cube.clone(),
        };
        for level in &self.partitioning.levels()[1..] {
            let tile = level.child(&enclosing);
            if level.coverage() == Coverage::Walk
                && level.tile(self.dimensions_kind.walked()).is_some()
            {
                return MatmulStage::new(tile, self.dimensions_kind.stage_dimensions());
            }
            enclosing = tile;
        }
        panic!("the partitioning walks no `K` inside its cubes")
    }

    /// The innermost box: what one instruction, or one unit's block, covers.
    pub fn leaf(&self) -> Space {
        self.partitioning.leaf()
    }

    /// Whether the tiles overhang `dimension`: a tile the problem's edge cuts short along it.
    pub fn overhangs(&self, dimension: Dimension) -> bool {
        self.partitioning.overhangs(dimension)
    }

    /// The problem's space: every dimension at its extent, or dynamic where a launch states it.
    pub fn space(&self) -> &Space {
        self.partitioning.space()
    }

    /// Whether the tiles overhang the output: a tile the output's edge cuts short, or a row group a
    /// table ends inside it, which a write that cannot be masked would reach past.
    pub fn overhangs_output(&self) -> bool {
        self.grouped.is_some()
            || self
                .dimensions_kind
                .output_dimensions()
                .into_iter()
                .any(|dimension| self.overhangs(dimension))
    }

    /// Checks that, where a table groups the rows, one cube's box holds a row group: the levels
    /// `inside` the cubes hold every row of the box, since the stage is sized from the box while
    /// the planes walk what they hold, and the cubes take the boxes in rows.
    ///
    /// # Errors
    ///
    /// [`MATMUL_GROUPED_ROWS_SWIZZLED`] and [`MATMUL_BOX_OTHER_THAN_ROW_GROUP`].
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
        match held == self.space().extent(rows) {
            true => Ok(()),
            false => Err(MATMUL_BOX_OTHER_THAN_ROW_GROUP),
        }
    }

    /// Checks that the engine masks `out`'s writes exactly where the tiles overhang it, which is
    /// what a tiling routine decides from: a masked write is one a fragment's store intrinsic
    /// cannot make, so the plane routine bounces its fragments where the tiles overhang. A launch
    /// holding every row whole stores no fragment and frees its columns, so the claim is not its.
    ///
    /// # Assumptions
    ///
    /// - The microkernel masks no output laid as `out` for its layout.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`]: a tiled launch whose output is masked where its tiles do not overhang
    /// it.
    pub fn check_masked_where_overhanging(&self, out: &TileSpec) -> Result<(), Decline> {
        match self.masks_only_where_overhanging(out) {
            true => Ok(()),
            false => Breakable::broken(MASKED_ONLY_WHERE_OVERHANGING),
        }
    }

    /// Tiles along `dimension` a level distributes its units in turns, where one does
    /// ([`Partitioning::distributed`]).
    pub fn distributed(&self, dimension: Dimension) -> Option<usize> {
        self.partitioning.distributed(dimension)
    }

    /// Whether its cubes share the boxes as one flat index, each walking a run of them
    /// ([`MatmulView::persistent_partitioning`](crate::kernels::MatmulView::persistent_partitioning)),
    /// rather than each taking one.
    pub fn shares_boxes(&self) -> bool {
        self.partitioning
            .levels()
            .iter()
            .any(|level| level.shared_by().is_some())
    }

    /// The tile DSL's partitioning, for what it reads of it: the launch and the binding.
    pub fn as_tile(&self) -> &Partitioning {
        &self.partitioning
    }

    /// Checks that no storage-tiled packed input of `problem` will hit
    /// [`Decline::CheckedInsideStorageTile`] at bind time: when the launch on `cube_count`
    /// overhangs a dimension the operand addresses (including its tiled block scales under
    /// [`BlockScales::Fields`]), no level of the compiled partitioning may cut a static window
    /// equal to a contiguous storage tile of that operand.
    ///
    /// Pass `blocks` matching the [`kernel_compiling`](Self::kernel_compiling) call used when
    /// building the launch's [`Launcher`](cubecl::tile::Launcher) (`None` for
    /// [`kernel`](Self::kernel)).
    ///
    /// # Errors
    ///
    /// [`MATMUL_STORAGE_TILE_OVERHANGS`].
    pub fn check_storage_tiles(
        &self,
        problem: &MatmulRoutineProblem,
        blocks: Option<&MatmulBlocks>,
        widths: MatmulOperands<usize>,
        block_scales: MatmulOperands<BlockScales>,
        cube_count: &CubeCount,
    ) -> Result<(), Decline> {
        let scaled = blocks.map(MatmulBlocks::scaled_dimensions);
        let scaled_dimensions = scaled.as_deref().unwrap_or(&[]);
        for which in [MatmulOperand::Lhs, MatmulOperand::Rhs] {
            if self.operand_storage_tile_overhangs(
                problem,
                which,
                scaled_dimensions,
                widths.get(which),
                block_scales.get(which),
                cube_count,
            ) {
                return Err(MATMUL_STORAGE_TILE_OVERHANGS);
            }
        }
        Ok(())
    }
}

impl MatmulPartitioning {
    /// Whether the tiles reach past the end of a block-split `K`: a float product's space has
    /// neither of its dimensions, and masks its reads past `K`.
    pub(crate) fn overhangs_blocked_k(&self) -> bool {
        self.dimensions_kind == MatmulDimensionsKind::BlockSplit
            && [KB, KI]
                .into_iter()
                .any(|dimension| self.overhangs(dimension))
    }

    /// Checks that no packed input of `problem` is read unmasked past the end of `K`, the cubes
    /// running `microkernel`.
    ///
    /// # Errors
    ///
    /// [`MATMUL_PACKED_WALK_PAST_K`].
    pub(crate) fn check_walk_past_k(
        &self,
        problem: &MatmulRoutineProblem,
        microkernel: &CubeStagedMatmulMicrokernel,
    ) -> Result<(), Decline> {
        match self.overhangs_blocked_k() && !self.masks_past_k(problem, microkernel) {
            true => Err(MATMUL_PACKED_WALK_PAST_K),
            false => Ok(()),
        }
    }
}

impl MatmulPartitioning {
    /// The dimensions a plain space frees, but those `compiled` compiles in and the grouped rows,
    /// which stay compiled in.
    fn dynamic_plain(&self, compiled: &[Dimension]) -> Vec<Dimension> {
        self.batch_dimensions
            .iter()
            .chain(self.rows_kind.dynamic_dimensions())
            .copied()
            .filter(|dimension| !compiled.contains(dimension) && Some(*dimension) != self.grouped)
            .collect()
    }

    /// The space a kernel states before any extent is freed: the problem's, its rows the ones a
    /// cube's box holds where it takes every row whole.
    fn compiled_space(&self) -> Space {
        let space = self.partitioning.space();
        match self.rows_kind {
            MatmulRowsKind::Tiled => space.clone(),
            MatmulRowsKind::Whole => {
                let rows = self.dimensions_kind.rows_dimension();
                let cube_rows = self.cube.extent(rows);
                Space::new(
                    &space
                        .extents()
                        .map(|(dimension, extent)| {
                            (
                                dimension,
                                if dimension == rows { cube_rows } else { extent },
                            )
                        })
                        .collect::<Vec<_>>(),
                )
            }
        }
    }

    /// Whether `microkernel`'s stages read zeros past the end of `K`: an NVFP4 pair in rows, whose
    /// `K` ends on a whole word of block scales, so a mask over the blocks alone never cuts a
    /// line. A box drained whole for the TMA engine or a destination to take stays refused. The
    /// TMA engine fills no stage here: it lands a weight in tiles alone.
    fn masks_past_k(
        &self,
        problem: &MatmulRoutineProblem,
        microkernel: &CubeStagedMatmulMicrokernel,
    ) -> bool {
        let in_rows = |input: MatmulOperand| {
            problem
                .inputs
                .get(input)
                .packing()
                .is_some_and(|packing| packing.operand.tile_order().is_none())
        };
        let scale_word = PlaneFragmentInstruction::scale_word_values(NVFP4_FORM);
        microkernel.plane().instruction().form() == Some(NVFP4_FORM)
            && microkernel.store() == CubeStagedStore::Fragments
            && MatmulOperand::INPUTS.into_iter().all(in_rows)
            && problem.k.is_multiple_of(scale_word)
            && !self.overhangs(KI)
    }

    /// Whether `out`'s writes are masked only where the tiles overhang it, or the launch holds
    /// every row whole, whose claim it is not.
    fn masks_only_where_overhanging(&self, out: &TileSpec) -> bool {
        self.rows_kind == MatmulRowsKind::Whole || !out.is_checked() || self.overhangs_output()
    }

    /// Whether `dimension` overhangs on this partitioning or on its stated 2D launch `cube_count`.
    fn dimension_overhangs(&self, dimension: Dimension, cube_count: &CubeCount) -> bool {
        if self.overhangs(dimension) {
            return true;
        }
        let Some(level) = self.partitioning.levels().first() else {
            return false;
        };
        level.tile(dimension).is_some()
            && plane_order_overruns(level, self.partitioning.space(), cube_count)
    }

    /// Whether storage-tiled packed input `which` of `problem` has an overhanging addressed
    /// dimension while matching a contiguous storage tile at some level of the compiled
    /// partitioning.
    fn operand_storage_tile_overhangs(
        &self,
        problem: &MatmulRoutineProblem,
        which: MatmulOperand,
        scaled_dimensions: &[Dimension],
        width: usize,
        block_scale: BlockScales,
        cube_count: &CubeCount,
    ) -> bool {
        let Some(packing) = problem.inputs.get(which).packing() else {
            return false;
        };
        let Some(order) = packing.operand.tile_order() else {
            return false;
        };
        let across = match which {
            MatmulOperand::Lhs => M,
            MatmulOperand::Rhs | MatmulOperand::Out => N,
        };
        let row_dim = blocked(across).1;
        let row_hangs = self.dimension_overhangs(row_dim, cube_count);
        let kb_hangs = self.dimension_overhangs(KB, cube_count);
        let ki_hangs = self.dimension_overhangs(KI, cube_count);
        if !row_hangs && !kb_hangs && !ki_hangs {
            return false;
        }
        let concrete = self.partitioning.space();
        let slabs = match (which, problem.index) {
            (MatmulOperand::Rhs, Some(MatmulIndex::Slab { slabs, .. })) => Some(slabs),
            _ => None,
        };
        let role_rows = match which {
            MatmulOperand::Lhs => concrete.extent(MB) * concrete.extent(MI),
            MatmulOperand::Rhs | MatmulOperand::Out => problem.n,
        };
        let rows = match which {
            MatmulOperand::Lhs => role_rows,
            MatmulOperand::Rhs | MatmulOperand::Out => role_rows * problem.roles.count(),
        };
        let (tile_k, tile_rows) = order.tile();
        if problem.k == 0
            || rows == 0
            || slabs == Some(0)
            || !problem.k.is_multiple_of(tile_k)
            || !role_rows.is_multiple_of(tile_rows)
        {
            return false;
        }
        let total_rows = slabs.unwrap_or(1) * rows;
        let kernel = self.kernel_compiling(scaled_dimensions);
        let words_per_load = width / packing.scheme.num_quants();
        let by_role = which == MatmulOperand::Rhs
            && problem.roles == ColumnRoles::Pairs
            && concrete.contains(S)
            && order.roles() == ColumnRoles::Pairs;
        let values_dims = match by_role {
            true => order.values_dimensions(across),
            false => tile_order::values_dimensions(across).to_vec(),
        };
        if words_per_load > 0
            && let Some(meta) = tiled_metadata(
                values_read_meta(
                    order,
                    by_role,
                    problem.k,
                    across,
                    total_rows,
                    words_per_load,
                ),
                slabs,
            )
            && level_matches_storage_tile(
                concrete,
                kernel.space(),
                kernel.levels(),
                &operand_dimensions(slabs.is_some(), &values_dims),
                &meta,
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
        tiled_metadata(raw, slabs).is_some_and(|meta| {
            level_matches_storage_tile(
                concrete,
                kernel.space(),
                kernel.levels(),
                &operand_dimensions(slabs.is_some(), &scales_dims),
                &meta,
            )
        })
    }
}

/// Values tile-order read metadata, keeping the `S` role axis when `by_role` is true.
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

/// Scales tile-order read metadata, keeping the `S` role axis when `by_role` is true.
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

/// Whether `level`'s launch-plane order spans more planes across `cube_count` than `space` holds.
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

/// `whole` metadata, stacked into `slabs` along the leading axis when `slabs` is `Some`.
fn tiled_metadata(whole: Metadata, slabs: Option<usize>) -> Option<Metadata> {
    match slabs {
        Some(count) => TileOrder::stacked(&whole, count),
        None => Some(whole),
    }
}

/// `dimensions`, prefixed with [`EXPERT`] when bound from a stacked slab tensor.
fn operand_dimensions(stacked: bool, dimensions: &[Dimension]) -> Vec<Dimension> {
    stacked
        .then_some(EXPERT)
        .into_iter()
        .chain(dimensions.iter().copied())
        .collect()
}

/// Contiguous storage tiles of `meta` over `dims` whose volume lies within the leading dense run,
/// mirroring `cubecl-tile`'s `ArgBuilder::tiled_storage`.
fn contiguous_storage_tiles(dims: &[Dimension], meta: &Metadata) -> Vec<Vec<(Dimension, usize)>> {
    if !meta.tiling.is_tiled() || dims.is_empty() {
        return Vec::new();
    }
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

/// Whether any level in `levels` cuts `dims` to a static window equal to a contiguous storage tile
/// of `meta`.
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
            let Some(tile) = level.tile(dimension) else {
                continue;
            };
            *cut = (tile, false);
        }
        let matched = tiles.iter().any(|tile| {
            dims.iter()
                .zip(&window)
                .all(|(&dimension, &(extent, dynamic))| {
                    let tile_extent = tile
                        .iter()
                        .find_map(|&(own, size)| (own == dimension).then_some(size))
                        .unwrap_or(1);
                    !dynamic && extent == tile_extent
                })
        });
        if matched {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::tile::Levels;
    use cubek_std::matmul_dimensions::{KB, KI};

    /// A packed product of `rows` in `row_blocks` blocks along `M`, its rows tiled.
    fn packed(row_blocks: usize, rows: usize) -> MatmulPartitioning {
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
        MatmulPartitioning::of_cubes(
            Partitioning::new(space, levels),
            Vec::new(),
            MatmulRowsKind::Tiled,
        )
    }

    /// Tiled rows inside the one block along `M` are read at launch, so every prompt length runs
    /// one kernel; rows over several blocks, which a factor windows along, stay compiled in.
    #[test]
    fn a_packed_kernel_reads_the_rows_of_its_one_block_at_launch() {
        assert!(packed(1, 33).kernel().space().is_dynamic(MI));
        assert_eq!(packed(1, 33).kernel(), packed(1, 34).kernel());
        assert!(!packed(2, 33).kernel().space().is_dynamic(MI));
        assert!(!packed(1, 33).kernel_compiling(&[MI]).space().is_dynamic(MI));
    }
}
