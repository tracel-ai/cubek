use super::microkernel::plane_fragment_microkernel;
use crate::matmul::plane::{
    PlaneFragmentDecoding, PlaneFragmentDepth, PlaneFragmentGrid, PlaneFragmentInstruction,
    PlaneFragmentMatmulMicrokernelSettings, PlaneFragmentRowsAlong,
};
use crate::matmul::{
    MatmulBlocks, MatmulDim, MatmulDimensions, MatmulLayout, MatmulMicrokernel, MatmulOperand,
    MatmulOperands, MatmulOutputWrite, MatmulRead, MatmulRows, MatmulStage, MatmulStatement,
    MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::features::MmaConfig;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{BlockScale, BlockSize, QuantScheme, QuantValue, ScaleDtype};
use cubecl::tile::launch::{CopyEngine, Decline, VectorRequirement, Vectorization};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::stage::{FragmentLoads, RowChunks};
use cubecl::tile::{
    Dimension, FragmentSource, Instruction, LaneMap, Level, Levels, MmaOperands, ProductStep,
    Region, Scratch, ShapedInstruction, Space, StageOrder, StageStorage, StepCost, Tile,
};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube};
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::OuterScale;
use cubek_std::matmul_dimensions::{K, N, blocked};
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel, StageLayout, UnitWork};
use cubek_std::{Hardware, Instructions, block_scaled_for, block_scaled_mma, manual_mma};

/// A tile of the output one plane owns: a grid of instructions its units hold between them,
/// contracted a stage of `K` at a time out of shared memory, as its settings size it. The
/// instruction is the device's matrix instruction the tile layer picks; a device that offers none
/// for the elements runs no plane.
///
/// Against a packed rhs the plane reads the rhs straight from memory and holds every row: its
/// settings' fragments along `m` and along `n`, each a window of `K` its steps deep, so each unit
/// reads its run of `K` in whole loads and the rhs decodes into the lhs's element as each
/// fragment loads (the tile DSL's lane runs); the fragments share each operand the plane loads
/// (`step_levels`).
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneFragmentMatmulMicrokernel {
    /// What its fragments contract through.
    #[cube(comptime)]
    instruction: PlaneFragmentInstruction,
    /// What computing its Step spends where its sum is drained, as the tile answers it
    /// ([`ProductStep::cost`]); for a plane that states its instruction, what that instruction
    /// spends ([`PlaneFragmentInstruction::cost`]).
    #[cube(comptime)]
    cost: StepCost,
    /// The order its tiles of each operand are laid in: a col rhs's buffer order where the
    /// instruction's fragment loads `B` col-major, the order the product names otherwise.
    #[cube(comptime)]
    orders: MatmulOperands<BindingOrder>,
    /// Its grid of fragments: in the device's matrix unit where `unit` says so, in its
    /// instruction's calls otherwise.
    #[cube(comptime)]
    grid: PlaneFragmentGrid,
    /// The caller's dimensions its levels are stated along.
    #[cube(comptime)]
    dimensions: MatmulDimensions,
    /// The block-split space a packed rhs it reads straight from memory puts the product in,
    /// over the rows of its own tile ([`with_blocks`](Self::with_blocks)): none for a float rhs,
    /// or one decoded into a stage before the plane reads it.
    #[cube(comptime)]
    blocks: Option<MatmulBlocks>,
    /// How the tiles it reads state `K` (`k_dimensions`).
    #[cube(comptime)]
    k_stated: PlaneFragmentKStatement,
    /// What one count of its settings stands for ([`PlaneUnit`]).
    #[cube(comptime)]
    unit: PlaneUnit,
}

/// What one count of a [`PlaneFragmentMatmulMicrokernel`]'s grid stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PlaneUnit {
    /// The device's matrix unit for the product's elements, `m × n × k` along the caller's
    /// dimensions, and the calls of it every load fills whole along each
    /// ([`BaseRegion`](cubecl::tile::BaseRegion)): the plane states its tile as a grid of them,
    /// each one unit deep, and the tile cuts it into the calls of the instruction it picks.
    Matrix { unit: [usize; 3], calls: [usize; 3] },
    /// Elements: the plane states its tile as it is, `m × n × k` along the caller's dimensions, a
    /// problem's extents included, and the tile cuts it into the calls of the instruction it picks
    /// and walks its `k` in their steps. Its settings' counts are not read.
    Elements { tile: [usize; 3] },
    /// Its instruction: the plane states its fragments, a grid of the instruction's calls.
    Instruction,
}

/// How the tiles a [`PlaneFragmentMatmulMicrokernel`] reads state `K`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneFragmentKStatement {
    /// Along the caller's `K` dimension: a float operand's, or a packed rhs read straight from
    /// memory.
    Caller,
    /// In a packed rhs's blocks, `KB` beside `KI`: what the block-scaled instruction reads, and a
    /// stage holding the rhs as it is stored.
    Blocks,
}

#[cube]
impl PlaneFragmentMatmulMicrokernel {
    /// One stage of one plane's tile: `a · b` added into `sum` through the instruction the sum was
    /// opened in, every instruction step of the stage and every fragment of the plane's grid
    /// (`plane_fragment_microkernel`). Run by one plane, whose units all call it together; it
    /// reads `a` and `b` and adds into `sum`, and issues no barrier.
    ///
    /// `held` is a dimension the plane's steps walk that this product does not name, which each
    /// step takes at its first coordinate. Each leaf reads its window of each operand as `reads`
    /// says, its fragments loaded as `fragments` says.
    ///
    /// # Assumptions
    ///
    /// - `plane` is the plane's region of the stage, and `sum`, `a` and `b` are windowed to it.
    /// - `sum` was opened on an instruction this plane's tile was sized for.
    ///
    /// # Guarantees
    ///
    /// - `sum` holds what it held plus `a · b` over the plane's region of the stage; `a` and `b`
    ///   are only read.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(
        &self,
        plane: &Region,
        sum: &Tile,
        a: &Tile,
        b: &Tile,
        #[comptime] held: Option<Dimension>,
        #[comptime] reads: MatmulOperands<MatmulRead>,
        #[comptime] fragments: FragmentLoads,
    ) {
        plane_fragment_microkernel(plane, sum, a, b, held, reads, fragments)
    }
}

impl PlaneFragmentMatmulMicrokernel {
    /// What its fragments contract through.
    pub fn instruction(&self) -> PlaneFragmentInstruction {
        self.instruction
    }

    /// What computing one of its steps spends where its sum is drained.
    pub fn cost(&self) -> StepCost {
        self.cost
    }

    /// Its grid of fragments, counted in its own instruction's calls once resolved.
    pub fn grid(&self) -> PlaneFragmentGrid {
        self.grid
    }

    /// `product` on this plane's instruction, `along_m` by `along_n` fragments, `depth` steps of
    /// its contraction, spending what the instruction does on `hw`: a product that states its
    /// fragments, beside the one this plane computes. Its other grid values are this plane's.
    ///
    /// # Guarantees
    ///
    /// - Its orders and dimensions are `product`'s; it reads no packed
    ///   input and states its instruction.
    pub fn beside(
        &self,
        hw: &Hardware,
        product: &MatmulWorkItem,
        along_m: NonZeroUsize,
        along_n: NonZeroUsize,
        depth: NonZeroUsize,
    ) -> Self {
        Self {
            instruction: self.instruction,
            cost: self.instruction.cost(&hw.target),
            orders: self.instruction.orders(product.layouts),
            grid: PlaneFragmentGrid {
                along_m,
                along_n,
                depth,
                ..self.grid
            },
            dimensions: product.dimensions,
            blocks: None,
            k_stated: PlaneFragmentKStatement::Caller,
            unit: PlaneUnit::Instruction,
        }
    }

    /// Its own levels below a walker's planes, `planes` their counts: the plane's tile, its `m` by
    /// its `n` by its whole `k`, which the tile cuts and walks, as the backward's planes state each
    /// product they hold.
    ///
    /// # Guarantees
    ///
    /// - The leaf spans the plane's whole tile along its `m`, `n` and `k`, below one level of
    ///   `planes`.
    pub fn tile_levels(&self, planes: &[(Dimension, usize)]) -> Vec<Level> {
        let dimensions = self.dimensions;
        Levels::leaf(&[
            (dimensions.m, self.tile_extent(dimensions.m)),
            (dimensions.n, self.tile_extent(dimensions.n)),
            (dimensions.k, self.tile_extent(dimensions.k)),
        ])
        .planes(planes)
        .build()
    }

    /// The most rows a plane holds whole against a packed rhs, across one or more fragments along
    /// `m`.
    pub const MAX_PACKED_ROW_COUNT: usize = 32;

    /// What a packed item holding none or more than
    /// [`MAX_PACKED_ROW_COUNT`](Self::MAX_PACKED_ROW_COUNT) rows whole is declined with.
    pub const ROWS_OUT_OF_RANGE: Decline = Decline::ShapeUnserved {
        why: "against a packed rhs the plane fragment holds from 1 to 32 rows whole, or tiled rows",
    };

    /// How `hw`'s planes decode a packed rhs for any lhs, one of the 16-bit floats summed in
    /// `f32`: a plane runs against a packed rhs wherever it decodes each code once or repeated.
    ///
    /// # Guarantees
    ///
    /// - [`Unoffered`](PlaneFragmentDecoding::Unoffered) exactly where no plane runs against a
    ///   packed rhs for either 16-bit lhs.
    pub fn decoding_on(hw: &Hardware) -> PlaneFragmentDecoding {
        decoding(hw)
    }

    /// The matrix unit `hw` offers a product of `lhs` by `rhs` summed in `sum`: the first of the
    /// Steps the device allows a plane ([`ProductStep::sizes`]), the one that contracts the most,
    /// the squarest among those that contract as much. A float plane's settings count their tile's
    /// shape in it: `8 × 8 × 8` on an M2, `16 × 16 × 16` for `f16` on NVIDIA and `16 × 16 × 8` for
    /// its tf32.
    ///
    /// # Guarantees
    ///
    /// - `None` where the device offers no matrix instruction for the three elements at a plane
    ///   width it commits to.
    pub fn matrix_unit(
        hw: &Hardware,
        lhs: ElemType,
        rhs: ElemType,
        sum: ElemType,
    ) -> Option<[usize; 3]> {
        PlaneFragmentGrid::matrix_unit(hw, lhs, rhs, sum, None)
    }

    /// A plane holding `step`'s tile of `item`, `m × n × k` in elements along the caller's
    /// dimensions, its sum drained into an output ([`Instruction::for_accumulator`]), `step`
    /// stating the sources its kernel opens the sum on.
    ///
    /// # Guarantees
    ///
    /// - `None` where the tile picks neither the fragment API nor the crate's own transport over
    ///   plain values; otherwise a plane whose tile is `step`'s, counted in elements, on the
    ///   instruction the tile picked.
    pub fn draining(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: PlaneFragmentMatmulMicrokernelSettings,
        step: ProductStep,
    ) -> Option<Self> {
        let grid = PlaneFragmentGrid::from(settings);
        let (device, target) = (&hw.properties, &hw.target);
        let pick = Instruction::for_accumulator(
            device,
            target,
            step.holder,
            step.lhs,
            step.rhs,
            step.sum,
            step.shape,
        )?;
        Self::holding(item, grid, step, pick, step.cost(device, target)?)
    }

    /// [`draining`](Self::draining), its sum's rows scaled between its products, as an online
    /// softmax's output is ([`Instruction::for_rescaled_accumulator`]): held in the crate's own
    /// transport where it offers the fragment API's call, it bounces nothing through a scratch.
    ///
    /// # Guarantees
    ///
    /// - `None` where the tile picks no instruction that rescales its rows.
    pub fn rescaling(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: PlaneFragmentMatmulMicrokernelSettings,
        step: ProductStep,
    ) -> Option<Self> {
        let grid = PlaneFragmentGrid::from(settings);
        let (device, target) = (&hw.properties, &hw.target);
        let pick = Instruction::for_rescaled_accumulator(
            device, target, step.lhs, step.rhs, step.sum, step.shape,
        )?;
        Self::holding(item, grid, step, pick, step.rescaled_cost(device, target)?)
    }

    /// [`draining`](Self::draining), its sum kept where it lies for the next product to read as
    /// its `A` ([`Instruction::for_stage_accumulator`]): never drained, it spends nothing a drain
    /// does.
    ///
    /// # Guarantees
    ///
    /// - `None` where the tile picks no instruction that keeps its sum; otherwise its cost bounces
    ///   no cell.
    pub fn keeping(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: PlaneFragmentMatmulMicrokernelSettings,
        step: ProductStep,
    ) -> Option<Self> {
        let grid = PlaneFragmentGrid::from(settings);
        let pick = Instruction::for_stage_accumulator(
            &hw.properties,
            &hw.target,
            step.lhs,
            step.rhs,
            step.sum,
            step.shape,
        )?;
        let kept = StepCost {
            bounced_cell: None,
            widest_line: [1, 1],
        };
        Self::holding(item, grid, step, pick, kept)
    }

    /// [`keeping`](Self::keeping), its lhs held in registers across the products
    /// ([`Instruction::for_held_factor_accumulator`]).
    ///
    /// # Guarantees
    ///
    /// - `None` where the tile picks no instruction that holds its lhs; otherwise its cost bounces
    ///   no cell.
    pub fn keeping_held_lhs(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: PlaneFragmentMatmulMicrokernelSettings,
        step: ProductStep,
    ) -> Option<Self> {
        let grid = PlaneFragmentGrid::from(settings);
        let pick = Instruction::for_held_factor_accumulator(
            &hw.properties,
            &hw.target,
            step.lhs,
            step.rhs,
            step.sum,
            step.shape,
        )?;
        let kept = StepCost {
            bounced_cell: None,
            widest_line: [1, 1],
        };
        Self::holding(item, grid, step, pick, kept)
    }

    /// Where a product reading this plane's kept sum as its `A` finds it: in its fragments, runs of
    /// the cells each of its calls fills ([`keeping`](Self::keeping)).
    pub fn kept_sum(&self) -> FragmentSource {
        let [(_, m), (_, n), _] = self.instruction.shape();
        FragmentSource::Fragments {
            instruction: self.tile_instruction(),
            cell: [m, n],
        }
    }

    /// This plane as the tile opens its sum on fragments loaded from `lhs` and `rhs`, as its
    /// kernel states them: the tile's pick for the plane's tile where the tile cuts it, this plane
    /// where the tile picks its stated instruction for them. `None` where it picks neither, so a
    /// kernel opening its sum there would find no instruction, or another one than the plane was
    /// sized for.
    pub fn opened_on(
        self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        lhs: FragmentSource,
        rhs: FragmentSource,
    ) -> Option<Self> {
        let elements = match (self.unit, self.instruction) {
            (
                PlaneUnit::Matrix { .. },
                PlaneFragmentInstruction::Cmma { shape }
                | PlaneFragmentInstruction::Mma { shape, .. },
            ) => shape,
            (
                PlaneUnit::Elements { tile: [_, _, k] },
                PlaneFragmentInstruction::Cmma { shape }
                | PlaneFragmentInstruction::Mma { shape, .. },
            ) => MmaConfig {
                k: k as u32,
                ..shape
            },
            // The tile cuts only into the fragment API's or its own transport's calls.
            (PlaneUnit::Instruction, _) | (_, PlaneFragmentInstruction::Wgmma { .. }) => {
                return self.tiles_pick(hw, item.sum, lhs, rhs).then_some(self);
            }
        };
        let (instruction, cost) =
            Self::tiles_cut(hw, &self.grid, self.tile_edges(), elements, lhs, rhs)?;
        Some(Self {
            instruction,
            cost,
            orders: instruction.orders(item.layouts),
            ..self
        })
    }

    /// How a stage it reads holds its cells, laid out as `layout` and filled by `engine`'s
    /// units: where it blocks the stage, in its instruction's tiles
    /// ([`PlaneFragmentInstruction::stage_tile`]), each one step deep along every dimension `K` is
    /// stated over, their rows arranged as its instruction reads them (`read_by`).
    pub fn stage_storage(
        &self,
        layout: StageLayout,
        engine: CopyEngine,
        stage: &MatmulStage,
    ) -> StageStorage {
        let beside: Vec<Dimension> = stage.beside().collect();
        let tile = Self::over_k(
            self.instruction
                .stage_tile(&beside, stage.dimensions(), self.grid.rows_along),
            &self.k_dimensions(1),
        );
        self.read_by(layout.storage(stage.space(), tile), engine)
    }

    /// `stated` as a stage this plane reads and `engine` fills lays it, its rows arranged by the
    /// tile for the instruction its fragments load through ([`StageStorage::read_by`]): the
    /// tile's pick for how its kernel opens the sum, a kept sum's included, which its Step alone
    /// would not say.
    pub fn read_by(&self, stated: StageStorage, engine: CopyEngine) -> StageStorage {
        stated.read_by(self.tile_instruction(), engine)
    }

    /// The statement's [`tiling`](MatmulStatement::tiling), its leaf also spanning `held`:
    /// dimensions of the caller's that this product does not name, each whole at every leaf, as
    /// attention's value holds the head dim its score contracts.
    pub fn tiling_holding(&self, held: &[(Dimension, usize)]) -> Levels {
        self.tiling_levels(held, &[], MatrixTileLeaf::Whole)
    }

    /// The extent along `dimension`, one of the caller's, of the tile one plane holds: its edges
    /// along `m` and `n` (`tile_edges`), and the steps of `K` it walks through
    /// one stage; a tile stated in elements, as it states it.
    pub fn tile_extent(&self, dimension: Dimension) -> usize {
        match self.unit {
            PlaneUnit::Elements { tile } => along(tile, self.dimensions.dim(dimension)),
            PlaneUnit::Matrix { .. } | PlaneUnit::Instruction => self.stated_extent(dimension),
        }
    }

    /// The values of `K` one unit reads in one lane run on `hw`, where this plane loads its
    /// fragments in lane runs: manual MMA fragments a stage deep on a target whose [`LaneMap`]
    /// covers the instruction's shape and plane width. `None` otherwise.
    pub fn lane_run(&self, hw: &Hardware) -> Option<usize> {
        lane_run(self, hw)
    }

    /// The values of `K` one unit reads in one run where it decodes a packed rhs as it loads its
    /// fragments on `hw`: its share of each of the settings' steps of its instruction. A load of
    /// the rhs is no wider. `None` for a plane reading no packed rhs so: a float one, or the
    /// block-scaled instruction's.
    pub fn decoding_run(&self, hw: &Hardware) -> Option<usize> {
        decoding_run(self, hw)
    }

    /// Whether its units decode a packed rhs as they load its fragments: a plane over a packed
    /// rhs on any instruction but the block-scaled one, which reads the codes as they lie.
    pub fn decodes_packed_rhs(&self) -> bool {
        self.blocks
            .is_some_and(|blocks| blocks.packings.rhs.is_some())
            && !self.instruction.block_scaled()
    }

    /// The extent along `dim` of the leaf a unit reads: one fragment's tile, as deep as its
    /// [`PlaneFragmentDepth`] says.
    pub fn leaf_extent(&self, dim: MatmulDim) -> usize {
        let depth = match self.grid.fragment_depth {
            PlaneFragmentDepth::Instruction => 1,
            PlaneFragmentDepth::Stage => self.grid.depth.get(),
        };
        let [(_, m), (_, n), (_, k)] = match self.instruction {
            PlaneFragmentInstruction::Cmma { .. } | PlaneFragmentInstruction::Mma { .. } => {
                self.fragment_shape(depth)
            }
            PlaneFragmentInstruction::Wgmma { .. } => self.shape(),
        };
        match dim {
            MatmulDim::M => m,
            MatmulDim::N => n,
            MatmulDim::K => k,
        }
    }

    /// The instruction as the tile DSL names it: the tile layer's pick for this plane's
    /// fragments, which its candidates keep alone.
    pub fn tile_instruction(&self) -> Instruction {
        self.instruction.tile_instruction()
    }

    /// 32-bit registers one unit of a `plane_width`-wide plane keeps this microkernel's work in:
    /// its share of every accumulator, and of one step's operands.
    ///
    /// # Guarantees
    ///
    /// - A lower bound on what the compiled kernel holds, which adds addressing and loop state.
    pub fn registers_per_unit(&self, item: &MatmulWorkItem, plane_width: usize) -> u32 {
        let bytes = match self.instruction {
            PlaneFragmentInstruction::Cmma { .. } | PlaneFragmentInstruction::Mma { .. } => {
                self.plane_bytes(item, plane_width)
            }
            // The accumulator alone: its operands stay in shared memory.
            PlaneFragmentInstruction::Wgmma { .. } => {
                self.group_accumulator_bytes(item, plane_width)
            }
        };
        bytes.div_ceil(4) as u32
    }

    /// 32-bit registers one unit of a `plane_width`-wide plane keeps its share of every
    /// accumulator in: what [`registers_per_unit`](Self::registers_per_unit) counts besides one
    /// step's operands, live through the whole walk.
    pub fn accumulator_registers(&self, item: &MatmulWorkItem, plane_width: usize) -> u32 {
        let bytes = match self.instruction {
            PlaneFragmentInstruction::Cmma { .. } | PlaneFragmentInstruction::Mma { .. } => {
                self.plane_accumulator_bytes(item, plane_width)
            }
            PlaneFragmentInstruction::Wgmma { .. } => {
                self.group_accumulator_bytes(item, plane_width)
            }
        };
        bytes.div_ceil(4) as u32
    }
}

impl PlaneFragmentMatmulMicrokernel {
    /// The values of `K` a fragment's lane run looks one scale up for: NVFP4's block. A packed
    /// rhs's fragments decode under scale blocks a whole number of them long, NVFP4's sixteen
    /// values or MXFP4's thirty-two.
    const DECODED_BLOCK_VALUE_COUNT: usize = 16;

    /// What a packed item whose operands are not a 16-bit lhs against an rhs of `e2m1` codes under
    /// one level of `ue4m3` or `ue8m0` scale blocks a multiple of sixteen along `K`, read along
    /// `K` alone, and no outer scale over `ue8m0` ones, is declined with.
    const OPERANDS_UNSERVED: Decline = Decline::FormatUnserved {
        why: "the plane fragment takes a 16-bit lhs against e2m1 codes in blocks of sixteen along K, \
              scaled by ue4m3, or by ue8m0 with no outer scale",
    };

    /// The instruction whose fragments decode a packed rhs as they load on `hw`, over an lhs of
    /// element `lhs`, summed in `sum`: the 16-bit one whose lanes the tile DSL's lane runs are laid
    /// over on its target ([`LaneMap`]), at the shallowest depth the map lays out: NVIDIA's
    /// `16 × 8 × 16`, RDNA's `16 × 16 × 16`. `None` where the target lays out no lane runs.
    fn decoding_instruction(hw: &Hardware, lhs: ElemType, sum: ElemType) -> Option<MmaConfig> {
        let map = LaneMap::try_from(&*hw.target).ok()?;
        let (m, n) = map.edges();
        Some(MmaConfig {
            a_type: lhs,
            b_type: lhs,
            cd_type: sum,
            m: m as u32,
            n: n as u32,
            k: *map.depths().first()? as u32,
        })
    }

    /// What `hw`'s lane map holds of each cell of the decoding instruction's `B`: one unit's
    /// values times the plane's units cover the cells once where each code decodes once.
    /// [`Unoffered`](PlaneFragmentDecoding::Unoffered) where the target lays out no lane runs.
    fn lane_decoding(hw: &Hardware) -> PlaneFragmentDecoding {
        let Ok(map) = LaneMap::try_from(&*hw.target) else {
            return PlaneFragmentDecoding::Unoffered;
        };
        let (_, n) = map.edges();
        let Some(&k) = map.depths().first() else {
            return PlaneFragmentDecoding::Unoffered;
        };
        match map.values_per_unit(k) * LaneMap::PLANE_UNITS == n * k {
            true => PlaneFragmentDecoding::EachCodeOnce,
            false => PlaneFragmentDecoding::EachCodeRepeated,
        }
    }

    /// The values of `K` one unit reads of one decoding instruction on `hw`: its share of the
    /// instruction's `k`, a quad on NVIDIA's `m16n8k16`, half of it on RDNA4's `16 × 16`, all of
    /// it on RDNA3's. `None` where the target lays out no lane runs.
    fn decoding_values(hw: &Hardware) -> Option<usize> {
        let map = LaneMap::try_from(&*hw.target).ok()?;
        Some(map.values_per_unit(*map.depths().first()?))
    }

    /// Whether `hw` runs a plane against a packed rhs for an lhs of element `lhs`, summed in
    /// `sum`: it offers the decoding instruction over `lhs`, which no element but a 16-bit float
    /// has, its target laying that instruction's lanes out as lane runs read them
    /// ([`LaneMap`]), and its planes are the width that lane map is laid over. RDNA3's map holds
    /// each cell of `B` in both halves of the plane, so a plane there decodes each code twice.
    pub(crate) fn decodes(hw: &Hardware, lhs: ElemType, sum: ElemType) -> bool {
        let offered = Self::decoding_instruction(hw, lhs, sum)
            .is_some_and(|decoding| manual_mma(hw).any(|shape| shape == decoding));
        offered && hw.plane_size() == Ok(LaneMap::PLANE_UNITS as u32)
    }

    /// Whether `hw` has a matrix instruction, the plane group MMA for a tile `holder` deals to
    /// plane groups, for the elements `item`'s planes contract: a packed rhs decoded into its
    /// lhs's, two packed inputs by a block-scaled one.
    pub(crate) fn offered_for(hw: &Hardware, item: &MatmulWorkItem, holder: ComputeScope) -> bool {
        let (MatmulOperands { lhs, rhs, .. }, sum) = (item.elements, item.sum);
        let pair = item
            .blocks
            .is_some_and(|space| space.packings.lhs.is_some() && space.packings.rhs.is_some());
        if pair {
            return block_scaled_mma(hw).next().is_some();
        }
        let rhs = match item.blocks {
            Some(_) => lhs,
            None => rhs,
        };
        match holder == ComputeScope::MMA_PLANE_GROUP {
            true => (hw.properties.features.matmul.wgmma.iter())
                .any(|form| [form.elems.a, form.elems.b, form.elems.cd] == [lhs, rhs, sum]),
            false => hw.offers_instruction_for(lhs, rhs, sum),
        }
    }

    /// The planes against the packed rhs of `space`: the fewest fragments along `m` covering the
    /// rows where the item holds its rows whole (up to
    /// [`MAX_PACKED_ROW_COUNT`](Self::MAX_PACKED_ROW_COUNT)), or the settings' fragments along
    /// `m` where a stage tiles them; the settings' fragments along `n` and then every narrower
    /// count down to one, each where its columns close `n`, each fragment a window of the
    /// settings' steps of `K` through the tile DSL's transport. A window is whole windows of `K`
    /// and whole reads of the rhs's scales, and a unit's run of it, one of the four quads of `k`
    /// its fragment's units split, whole reads of the rhs. Only settings stating such a grid size
    /// one ([`windowed_grid`](PlaneFragmentMatmulMicrokernelSettings::windowed_grid)), on a device
    /// offering the decoding instruction over the lhs's element.
    fn packed_candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        grid: PlaneFragmentGrid,
        space: MatmulBlocks,
    ) -> impl Iterator<Item = Self> {
        Self::decoding_instruction(hw, item.elements.lhs, item.sum)
            .zip(Self::decoding_values(hw))
            .into_iter()
            .flat_map(move |(shape, run)| decoding_planes(hw, item, grid, space, shape, run))
    }

    /// The plane against decoded stages of `item`, cut by the tile as a float plane is, its unit
    /// the device's largest whose `k` divides the scale `block`.
    pub(crate) fn decoding_plane(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &PlaneFragmentMatmulMicrokernelSettings,
        block: usize,
    ) -> Option<Self> {
        let grid = PlaneFragmentGrid::from(*settings);
        let values = item
            .elements
            .map(|_, element| FragmentSource::Values(element));
        Self::cut_by_the_tile(hw, item, &grid, values.lhs, values.rhs, Some(block))
            .filter(|_| hw.plane_dim().is_ok())
            .filter(Self::lays_its_rows)
    }

    /// The planes against a float rhs. A plane's settings count the device's
    /// [`matrix_unit`](Self::matrix_unit) for the elements, the fewest of its calls every load
    /// fills whole ([`BaseRegion`](cubecl::tile::BaseRegion)), so the instruction never changes
    /// what a setting means. With fragments one instruction deep, held by a plane, the one plane
    /// holding that tile, which the tile cuts into the calls of the instruction it picks for it
    /// ([`Instruction::for_accumulator`]); otherwise the planes that state their fragments
    /// ([`stated_candidates`](Self::stated_candidates)).
    fn float_candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        grid: PlaneFragmentGrid,
    ) -> impl Iterator<Item = Self> {
        let (cut, stated) = match (grid.holder, grid.fragment_depth) {
            (ComputeScope::Plane, PlaneFragmentDepth::Instruction) => {
                (Self::cut_over_values(hw, item, &grid), None)
            }
            _ => (None, Some(Self::stated_candidates(hw, item, grid))),
        };
        cut.into_iter().chain(stated.into_iter().flatten())
    }

    /// The plane whose tile the tile cuts, its fragments loaded from the float `item`'s values,
    /// where the device commits to a plane width.
    fn cut_over_values(
        hw: &Hardware,
        item: &MatmulWorkItem,
        grid: &PlaneFragmentGrid,
    ) -> Option<Self> {
        let values = item
            .elements
            .map(|_, element| FragmentSource::Values(element));
        Self::cut_by_the_tile(hw, item, grid, values.lhs, values.rhs, None)
            .filter(|_| hw.plane_dim().is_ok())
    }

    /// The planes against a float rhs that state their fragments, a grid of their instruction's
    /// calls cutting the tile its settings name in the device's matrix unit: every matrix
    /// instruction the device offers for the elements that the tile picks for a fragment of its
    /// own shape, as deep as the settings say, the fragment API's first, each the one that
    /// contracts the most per call first; the plane group MMA alone where the settings deal the
    /// tiles to plane groups. What a caller that walks its fragments itself reads, as attention's
    /// products do, and the planes whose fragments are a stage deep.
    fn stated_candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        grid: PlaneFragmentGrid,
    ) -> impl Iterator<Item = Self> {
        let (wgmma, matrix) = match grid.holder == ComputeScope::MMA_PLANE_GROUP {
            true => (Self::wgmma(hw, item, &grid), None),
            false => (None, grid.unit_of(hw, item, None)),
        };
        let wgmma = wgmma.map(move |instruction| {
            Self::stating(hw, instruction, PlaneUnit::Instruction, item, grid)
        });
        let matrix = matrix
            .into_iter()
            .flat_map(move |(unit, calls)| Self::matrix_planes(hw, item, grid, unit, calls));
        wgmma.into_iter().chain(matrix)
    }

    /// [`stated_candidates`](Self::stated_candidates) where the grid counts the device's matrix
    /// `unit`, the `calls` of it every load fills whole along each dimension.
    fn matrix_planes(
        hw: &Hardware,
        item: &MatmulWorkItem,
        grid: PlaneFragmentGrid,
        unit: [usize; 3],
        calls: [usize; 3],
    ) -> impl Iterator<Item = Self> {
        let (MatmulOperands { lhs, rhs, .. }, sum) = (item.elements, item.sum);
        let cmma = hw
            .properties
            .features
            .matmul
            .cmma
            .iter()
            .copied()
            .for_triple(lhs, rhs, sum)
            .largest_first()
            .map(|shape| PlaneFragmentInstruction::Cmma { shape });
        let mma = manual_mma(hw)
            .for_triple(lhs, rhs, sum)
            .deepest()
            .largest_first()
            .map(PlaneFragmentInstruction::mma);
        let deep = grid.fragment_depth == PlaneFragmentDepth::Stage;
        cmma.chain(mma)
            .filter(move |_| hw.plane_dim().is_ok())
            .filter(move |instruction| !deep || instruction.contracts_deeper_fragments())
            .filter_map(move |instruction| {
                Self::stating(
                    hw,
                    instruction,
                    PlaneUnit::Matrix { unit, calls },
                    item,
                    grid,
                )
                .stated(hw, item.elements)
            })
            .filter(move |plane| {
                let values = item
                    .elements
                    .map(|_, element| FragmentSource::Values(element));
                plane.tiles_pick(hw, item.sum, values.lhs, values.rhs)
            })
    }

    /// A plane stating `instruction` against the float `item`, its settings counting `unit`: it
    /// spends what the instruction does.
    fn stating(
        hw: &Hardware,
        instruction: PlaneFragmentInstruction,
        unit: PlaneUnit,
        item: &MatmulWorkItem,
        grid: PlaneFragmentGrid,
    ) -> Self {
        Self::over(instruction, instruction.cost(&hw.target), unit, item, grid)
    }

    /// A plane over `instruction` against the float `item`, spending `cost`, its settings
    /// counting `unit`.
    fn over(
        instruction: PlaneFragmentInstruction,
        cost: StepCost,
        unit: PlaneUnit,
        item: &MatmulWorkItem,
        grid: PlaneFragmentGrid,
    ) -> Self {
        Self {
            instruction,
            cost,
            orders: instruction.orders(item.layouts),
            grid,
            dimensions: item.dimensions,
            blocks: None,
            k_stated: PlaneFragmentKStatement::Caller,
            unit,
        }
    }

    /// The plane whose tile, one unit deep, the tile cuts into the calls of the instruction it
    /// picks, its operands' fragments loaded from `lhs` and `rhs`, its settings counting the
    /// device's matrix unit, where the tile picks the fragment API or the crate's own transport
    /// over plain values: the instruction's shape is the cell the tile cuts the plane's tile into.
    fn cut_by_the_tile(
        hw: &Hardware,
        item: &MatmulWorkItem,
        grid: &PlaneFragmentGrid,
        lhs: FragmentSource,
        rhs: FragmentSource,
        block: Option<usize>,
    ) -> Option<Self> {
        let (unit, calls) = grid.unit_of(hw, item, block)?;
        let ([m, n, k], [calls_m, calls_n, _]) = (unit, calls);
        let tile = [
            grid.along_m.get() * m * calls_m,
            grid.along_n.get() * n * calls_n,
        ];
        let elements = MmaConfig {
            a_type: item.elements.lhs,
            b_type: item.elements.rhs,
            cd_type: item.sum,
            m: 0,
            n: 0,
            k: k as u32,
        };
        let (instruction, cost) = Self::tiles_cut(hw, grid, tile, elements, lhs, rhs)?;
        let unit = PlaneUnit::Matrix { unit, calls };
        Some(Self::over(instruction, cost, unit, item, *grid))
    }

    /// What computing the Step of a plane's tile of `tile` along the caller's `m` and `n`,
    /// `elements.k` deep, spends, its operands' fragments loaded from `lhs` and `rhs`, and the
    /// instruction the tile picks for it, `elements` cut into the cell each call fills, where the
    /// tile picks the fragment API or the crate's own transport over plain values.
    fn tiles_cut(
        hw: &Hardware,
        grid: &PlaneFragmentGrid,
        tile: [usize; 2],
        elements: MmaConfig,
        lhs: FragmentSource,
        rhs: FragmentSource,
    ) -> Option<(PlaneFragmentInstruction, StepCost)> {
        let [rows_edge, columns_edge] = match grid.rows_along {
            PlaneFragmentRowsAlong::M => tile,
            PlaneFragmentRowsAlong::N => [tile[1], tile[0]],
        };
        let (rows, columns) = rows_first(grid.rows_along, lhs, rhs);
        let step = ProductStep {
            shape: [rows_edge, columns_edge, elements.k as usize],
            holder: grid.holder,
            lhs: rows,
            rhs: columns,
            sum: elements.cd_type,
        };
        let (device, target) = (&hw.properties, &hw.target);
        let call = Instruction::for_accumulator(
            device,
            target,
            step.holder,
            step.lhs,
            step.rhs,
            step.sum,
            step.shape,
        )?;
        let instruction = Self::picked(call, [elements.a_type, elements.b_type, elements.cd_type])?;
        Some((instruction, step.cost(device, target)?))
    }

    /// The tile's `call` as one of its fragments, of the lhs, rhs and sum `types`, at the call's
    /// shape. `None` for any instruction but the fragment API and the crate's own transport over
    /// plain values.
    fn picked(
        call: ShapedInstruction,
        [a_type, b_type, cd_type]: [ElemType; 3],
    ) -> Option<PlaneFragmentInstruction> {
        let [m, n, k] = call.shape.map(|edge| edge as u32);
        let shape = MmaConfig {
            a_type,
            b_type,
            cd_type,
            m,
            n,
            k,
        };
        match call.instruction {
            Instruction::Cmma => Some(PlaneFragmentInstruction::Cmma { shape }),
            Instruction::Mma {
                operands: MmaOperands::Plain,
                ..
            } => Some(PlaneFragmentInstruction::mma(shape)),
            _ => None,
        }
    }

    /// A plane holding `step`'s tile on the tile's `pick` for it, spending `cost`.
    fn holding(
        item: &MatmulWorkItem,
        grid: PlaneFragmentGrid,
        step: ProductStep,
        pick: ShapedInstruction,
        cost: StepCost,
    ) -> Option<Self> {
        let instruction = Self::picked(pick, [item.elements.lhs, item.elements.rhs, item.sum])?;
        let unit = PlaneUnit::Elements { tile: step.shape };
        Some(Self::over(instruction, cost, unit, item, grid))
    }

    /// Whether the tile picks this plane's instruction for one of its fragments, as deep as its
    /// settings say, its operands loaded from `lhs` and `rhs` and summed in `sum`, and fills it in
    /// one call: the fragments the plane states are the tile's own.
    fn tiles_pick(
        &self,
        hw: &Hardware,
        sum: ElemType,
        lhs: FragmentSource,
        rhs: FragmentSource,
    ) -> bool {
        let [(_, m), (_, n), _] = self.instruction.shape_along(self.grid.rows_along);
        let (rows, columns) = rows_first(self.grid.rows_along, lhs, rhs);
        let shape = [m, n, self.leaf_extent(MatmulDim::K)];
        let picked = Instruction::for_accumulator(
            &hw.properties,
            &hw.target,
            self.grid.holder,
            rows,
            columns,
            sum,
            shape,
        );
        picked
            == Some(ShapedInstruction {
                instruction: self.tile_instruction(),
                shape,
            })
    }

    /// This plane stating its fragments, a grid of its instruction's calls, where its settings
    /// count the device's matrix unit ([`stated_candidates`](Self::stated_candidates)). `None`
    /// where the instruction does not cut the plane's tile in whole
    /// [`BaseRegion`](cubecl::tile::BaseRegion)s.
    fn stated(self, hw: &Hardware, elements: MatmulOperands<ElemType>) -> Option<Self> {
        let PlaneUnit::Matrix { unit, calls } = self.unit else {
            return Some(self);
        };
        let [(_, m), (_, n), (_, k)] = self.shape();
        Some(Self {
            grid: self
                .grid
                .in_calls(hw, &elements, (unit, calls), [m, n, k])?,
            unit: PlaneUnit::Instruction,
            ..self
        })
    }

    /// The planes reading both packed inputs of `space` as they are stored: each block-scaled
    /// instruction the device offers for their formats ([`block_scaled_for`]), the largest first,
    /// whose step of `K` is whole blocks. A fragment's window spans its steps' blocks along `KB`
    /// and the whole of each along `KI`, and the instruction reads the values as they lie, and
    /// their scales as a word where a word of them feeds one or more whole steps, one a block otherwise
    /// ([`scale_word_is_a_step`](PlaneFragmentInstruction::scale_word_is_a_step)).
    fn block_scaled_candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        grid: PlaneFragmentGrid,
        space: MatmulBlocks,
    ) -> impl Iterator<Item = Self> {
        let committed = hw.plane_dim().is_ok();
        let deep = grid.fragment_depth == PlaneFragmentDepth::Stage;
        let block = space.operand(MatmulOperand::Rhs).grouping(K, space.k);
        // The block-scaled instruction tiles the rows by its fragments.
        let rows_tiled = item.rows == MatmulRows::Tiled;
        // Each input under its own scheme, at its own block along `K`.
        let input = |input: MatmulOperand| {
            let packing = space.packings.get(input)?;
            Some((packing.scheme, space.operand(input).grouping(K, space.k)?))
        };
        // The offered instructions outlive the schemes they are read against: kept, as
        // `block_scaled_for` sorts them into a list of its own anyway.
        let offered: Vec<_> = match input(MatmulOperand::Lhs).zip(input(MatmulOperand::Rhs)) {
            Some(((lhs, lhs_block), (rhs, rhs_block))) => {
                block_scaled_for(hw, (&lhs, lhs_block), (&rhs, rhs_block)).collect()
            }
            None => Vec::new(),
        };
        offered
            .into_iter()
            .filter(move |instruction| instruction.shape.cd_type == item.sum)
            .map(PlaneFragmentInstruction::block_scaled_mma)
            .filter(move |_| committed && rows_tiled && block.is_some())
            // It contracts a fragment its own step deep, so a plane whose fragments span a
            // stage's steps of `K` is not one it serves.
            .filter(move |instruction| !deep || instruction.contracts_deeper_fragments())
            // A step of the instruction holds whole reads of each input's values, and when a
            // single packed scale word feeds one or more whole steps, scales stay packed at full
            // word width rather than narrowing to one scale at a time (`MatmulBlocks::within`).
            .filter_map(move |instruction| {
                let [_, _, (_, k)] = instruction.shape();
                let scale_window = instruction
                    .form()
                    .filter(|&form| instruction.scale_word_is_a_step(form))
                    .map_or(k, PlaneFragmentInstruction::scale_word_values);
                let plane = Self {
                    instruction,
                    cost: instruction.cost(&hw.target),
                    orders: instruction.orders(item.layouts),
                    grid,
                    dimensions: item.dimensions,
                    blocks: None,
                    k_stated: PlaneFragmentKStatement::Blocks,
                    unit: PlaneUnit::Instruction,
                };
                Some(plane.with_blocks(Some(space.within(k, scale_window)?)))
            })
    }

    /// Bytes one unit of a `plane_width`-wide plane keeps of its accumulator and of one step's
    /// operands, spread over the plane's units.
    fn plane_bytes(&self, item: &MatmulWorkItem, plane_width: usize) -> usize {
        let [tile_m, tile_n] = self.tile_edges();
        let [_, _, (_, k)] = self.shape();
        // Bits rather than bytes: an `e2m1` value is half of one.
        let plane = tile_m * tile_n * item.sum.size()
            + tile_m * k * item.elements.lhs.size_bits() / 8
            + tile_n * k * item.elements.rhs.size_bits() / 8;
        plane.div_ceil(plane_width.max(1))
    }

    /// Bytes one unit of a `plane_width`-wide plane keeps of its accumulator, spread over the
    /// plane's units.
    fn plane_accumulator_bytes(&self, item: &MatmulWorkItem, plane_width: usize) -> usize {
        let [tile_m, tile_n] = self.tile_edges();
        (tile_m * tile_n * item.sum.size()).div_ceil(plane_width.max(1))
    }

    /// Bytes one unit of a plane group's `plane_width`-wide planes keeps of the group's
    /// accumulator, spread over its planes.
    fn group_accumulator_bytes(&self, item: &MatmulWorkItem, plane_width: usize) -> usize {
        let [(_, m), (_, n), _] = self.shape();
        let units = self.instruction.planes() * plane_width.max(1);
        (m * n * item.sum.size()).div_ceil(units)
    }

    /// Its instruction's `m × n × k`, its rows along the dimension the settings lay them along.
    fn shape(&self) -> [(MatmulDim, usize); 3] {
        self.instruction.shape_along(self.grid.rows_along)
    }

    /// Whether its instruction lays its rows where its settings ask: along `m` everywhere; along
    /// `n` only for the manual-mma fragments as deep as a stage, a 16-bit instruction's, which
    /// load both factors in lane runs and so fill either side of it. The block-scaled
    /// instruction and the step-at-a-time decode read their packed factor as a `B` alone.
    fn lays_its_rows(&self) -> bool {
        match self.grid.rows_along {
            PlaneFragmentRowsAlong::M => true,
            PlaneFragmentRowsAlong::N => {
                matches!(self.instruction, PlaneFragmentInstruction::Mma { .. })
                    && !self.instruction.block_scaled()
                    && self.grid.fragment_depth == PlaneFragmentDepth::Stage
            }
        }
    }

    /// The dimensions `K` is stated over, each with what one fragment `depth` instruction steps
    /// deep spans of it: the instruction's whole step along the caller's `K` dimension, or, where
    /// the plane reads a packed rhs as stored (the block-scaled instruction, or fragments that
    /// decode it as they load), the blocks its steps cover along `KB` beside the whole of each
    /// block along `KI`, or one block along `KB` and the part of it they cover along `KI`.
    fn k_dimensions(&self, depth: usize) -> Vec<(Dimension, usize)> {
        let [_, _, (_, k)] = self.shape();
        match (self.blocks, self.k_stated) {
            (Some(space), PlaneFragmentKStatement::Blocks) => {
                blocked_k_dimensions(&space, k * depth)
            }
            _ => vec![(self.dimensions.k, k * depth)],
        }
    }

    /// How a stage it reads holds its cells where one TMA box lands it whole
    /// ([`PlaneFragmentInstruction::landed_stage_tile`]): each tile the whole stage deep along
    /// every dimension `K` is stated over, its rows swizzled where its instruction reads them so
    /// and in order where it cannot, since a box lands no padding (`read_by`).
    pub(crate) fn landed_stage_storage(&self, stage: &MatmulStage) -> StageStorage {
        let (beside, dimensions): (Vec<Dimension>, _) =
            (stage.beside().collect(), stage.dimensions());
        let whole_k: Vec<_> = self
            .k_dimensions(1)
            .into_iter()
            .map(|(dimension, _)| (dimension, stage.extent(dimension)))
            .collect();
        let tile = self.instruction.landed_stage_tile(
            &beside,
            dimensions,
            stage.extent(dimensions.k),
            self.grid.rows_along,
        );
        let swizzled = StageStorage::Tiled {
            block: Self::over_k(tile, &whole_k),
            chunks: RowChunks::Swizzled,
            order: StageOrder::AsSource,
        };
        self.read_by(swizzled, CopyEngine::Tma)
    }

    /// `tile` with its extents along `K` restated as `k_dimensions`: an instruction tiles `K` as
    /// one dimension, where a block-scaled plane states it as its scale blocks and the position
    /// inside one, which the stage lays beside its other dimensions.
    fn over_k(
        tile: Vec<(Dimension, usize)>,
        k_dimensions: &[(Dimension, usize)],
    ) -> Vec<(Dimension, usize)> {
        tile.into_iter()
            .map(|(dimension, extent)| {
                k_dimensions
                    .iter()
                    .copied()
                    .find(|&(k_dimension, _)| k_dimension == dimension)
                    .unwrap_or((dimension, extent))
            })
            .collect()
    }

    /// The dimension its steps of `K` walk: `K` itself, or the blocks a plane reading a packed rhs
    /// as stored steps across.
    pub(crate) fn walked(&self) -> Dimension {
        match (self.blocks, self.k_stated) {
            (Some(_), PlaneFragmentKStatement::Blocks) => blocked(K).0,
            _ => self.dimensions.k,
        }
    }

    /// This plane reading a stage that holds its packed rhs as it is stored, `K` in the rhs's
    /// blocks ([`PlaneFragmentKStatement::Blocks`]).
    pub(crate) fn reading_a_stage_as_stored(self) -> Self {
        Self {
            k_stated: PlaneFragmentKStatement::Blocks,
            ..self
        }
    }

    /// What one step of the plane covers against a packed rhs: its fragments over a window of
    /// `K`, split into the rhs's scale blocks, and a unit level that cuts nothing, so the plane
    /// contracts its whole grid of fragments at once and shares each decoded rhs fragment across
    /// all fragments along `m` and each lhs fragment across all fragments along `n`. With one
    /// fragment along `m`, the rows walk over every row so a decode's few overhang the fragment
    /// rather than shrink it; with several fragments along `m`, the grid walks `along_m`
    /// fragments explicitly so each fragment covers its full instruction edge and cubes box `m`.
    /// A cube whose planes share a step states them around this. `None` for a float rhs.
    pub(crate) fn step_levels(&self) -> Option<Levels> {
        let space = self.blocks?;
        let block = space.operand(MatmulOperand::Rhs).grouping(K, space.k)?;
        let MatmulDimensions { m, n, .. } = self.dimensions;
        let (blocks, inside) = blocked(K);
        let [(_, rows), (_, columns), _] = self.shape();
        let window = Space::new(&[(K, self.leaf_extent(MatmulDim::K))]);
        let leaf = Levels::leaf(&[
            (m, rows),
            (n, columns),
            (blocks, window.count_along(K, &Space::new(&[(K, block)]))?),
            (inside, block),
        ]);
        let fragments = match (self.grid.along_m.get(), self.grid.along_n.get()) {
            (1, 1) => leaf.walk_every(&[m]),
            (1, along_n) => leaf.walk_every(&[m]).walk(&[(n, along_n)]),
            (along_m, 1) => leaf.walk(&[(m, along_m)]),
            (along_m, along_n) => leaf.walk(&[(m, along_m), (n, along_n)]),
        };
        Some(fragments.units(&[]))
    }

    /// Like [`step_levels`](Self::step_levels), leaving `m` open even when `along_m == 1` so an
    /// enclosing shared cube level can cut both `[m, n]` (required by `LastArrival`, whose slot
    /// layout stacks boxes along the output's first dimension). `None` for a float rhs.
    pub(crate) fn step_levels_open_rows(&self) -> Option<Levels> {
        let space = self.blocks?;
        let block = space.operand(MatmulOperand::Rhs).grouping(K, space.k)?;
        let MatmulDimensions { m, n, .. } = self.dimensions;
        let (blocks, inside) = blocked(K);
        let [(_, rows), (_, columns), _] = self.shape();
        let window = Space::new(&[(K, self.leaf_extent(MatmulDim::K))]);
        let leaf = Levels::leaf(&[
            (m, rows),
            (n, columns),
            (blocks, window.count_along(K, &Space::new(&[(K, block)]))?),
            (inside, block),
        ]);
        let fragments = match (self.grid.along_m.get(), self.grid.along_n.get()) {
            (1, 1) => leaf,
            (1, along_n) => leaf.walk(&[(n, along_n)]),
            (along_m, 1) => leaf.walk(&[(m, along_m)]),
            (along_m, along_n) => leaf.walk(&[(m, along_m), (n, along_n)]),
        };
        Some(fragments.units(&[]))
    }

    /// The statement's [`tiling`](MatmulStatement::tiling) through a stage `blocks` deep: its
    /// steps of `K` walk every block along `blocks.0` too, each step one grid of instructions
    /// inside one block. What a stage of several scale blocks of `K` is contracted in, the
    /// instruction stepping inside a block.
    pub(crate) fn tiling_over(&self, blocks: (Dimension, usize)) -> Levels {
        self.tiling_levels(&[], &[blocks], MatrixTileLeaf::Whole)
    }

    /// Like [`tiling_over`](Self::tiling_over), with `PlaneUnit::Matrix` tiles explicitly split
    /// into instruction-sized cells below the plane level so `Tile::accumulator` does not need to
    /// cut a multi-dimension leaf (e.g., when a unit-extent `S` role axis sits between `M` and `N`).
    ///
    /// Assumes that when `self.unit` is `PlaneUnit::Matrix`, `self.tile_edges()` are exact
    /// multiples of `self.shape()`'s `(m, n)` edges (guaranteed by `cut_by_the_tile`).
    pub(crate) fn tiling_in_cells(&self, outer: &[(Dimension, usize)]) -> Levels {
        self.tiling_levels(&[], outer, MatrixTileLeaf::Cells)
    }

    /// The levels inside one plane's tile, its leaf also spanning `held`, its steps of `K`
    /// walking `outer` before the instruction's own steps.
    fn tiling_levels(
        &self,
        held: &[(Dimension, usize)],
        outer: &[(Dimension, usize)],
        leaf: MatrixTileLeaf,
    ) -> Levels {
        // A fragment as deep as the stage's steps holds them all: the plane walks one step.
        let (depth, steps) = match self.grid.fragment_depth {
            PlaneFragmentDepth::Instruction => (1, self.steps_of_k()),
            PlaneFragmentDepth::Stage => (self.grid.depth.get(), 1),
        };
        let tiling = match (self.instruction, self.unit, leaf) {
            // The plane's tile, one step of `K` deep: the tile cuts it into its instruction's
            // calls.
            (
                PlaneFragmentInstruction::Cmma { .. } | PlaneFragmentInstruction::Mma { .. },
                PlaneUnit::Matrix { .. },
                MatrixTileLeaf::Whole,
            ) => self.cut_tile_levels(depth, held),
            // Same matrix-unit tile, explicitly split into instruction-sized cells when it spans
            // more than one cell.
            (
                PlaneFragmentInstruction::Cmma { .. } | PlaneFragmentInstruction::Mma { .. },
                PlaneUnit::Matrix { .. },
                MatrixTileLeaf::Cells,
            ) => self.cell_tile_levels(depth),
            // The plane's tile as it states it: the tile cuts it and walks its `K`.
            (
                PlaneFragmentInstruction::Cmma { .. } | PlaneFragmentInstruction::Mma { .. },
                PlaneUnit::Elements { tile },
                _,
            ) => self.stated_tile_levels(tile, held),
            (
                PlaneFragmentInstruction::Cmma { .. } | PlaneFragmentInstruction::Mma { .. },
                _,
                _,
            ) => self.fragment_grid_levels(depth, held),
            // The steps along `n` are the instruction's own width: one instruction a group.
            (PlaneFragmentInstruction::Wgmma { .. }, _, _) => self.group_levels(held),
        };
        let steps: Vec<(Dimension, usize)> = outer
            .iter()
            .copied()
            .chain([(self.walked(), steps)])
            .collect();
        tiling.walk(&steps)
    }

    /// The plane's `PlaneUnit::Matrix` tile, `depth` steps of `K` deep, explicitly cut into
    /// instruction-sized cells when it spans multiple cells.
    fn cell_tile_levels(&self, depth: usize) -> Levels {
        let MatmulDimensions { m, n, .. } = self.dimensions;
        let [tile_m, tile_n] = self.tile_edges();
        let [(_, cell_m), (_, cell_n), _] = self.shape();
        assert!(
            tile_m.is_multiple_of(cell_m) && tile_n.is_multiple_of(cell_n),
            "a matrix-unit plane tile ({tile_m} x {tile_n}) is whole instruction cells ({cell_m} x {cell_n})"
        );
        if tile_m == cell_m && tile_n == cell_n {
            return self.cut_tile_levels(depth, &[]);
        }
        let leaf: Vec<_> = [(m, cell_m), (n, cell_n)]
            .into_iter()
            .chain(self.k_dimensions(depth))
            .collect();
        Levels::leaf(&leaf).walk(&[(m, tile_m / cell_m), (n, tile_n / cell_n)])
    }

    /// The plane's tile, `depth` steps of `K` deep, beside `held`, as one leaf.
    fn cut_tile_levels(&self, depth: usize, held: &[(Dimension, usize)]) -> Levels {
        let MatmulDimensions { m, n, .. } = self.dimensions;
        let [tile_m, tile_n] = self.tile_edges();
        let leaf: Vec<_> = [(m, tile_m), (n, tile_n)]
            .into_iter()
            .chain(self.k_dimensions(depth))
            .chain(held.iter().copied())
            .collect();
        Levels::leaf(&leaf)
    }

    /// The plane's stated `tile` of `m × n × k` elements beside `held`, as one leaf.
    fn stated_tile_levels(&self, tile: [usize; 3], held: &[(Dimension, usize)]) -> Levels {
        let MatmulDimensions { m, n, k } = self.dimensions;
        let [tile_m, tile_n, tile_k] = tile;
        let leaf: Vec<_> = [(m, tile_m), (n, tile_n), (k, tile_k)]
            .into_iter()
            .chain(held.iter().copied())
            .collect();
        Levels::leaf(&leaf)
    }

    /// One fragment, `depth` steps of `K` deep, beside `held`, walked over the grid's fragments
    /// along `m` and `n`.
    fn fragment_grid_levels(&self, depth: usize, held: &[(Dimension, usize)]) -> Levels {
        let MatmulDimensions { m, n, .. } = self.dimensions;
        let [(_, rows), (_, columns), _] = self.shape();
        let leaf: Vec<_> = [(m, rows), (n, columns)]
            .into_iter()
            .chain(self.k_dimensions(depth))
            .chain(held.iter().copied())
            .collect();
        Levels::leaf(&leaf).walk(&[(m, self.grid.along_m.get()), (n, self.grid.along_n.get())])
    }

    /// One plane group instruction beside `held`, walked once along `m` and `n`.
    fn group_levels(&self, held: &[(Dimension, usize)]) -> Levels {
        let MatmulDimensions { m, n, .. } = self.dimensions;
        let leaf: Vec<_> = self
            .dimensions
            .name(self.shape())
            .into_iter()
            .chain(held.iter().copied())
            .collect();
        Levels::leaf(&leaf).walk(&[(m, 1), (n, 1)])
    }

    /// [`tile_extent`](Self::tile_extent) where the plane states its tile in units: its edges
    /// along `m` and `n`, and the steps of `K` it walks through one stage.
    fn stated_extent(&self, dimension: Dimension) -> usize {
        let [(_, _), (_, _), (_, k)] = self.shape();
        let steps = self.steps_of_k();
        let k_dimensions = self.k_dimensions(steps);
        if let Some(&(_, extent)) = k_dimensions
            .iter()
            .find(|&&(k_dimension, _)| k_dimension == dimension)
        {
            return extent;
        }
        let [tile_m, tile_n] = self.tile_edges();
        match self.dimensions.dim(dimension) {
            Some(MatmulDim::M) => tile_m,
            Some(MatmulDim::N) => tile_n,
            Some(MatmulDim::K) => steps * k,
            _ => 1,
        }
    }

    /// The edges along `m` and `n` of the tile one plane holds: its settings' grid of the device's
    /// matrix unit, or of its instruction's calls; the plane group MMA's one instruction.
    fn tile_edges(&self) -> [usize; 2] {
        match (self.instruction, self.unit) {
            (PlaneFragmentInstruction::Wgmma { .. }, _) => self.instruction_edges(),
            (
                _,
                PlaneUnit::Matrix {
                    unit: [m, n, _],
                    calls: [calls_m, calls_n, _],
                },
            ) => self.grid.tile_edges([m * calls_m, n * calls_n]),
            (
                _,
                PlaneUnit::Elements {
                    tile: [tile_m, tile_n, _],
                },
            ) => [tile_m, tile_n],
            (_, PlaneUnit::Instruction) => self.grid.tile_edges(self.instruction_edges()),
        }
    }

    /// Its instruction's edges along `m` and `n`, its rows along the dimension the settings lay
    /// them along.
    fn instruction_edges(&self) -> [usize; 2] {
        let [(_, m), (_, n), _] = self.shape();
        [m, n]
    }

    /// The instruction steps of `K` one stage walks: its settings' depth in the device's matrix
    /// unit's calls, or in its instruction's; one, for a tile stated in elements, whose `K` the
    /// tile walks.
    fn steps_of_k(&self) -> usize {
        let depth = self.grid.depth.get();
        match self.unit {
            PlaneUnit::Matrix {
                calls: [_, _, calls_k],
                ..
            } => depth * calls_k,
            // The tile walks the plane's whole `K`: the plane states one step of it.
            PlaneUnit::Elements { .. } => 1,
            PlaneUnit::Instruction => depth,
        }
    }

    /// The shape of one of its fragments, `depth` of the instruction's steps of `K` deep.
    fn fragment_shape(&self, depth: usize) -> [(MatmulDim, usize); 3] {
        let [m, n, (dim, k)] = self.shape();
        [m, n, (dim, k * depth)]
    }

    /// Bytes of the window one plane's sum bounces through where `scratch` holds one: one call's
    /// cell or its whole tile of `item`'s sum ([`StepCost::scratch_cells`]). None where its units
    /// write their own cells.
    pub(crate) fn scratch_bytes(&self, item: &MatmulWorkItem, scratch: Scratch) -> usize {
        self.cost.scratch_cells(self.tile_edges(), scratch) * item.sum.size()
    }

    /// The plane group MMA for `item` at `settings`, where every rule it runs under holds: the
    /// device offers its form and a bulk tensor copy to land its stages; its planes are as wide as
    /// a plane group's ([`PlaneFragmentInstruction::plane_group_plane_units`]); the rhs lies
    /// `{n, k}`, as both operands must, K-major; the settings hold one step along `m`, a form
    /// `along_n` granules wide the form spans, and a stage of `depth` steps of `K` whose rows, each
    /// operand's, are one 32, 64 or 128-byte swizzle span, which the instruction's descriptors
    /// read. The cube walking it adds what only its fill decides
    /// ([`CubeStagedMatmulMicrokernel::resolve`](crate::matmul::cube::CubeStagedMatmulMicrokernel::resolve)).
    fn wgmma(
        hw: &Hardware,
        item: &MatmulWorkItem,
        grid: &PlaneFragmentGrid,
    ) -> Option<PlaneFragmentInstruction> {
        let (lhs, rhs, sum) = (item.elements.lhs, item.elements.rhs, item.sum);
        let config = hw
            .properties
            .features
            .matmul
            .wgmma
            .iter()
            .copied()
            .find(|form| form.elems.a == lhs && form.elems.b == rhs && form.elems.cd == sum)?;
        let n = grid.along_n.get() * config.n_granularity as usize;
        // Both operands' stage along_m are one swizzle span: each operand's descriptor reads its
        // own.
        let spans_a_swizzle = |elem: ElemType| {
            matches!(
                grid.depth.get() * config.k as usize * elem.size(),
                32 | 64 | 128
            )
        };
        let runs = hw.bulk_tensor_copy()
            && hw.plane_dim() == Ok(PlaneFragmentInstruction::plane_group_plane_units() as u32)
            && item.layouts.rhs == MatmulLayout::Col
            && grid.along_m.get() == 1
            && config.supports_n(n as u32)
            && spans_a_swizzle(lhs)
            && spans_a_swizzle(rhs);
        runs.then_some(PlaneFragmentInstruction::Wgmma { config, n })
    }

    /// The caller's dimensions its levels are stated along.
    pub(crate) fn dimensions(&self) -> MatmulDimensions {
        self.dimensions
    }

    /// The block-split space a packed rhs it reads straight from memory puts the product in, over
    /// the rows of its own tile.
    pub(crate) fn blocks(&self) -> Option<MatmulBlocks> {
        self.blocks
    }

    /// How the tiles it reads state `K`.
    pub(crate) fn k_stated(&self) -> PlaneFragmentKStatement {
        self.k_stated
    }

    /// This plane with a grid of `along_m` by `along_n` fragments, `depth` steps of `K` a stage,
    /// every other value its own.
    pub(crate) fn widened(
        self,
        along_m: NonZeroUsize,
        along_n: NonZeroUsize,
        depth: NonZeroUsize,
    ) -> Self {
        Self {
            grid: PlaneFragmentGrid {
                along_m,
                along_n,
                depth,
                ..self.grid
            },
            ..self
        }
    }

    /// This plane reading the packed rhs of `blocks`, or a float one: their space over the rows
    /// of its own tile ([`MatmulBlocks::over_rows`]), so every product whose rows it covers runs
    /// one kernel.
    pub(crate) fn with_blocks(self, blocks: Option<MatmulBlocks>) -> Self {
        let [rows, _] = self.tile_edges();
        Self {
            blocks: blocks.map(|space| space.over_rows(rows)),
            ..self
        }
    }
}

impl Microkernel for PlaneFragmentMatmulMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = PlaneFragmentMatmulMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "the device offers no matrix instruction the plane takes for these elements and extents";

    /// [`DECLINE`](Self::DECLINE), and for a grid dealt to plane groups what the plane group MMA
    /// runs under.
    fn decline(settings: &Self::Settings) -> &'static str {
        settings.decline()
    }

    fn runs_on(hw: &Hardware, item: &MatmulWorkItem, settings: &Self::Settings) -> bool {
        hw.plane_dim().is_ok() && Self::offered_for(hw, item, settings.holder)
    }

    /// Its [`RACED`](PlaneFragmentMatmulMicrokernelSettings::RACED) grids, the same on every
    /// device.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::RACED.to_vec()
    }

    /// Any float item. A packed one ([`MatmulWorkItem::blocks`]) whose rows a stage tiles, or that
    /// holds from one to [`MAX_PACKED_ROW_COUNT`](Self::MAX_PACKED_ROW_COUNT) whole, against
    /// operands it contracts (`OPERANDS_UNSERVED`): a 16-bit lhs against an rhs it decodes, or,
    /// rows tiled, two inputs read as the codes they store.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        admitted(item)
    }

    /// Every matrix instruction this device offers for these elements and this sum at a shape the
    /// tile layer picks it for ([`Instruction::for_accumulator`]), the one that
    /// contracts the most per call first; none where the device offers none, as a plane holds a
    /// fragment. A matrix instruction spreads its fragment across the plane, so it is offered only
    /// where the device commits to one plane width. Where the settings deal the tiles to
    /// plane groups, the plane group MMA alone, where it runs. Against a packed rhs, the planes
    /// that decode it as they load, at the grids
    /// [`windowed`](PlaneFragmentMatmulMicrokernelSettings::windowed) names, narrowed until their
    /// columns close `n`.
    fn candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let grid = PlaneFragmentGrid::from(*settings);
        let (block_scaled, packed, float) = match item.blocks {
            Some(space) if item.both_stored_as_codes() => (Some(space), None, None),
            Some(space) => (None, Some(space), None),
            None => (None, None, Some(())),
        };
        let block_scaled = block_scaled
            .into_iter()
            .flat_map(move |space| Self::block_scaled_candidates(hw, item, grid, space));
        let packed = packed
            .into_iter()
            .flat_map(move |space| Self::packed_candidates(hw, item, grid, space));
        let float = float
            .into_iter()
            .flat_map(move |()| Self::float_candidates(hw, item, grid));
        block_scaled
            .chain(packed)
            .chain(float)
            .filter(Self::lays_its_rows)
    }

    /// The leaf a unit reads is one instruction's tile of each operand: it reads each input in
    /// stretches of the leaf's extent along the dimension its tiles lie along. It writes only its
    /// accumulator; the drain into the output is its walker's.
    ///
    /// Nothing against a packed rhs: every width follows from its packing.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<MatmulOperand>) {
        if self.blocks.is_some() {
            return;
        }
        vectorization.require(VectorRequirement::Access {
            operand: MatmulOperand::Lhs,
            elements: self.leaf_extent(self.orders.innermost(MatmulOperand::Lhs)),
        });
        vectorization.require(VectorRequirement::Access {
            operand: MatmulOperand::Rhs,
            elements: self.leaf_extent(self.orders.innermost(MatmulOperand::Rhs)),
        });
    }

    /// Its units hold their share of its accumulators, contracted by its instruction: the work,
    /// since it walks nothing of the launch's.
    fn estimate(
        &self,
        item: &MatmulWorkItem,
        _: &(),
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: self.instruction.arithmetic(),
            registers: self.registers_per_unit(item, planes.width),
        });
    }
}

/// The instruction it contracts through, and the order it binds the rhs in.
impl core::fmt::Display for PlaneFragmentMatmulMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} rhs={}", self.instruction, self.orders.rhs)
    }
}

impl MatmulMicrokernel for PlaneFragmentMatmulMicrokernel {
    /// Its tiling is the levels inside one plane's tile, which a routine states the rest of the
    /// partitioning around: the steps of `K` it walks through one stage, and below them the
    /// instructions the plane holds, a grid of fragments, one matrix instruction each.
    fn statement(&self) -> MatmulStatement {
        MatmulStatement {
            outer_scale: OuterScale::of(self.tile_instruction()),
            ..MatmulStatement::new(
                self.tiling_levels(&[], &[], MatrixTileLeaf::Whole),
                self.orders,
            )
        }
    }

    /// A cmma fragment's store writes its cells as contiguous rows of columns, so an output laid
    /// any other way is written under the mask.
    fn output_write(&self, out: MatmulLayout) -> MatmulOutputWrite {
        match (self.instruction, out) {
            (PlaneFragmentInstruction::Cmma { .. }, MatmulLayout::Col | MatmulLayout::Strided) => {
                MatmulOutputWrite::Masked
            }
            _ => MatmulOutputWrite::Direct,
        }
    }
}

/// As [`PlaneFragmentMatmulMicrokernel::lane_run`].
fn lane_run(plane: &PlaneFragmentMatmulMicrokernel, hw: &Hardware) -> Option<usize> {
    let PlaneFragmentInstruction::Mma { shape, .. } = plane.instruction else {
        return None;
    };
    if plane.grid.fragment_depth != PlaneFragmentDepth::Stage {
        return None;
    }
    if hw.plane_size() != Ok(LaneMap::PLANE_UNITS as u32) {
        return None;
    }
    let map = LaneMap::try_from(&*hw.target).ok()?;
    let matches_shape = map.edges() == (shape.m as usize, shape.n as usize)
        && map.depths().contains(&(shape.k as usize));
    matches_shape.then(|| plane.grid.depth.get() * map.values_per_unit(shape.k as usize))
}

/// As [`PlaneFragmentMatmulMicrokernel::decoding_run`].
fn decoding_run(plane: &PlaneFragmentMatmulMicrokernel, hw: &Hardware) -> Option<usize> {
    if !plane.decodes_packed_rhs() {
        return None;
    }
    lane_run(plane, hw)
}

/// Whether a packed `item`'s operands are what the fragments contract: a 16-bit lhs, and a packed
/// rhs of `e2m1` codes under one level of `ue4m3` (with any outer whole-tensor scales stripped for
/// the sum) or `ue8m0` (with no outer levels) block scales, read along `K` alone, under scale
/// blocks along `K` a whole number of
/// [`PlaneFragmentMatmulMicrokernel::DECODED_BLOCK_VALUE_COUNT`] long.
fn serves_packed(item: &MatmulWorkItem, space: &MatmulBlocks) -> bool {
    let rhs = &space.operand(MatmulOperand::Rhs);
    let sixteen_bits = matches!(
        item.elements.lhs,
        ElemType::Float(FloatKind::F16 | FloatKind::BF16)
    );
    let e2m1_exact = space
        .packings
        .rhs
        .is_some_and(|packing| exact_fragment_scales(&packing.scheme));
    sixteen_bits
        && e2m1_exact
        && rhs.lined() == K
        && rhs.read(N) == 1
        && rhs.grouping(K, space.k).is_some_and(|block| {
            block.is_multiple_of(PlaneFragmentMatmulMicrokernel::DECODED_BLOCK_VALUE_COUNT)
        })
}

/// Packed-rhs candidates on the decoding instruction of `shape`, whose units each read `run`
/// values of `K` of one instruction.
fn decoding_planes(
    hw: &Hardware,
    item: &MatmulWorkItem,
    grid: PlaneFragmentGrid,
    space: MatmulBlocks,
    shape: MmaConfig,
    run: usize,
) -> impl Iterator<Item = PlaneFragmentMatmulMicrokernel> {
    let window = grid.depth.get() * shape.k as usize;
    // A unit's run of the window, its share of `k` of each of the window's instructions, is whole
    // reads of the rhs, and the window whole reads of its scales: each read as widely as the
    // device's word load and the run hold whole ([`MatmulBlocks::within`]). Tile-ordered NVFP4
    // row-by-row widens to 4 words (32 values = 2 scale blocks) at `depth = 8` (`run = 32`) on
    // 128-bit load hardware and stays at 2 words (16 values) at `depth = 4` (`run = 16`).
    let run_values = grid.depth.get() * run;
    let hw_word_cap = hw.register_values(ElemType::UInt(UIntKind::U32));
    let capped_run = space.packings.rhs.map_or(run_values, |packing| {
        run_values.min(hw_word_cap.saturating_mul(packing.scheme.num_quants()))
    });
    let planned = space
        .within(capped_run, window)
        .filter(|planned| run_values.is_multiple_of(planned.operand(MatmulOperand::Rhs).read(K)));
    let reads_whole = planned.is_some();
    let space = planned.unwrap_or(space);
    // A window states `K` as whole scale blocks, and each unit's run either spans whole scale
    // blocks or divides one scale block so no unit crosses a block boundary (`load_e2m1_run`).
    let blocks_whole = space
        .operand(MatmulOperand::Rhs)
        .grouping(K, space.k)
        .is_some_and(|block| {
            window.is_multiple_of(block)
                && (run_values.is_multiple_of(block) || block.is_multiple_of(run_values))
        });
    let instruction = PlaneFragmentInstruction::mma(shape);
    let [(_, rows_edge), (_, columns), _] = instruction.shape_along(grid.rows_along);
    // A plane holding every row whole holds the fewest fragments along `m` covering those rows
    // (up to `MAX_PACKED_ROW_COUNT`); one whose rows are tiled, a stage's, holds the grid's
    // fragments along `m`, each against the rhs fragment decoded once a step.
    let rows_fit = match item.rows {
        MatmulRows::Whole(rows) => {
            (1..=PlaneFragmentMatmulMicrokernel::MAX_PACKED_ROW_COUNT).contains(&rows)
                && grid.along_m.get() == rows.div_ceil(rows_edge)
        }
        MatmulRows::Tiled => true,
    };
    let windowed = rows_fit && grid.fragment_depth == PlaneFragmentDepth::Stage;
    let offered = windowed
        && serves_packed(item, &space)
        && reads_whole
        && blocks_whole
        && space.k.is_multiple_of(window)
        && PlaneFragmentMatmulMicrokernel::decodes(hw, item.elements.lhs, item.sum);
    (1..=grid.along_n.get())
        .rev()
        .filter(move |&along_n| offered && space.n.is_multiple_of(along_n * columns))
        .filter_map(move |along_n| {
            let plane = PlaneFragmentMatmulMicrokernel {
                instruction,
                cost: instruction.cost(&hw.target),
                orders: instruction.orders(item.layouts),
                grid: PlaneFragmentGrid {
                    along_n: NonZeroUsize::new(along_n)?,
                    ..grid
                },
                dimensions: item.dimensions,
                blocks: None,
                k_stated: PlaneFragmentKStatement::Caller,
                unit: PlaneUnit::Instruction,
            };
            Some(plane.with_blocks(Some(space)))
        })
}

/// Whether `scheme` is `e2m1` codes under one block-scale level of `ue4m3` (with any outer
/// whole-tensor scales stripped for the sum) or a single level of `ue8m0` scales (no outer
/// levels, as the sum does not strip outer scales over `ue8m0`): the only packed formats lane
/// runs decode.
fn exact_fragment_scales(scheme: &QuantScheme) -> bool {
    if scheme.value != QuantValue::E2M1 {
        return false;
    }
    match scheme.levels[0] {
        Some(BlockScale {
            dtype: ScaleDtype::UE4M3,
            ..
        }) => scheme
            .levels
            .iter()
            .skip(1)
            .flatten()
            .all(|level| level.size == BlockSize::TENSOR),
        Some(BlockScale {
            dtype: ScaleDtype::UE8M0,
            ..
        }) => scheme.levels.iter().skip(1).all(Option::is_none),
        _ => false,
    }
}

/// How `hw`'s planes decode a packed rhs for a 16-bit lhs summed in `f32`, `Unoffered` where
/// neither 16-bit lhs runs against one.
fn decoding(hw: &Hardware) -> PlaneFragmentDecoding {
    let f32 = ElemType::Float(FloatKind::F32);
    let offered = [FloatKind::F16, FloatKind::BF16]
        .into_iter()
        .any(|kind| PlaneFragmentMatmulMicrokernel::decodes(hw, ElemType::Float(kind), f32));
    match offered {
        true => PlaneFragmentMatmulMicrokernel::lane_decoding(hw),
        false => PlaneFragmentDecoding::Unoffered,
    }
}

/// Why `item` is one no plane fragment serves on any device, if it is.
fn admitted(item: &MatmulWorkItem) -> Result<(), Decline> {
    let Some(space) = &item.blocks else {
        return Ok(());
    };
    let served = match item.rows {
        MatmulRows::Whole(rows)
            if !(1..=PlaneFragmentMatmulMicrokernel::MAX_PACKED_ROW_COUNT).contains(&rows) =>
        {
            return Err(PlaneFragmentMatmulMicrokernel::ROWS_OUT_OF_RANGE);
        }
        MatmulRows::Whole(_) => serves_packed(item, space),
        MatmulRows::Tiled => item.both_stored_as_codes() || serves_packed(item, space),
    };
    match served {
        true => Ok(()),
        false => Err(PlaneFragmentMatmulMicrokernel::OPERANDS_UNSERVED),
    }
}

/// The dimensions a span of `span` values of `K` is stated over in `space`'s blocks: the blocks it
/// covers along `KB` beside the whole of each along `KI`, or, shorter than one block, one block
/// along `KB` and its part along `KI`: an `f16` step of 16 inside MXFP4's block of 32.
///
/// # Panics
///
/// On a space whose rhs no scale groups along `K`.
fn blocked_k_dimensions(space: &MatmulBlocks, span: usize) -> Vec<(Dimension, usize)> {
    let block = space
        .operand(MatmulOperand::Rhs)
        .grouping(K, space.k)
        .expect("a plane reading a packed rhs as stored reads it grouped along K");
    let (blocks, inside) = blocked(K);
    let span = Space::new(&[(K, span)]);
    match span.count_along(K, &Space::new(&[(K, block)])) {
        Some(count) => vec![(blocks, count), (inside, block)],
        None => vec![(blocks, 1), (inside, span.along(K))],
    }
}

/// Whether a `PlaneUnit::Matrix` leaf stays whole (for the tile layer to cut) or is explicitly
/// split into instruction-sized cells.
#[derive(Clone, Copy)]
enum MatrixTileLeaf {
    Whole,
    Cells,
}

/// The extent of `[m, n, k]` along `dim`; one along a dimension the product does not name.
fn along([m, n, k]: [usize; 3], dim: Option<MatmulDim>) -> usize {
    match dim {
        Some(MatmulDim::M) => m,
        Some(MatmulDim::N) => n,
        Some(MatmulDim::K) => k,
        None => 1,
    }
}

/// `lhs` and `rhs` in the order a plane's kernel opens its sum on them: the factor its
/// instruction's rows lie along first.
fn rows_first<T>(rows_along: PlaneFragmentRowsAlong, lhs: T, rhs: T) -> (T, T) {
    match rows_along {
        PlaneFragmentRowsAlong::M => (lhs, rhs),
        PlaneFragmentRowsAlong::N => (rhs, lhs),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{MatmulDestination, MatmulReading};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, ScaleDtype};
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order;
    use cubek_std::matmul_dimensions::M;
    use cubek_std::microkernel::OperandSource;

    /// An `f16` activation against an `e2m1` weight packed down `k`, under scale blocks `block`
    /// long along `k`.
    fn against_blocks_of(block: usize) -> (MatmulWorkItem, MatmulBlocks) {
        against(tile_order::nvfp4_scheme(), block)
    }

    /// An `f16` activation against a weight packed down `k` under `scheme`, eight values a word
    /// and four scales, under scale blocks `block` long along `k`.
    fn against(scheme: QuantScheme, block: usize) -> (MatmulWorkItem, MatmulBlocks) {
        let f16 = ElemType::Float(FloatKind::F16);
        let packings = MatmulOperands {
            lhs: None,
            rhs: Some(Packing {
                operand: Operand::packed(K, 8, K, block, 4),
                scheme,
            }),
            out: None,
        };
        let space = MatmulBlocks {
            packings,
            m: 16,
            n: 4096,
            k: 4096,
        };
        let item = MatmulWorkItem {
            elements: MatmulOperands {
                lhs: f16,
                rhs: ElemType::Float(FloatKind::E2M1),
                out: f16,
            },
            sum: ElemType::Float(FloatKind::F32),
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: Some(space),
            rows: MatmulRows::Whole(16),
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        (item, space)
    }

    /// The fragments decode a packed rhs under NVFP4's sixteen-value blocks and MXFP4's
    /// thirty-two, each a whole number of the sixteen a lane run looks one scale up for, and under
    /// no block shorter than that.
    #[test]
    fn the_fragments_decode_under_blocks_a_whole_number_of_sixteen_long() {
        let serves = |block| {
            let (item, space) = against_blocks_of(block);
            serves_packed(&item, &space)
        };
        assert!(serves(16));
        assert!(serves(32));
        assert!(!serves(8));
    }

    /// The fragments decode `e2m1` codes alone: an MXFP8 weight's `e4m3` values under the same
    /// thirty-two-value blocks as MXFP4's are a lane run's to refuse, so no plane is offered for
    /// them, rather than one whose kernel fails to expand.
    #[test]
    fn the_fragments_decode_e2m1_codes_alone() {
        let mxfp8 = QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(1));
        let (item, space) = against(mxfp8, 32);
        assert!(!serves_packed(&item, &space));
    }

    /// A plane over `instruction` at `settings`, its rows along `rows`.
    fn plane(
        instruction: PlaneFragmentInstruction,
        settings: PlaneFragmentMatmulMicrokernelSettings,
        rows: PlaneFragmentRowsAlong,
    ) -> PlaneFragmentMatmulMicrokernel {
        PlaneFragmentMatmulMicrokernel {
            instruction,
            cost: instruction.cost(&cubecl::ir::TargetProperties::default()),
            orders: MatmulOperands::all(BindingOrder::Stated),
            grid: PlaneFragmentGrid::from(settings.rows_along(rows)),
            dimensions: MatmulDimensions::MNK,
            blocks: None,
            k_stated: PlaneFragmentKStatement::Caller,
            unit: PlaneUnit::Instruction,
        }
    }

    /// The instruction's rows lie along `n` only for the manual-mma fragments as deep as a stage,
    /// which load both factors in lane runs and so fill either side of it; everywhere else a
    /// plane asked for them is not offered, rather than one whose kernel the tile DSL refuses or
    /// contracts by position. Along `m`, every plane lays its rows.
    #[test]
    fn rows_lie_along_n_only_for_fragments_a_stage_deep() {
        let f16 = ElemType::Float(FloatKind::F16);
        let mma = PlaneFragmentInstruction::mma(MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 16,
        });
        let stage_deep = PlaneFragmentMatmulMicrokernelSettings::windowed(2, 4);
        let instruction_deep = PlaneFragmentMatmulMicrokernelSettings::grid(2, 2, 1);
        let (m, n) = (PlaneFragmentRowsAlong::M, PlaneFragmentRowsAlong::N);

        assert!(plane(mma, stage_deep, n).lays_its_rows());
        assert!(!plane(mma, instruction_deep, n).lays_its_rows());
        for (instruction, settings) in [(mma, stage_deep), (mma, instruction_deep)] {
            assert!(plane(instruction, settings, m).lays_its_rows());
        }
    }

    /// A plane at its default settings contracts through the instruction the tile layer picks for
    /// a drained sum over the plane's tile ([`Instruction::for_accumulator`]), its fragments the
    /// cells the tile cuts the tile into, on every mocked device and float element, and refuses
    /// where the tile layer picks none at any shape the device offers: a plane holds a fragment.
    #[test]
    fn a_plane_takes_the_tiles_pick_or_refuses() {
        use cubecl::tile::FragmentSource;
        use cubecl::tile::space::ComputeScope;

        let f32 = ElemType::Float(FloatKind::F32);
        let devices = [
            ("strix_halo", devices::strix_halo()),
            ("wgpu_no_subgroups", devices::wgpu_no_subgroups()),
            ("rdna_range", devices::rdna_range()),
            ("cdna_wave64", devices::cdna_wave64()),
            ("m2_pro", devices::m2_pro()),
            ("h100", devices::h100()),
            ("rtx_pro_6000", devices::rtx_pro_6000()),
            ("cpu_12", devices::cpu_12()),
        ];
        for (name, hw) in devices {
            for kind in [FloatKind::F16, FloatKind::BF16, FloatKind::F32] {
                let input = ElemType::Float(kind);
                let item = MatmulWorkItem {
                    elements: MatmulOperands {
                        lhs: input,
                        rhs: input,
                        out: input,
                    },
                    sum: f32,
                    layouts: MatmulOperands::all(MatmulLayout::Row),
                    blocks: None,
                    rows: MatmulRows::Tiled,
                    destination: MatmulDestination::Buffer,
                    dimensions: MatmulDimensions::MNK,
                    reading: MatmulReading::AsStored,
                    sources: MatmulOperands::all(OperandSource::Direct),
                };
                let plane = PlaneFragmentMatmulMicrokernel::best(
                    &hw,
                    &item,
                    &PlaneFragmentMatmulMicrokernelSettings::DEFAULT,
                );
                let Ok(plane) = plane else {
                    let values = FragmentSource::Values(input);
                    let matmul = &hw.properties.features.matmul;
                    let any = matmul.cmma.iter().chain(&matmul.mma).any(|shape| {
                        Instruction::for_accumulator(
                            &hw.properties,
                            &hw.target,
                            ComputeScope::Plane,
                            values,
                            values,
                            f32,
                            [shape.m, shape.n, shape.k].map(|extent| extent as usize),
                        )
                        .is_some()
                    });
                    assert!(!any, "{name}, {kind:?}: refused, though the tile picks one");
                    continue;
                };
                let [(_, m), (_, n), (_, k)] = plane.instruction.shape();
                let picked = Instruction::for_accumulator(
                    &hw.properties,
                    &hw.target,
                    ComputeScope::Plane,
                    FragmentSource::Values(input),
                    FragmentSource::Values(input),
                    f32,
                    [plane.tile_extent(M), plane.tile_extent(N), k],
                );
                assert_eq!(
                    picked.map(|call| (call.instruction, call.cell())),
                    Some((plane.tile_instruction(), [m, n])),
                    "{name}, {kind:?}"
                );
            }
        }
    }

    /// A setting is one tile shape on a device, which the tile cuts: on an H100 offering `f16`
    /// three cmma forms and the manual `16 × 8 × 16`, the default's four by four units of
    /// `16 × 16 × 16` hold `64 × 64` of the output and walk `16` of `K` a stage, in the one
    /// instruction the tile picks for that tile, cut into its calls. The instruction is the tile's
    /// decision, never a candidate of its own.
    #[test]
    fn the_tile_cuts_the_tile_the_setting_names() {
        let (f16, f32) = (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        );
        let shape = |m, n, k| MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: f32,
            m,
            n,
            k,
        };
        let hw = devices::offering_mma(
            devices::offering_cmma(
                devices::bare_h100(),
                [shape(16, 16, 16), shape(32, 8, 16), shape(8, 32, 16)],
            ),
            [shape(16, 8, 16)],
        );
        let item = MatmulWorkItem {
            elements: MatmulOperands {
                lhs: f16,
                rhs: f16,
                out: f16,
            },
            sum: f32,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        assert_eq!(
            PlaneFragmentMatmulMicrokernel::matrix_unit(&hw, f16, f16, f32),
            Some([16, 16, 16])
        );
        let tiles = |settings: &PlaneFragmentMatmulMicrokernelSettings| -> Vec<_> {
            PlaneFragmentMatmulMicrokernel::candidates(&hw, &item, settings)
                .map(|plane| {
                    let [(_, m), (_, n), (_, k)] = plane.instruction.shape();
                    (
                        (m, n, k),
                        [M, N, K].map(|dimension| plane.tile_extent(dimension)),
                    )
                })
                .collect()
        };
        assert_eq!(
            tiles(&PlaneFragmentMatmulMicrokernelSettings::DEFAULT),
            [((16, 16, 16), [64, 64, 16])]
        );
        assert_eq!(
            tiles(&PlaneFragmentMatmulMicrokernelSettings::grid(1, 2, 2)),
            [((16, 16, 16), [16, 32, 32])]
        );
    }

    /// `rtx_pro_6000` offering the decoding instruction, `16 × 8 × 16` over `f16` summed in `f32`,
    /// and the block-scaled one over NVFP4.
    fn decoding_and_block_scaled() -> Hardware {
        let f16 = ElemType::Float(FloatKind::F16);
        let decoding = MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 16,
        };
        devices::offering_nvfp4(devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [decoding],
        ))
    }

    /// Both inputs of [`against_blocks_of`] NVFP4, each read as the `e2m1` codes it stores, its
    /// rows tiled by a stage.
    fn both_codes() -> MatmulWorkItem {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let (float, space) = against_blocks_of(cubek_std::NVFP4_BLOCK);
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: e2m1,
                rhs: e2m1,
                out: float.elements.out,
            },
            layouts: MatmulOperands {
                rhs: MatmulLayout::Col,
                ..MatmulOperands::all(MatmulLayout::Row)
            },
            blocks: Some(MatmulBlocks {
                packings: MatmulOperands {
                    lhs: space.packings.rhs,
                    ..space.packings
                },
                ..space
            }),
            rows: MatmulRows::Tiled,
            ..float
        }
    }

    /// NVIDIA's planes and RDNA4's decode each code of a packed rhs once, RDNA3's each code
    /// repeated, as its lanes hold each cell of `B` in both halves of a plane; a device offering
    /// no decoding instruction runs no plane against one.
    #[test]
    fn decoding_on_names_how_each_device_decodes_a_packed_rhs() {
        let decoding = PlaneFragmentMatmulMicrokernel::decoding_on;
        assert_eq!(
            decoding(&decoding_and_block_scaled()),
            PlaneFragmentDecoding::EachCodeOnce
        );
        assert_eq!(
            decoding(&devices::rdna4()),
            PlaneFragmentDecoding::EachCodeOnce
        );
        assert_eq!(
            decoding(&devices::rdna3()),
            PlaneFragmentDecoding::EachCodeRepeated
        );
        assert_eq!(
            decoding(&devices::bare_strix_halo()),
            PlaneFragmentDecoding::Unoffered
        );
    }

    /// A plane decodes a packed rhs as its fragments load where it reads one through the decoding
    /// instruction; over a float item, and over both inputs read as stored by the block-scaled
    /// instruction, it decodes none.
    #[test]
    fn a_plane_decodes_a_packed_rhs_on_the_decoding_instruction_alone() {
        let hw = decoding_and_block_scaled();
        let first = |item: &MatmulWorkItem, settings| {
            PlaneFragmentMatmulMicrokernel::candidates(&hw, item, &settings)
                .next()
                .expect("a plane is offered")
        };
        let (packed, _) = against_blocks_of(16);
        let windowed = PlaneFragmentMatmulMicrokernelSettings::windowed(4, 2);
        assert!(first(&packed, windowed).decodes_packed_rhs());
        let float = MatmulWorkItem {
            elements: MatmulOperands::all(packed.elements.lhs),
            blocks: None,
            rows: MatmulRows::Tiled,
            ..packed
        };
        let settings = PlaneFragmentMatmulMicrokernelSettings::DEFAULT;
        assert!(!first(&float, settings).decodes_packed_rhs());
        let codes = first(&both_codes(), settings);
        assert!(codes.instruction.block_scaled());
        assert!(!codes.decodes_packed_rhs());
    }

    /// A plane over a packed rhs holds none of the product's rows: the planes offered are the same
    /// for every product whose rows they cover, a decoding plane holding eight rows whole against
    /// five to eight, and a block-scaled plane whose rows a stage tiles against 33 and 34.
    #[test]
    fn a_plane_over_a_packed_rhs_holds_none_of_the_products_rows() {
        let hw = decoding_and_block_scaled();
        let planes = |item: MatmulWorkItem, m, settings| {
            let blocks = item.blocks.map(|space| MatmulBlocks { m, ..space });
            let item = MatmulWorkItem { blocks, ..item };
            PlaneFragmentMatmulMicrokernel::candidates(&hw, &item, &settings).collect::<Vec<_>>()
        };
        let (packed, _) = against_blocks_of(16);
        let whole = MatmulWorkItem {
            rows: MatmulRows::Whole(8),
            ..packed
        };
        let windowed = PlaneFragmentMatmulMicrokernelSettings::windowed(4, 2);
        let held = planes(whole, 8, windowed);
        assert!(!held.is_empty());
        for m in 5..8 {
            assert_eq!(planes(whole, m, windowed), held, "{m} rows");
        }
        let settings = PlaneFragmentMatmulMicrokernelSettings::DEFAULT;
        let tiled = planes(both_codes(), 33, settings);
        assert!(!tiled.is_empty());
        assert_eq!(planes(both_codes(), 34, settings), tiled);
    }

    /// Both inputs read as the codes they store are served by the block-scaled instruction, and
    /// admitted, where a stage tiles the rows; held whole, no plane serves them and `admits`
    /// refuses them, as no instruction contracts their lhs there.
    #[test]
    fn both_inputs_stored_as_codes_are_served_with_rows_tiled_alone() {
        let hw = decoding_and_block_scaled();
        let settings = PlaneFragmentMatmulMicrokernelSettings::DEFAULT;
        let answer = |rows| {
            let item = MatmulWorkItem {
                rows,
                ..both_codes()
            };
            assert!(item.both_stored_as_codes());
            let served = PlaneFragmentMatmulMicrokernel::candidates(&hw, &item, &settings)
                .next()
                .is_some();
            (served, PlaneFragmentMatmulMicrokernel::admits(&item))
        };
        assert_eq!(answer(MatmulRows::Tiled), (true, Ok(())));
        assert_eq!(
            answer(MatmulRows::Whole(16)),
            (
                false,
                Err(PlaneFragmentMatmulMicrokernel::OPERANDS_UNSERVED)
            )
        );
    }

    /// `admits` refuses a packed item holding no rows whole, or more than
    /// `MAX_PACKED_ROW_COUNT`, and one whose rhs no lane run decodes; it lets any float item
    /// through.
    #[test]
    fn admits_refuses_rows_past_a_fragment_and_operands_no_fragment_contracts() {
        let (packed, _) = against_blocks_of(16);
        let admits = |rows, item: &MatmulWorkItem| {
            PlaneFragmentMatmulMicrokernel::admits(&MatmulWorkItem { rows, ..*item })
        };
        let out_of_range = Err(PlaneFragmentMatmulMicrokernel::ROWS_OUT_OF_RANGE);
        assert_eq!(admits(MatmulRows::Whole(0), &packed), out_of_range);
        assert_eq!(admits(MatmulRows::Whole(16), &packed), Ok(()));
        assert_eq!(admits(MatmulRows::Whole(17), &packed), Ok(()));
        assert_eq!(admits(MatmulRows::Whole(32), &packed), Ok(()));
        assert_eq!(admits(MatmulRows::Whole(33), &packed), out_of_range);
        let mxfp8 = QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(1));
        let (e4m3, _) = against(mxfp8, 32);
        assert_eq!(
            admits(MatmulRows::Whole(16), &e4m3),
            Err(PlaneFragmentMatmulMicrokernel::OPERANDS_UNSERVED)
        );
        let float = MatmulWorkItem {
            blocks: None,
            ..packed
        };
        assert_eq!(admits(MatmulRows::Whole(64), &float), Ok(()));
    }

    /// Every packed item a plane's candidates serve is one `admits` lets through: rows a stage
    /// tiles at a grid several fragments along `m`, and rows held whole up to
    /// `MAX_PACKED_ROW_COUNT` across the matching count of fragments along `m` for both
    /// `RowsAlong::M` and `RowsAlong::N`; rows past `MAX_PACKED_ROW_COUNT` are refused by both.
    #[test]
    fn admits_every_item_candidates_serve() {
        let f16 = ElemType::Float(FloatKind::F16);
        let hw = devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        assert_eq!(
            PlaneFragmentMatmulMicrokernel::decoding_on(&hw),
            PlaneFragmentDecoding::EachCodeOnce
        );
        let (item, _) = against_blocks_of(16);
        let windowed = PlaneFragmentMatmulMicrokernelSettings::windowed(4, 2);
        let m_two = PlaneFragmentMatmulMicrokernelSettings::windowed_grid(2, 4, 2);
        let n_one = PlaneFragmentMatmulMicrokernelSettings::windowed_grid(1, 2, 2)
            .rows_along(PlaneFragmentRowsAlong::N);
        let n_two = PlaneFragmentMatmulMicrokernelSettings::windowed_grid(2, 2, 2)
            .rows_along(PlaneFragmentRowsAlong::N);
        let n_three = PlaneFragmentMatmulMicrokernelSettings::windowed_grid(3, 2, 2)
            .rows_along(PlaneFragmentRowsAlong::N);
        let n_four = PlaneFragmentMatmulMicrokernelSettings::windowed_grid(4, 2, 2)
            .rows_along(PlaneFragmentRowsAlong::N);
        let served = |rows, settings| {
            let item = MatmulWorkItem { rows, ..item };
            let served = PlaneFragmentMatmulMicrokernel::candidates(&hw, &item, &settings)
                .next()
                .is_some();
            let admitted = PlaneFragmentMatmulMicrokernel::admits(&item).is_ok();
            assert!(!served || admitted, "{rows:?} at {settings}");
            served
        };
        assert!(served(MatmulRows::Tiled, m_two));
        // RowsAlong::M (rows_edge = 16): 1..=16 -> along_m = 1, 17..=32 -> along_m = 2.
        assert!(served(MatmulRows::Whole(16), windowed));
        assert!(!served(MatmulRows::Whole(17), windowed));
        assert!(!served(MatmulRows::Whole(16), m_two));
        assert!(served(MatmulRows::Whole(17), m_two));
        assert!(served(MatmulRows::Whole(32), m_two));
        assert!(!served(MatmulRows::Whole(33), m_two));
        // RowsAlong::N (rows_edge = 8): 1..=8 -> 1, 9..=16 -> 2, 17..=24 -> 3, 25..=32 -> 4.
        assert!(served(MatmulRows::Whole(8), n_one));
        assert!(!served(MatmulRows::Whole(9), n_one));
        assert!(!served(MatmulRows::Whole(8), n_two));
        assert!(served(MatmulRows::Whole(16), n_two));
        assert!(!served(MatmulRows::Whole(17), n_two));
        assert!(served(MatmulRows::Whole(17), n_three));
        assert!(!served(MatmulRows::Whole(25), n_three));
        assert!(served(MatmulRows::Whole(25), n_four));
        assert!(served(MatmulRows::Whole(32), n_four));
        assert!(!served(MatmulRows::Whole(33), n_four));
    }

    /// Multi-row packed decoding planes compute consistent tile edges, blocks, step levels, and
    /// register estimates across `along_m ∈ {1, 2, 3, 4}` for both `RowsAlong::M` and
    /// `RowsAlong::N`.
    #[test]
    fn multi_row_decoding_planes_size_edges_blocks_levels_and_registers() {
        let hw = decoding_and_block_scaled();
        let (base_item, _) = against_blocks_of(16);
        let cases = [
            (PlaneFragmentRowsAlong::M, 1, 16, 16, 8),
            (PlaneFragmentRowsAlong::M, 2, 32, 32, 8),
            (PlaneFragmentRowsAlong::N, 1, 8, 8, 16),
            (PlaneFragmentRowsAlong::N, 2, 16, 16, 16),
            (PlaneFragmentRowsAlong::N, 3, 24, 24, 16),
            (PlaneFragmentRowsAlong::N, 4, 32, 32, 16),
        ];
        for (rows_along, along_m, rows, expected_m, expected_n) in cases {
            let item = MatmulWorkItem {
                rows: MatmulRows::Whole(rows),
                ..base_item
            };
            let settings = PlaneFragmentMatmulMicrokernelSettings::windowed_grid(along_m, 1, 4)
                .rows_along(rows_along);
            let plane = PlaneFragmentMatmulMicrokernel::candidates(&hw, &item, &settings)
                .next()
                .unwrap_or_else(|| panic!("{rows_along:?} along_m={along_m} rows={rows}"));
            assert_eq!(plane.tile_edges(), [expected_m, expected_n]);
            assert_eq!(plane.blocks().expect("packed").m, expected_m);
            assert!(
                !plane
                    .step_levels()
                    .expect("packed step levels")
                    .build()
                    .is_empty()
            );
            assert!(plane.registers_per_unit(&item, 32) > 0);
        }
    }

    /// Widening a plane changes its grid's counts alone.
    #[test]
    fn widened_keeps_every_value_but_the_grid() {
        let f16 = ElemType::Float(FloatKind::F16);
        let cmma = PlaneFragmentInstruction::Cmma {
            shape: MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 16,
            },
        };
        let plane = plane(
            cmma,
            PlaneFragmentMatmulMicrokernelSettings::DEFAULT,
            PlaneFragmentRowsAlong::M,
        );
        let [along_m, along_n, depth] = [2, 3, 4].map(|count| NonZeroUsize::new(count).unwrap());
        assert_eq!(
            plane.widened(along_m, along_n, depth),
            PlaneFragmentMatmulMicrokernel {
                grid: PlaneFragmentGrid {
                    along_m,
                    along_n,
                    depth,
                    ..plane.grid
                },
                ..plane
            }
        );
    }

    /// A product beside a plane contracts through the plane's instruction at what it costs on the
    /// device, in the product's own orders and dimensions, stating its fragments over no packed
    /// input.
    #[test]
    fn beside_takes_the_score_instruction_over_the_product() {
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let hw = devices::offering_cmma(
            devices::without_matrix_instructions(devices::strix_halo()),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: f32,
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let (item, _) = against_blocks_of(16);
        let score = PlaneFragmentMatmulMicrokernel::candidates(
            &hw,
            &MatmulWorkItem {
                elements: MatmulOperands::all(f16),
                blocks: None,
                rows: MatmulRows::Tiled,
                ..item
            },
            &PlaneFragmentMatmulMicrokernelSettings::DEFAULT,
        )
        .next()
        .expect("the device offers the score's instruction");
        let product = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            layouts: MatmulOperands::all(MatmulLayout::Col),
            dimensions: MatmulDimensions { m: M, n: K, k: N },
            blocks: None,
            rows: MatmulRows::Tiled,
            ..item
        };
        let [along_m, along_n, depth] = [1, 2, 3].map(|count| NonZeroUsize::new(count).unwrap());
        let beside = score.beside(&hw, &product, along_m, along_n, depth);
        assert_eq!(beside.instruction, score.instruction);
        assert_eq!(beside.cost, score.instruction.cost(&hw.target));
        assert_eq!(beside.orders, score.instruction.orders(product.layouts));
        assert_eq!(beside.dimensions, product.dimensions);
        assert_eq!(beside.blocks, None);
        assert_eq!(beside.unit, PlaneUnit::Instruction);
        assert_eq!(
            [beside.grid.along_m, beside.grid.along_n, beside.grid.depth],
            [along_m, along_n, depth]
        );
    }

    /// A cmma fragment writes its cells as rows of columns: an output laid any other way is
    /// written under the mask, while the crate's own transport writes any output directly.
    #[test]
    fn cmma_output_write_is_masked_off_row_major() {
        let f16 = ElemType::Float(FloatKind::F16);
        let shape = MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 16,
            k: 16,
        };
        let settings = PlaneFragmentMatmulMicrokernelSettings::DEFAULT;
        let cmma = plane(
            PlaneFragmentInstruction::Cmma { shape },
            settings,
            PlaneFragmentRowsAlong::M,
        );
        let mma = plane(
            PlaneFragmentInstruction::mma(shape),
            settings,
            PlaneFragmentRowsAlong::M,
        );
        assert_eq!(
            cmma.output_write(MatmulLayout::Row),
            MatmulOutputWrite::Direct
        );
        assert_eq!(
            cmma.output_write(MatmulLayout::Col),
            MatmulOutputWrite::Masked
        );
        assert_eq!(
            cmma.output_write(MatmulLayout::Strided),
            MatmulOutputWrite::Masked
        );
        assert_eq!(
            mma.output_write(MatmulLayout::Col),
            MatmulOutputWrite::Direct
        );
    }

    /// A plane reads each float operand in runs along the dimension it is bound innermost along:
    /// a col lhs's down `M`, not `K`.
    #[test]
    fn vectorize_reads_the_lhs_along_its_innermost_dimension() {
        let f16 = ElemType::Float(FloatKind::F16);
        let cmma = PlaneFragmentInstruction::Cmma {
            shape: MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 8,
            },
        };
        let plane = PlaneFragmentMatmulMicrokernel {
            orders: MatmulOperands {
                lhs: BindingOrder::InBufferOrder,
                ..MatmulOperands::all(BindingOrder::Stated)
            },
            ..plane(
                cmma,
                PlaneFragmentMatmulMicrokernelSettings::DEFAULT,
                PlaneFragmentRowsAlong::M,
            )
        };
        assert_ne!(
            plane.leaf_extent(MatmulDim::M),
            plane.leaf_extent(MatmulDim::K)
        );
        let mut stated = Vectorization::new();
        plane.vectorize(&(), &mut stated);
        let mut expected = Vectorization::new();
        expected.require(VectorRequirement::Access {
            operand: MatmulOperand::Lhs,
            elements: plane.leaf_extent(MatmulDim::M),
        });
        expected.require(VectorRequirement::Access {
            operand: MatmulOperand::Rhs,
            elements: plane.leaf_extent(MatmulDim::N),
        });
        assert_eq!(stated, expected);
    }

    #[test]
    fn tiling_in_cells_splits_multi_cell_matrix_tile() {
        let f16 = ElemType::Float(FloatKind::F16);
        let cmma = PlaneFragmentInstruction::Cmma {
            shape: MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 16,
            },
        };
        let mut mk = plane(
            cmma,
            PlaneFragmentMatmulMicrokernelSettings::grid(2, 3, 1),
            PlaneFragmentRowsAlong::M,
        );
        mk.unit = PlaneUnit::Matrix {
            unit: [16, 16, 16],
            calls: [1, 1, 1],
        };
        let expected = Levels::leaf(&[(M, 16), (N, 16), (K, 16)])
            .walk(&[(M, 2), (N, 3)])
            .walk(&[(K, 1)]);
        assert_eq!(
            format!("{:?}", mk.tiling_in_cells(&[])),
            format!("{expected:?}")
        );
    }

    #[test]
    fn tiling_in_cells_keeps_single_cell_and_non_matrix_tilings_unchanged() {
        let f16 = ElemType::Float(FloatKind::F16);
        let cmma = PlaneFragmentInstruction::Cmma {
            shape: MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 16,
            },
        };
        let instruction = plane(
            cmma,
            PlaneFragmentMatmulMicrokernelSettings::grid(2, 2, 1),
            PlaneFragmentRowsAlong::M,
        );
        assert_eq!(
            format!("{:?}", instruction.tiling_in_cells(&[])),
            format!("{:?}", instruction.tiling_holding(&[]))
        );

        let mut single_cell = plane(
            cmma,
            PlaneFragmentMatmulMicrokernelSettings::grid(1, 1, 1),
            PlaneFragmentRowsAlong::M,
        );
        single_cell.unit = PlaneUnit::Matrix {
            unit: [16, 16, 16],
            calls: [1, 1, 1],
        };
        assert_eq!(
            format!("{:?}", single_cell.tiling_in_cells(&[])),
            format!("{:?}", single_cell.tiling_holding(&[]))
        );
    }

    /// With rows laid along `n`, a `16 × 8 × 16` decoding fragment holds up to eight rows and
    /// covers sixteen columns per fragment, declining nine through sixteen rows.
    #[test]
    fn rows_along_n_admits_up_to_eight_rows_and_covers_sixteen_columns_per_fragment() {
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let hw = devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: f32,
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        for along_n in [1, 2] {
            let settings = PlaneFragmentMatmulMicrokernelSettings::windowed(along_n, 8)
                .rows_along(PlaneFragmentRowsAlong::N);
            for rows in 1..=8 {
                let (mut item, _) = against_blocks_of(16);
                item.rows = MatmulRows::Whole(rows);
                let plane = PlaneFragmentMatmulMicrokernel::candidates(&hw, &item, &settings)
                    .next()
                    .unwrap_or_else(|| panic!("m={rows}, along_n={along_n} should prepare"));
                assert_eq!(plane.tile_extent(M), 8);
                assert_eq!(plane.tile_extent(N), 16 * along_n);
            }
            for rows in 9..=16 {
                let (mut item, _) = against_blocks_of(16);
                item.rows = MatmulRows::Whole(rows);
                assert_eq!(
                    PlaneFragmentMatmulMicrokernel::candidates(&hw, &item, &settings).count(),
                    0,
                    "m={rows}, along_n={along_n} should decline"
                );
            }
        }
    }

    /// Lane-run decoding accepts `e2m1` codes only under `ue4m3` or `ue8m0` inner block scales
    /// (exact in 16 bits); wider block-scale dtypes are declined by `admits`.
    #[test]
    fn the_fragments_decode_under_ue4m3_and_ue8m0_scales_alone() {
        let with_scale = |dtype: ScaleDtype| {
            QuantScheme::default()
                .with_value(QuantValue::E2M1)
                .with_levels([BlockScale::per_block([16, 1], dtype)])
                .with_store(QuantStore::PackedU32(1))
        };
        for exact in [ScaleDtype::UE4M3, ScaleDtype::UE8M0] {
            let (item, _) = against(with_scale(exact), 16);
            assert!(
                PlaneFragmentMatmulMicrokernel::admits(&item).is_ok(),
                "{exact:?} should be admitted"
            );
        }
        for unsupported in [ScaleDtype::F16, ScaleDtype::BF16, ScaleDtype::F32] {
            let (item, _) = against(with_scale(unsupported), 16);
            assert_eq!(
                PlaneFragmentMatmulMicrokernel::admits(&item),
                Err(PlaneFragmentMatmulMicrokernel::OPERANDS_UNSERVED),
                "{unsupported:?} should decline"
            );
        }
    }

    /// Outer whole-tensor scale levels are admitted for `ue4m3` (where the sum strips them) and
    /// declined for `ue8m0` (where the sum does not strip outer levels); multiple block-scale
    /// levels are always declined.
    #[test]
    fn the_fragments_admit_outer_tensor_scales_for_ue4m3_alone() {
        let ue4m3_with_tensor = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([
                BlockScale::per_block([16, 1], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ])
            .with_store(QuantStore::PackedU32(1));
        let (item, _) = against(ue4m3_with_tensor, 16);
        assert!(PlaneFragmentMatmulMicrokernel::admits(&item).is_ok());

        let ue8m0_with_tensor = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([
                BlockScale::per_block([32, 1], ScaleDtype::UE8M0),
                BlockScale::per_tensor(ScaleDtype::F32),
            ])
            .with_store(QuantStore::PackedU32(1));
        let (item, _) = against(ue8m0_with_tensor, 32);
        assert_eq!(
            PlaneFragmentMatmulMicrokernel::admits(&item),
            Err(PlaneFragmentMatmulMicrokernel::OPERANDS_UNSERVED)
        );

        let two_block_levels = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([
                BlockScale::per_block([16, 1], ScaleDtype::UE4M3),
                BlockScale::per_block([64, 1], ScaleDtype::UE4M3),
            ])
            .with_store(QuantStore::PackedU32(1));
        let (item, _) = against(two_block_levels, 16);
        assert_eq!(
            PlaneFragmentMatmulMicrokernel::admits(&item),
            Err(PlaneFragmentMatmulMicrokernel::OPERANDS_UNSERVED)
        );

        let three_levels = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([
                BlockScale::per_block([16, 1], ScaleDtype::UE4M3),
                BlockScale::per_block([64, 1], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ])
            .with_store(QuantStore::PackedU32(1));
        let (item, _) = against(three_levels, 16);
        assert_eq!(
            PlaneFragmentMatmulMicrokernel::admits(&item),
            Err(PlaneFragmentMatmulMicrokernel::OPERANDS_UNSERVED)
        );
    }

    /// A stage-deep decoding fragment whose per-unit run of `K` splits a scale block (such as
    /// `depth = 6` -> `run = 24` over NVFP4's 16-value blocks) is declined before expansion.
    #[test]
    fn the_fragments_decline_a_depth_whose_unit_run_splits_a_scale_block() {
        let hw = devices::rtx_pro_6000();
        let (mut item, mut space) = against_blocks_of(16);
        space.k = 960;
        item.blocks = Some(space);
        let splitting = PlaneFragmentMatmulMicrokernelSettings::windowed(1, 6);
        assert_eq!(
            PlaneFragmentMatmulMicrokernel::candidates(&hw, &item, &splitting).count(),
            0,
            "depth=6 (run=24) splits a 16-value block and must decline"
        );
        for valid_depth in [4, 8] {
            let mut valid_space = space;
            valid_space.k = 1024;
            let valid_item = MatmulWorkItem {
                blocks: Some(valid_space),
                ..item
            };
            let settings = PlaneFragmentMatmulMicrokernelSettings::windowed(1, valid_depth);
            assert!(
                PlaneFragmentMatmulMicrokernel::candidates(&hw, &valid_item, &settings)
                    .next()
                    .is_some(),
                "depth={valid_depth} holds whole 16-value blocks per unit run"
            );
        }
    }

    /// A stage-deep decoding fragment whose per-unit run is shorter than one scale block must
    /// divide that block so no unit straddles a block boundary: MXFP4 (`block = 32`) declines
    /// `depth = 6` (`run = 24`) and admits `depth = 4` (`run = 16`) and `depth = 8` (`run = 32`).
    #[test]
    fn the_fragments_decline_a_short_unit_run_that_does_not_divide_the_scale_block() {
        let hw = devices::rtx_pro_6000();
        let mxfp4 = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(1));
        let (mut item, mut space) = against(mxfp4, 32);
        space.k = 960;
        item.blocks = Some(space);
        let straddling = PlaneFragmentMatmulMicrokernelSettings::windowed(1, 6);
        assert_eq!(
            PlaneFragmentMatmulMicrokernel::candidates(&hw, &item, &straddling).count(),
            0,
            "depth=6 (run=24) straddles MXFP4's 32-value scale blocks and must decline"
        );
        for valid_depth in [4, 8] {
            let mut valid_space = space;
            valid_space.k = 1024;
            let valid_item = MatmulWorkItem {
                blocks: Some(valid_space),
                ..item
            };
            let settings = PlaneFragmentMatmulMicrokernelSettings::windowed(1, valid_depth);
            assert!(
                PlaneFragmentMatmulMicrokernel::candidates(&hw, &valid_item, &settings)
                    .next()
                    .is_some(),
                "depth={valid_depth} aligns with MXFP4's 32-value scale blocks"
            );
        }
    }

    /// `lane_run` returns a unit's `K` run only for stage-deep manual MMA fragments whose shape
    /// and plane width match the target's `LaneMap`.
    #[test]
    fn lane_run_requires_stage_deep_mma_matching_target_lane_map() {
        let hw = devices::rtx_pro_6000();
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let m16n8k16 = MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: f32,
            m: 16,
            n: 8,
            k: 16,
        };
        let stage_deep = PlaneFragmentMatmulMicrokernelSettings::windowed(1, 3);
        let instruction_deep = PlaneFragmentMatmulMicrokernelSettings::grid(1, 1, 3);
        let mma_stage = plane(
            PlaneFragmentInstruction::mma(m16n8k16),
            stage_deep,
            PlaneFragmentRowsAlong::M,
        );
        assert_eq!(mma_stage.lane_run(&hw), Some(12));

        let mma_instruction = plane(
            PlaneFragmentInstruction::mma(m16n8k16),
            instruction_deep,
            PlaneFragmentRowsAlong::M,
        );
        assert_eq!(mma_instruction.lane_run(&hw), None);

        let cmma_stage = plane(
            PlaneFragmentInstruction::Cmma { shape: m16n8k16 },
            stage_deep,
            PlaneFragmentRowsAlong::M,
        );
        assert_eq!(cmma_stage.lane_run(&hw), None);

        let wider_k = plane(
            PlaneFragmentInstruction::mma(MmaConfig { k: 32, ..m16n8k16 }),
            stage_deep,
            PlaneFragmentRowsAlong::M,
        );
        assert_eq!(wider_k.lane_run(&hw), None);

        let mut wide_plane = hw.clone();
        let topology = devices::topology(&mut wide_plane);
        topology.plane_size_min = 64;
        topology.plane_size_max = 64;
        assert_eq!(mma_stage.lane_run(&wide_plane), None);

        assert_eq!(mma_stage.lane_run(&devices::cdna_wave64()), None);
    }
}
