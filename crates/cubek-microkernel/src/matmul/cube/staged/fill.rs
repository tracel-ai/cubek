use crate::matmul::cube::{CubeStagedMatmulMicrokernel, MatmulCubeSpace};
use crate::matmul::plane::{PlaneFragmentKStatement, PlaneFragmentMatmulMicrokernel};
use crate::matmul::{
    MatmulBlocks, MatmulBuffers, MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulStage,
    MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::tile::launch::{
    CopyEngine, Decline, MemoryKind, MoveDestination, MoveFill, MoveSource, VectorRequirement,
};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Scratch, Space, StageStorage};
use cubek_std::launch::tma::swizzle_span_bytes;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::tile_order::TileOrder;
use cubek_std::matmul_dimensions::{K, KB, KI, M, N, S};
use cubek_std::{Hardware, TMA_ALIGNMENT_BYTES};

/// How the cube microkernel's stages are filled: the engine the tile's Lowering moves an operand
/// copied as stored with, and how many of the cube's planes do nothing but fill them. Never a
/// setting: the engine follows from the device and the operands
/// ([`Hardware::stage_engine`]), the TMA engine where the routine binds the operands as tensor
/// maps, and filling planes are a routine's structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedFill {
    /// The engine that moves an operand whose fill copies it as stored. An operand the fill
    /// converts or decodes is moved by the units, whatever this says ([`engine_of`](Self::engine_of)).
    pub engine: CopyEngine,
    /// Planes of the cube set aside to fill its stages, beside the ones that contract, the two
    /// meeting only on each slot's barriers.
    pub filling_planes: usize,
}

/// Why the TMA engine cannot fill a cube microkernel's stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeStagedTmaDecline {
    /// A descriptor addresses one matrix, and the problem holds several.
    Batched,
    /// The rhs is contiguous along neither of its dimensions, and a descriptor's innermost stride
    /// is one element.
    StridedWeight,
    /// An operand is stored in tiles a descriptor cannot land a stage of row by row: a stage not
    /// whole tiles along its rows, or whose depth does not divide a tile's, stage rows that are not
    /// whole 16-byte lines, or tiles the buffers do not state ([`MatmulBuffers::stored_tiles`]).
    StoredInTiles(MatmulOperand),
    /// An operand's rows are not whole 16-byte lines contiguous along their own dimension, which a
    /// descriptor's strides must be: a transposed lhs, among others.
    Misaligned(MatmulOperand),
    /// An operand's view starts partway into its buffer at an address a descriptor cannot
    /// encode, which it would refuse at launch rather than here.
    UnalignedStart(MatmulOperand),
    /// One box cannot land the operand's stage as its instruction reads it (the tile DSL's
    /// `StageStorage::tma_swizzle`): its rows longer than the 128 bytes a descriptor swizzles,
    /// among others.
    Unlanded(MatmulOperand),
    /// A stage's edge is past what one descriptor's box holds.
    BoxPastDescriptor,
    /// A block-split product's stage holds a packed operand decoded, which the fill writes value
    /// by value: the engine lands the words only as they are stored.
    Decoded,
    /// A block-split product's stage is deeper than one of an input's stored tiles, whose rows
    /// are shorter than the swizzle the stage's rows take: the engine pads each tile's row to the
    /// swizzle's span, so the box lands twice its bytes, past the stage.
    TileRowsUnderSwizzle(MatmulOperand),
    /// An input keeps its block scales in tiles of their own, which a box lands one tile deep as
    /// the rows of scales a stage holds; a stage deeper than one tile would land them a tile
    /// after another, each row's words apart.
    ScalesDeeperThanATile(MatmulOperand),
    /// An input's block scales are read one at a time, its stage's window holding part of a word
    /// of them: the engine lands values as they lie beside the words of scales a stage keeps,
    /// and keeps no scale alone (the tile DSL's tensor map rides words of scales only).
    ScalesReadAlone(MatmulOperand),
    /// The weight's columns are laid in several roles and a stage reads them as no box lands
    /// them: a stage of every role that is not whole strips of the tile the weight is stored in,
    /// or reads other roles than those it is laid in; or a stage of one role's columns straddling
    /// two roles, its columns not dividing a role's.
    RolesApart,
    /// The weight's columns are laid in several roles, and TMA paired-role binding requires block
    /// scales stored in tiles.
    PairedScalesNotInTiles,
}

/// Why a cube microkernel cannot set planes aside to only fill its stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeStagedFillingDecline {
    /// The units copy the stages, or hand them to the copy engine, distributing a stage's lines
    /// over every unit of the cube: planes set aside would leave their share unwritten.
    CopiedByUnits,
    /// One stage in flight: its fill is the last event before its read, with nothing to run
    /// ahead of.
    OneStage,
    /// The fragments can bounce through a scratch, whose cube barriers the filling planes never
    /// reach: refused wherever the instruction bounces its cells, whether or not this problem's
    /// output makes them bounce, so a tuned choice does not hinge on the exact `m` or the output's
    /// layout.
    Bounces,
    /// The planes split `K` and merge in shared memory behind a cube barrier, which the filling
    /// planes never reach.
    SplitAlongK,
}

impl CubeStagedTmaDecline {
    /// Why the TMA engine cannot deliver the stages `microkernel` walks through the space
    /// `cube_space` of `item`'s product, over buffers as `buffers` states them, its stages held as
    /// its instruction reads a landed one (`PlaneFragmentMatmulMicrokernel::landed_stage_storage`);
    /// `None` where it can. The weight's columns, `columns` of them, every role's, are laid in
    /// `laid`. Whether the device has the engine is the engine's own question
    /// ([`CopyEngine::runs_on`]).
    pub fn new(
        item: &MatmulWorkItem,
        buffers: &MatmulBuffers,
        cube_space: &MatmulCubeSpace,
        microkernel: &CubeStagedMatmulMicrokernel,
        (laid, columns): (ColumnRoles, usize),
    ) -> Option<Self> {
        let stage = &microkernel.stage(cube_space);
        let plane = microkernel.plane();
        let storage = &plane.landed_stage_storage(stage);
        let orders = plane.statement().orders;
        // Bits rather than bytes: an `e2m1` value is half of one.
        let bits = |operand: MatmulOperand| item.elements.get(operand).size_bits().max(1);
        // A stage of whole stored tiles along its rows, bound rows first, `K` along them, at most
        // one tile deep and dividing it, each stage row whole lines: what a descriptor over the
        // tiles lands row by row, a box's inner row a stage row padded to the swizzle's span. A
        // stage shallower than a tile lands part of each tile's run, which never straddles two.
        let lands_tiles = |operand: MatmulOperand| {
            let space = stage.operand_space(operand, orders);
            buffers.stored_tiles.get(operand).is_some_and(|tile| {
                space.dimension_at(1) == K
                    && space.extent_at(0).is_multiple_of(tile.rows)
                    && tile.columns.is_multiple_of(space.extent_at(1))
                    && (space.extent_at(1) * bits(operand) / 8).is_multiple_of(TMA_ALIGNMENT_BYTES)
            })
        };
        let rows_aligned = |operand: MatmulOperand| {
            lands_tiles(operand)
                || buffers
                    .alignments
                    .get(operand)
                    .admits((TMA_ALIGNMENT_BYTES * 8 / bits(operand)).max(1))
        };
        let staged = MatmulOperand::INPUTS;
        // Each operand's stage lands one cell the descriptor moves a line, as
        // `CubeStagedFill::vector_requirements` binds it.
        let landed = |operand: MatmulOperand| {
            let space = stage.operand_space(operand, orders);
            let element = item.elements.get(operand);
            // A value under a byte moves in the word it is packed in, which is what a packed
            // operand's descriptor is built over.
            let cell = match element.size_bits() {
                bits if bits < 8 => u32::BITS as usize / bits,
                _ => 1,
            };
            storage
                .tma_swizzle(&space, cell, element.size_bits())
                .is_ok()
        };
        // A box lands every role the weight is laid in, of whole strips of its stored tile, role
        // after role; or one role's columns, from inside the role they lie in.
        let stage_columns = stage.extent(stage.dimensions().n);
        let roles_apart = match cube_space.roles() {
            1 => laid.role_width(columns).is_none_or(|role| {
                laid != ColumnRoles::Single && !role.is_multiple_of(stage_columns)
            }),
            held => {
                laid.count() != held
                    || !buffers
                        .stored_tiles
                        .rhs
                        .is_some_and(|tile| stage_columns.is_multiple_of(tile.rows))
            }
        };
        let paired_untiled_scales = (cube_space.roles() > 1 || laid != ColumnRoles::Single)
            && item.blocks.as_ref().is_some_and(|blocks| {
                blocks.packings.rhs.is_some_and(|packing| {
                    !packing
                        .operand
                        .tile_order()
                        .is_some_and(TileOrder::scales_in_tiles)
                })
            });
        if cube_space.batched {
            return Some(Self::Batched);
        }
        if roles_apart {
            return Some(Self::RolesApart);
        }
        if paired_untiled_scales {
            return Some(Self::PairedScalesNotInTiles);
        }
        if let Some(blocks) = &item.blocks {
            return Self::of_blocks(item, blocks, buffers, stage, storage, plane);
        }
        if item.layouts.rhs == MatmulLayout::Strided {
            return Some(Self::StridedWeight);
        }
        if let Some(operand) = staged
            .into_iter()
            .find(|&operand| Self::stored_in_tiles(item, buffers, operand) && !lands_tiles(operand))
        {
            return Some(Self::StoredInTiles(operand));
        }
        if let Some(operand) = staged.into_iter().find(|&operand| !rows_aligned(operand)) {
            return Some(Self::Misaligned(operand));
        }
        if let Some(operand) = staged.into_iter().find(|&operand| {
            !buffers
                .start_bytes
                .get(operand)
                .is_multiple_of(TMA_ALIGNMENT_BYTES as u64)
        }) {
            return Some(Self::UnalignedStart(operand));
        }
        if let Some(operand) = staged.into_iter().find(|&operand| !landed(operand)) {
            return Some(Self::Unlanded(operand));
        }
        CopyEngine::Tma
            .moves(&stage.space().subspace(&[M, N, K]))
            .is_err()
            .then_some(Self::BoxPastDescriptor)
    }
}

impl CubeStagedTmaDecline {
    /// Why a stage of a product in the block-split space `blocks`, over buffers as `buffers`
    /// states them, held as `storage`, is not one the engine lands for `microkernel`; `None`
    /// where it is. A float lhs lands through a descriptor over the matrix its blocks split, a
    /// stage's rows its blocks of `K` side by side. A packed input's words land through one over
    /// the tiles they are stored in, a stage of whole tiles along its lines, at most one tile
    /// deep, or whole tiles deep where a tile's rows fill the swizzle's span, its scales kept in
    /// tiles of their own landed beside them; a packed lhs may lie in rows instead, its words
    /// through a descriptor over its rows and its scales copied beside them by the units. The rhs
    /// is always in tiles.
    fn of_blocks(
        item: &MatmulWorkItem,
        blocks: &MatmulBlocks,
        buffers: &MatmulBuffers,
        stage: &MatmulStage,
        storage: &StageStorage,
        microkernel: &PlaneFragmentMatmulMicrokernel,
    ) -> Option<Self> {
        let dimensions = stage.dimensions();
        let orders = microkernel.statement().orders;
        let rows_of = |operand: MatmulOperand| -> Dimension {
            match operand {
                MatmulOperand::Lhs => dimensions.m,
                _ => dimensions.n,
            }
        };
        // The rhs's roles, where the stage holds several, land before its rows: one box of whole
        // strips holds every role of them.
        let landed = |operand: MatmulOperand| {
            let roles = (stage.roles_of(operand) > 1).then_some(S);
            let dimensions: Vec<_> = roles
                .into_iter()
                .chain([rows_of(operand), KB, KI])
                .collect();
            stage.landed_space(operand, orders, &dimensions)
        };
        let (lhs, rhs) = (landed(MatmulOperand::Lhs), landed(MatmulOperand::Rhs));
        let bits = |operand: MatmulOperand| item.elements.get(operand).size_bits();
        let depth = rhs.extent(KB) * rhs.extent(KI);
        // A packed input lands in the words it is packed in, a float one a value a cell.
        let cell = |operand: MatmulOperand| match blocks.packings.get(operand) {
            Some(_) => u32::BITS as usize / bits(operand),
            None => 1,
        };
        let swizzle = |operand: MatmulOperand, space: &Space| {
            storage.tma_swizzle(space, cell(operand), bits(operand))
        };
        // A stage of whole stored tiles along its rows, and a depth dividing a tile's or whole
        // tiles of it, each a stage's run of whole 16-byte lines of words.
        let lands_tiles = |operand: MatmulOperand, space: &Space| {
            let words_bytes = depth * bits(operand) / 8;
            buffers.stored_tiles.get(operand).is_some_and(|tile| {
                space.extent(rows_of(operand)).is_multiple_of(tile.rows)
                    && (tile.columns.is_multiple_of(depth) || depth.is_multiple_of(tile.columns))
                    && words_bytes.is_multiple_of(TMA_ALIGNMENT_BYTES)
            })
        };
        // A box deeper than one stored tile lands each tile's row as one row of the box, which
        // the engine pads to the swizzle's span where the row is shorter.
        let pads_tile_rows = |operand: MatmulOperand, space: &Space| {
            let swizzle = swizzle(operand, space);
            buffers.stored_tiles.get(operand).is_some_and(|tile| {
                let row_bytes = tile.columns * bits(operand) / 8;
                depth > tile.columns
                    && swizzle.is_ok_and(|swizzle| {
                        swizzle_span_bytes(swizzle).is_some_and(|span| row_bytes < span)
                    })
            })
        };
        let scales_deeper_than_a_tile = |operand: MatmulOperand| {
            blocks
                .packings
                .get(operand)
                .and_then(|packing| packing.operand.tile_order())
                .is_some_and(|order| order.scales_in_tiles() && depth > order.tile().0)
        };
        // A packed lhs in rows is dense rows of words, which its buffer facts leave out: its rows
        // are whole lines where `k` packs into them. A float one is aligned as its buffer states.
        let lhs_in_tiles = Self::stored_in_tiles(item, buffers, MatmulOperand::Lhs);
        let lhs_rows_aligned = match blocks.packings.lhs {
            Some(_) => {
                (blocks.k * bits(MatmulOperand::Lhs) / 8).is_multiple_of(TMA_ALIGNMENT_BYTES)
            }
            None => buffers
                .alignments
                .lhs
                .admits(TMA_ALIGNMENT_BYTES * 8 / bits(MatmulOperand::Lhs)),
        };
        let inputs = [(MatmulOperand::Lhs, &lhs), (MatmulOperand::Rhs, &rhs)];
        if microkernel.k_stated() != PlaneFragmentKStatement::Blocks {
            return Some(Self::Decoded);
        }
        if blocks.packings.rhs.is_none() || !lands_tiles(MatmulOperand::Rhs, &rhs) {
            return Some(Self::StoredInTiles(MatmulOperand::Rhs));
        }
        if lhs_in_tiles && (blocks.packings.lhs.is_none() || !lands_tiles(MatmulOperand::Lhs, &lhs))
        {
            return Some(Self::StoredInTiles(MatmulOperand::Lhs));
        }
        if !lhs_in_tiles && !lhs_rows_aligned {
            return Some(Self::Misaligned(MatmulOperand::Lhs));
        }
        if let Some(operand) = MatmulOperand::INPUTS.into_iter().find(|&operand| {
            !buffers
                .start_bytes
                .get(operand)
                .is_multiple_of(TMA_ALIGNMENT_BYTES as u64)
        }) {
            return Some(Self::UnalignedStart(operand));
        }
        if let Some((operand, _)) = inputs
            .into_iter()
            .find(|(operand, space)| swizzle(*operand, space).is_err())
        {
            return Some(Self::Unlanded(operand));
        }
        if let Some((operand, _)) = inputs
            .into_iter()
            .find(|(operand, space)| pads_tile_rows(*operand, space))
        {
            return Some(Self::TileRowsUnderSwizzle(operand));
        }
        if let Some(operand) = MatmulOperand::INPUTS
            .into_iter()
            .find(|&operand| scales_deeper_than_a_tile(operand))
        {
            return Some(Self::ScalesDeeperThanATile(operand));
        }
        if let Some(operand) = MatmulOperand::INPUTS.into_iter().find(|&operand| {
            blocks
                .packings
                .get(operand)
                .is_some_and(|packing| packing.reads_scales_alone())
        }) {
            return Some(Self::ScalesReadAlone(operand));
        }
        [&lhs, &rhs]
            .into_iter()
            .any(|space| CopyEngine::Tma.moves(space).is_err())
            .then_some(Self::BoxPastDescriptor)
    }

    /// Whether `item`'s `operand` is stored in tiles rather than rows, over buffers as `buffers`
    /// states them: read in the pieces it is stored in, in a tile the buffers state, or packed in
    /// tile order, which the buffers state no tile of where its tiles lay its words block by block.
    fn stored_in_tiles(
        item: &MatmulWorkItem,
        buffers: &MatmulBuffers,
        operand: MatmulOperand,
    ) -> bool {
        buffers.alignments.get(operand).is_stored_piece()
            || buffers.stored_tiles.get(operand).is_some()
            || item.blocks.as_ref().is_some_and(|blocks| {
                blocks
                    .packings
                    .get(operand)
                    .is_some_and(|packing| packing.operand.tile_order().is_some())
            })
    }
}

impl CubeStagedFillingDecline {
    /// Why a stage `engine` fills, `pipelining` of them in flight, its fragments able to bounce
    /// through `window` and its planes split `planes_along_k` ways along `K`, keeps every plane
    /// contracting; `None` where planes may be set aside to fill it. The barriers the two sets
    /// meet on are the TMA engine's, which a TMA fill already asked of the device.
    pub(crate) fn new(
        engine: CopyEngine,
        pipelining: Pipelining,
        window: Scratch,
        planes_along_k: NonZeroUsize,
    ) -> Option<Self> {
        if engine != CopyEngine::Tma {
            return Some(Self::CopiedByUnits);
        }
        if pipelining.stage_count() < 2 {
            return Some(Self::OneStage);
        }
        if window != Scratch::None {
            return Some(Self::Bounces);
        }
        (planes_along_k.get() > 1).then_some(Self::SplitAlongK)
    }
}

impl CubeStagedFill {
    /// Every operand moved by the engine the tile chooses for it on a device with no copy
    /// engine, the units, and every plane contracting: what a microkernel holds until its routine
    /// places it on a device ([`on`](Self::on)).
    pub const BY_UNITS: Self = Self {
        engine: CopyEngine::Units,
        filling_planes: 0,
    };

    /// The fill of a stage the TMA engine lands, every plane contracting.
    pub const BY_TMA: Self = Self {
        engine: CopyEngine::Tma,
        filling_planes: 0,
    };

    /// The fill the tile's Lowering makes on `hw` of a stage bound as buffers, every plane
    /// contracting: the copy engine where the device has it and moves the widest line the device
    /// reads whole, an operand copied as stored moved memory to memory; the units otherwise
    /// ([`Hardware::stage_engine`]). Asked before the operands' widths are settled: a narrower
    /// binding the copy engine cannot move whole the tile moves by the units.
    pub fn on(hw: &Hardware) -> Self {
        let line_bits = hw.properties.io_width() as usize;
        let source = MoveSource {
            memory: MemoryKind::Global,
            fill: MoveFill::AsStored,
            line_bits,
            edge: None,
            lies_in_order: true,
            tensor_map: None,
        };
        // Copied as stored, the element is the words the lines carry.
        let destination = MoveDestination {
            memory: MemoryKind::Shared,
            space: Space::new(&[]),
            line_bits,
            element: ElemType::UInt(UIntKind::U32),
        };
        Self {
            engine: hw.stage_engine(&source, &destination),
            filling_planes: 0,
        }
    }

    /// The engine that moves an operand whose fill does `fill` to it: this fill's engine for a
    /// copy, the units for a conversion or a decode, which only a unit's registers can make.
    pub fn engine_of(&self, fill: MoveFill) -> CopyEngine {
        match fill {
            MoveFill::AsStored => self.engine,
            MoveFill::Converted | MoveFill::Decoded { .. } => CopyEngine::Units,
        }
    }

    /// What its engine asks of the operands' widths: a descriptor moves whole elements, so a
    /// TMA-filled stage reads both operands one element wide.
    pub fn vector_requirements(&self) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> {
        let landed = (self.engine == CopyEngine::Tma).then_some(MatmulOperand::INPUTS);
        landed
            .into_iter()
            .flatten()
            .map(|operand| VectorRequirement::Elementwise { operand })
    }
}

impl From<CubeStagedTmaDecline> for Decline {
    fn from(decline: CubeStagedTmaDecline) -> Self {
        let why = match decline {
            CubeStagedTmaDecline::Batched => {
                "a descriptor addresses one matrix, and the problem holds several"
            }
            CubeStagedTmaDecline::StridedWeight => {
                "the rhs is contiguous along neither dimension, and a descriptor's innermost stride is one element"
            }
            CubeStagedTmaDecline::StoredInTiles(operand) => match operand {
                MatmulOperand::Lhs => {
                    "the lhs is stored in tiles a descriptor cannot land a stage of row by row"
                }
                MatmulOperand::Rhs => {
                    "the rhs is stored in tiles a descriptor cannot land a stage of row by row"
                }
                MatmulOperand::Out => {
                    "the output is stored in tiles a descriptor cannot land a stage of row by row"
                }
            },
            CubeStagedTmaDecline::Misaligned(operand) => match operand {
                MatmulOperand::Lhs => {
                    "the lhs's rows are not whole 16-byte lines contiguous along their own dimension"
                }
                MatmulOperand::Rhs => {
                    "the rhs's rows are not whole 16-byte lines contiguous along their own dimension"
                }
                MatmulOperand::Out => {
                    "the output's rows are not whole 16-byte lines contiguous along their own dimension"
                }
            },
            CubeStagedTmaDecline::UnalignedStart(operand) => match operand {
                MatmulOperand::Lhs => {
                    "the lhs's view starts at an address a descriptor cannot encode"
                }
                MatmulOperand::Rhs => {
                    "the rhs's view starts at an address a descriptor cannot encode"
                }
                MatmulOperand::Out => {
                    "the output's view starts at an address a descriptor cannot encode"
                }
            },
            CubeStagedTmaDecline::Unlanded(operand) => match operand {
                MatmulOperand::Lhs => {
                    "one box cannot land the lhs's stage as its instruction reads it"
                }
                MatmulOperand::Rhs => {
                    "one box cannot land the rhs's stage as its instruction reads it"
                }
                MatmulOperand::Out => {
                    "one box cannot land the output's stage as its instruction reads it"
                }
            },
            CubeStagedTmaDecline::BoxPastDescriptor => {
                "a stage's edge is past what one descriptor's box holds"
            }
            CubeStagedTmaDecline::Decoded => {
                "the stage holds a packed operand decoded, and the TMA engine lands words as stored"
            }
            CubeStagedTmaDecline::TileRowsUnderSwizzle(operand) => match operand {
                MatmulOperand::Lhs => {
                    "a stage is deeper than one of the lhs's tiles whose rows are shorter than the stage's swizzle, which the engine pads"
                }
                MatmulOperand::Rhs => {
                    "a stage is deeper than one of the rhs's tiles whose rows are shorter than the stage's swizzle, which the engine pads"
                }
                MatmulOperand::Out => {
                    "a stage is deeper than one of the output's tiles whose rows are shorter than the stage's swizzle, which the engine pads"
                }
            },
            CubeStagedTmaDecline::ScalesReadAlone(operand) => match operand {
                MatmulOperand::Lhs => {
                    "the lhs's block scales are read one at a time, and the engine lands values beside words of scales only"
                }
                MatmulOperand::Rhs => {
                    "the rhs's block scales are read one at a time, and the engine lands values beside words of scales only"
                }
                MatmulOperand::Out => {
                    "the output's block scales are read one at a time, and the engine lands values beside words of scales only"
                }
            },
            CubeStagedTmaDecline::ScalesDeeperThanATile(operand) => match operand {
                MatmulOperand::Lhs => {
                    "a stage is deeper than one of the lhs's tiles, and its block scales lie in tiles a box lands one tile deep"
                }
                MatmulOperand::Rhs => {
                    "a stage is deeper than one of the rhs's tiles, and its block scales lie in tiles a box lands one tile deep"
                }
                MatmulOperand::Out => {
                    "a stage is deeper than one of the output's tiles, and its block scales lie in tiles a box lands one tile deep"
                }
            },
            CubeStagedTmaDecline::RolesApart => {
                "a stage reads the weight's roles apart from how they are laid: every role but not whole strips of its tile, or one role's columns straddling two"
            }
            CubeStagedTmaDecline::PairedScalesNotInTiles => {
                "the weight's columns are laid in several roles, and TMA paired-role binding requires block scales stored in tiles"
            }
        };
        Decline::Unserved { why }
    }
}

impl From<CubeStagedFillingDecline> for Decline {
    fn from(decline: CubeStagedFillingDecline) -> Self {
        let why = match decline {
            CubeStagedFillingDecline::CopiedByUnits => {
                "planes set aside to fill need the TMA engine: the units' fill spreads a stage over every unit"
            }
            CubeStagedFillingDecline::OneStage => {
                "planes set aside to fill need two stages in flight to run ahead of the reads"
            }
            CubeStagedFillingDecline::Bounces => {
                "the fragments bounce through a scratch, whose cube barriers the filling planes never reach"
            }
            CubeStagedFillingDecline::SplitAlongK => {
                "the planes split K and merge behind a cube barrier, which the filling planes never reach"
            }
        };
        Decline::Unserved { why }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Planes are set aside to fill only a TMA fill of two stages or more, its fragments landing
    /// whole and its planes contracting all of `K` each; every other fill names why not.
    #[test]
    fn planes_are_set_aside_only_beside_a_tma_fill_of_several_stages() {
        let declined = |engine, pipelining, window, planes_along_k| {
            CubeStagedFillingDecline::new(
                engine,
                pipelining,
                window,
                NonZeroUsize::new(planes_along_k).unwrap(),
            )
        };
        let (tma, double) = (CopyEngine::Tma, Pipelining::DOUBLE);
        assert_eq!(declined(tma, double, Scratch::None, 1), None);
        assert_eq!(
            declined(CopyEngine::AsyncCopy, double, Scratch::None, 1),
            Some(CubeStagedFillingDecline::CopiedByUnits)
        );
        assert_eq!(
            declined(tma, Pipelining::SINGLE, Scratch::None, 1),
            Some(CubeStagedFillingDecline::OneStage)
        );
        assert_eq!(
            declined(tma, double, Scratch::OneTile, 1),
            Some(CubeStagedFillingDecline::Bounces)
        );
        assert_eq!(
            declined(tma, double, Scratch::None, 2),
            Some(CubeStagedFillingDecline::SplitAlongK)
        );
    }
}
