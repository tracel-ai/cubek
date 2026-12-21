use super::base::{
    self, CubeStagedMatmulRoutineBlueprint, CubeStagedMatmulRoutineWalk, CubeStagedTmaBinding,
};
use super::block_scaled::{self, MATMUL_SPREAD_RHS_UNSERVED, StagedShape};
use crate::kernels::{
    CUBE_STRIPS, CubeOrderLabel, MatmulBinding, MatmulOutput, MatmulPartitioning, MatmulRoutine,
    MatmulRoutineProblem, MatmulTensors,
};
use cubecl::cmma::MatrixIdent;
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::stage::StagedOperands;
use cubecl::tile::{Launcher, Scratch, TileTensorLaunch};
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings,
    CubeStagedStore, MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentDecoding, PlaneFragmentMatmulMicrokernel, PlaneFragmentMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::layout::stored::Packing;
use cubek_std::microkernel::{KernelEstimate, Microkernel, StageLayout};
use cubek_std::routine::{Grid, ROUTINE_LISTS_NO_SETTING, Routine, first_served};

/// `out = lhs · rhs` with every cube owning a box of the output: each stage of the box is filled
/// by the TMA engine where the device has it and one box lands the stage as its instruction reads
/// it, and otherwise by the engine the tile picks for each input, the copy engine for one copied
/// as it is stored where the device has it, the units elsewhere; its planes each own a tile of the
/// box, or split its contraction between them ([`CubeStagedMatmulMicrokernel`]); each plane stores its
/// own fragments.
///
/// The cubes cover the output, one batch each. The engine is never a setting: every setting runs
/// on every device, and its list is the union of the boxes measured best on each engine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedMatmulRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedMatmulRoutineSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    pub cube_order: CubeOrder,
}

impl CubeStagedMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedMatmulMicrokernelSettings::DEFAULT,
        cube_order: CubeOrder::RowMajor,
    };

    /// The lead against a packed input ([`CubeStagedMatmulMicrokernelSettings::PACKED`]), its cubes in
    /// the grid's order.
    pub const PACKED: Self = Self {
        microkernel: CubeStagedMatmulMicrokernelSettings::PACKED,
        cube_order: CubeOrder::RowMajor,
    };

    /// One tile a cube, four planes splitting its `K`
    /// ([`CubeStagedMatmulMicrokernelSettings::SPLIT_ALONG_K`]), its cubes in the grid's order.
    pub const SPLIT_ALONG_K: Self = Self {
        microkernel: CubeStagedMatmulMicrokernelSettings::SPLIT_ALONG_K,
        cube_order: CubeOrder::RowMajor,
    };

    /// `microkernel`'s settings, its cubes in the grid's order.
    pub const fn on_grid(microkernel: CubeStagedMatmulMicrokernelSettings) -> Self {
        Self {
            microkernel,
            cube_order: CubeOrder::RowMajor,
        }
    }
}

impl CubeStagedMatmulRoutine {
    /// What a packed rhs stack whose outer scales are one a row of each slab declines where its
    /// fill stages it into more than one stage in flight, decoded or as packed.
    pub const ROW_SCALES_IN_A_RING: Decline = Decline::Unserved {
        why: "a staged cube with more than one stage in flight keeps no outer scales that vary \
              by slab row beside its values",
    };

    /// Boxes against a packed input several steps of `M` a plane, `(steps, planes)` as
    /// [`in_steps`](CubeStagedMatmulMicrokernelSettings::in_steps) takes them. A cube decodes every
    /// block of the rhs it stages once, for all its rows, so the boxes more planes high give that
    /// decode more rows to serve, and the box four steps wide along `N` serves each row of the lhs
    /// it stages to more columns. The `(4, 4)` box on `(2, 4)` planes, the float product's widest
    /// (`128 × 256` on eight planes), reads a fragment of each input for every two instructions
    /// where the `128 × 128` box on as many planes reads three for every two. The last, one plane
    /// high and four wide, serves a few dozen rows to the columns of four planes.
    const PACKED_BOXES: [((usize, usize), (usize, usize)); 15] = [
        ((4, 2), (2, 4)),
        ((4, 4), (2, 2)),
        ((4, 4), (4, 2)),
        ((4, 4), (4, 1)),
        ((4, 4), (1, 4)),
        ((4, 4), (1, 2)),
        ((8, 1), (1, 2)),
        ((4, 2), (1, 2)),
        ((4, 2), (2, 2)),
        ((4, 2), (4, 1)),
        ((8, 2), (4, 1)),
        ((8, 1), (2, 2)),
        ((8, 1), (4, 2)),
        ((4, 4), (2, 4)),
        ((4, 2), (1, 4)),
    ];

    /// Boxes against a packed input with the other read where it lies, `(steps, planes)` as
    /// [`in_steps`](CubeStagedMatmulMicrokernelSettings::in_steps) takes them. Each plane loads its own
    /// fragments of the unstaged input, so a plane at least two steps wide along `N` uses each load
    /// for that many instructions, a box at least 64 columns wide reads each of its rows for that
    /// many columns, and eight planes share the decode of the staged input. On an R9700, a tiled
    /// FP8 lhs against an MXFP4 weight at 17408 x 5120 and 5120 x 17408, 2048 and 4096 rows: 202
    /// to 213 TFLOP/s, against 180 to 196 for [`PACKED_BOXES`](Self::PACKED_BOXES) read the same
    /// way.
    const PACKED_IN_PLACE_BOXES: [((usize, usize), (usize, usize)); 4] = [
        ((4, 4), (4, 2)),
        ((8, 2), (4, 2)),
        ((4, 4), (4, 1)),
        ((8, 2), (4, 1)),
    ];

    /// The stages in flight the boxes reading the other input where it lies race: one, and
    /// two, which loads each step's unstaged input ahead of its contraction as it loads the next
    /// stage. The lead gains on some boxes and loses on others, so neither is chosen ahead of a
    /// measurement.
    const PACKED_IN_PLACE_PIPELININGS: [Pipelining; 2] = [Pipelining::SINGLE, Pipelining::DOUBLE];

    /// Boxes against a packed input one step of `M` and `N` a plane, which holds every row of a
    /// product of a handful of rows, on planes side by side along `N`. A box no taller than the
    /// rows leaves no instruction idle, and a narrow one puts many cubes on the rhs, which so
    /// few rows stream once.
    const PACKED_ONE_STEP_BOXES: [((usize, usize), (usize, usize)); 3] =
        [((1, 1), (1, 1)), ((1, 1), (1, 2)), ((1, 1), (1, 4))];

    /// Boxes against a packed input two steps of `M` a plane, one plane high: a group of a few dozen
    /// rows, as a prompt's routes leave each of many experts, fills one such box where a taller one
    /// computes mostly the padding of its group.
    const PACKED_GROUP_BOXES: [((usize, usize), (usize, usize)); 3] =
        [((2, 2), (1, 2)), ((2, 2), (1, 4)), ((2, 4), (1, 2))];

    /// Planes sharing a one-step box along `K`. One plane walking all of `K` stalls on each
    /// stage's fill, and a projection with few columns has too few cubes to hide it; past eight,
    /// a stage of `K` that many planes deep outgrows shared memory.
    const PACKED_ONE_STEP_PLANES_ALONG_K: [usize; 2] = [4, 8];

    /// Boxes against a packed input staged as it is stored, the fastest where the copy engine
    /// fills them.
    pub(crate) const STORED: [CubeStagedMatmulMicrokernelSettings; 3] = [
        CubeStagedMatmulMicrokernelSettings::stored((4, 4, 4), (1, 4), Pipelining::TRIPLE),
        CubeStagedMatmulMicrokernelSettings::stored((2, 4, 4), (2, 2), Pipelining::TRIPLE),
        CubeStagedMatmulMicrokernelSettings::stored((4, 2, 4), (1, 8), Pipelining::DOUBLE),
    ];

    /// The float product's widest box against a packed input its stages hold as it is stored, its
    /// planes decoding it as each fragment loads: four by four fragments on each of two by four
    /// planes, `128 × 256` where a fragment is `16 × 16`, writing their own tiles, two stages in
    /// flight, as the float box that leads on an R9700 holds them. Each fragment is one, two or
    /// four of the decoding instruction's steps of `K` deep. A stage holds the rhs's codes at a
    /// quarter of the bytes the decoded stage takes, so two of them fit where two decoded stages
    /// do not.
    pub(crate) const STORED_WIDEST: [CubeStagedMatmulMicrokernelSettings; 3] = [
        Self::stored_widest(2, Pipelining::DOUBLE),
        Self::stored_widest(4, Pipelining::DOUBLE),
        Self::stored_widest(1, Pipelining::DOUBLE),
    ];

    /// Boxes against a packed input staged as it is stored whose planes hold more fragments along
    /// `m` than along `n`. A plane decodes each fragment of the rhs it loads once and contracts it
    /// against each of its fragments along `m`, so eight by two fragments decode half of what the
    /// widest box's four by four decode an instruction, for twice its loads of the lhs. On one by
    /// eight planes they are the widest box's `128 × 256`, its rhs decoded once a cube; on one by
    /// four `128 × 128`; on two by four `256 × 128`; each two stages in flight. On an R9700 at 512 rows of an NVFP4 weight, one by four is the fastest NVFP4
    /// box; one fragment deep, or sixteen by one, decodes less but loads the lhs too often to
    /// gain.
    pub(crate) const STORED_TALL: [CubeStagedMatmulMicrokernelSettings; 3] = [
        Self::stored_draining((8, 2, 2), (1, 8), Pipelining::DOUBLE),
        Self::stored_draining((8, 2, 2), (1, 4), Pipelining::DOUBLE),
        Self::stored_draining((8, 2, 2), (2, 4), Pipelining::DOUBLE),
    ];

    /// The decoded stages of the widest box one step of `K` deep, two in flight: a stage decoded
    /// to 16 bits at a scale block of `K` fits twice where two steps do not.
    pub(crate) const DECODED_WIDEST_ONE_STEP: [CubeStagedMatmulMicrokernelSettings; 1] =
        [CubeStagedMatmulMicrokernelSettings::in_steps(
            (4, 4),
            (2, 4),
            Pipelining::DOUBLE,
        )];

    /// [`STORED_WIDEST`](Self::STORED_WIDEST)'s box, its fragments `depth` steps deep, its stages
    /// `pipelining` in flight, each plane draining its fragments straight to the output.
    const fn stored_widest(
        depth: usize,
        pipelining: Pipelining,
    ) -> CubeStagedMatmulMicrokernelSettings {
        Self::stored_draining((4, 4, depth), (2, 4), pipelining)
    }

    /// A box staged as stored ([`CubeStagedMatmulMicrokernelSettings::stored`]), each plane draining
    /// its fragments straight to the output.
    pub(crate) const fn stored_draining(
        fragments: (usize, usize, usize),
        planes: (usize, usize),
        pipelining: Pipelining,
    ) -> CubeStagedMatmulMicrokernelSettings {
        CubeStagedMatmulMicrokernelSettings {
            scratch: Scratch::None,
            ..CubeStagedMatmulMicrokernelSettings::stored(fragments, planes, pipelining)
        }
    }

    /// Whether `hw` decodes packed weights in plane registers rather than relying on an async unit
    /// copy engine to stage them.
    pub(crate) fn decodes_in_registers(hw: &Hardware) -> bool {
        match PlaneFragmentMatmulMicrokernel::decoding_on(hw) {
            PlaneFragmentDecoding::EachCodeOnce | PlaneFragmentDecoding::EachCodeRepeated => {
                !hw.unit_async_copy()
            }
            PlaneFragmentDecoding::Unoffered => false,
        }
    }

    /// Whether `hw` can profitably run multi-stage decoded rings: either it has an async copy
    /// engine to overlap fills with MMA, or more than 32 KiB of shared memory to hold multiple
    /// decoded slots / register prefetch without halving cube residency.
    pub(crate) fn supports_multi_stage(hw: &Hardware) -> bool {
        hw.unit_async_copy() || hw.bulk_tensor_copy() || hw.shared_memory_budget() > 32 * 1024
    }

    /// The steps of `K` a stage decoding a packed input holds, each a step of the inputs' finest
    /// reads, which the stage then reads as widely as it holds whole: four, which over byte scales
    /// is a word of them, NVFP4's 64 of `K` and MXFP4's 128; and two, which on an RTX PRO 6000
    /// gave MXFP4's boxes with a second stage in flight room in shared memory at 64 of `K`, its
    /// 27B down projection at 512 rows then running as fast as NVFP4's (672 against 674 µs), where
    /// one block a stage lost a fifth to the barriers between twice as many stages. Tunables:
    /// each is raced, the first a caller that measures nothing takes.
    pub const PACKED_STAGE_STEPS: [usize; 2] = [4, 2];

    /// One-scale-block (`stage_steps = 1`) boxes against a packed input for shared-memory-bound
    /// devices (32 KiB per cube) and short prompt tails (`M = 32` on 8×8×8 MMA): double-buffered
    /// `64×64` / `64×128` tiles that fit within `16–24 KiB`, 32-row-tall wide-N tiles, and
    /// high-register-reuse `4×8` / `8×4` boxes (`0.375` fragment loads per MMA instead of `0.50`)
    /// at `64×128×32` (`12 KiB`, four planes, two cubes per 32 KiB worker) and `128×128×32`
    /// (`16 KiB`, eight planes, halving both packed-weight decode and activation loads).
    #[allow(clippy::type_complexity)]
    const PACKED_ONE_STEP_STAGE: [((usize, usize), (usize, usize), Pipelining); 10] = [
        ((4, 4), (2, 2), Pipelining::DOUBLE),
        ((4, 4), (2, 4), Pipelining::DOUBLE),
        ((4, 2), (2, 4), Pipelining::DOUBLE),
        ((4, 4), (1, 2), Pipelining::DOUBLE),
        ((4, 4), (1, 4), Pipelining::SINGLE),
        ((4, 4), (1, 4), Pipelining::DOUBLE),
        ((4, 2), (1, 4), Pipelining::DOUBLE),
        ((4, 2), (1, 2), Pipelining::SINGLE),
        ((4, 8), (2, 2), Pipelining::SINGLE),
        ((8, 4), (2, 4), Pipelining::SINGLE),
    ];

    /// The settings a product of a handful of rows against a packed input races: one step of `M`
    /// and `N` a plane, on one, two or four planes along `N`, split four or eight ways along `K`,
    /// one stage at a time or three in flight, followed by compact one-step-tall (`1..=8` rows on
    /// `8 × 8 × 8` matrix units) and two-step-tall (`9..=16` rows) wide boxes at `1..=4` scale
    /// blocks per stage within `32 KiB` of shared memory so few-row products amortize activation
    /// loads across wide `N` tiles without K-split overhead. The first, one plane split four ways
    /// one stage at a time, is the lead a caller that measures nothing takes. Its cubes in the
    /// grid's order.
    pub fn packed_one_step_settings() -> Vec<CubeStagedMatmulRoutineSettings> {
        #[derive(Clone, Copy)]
        struct CompactFewRowsShape {
            pub steps: (usize, usize),
            pub planes: (usize, usize),
            pub along_k: usize,
            pub stage_steps: usize,
            pub pipelining: Pipelining,
        }
        const SINGLE: Pipelining = Pipelining::SINGLE;
        const DOUBLE: Pipelining = Pipelining::DOUBLE;
        const COMPACT_FEW_ROWS: [CompactFewRowsShape; 28] = [
            // One-step-tall compact high-occupancy boxes (`M = 8` on 8×8×8 MMA, `M = 16` on
            // 16×16×16 MMA) keeping stage shared memory at 6–20 KiB for multi-cube residency.
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 2),
                along_k: 4,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 1),
                along_k: 8,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 1),
                along_k: 8,
                stage_steps: 1,
                pipelining: DOUBLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 1),
                along_k: 4,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 4,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 4),
                along_k: 2,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 1),
                along_k: 8,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 1,
                pipelining: DOUBLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 1,
                pipelining: DOUBLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 1,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 1,
                stage_steps: 1,
                pipelining: DOUBLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 4,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 1,
                stage_steps: 4,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 4,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 1),
                along_k: 4,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            // Two-step-tall wide-N boxes (`M = 16` on 8×8×8 MMA)
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 1),
                along_k: 4,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 1),
                along_k: 2,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 1),
                along_k: 4,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 2),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 2),
                planes: (1, 4),
                along_k: 2,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 1),
                along_k: 8,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 2,
                pipelining: SINGLE,
            },
        ];

        let mut settings = Vec::new();
        for ring in [Pipelining::SINGLE, Pipelining::TRIPLE] {
            for (steps, planes) in Self::PACKED_ONE_STEP_BOXES {
                for along_k in Self::PACKED_ONE_STEP_PLANES_ALONG_K {
                    settings.push(CubeStagedMatmulRoutineSettings::on_grid(
                        CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, ring)
                            .split_along_k(along_k)
                            .stage_steps(Self::PACKED_STAGE_STEPS[0]),
                    ));
                }
            }
        }
        for shape in COMPACT_FEW_ROWS {
            let candidate = CubeStagedMatmulRoutineSettings::on_grid(
                CubeStagedMatmulMicrokernelSettings::in_steps(
                    shape.steps,
                    shape.planes,
                    shape.pipelining,
                )
                .split_along_k(shape.along_k)
                .stage_steps(shape.stage_steps),
            );
            if !settings.contains(&candidate) {
                settings.push(candidate);
            }
        }
        settings
    }

    /// The settings a grouped product against a packed input races beside
    /// [`packed_settings`](Self::packed_settings): the group boxes, one stage at a time. Its cubes in
    /// the grid's order.
    pub fn packed_group_settings() -> Vec<CubeStagedMatmulRoutineSettings> {
        Self::PACKED_GROUP_BOXES
            .map(|(steps, planes)| {
                CubeStagedMatmulRoutineSettings::on_grid(
                    CubeStagedMatmulMicrokernelSettings::in_steps(
                        steps,
                        planes,
                        Pipelining::SINGLE,
                    )
                    .stage_steps(Self::PACKED_STAGE_STEPS[0]),
                )
            })
            .to_vec()
    }

    /// Wide prompt boxes against a packed input raced in [`CUBE_STRIPS`] beside the grid's order:
    /// the `128 × 256` and `128 × 128` eight-plane boxes whose waves sweep the entire `M` axis per
    /// `N` column in row-major order and thrash last-level cache once the activation matrix outgrows
    /// it.
    const PACKED_STRIP_BOXES: [((usize, usize), (usize, usize)); 3] =
        [((4, 4), (2, 4)), ((4, 4), (4, 2)), ((4, 2), (2, 4))];

    /// The settings a product against a packed input races on `hw`: the lead, the boxes several
    /// steps tall the float routine races, one, two and three stages in flight, each at every
    /// count of steps of `K` a stage holds ([`PACKED_STAGE_STEPS`](Self::PACKED_STAGE_STEPS)),
    /// then the one-step boxes ([`packed_one_step_settings`](Self::packed_one_step_settings)),
    /// then the boxes staged as stored (`STORED`) and, on a device without a
    /// copy engine whose planes offer to decode a packed rhs
    /// ([`PlaneFragmentMatmulMicrokernel::decoding_on`]), the widest and tall boxes
    /// staged so (`STORED_WIDEST`, `STORED_TALL`):
    /// their planes decode a weight laid row by row as each fragment loads, and a box dequantizes
    /// a weight laid block by block in its fill (a device whose planes decode each code repeated
    /// lays it so)
    /// and the decoded widest box beside them
    /// (`DECODED_WIDEST_ONE_STEP`), each listed once with its
    /// cubes in the grid's order; then the wide prompt boxes
    /// (`PACKED_STRIP_BOXES`, two and three stages in flight, plus the
    /// lead stored boxes) in strips along `M` and `N` ([`CUBE_STRIPS`]) so large-`M` waves stay
    /// cache-resident. Last, on a device whose units load the 8-bit
    /// values they contract themselves, the boxes that read the lhs where it lies
    /// (`PACKED_IN_PLACE_BOXES`), one and two stages in flight
    /// (`PACKED_IN_PLACE_PIPELININGS`), at every count of
    /// steps, in the grid's order and in strips along `M` ([`CUBE_STRIPS`]): cubes that run
    /// together then share the lhs's rows.
    ///
    /// The instruction is the tile layer's, `cmma` for a sum written out: on an L4 the `mma`
    /// transport's boxes lead `cmma`'s on Qwen3-4B's down projection by a few percent, and lose a
    /// third once the projection's residual add is fused into its store, which its fragments
    /// drain into cell by cell.
    ///
    /// A step of `K` is planned on the inputs' finest reads, one scale block where scales are
    /// bytes ([`CubeStagedDepth::ScaleBlocks`](cubek_microkernel::matmul::cube::CubeStagedDepth::ScaleBlocks)).
    pub fn packed_settings(hw: &Hardware) -> Vec<CubeStagedMatmulRoutineSettings> {
        let supports_multi_stage = Self::supports_multi_stage(hw);
        let (pipelinings, strip_pipelinings): (&[Pipelining], &[Pipelining]) =
            match supports_multi_stage {
                true => (
                    &[Pipelining::SINGLE, Pipelining::DOUBLE, Pipelining::TRIPLE],
                    &[Pipelining::DOUBLE, Pipelining::TRIPLE],
                ),
                false => (&[Pipelining::SINGLE], &[Pipelining::SINGLE]),
            };
        let boxed = pipelinings
            .iter()
            .copied()
            .flat_map(|pipelining| {
                Self::PACKED_BOXES.map(|(steps, planes)| {
                    CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                })
            })
            .flat_map(|settings| Self::PACKED_STAGE_STEPS.map(|steps| settings.stage_steps(steps)));
        let one_step_stage = Self::PACKED_ONE_STEP_STAGE
            .into_iter()
            .filter(|(_, _, pipelining)| supports_multi_stage || *pipelining == Pipelining::SINGLE)
            .map(|(steps, planes, pipelining)| {
                CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                    .stage_steps(1)
            });
        let one_step = Self::packed_one_step_settings()
            .into_iter()
            .map(|settings| settings.microkernel)
            .filter(|settings| supports_multi_stage || settings.pipelining == Pipelining::SINGLE);
        let decodes = Self::decodes_in_registers(hw);
        let widest = Self::STORED_WIDEST
            .into_iter()
            .chain(Self::STORED_TALL)
            .chain(Self::DECODED_WIDEST_ONE_STEP)
            .filter(|_| decodes);
        let stored = Self::STORED.into_iter().chain(widest);
        let mut staged = vec![CubeStagedMatmulMicrokernelSettings::PACKED];
        for candidate in boxed.chain(one_step_stage).chain(one_step).chain(stored) {
            if !staged.contains(&candidate) {
                staged.push(candidate);
            }
        }
        let strip_boxed = strip_pipelinings
            .iter()
            .copied()
            .flat_map(|pipelining| {
                Self::PACKED_STRIP_BOXES.map(|(steps, planes)| {
                    CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                })
            })
            .flat_map(|settings| Self::PACKED_STAGE_STEPS.map(|steps| settings.stage_steps(steps)));
        let strip_stored = core::iter::once(Self::STORED[0])
            .chain(core::iter::once(Self::STORED_WIDEST[0]).filter(|_| decodes));
        let in_strips = strip_boxed.chain(strip_stored).flat_map(|microkernel| {
            CUBE_STRIPS.map(|cube_order| CubeStagedMatmulRoutineSettings {
                microkernel,
                cube_order,
            })
        });
        let [along_m, _] = CUBE_STRIPS;
        let lhs_in_place = Self::PACKED_IN_PLACE_BOXES
            .into_iter()
            .flat_map(|(steps, planes)| {
                Self::PACKED_IN_PLACE_PIPELININGS.map(|pipelining| {
                    CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                        .staging(StagedOperands::Rhs)
                })
            })
            .flat_map(|settings| Self::PACKED_STAGE_STEPS.map(|steps| settings.stage_steps(steps)))
            .flat_map(|microkernel| {
                [CubeOrder::RowMajor, along_m].map(|cube_order| CubeStagedMatmulRoutineSettings {
                    microkernel,
                    cube_order,
                })
            })
            .filter(|_| hw.contracts_fp8_in_registers());
        let mut listed = Vec::new();
        for settings in staged
            .into_iter()
            .map(CubeStagedMatmulRoutineSettings::on_grid)
            .chain(in_strips)
            .chain(lhs_in_place)
        {
            if !listed.contains(&settings) {
                listed.push(settings);
            }
        }
        listed
    }

    /// The settings a block-scaled product read as stored races on `hw` (`block_scaled`), the
    /// shapes measured best where the copy engine fills the stages, then where the TMA engine
    /// does, each listed once and only on a device with that engine. Where the copy engine: for a
    /// prompt's rows, four by four steps on two by four planes, three stages in flight, and two by
    /// four on four by two planes, two; for a decode's, as deep as `K` divides. Where the TMA
    /// engine: for a prompt's rows, four by eight and two by eight steps on four by two planes
    /// and two by four on two by two, two stages in flight, and four by four on two by four
    /// planes and two by eight on four by two, three; for a decode's, a stage one step deep, the
    /// most one box lands, three or four in flight. Each box the copy engine fills is also listed
    /// stepping `K` one instruction at a time, for the forms whose scale word spans several.
    pub fn block_scaled_settings(hw: &Hardware) -> Vec<CubeStagedMatmulRoutineSettings> {
        let shape = |steps, planes, planes_along_k, pipelining| {
            StagedShape::rows(steps, planes, planes_along_k, pipelining)
        };
        let (double, triple, quad) = (Pipelining::DOUBLE, Pipelining::TRIPLE, Pipelining::QUAD);
        let copied = [
            shape((4, 4, 1), (2, 4), 1, triple),
            shape((2, 4, 1), (4, 2), 1, double),
            shape((1, 1, 4), (1, 4), 1, double),
            shape((1, 2, 4), (1, 4), 1, double),
            shape((1, 1, 4), (1, 2), 4, double),
            shape((1, 1, 1), (1, 1), 4, double),
            shape((1, 2, 4), (1, 2), 2, double),
            shape((2, 1, 1), (1, 4), 1, double),
            shape((2, 2, 1), (1, 4), 1, double),
        ];
        // A box lands a stage row of at most a swizzle's 128 bytes, two steps of `K` sharing it
        // at most.
        let landed = [
            shape((4, 8, 1), (4, 2), 1, double),
            shape((2, 8, 1), (4, 2), 1, double),
            shape((2, 4, 1), (2, 2), 1, double),
            shape((1, 1, 1), (1, 4), 1, quad),
            shape((1, 1, 1), (1, 4), 1, triple),
            shape((1, 1, 1), (1, 2), 1, quad),
            shape((1, 2, 1), (1, 4), 1, triple),
            shape((1, 2, 1), (1, 2), 2, triple),
            shape((1, 1, 1), (1, 2), 2, quad),
            shape((2, 1, 1), (1, 4), 1, quad),
            shape((2, 2, 1), (1, 4), 1, quad),
            shape((2, 2, 1), (1, 4), 1, triple),
            shape((2, 4, 1), (1, 4), 1, triple),
            shape((4, 4, 1), (2, 4), 1, triple),
            shape((2, 8, 1), (4, 2), 1, triple),
            // Compact 32×N and 64×N boxes (including planes_along_k=2 schedules that read
            // weights once without cross-cube arrival barriers on narrow N).
            shape((2, 1, 1), (1, 2), 2, quad),
            shape((2, 2, 1), (1, 2), 2, triple),
            shape((2, 2, 1), (1, 2), 2, quad),
            shape((2, 1, 1), (2, 2), 2, quad),
            shape((2, 1, 1), (2, 2), 2, triple),
            shape((2, 2, 1), (2, 2), 2, triple),
            shape((2, 2, 1), (2, 2), 2, quad),
            shape((2, 1, 1), (2, 4), 1, quad),
            shape((2, 2, 1), (2, 2), 1, quad),
            shape((2, 2, 1), (2, 4), 1, quad),
            shape((2, 4, 1), (2, 2), 1, quad),
            shape((2, 4, 1), (2, 2), 2, triple),
            shape((2, 4, 1), (2, 4), 1, triple),
            shape((2, 4, 1), (4, 2), 1, triple),
            shape((4, 2, 1), (2, 4), 1, triple),
        ];
        // The units that fill a stage move no row of the TMA engine's width, so they also step `K`
        // one call at a time, which a `k` whose rows of scales are not whole words needs.
        let shapes: Vec<StagedShape> = copied
            .into_iter()
            .filter(|_| hw.unit_async_copy())
            .chain(landed.into_iter().filter(|_| hw.bulk_tensor_copy()))
            .chain(
                copied
                    .into_iter()
                    .filter(|shape| hw.unit_async_copy() && shape.is_one_step_deep())
                    .map(StagedShape::by_instruction),
            )
            .collect();
        block_scaled::block_scaled_settings(
            hw,
            &shapes,
            CubeStagedFill::on(hw),
            CubeStagedStore::Fragments,
            CubeStagedMatmulRoutineSettings::on_grid,
            |problem, settings| Self::prepare(hw, problem, settings),
        )
    }
}

impl core::fmt::Display for CubeStagedMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-matmul {}{}",
            self.microkernel,
            CubeOrderLabel(self.cube_order)
        )
    }
}

impl Routine for CubeStagedMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeStagedMatmulMicrokernel;
    type Settings = CubeStagedMatmulRoutineSettings;
    type Blueprint = CubeStagedMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Its microkernel's settings ([`CubeStagedMatmulMicrokernel::settings`]), its cubes in the grid's
    /// order. Then its own knob around the boxes it suits: the default, the default's grid on two
    /// by two planes with its stage's rows in order, and the planes splitting `K`, in strips.
    /// Then, on a device with a copy engine, the boxes measured best where it fills the stages
    /// (`copied_settings`), and on one with a TMA engine, where that one lands them
    /// (`landed_settings`). Each setting is listed once.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let [along_m, _] = CUBE_STRIPS;
        let on_grid = CubeStagedMatmulMicrokernel::settings(hw)
            .into_iter()
            .map(Self::Settings::on_grid);
        let rows_in_order_on_2x2 = CubeStagedMatmulMicrokernelSettings {
            stage_layout: StageLayout::Blocks,
            ..CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::DEFAULT,
                MatmulPlaneLayout::new(2, 2),
            )
        };
        let in_strips = [
            Self::Settings {
                cube_order: along_m,
                ..Self::Settings::DEFAULT
            },
            Self::Settings {
                microkernel: rows_in_order_on_2x2,
                cube_order: along_m,
            },
        ]
        .into_iter()
        .chain(CUBE_STRIPS.map(|cube_order| Self::Settings {
            cube_order,
            ..Self::Settings::SPLIT_ALONG_K
        }));
        let copied = Self::copied_settings()
            .into_iter()
            .filter(|_| hw.unit_async_copy());
        let landed = Self::landed_settings()
            .into_iter()
            .filter(|_| hw.bulk_tensor_copy());
        let mut listed = Vec::new();
        for settings in on_grid.chain(in_strips).chain(copied).chain(landed) {
            if !listed.contains(&settings) {
                listed.push(settings);
            }
        }
        listed
    }

    fn prepare_first_served(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let packings = problem.packings();
        let settings = if packings.lhs.is_some() && packings.rhs.is_some() {
            let mut list = Self::block_scaled_settings(hw);
            list.extend(Self::packed_settings(hw));
            list
        } else if packings != MatmulOperands::all(None) {
            Self::packed_settings(hw)
        } else {
            Self::settings(hw)
        };
        first_served(
            settings
                .iter()
                .map(|settings| Self::prepare(hw, problem, settings)),
            ROUTINE_LISTS_NO_SETTING,
        )
    }

    fn vectorize(
        microkernel: &CubeStagedMatmulMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        base::vectorize(microkernel, partitioning, vectorization);
    }

    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &CubeStagedMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        base::estimate(problem, blueprint, grid, estimate);
    }

    /// A plane is as many units as its instruction runs on. One cube a box of the output, over the
    /// problem's space or, against packed inputs, its block-split space, its stages filled by the
    /// TMA engine where it lands them, by the engine the tile picks otherwise, and its fragments
    /// stored by its planes (`base::prepare_on_engine`).
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        base::prepare_on_engine(hw, problem, &settings.microkernel, settings.cube_order)
    }
}

impl MatmulRoutine<CubeStagedMatmulMicrokernel, CubeStagedMatmulRoutineWalk>
    for CubeStagedMatmulRoutine
{
    /// A cube owns a box of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = CubeStagedTmaBinding;

    fn bind_extras<Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &CubeStagedMatmulRoutineBlueprint,
    ) -> Result<CubeStagedTmaBinding, Decline> {
        base::bind_extras(tensors, launcher, blueprint)
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        tma: CubeStagedTmaBinding,
        blueprint: CubeStagedMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        base::dispatch::<O, Out>(tensors, binding, tma, blueprint, grid)
    }
}

impl CubeStagedMatmulRoutine {
    /// Whether `plane` reads `inputs` where its weight spreads one code a byte: only where the
    /// units fill the stages and the fragments store the box (`by_units`).
    ///
    /// # Errors
    ///
    /// [`MATMUL_SPREAD_RHS_UNSERVED`] where the weight spreads and `by_units` does not hold.
    pub(crate) fn check_spread_step(
        inputs: &MatmulOperands<Option<Packing>>,
        plane: &PlaneFragmentMatmulMicrokernel,
        by_units: bool,
    ) -> Result<(), Decline> {
        let spreads = plane.instruction().form().is_some_and(|form| {
            form.spreads(
                MatrixIdent::B,
                inputs.rhs.map(|packing| packing.scheme.value),
            )
        });
        match spreads && !by_units {
            true => Err(MATMUL_SPREAD_RHS_UNSERVED),
            false => Ok(()),
        }
    }

    /// A launch of a routine whose cubes stage `settings`, prepared by `prepare` at the TMA
    /// engine's fill first, where the device has a bulk tensor copy and the engine lands every
    /// stage as `settings` asks; then, unless that attempt is [`Broken`](Decline::Broken), at the
    /// fill [`CubeStagedFill::on`] picks. The engine lands its stages swizzled and drains its box
    /// whole whatever the settings' layout and scratch, so only settings asking the default of
    /// both try it: another landed by the engine would build the same kernel twice.
    pub(crate) fn prepare_landed_first<P>(
        hw: &Hardware,
        settings: &CubeStagedMatmulMicrokernelSettings,
        prepare: impl Fn(CubeStagedFill) -> Result<P, Decline>,
    ) -> Result<P, Decline> {
        let lands_as_asked = settings.stage_layout == CubeStagedMatmulMicrokernelSettings::SWIZZLED
            && settings.scratch == CubeStagedMatmulMicrokernelSettings::DEFAULT.scratch;
        if hw.bulk_tensor_copy() && lands_as_asked {
            match prepare(CubeStagedFill::BY_TMA) {
                Ok(prepared) => return Ok(prepared),
                Err(decline) if decline.is_broken() => return Err(decline),
                Err(_) => {}
            }
        }
        prepare(CubeStagedFill::on(hw))
    }

    /// The boxes measured best where the copy engine fills the stages: the units' lead and named
    /// boxes, and the lead two stages in flight. Whether the engine beats the units' loads moves
    /// with the box, by a few percent either way on an L4.
    fn copied_settings() -> Vec<CubeStagedMatmulRoutineSettings> {
        let boxed = |(along_m, along_n, depth), (planes_m, planes_n)| {
            CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::grid(along_m, along_n, depth),
                MatmulPlaneLayout::new(planes_m, planes_n),
            )
        };
        let lead = CubeStagedMatmulMicrokernelSettings::DEFAULT;
        [
            lead,
            boxed((4, 4, 2), (2, 4)),
            boxed((4, 4, 2), (2, 2)),
            boxed((4, 4, 2), (4, 2)),
            boxed((2, 4, 2), (2, 1)),
            boxed((2, 4, 2), (2, 2)),
            lead.pipelined(Pipelining::DOUBLE),
        ]
        .map(CubeStagedMatmulRoutineSettings::on_grid)
        .into()
    }

    /// The boxes measured best where the TMA engine lands the stages, through the tile DSL's
    /// transport, whose `ldmatrix` reads the rows a box lands swizzled. Three stages in flight
    /// keep the engine more than one stage ahead, which two cannot: its next fill waits on every
    /// plane having read the stage before. The boxes won on the Qwen3 projections at 512 and 2048
    /// rows on a 188-core Blackwell, each with the stages in flight it won with: the `128 × 128`
    /// deep box, and the same on two by two planes of `64 × 64`, whose fragments reuse each
    /// operand load twice as much; the `256 × 128` and `128 × 256` boxes, on eight planes, for
    /// the long products. Every one fits two stages in 64 KB.
    fn landed_settings() -> Vec<CubeStagedMatmulRoutineSettings> {
        let boxed = |(along_m, along_n, depth), (planes_m, planes_n)| {
            CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::grid(along_m, along_n, depth),
                MatmulPlaneLayout::new(planes_m, planes_n),
            )
        };
        let (double, triple) = (Pipelining::DOUBLE, Pipelining::TRIPLE);
        [
            ((2, 16, 2), (4, 1), double),
            ((4, 8, 2), (2, 2), triple),
            ((2, 16, 2), (8, 1), double),
            ((2, 16, 2), (4, 2), triple),
        ]
        .map(|(grid, planes, pipelining)| {
            CubeStagedMatmulRoutineSettings::on_grid(boxed(grid, planes).pipelined(pipelining))
        })
        .into()
    }
}
