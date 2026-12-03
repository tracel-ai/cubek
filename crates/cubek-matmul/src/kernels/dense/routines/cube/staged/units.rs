use super::base::{self, CubeStagedMatmulRoutineBlueprint, CubeStagedPlacement};
use super::tma::CubeStagedTmaBinding;
use crate::kernels::{
    CUBE_STRIPS, MatmulBinding, MatmulOutput, MatmulPartitioning, MatmulRoutine,
    MatmulRoutineProblem, MatmulTensors, cube_order_name,
};
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::StagedOperands;
use cubecl::tile::{Launcher, Scratch, StageStorage, TileTensorLaunch};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedMicrokernel, CubeStagedMicrokernelSettings, CubeStagedStore,
    MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentMicrokernel, PlaneFragmentMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel, StageLayout, StageRing};
use cubek_std::routine::{Grid, Routine};

/// `out = lhs · rhs` with every cube owning a box of the output: its units fill each stage of the
/// box, and its planes each own a tile of it, or split its contraction between them
/// ([`CubeStagedMicrokernel`]); each plane stores its own fragments.
///
/// The cubes cover the output, one batch each.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedMatmulRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedMatmulRoutineSettings {
    pub microkernel: CubeStagedMicrokernelSettings,
    pub cube_order: CubeOrder,
}

impl CubeStagedMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedMicrokernelSettings::DEFAULT,
        cube_order: CubeOrder::RowMajor,
    };

    /// The lead against a packed input ([`CubeStagedMicrokernelSettings::PACKED`]), its cubes in
    /// the grid's order.
    pub const PACKED: Self = Self {
        microkernel: CubeStagedMicrokernelSettings::PACKED,
        cube_order: CubeOrder::RowMajor,
    };

    /// One tile a cube, four planes splitting its `K`
    /// ([`CubeStagedMicrokernelSettings::SPLIT_ALONG_K`]), its cubes in the grid's order.
    pub const SPLIT_ALONG_K: Self = Self {
        microkernel: CubeStagedMicrokernelSettings::SPLIT_ALONG_K,
        cube_order: CubeOrder::RowMajor,
    };

    /// `microkernel`'s settings, its cubes in the grid's order.
    pub const fn on_grid(microkernel: CubeStagedMicrokernelSettings) -> Self {
        Self {
            microkernel,
            cube_order: CubeOrder::RowMajor,
        }
    }
}

impl CubeStagedMatmulRoutine {
    /// Boxes against a packed input several steps of `M` a plane, `(steps, planes)` as
    /// [`in_steps`](CubeStagedMicrokernelSettings::in_steps) takes them. A cube decodes every
    /// block of the rhs it stages once, for all its rows, so the boxes more planes high give that
    /// decode more rows to serve, and the box four steps wide along `N` serves each row of the lhs
    /// it stages to more columns. The last, the float product's widest box (`128 × 256` on
    /// eight planes), reads a fragment of each input for every two instructions where the
    /// `128 × 128` box on as many planes reads three for every two.
    const PACKED_BOXES: [((usize, usize), (usize, usize)); 10] = [
        ((4, 2), (2, 4)),
        ((4, 4), (2, 2)),
        ((8, 1), (1, 2)),
        ((4, 2), (1, 2)),
        ((4, 2), (2, 2)),
        ((4, 2), (4, 1)),
        ((8, 2), (4, 1)),
        ((8, 1), (2, 2)),
        ((8, 1), (4, 2)),
        ((4, 4), (2, 4)),
    ];

    /// Boxes against a packed input with the other read where it lies, `(steps, planes)` as
    /// [`in_steps`](CubeStagedMicrokernelSettings::in_steps) takes them. Each plane loads its own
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

    /// The rings the boxes reading the other input where it lies race: one stage, and one
    /// stage with each step's unstaged input loaded a step ahead of its contraction. The lead
    /// gains on some boxes and loses on others ([`Prefetch::StepAhead`](cubecl::tile::stage::Prefetch::StepAhead)),
    /// so neither is chosen ahead of a measurement.
    const PACKED_IN_PLACE_RINGS: [StageRing; 2] = [StageRing::SINGLE, StageRing::SINGLE_STEP_AHEAD];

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

    /// Boxes against a packed input staged as it is stored, which the copy engine's routine races
    /// on a device with a copy engine
    /// ([`CubeStagedAsyncCopyMatmulRoutine`](crate::kernels::CubeStagedAsyncCopyMatmulRoutine)),
    /// and the units elsewhere.
    pub(crate) const STORED: [CubeStagedMicrokernelSettings; 3] = [
        CubeStagedMicrokernelSettings::stored((4, 4, 4), (1, 4), StageRing::TRIPLE),
        CubeStagedMicrokernelSettings::stored((2, 4, 4), (2, 2), StageRing::TRIPLE),
        CubeStagedMicrokernelSettings::stored((4, 2, 4), (1, 8), StageRing::DOUBLE),
    ];

    /// The float product's widest box against a packed input its stages hold as it is stored, its
    /// planes decoding it as each fragment loads: four by four fragments on each of two by four
    /// planes, `128 × 256` where a fragment is `16 × 16`, writing their own tiles, two stages with
    /// the next held in registers, as the float box that leads on an R9700 holds them, and one
    /// stage so. Each fragment is one, two or four of the decoding instruction's steps of `K`
    /// deep. A stage holds the rhs's codes at a quarter of the bytes the decoded stage takes, so
    /// two of them fit where two decoded stages do not.
    pub(crate) const STORED_WIDEST: [CubeStagedMicrokernelSettings; 5] = [
        Self::stored_widest(2, StageRing::DOUBLE_THROUGH_REGISTERS),
        Self::stored_widest(4, StageRing::DOUBLE_THROUGH_REGISTERS),
        Self::stored_widest(1, StageRing::DOUBLE_THROUGH_REGISTERS),
        Self::stored_widest(2, StageRing::SINGLE_THROUGH_REGISTERS),
        Self::stored_widest(4, StageRing::SINGLE_THROUGH_REGISTERS),
    ];

    /// Boxes against a packed input staged as it is stored whose planes hold more fragments along
    /// `m` than along `n`. A plane decodes each fragment of the rhs it loads once and contracts it
    /// against each of its fragments along `m`, so eight by two fragments decode half of what the
    /// widest box's four by four decode an instruction, for twice its loads of the lhs. On one by
    /// eight planes they are the widest box's `128 × 256`, its rhs decoded once a cube, two stages
    /// with the next held in registers and one; on one by four `128 × 128`; on two by four
    /// `256 × 128`. On an R9700 at 512 rows of an NVFP4 weight, one by four is the fastest NVFP4
    /// box; one fragment deep, or sixteen by one, decodes less but loads the lhs too often to
    /// gain.
    pub(crate) const STORED_TALL: [CubeStagedMicrokernelSettings; 4] = [
        Self::stored_draining((8, 2, 2), (1, 8), StageRing::DOUBLE_THROUGH_REGISTERS),
        Self::stored_draining((8, 2, 2), (1, 8), StageRing::SINGLE_THROUGH_REGISTERS),
        Self::stored_draining((8, 2, 2), (1, 4), StageRing::DOUBLE_THROUGH_REGISTERS),
        Self::stored_draining((8, 2, 2), (2, 4), StageRing::DOUBLE_THROUGH_REGISTERS),
    ];

    /// The decoded stages of the widest box one step of `K` deep, two of them with the next held
    /// in registers: a stage decoded to 16 bits at a scale block of `K` fits twice where two
    /// steps do not.
    pub(crate) const DECODED_WIDEST_ONE_STEP: [CubeStagedMicrokernelSettings; 2] = [
        CubeStagedMicrokernelSettings::in_steps(
            (4, 4),
            (2, 4),
            StageRing::DOUBLE_THROUGH_REGISTERS,
        ),
        CubeStagedMicrokernelSettings::in_steps((4, 4), (2, 4), StageRing::DOUBLE),
    ];

    /// [`STORED_WIDEST`](Self::STORED_WIDEST)'s box, its fragments `depth` steps deep, its stages
    /// held in `ring`, each plane draining its fragments straight to the output.
    const fn stored_widest(depth: usize, ring: StageRing) -> CubeStagedMicrokernelSettings {
        Self::stored_draining((4, 4, depth), (2, 4), ring)
    }

    /// A box staged as stored ([`CubeStagedMicrokernelSettings::stored`]), each plane draining
    /// its fragments straight to the output.
    const fn stored_draining(
        fragments: (usize, usize, usize),
        planes: (usize, usize),
        ring: StageRing,
    ) -> CubeStagedMicrokernelSettings {
        CubeStagedMicrokernelSettings {
            scratch: Scratch::None,
            ..CubeStagedMicrokernelSettings::stored(fragments, planes, ring)
        }
    }

    /// The steps of `K` a stage decoding a packed input holds, each a step of the inputs' finest
    /// reads, which the stage then reads as widely as it holds whole: four, which over byte scales
    /// is a word of them, NVFP4's 64 of `K` and MXFP4's 128; and two, which on an RTX PRO 6000
    /// gave MXFP4's boxes with a second stage in flight room in shared memory at 64 of `K`, its
    /// 27B down projection at 512 rows then running as fast as NVFP4's (672 against 674 µs), where
    /// one block a stage lost a fifth to the barriers between twice as many stages. Tunables:
    /// each is raced, the first a caller that measures nothing takes.
    pub const PACKED_STAGE_STEPS: [usize; 2] = [4, 2];

    /// The settings a product of a handful of rows against a packed input races: one step of `M`
    /// and `N` a plane, on one, two or four planes along `N`, split four or eight ways along `K`,
    /// one stage at a time or three in flight. Measured on Qwen3-4B's projections at one to sixteen
    /// rows on an RTX PRO 6000: these were the fastest of every box, split and ring tried. The
    /// first, one plane split four ways one stage at a time, is the lead a caller that measures
    /// nothing takes. Its cubes in the grid's order.
    pub fn packed_one_step_settings(&self) -> Vec<CubeStagedMatmulRoutineSettings> {
        let mut settings = Vec::new();
        for ring in [StageRing::SINGLE, StageRing::TRIPLE] {
            for (steps, planes) in Self::PACKED_ONE_STEP_BOXES {
                for along_k in Self::PACKED_ONE_STEP_PLANES_ALONG_K {
                    settings.push(CubeStagedMatmulRoutineSettings::on_grid(
                        CubeStagedMicrokernelSettings::in_steps(steps, planes, ring)
                            .split_along_k(along_k)
                            .stage_steps(Self::PACKED_STAGE_STEPS[0]),
                    ));
                }
            }
        }
        settings
    }

    /// The settings a grouped product against a packed input races beside
    /// [`packed_settings`](Self::packed_settings): the group boxes, one stage at a time. Its cubes in
    /// the grid's order.
    pub fn packed_group_settings(&self) -> Vec<CubeStagedMatmulRoutineSettings> {
        Self::PACKED_GROUP_BOXES
            .map(|(steps, planes)| {
                CubeStagedMatmulRoutineSettings::on_grid(
                    CubeStagedMicrokernelSettings::in_steps(steps, planes, StageRing::SINGLE)
                        .stage_steps(Self::PACKED_STAGE_STEPS[0]),
                )
            })
            .to_vec()
    }

    /// The settings a product against a packed input races on `hw`: the lead, the boxes several
    /// steps tall the float routine races, one stage at a time, with a second in flight, one
    /// stage with the next held in registers while it is contracted, and two stages with the next
    /// held in registers, which meet once a stage as the float product's widest box does, each
    /// at every count of steps of `K` a stage holds ([`PACKED_STAGE_STEPS`](Self::PACKED_STAGE_STEPS)),
    /// then the one-step boxes ([`packed_one_step_settings`](Self::packed_one_step_settings)), all
    /// with their cubes in the grid's order. Then, on a device without a copy engine, the boxes
    /// staged as stored ([`STORED`](Self::STORED)) and, where its planes also decode a packed rhs
    /// as their fragments load ([`PlaneFragmentMicrokernel::decodes_on`]), the widest and tall
    /// boxes staged so ([`STORED_WIDEST`](Self::STORED_WIDEST),
    /// [`STORED_TALL`](Self::STORED_TALL)) and the decoded widest box beside them
    /// ([`DECODED_WIDEST_ONE_STEP`](Self::DECODED_WIDEST_ONE_STEP)). Last, on a device whose units load the 8-bit values they contract
    /// themselves, the boxes that read the lhs where it lies
    /// ([`PACKED_IN_PLACE_BOXES`](Self::PACKED_IN_PLACE_BOXES)), one stage at a time, the unstaged
    /// input loaded as it is contracted or a step ahead ([`PACKED_IN_PLACE_RINGS`](Self::PACKED_IN_PLACE_RINGS)), at every
    /// count of steps, in the grid's order and in strips along `M` ([`CUBE_STRIPS`]): cubes that run
    /// together then share the lhs's rows.
    ///
    /// The instruction is the tile layer's, `cmma` for a sum written out: on an L4 the `mma`
    /// transport's boxes lead `cmma`'s on Qwen3-4B's down projection by a few percent, and lose a
    /// third once the projection's residual add is fused into its store, which its fragments
    /// drain into cell by cell.
    ///
    /// A step of `K` is planned on the inputs' finest reads, one scale block where scales are
    /// bytes ([`CubeStagedMicrokernel::planned`](cubek_microkernel::matmul::cube::CubeStagedMicrokernel::planned)).
    pub fn packed_settings(&self, hw: &Hardware) -> Vec<CubeStagedMatmulRoutineSettings> {
        let boxed = [
            StageRing::SINGLE,
            StageRing::DOUBLE,
            StageRing::SINGLE_THROUGH_REGISTERS,
            StageRing::DOUBLE_THROUGH_REGISTERS,
        ]
        .into_iter()
        .flat_map(|ring| {
            Self::PACKED_BOXES
                .map(|(steps, planes)| CubeStagedMicrokernelSettings::in_steps(steps, planes, ring))
        })
        .flat_map(|settings| Self::PACKED_STAGE_STEPS.map(|steps| settings.stage_steps(steps)));
        let one_step = self
            .packed_one_step_settings()
            .into_iter()
            .map(|settings| settings.microkernel);
        let decodes = PlaneFragmentMicrokernel::decodes_on(hw);
        let widest = Self::STORED_WIDEST
            .into_iter()
            .chain(Self::STORED_TALL)
            .chain(Self::DECODED_WIDEST_ONE_STEP)
            .filter(|_| decodes);
        let stored = Self::STORED
            .into_iter()
            .chain(widest)
            .filter(|_| !hw.unit_async_copy());
        let mut staged = vec![CubeStagedMicrokernelSettings::PACKED];
        for candidate in boxed.chain(one_step).chain(stored) {
            if !staged.contains(&candidate) {
                staged.push(candidate);
            }
        }
        let [along_m, _] = CUBE_STRIPS;
        let lhs_in_place = Self::PACKED_IN_PLACE_BOXES
            .into_iter()
            .flat_map(|(steps, planes)| {
                Self::PACKED_IN_PLACE_RINGS.map(|ring| {
                    CubeStagedMicrokernelSettings::in_steps(steps, planes, ring)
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
        staged
            .into_iter()
            .map(CubeStagedMatmulRoutineSettings::on_grid)
            .chain(lhs_in_place)
            .collect()
    }
}

impl core::fmt::Display for CubeStagedMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-matmul {}{}",
            self.microkernel,
            cube_order_name(self.cube_order)
        )
    }
}

impl Routine for CubeStagedMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeStagedMicrokernel;
    type Settings = CubeStagedMatmulRoutineSettings;
    type Blueprint = CubeStagedMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Its microkernel's settings ([`CubeStagedMicrokernel::settings`]), its cubes in the grid's
    /// order. Then its own knob around the
    /// boxes it suits: the default, the default's grid on two by two planes with its stage's rows
    /// in order, and the planes splitting `K`, in strips.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let [along_m, _] = CUBE_STRIPS;
        let on_grid = CubeStagedMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self::Settings {
                microkernel,
                cube_order: CubeOrder::RowMajor,
            });
        let rows_in_order_on_2x2 = CubeStagedMicrokernelSettings {
            stage_layout: StageLayout::Blocks,
            ..CubeStagedMicrokernelSettings::boxed(
                PlaneFragmentMicrokernelSettings::DEFAULT,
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
        on_grid.chain(in_strips).collect()
    }

    fn vectorize(
        microkernel: &CubeStagedMicrokernel,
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
    /// problem's space or, against packed inputs, its block-split space, its stages filled by its
    /// units and its fragments stored by its planes (`CubeStagedPlacement`).
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        // The problem its microkernel plans on, every packed input read as it reads it.
        let (read, picked) = CubeStagedPlacement::planned(
            hw,
            problem,
            &settings.microkernel,
            CubeStagedFill::BY_UNITS,
            CubeStagedStore::Fragments,
        )?;
        CubeStagedPlacement::new(
            hw,
            &read,
            &settings.microkernel,
            settings.cube_order,
            CubeStagedFill::BY_UNITS,
            CubeStagedStore::Fragments,
            picked,
        )?
        .prepare(hw)
    }
}

impl MatmulRoutine<CubeStagedMicrokernel, StageStorage> for CubeStagedMatmulRoutine {
    /// A cube owns a box of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = CubeStagedTmaBinding;

    fn bind_extras<Out: MatmulOutput>(
        &self,
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &CubeStagedMatmulRoutineBlueprint,
    ) -> Result<CubeStagedTmaBinding, Decline> {
        base::bind_extras(tensors, launcher, blueprint)
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        &self,
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        tma: CubeStagedTmaBinding,
        blueprint: CubeStagedMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        base::dispatch::<O, Out>(tensors, binding, tma, blueprint, grid)
    }
}
