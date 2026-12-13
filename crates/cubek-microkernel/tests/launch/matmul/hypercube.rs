//! The hypercube matmul microkernel on one box whose `K` its cubes share: each cube walks its run
//! of the box's stages into one sum, and the box's last arrival adds the runs' parts up.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{Decline, Grid, LastArrival, VectorRequirement, Vectorization};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{
    Launcher, Partitioning, Space, StageStorage, Tile, TileSpec, TileTensor, TileTensorLaunch,
};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::matmul::cube::{CubeStagedNeighbours, CubeStagedWindowPlacement};
use cubek_microkernel::matmul::hypercube::{
    HypercubeStagedMatmulMicrokernel, HypercubeStagedMatmulMicrokernelSettings,
    HypercubeStagedMatmulResolved,
};
use cubek_microkernel::matmul::{MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::Microkernel;

use super::{MatmulElements, MatmulLaunch, OneCube};
use crate::launch::Lines;

/// The cubes sharing the boxes' stages of `K`, laid end to end. Over [`BOXES`] boxes of one stage
/// each, two cubes hold a box whole and two walk nothing; of three, every run but one crosses from
/// one box into the next; of five, runs of three cut both boxes unevenly.
const CUBES: usize = 4;

/// The boxes of the output, side by side along `n`.
const BOXES: usize = 2;

/// One hypercube staged microkernel ready to launch on [`BOXES`] boxes, `steps` stages of `K` deep,
/// their stages shared by [`CUBES`] cubes, its operands and the boxes' slots `widths` values a
/// line.
#[derive(Debug, Clone)]
pub struct HypercubeStagedLaunch {
    pub elements: MatmulElements,
    widths: MatmulOperands<usize>,
    walk: HypercubeStagedMatmulResolved,
    storage: StageStorage,
    plane_width: u32,
    shape: [usize; 3],
    partitioning: Partitioning,
}

impl HypercubeStagedLaunch {
    /// # Errors
    ///
    /// Why the device runs none: no cube staged microkernel at `settings`, stages past its shared
    /// memory, or cubes whose stores do not reach one another within a launch.
    pub fn new(
        hw: &Hardware,
        elements: MatmulElements,
        settings: &HypercubeStagedMatmulMicrokernelSettings,
        lines: Lines,
        steps: usize,
    ) -> Result<Self, Decline> {
        if !hw.properties.features.device_memory_scope {
            return Err(Decline::Unserved {
                why: "the last arrival hands one cube's stores to another within a launch",
            });
        }
        let item = elements.work_item();
        HypercubeStagedMatmulMicrokernel::admits(&item)?;
        // A stage the fill decodes binds its input as words, which this launch's plain bindings
        // do not: the first candidate staging its inputs as they lie, as the cube's launch takes.
        let microkernel = HypercubeStagedMatmulMicrokernel::candidates(hw, &item, settings)
            .find(|candidate| candidate.cube().decoded().is_none())
            .ok_or(Decline::Unserved {
                why: "every hypercube staged candidate decodes its stages, which bind words",
            })?;
        let one_box = OneCube::new(
            microkernel.cube().statement().tiling.cubes(&[M, N]).build(),
            ComputeScope::Cube,
            steps,
        );
        // The cube walks its boxes in turn, its stages live across them, beside its windows and
        // the word its last arrival learns its count in.
        let neighbours = CubeStagedNeighbours {
            windows: CubeStagedWindowPlacement::BesideStages,
            routine_bytes: size_of::<u32>(),
        };
        let resolved = microkernel.resolve(
            hw,
            &microkernel.cube().contracted(&item),
            item.packings(),
            &one_box.cube_space(),
            neighbours,
        )?;
        if resolved.shared_memory_bytes > hw.shared_memory_budget() {
            return Err(Decline::Unserved {
                why: "the cube's stages hold more shared memory than the device has",
            });
        }
        let microkernel = resolved.microkernel;
        let one_box = OneCube::new(
            microkernel.cube().launch_tiling().cubes(&[M, N]).build(),
            ComputeScope::Cube,
            steps,
        );
        // The slots hold the sum's element at the output's width, as the routine binds them.
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&one_box.cube_space(), &mut vectorization);
        vectorization.require(VectorRequirement::Access {
            operand: MatmulOperand::Out,
            elements: hw.vector_ceiling(elements.sum),
        });
        let [m, n, k] = one_box.shape;
        let shape = [m, n * BOXES, k];
        let partitioning = Partitioning::new(
            Space::new(&[(M, shape[0]), (N, shape[1]), (K, shape[2])]),
            microkernel
                .cube()
                .launch_tiling()
                .cubes(&[M, N])
                .shared_by(CUBES)
                .build(),
        );
        Ok(Self {
            elements,
            widths: elements.widths(hw, lines, &vectorization),
            walk: resolved.walk,
            storage: resolved.storage,
            plane_width: resolved.plane_width,
            shape,
            partitioning,
        })
    }
}

impl MatmulLaunch for HypercubeStagedLaunch {
    fn elements(&self) -> MatmulElements {
        self.elements
    }

    fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Twice on the same arrival counters, first on zeros into an output of its own, then on
    /// `lhs` and `rhs` into `out`: the boxes' last arrivals must leave the counters at zero, or the
    /// second launch hands its parts on early or never.
    fn launch(
        &self,
        client: &Client,
        lhs: TensorArg,
        rhs: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let arrivals = TensorHandle::zeros(
            client,
            [self.partitioning.arrival_counters()],
            u32::elem_type_native(),
        );
        let [m, n, k] = self.shape;
        let rhs_dims = match self.rhs_layout() {
            MatmulLayout::Col => [n, k],
            _ => [k, n],
        };
        let [elements, input] = [self.elements.out, self.elements.input];
        let scratch = [([m, k], input), (rhs_dims, input), ([m, n], elements)]
            .map(|(dims, element)| TensorHandle::zeros(client, dims, element).into_arg());
        self.dispatch(client, scratch, &arrivals)?;
        self.dispatch(client, [lhs, rhs, out], &arrivals)
    }
}

impl HypercubeStagedLaunch {
    /// The kernel on `operands` (`lhs`, `rhs`, `out`), the boxes counting in at `arrivals`.
    fn dispatch(
        &self,
        client: &Client,
        operands: [TensorArg; 3],
        arrivals: &TensorHandle,
    ) -> Result<(), Decline> {
        let partitioning = &self.partitioning;
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        let launcher = Launcher::new(client, partitioning.clone(), partitioning.space(), grid)?;
        let [lhs, rhs, out] =
            self.elements
                .bound(&launcher, operands, self.rhs_layout(), self.widths);
        let slots = TensorHandle::empty(
            client,
            partitioning.arrival_slots(&[M, N]),
            self.elements.sum,
        );
        let slots = TileTensorLaunch::new(
            slots.into_arg(),
            self.elements.sum,
            self.widths.out,
            TileSpec::direct(&[M, N]),
        );
        // SAFETY: every operand is bound through the launcher at the problem's own extents, the
        // kernel indexes no buffer but through its tiles and the arrival counter of each box, which
        // holds zero; its shared memory is its stages.
        unsafe {
            hypercube_staged_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                self.widths.out,
                lhs,
                rhs,
                out,
                slots,
                arrivals.clone().into_arg().into_buffer_arg(),
                launcher.partitioning_arg(),
                self.walk,
                self.storage.clone(),
                [self.elements.sum, self.elements.input],
            );
        }
        Ok(())
    }
}

/// Every cube walking its run of the box's stages, handing its sum on through the box's last
/// arrival.
///
/// # Operand Leaves
///
/// - `lhs`: float tile tensor bound through `partitioning`.
/// - `rhs`: float tile tensor bound through `partitioning`.
/// - `out`: tile tensor bound through `partitioning` at vector width `VO`, written once by each
///   box's last arrival; must not alias `lhs`, `rhs` or `slots`.
/// - `slots`: tile tensor of `EA` holding one part of each box for each cube sharing it.
/// - `arrivals`: one zeroed counter for each box, which every cube sharing it adds one to.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn hypercube_staged_kernel<EA: Numeric, EL: Numeric, VO: Size>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    slots: &mut TileTensor<'_>,
    arrivals: &[Atomic<u32>],
    partitioning: Partitioning,
    #[comptime] walk: HypercubeStagedMatmulResolved,
    #[comptime] storage: StageStorage,
    #[define(EA, EL)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let c = out.tile_mut(&partitioning);
    let stages = comptime!(partitioning.levels()[1].clone());
    let portion = partitioning.walk().portion(stages.clone());
    for i in 0..portion.touched() {
        let tile = portion.region(i);
        let (from, steps) = portion.nth_steps(i);
        let merge: LastArrival<'_> = slots.last_arrival::<VO>(&partitioning, &portion, i, arrivals);
        walk.runtime().matmul::<EA, Tile>(
            tile.over(&stages).range(from, steps),
            &a.at(&tile),
            &b.at(&tile),
            merge,
            &c,
            storage.clone(),
        );
    }
}
