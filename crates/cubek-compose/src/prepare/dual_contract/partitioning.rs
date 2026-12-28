//! Partitioning layouts for unit, cube, and hypercube forward dual-contraction launches
//! ([`DualContractPartitioning`]).

use core::num::NonZeroUsize;

use cubecl::tile::space::{ComputeScope, Coverage, UnitCube};
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubek_microkernel::dual_contract::{B, G, KV, Q, S};

use crate::settings::DualContractRowOrder;

/// Partitioning of a forward dual-contraction coordinate space across units, cubes, or
/// cooperating hypercube splits along `S`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualContractPartitioning {
    partitioning: Partitioning,
    kernel: Partitioning,
    cube_space: Space,
    stage: Option<Space>,
    cubes_along_steps: NonZeroUsize,
    line_boxes: usize,
    cubes: usize,
    split_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepCubes {
    EveryBox(NonZeroUsize),
    Line(NonZeroUsize),
}

#[derive(Debug, Clone, Copy)]
enum StageLevel {
    CubeTile,
    Walk(usize),
}

impl DualContractPartitioning {
    /// One cube per row box (no hypercube split along steps).
    pub const ONE_CUBE_A_BOX: NonZeroUsize = NonZeroUsize::MIN;

    /// Partitions `space` with `step` inside each step of the walk through `S`, optionally
    /// grouping `page_steps` steps per page and distributing `cubes_along_steps` cubes across `S`.
    pub fn new(
        space: Space,
        step: Levels,
        page_steps: Option<NonZeroUsize>,
        cubes_along_steps: NonZeroUsize,
        row_order: DualContractRowOrder,
    ) -> Self {
        let walked = Self::paged(step, page_steps);
        let shared = match cubes_along_steps.get() {
            1 => None,
            cubes => Some(cubes),
        };
        let levels = match shared {
            None => {
                Self::ordered(walked.walk_every(&[S]).cubes(&[Q, G]), row_order).cubes(&[B, KV])
            }
            Some(cubes) => Self::ordered(
                walked.cubes(&[Q, G, S]).across(S, cubes).interleaved(S),
                row_order,
            )
            .batches(&[B, KV]),
        }
        .build();
        let steps = space.extent(S);
        let partitioning = Partitioning::new(space, levels);
        let cube_space = Self::cube_space_for_run(&partitioning, steps, shared);
        let walks = match (shared, page_steps) {
            (Some(_), None) => StageLevel::CubeTile,
            (None, Some(_)) => StageLevel::Walk(1),
            (_, _) => StageLevel::Walk(0),
        };
        Self::computed(
            partitioning,
            cube_space,
            walks,
            StepCubes::EveryBox(cubes_along_steps),
        )
    }

    /// As [`new`](Self::new) with `cubes_along_steps > 1`, placing `[B, KV, G]` in its own outer
    /// cube level above `[Q, S]` for end-to-end ragged row runs.
    pub fn split_steps_packed_rows(
        space: Space,
        step: Levels,
        page_steps: Option<NonZeroUsize>,
        cubes_along_steps: NonZeroUsize,
        row_order: DualContractRowOrder,
    ) -> Self {
        let walked = Self::paged(step, page_steps);
        let cubes = cubes_along_steps.get();
        let levels = Self::ordered(
            walked.cubes(&[Q, S]).across(S, cubes).interleaved(S),
            row_order,
        )
        .cubes(&[B, KV, G])
        .build();
        let steps = space.extent(S);
        let partitioning = Partitioning::new(space, levels);
        let cube_space = Self::cube_space_for_run(&partitioning, steps, Some(cubes));
        let walks = match page_steps {
            None => StageLevel::CubeTile,
            Some(_) => StageLevel::Walk(0),
        };
        Self::computed(
            partitioning,
            cube_space,
            walks,
            StepCubes::EveryBox(cubes_along_steps),
        )
    }

    /// As [`new`](Self::new) with one cube per box, placing `KV` alone on `Z` and walking `B` at
    /// the outermost level for compacted `(B, Q)` tile routing.
    pub fn compact_packed_rows(
        space: Space,
        step: Levels,
        page_steps: Option<NonZeroUsize>,
        row_order: DualContractRowOrder,
    ) -> Self {
        let cubes = Self::ordered(
            Self::paged(step, page_steps)
                .walk_every(&[S])
                .cubes(&[Q, G]),
            row_order,
        );
        let partitioning = Partitioning::new(space, cubes.cubes(&[KV]).walk_every(&[B]).build());
        let cube_space = partitioning.box_of(ComputeScope::Cube);
        let walks = match page_steps {
            Some(_) => StageLevel::Walk(1),
            None => StageLevel::Walk(0),
        };
        Self::computed(
            partitioning,
            cube_space,
            walks,
            StepCubes::EveryBox(Self::ONE_CUBE_A_BOX),
        )
    }

    /// Partitions `space` for streaming hypercube execution where `cubes` share the linearized
    /// steps of all `[Q, G]` boxes across `[B, KV]`.
    pub fn shared(space: Space, step: Levels, cubes: NonZeroUsize) -> Self {
        let levels = step
            .walk_every(&[S])
            .cubes(&[Q, G])
            .shared_by(cubes.get())
            .batches(&[B, KV])
            .build();
        let partitioning = Partitioning::new(space, levels);
        let cube_space = partitioning.box_of(ComputeScope::Cube);
        Self::computed(
            partitioning,
            cube_space,
            StageLevel::Walk(0),
            StepCubes::Line(cubes),
        )
    }

    /// Partitions `space` over independent units grouped into `cube`.
    pub fn over_units(space: Space, inside: Levels, cube: UnitCube) -> Self {
        let units = cube.units();
        let partitioning =
            Partitioning::new(space, inside.launch_units(&[Q, G, B, KV], cube).build());
        let instance = partitioning.box_of(ComputeScope::Unit);
        let cube_space = Space::new(
            &instance
                .extents()
                .map(|(dimension, extent)| match dimension == Q {
                    true => (dimension, extent * units),
                    false => (dimension, extent),
                })
                .collect::<Vec<_>>(),
        );
        Self::computed(
            partitioning,
            cube_space,
            StageLevel::Walk(0),
            StepCubes::EveryBox(Self::ONE_CUBE_A_BOX),
        )
    }

    /// Box covered by one cube.
    pub fn cube_space(&self) -> &Space {
        &self.cube_space
    }

    /// Cubes sharing every row box along `S`.
    pub fn cubes_along_steps(&self) -> NonZeroUsize {
        self.cubes_along_steps
    }

    /// Box covered by one step of the walk through `S`.
    ///
    /// # Panics
    ///
    /// Panics if the partitioning has no step walk along `S`.
    pub fn stage(&self) -> &Space {
        self.stage
            .as_ref()
            .expect("dual-contraction partitioning walks S inside its cubes")
    }

    /// Innermost microkernel leaf box.
    pub fn leaf(&self) -> Space {
        self.partitioning.leaf()
    }

    /// Whether tiles overhang `dimension`.
    pub fn overhangs(&self, dimension: Dimension) -> bool {
        self.partitioning.overhangs(dimension)
    }

    /// Full concrete coordinate space.
    pub fn space(&self) -> &Space {
        self.partitioning.space()
    }

    /// Cubes spawned per batch and key-head slice (or total grid cubes when shared).
    pub fn cubes(&self) -> usize {
        self.cubes
    }

    /// Total row-group boxes across all batch and key-head slices.
    pub fn line_boxes(&self) -> usize {
        self.line_boxes
    }

    /// Partial-state slot count per row (power of two when shared across a linearized step line).
    pub fn split_count(&self) -> usize {
        self.split_count
    }

    /// Compiled partitioning with dynamic `[B, KV, Q, S]` extents.
    pub fn kernel(&self) -> &Partitioning {
        &self.kernel
    }

    /// Underlying concrete tile [`Partitioning`].
    pub fn as_tile(&self) -> &Partitioning {
        &self.partitioning
    }
}

impl DualContractPartitioning {
    fn computed(
        partitioning: Partitioning,
        cube_space: Space,
        walks: StageLevel,
        step_cubes: StepCubes,
    ) -> Self {
        let stage = match walks {
            StageLevel::CubeTile => Some(partitioning.box_of(ComputeScope::Cube)),
            StageLevel::Walk(outer) => Self::walk_inside_cube(&partitioning, &cube_space, outer),
        };
        let space = partitioning.space();
        let along = |dimension| {
            space
                .extent(dimension)
                .div_ceil(cube_space.extent(dimension))
        };
        let boxes = along(Q) * along(G);
        let line_boxes = space.extent(B) * space.extent(KV) * boxes;
        let (cubes_along_steps, cubes, split_count) = match step_cubes {
            StepCubes::EveryBox(cubes) => (cubes, boxes * cubes.get(), cubes.get()),
            StepCubes::Line(cubes) => (
                Self::ONE_CUBE_A_BOX,
                cubes.get(),
                (cubes.get().div_ceil(line_boxes.max(1)) + 1).next_power_of_two(),
            ),
        };
        let kernel = Partitioning::new(
            space.clone().with_dynamic(&[B, KV, Q, S]),
            partitioning.levels().to_vec(),
        );
        Self {
            partitioning,
            kernel,
            cube_space,
            stage,
            cubes_along_steps,
            line_boxes,
            cubes,
            split_count,
        }
    }

    fn cube_space_for_run(
        partitioning: &Partitioning,
        steps: usize,
        shared: Option<usize>,
    ) -> Space {
        let tile = partitioning.box_of(ComputeScope::Cube);
        let run = match shared {
            None => tile.extent(S),
            Some(cubes) => steps.div_ceil(tile.extent(S)).max(1).div_ceil(cubes) * tile.extent(S),
        };
        Space::new(
            &tile
                .extents()
                .map(|(dimension, extent)| (dimension, if dimension == S { run } else { extent }))
                .collect::<Vec<_>>(),
        )
    }

    fn paged(step: Levels, page_steps: Option<NonZeroUsize>) -> Levels {
        match page_steps {
            Some(steps) => step.walk(&[(S, steps.get())]),
            None => step,
        }
    }

    fn ordered(cubes: Levels, row_order: DualContractRowOrder) -> Levels {
        match row_order {
            DualContractRowOrder::InOrder => cubes,
            DualContractRowOrder::LastFirst => cubes.reversed(Q),
        }
    }

    fn walk_inside_cube(
        partitioning: &Partitioning,
        cube_space: &Space,
        outer: usize,
    ) -> Option<Space> {
        let outermost = &partitioning.levels()[0];
        let mut enclosing = match (outermost.spans_launch(), outermost.coverage().scope()) {
            (true, Some(scope)) => partitioning.box_of(scope),
            _ => cube_space.clone(),
        };
        let mut walks = partitioning.levels()[1..].iter().filter_map(|level| {
            let tile = level.child(&enclosing);
            enclosing = tile.clone();
            (level.coverage() == Coverage::Walk && level.tile(S).is_some()).then_some(tile)
        });
        walks.nth(outer)
    }
}
