use core::num::NonZeroUsize;
use cubecl::tile::{
    Dimension, Levels, Partitioning, Space,
    space::{ComputeScope, Coverage, UnitCube},
};
use cubek_microkernel::dual_contract::{B, G, KV, Q, S};

/// How a routine of this kind places its microkernel's work items over a problem: cubes for
/// every box of queries and heads of the group, one batch and key head each, and inside the
/// cube's box the levels the routine and its microkernel state.
///
/// A box's rows are its cube's from loading to writing, and its cube walks the whole of `S`
/// alone, but where several cubes share every box: each then walks its own run of `S`, its steps
/// taken in turns with the others', and the cubes take turns at the box's rows to merge them.
/// Over a cache of pages, the walk takes a page at a time, the steps inside it, and cubes sharing
/// a box take the pages in turns.
///
/// Or, for a routine whose units share nothing, a unit of the launch for every box
/// ([`over_units`](Self::over_units)).
///
/// Every value it answers is computed once, as it is built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionPartitioning {
    partitioning: Partitioning,
    /// The partitioning a kernel compiles against ([`kernel`](Self::kernel)).
    kernel: Partitioning,
    /// The box one cube covers, its `S` a cube's run of the walk where several share a box.
    cube_space: Space,
    /// The box one step of the walk through `S` covers, where the cubes walk `S`.
    stage: Option<Space>,
    cubes_along_keys: NonZeroUsize,
    line_boxes: usize,
    cubes: usize,
    split_count: usize,
}

/// How the cubes of one batch and key head share the walk through `S`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyCubes {
    /// This many cubes share every box, each on its own run of `S`.
    EveryBox(NonZeroUsize),
    /// This many cubes share the line of every box's steps laid end to end.
    Line(NonZeroUsize),
}

/// The order a launch's cubes take the boxes of queries in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueryOrder {
    /// The first box of queries to the first cube launched.
    InOrder,
    /// The last box of queries to the first cube launched: where a later box sees more keys, as
    /// under a causal mask, the heaviest boxes start first and the light ones fill in behind them.
    LastFirst,
}

impl core::fmt::Display for QueryOrder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InOrder => Ok(()),
            Self::LastFirst => write!(f, " queries=last_first"),
        }
    }
}

impl AttentionPartitioning {
    /// One cube a box of rows: the count every routine but the hypercube's distributes.
    pub const ONE_CUBE_A_BOX: NonZeroUsize = NonZeroUsize::MIN;

    /// `space`, every dimension of the problem, partitioned with `step` the levels inside one step
    /// of the walk through `S`, and `cubes_along_keys` cubes sharing every box
    /// ([`ONE_CUBE_A_BOX`](Self::ONE_CUBE_A_BOX) for a box to itself), each taking a run of the
    /// walk (the tile DSL's [`Levels::across`]), the boxes of queries taken in `queries` order.
    /// With `page_steps`, the walk takes a page of that many steps at a time.
    ///
    /// The count is the one asked for, whatever the keys: it is part of what a kernel compiles,
    /// and the keys are the launch's, any length a cache holds. A buffer of fewer steps than the
    /// cubes leaves the cubes past them nothing to walk, as a short attended prefix does: they
    /// leave an empty partial the merge reads. The cubes take the walk's steps, or pages, in turns
    /// ([`Levels::interleaved`]), so the attended keys, a prefix of the buffers', are spread over
    /// every cube with a step or page of them: contiguous runs would leave the cubes past the
    /// prefix with nothing to walk. Where the count does not divide them, the trailing cubes take
    /// one fewer, or none.
    pub fn new(
        space: Space,
        step: Levels,
        page_steps: Option<NonZeroUsize>,
        cubes_along_keys: NonZeroUsize,
        queries: QueryOrder,
    ) -> Self {
        let walked = Self::paged(step, page_steps);
        // A box to its cube walks the whole of `S`; cubes sharing a box each take a run of it.
        let shared = match cubes_along_keys.get() {
            1 => None,
            cubes => Some(cubes),
        };
        let levels = match shared {
            // Each sequence and key head is a level of its own: a run of the sequence's queries
            // is placed there, and the cubes below cut it in boxes.
            None => Self::ordered(walked.walk_every(&[S]).cubes(&[Q, G]), queries).cubes(&[B, KV]),
            // Cubes sharing a box hold the grid's `Z` for their keys: the sequences ride it too.
            Some(cubes) => Self::ordered(
                walked.cubes(&[Q, G, S]).across(S, cubes).interleaved(S),
                queries,
            )
            .batches(&[B, KV]),
        }
        .build();
        let keys = space.extent(S);
        let partitioning = Partitioning::new(space, levels);
        let cube_space = Self::cube_space_for_run(&partitioning, keys, shared);
        let walks = match (shared, page_steps) {
            // The cube level steps `S` itself, a run each: its tile is one step.
            (Some(_), None) => Stage::CubeTile,
            // A cube walks the pages, then the steps inside each.
            (None, Some(_)) => Stage::Walk(1),
            // The cube's own tile, a page where cubes take pages in turns, is walked in steps.
            (_, _) => Stage::Walk(0),
        };
        Self::computed(
            partitioning,
            cube_space,
            walks,
            KeyCubes::EveryBox(cubes_along_keys),
        )
    }

    /// As [`new`](Self::new) with `cubes_along_keys > 1`, placing `[B, KV, G]` in its own outer
    /// cube level above `[Q, S]` so end-to-end query runs indexed by `B` are placed whole before
    /// the inner cube level cuts `Q` into boxes.
    pub fn split_keys_packed_queries(
        space: Space,
        step: Levels,
        page_steps: Option<NonZeroUsize>,
        cubes_along_keys: NonZeroUsize,
        queries: QueryOrder,
    ) -> Self {
        let walked = Self::paged(step, page_steps);
        let cubes = cubes_along_keys.get();
        let levels = Self::ordered(
            walked.cubes(&[Q, S]).across(S, cubes).interleaved(S),
            queries,
        )
        .cubes(&[B, KV, G])
        .build();
        let keys = space.extent(S);
        let partitioning = Partitioning::new(space, levels);
        let cube_space = Self::cube_space_for_run(&partitioning, keys, Some(cubes));
        let walks = match page_steps {
            None => Stage::CubeTile,
            Some(_) => Stage::Walk(0),
        };
        Self::computed(
            partitioning,
            cube_space,
            walks,
            KeyCubes::EveryBox(cubes_along_keys),
        )
    }

    /// As [`new`](Self::new) with one cube per box, placing `KV` alone on `Z` and walking `B` at
    /// the outermost level so each compact cube routes its own `(B, Q)` tile while `Partitioning`
    /// owns `G` and `KV`.
    pub fn compact_packed_queries(
        space: Space,
        step: Levels,
        page_steps: Option<NonZeroUsize>,
        queries: QueryOrder,
    ) -> Self {
        let cubes = Self::ordered(
            Self::paged(step, page_steps)
                .walk_every(&[S])
                .cubes(&[Q, G]),
            queries,
        );
        let partitioning = Partitioning::new(space, cubes.cubes(&[KV]).walk_every(&[B]).build());
        let cube_space = partitioning.box_of(ComputeScope::Cube);
        let walks = match page_steps {
            Some(_) => Stage::Walk(1),
            None => Stage::Walk(0),
        };
        Self::computed(
            partitioning,
            cube_space,
            walks,
            KeyCubes::EveryBox(Self::ONE_CUBE_A_BOX),
        )
    }

    /// `space`, every dimension of the problem, partitioned with `step` the levels inside one step
    /// of the walk through `S`, every box of queries and heads holding the whole of `S`, and the
    /// steps of each batch and key head's boxes laid end to end and shared by `cubes` cubes, each
    /// taking a run that may start inside one box and end inside the next (the tile DSL's
    /// [`Levels::shared_by`]): every cube walks as many steps as any other, however the boxes
    /// divide them.
    ///
    /// # Assumptions
    ///
    /// `space` holds at least one box: every extent but the keys' is at least one.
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
            Stage::Walk(0),
            KeyCubes::Line(cubes),
        )
    }

    /// `space`, every dimension of the problem, partitioned with `inside` a unit's box, every box
    /// of queries and heads a unit of the launch's, one batch and key head each, the units taking
    /// them in row order, the queries fastest, grouped in cubes of `cube`. A cube's box is the
    /// units it holds, laid along the queries.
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
            Stage::Walk(0),
            KeyCubes::EveryBox(Self::ONE_CUBE_A_BOX),
        )
    }

    /// The box one cube covers: its queries of its heads, all of `D` and `DV`, and all of `S`, or
    /// its run of it where several cubes share the box.
    pub fn cube_space(&self) -> &Space {
        &self.cube_space
    }

    /// Cubes sharing every box of rows, each on its own run of `S`.
    pub fn cubes_along_keys(&self) -> NonZeroUsize {
        self.cubes_along_keys
    }

    /// The box one step of the walk through `S` covers: what a staged routine stages at once.
    ///
    /// # Panics
    ///
    /// A partitioning whose cubes walk no `S`, alone or in runs.
    pub fn stage(&self) -> &Space {
        self.stage
            .as_ref()
            .expect("the partitioning should walk S inside its cubes")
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

    /// Cubes one batch and key head of the problem spawns: one for every box of queries and
    /// heads, times the cubes sharing each, or the cubes sharing the line of its boxes' steps.
    pub fn cubes(&self) -> usize {
        self.cubes
    }

    /// Boxes of queries and heads of every batch and key head of the problem.
    pub fn line_boxes(&self) -> usize {
        self.line_boxes
    }

    /// Runs of the keys that share one box's rows, each leaving its partial in a slot of its own:
    /// the cubes sharing every box, or, where the cubes share the line of every box's steps, as
    /// many as can end inside one box, rounded up to a power of two so problems of nearby sizes
    /// compile one kernel. A run holds at least `line_boxes / cubes` boxes' steps, so at most
    /// `cubes / line_boxes` runs fit inside one box, and one more ends in it; a slot past the runs
    /// a box holds is written and read by none.
    pub fn split_count(&self) -> usize {
        self.split_count
    }

    /// The partitioning a kernel compiles against: every extent a launch varies (the batches, the
    /// key heads, the queries and the keys) left to the launch, and the group and the dims a row
    /// spans compiled in, which a row's registers and fragments are sized by.
    pub fn kernel(&self) -> &Partitioning {
        &self.kernel
    }

    /// The tile DSL's partitioning, for what it reads of it: the launch and the binding.
    pub fn as_tile(&self) -> &Partitioning {
        &self.partitioning
    }
}

/// Which box of the partitioning's walk through `S` one step covers.
#[derive(Debug, Clone, Copy)]
enum Stage {
    /// The cube level's own tile, where it steps `S` itself.
    CubeTile,
    /// The tile of the walk through `S` inside a cube past this many such walks.
    Walk(usize),
}

impl AttentionPartitioning {
    /// `partitioning`, whose cubes each cover `cube_space` and share the keys as `key_cubes`
    /// says, with every value it answers computed: its stage the box `walks` names.
    fn computed(
        partitioning: Partitioning,
        cube_space: Space,
        walks: Stage,
        key_cubes: KeyCubes,
    ) -> Self {
        let stage = match walks {
            Stage::CubeTile => Some(partitioning.box_of(ComputeScope::Cube)),
            Stage::Walk(outer) => Self::walk_inside_cube(&partitioning, &cube_space, outer),
        };
        let space = partitioning.space();
        let along = |dimension| {
            space
                .extent(dimension)
                .div_ceil(cube_space.extent(dimension))
        };
        let boxes = along(Q) * along(G);
        let line_boxes = space.extent(B) * space.extent(KV) * boxes;
        let (cubes_along_keys, cubes, split_count) = match key_cubes {
            KeyCubes::EveryBox(cubes) => (cubes, boxes * cubes.get(), cubes.get()),
            KeyCubes::Line(cubes) => (
                Self::ONE_CUBE_A_BOX,
                cubes.get(),
                (cubes.get().div_ceil(line_boxes) + 1).next_power_of_two(),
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
            cubes_along_keys,
            line_boxes,
            cubes,
            split_count,
        }
    }

    /// The box one cube covers when `shared` cubes share every box along `S`, or the cube's own
    /// tile when `None`: where cubes share a box, the cube level's own tile is one step of `S`,
    /// or one page, distributed in runs, so the box states the run as long as the longest cube's.
    fn cube_space_for_run(
        partitioning: &Partitioning,
        keys: usize,
        shared: Option<usize>,
    ) -> Space {
        let tile = partitioning.box_of(ComputeScope::Cube);
        let run = match shared {
            None => tile.extent(S),
            Some(cubes) => keys.div_ceil(tile.extent(S)).max(1).div_ceil(cubes) * tile.extent(S),
        };
        Space::new(
            &tile
                .extents()
                .map(|(dimension, extent)| (dimension, if dimension == S { run } else { extent }))
                .collect::<Vec<_>>(),
        )
    }

    /// `step` walking pages of `page_steps` steps, where there are pages.
    fn paged(step: Levels, page_steps: Option<NonZeroUsize>) -> Levels {
        match page_steps {
            Some(steps) => step.walk(&[(S, steps.get())]),
            None => step,
        }
    }

    /// `cubes` taking the boxes of queries in `queries` order.
    fn ordered(cubes: Levels, queries: QueryOrder) -> Levels {
        match queries {
            QueryOrder::InOrder => cubes,
            QueryOrder::LastFirst => cubes.reversed(Q),
        }
    }

    /// The tile of the walk through `S` inside a cube of `partitioning`, which covers
    /// `cube_space`, past `outer` such walks; none where the cubes walk no `S`.
    fn walk_inside_cube(
        partitioning: &Partitioning,
        cube_space: &Space,
        outer: usize,
    ) -> Option<Space> {
        // Where the planes or units span the launch, the levels inside the outermost cut a plane's
        // or a unit's box.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::AttentionRoutineProblem;
    use cubecl::ir::{ElemType, FloatKind};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// 132 cubes sharing the line of a decode step's boxes, of eight queries and one head each:
    /// one batch's 32 boxes, 4096 keys apiece, and 200 batches' 6400.
    fn shared(batch: usize) -> AttentionPartitioning {
        let problem = AttentionRoutineProblem::dense((batch, 32, 8), (1, 4096), (128, 128), F16);
        let step = Levels::leaf(&[(S, 32), (Q, 8), (G, 1)]);
        AttentionPartitioning::shared(problem.space(), step, NonZeroUsize::new(132).unwrap())
    }

    /// Where the cubes outnumber the boxes, the runs that can end in one box, `132 / 32` and one
    /// more, round up to a power of two, past them and within twice the cubes.
    #[test]
    fn the_slots_of_a_few_boxes_round_up_to_a_power_of_two() {
        let partitioning = shared(1);

        let slots = partitioning.split_count();
        assert!(slots.is_power_of_two(), "{slots}");
        assert!(
            (132usize.div_ceil(32) + 1..=2 * 132).contains(&slots),
            "{slots}"
        );
    }

    /// Where the boxes outnumber the cubes, a box holds at most two runs' parts: two slots.
    #[test]
    fn the_slots_of_more_boxes_than_cubes_are_two() {
        assert_eq!(shared(200).split_count(), 2);
    }

    #[test]
    fn split_keys_packed_queries_unpaged_distributes_steps_across_cubes() {
        let problem = AttentionRoutineProblem::dense((2, 4, 2), (16, 1024), (128, 128), F16);
        let step = Levels::leaf(&[(S, 32), (Q, 8), (G, 1)]);
        let cubes = NonZeroUsize::new(4).unwrap();
        let partitioning = AttentionPartitioning::split_keys_packed_queries(
            problem.space(),
            step,
            None,
            cubes,
            QueryOrder::InOrder,
        );

        assert_eq!(partitioning.stage().extent(S), 32);
        assert_eq!(partitioning.cube_space().extent(S), 256);
        assert_eq!(partitioning.cubes_along_keys(), cubes);
        assert_eq!(partitioning.split_count(), 4);
    }

    #[test]
    fn split_keys_packed_queries_paged_walks_steps_inside_pages() {
        let problem = AttentionRoutineProblem::dense((2, 4, 2), (16, 1024), (128, 128), F16);
        let step = Levels::leaf(&[(S, 32), (Q, 8), (G, 1)]);
        let page_steps = NonZeroUsize::new(4).unwrap();
        let cubes = NonZeroUsize::new(4).unwrap();
        let partitioning = AttentionPartitioning::split_keys_packed_queries(
            problem.space(),
            step,
            Some(page_steps),
            cubes,
            QueryOrder::LastFirst,
        );

        assert_eq!(partitioning.stage().extent(S), 32);
        assert_eq!(partitioning.cube_space().extent(S), 256);
        assert_eq!(partitioning.cubes_along_keys(), cubes);
        assert_eq!(partitioning.split_count(), 4);
    }
}
