//! Partitioning layouts for unit, cube, and hypercube forward dual-contraction launches
//! ([`DualContractPartitioning`]).

use core::num::NonZeroUsize;

use cubecl::tile::space::{ComputeScope, Coverage, UnitCube};
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubek_microkernel::dual_contract::{B, G, KV, Q, S};

use crate::prepare::extract::StageExtractor;
use crate::settings::DualContractRowOrder;

/// Partitioning of a forward dual-contraction coordinate space across units, cubes, or
/// cooperating hypercube splits along `S`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualContractPartitioning {
    /// Underlying concrete tile partitioning.
    pub partitioning: Partitioning,
    /// Compiled partitioning with dynamic `[B, KV, Q, S]` extents.
    pub kernel: Partitioning,
    /// Box covered by one cube.
    pub cube_space: Space,
    /// Box covered by one step of the walk through `S`.
    pub stage: Space,
    /// Cubes sharing every row box along `S`.
    pub cubes_along_steps_count: NonZeroUsize,
    /// Total row-group boxes across all batch and key-head slices.
    pub line_box_count: usize,
    /// Cubes spawned per batch and key-head slice (or total grid cubes when shared).
    pub cube_count: usize,
    /// Partial-state slot count per row (power of two when shared across a linearized step line).
    pub split_count: usize,
}

impl DualContractPartitioning {
    /// Partitions `space` with one cube per row box, optionally grouping `page_steps` steps per
    /// page and placing `KV` alone on `Z` for compacted `(B, Q)` tile routing.
    pub fn cube(
        space: Space,
        step: Levels,
        page_steps: Option<NonZeroUsize>,
        row_order: DualContractRowOrder,
        compact_packed_rows: bool,
    ) -> Self {
        let cubes = Self::ordered(
            Self::paged(step, page_steps)
                .walk_every(&[S])
                .cubes(&[Q, G]),
            row_order,
        );
        let levels = match compact_packed_rows {
            false => cubes.cubes(&[B, KV]),
            true => cubes.cubes(&[KV]).walk_every(&[B]),
        }
        .build();
        let partitioning = Partitioning::new(space, levels);
        let cube_space = partitioning.box_of(ComputeScope::Cube);
        let walk_outer = Some(usize::from(page_steps.is_some()));
        Self::computed(
            partitioning,
            cube_space,
            walk_outer,
            NonZeroUsize::MIN,
            None,
        )
    }

    /// Partitions `space` distributing `cubes_along_steps_count` cubes across `S`, optionally
    /// placing `[B, KV, G]` in its own outer cube level above `[Q, S]` for end-to-end ragged row
    /// runs.
    pub fn split_steps(
        space: Space,
        step: Levels,
        page_steps: Option<NonZeroUsize>,
        cubes_along_steps_count: NonZeroUsize,
        row_order: DualContractRowOrder,
        packed_rows: bool,
    ) -> Self {
        let walked = Self::paged(step, page_steps);
        let cubes = cubes_along_steps_count.get();
        let levels = match packed_rows {
            true => Self::ordered(
                walked.cubes(&[Q, S]).across(S, cubes).interleaved(S),
                row_order,
            )
            .cubes(&[B, KV, G]),
            false => Self::ordered(
                walked.cubes(&[Q, G, S]).across(S, cubes).interleaved(S),
                row_order,
            )
            .batches(&[B, KV]),
        }
        .build();
        let steps = space.extent(S);
        let partitioning = Partitioning::new(space, levels);
        let cube_space = Self::cube_space_for_split(&partitioning, steps, cubes);
        Self::computed(
            partitioning,
            cube_space,
            page_steps.map(|_| 0),
            cubes_along_steps_count,
            None,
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
            Some(0),
            NonZeroUsize::MIN,
            Some(cubes),
        )
    }

    /// Partitions `space` over independent units grouped into `cube`.
    pub fn over_units(space: Space, inside: Levels, cube: UnitCube) -> Self {
        let units = cube.units();
        let partitioning =
            Partitioning::new(space, inside.launch_units(&[Q, G, B, KV], cube).build());
        let instance = partitioning.box_of(ComputeScope::Unit);
        let cube_space = Self::space_with_extent(&instance, Q, instance.extent(Q) * units);
        Self::computed(partitioning, cube_space, Some(0), NonZeroUsize::MIN, None)
    }

    /// Returns a copy of `space` with `target`'s extent replaced by `value`.
    pub fn space_with_extent(space: &Space, target: Dimension, value: usize) -> Space {
        Space::new(
            &space
                .extents()
                .map(|(dim, ext)| (dim, if dim == target { value } else { ext }))
                .collect::<Vec<_>>(),
        )
    }
}

impl DualContractPartitioning {
    fn computed(
        partitioning: Partitioning,
        cube_space: Space,
        walk_outer: Option<usize>,
        cubes_along_steps_count: NonZeroUsize,
        line_cubes: Option<NonZeroUsize>,
    ) -> Self {
        let stage = walk_outer
            .and_then(|outer| Self::walk_inside_cube(&partitioning, &cube_space, outer))
            .unwrap_or_else(|| partitioning.box_of(ComputeScope::Cube));
        let space = partitioning.space();
        let boxes = space.extent(Q).div_ceil(cube_space.extent(Q))
            * space.extent(G).div_ceil(cube_space.extent(G));
        let line_box_count = space.extent(B) * space.extent(KV) * boxes;
        let (cube_count, split_count) = match line_cubes {
            None => (
                boxes * cubes_along_steps_count.get(),
                cubes_along_steps_count.get(),
            ),
            Some(cubes) => (
                cubes.get(),
                (cubes.get().div_ceil(line_box_count.max(1)) + 1).next_power_of_two(),
            ),
        };
        let kernel = StageExtractor::with_dynamic_dims(&partitioning, &[B, KV, Q, S]);
        Self {
            partitioning,
            kernel,
            cube_space,
            stage,
            cubes_along_steps_count,
            line_box_count,
            cube_count,
            split_count,
        }
    }

    fn cube_space_for_split(partitioning: &Partitioning, steps: usize, cubes: usize) -> Space {
        let tile = partitioning.box_of(ComputeScope::Cube);
        let run = steps.div_ceil(tile.extent(S)).max(1).div_ceil(cubes) * tile.extent(S);
        Self::space_with_extent(&tile, S, run)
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
        let initial = match (outermost.spans_launch(), outermost.coverage().scope()) {
            (true, Some(scope)) => partitioning.box_of(scope),
            _ => cube_space.clone(),
        };
        partitioning.levels()[1..]
            .iter()
            .scan(initial, |enclosing, level| {
                let tile = level.child(enclosing);
                *enclosing = tile.clone();
                Some(
                    (level.coverage() == Coverage::Walk && level.tile(S).is_some()).then_some(tile),
                )
            })
            .flatten()
            .nth(outer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_microkernel::dual_contract::{D, DV};

    fn problem_space(
        batch: usize,
        kv_heads: usize,
        group: usize,
        queries: usize,
        keys: usize,
    ) -> Space {
        Space::new(&[
            (B, batch),
            (KV, kv_heads),
            (G, group),
            (Q, queries),
            (S, keys),
            (D, 128),
            (DV, 128),
        ])
    }

    fn shared(batch: usize) -> DualContractPartitioning {
        let space = problem_space(batch, 8, 4, 1, 4096);
        let step = Levels::leaf(&[(S, 32), (Q, 8), (G, 1)]);
        DualContractPartitioning::shared(space, step, NonZeroUsize::new(132).unwrap())
    }

    #[test]
    fn the_slots_of_a_few_boxes_round_up_to_a_power_of_two() {
        let partitioning = shared(1);
        let slots = partitioning.split_count;
        assert!(slots.is_power_of_two(), "{slots}");
        assert!(
            (132usize.div_ceil(32) + 1..=2 * 132).contains(&slots),
            "{slots}"
        );
    }

    #[test]
    fn the_slots_of_more_boxes_than_cubes_are_two() {
        assert_eq!(shared(200).split_count, 2);
    }

    #[test]
    fn split_steps_packed_rows_unpaged_distributes_steps_across_cubes() {
        let space = problem_space(2, 2, 2, 16, 1024);
        let step = Levels::leaf(&[(S, 32), (Q, 8), (G, 1)]);
        let cubes = NonZeroUsize::new(4).unwrap();
        let partitioning = DualContractPartitioning::split_steps(
            space,
            step,
            None,
            cubes,
            DualContractRowOrder::InOrder,
            true,
        );

        assert_eq!(partitioning.stage.extent(S), 32);
        assert_eq!(partitioning.cube_space.extent(S), 256);
        assert_eq!(partitioning.cubes_along_steps_count, cubes);
        assert_eq!(partitioning.split_count, 4);
    }

    #[test]
    fn split_steps_packed_rows_paged_walks_steps_inside_pages() {
        let space = problem_space(2, 2, 2, 16, 1024);
        let step = Levels::leaf(&[(S, 32), (Q, 8), (G, 1)]);
        let page_steps = NonZeroUsize::new(4).unwrap();
        let cubes = NonZeroUsize::new(4).unwrap();
        let partitioning = DualContractPartitioning::split_steps(
            space,
            step,
            Some(page_steps),
            cubes,
            DualContractRowOrder::LastFirst,
            true,
        );

        assert_eq!(partitioning.stage.extent(S), 32);
        assert_eq!(partitioning.cube_space.extent(S), 256);
        assert_eq!(partitioning.cubes_along_steps_count, cubes);
        assert_eq!(partitioning.split_count, 4);
    }
}
