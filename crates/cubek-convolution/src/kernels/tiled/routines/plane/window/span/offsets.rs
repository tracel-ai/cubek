use cubecl::tile::Dimension;
use cubecl::tile::procedural::{MemoryValues, Reads, Recipe, RecipeCoords, RecipeExpand};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::kernels::tiled::G;
use crate::kernels::tiled::problem::{OUT, TAP};

/// The offsets a row adds to each channel's filter, read where the filter is: at the packed row
/// the block's row lies on and at the channel's group.
#[derive(CubeType, Clone)]
pub struct TapOffsetValues {
    /// `[rows, groups, taps]`.
    pub values: MemoryValues,
    /// The packed row the block's first row lies on.
    pub first_row: u32,
    pub channels_per_group: u32,
}

#[cube]
impl Recipe<f32> for TapOffsetValues {
    fn evaluate(&self, coordinates: &RecipeCoords) -> f32 {
        let mut at = Sequence::<u32>::new();
        at.push(self.first_row + coordinates.along(comptime!(OUT[0])));
        at.push(coordinates.along(comptime!(G)) / self.channels_per_group);
        at.push(coordinates.along(comptime!(TAP[0])));
        self.values
            .read::<f32>(comptime!(vec![OUT[0], G, TAP[0]]), &at)
    }
}

impl Reads for TapOffsetValuesExpand {
    fn reads(&self, _scope: &cubecl::ir::Scope, dimension: Dimension) -> bool {
        [OUT[0], G, TAP[0]].contains(&dimension)
    }
}
