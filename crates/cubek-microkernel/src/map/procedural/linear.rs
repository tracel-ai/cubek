use cubecl::prelude::*;
use cubecl::tile::{
    Dimension,
    procedural::{AffineCoordinate, Reads, Recipe, RecipeCoords, RecipeExpand},
};

/// A [`LinearFilter`] applied directly to an [`AffineCoordinate`].
pub type LinearDimension<T> = LinearFilter<AffineCoordinate<T>>;

/// Constructs a [`LinearDimension`] recipe filtering along a single coordinate dimension.
#[cube]
pub fn linear_along<T: Float>(
    #[comptime] dimension: Dimension,
    offset: T,
    coefficient: T,
) -> LinearDimension<T> {
    LinearFilter::new(AffineCoordinate::<T> {
        offset,
        coefficient,
        dimension,
    })
}

/// Triangle reconstruction filter over the value of an inner coordinate recipe.
#[derive(CubeType, Clone)]
pub struct LinearFilter<C: CubeType> {
    coordinate: C,
}

#[cube]
impl<C: CubeType> LinearFilter<C> {
    /// Wraps `coordinate` in a triangle reconstruction filter.
    pub fn new(coordinate: C) -> LinearFilter<C> {
        LinearFilter::<C> { coordinate }
    }
}

#[cube]
impl<T: Float, C: Recipe<T>> Recipe<T> for LinearFilter<C> {
    fn evaluate(&self, coordinates: &RecipeCoords) -> T {
        evaluate_linear::<T, C>(&self.coordinate, coordinates)
    }
}

#[cube]
fn evaluate_linear<T: Float, C: Recipe<T>>(coordinate: &C, coordinates: &RecipeCoords) -> T {
    let x = coordinate.evaluate(coordinates).abs();
    select(x < T::new(1.0), T::new(1.0) - x, T::new(0.0))
}

impl<C: CubeType> Reads for LinearFilterExpand<C>
where
    C::ExpandType: Reads,
{
    fn reads(&self, scope: &Scope, dimension: Dimension) -> bool {
        self.coordinate.reads(scope, dimension)
    }
}
