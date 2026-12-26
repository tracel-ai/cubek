use cubecl::prelude::*;
use cubecl::tile::{
    Dimension,
    procedural::{AffineCoordinate, Reads, Recipe, RecipeCoords, RecipeExpand},
};
use cubecl_common::Ratio;

/// Keys' cubic-convolution filter over an [`AffineCoordinate`].
pub type CubicDimension<T> = CubicFilter<AffineCoordinate<T>>;

/// Constructs a [`CubicDimension`] recipe filtering along a single coordinate dimension.
#[cube]
pub fn cubic_along<T: Float>(
    #[comptime] dimension: Dimension,
    offset: T,
    coefficient: T,
    #[comptime] a: Ratio,
) -> CubicDimension<T> {
    CubicFilter::new(
        AffineCoordinate::<T> {
            offset,
            coefficient,
            dimension,
        },
        a,
    )
}

/// Keys' cubic-convolution reconstruction filter over an inner coordinate recipe.
#[derive(CubeType, Clone)]
pub struct CubicFilter<C: CubeType> {
    coordinate: C,
    #[cube(comptime)]
    a: Ratio,
}

#[cube]
impl<C: CubeType> CubicFilter<C> {
    /// Wraps `coordinate` in Keys' cubic-convolution filter with shape parameter `a`.
    pub fn new(coordinate: C, #[comptime] a: Ratio) -> CubicFilter<C> {
        CubicFilter::<C> { coordinate, a }
    }
}

#[cube]
impl<T: Float, C: Recipe<T>> Recipe<T> for CubicFilter<C> {
    fn evaluate(&self, coordinates: &RecipeCoords) -> T {
        evaluate_cubic::<T, C>(&self.coordinate, coordinates, comptime!(self.a))
    }
}

#[cube]
fn evaluate_cubic<T: Float, C: Recipe<T>>(
    coordinate: &C,
    coordinates: &RecipeCoords,
    #[comptime] ratio: Ratio,
) -> T {
    let a = comptime!(ratio.as_f64());
    let x = coordinate.evaluate(coordinates).abs();
    let x2 = x * x;
    let first = fma(fma(T::new(a + 2.0), x, T::new(-(a + 3.0))), x2, T::new(1.0));
    let second = fma(
        fma(fma(T::new(a), x, T::new(-5.0 * a)), x, T::new(8.0 * a)),
        x,
        T::new(-4.0 * a),
    );
    select(
        x <= T::new(1.0),
        first,
        select(x <= T::new(2.0), second, T::new(0.0)),
    )
}

impl<C: CubeType> Reads for CubicFilterExpand<C>
where
    C::ExpandType: Reads,
{
    fn reads(&self, scope: &Scope, dimension: Dimension) -> bool {
        self.coordinate.reads(scope, dimension)
    }
}
