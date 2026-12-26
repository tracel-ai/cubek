use cubecl::prelude::*;
use cubecl::tile::{
    Dimension,
    procedural::{AffineCoordinate, Reads, Recipe, RecipeCoords, RecipeExpand},
};

/// Windowed-sinc Lanczos filter over an [`AffineCoordinate`].
pub type LanczosDimension<T> = LanczosFilter<AffineCoordinate<T>>;

/// Constructs a [`LanczosDimension`] recipe filtering along a single coordinate dimension.
#[cube]
pub fn lanczos_along<T: Float>(
    #[comptime] dimension: Dimension,
    offset: T,
    coefficient: T,
    #[comptime] lobes: u8,
) -> LanczosDimension<T> {
    LanczosFilter::new(
        AffineCoordinate::<T> {
            offset,
            coefficient,
            dimension,
        },
        lobes,
    )
}

/// Windowed-sinc Lanczos reconstruction filter over an inner coordinate recipe.
///
/// # Assumptions
///
/// - `lobes > 0`.
#[derive(CubeType, Clone)]
pub struct LanczosFilter<C: CubeType> {
    coordinate: C,
    #[cube(comptime)]
    lobes: u8,
}

#[cube]
impl<C: CubeType> LanczosFilter<C> {
    /// Wraps `coordinate` in a windowed-sinc Lanczos filter with `lobes` support half-width.
    pub fn new(coordinate: C, #[comptime] lobes: u8) -> LanczosFilter<C> {
        LanczosFilter::<C> { coordinate, lobes }
    }
}

#[cube]
impl<T: Float, C: Recipe<T>> Recipe<T> for LanczosFilter<C> {
    fn evaluate(&self, coordinates: &RecipeCoords) -> T {
        evaluate_lanczos::<T, C>(&self.coordinate, coordinates, comptime!(self.lobes))
    }
}

#[cube]
fn evaluate_lanczos<T: Float, C: Recipe<T>>(
    coordinate: &C,
    coordinates: &RecipeCoords,
    #[comptime] lobes_u8: u8,
) -> T {
    comptime!(assert!(lobes_u8 > 0, "Lanczos: lobes must be non-zero"));
    let lobes = comptime!(lobes_u8 as f64);
    let x = coordinate.evaluate(coordinates);
    let abs_x = x.abs();
    let u = T::new(core::f64::consts::PI / lobes) * x;
    let numerator = if comptime!(lobes_u8 == 3) {
        let s = u.sin();
        let s2 = s * s;
        s2 * fma(T::new(-4.0), s2, T::new(3.0))
    } else {
        (T::new(lobes) * u).sin() * u.sin()
    };
    let denominator = T::new(lobes) * (u * u);
    let safe_denominator = select(abs_x < T::new(1e-7), T::new(1.0), denominator);
    select(
        abs_x < T::new(1e-7),
        T::new(1.0),
        select(
            abs_x < T::new(lobes),
            numerator / safe_denominator,
            T::new(0.0),
        ),
    )
}

impl<C: CubeType> Reads for LanczosFilterExpand<C>
where
    C::ExpandType: Reads,
{
    fn reads(&self, scope: &Scope, dimension: Dimension) -> bool {
        self.coordinate.reads(scope, dimension)
    }
}
