use cubecl::prelude::*;
use cubecl::tile::kind::Boundary;
use cubecl::tile::procedural::{
    AffineCoordinate, Constant, DivGuard, Factors, Phase, Procedural, Reads, Recipe, Sum,
    TapSupport,
};
use cubecl::tile::{Dimension, Partitioning, Tile};
use cubecl_common::Ratio;
use cubek_std::operand::{ResampleMode, ResampleRational};

use super::{CubicFilter, LanczosFilter, LinearFilter};

/// Tap-to-source distance recipe along one resampled spatial axis.
pub type TapDistance<E> = Sum<AffineCoordinate<E>, Phase<E>>;

/// Filter support, renormalization, and boundary behavior for a [`ResampleMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResampleProperties {
    /// Number of filter taps along each resampled axis.
    pub tap_count: usize,
    /// Whether weights are normalized across in-bounds taps.
    pub renormalizes: bool,
    /// Out-of-bounds boundary rule for source samples.
    pub boundary: Boundary,
}

impl ResampleProperties {
    /// Half-width radius of the filter window in taps (`(tap_count - 1) / 2`).
    pub const fn radius_count(self) -> usize {
        (self.tap_count - 1) / 2
    }
}

/// Returns the filter support, renormalization, and boundary properties of `mode`.
pub const fn resample_properties(mode: ResampleMode) -> ResampleProperties {
    match mode {
        ResampleMode::Nearest(_) => ResampleProperties {
            tap_count: 1,
            renormalizes: false,
            boundary: Boundary::Clamp,
        },
        ResampleMode::Bilinear => ResampleProperties {
            tap_count: 2,
            renormalizes: false,
            boundary: Boundary::Clamp,
        },
        ResampleMode::Bicubic => ResampleProperties {
            tap_count: 4,
            renormalizes: false,
            boundary: Boundary::Clamp,
        },
        ResampleMode::Lanczos3 => ResampleProperties {
            tap_count: 6,
            renormalizes: true,
            boundary: Boundary::Zero,
        },
    }
}

#[cube]
trait SeparableFilter<E: Float>: Send + core::marker::Sync + 'static
where
    <Self::Dimension as CubeType>::ExpandType: Reads,
{
    type Dimension: Recipe<E> + 'static;
    fn along(distance: TapDistance<E>) -> Self::Dimension;
}

trait SeparableFilterFamily: Send + core::marker::Sync + 'static {
    type Filter<E: Float>: SeparableFilter<E>;
    const MODE: ResampleMode;
    const NORMALIZATION: Option<(TapSupport, DivGuard)> = None;

    fn radius() -> usize {
        resample_properties(Self::MODE).radius_count()
    }
}

struct NearestFamily;
impl SeparableFilterFamily for NearestFamily {
    type Filter<E: Float> = Self;
    const MODE: ResampleMode =
        ResampleMode::Nearest(cubek_std::operand::NearestResampleMode::Exact);
}
#[cube]
impl<E: Float> SeparableFilter<E> for NearestFamily {
    type Dimension = Constant<E>;
    fn along(_distance: TapDistance<E>) -> Self::Dimension {
        Constant::<E> { value: E::new(1.0) }
    }
}

struct BilinearFamily;
impl SeparableFilterFamily for BilinearFamily {
    type Filter<E: Float> = Self;
    const MODE: ResampleMode = ResampleMode::Bilinear;
}
#[cube]
impl<E: Float> SeparableFilter<E> for BilinearFamily {
    type Dimension = LinearFilter<TapDistance<E>>;
    fn along(distance: TapDistance<E>) -> Self::Dimension {
        LinearFilter::new(distance)
    }
}

struct BicubicFamily;
impl SeparableFilterFamily for BicubicFamily {
    type Filter<E: Float> = Self;
    const MODE: ResampleMode = ResampleMode::Bicubic;
}
#[cube]
impl<E: Float> SeparableFilter<E> for BicubicFamily {
    type Dimension = CubicFilter<TapDistance<E>>;
    fn along(distance: TapDistance<E>) -> Self::Dimension {
        CubicFilter::new(distance, comptime!(Ratio::new(-3, 4)))
    }
}

struct Lanczos3Family;
impl SeparableFilterFamily for Lanczos3Family {
    type Filter<E: Float> = Self;
    const MODE: ResampleMode = ResampleMode::Lanczos3;
    const NORMALIZATION: Option<(TapSupport, DivGuard)> = Some((
        TapSupport::InBounds,
        DivGuard {
            epsilon: 1e-7,
            fallback: 0.0,
        },
    ));
}
#[cube]
impl<E: Float> SeparableFilter<E> for Lanczos3Family {
    type Dimension = LanczosFilter<TapDistance<E>>;
    fn along(distance: TapDistance<E>) -> Self::Dimension {
        LanczosFilter::new(distance, 3u8)
    }
}

/// Builds a procedural separable weight [`Tile`] for `mode` over `fixed_dims` and resampled `axes`,
/// where each axis entry is `(output_dim, tap_dim, rational)`.
#[cube]
pub fn separable_weights<E: Float>(
    partitioning: &Partitioning,
    #[comptime] mode: ResampleMode,
    #[comptime] fixed_dims: Vec<Dimension>,
    #[comptime] axes: Vec<(Dimension, Dimension, ResampleRational)>,
) -> Tile {
    match mode {
        ResampleMode::Nearest(_) => {
            separable_weights_family::<E, NearestFamily>(partitioning, fixed_dims, axes)
        }
        ResampleMode::Bilinear => {
            separable_weights_family::<E, BilinearFamily>(partitioning, fixed_dims, axes)
        }
        ResampleMode::Bicubic => {
            separable_weights_family::<E, BicubicFamily>(partitioning, fixed_dims, axes)
        }
        ResampleMode::Lanczos3 => {
            separable_weights_family::<E, Lanczos3Family>(partitioning, fixed_dims, axes)
        }
    }
}

#[cube]
fn separable_weights_family<E: Float, F: SeparableFilterFamily>(
    partitioning: &Partitioning,
    #[comptime] fixed_dims: Vec<Dimension>,
    #[comptime] axes: Vec<(Dimension, Dimension, ResampleRational)>,
) -> Tile {
    let radius = comptime!(F::radius());
    let mut factors = Sequence::new();
    let axis_count = comptime!(axes.len());
    #[allow(
        clippy::needless_range_loop,
        reason = "CubeCL #[unroll] loops require an integer range"
    )]
    #[unroll]
    for i in 0..axis_count {
        let (output_dim, tap_dim, rational) = comptime!(axes[i]);
        factors.push(F::Filter::<E>::along(tap_distance(
            tap_dim, output_dim, rational, radius,
        )));
    }
    let subspace_dims = comptime!(collect_subspace_dims(&fixed_dims, &axes));
    let weights =
        Procedural::separable::<E, Factors<<F::Filter<E> as SeparableFilter<E>>::Dimension>>(
            comptime!(partitioning.space().subspace(&subspace_dims)),
            Factors::new(factors),
        );
    match comptime!(F::NORMALIZATION) {
        Some((taps, guard)) => weights.normalized(comptime!(taps), comptime!(guard)),
        None => weights,
    }
    .tile::<E>()
}

fn collect_subspace_dims(
    fixed_dims: &[Dimension],
    axes: &[(Dimension, Dimension, ResampleRational)],
) -> Vec<Dimension> {
    let mut dims = Vec::with_capacity(fixed_dims.len() + axes.len() * 2);
    dims.extend_from_slice(fixed_dims);
    for &(output_dim, _, _) in axes {
        dims.push(output_dim);
    }
    for &(_, tap_dim, _) in axes {
        dims.push(tap_dim);
    }
    dims
}

#[cube]
fn tap_distance<E: Float>(
    #[comptime] tap: Dimension,
    #[comptime] output: Dimension,
    #[comptime] source: ResampleRational,
    #[comptime] radius: usize,
) -> TapDistance<E> {
    Sum::of(
        AffineCoordinate::along(tap, E::new(-(radius as f64)), E::new(1.0)),
        Phase::<E> {
            coefficient: E::new(-1.0),
            numerator_scale: comptime!(source.scale as u32),
            numerator_offset: comptime!(source.offset as i32),
            divisor: comptime!(source.divisor as u32),
            dimension: output,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::resample_properties;
    use cubecl::tile::kind::Boundary;
    use cubek_std::operand::{NearestResampleMode, ResampleMode};

    #[test]
    fn resample_properties_match_filter_support_and_boundaries() {
        assert_eq!(
            resample_properties(ResampleMode::Nearest(NearestResampleMode::Exact)).tap_count,
            1
        );
        assert_eq!(
            resample_properties(ResampleMode::Bilinear).radius_count(),
            0
        );
        assert_eq!(resample_properties(ResampleMode::Bicubic).radius_count(), 1);
        let lanczos = resample_properties(ResampleMode::Lanczos3);
        assert_eq!(lanczos.tap_count, 6);
        assert_eq!(lanczos.radius_count(), 2);
        assert!(lanczos.renormalizes);
        assert_eq!(lanczos.boundary, Boundary::Zero);
    }
}
