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
    /// Returns the filter support, renormalization, and boundary properties of `mode`.
    pub const fn of(mode: ResampleMode) -> Self {
        match mode {
            ResampleMode::Nearest(_) => Self {
                tap_count: 1,
                renormalizes: false,
                boundary: Boundary::Clamp,
            },
            ResampleMode::Bilinear => Self {
                tap_count: 2,
                renormalizes: false,
                boundary: Boundary::Clamp,
            },
            ResampleMode::Bicubic => Self {
                tap_count: 4,
                renormalizes: false,
                boundary: Boundary::Clamp,
            },
            ResampleMode::Lanczos3 => Self {
                tap_count: 6,
                renormalizes: true,
                boundary: Boundary::Zero,
            },
        }
    }

    /// Half-width radius of the filter window in taps (`(tap_count - 1) / 2`).
    pub const fn radius_count(self) -> usize {
        (self.tap_count - 1) / 2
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

struct NearestFamily;
#[cube]
impl<E: Float> SeparableFilter<E> for NearestFamily {
    type Dimension = Constant<E>;
    fn along(_distance: TapDistance<E>) -> Self::Dimension {
        Constant::<E> { value: E::new(1.0) }
    }
}

struct BilinearFamily;
#[cube]
impl<E: Float> SeparableFilter<E> for BilinearFamily {
    type Dimension = LinearFilter<TapDistance<E>>;
    fn along(distance: TapDistance<E>) -> Self::Dimension {
        LinearFilter::new(distance)
    }
}

struct BicubicFamily;
#[cube]
impl<E: Float> SeparableFilter<E> for BicubicFamily {
    type Dimension = CubicFilter<TapDistance<E>>;
    fn along(distance: TapDistance<E>) -> Self::Dimension {
        CubicFilter::new(distance, comptime!(Ratio::new(-3, 4)))
    }
}

struct Lanczos3Family;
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
            separable_weights_family::<E, NearestFamily>(partitioning, mode, fixed_dims, axes)
        }
        ResampleMode::Bilinear => {
            separable_weights_family::<E, BilinearFamily>(partitioning, mode, fixed_dims, axes)
        }
        ResampleMode::Bicubic => {
            separable_weights_family::<E, BicubicFamily>(partitioning, mode, fixed_dims, axes)
        }
        ResampleMode::Lanczos3 => {
            separable_weights_family::<E, Lanczos3Family>(partitioning, mode, fixed_dims, axes)
        }
    }
}

#[cube]
fn separable_weights_family<E: Float, F: SeparableFilter<E>>(
    partitioning: &Partitioning,
    #[comptime] mode: ResampleMode,
    #[comptime] fixed_dims: Vec<Dimension>,
    #[comptime] axes: Vec<(Dimension, Dimension, ResampleRational)>,
) -> Tile
where
    <F::Dimension as CubeType>::ExpandType: Reads,
{
    let props = comptime!(ResampleProperties::of(mode));
    let radius = props.radius_count();
    let mut factors = Sequence::new();
    let axis_count = axes.len();
    #[allow(
        clippy::needless_range_loop,
        reason = "CubeCL #[unroll] loops require an integer range"
    )]
    #[unroll]
    for i in 0..axis_count {
        let (output_dim, tap_dim, rational) = comptime!(axes[i]);
        let distance = Sum::of(
            AffineCoordinate::along(tap_dim, E::new(-(radius as f64)), E::new(1.0)),
            Phase::<E> {
                coefficient: E::new(-1.0),
                numerator_scale: comptime!(rational.scale as u32),
                numerator_offset: comptime!(rational.offset as i32),
                divisor: comptime!(rational.divisor as u32),
                dimension: output_dim,
            },
        );
        factors.push(F::along(distance));
    }
    let subspace_dims = comptime!(
        fixed_dims
            .iter()
            .copied()
            .chain(axes.iter().map(|&(output_dim, _, _)| output_dim))
            .chain(axes.iter().map(|&(_, tap_dim, _)| tap_dim))
            .collect::<Vec<_>>()
    );
    let weights = Procedural::separable::<E, Factors<F::Dimension>>(
        comptime!(partitioning.space().subspace(&subspace_dims)),
        Factors::new(factors),
    );
    if props.renormalizes {
        weights.normalized(
            comptime!(TapSupport::InBounds),
            comptime!(DivGuard {
                epsilon: 1e-7,
                fallback: 0.0,
            }),
        )
    } else {
        weights
    }
    .tile::<E>()
}

#[cfg(test)]
mod tests {
    use super::ResampleProperties;
    use cubecl::tile::kind::Boundary;
    use cubek_std::operand::{NearestResampleMode, ResampleMode};

    #[test]
    fn resample_properties_match_filter_support_and_boundaries() {
        assert_eq!(
            ResampleProperties::of(ResampleMode::Nearest(NearestResampleMode::Exact)).tap_count,
            1
        );
        assert_eq!(
            ResampleProperties::of(ResampleMode::Bilinear).radius_count(),
            0
        );
        assert_eq!(
            ResampleProperties::of(ResampleMode::Bicubic).radius_count(),
            1
        );
        let lanczos = ResampleProperties::of(ResampleMode::Lanczos3);
        assert_eq!(lanczos.tap_count, 6);
        assert_eq!(lanczos.radius_count(), 2);
        assert!(lanczos.renormalizes);
        assert_eq!(lanczos.boundary, Boundary::Zero);
    }
}
