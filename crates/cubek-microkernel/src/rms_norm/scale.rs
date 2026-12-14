use cubecl::{self as cubecl, cube, prelude::*};

/// The factor a row is scaled by, `1 / sqrt(sum / dim + epsilon)` for a row of `dim` elements
/// whose squares sum to `sum`.
#[derive(CubeType)]
pub struct RmsNormScale {
    epsilon: f32,
    dim: f32,
}

#[cube]
impl RmsNormScale {
    /// The scale of rows of `dim` elements under `epsilon`.
    pub fn new(epsilon: f32, dim: usize) -> Self {
        RmsNormScale {
            epsilon,
            dim: f32::cast_from(dim),
        }
    }

    /// The factor of a row whose squares sum to `sum`.
    pub fn of_square_sum(&self, sum: f32) -> f32 {
        inverse_root_mean(sum, self.dim, self.epsilon)
    }
}

/// `1 / sqrt(sum / dim + epsilon)`: the inverse root of the mean of `dim` squares summing to
/// `sum`, `epsilon` added under the root.
#[cube]
fn inverse_root_mean(sum: f32, dim: f32, epsilon: f32) -> f32 {
    1.0f32 / (sum / dim + epsilon).sqrt()
}
