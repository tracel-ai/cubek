use crate::attention_backward::base::drain_scaled;
use cubecl::tile::{Region, Scratch, Semiring, Tile};
use cubecl::{self as cubecl, CubeType, cube, prelude::*};

/// The sums every stage's gradients add into, at `EA`, held across every stage of every head:
/// the keys' and the values'.
#[derive(CubeType, Clone)]
pub struct KeyGradientSums {
    pub key: Tile,
    pub value: Tile,
}

#[cube]
impl KeyGradientSums {
    /// Both opened at zero on the gradients, against a step's `scores` and the query and output
    /// gradient of one head, each scaled through `scratch`.
    pub fn open<EA: Float>(
        key_gradient: &Tile,
        value_gradient: &Tile,
        scores: &Tile,
        query: &Tile,
        out_gradient: &Tile,
        #[comptime] scratch: Scratch,
    ) -> KeyGradientSums {
        let mut key = key_gradient
            .accumulator::<EA>(scores, query, Semiring::SumProd)
            .with_scratch(scratch);
        key.zero();

        let mut value = value_gradient
            .accumulator::<EA>(scores, out_gradient, Semiring::SumProd)
            .with_scratch(scratch);
        value.zero();

        KeyGradientSums { key, value }
    }

    /// `plane`'s sums.
    pub fn at(&self, plane: &Region) -> KeyGradientSums {
        KeyGradientSums {
            key: self.key.at(plane),
            value: self.value.at(plane),
        }
    }

    /// The keys' sum scaled, its `keys` rows, and both drained into the gradients, all windowed
    /// to one plane's keys.
    pub fn store<EA: Float>(
        &self,
        key_gradient: &Tile,
        value_gradient: &Tile,
        scale: EA,
        #[comptime] keys: usize,
    ) {
        drain_scaled::<EA>(&self.key, key_gradient, scale, keys);
        self.value.drained_into(value_gradient);
    }
}
