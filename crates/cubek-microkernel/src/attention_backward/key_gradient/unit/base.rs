use crate::attention::{D, DV, G, Q, S};
use crate::attention_backward::base::{HeldProduct, ProductBinder};
use crate::attention_backward::key_gradient::unit::UnitKeyGradientMicrokernelSettings;
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use crate::matmul::unit::{UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

mod microkernel;

/// Keys of one key head a unit owns whole: for each head of the group, a step of queries at a
/// time, their scores held keys first, the probabilities read back from each query's logsumexp,
/// the gradient against the scores, and the keys' and the values' gradients summed over every
/// step of every head, all in its registers.
///
/// Its four multiplications are the shared unit microkernel's: the score, `key · queryᵀ`, its keys
/// by the step's queries through the whole head dim; the gradient against the probabilities,
/// `value · out_gradientᵀ`, the same block through the whole value dim; the values' gradient,
/// `probabilities · out_gradient`, its keys by the whole value dim through the step's queries; and
/// the keys' gradient, `score_gradient · query`, its keys by the whole head dim through them. It
/// asks nothing of the hardware.
///
/// # Assumptions
///
/// - A function taking a work item reads the one [`candidates`](Microkernel::candidates) built it
///   for.
///
/// # Guarantees
///
/// - [`key_gradient`](Self::key_gradient) writes both gradients whole, never adding into what the
///   tiles held.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitKeyGradientMicrokernel {
    /// The score's block: keys by a step's queries, the whole head dim deep.
    #[cube(comptime)]
    score: UnitRegistersMatmulMicrokernel,
    /// The block of the gradient against the probabilities: the score's, the whole value dim deep.
    #[cube(comptime)]
    score_gradient: UnitRegistersMatmulMicrokernel,
    /// The values' gradient's block: keys by the whole value dim, a step's queries deep.
    #[cube(comptime)]
    value_gradient: UnitRegistersMatmulMicrokernel,
    /// The keys' gradient's block: keys by the whole head dim, a step's queries deep.
    #[cube(comptime)]
    key_gradient: UnitRegistersMatmulMicrokernel,
}

#[cube]
impl UnitKeyGradientMicrokernel {
    /// One unit's keys of one key head:
    /// `value_gradient = Σ_{g, q} probabilities · out_gradient` and
    /// `key_gradient = scale · Σ_{g, q} probabilities ⊙ (value · out_gradientᵀ − delta) · query`,
    /// the scores held keys first, summed in `EA`, the probabilities read back from each query's
    /// `logsumexp`. Each head of the group walks its steps of queries from `first_step` on: the
    /// queries before it see none of the unit's keys. Run by one unit alone, which reads every
    /// input tile and writes both gradients; no barrier.
    ///
    /// # Assumptions
    ///
    /// - `keys` is the unit's region of a partitioning holding [`tiling`](Self::tiling) below its
    ///   units, and every tile is windowed to it.
    /// - `bias` holds the masking at each score's own coordinates, and a query past the edge
    ///   reads zero and is masked there.
    /// - `first_step` is the first step of queries that sees any of the unit's keys.
    #[allow(clippy::too_many_arguments)]
    pub fn key_gradient<EA: Float>(
        &self,
        keys: &Region,
        key_gradient: &Tile,
        value_gradient: &Tile,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        out_gradient: &Tile,
        logsumexp: &Tile,
        delta: &Tile,
        bias: &Tile,
        first_step: usize,
        scale: EA,
    ) {
        microkernel::unit_key_gradient::<EA>(
            keys,
            key_gradient,
            value_gradient,
            query,
            key,
            value,
            out_gradient,
            logsumexp,
            delta,
            bias,
            first_step,
            scale,
            comptime!(UnitKeyGradientMicrokernel {
                score: self.score,
                score_gradient: self.score_gradient,
                value_gradient: self.value_gradient,
                key_gradient: self.key_gradient,
            }),
        )
    }
}

impl UnitKeyGradientMicrokernel {
    /// The levels inside one unit's keys, which a routine states the rest of the partitioning
    /// around: one step of queries of one head against the keys, the whole head and value dims,
    /// walked through all of `Q`, and that walk through every head of the group. Below a step
    /// lies a walk through `D`, one step of the whole head dim, inside which every multiplication
    /// contracts its block.
    pub fn tiling(&self) -> Levels {
        tiling(self)
    }

    /// Keys a unit owns.
    pub fn seq_kv(&self) -> usize {
        self.score.block().rows.get()
    }

    /// Queries one step scores the keys against.
    pub fn seq_q(&self) -> usize {
        self.score.block().columns.get()
    }
}

/// Its keys and queries.
impl core::fmt::Display for UnitKeyGradientMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "keys={} queries={}", self.seq_kv(), self.seq_q())
    }
}

impl Microkernel for UnitKeyGradientMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = UnitKeyGradientMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the unit microkernel asks nothing of the hardware";

    /// Its listed settings ([`UnitKeyGradientMicrokernelSettings::LISTED`]).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::LISTED.into()
    }

    /// An item with a head and a value dim, each of whose products the shared unit microkernel
    /// serves.
    fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
        item.dims()?;
        UnitRegistersMatmulMicrokernel::admits(&item.score(S))?;
        UnitRegistersMatmulMicrokernel::admits(&item.score_gradient(S))?;
        UnitRegistersMatmulMicrokernel::admits(&item.value_gradient(item.sum))?;
        UnitRegistersMatmulMicrokernel::admits(&item.key_gradient(item.sum))?;
        Ok(())
    }

    /// The shared unit microkernel for each multiplication, at the blocks the settings and the
    /// dims the item holds size. It asks nothing of the hardware, so every device runs it.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let settings = *settings;
        let multiplications = item.dims().ok().and_then(|[head, value]| {
            let block = |columns, depth| UnitRegistersMatmulMicrokernelSettings {
                rows: settings.seq_kv,
                columns,
                depth,
            };
            let best =
                |product, block| UnitRegistersMatmulMicrokernel::best(hw, &product, &block).ok();
            let queries = settings.seq_q;
            Some(Self {
                score: best(item.score(S), block(queries, head))?,
                score_gradient: best(item.score_gradient(S), block(queries, value))?,
                value_gradient: best(item.value_gradient(item.sum), block(value, queries))?,
                key_gradient: best(item.key_gradient(item.sum), block(head, queries))?,
            })
        });
        multiplications.into_iter()
    }

    /// Each multiplication's own, on the operands it binds; it writes the values' gradient along
    /// `DV` and the keys' along `D`. The logsumexp and the dot products are read a value a query.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        let products = ProductBinder::owned_by_keys(
            self.score,
            self.score_gradient,
            self.value_gradient,
            self.key_gradient,
        );
        vectorize(&products, vectorization);
    }

    /// The unit holds the four blocks at once: each block's registers, from the shared unit
    /// microkernel's count. Its steps' reads are its routine's to count, which places its units.
    fn estimate(
        &self,
        item: &AttentionBackwardWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = HeldProduct::unit_work(&held(self, item));
    }
}

/// [`UnitKeyGradientMicrokernel::tiling`]: a unit's keys against a step of queries, sized by the
/// score's and the score gradient's blocks, walked through `D`, `Q` and `G`.
fn tiling(unit: &UnitKeyGradientMicrokernel) -> Levels {
    let (score, score_gradient) = (unit.score.block(), unit.score_gradient.block());
    Levels::leaf(&[
        (S, score.rows.get()),
        (G, 1),
        (Q, score.columns.get()),
        (D, score.depth.get()),
        (DV, score_gradient.depth.get()),
    ])
    .walk_every(&[D])
    .walk_every(&[Q])
    .walk_every(&[G])
}

/// [`UnitKeyGradientMicrokernel::vectorize`]: each of its `products`' own, and the key's rows.
fn vectorize(
    products: &[ProductBinder<UnitRegistersMatmulMicrokernel>],
    vectorization: &mut Vectorization<AttentionBackwardOperand>,
) {
    for product in products {
        product.bind(vectorization);
    }
    vectorization.restate(AttentionBackwardOperand::key_rows(), Some);
}

/// Its four multiplications on `item`, which a unit holds at once.
fn held(
    unit: &UnitKeyGradientMicrokernel,
    item: &AttentionBackwardWorkItem,
) -> [HeldProduct<UnitRegistersMatmulMicrokernel>; 4] {
    [
        (unit.score, item.score(S)),
        (unit.score_gradient, item.score_gradient(S)),
        (unit.value_gradient, item.value_gradient(item.sum)),
        (unit.key_gradient, item.key_gradient(item.sum)),
    ]
    .map(|(microkernel, item)| HeldProduct { microkernel, item })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_backward::ATTENTION_BACKWARD_NO_DIMS;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    fn item() -> AttentionBackwardWorkItem {
        AttentionBackwardWorkItem {
            element: ElemType::Float(FloatKind::F16),
            sum: ElemType::Float(FloatKind::F32),
            group: 1,
            head_dim: 64,
            val_dim: 64,
        }
    }

    /// Every listed setting runs on a device lacking every feature: the unit asks nothing of the
    /// hardware.
    #[test]
    fn every_listed_setting_runs_on_a_device_lacking_every_feature() {
        let hw = devices::lacking_every_feature(devices::h100());
        for settings in UnitKeyGradientMicrokernelSettings::LISTED {
            let unit = UnitKeyGradientMicrokernel::best(&hw, &item(), &settings);
            assert!(unit.is_ok(), "{settings}: {unit:?}");
        }
    }

    /// An item with no head or no value dim declines on its cause.
    #[test]
    fn an_empty_dim_declines() {
        let settings = UnitKeyGradientMicrokernelSettings::DEFAULT;
        for (head_dim, val_dim) in [(0, 64), (64, 0)] {
            let item = AttentionBackwardWorkItem {
                head_dim,
                val_dim,
                ..item()
            };
            let best = UnitKeyGradientMicrokernel::best(&devices::h100(), &item, &settings);
            assert_eq!(
                best,
                Err(ATTENTION_BACKWARD_NO_DIMS),
                "{head_dim}x{val_dim}"
            );
        }
    }
}
