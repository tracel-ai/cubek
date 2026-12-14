use crate::attention::{D, DV, G, Q, S, StepRange};
use crate::attention_backward::base::{HeldProduct, ProductBinder};
use crate::attention_backward::query_gradient::unit::UnitQueryGradientMicrokernelSettings;
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use crate::matmul::unit::{UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

mod microkernel;

/// Queries of one head a unit owns whole: their dot product of the output with its gradient, then,
/// a step of keys at a time, their scores against the step's keys, the probabilities read back
/// from each query's logsumexp, the gradient against the scores, and the query's gradient summed
/// over the walk, all in its registers.
///
/// Its three multiplications are the shared unit microkernel's: the score, `query · keyᵀ`, its
/// queries by the step's keys through the whole head dim; the gradient against the probabilities,
/// `out_gradient · valueᵀ`, the same block through the whole value dim; and the query's gradient,
/// `score_gradient · key`, its queries by the whole head dim through the step's keys. It asks
/// nothing of the hardware.
///
/// # Assumptions
///
/// - A function taking a work item reads the one [`candidates`](Microkernel::candidates) built it
///   for.
///
/// # Guarantees
///
/// - [`query_gradient`](Self::query_gradient) writes the dot products and the query's gradient
///   whole, never adding into what the tiles held.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitQueryGradientMicrokernel {
    /// The score's block: queries by a step's keys, the whole head dim deep.
    #[cube(comptime)]
    score: UnitRegistersMatmulMicrokernel,
    /// The block of the gradient against the probabilities: the score's, the whole value dim deep.
    #[cube(comptime)]
    score_gradient: UnitRegistersMatmulMicrokernel,
    /// The query gradient's block: queries by the whole head dim, a step's keys deep.
    #[cube(comptime)]
    query_gradient: UnitRegistersMatmulMicrokernel,
}

#[cube]
impl UnitQueryGradientMicrokernel {
    /// One unit's queries of one head, over `steps` of the queries' walk through `S`, the
    /// probabilities read back from each query's `logsumexp`. Run by one unit alone, which reads
    /// every input tile.
    ///
    /// # Assumptions
    ///
    /// - `queries` is the unit's region of a partitioning holding [`tiling`](Self::tiling) below
    ///   its units, `steps.first_step + steps.step_count <= queries.walk().total()`, and every
    ///   tile is windowed to it.
    /// - `bias` holds the masking at each score's own coordinates, and a key past the edge reads
    ///   zero and is masked there.
    /// - `logsumexp` is the forward's, and a row whose every key is masked holds its minimum.
    ///
    /// # Guarantees
    ///
    /// - `delta` holds each query's `Σ_dv out_gradient · out`, written before the walk.
    /// - `query_gradient` holds `scale · Σ_s probabilities ⊙ (out_gradient · valueᵀ − delta) · key`,
    ///   summed in `EA`.
    /// - It issues no barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn query_gradient<EA: Float>(
        &self,
        queries: &Region,
        query_gradient: &Tile,
        delta: &Tile,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        out: &Tile,
        out_gradient: &Tile,
        logsumexp: &Tile,
        bias: &Tile,
        steps: StepRange,
        scale: EA,
    ) {
        microkernel::unit_query_gradient::<EA>(
            queries,
            query_gradient,
            delta,
            query,
            key,
            value,
            out,
            out_gradient,
            logsumexp,
            bias,
            steps,
            scale,
            comptime!(UnitQueryGradientMicrokernel {
                score: self.score,
                score_gradient: self.score_gradient,
                query_gradient: self.query_gradient,
            }),
        )
    }
}

impl UnitQueryGradientMicrokernel {
    /// The levels inside one unit's queries, which a routine states the rest of the partitioning
    /// around: one step of keys against the queries of one head, the whole head and value dims,
    /// walked through all of `S`. Below a step lies a walk through `D`, one step of the whole
    /// head dim, inside which every multiplication contracts its block.
    pub fn tiling(&self) -> Levels {
        tiling(self)
    }

    /// Queries a unit owns.
    pub fn seq_q(&self) -> usize {
        self.score.block().rows.get()
    }

    /// Keys one step scores.
    pub fn seq_kv(&self) -> usize {
        self.score.block().columns.get()
    }
}

/// Its queries and keys.
impl core::fmt::Display for UnitQueryGradientMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        fmt(self, f)
    }
}

impl Microkernel for UnitQueryGradientMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = UnitQueryGradientMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the unit microkernel asks nothing of the hardware";

    /// Its listed settings ([`UnitQueryGradientMicrokernelSettings::LISTED`]).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::LISTED.into()
    }

    /// An item with a head and a value dim, each of whose products the shared unit microkernel
    /// serves.
    fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
        item.dims()?;
        UnitRegistersMatmulMicrokernel::admits(&item.score(Q))?;
        UnitRegistersMatmulMicrokernel::admits(&item.score_gradient(Q))?;
        UnitRegistersMatmulMicrokernel::admits(&item.query_gradient(item.sum))?;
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
                rows: settings.seq_q,
                columns,
                depth,
            };
            let best =
                |product, block| UnitRegistersMatmulMicrokernel::best(hw, &product, &block).ok();
            Some(Self {
                score: best(item.score(Q), block(settings.seq_kv, head))?,
                score_gradient: best(item.score_gradient(Q), block(settings.seq_kv, value))?,
                query_gradient: best(item.query_gradient(item.sum), block(head, settings.seq_kv))?,
            })
        });
        multiplications.into_iter()
    }

    /// Each multiplication's own, on the operands it binds; it writes the query's gradient along
    /// `D`. The dot product reads the output and its gradient a line of each at a time, so they
    /// share a width; the logsumexp and the dot products are read and written a value a query.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        let products =
            ProductBinder::owned_by_queries(self.score, self.score_gradient, self.query_gradient);
        vectorize(&products, vectorization);
    }

    /// The unit holds the three blocks at once: each block's registers, from the shared unit
    /// microkernel's count. Its steps' reads are its routine's to count, which places its units.
    fn estimate(
        &self,
        item: &AttentionBackwardWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        let held = HeldProduct::owned_by_queries(
            item,
            item.sum,
            self.score,
            self.score_gradient,
            self.query_gradient,
        );
        estimate.work = HeldProduct::unit_work(&held);
    }
}

/// [`UnitQueryGradientMicrokernel::tiling`]: a unit's queries against a step of keys, sized by
/// the score's and the score gradient's blocks, walked through `D` and `S`.
fn tiling(unit: &UnitQueryGradientMicrokernel) -> Levels {
    let (score, score_gradient) = (unit.score.block(), unit.score_gradient.block());
    Levels::leaf(&[
        (Q, score.rows.get()),
        (G, 1),
        (S, score.columns.get()),
        (D, score.depth.get()),
        (DV, score_gradient.depth.get()),
    ])
    .walk_every(&[D])
    .walk_every(&[S])
}

/// [`UnitQueryGradientMicrokernel::vectorize`]: each of its `products`' own, and the query's
/// rows.
fn vectorize(
    products: &[ProductBinder<UnitRegistersMatmulMicrokernel>],
    vectorization: &mut Vectorization<AttentionBackwardOperand>,
) {
    for product in products {
        product.bind(vectorization);
    }
    vectorization.restate(AttentionBackwardOperand::query_rows(), Some);
}

/// [`UnitQueryGradientMicrokernel`]'s `Display`: its queries, then the keys of a step.
fn fmt(unit: &UnitQueryGradientMicrokernel, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    write!(f, "queries={} keys={}", unit.seq_q(), unit.seq_kv())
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
        for settings in UnitQueryGradientMicrokernelSettings::LISTED {
            let unit = UnitQueryGradientMicrokernel::best(&hw, &item(), &settings);
            assert!(unit.is_ok(), "{settings}: {unit:?}");
        }
    }

    /// An item with no head or no value dim declines on its cause.
    #[test]
    fn an_empty_dim_declines() {
        let settings = UnitQueryGradientMicrokernelSettings::DEFAULT;
        for (head_dim, val_dim) in [(0, 64), (64, 0)] {
            let item = AttentionBackwardWorkItem {
                head_dim,
                val_dim,
                ..item()
            };
            let best = UnitQueryGradientMicrokernel::best(&devices::h100(), &item, &settings);
            assert_eq!(
                best,
                Err(ATTENTION_BACKWARD_NO_DIMS),
                "{head_dim}x{val_dim}"
            );
        }
    }
}
