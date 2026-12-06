//! One gate as its launches read it ([`SwigluCall`]).

use cubecl::client::Client;
use cubek_matmul::kernels::tensor::PlainTensor;

/// One gate, `silu(gate) ⊙ up` over `both`, `(..., 2 · d)` laid out in pairs of runs of `run`
/// elements, `[g0 | u0 | g1 | u1 …]`, as a launch reads it: the fused rows on `client`'s device.
/// `[gate | up]` rows are one pair, `run = d` ([`in_halves`](Self::in_halves)).
#[derive(Clone)]
pub struct SwigluCall {
    pub client: Client,
    pub both: PlainTensor,
    pub run: usize,
}

impl SwigluCall {
    /// The gate of `both`, laid out `[gate | up]`: one pair, its run the half.
    pub fn in_halves(client: &Client, both: PlainTensor) -> Self {
        let shape = &both.binding.shape;
        let run = shape.last().map_or(0, |last| last / 2);
        Self {
            client: client.clone(),
            both,
            run,
        }
    }
}
