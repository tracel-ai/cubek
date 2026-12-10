//! What tells two gated products apart for a caller that measures the routines
//! ([`GatedProductKey`]).

use cubecl::{self as cubecl, AutotuneKey};
use cubek_matmul::kernels::MatmulTuneKey;
use serde::{Deserialize, Serialize};

/// What makes two gated products want the same kernel: the plain product's key, its `n` every
/// role's columns, and the sink the product drains into.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct GatedProductKey {
    pub product: MatmulTuneKey,
    pub sink: GatedSink,
}

/// The sink a gated product drains into, named in its key so that another gate gets a key of its
/// own.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, Serialize, Deserialize)]
pub enum GatedSink {
    /// `silu(gate) ⊙ up`.
    Swiglu,
    /// `silu(gate) ⊙ up`, also recording the half's largest magnitude.
    SwigluAmax,
    /// `silu(gate) ⊙ up`, quantized in registers to row-major NVFP4.
    SwigluNvfp4Rows,
    /// `silu(gate) ⊙ up`, quantized in registers to row-by-row tile-order `(tile_k, tile_rows)`
    /// NVFP4.
    SwigluNvfp4TileOrder { tile_k: usize, tile_rows: usize },
}

impl GatedSink {
    /// Whether this sink writes packed NVFP4 directly without an intermediate float `half`.
    pub fn is_nvfp4(self) -> bool {
        matches!(
            self,
            Self::SwigluNvfp4Rows | Self::SwigluNvfp4TileOrder { .. }
        )
    }
}
