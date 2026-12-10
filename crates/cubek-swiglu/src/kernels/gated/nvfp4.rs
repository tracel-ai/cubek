//! NVFP4 layout and output descriptors for fused gated SwiGLU + NVFP4 quantization.

use crate::kernels::GatedSink;
use cubecl::ir::ElemType;
use cubecl::server::Handle;
use cubecl::tile::launch::Decline;
use cubek_microkernel::swiglu::cube::{
    Nvfp4OutputLayoutArgs, RowsNvfp4LayoutLaunch, TileOrderNvfp4LayoutLaunch,
};

/// Declined when a cube's role column extent is not a multiple of 64 (4 NVFP4 blocks = 1 `u32`
/// scale word).
pub const GATED_NVFP4_BOX_N_UNALIGNED: Decline = Decline::Unserved {
    why: "fused gated SwiGLU + NVFP4 requires each cube's role width to be a multiple of 64",
};

/// Declined when the output width or layout cannot hold whole 64-element NVFP4 scale words.
pub const GATED_NVFP4_LAYOUT_UNSERVED: Decline = Decline::Unserved {
    why: "fused gated SwiGLU + NVFP4 requires columns to be a multiple of 64 and aligned output tiles",
};

/// Declined on devices without plane shuffle instructions.
pub const GATED_NVFP4_NEEDS_PLANES: Decline = Decline::Unserved {
    why: "fused gated SwiGLU + NVFP4 requires plane shuffle instructions",
};

/// Host-side descriptor of how packed NVFP4 words and block-scale words are laid out in global
/// memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Nvfp4LayoutSpec {
    /// Row-major packed `u32` words and `u32` block-scale words.
    Rows {
        rows: usize,
        n_half: usize,
        row_words: usize,
        row_scale_words: usize,
    },
    /// Row-by-row tile order `(tile_k, tile_rows)` with optional strip stagger.
    TileOrder {
        rows: usize,
        n_half: usize,
        tile_k: usize,
        tile_rows: usize,
        strip_words: usize,
        strip_scale_words: usize,
    },
}

impl Nvfp4LayoutSpec {
    /// Dense row-major layout with contiguous row strides.
    pub fn dense_rows(rows: usize, n_half: usize) -> Self {
        Self::Rows {
            rows,
            n_half,
            row_words: n_half / 8,
            row_scale_words: n_half / 64,
        }
    }

    pub fn rows(self) -> usize {
        match self {
            Self::Rows { rows, .. } | Self::TileOrder { rows, .. } => rows,
        }
    }

    pub fn n_half(self) -> usize {
        match self {
            Self::Rows { n_half, .. } | Self::TileOrder { n_half, .. } => n_half,
        }
    }

    /// The sink tag distinguishing this layout in [`GatedProductKey`](crate::kernels::GatedProductKey).
    pub fn sink(self) -> GatedSink {
        match self {
            Self::Rows { .. } => GatedSink::SwigluNvfp4Rows,
            Self::TileOrder {
                tile_k, tile_rows, ..
            } => GatedSink::SwigluNvfp4TileOrder { tile_k, tile_rows },
        }
    }

    /// Validates layout invariants against the problem shape.
    ///
    /// # Errors
    ///
    /// [`GATED_NVFP4_LAYOUT_UNSERVED`] where columns, tile dimensions, or strides cannot hold
    /// whole 64-element NVFP4 scale words.
    pub fn validate(self) -> Result<(), Decline> {
        let (rows, n_half) = (self.rows(), self.n_half());
        if n_half == 0 || !n_half.is_multiple_of(64) {
            return Err(GATED_NVFP4_LAYOUT_UNSERVED);
        }
        match self {
            Self::Rows {
                row_words,
                row_scale_words,
                ..
            } => {
                if row_words < n_half / 8 || row_scale_words < n_half / 64 {
                    return Err(GATED_NVFP4_LAYOUT_UNSERVED);
                }
            }
            Self::TileOrder {
                tile_k,
                tile_rows,
                strip_words,
                strip_scale_words,
                ..
            } => {
                if tile_k == 0
                    || !tile_k.is_multiple_of(64)
                    || tile_rows == 0
                    || !n_half.is_multiple_of(tile_k)
                    || !rows.is_multiple_of(tile_rows)
                {
                    return Err(GATED_NVFP4_LAYOUT_UNSERVED);
                }
                let k_tiles = n_half / tile_k;
                let min_strip_words = k_tiles * tile_rows * (tile_k / 8);
                let min_strip_scale_words = k_tiles * tile_rows * (tile_k / 64);
                if strip_words < min_strip_words || strip_scale_words < min_strip_scale_words {
                    return Err(GATED_NVFP4_LAYOUT_UNSERVED);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn into_launch_args(self) -> Nvfp4OutputLayoutArgs {
        match self {
            Self::Rows {
                row_words,
                row_scale_words,
                ..
            } => Nvfp4OutputLayoutArgs::Rows(RowsNvfp4LayoutLaunch::new(
                row_words as u32,
                row_scale_words as u32,
            )),
            Self::TileOrder {
                tile_k,
                tile_rows,
                strip_words,
                strip_scale_words,
                ..
            } => Nvfp4OutputLayoutArgs::TileOrder(TileOrderNvfp4LayoutLaunch::new(
                tile_k,
                tile_rows,
                strip_words as u32,
                strip_scale_words as u32,
            )),
        }
    }
}

/// Output buffers and calibration bound for a fused gated SwiGLU + NVFP4 launch.
#[derive(Clone)]
pub struct GatedNvfp4Output {
    pub out_words: Handle,
    pub out_words_len: usize,
    pub out_scales: Handle,
    pub out_scales_len: usize,
    pub out_global_scale: Handle,
    pub bound: Handle,
    pub bound_elem: ElemType,
    pub layout: Nvfp4LayoutSpec,
}
