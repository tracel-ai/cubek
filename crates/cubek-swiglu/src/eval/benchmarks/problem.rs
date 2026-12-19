use cubecl::ir::{ElemType, FloatKind};
use cubek_test_utils::CatalogEntry;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwigluDtype {
    F16,
    Bf16,
    F32,
}

impl SwigluDtype {
    pub fn as_elem(self) -> ElemType {
        match self {
            Self::F16 => ElemType::Float(FloatKind::F16),
            Self::Bf16 => ElemType::Float(FloatKind::BF16),
            Self::F32 => ElemType::Float(FloatKind::F32),
        }
    }

    pub fn as_tag(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwigluKind {
    StandalonePlain,
    StandaloneNvfp4,
    GatedMatmulFloat { k: usize },
    GatedMatmulNvfp4 { k: usize },
}

impl SwigluKind {
    pub fn as_tag(self) -> &'static str {
        match self {
            Self::StandalonePlain => "plain",
            Self::StandaloneNvfp4 => "nvfp4",
            Self::GatedMatmulFloat { .. } => "gated_float",
            Self::GatedMatmulNvfp4 { .. } => "gated_nvfp4",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SwigluSpec {
    pub rows: usize,
    /// Output (half) width: for standalone SwiGLU the fused input is `[rows, 2 * dim]`; for gated
    /// matmul the paired gate/up weight is `[k, 2 * dim]`.
    pub dim: usize,
    pub dtype: SwigluDtype,
    pub kind: SwigluKind,
}

const DTYPES: &[SwigluDtype] = &[SwigluDtype::F16, SwigluDtype::Bf16, SwigluDtype::F32];

pub fn problems() -> Vec<CatalogEntry<SwigluSpec>> {
    let mut out = Vec::new();
    let standalone_shapes: &[(&str, usize, usize)] = &[
        ("decode_1x4096", 1, 4096),
        ("decode_1x11008", 1, 11008),
        ("prefill_128x4096", 128, 4096),
        ("prefill_512x11008", 512, 11008),
    ];
    for &(tag, rows, dim) in standalone_shapes {
        for &dtype in DTYPES {
            for kind in [SwigluKind::StandalonePlain, SwigluKind::StandaloneNvfp4] {
                out.push(CatalogEntry::new(
                    format!("{tag}_{}_{}", kind.as_tag(), dtype.as_tag()),
                    format!(
                        "SwiGLU ({rows}x{dim}) {} [{}]",
                        kind.as_tag(),
                        dtype.as_tag()
                    ),
                    SwigluSpec {
                        rows,
                        dim,
                        dtype,
                        kind,
                    },
                ));
            }
        }
    }
    let gated_shapes: &[(&str, usize, usize, usize)] = &[
        ("decode_1x4096_k4096", 1, 4096, 4096),
        ("prefill_128x4096_k4096", 128, 4096, 4096),
        ("prefill_512x5120_k4096", 512, 5120, 4096),
    ];
    for &(tag, rows, dim, k) in gated_shapes {
        for &dtype in DTYPES {
            for kind in [
                SwigluKind::GatedMatmulFloat { k },
                SwigluKind::GatedMatmulNvfp4 { k },
            ] {
                out.push(CatalogEntry::new(
                    format!("{tag}_{}_{}", kind.as_tag(), dtype.as_tag()),
                    format!(
                        "Gated SwiGLU ({rows}x{dim}, k={k}) {} [{}]",
                        kind.as_tag(),
                        dtype.as_tag()
                    ),
                    SwigluSpec {
                        rows,
                        dim,
                        dtype,
                        kind,
                    },
                ));
            }
        }
    }
    out
}
