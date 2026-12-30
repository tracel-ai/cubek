use cubecl::ir::{ElemType, FloatKind};
use cubek_test_utils::CatalogEntry;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RmsNormDtype {
    F16,
    Bf16,
    F32,
}

impl RmsNormDtype {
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
pub enum RmsNormOutput {
    Plain,
    EncodedNvfp4,
}

impl RmsNormOutput {
    pub fn as_tag(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::EncodedNvfp4 => "nvfp4",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RmsNormSpec {
    pub rows: usize,
    pub dim: usize,
    pub dtype: RmsNormDtype,
    pub output: RmsNormOutput,
    /// Whether the rows normalized are the sum of two inputs, the sum written too.
    pub residual: bool,
}

const SHAPES: &[(&str, usize, usize)] = &[
    ("decode_1x4096", 1, 4096),
    ("decode_8x4096", 8, 4096),
    ("decode_1x8192", 1, 8192),
    ("prefill_128x4096", 128, 4096),
    ("prefill_512x4096", 512, 4096),
    ("prefill_2048x4096", 2048, 4096),
];

const DTYPES: &[RmsNormDtype] = &[RmsNormDtype::F16, RmsNormDtype::Bf16, RmsNormDtype::F32];
const OUTPUTS: &[RmsNormOutput] = &[RmsNormOutput::Plain, RmsNormOutput::EncodedNvfp4];

pub fn problems() -> Vec<CatalogEntry<RmsNormSpec>> {
    let mut out = Vec::new();
    for &(tag, rows, dim) in SHAPES {
        for &dtype in DTYPES {
            for &output in OUTPUTS {
                for (prefix, residual) in [("", false), ("residual_", true)] {
                    out.push(CatalogEntry::new(
                        format!("{prefix}{tag}_{}_{}", output.as_tag(), dtype.as_tag()),
                        format!(
                            "{prefix}RMSNorm ({rows}x{dim}) {} [{}]",
                            output.as_tag(),
                            dtype.as_tag()
                        ),
                        RmsNormSpec {
                            rows,
                            dim,
                            dtype,
                            output,
                            residual,
                        },
                    ));
                }
            }
        }
    }
    out
}
