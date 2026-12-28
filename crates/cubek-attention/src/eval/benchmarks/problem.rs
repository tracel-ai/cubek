use cubecl::ir::{ElemType, FloatKind};
use cubek_std::band::{BandAnchor as QueryPlacement, BandVisibility as AttentionVisibility};
use cubek_test_utils::CatalogEntry;

/// Query and output element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionDtype {
    F16,
    Bf16,
    F32,
}

impl AttentionDtype {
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

/// How the KV cache is stored for a benchmark row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualContractCacheKind {
    Dense,
    Paged16,
    Fp8E4m3,
    Packed4Bit { qjl: bool },
}

impl DualContractCacheKind {
    pub fn as_tag(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Paged16 => "paged16",
            Self::Fp8E4m3 => "e4m3_kv",
            Self::Packed4Bit { qjl: false } => "packed4",
            Self::Packed4Bit { qjl: true } => "packed4_qjl",
        }
    }
}

/// One forward attention benchmark problem.
#[derive(Debug, Clone, Copy)]
pub struct AttentionSpec {
    pub batch: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub seq_q: usize,
    pub seq_kv: usize,
    pub head_dim: usize,
    pub dtype: AttentionDtype,
    pub visibility: AttentionVisibility,
    pub cache: DualContractCacheKind,
}

const CAUSAL: AttentionVisibility = AttentionVisibility::Causal {
    anchor: QueryPlacement::Last,
};

const DTYPES: &[AttentionDtype] = &[
    AttentionDtype::F16,
    AttentionDtype::Bf16,
    AttentionDtype::F32,
];

const CACHES: &[DualContractCacheKind] = &[
    DualContractCacheKind::Dense,
    DualContractCacheKind::Paged16,
    DualContractCacheKind::Fp8E4m3,
    DualContractCacheKind::Packed4Bit { qjl: false },
    DualContractCacheKind::Packed4Bit { qjl: true },
];

struct ShapeEntry {
    tag: &'static str,
    label: &'static str,
    batch: usize,
    heads: usize,
    kv_heads: usize,
    seq_q: usize,
    seq_kv: usize,
    head_dim: usize,
    visibility: AttentionVisibility,
}

pub fn problems() -> Vec<CatalogEntry<AttentionSpec>> {
    let shapes: &[ShapeEntry] = &[
        ShapeEntry {
            tag: "prefill_gqa_512",
            label: "Prefill GQA (b=1 h=32 kv=8 q=512 kv=512 d=128)",
            batch: 1,
            heads: 32,
            kv_heads: 8,
            seq_q: 512,
            seq_kv: 512,
            head_dim: 128,
            visibility: CAUSAL,
        },
        ShapeEntry {
            tag: "prefill_gqa_2048",
            label: "Prefill GQA (b=1 h=32 kv=8 q=2048 kv=2048 d=128)",
            batch: 1,
            heads: 32,
            kv_heads: 8,
            seq_q: 2048,
            seq_kv: 2048,
            head_dim: 128,
            visibility: CAUSAL,
        },
        ShapeEntry {
            tag: "prefill_full_512",
            label: "Prefill full (b=2 h=16 kv=16 q=512 kv=512 d=64)",
            batch: 2,
            heads: 16,
            kv_heads: 16,
            seq_q: 512,
            seq_kv: 512,
            head_dim: 64,
            visibility: AttentionVisibility::All,
        },
        ShapeEntry {
            tag: "decode_gqa_1024",
            label: "Decode GQA (b=1 h=32 kv=8 q=1 kv=1024 d=128)",
            batch: 1,
            heads: 32,
            kv_heads: 8,
            seq_q: 1,
            seq_kv: 1024,
            head_dim: 128,
            visibility: CAUSAL,
        },
        ShapeEntry {
            tag: "decode_gqa_4096",
            label: "Decode GQA (b=1 h=32 kv=8 q=1 kv=4096 d=128)",
            batch: 1,
            heads: 32,
            kv_heads: 8,
            seq_q: 1,
            seq_kv: 4096,
            head_dim: 128,
            visibility: CAUSAL,
        },
        ShapeEntry {
            tag: "decode_gqa_b8_2048",
            label: "Decode GQA (b=8 h=32 kv=8 q=1 kv=2048 d=128)",
            batch: 8,
            heads: 32,
            kv_heads: 8,
            seq_q: 1,
            seq_kv: 2048,
            head_dim: 128,
            visibility: CAUSAL,
        },
    ];

    let mut out = Vec::with_capacity(shapes.len() * DTYPES.len() * CACHES.len());
    for shape in shapes {
        for &dtype in DTYPES {
            for &cache in CACHES {
                out.push(CatalogEntry::new(
                    format!("{}_{}_{}", shape.tag, cache.as_tag(), dtype.as_tag()),
                    format!("{} {} [{}]", shape.label, cache.as_tag(), dtype.as_tag()),
                    AttentionSpec {
                        batch: shape.batch,
                        heads: shape.heads,
                        kv_heads: shape.kv_heads,
                        seq_q: shape.seq_q,
                        seq_kv: shape.seq_kv,
                        head_dim: shape.head_dim,
                        dtype,
                        visibility: shape.visibility,
                        cache,
                    },
                ));
            }
        }
    }
    out
}
