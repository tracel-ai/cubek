use crate::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubek_test_utils::CatalogEntry;

/// Quantization scheme exercised by a benchmark row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantSchemeKind {
    Q8sBlock32,
    Q4sBlock32,
    E4m3Block32,
    E2m1Block32,
    Nvfp4TwoLevel,
}

impl QuantSchemeKind {
    pub fn to_scheme(self) -> QuantScheme {
        match self {
            Self::Q8sBlock32 => QuantScheme::default()
                .with_value(QuantValue::Q8S)
                .with_levels([BlockScale::per_block([32], ScaleDtype::F32)])
                .with_store(QuantStore::PackedU32(0)),
            Self::Q4sBlock32 => QuantScheme::default()
                .with_value(QuantValue::Q4S)
                .with_levels([BlockScale::per_block([32], ScaleDtype::F32)])
                .with_store(QuantStore::PackedU32(0)),
            Self::E4m3Block32 => QuantScheme::default()
                .with_value(QuantValue::E4M3)
                .with_levels([BlockScale::per_block([32], ScaleDtype::F32)])
                .with_store(QuantStore::PackedU32(0)),
            Self::E2m1Block32 => QuantScheme::default()
                .with_value(QuantValue::E2M1)
                .with_levels([BlockScale::per_block([32], ScaleDtype::F32)])
                .with_store(QuantStore::PackedU32(0)),
            Self::Nvfp4TwoLevel => QuantScheme::default()
                .with_value(QuantValue::E2M1)
                .with_levels([
                    BlockScale::per_block([16], ScaleDtype::UE4M3),
                    BlockScale::per_tensor(ScaleDtype::F32),
                ])
                .with_store(QuantStore::PackedU32(0)),
        }
    }

    pub fn as_tag(self) -> &'static str {
        match self {
            Self::Q8sBlock32 => "q8s_b32",
            Self::Q4sBlock32 => "q4s_b32",
            Self::E4m3Block32 => "e4m3_b32",
            Self::E2m1Block32 => "e2m1_b32",
            Self::Nvfp4TwoLevel => "nvfp4_2lvl",
        }
    }

    pub fn as_label(self) -> &'static str {
        match self {
            Self::Q8sBlock32 => "Q8S block32",
            Self::Q4sBlock32 => "Q4S block32",
            Self::E4m3Block32 => "E4M3 block32",
            Self::E2m1Block32 => "E2M1 block32",
            Self::Nvfp4TwoLevel => "NVFP4 two-level (E2M1 b16 UE4M3 + tensor F32)",
        }
    }
}

/// One 2D tensor shape paired with its quantization scheme.
#[derive(Debug, Clone, Copy)]
pub struct QuantSpec {
    pub rows: usize,
    pub cols: usize,
    pub kind: QuantSchemeKind,
}

const SHAPES: &[(&str, usize, usize)] = &[
    ("decode_4096", 1, 4096),
    ("prefill_1024x4096", 1024, 4096),
    ("square_4096", 4096, 4096),
    ("ffn_4096x11008", 4096, 11008),
];

const KINDS: &[QuantSchemeKind] = &[
    QuantSchemeKind::Q8sBlock32,
    QuantSchemeKind::Q4sBlock32,
    QuantSchemeKind::E4m3Block32,
    QuantSchemeKind::E2m1Block32,
    QuantSchemeKind::Nvfp4TwoLevel,
];

pub fn problems() -> Vec<CatalogEntry<QuantSpec>> {
    let mut out = Vec::with_capacity(SHAPES.len() * KINDS.len());
    for &(shape_tag, rows, cols) in SHAPES {
        for &kind in KINDS {
            out.push(CatalogEntry::new(
                format!("{}_{shape_tag}", kind.as_tag()),
                format!("{} ({rows}x{cols})", kind.as_label()),
                QuantSpec { rows, cols, kind },
            ));
        }
    }
    out
}
