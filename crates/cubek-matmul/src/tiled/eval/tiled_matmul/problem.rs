use cubek_test_utils::CatalogEntry;

/// Operand format exercised by a `tiled_matmul` benchmark row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiledMatmulFormat {
    Bf16,
    Fp8PerRow,
    /// A `bf16` activation beside an FP8 weight stated as blocks: `ue8m0` scales all one, and one
    /// `f32` scale a row outside them.
    Fp8UnitBlocksWeightOnly,
    /// The same weight beside FP8 rows.
    Fp8UnitBlocksBoth,
    Nvfp4WeightOnly,
    Nvfp4Both,
    Mxfp4WeightOnly,
    Mxfp4Both,
    Mxfp8WeightOnly,
    Mxfp8Both,
    C32,
}

impl TiledMatmulFormat {
    pub fn as_tag(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8PerRow => "fp8",
            Self::Fp8UnitBlocksWeightOnly => "fp8_unit_blocks_w8a16",
            Self::Fp8UnitBlocksBoth => "fp8_unit_blocks_w8a8",
            Self::Nvfp4WeightOnly => "nvfp4_w4a16",
            Self::Nvfp4Both => "nvfp4_w4a4",
            Self::Mxfp4WeightOnly => "mxfp4_w4a16",
            Self::Mxfp4Both => "mxfp4_w4a4",
            Self::Mxfp8WeightOnly => "mxfp8_w8a16",
            Self::Mxfp8Both => "mxfp8_w8a8",
            Self::C32 => "c32",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TiledMatmulSpec {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub format: TiledMatmulFormat,
}

const SHAPES: &[(&str, usize, usize, usize)] = &[
    ("decode_1x4096x4096", 1, 4096, 4096),
    ("decode_4x4096x4096", 4, 4096, 4096),
    ("decode_1x11008x4096", 1, 11008, 4096),
    ("prefill_128x4096x4096", 128, 4096, 4096),
    ("prefill_512x4096x4096", 512, 4096, 4096),
    ("prefill_2048x4096x4096", 2048, 4096, 4096),
];

const FORMATS: &[TiledMatmulFormat] = &[
    TiledMatmulFormat::Bf16,
    TiledMatmulFormat::Fp8PerRow,
    TiledMatmulFormat::Fp8UnitBlocksWeightOnly,
    TiledMatmulFormat::Fp8UnitBlocksBoth,
    TiledMatmulFormat::Nvfp4WeightOnly,
    TiledMatmulFormat::Nvfp4Both,
    TiledMatmulFormat::Mxfp4WeightOnly,
    TiledMatmulFormat::Mxfp4Both,
    TiledMatmulFormat::Mxfp8WeightOnly,
    TiledMatmulFormat::Mxfp8Both,
    TiledMatmulFormat::C32,
];

pub fn problems() -> Vec<CatalogEntry<TiledMatmulSpec>> {
    let mut out = Vec::with_capacity(SHAPES.len() * FORMATS.len());
    for &(tag, m, n, k) in SHAPES {
        for &format in FORMATS {
            out.push(CatalogEntry::new(
                format!("{tag}_{}", format.as_tag()),
                format!("TiledMatmul ({m}x{n}x{k}) [{}]", format.as_tag()),
                TiledMatmulSpec { m, n, k, format },
            ));
        }
    }
    out
}
