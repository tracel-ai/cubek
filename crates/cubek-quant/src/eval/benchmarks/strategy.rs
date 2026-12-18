use cubek_test_utils::CatalogEntry;

/// Whether a benchmark row measures quantization or dequantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantStrategy {
    Quantize,
    Dequantize,
}

pub fn strategies() -> Vec<CatalogEntry<QuantStrategy>> {
    vec![
        CatalogEntry::new("quantize", "Quantize", QuantStrategy::Quantize),
        CatalogEntry::new("dequantize", "Dequantize", QuantStrategy::Dequantize),
    ]
}
