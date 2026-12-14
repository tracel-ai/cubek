//! What tells two gated products apart for a caller that measures the routines
//! ([`GatedProductKey`]).

use crate::kernels::{GateActivation, GatedEpilogue, GatedQuantizedLayout};
use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::launch::Decline;
use cubecl::{self as cubecl, AutotuneKey};
use cubek_matmul::kernels::MatmulKey;
use cubek_microkernel::swiglu::cube::Nvfp4Packing;
use serde::{Deserialize, Serialize};

/// Declined when a gated product's output is quantized under a scheme other than NVFP4, the one
/// scheme its quantized sink writes.
pub const GATED_SCHEME_UNSERVED: Decline = Decline::Unserved {
    why: "the gated product quantizes its output under NVFP4 alone, and this output is stated under another scheme",
};

/// Declined when a gated product's output is quantized and also records its largest magnitude,
/// which only its float sink records.
pub const GATED_QUANTIZED_AMAX_UNSERVED: Decline = Decline::Unserved {
    why: "the gated product records amax only while writing a float output, and this quantized output also asks for it",
};

/// What makes two gated products want the same kernel: the plain product's key, its `n` every
/// role's columns, and the sink the product drains into.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct GatedProductKey {
    pub product: MatmulKey,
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

/// The sink an epilogue drains into: the one its problem's key names and its blueprint's mode.
///
/// The conversion is fallible, never total: an output quantized under a scheme no sink packs, or
/// a quantized output that also records `amax`, has no sink. Mapping either onto an existing sink
/// would give two different calls one key, and a race's cache entry for one would answer the
/// other.
impl TryFrom<&GatedEpilogue> for GatedSink {
    type Error = Decline;

    /// # Errors
    ///
    /// [`GATED_SCHEME_UNSERVED`] where the output is quantized under a scheme other than NVFP4;
    /// then [`GATED_QUANTIZED_AMAX_UNSERVED`] where a quantized output also records `amax`.
    fn try_from(epilogue: &GatedEpilogue) -> Result<Self, Decline> {
        match epilogue.activation {
            GateActivation::Silu => {
                Self::of_silu_gate(epilogue.amax, epilogue.output.as_quantized())
            }
        }
    }
}

impl GatedSink {
    /// The sink of a product gated by SiLU that records its output's largest magnitude where
    /// `amax`, into a float output where `quantized` is `None`, else into an output quantized
    /// under its scheme and laid out as its layout. It reads no alignment: two outputs that differ
    /// only in where their buffers lie drain into one sink.
    ///
    /// # Errors
    ///
    /// [`GATED_SCHEME_UNSERVED`] where the output is quantized under a scheme other than NVFP4;
    /// then [`GATED_QUANTIZED_AMAX_UNSERVED`] where a quantized output also records `amax`.
    pub(crate) fn of_silu_gate(
        amax: bool,
        quantized: Option<(&QuantScheme, GatedQuantizedLayout)>,
    ) -> Result<Self, Decline> {
        match quantized {
            None => Ok(match amax {
                false => Self::Swiglu,
                true => Self::SwigluAmax,
            }),
            Some((scheme, layout)) => Self::of_quantized_silu_gate(amax, scheme, layout),
        }
    }

    fn of_quantized_silu_gate(
        amax: bool,
        scheme: &QuantScheme,
        layout: GatedQuantizedLayout,
    ) -> Result<Self, Decline> {
        if Nvfp4Packing::try_from_scheme(scheme).is_none() {
            return Err(GATED_SCHEME_UNSERVED);
        }
        if amax {
            return Err(GATED_QUANTIZED_AMAX_UNSERVED);
        }
        Ok(match layout {
            GatedQuantizedLayout::Rows => Self::SwigluNvfp4Rows,
            GatedQuantizedLayout::TileOrder { tile_k, tile_rows } => {
                Self::SwigluNvfp4TileOrder { tile_k, tile_rows }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::GatedOutputFormat;
    use cubecl::tile::layout::ElemAlignment;
    use cubek_std::layout::tile_order;

    const TILE_ORDER: GatedQuantizedLayout = GatedQuantizedLayout::TileOrder {
        tile_k: 128,
        tile_rows: 16,
    };

    fn epilogue(amax: bool, output: GatedOutputFormat) -> GatedEpilogue {
        GatedEpilogue {
            activation: GateActivation::Silu,
            amax,
            output,
        }
    }

    fn float(alignment: ElemAlignment, start_bytes: u64) -> GatedOutputFormat {
        GatedOutputFormat::Float {
            alignment,
            start_bytes,
        }
    }

    fn quantized(scheme: QuantScheme, layout: GatedQuantizedLayout) -> GatedOutputFormat {
        GatedOutputFormat::Quantized { scheme, layout }
    }

    /// A float output drains into the sink that records `amax` or not, wherever its half lies,
    /// and an NVFP4 output into the sink of its layout.
    #[test]
    fn an_epilogue_drains_into_the_sink_of_its_amax_and_its_layout() {
        let nvfp4 = QuantScheme::nvfp4();
        let dense = float(ElemAlignment::dense_rows(96), 0);
        let offset = float(ElemAlignment::ONE, 2);
        for (epilogue, sink) in [
            (epilogue(false, dense), GatedSink::Swiglu),
            (epilogue(false, offset), GatedSink::Swiglu),
            (epilogue(true, dense), GatedSink::SwigluAmax),
            (epilogue(true, offset), GatedSink::SwigluAmax),
            (
                epilogue(false, quantized(nvfp4, GatedQuantizedLayout::Rows)),
                GatedSink::SwigluNvfp4Rows,
            ),
            (
                epilogue(false, quantized(nvfp4, TILE_ORDER)),
                GatedSink::SwigluNvfp4TileOrder {
                    tile_k: 128,
                    tile_rows: 16,
                },
            ),
        ] {
            assert_eq!(GatedSink::try_from(&epilogue), Ok(sink), "{epilogue:?}");
        }
    }

    /// An output quantized under any scheme other than NVFP4 drains into no sink, whether or not
    /// it records `amax`: the scheme is read first.
    #[test]
    fn an_output_quantized_under_another_scheme_drains_into_no_sink() {
        for scheme in [
            tile_order::nvfp4_row_scheme(),
            tile_order::nvfp4_scheme(),
            QuantScheme::mxfp4_row_factored(),
        ] {
            for (amax, layout) in [
                (false, GatedQuantizedLayout::Rows),
                (true, GatedQuantizedLayout::Rows),
                (false, TILE_ORDER),
            ] {
                let epilogue = epilogue(amax, quantized(scheme, layout));
                assert_eq!(
                    GatedSink::try_from(&epilogue),
                    Err(GATED_SCHEME_UNSERVED),
                    "{epilogue:?}"
                );
            }
        }
    }

    /// An NVFP4 output that also records `amax` drains into no sink.
    #[test]
    fn a_quantized_output_that_records_amax_drains_into_no_sink() {
        for layout in [GatedQuantizedLayout::Rows, TILE_ORDER] {
            let epilogue = epilogue(true, quantized(QuantScheme::nvfp4(), layout));
            assert_eq!(
                GatedSink::try_from(&epilogue),
                Err(GATED_QUANTIZED_AMAX_UNSERVED),
                "{epilogue:?}"
            );
        }
    }
}
