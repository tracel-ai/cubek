use super::{MatmulCall, MatmulCallInput};
use crate::kernels::PlaneDequantizeMatmulRoutine;
use crate::kernels::tensor::{PlainTensor, StoredRead, StoredTensor};
use cubecl::tile::launch::Decline;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::plan::{Declined, Step};

/// Every packed input decoded into a float one of the call's element by this crate's decode
/// ([`PlaneDequantizeMatmulRoutine`]), or by the framework's dequantize where the decode declines
/// it, and every scaled input dequantized by the framework. A float input passes through as it is.
pub struct Decoded;

/// Every packed or scaled input dequantized by the framework into a float one of the call's element: what a
/// scheme no kernel here reads goes through. A float input passes through as it is.
pub struct FrameworkDequantized;

/// A packed input the framework is not asked about.
const NO_FRAMEWORK_DEQUANTIZE: Decline = Decline::Unserved {
    why: "the caller states no framework dequantize for this packed input",
};

/// A packed input stored in tiles that the decode declines, which the framework's dequantize is
/// not asked about: it reads a buffer by its strides alone, and would answer wrong.
const TILED_INPUT_UNDECODED: Decline = Decline::Unserved {
    why: "a packed input stored in tiles is decoded by this crate's decode alone, and it declines \
          this one",
};

impl Decoded {
    /// `input`, one of `call`'s, decoded where it is packed: what a candidate that decodes one
    /// input and reads the other as stored decodes.
    ///
    /// # Errors
    ///
    /// A [`Decline::Broken`] of the decode, as it is. Where the decode declines the input:
    /// [`TILED_INPUT_UNDECODED`] with the decode's reason for an input stored in tiles, and where
    /// the caller states no framework dequantize for it, why that declines.
    pub fn input(
        &self,
        call: &MatmulCall,
        input: &MatmulCallInput,
    ) -> Result<MatmulCallInput, Declined> {
        match input.tensor.read() {
            StoredRead::Float => Ok(input.clone()),
            StoredRead::ScalesAlong(_) => {
                framework_dequantized(input).map_err(|why| why.to_string())
            }
            StoredRead::Blocks(_) => decoded(call, input, &input.tensor),
        }
        .map_err(|why| Declined {
            plan: self.name(),
            why,
        })
    }
}

impl Step<MatmulCall> for Decoded {
    /// # Errors
    ///
    /// As [`Decoded::input`].
    fn apply(&self, call: &MatmulCall) -> Result<MatmulCall, Declined> {
        Ok(MatmulCall {
            lhs: self.input(call, &call.lhs)?,
            rhs: self.input(call, &call.rhs)?,
            ..call.clone()
        })
    }

    fn name(&self) -> String {
        "decoded".to_string()
    }
}

impl Step<MatmulCall> for FrameworkDequantized {
    fn apply(&self, call: &MatmulCall) -> Result<MatmulCall, Declined> {
        let dequantized = |input: &MatmulCallInput| match input.tensor.read() {
            StoredRead::Float => Ok(input.clone()),
            StoredRead::ScalesAlong(_) | StoredRead::Blocks(_) => framework_dequantized(input)
                .map_err(|why| Declined {
                    plan: self.name(),
                    why: why.to_string(),
                }),
        };
        Ok(MatmulCall {
            lhs: dequantized(&call.lhs)?,
            rhs: dequantized(&call.rhs)?,
            ..call.clone()
        })
    }

    fn name(&self) -> String {
        "framework-dequantized".to_string()
    }
}

/// `packed`, `input`'s words, decoded by this crate's decode, or by the framework's dequantize
/// where the decode declines an input not stored in tiles.
fn decoded(
    call: &MatmulCall,
    input: &MatmulCallInput,
    packed: &StoredTensor,
) -> Result<MatmulCallInput, String> {
    match decode(call, packed) {
        Ok(decoded) => Ok(decoded),
        Err(why) if why.is_broken() => Err(why.to_string()),
        Err(why) if packed.values().is_tiled() => Err(format!("{TILED_INPUT_UNDECODED}: {why}")),
        Err(_) => framework_dequantized(input).map_err(|why| why.to_string()),
    }
}

/// `packed` decoded by this crate's decode into a float input of the call's element.
///
/// The decode names a packed matrix's dimensions `K` and `N`: an `[m, k]` input's rows are its `N`,
/// and the `[k, rows]` it writes is read back transposed.
fn decode(call: &MatmulCall, packed: &StoredTensor) -> Result<MatmulCallInput, Decline> {
    let matrix = packed.clone().renamed(M, N);
    let laid_along_k = matrix.dimensions()[0] == K;
    let handle = PlaneDequantizeMatmulRoutine.launch_on(
        &call.hw,
        &call.client,
        matrix,
        call.out,
        &PlaneDequantizeMatmulRoutine::for_hardware(&call.hw),
    )?;
    let decoded = PlainTensor::of_handle(handle);
    Ok(MatmulCallInput::plain(match laid_along_k {
        true => decoded,
        false => decoded.transposed(),
    }))
}

/// `input` dequantized by the framework, as its caller bound it.
fn framework_dequantized(input: &MatmulCallInput) -> Result<MatmulCallInput, Decline> {
    let dequantize = input
        .framework_dequantize
        .as_ref()
        .ok_or(NO_FRAMEWORK_DEQUANTIZE)?;
    dequantize().map(MatmulCallInput::plain)
}
