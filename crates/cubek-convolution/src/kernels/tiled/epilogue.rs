use super::{G, OUT};
use cubecl::prelude::TensorBinding;
use cubecl::tile::{Dimension, Region};
use cubecl::{self as cubecl, cube, prelude::*};

/// The output dimension along a sequence.
const ROWS: Dimension = OUT[0];

/// The function a per-channel forward applies to each cell's sum before its other terms.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ConvActivation {
    #[default]
    Identity,
    Silu,
}

/// What a per-channel forward does to each cell after the sum, in `f32`:
/// `out = gate * scale * (activation(sum + bias) + residual * x)`, `x` the row's own input. With
/// `round_to_element`, the value is rounded to the input's element before and after a SiLU, as
/// composed tensor ops hold it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ConvEpilogue {
    pub bias: bool,
    pub activation: ConvActivation,
    pub residual: bool,
    pub gate: bool,
    pub round_to_element: bool,
}

/// The operands of a [`ConvEpilogue`]: a bias `[channels]` and a gate of the output's shape, both
/// dense and of the output's element, and the factor of the sum and the residual.
#[derive(Clone)]
pub struct ConvEpilogueTensors {
    pub bias: Option<TensorBinding>,
    pub gate: Option<TensorBinding>,
    pub activation: ConvActivation,
    pub residual: bool,
    pub scale: f32,
    pub round_to_element: bool,
}

impl ConvEpilogueTensors {
    /// The epilogue these operands state.
    pub fn epilogue(&self) -> ConvEpilogue {
        ConvEpilogue {
            bias: self.bias.is_some(),
            activation: self.activation,
            residual: self.residual,
            gate: self.gate.is_some(),
            round_to_element: self.round_to_element,
        }
    }
}

/// Whether `plane`'s box starts inside each `bounded` dimension's extent.
#[allow(
    clippy::needless_range_loop,
    reason = "the index also reads the extents, a runtime sequence"
)]
#[cube]
pub fn plane_inside(
    plane: &Region,
    #[comptime] bounded: Vec<Dimension>,
    extents: &Sequence<usize>,
) -> bool {
    let mut inside = true;
    #[unroll]
    for i in 0..bounded.len() {
        let dimension = comptime!(bounded[i]);
        inside = inside && plane.origin(dimension) < *extents.index(i);
    }
    inside
}

/// The epilogue applied to the cells each unit of `plane` wrote, read back as lines of `M`
/// channels: `unit_rows` rows from the unit's along a sequence, below `row_count`, at buffer rows
/// from `row_base`, and the unit's `unit_lines` lines of channels. A plane's box holds one
/// sequence.
///
/// # Assumptions
///
/// Every cell of `plane` is written, the output and the input are dense rows of `channels`
/// channels, `M` divides the unit block's columns and `channels`.
#[allow(
    clippy::too_many_arguments,
    clippy::clone_on_copy,
    reason = "the cube macro expands no dereference of a comptime option, only its clone"
)]
#[cube]
pub fn plane_epilogue<EL: Numeric, EO: Float, M: Size>(
    plane: &Region,
    out: &mut Tensor<Vector<EO, M>>,
    input: &Tensor<Vector<EL, M>>,
    bias: &ComptimeOption<&Tensor<Vector<EO, M>>>,
    gate: &ComptimeOption<&Tensor<Vector<EO, M>>>,
    scale: f32,
    row_base: usize,
    row_count: usize,
    channels: usize,
    #[comptime] epilogue: ConvEpilogue,
    #[comptime] unit_rows: usize,
    #[comptime] unit_lines: usize,
) {
    sync_plane_storage();
    let lines_a_row = channels / M::value();
    for unit in plane {
        let first_row = unit.origin(ROWS);
        let first_line = unit.origin(G) / M::value();
        #[unroll]
        for i in 0..unit_rows {
            let row = first_row + i;
            if row < row_count {
                let at_row = (row_base + row) * lines_a_row;
                for line in first_line..first_line + unit_lines {
                    if line < lines_a_row {
                        let at = at_row + line;
                        let zero = Vector::<EO, M>::cast_from(0.0f32);
                        let bias_line = bias
                            .clone()
                            .map::<Vector<EO, M>, _>(|bias| bias[line])
                            .unwrap_or(zero);
                        let gate_line = gate
                            .clone()
                            .map::<Vector<EO, M>, _>(|gate| gate[at])
                            .unwrap_or(zero);
                        out[at] = epilogue_line::<EL, EO, M>(
                            out[at],
                            bias_line,
                            input[at],
                            gate_line,
                            scale,
                            epilogue,
                        );
                    }
                }
            }
        }
    }
}

/// `gate * scale * (activation(sum + bias) + residual * x)` of a line, each lane in `f32`, rounded
/// to `EL` around a SiLU where `round_to_element`, then once to `EO`.
#[cube]
fn epilogue_line<EL: Numeric, EO: Float, M: Size>(
    sum: Vector<EO, M>,
    bias: Vector<EO, M>,
    x: Vector<EL, M>,
    gate: Vector<EO, M>,
    scale: f32,
    #[comptime] epilogue: ConvEpilogue,
) -> Vector<EO, M> {
    let mut line = Vector::<EO, M>::cast_from(0.0f32);
    #[unroll]
    for lane in 0..M::value() {
        let mut value = f32::cast_from(sum.extract(lane));
        if comptime!(epilogue.bias) {
            value += f32::cast_from(bias.extract(lane));
        }
        if comptime!(epilogue.activation == ConvActivation::Silu) {
            value = rounded::<EL>(value, comptime!(epilogue.round_to_element));
            value *= 1.0f32 / (1.0f32 + (-value).exp());
            value = rounded::<EL>(value, comptime!(epilogue.round_to_element));
        }
        if comptime!(epilogue.residual) {
            value += f32::cast_from(x.extract(lane));
        }
        value *= scale;
        if comptime!(epilogue.gate) {
            value *= f32::cast_from(gate.extract(lane));
        }
        line.insert(lane, EO::cast_from(value));
    }
    line
}

/// `value` rounded to `EL` where `round`.
#[cube]
fn rounded<EL: Numeric>(value: f32, #[comptime] round: bool) -> f32 {
    let mut value = value;
    if comptime!(round) {
        value = f32::cast_from(EL::cast_from(value));
    }
    value
}

/// The width of the lines an epilogue reads: one where there is none, else the widest that divides
/// both a unit block's `columns` and the input's `width`, so no two units touch one line.
pub fn epilogue_width(columns: usize, width: usize, epilogue: bool) -> usize {
    match epilogue {
        true => gcd(columns, width),
        false => 1,
    }
}

fn gcd(a: usize, b: usize) -> usize {
    match b {
        0 => a,
        _ => gcd(b, a % b),
    }
}
