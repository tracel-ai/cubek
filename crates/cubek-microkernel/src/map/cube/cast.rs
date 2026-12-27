use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube};

/// Cube-scope tile cast microkernel decoding a scaled tile directly into a floating-point output
/// tile via [`Tile::dequantize_from`].
///
/// # Assumptions
///
/// - `input` is a tile carrying fields of a native quantization scheme under its scale tile.
/// - `output` is a mutable tile spanning the same coordinate space as `input` at the target
///   floating-point element type.
///
/// # Guarantees
///
/// - Every cell of `output` holds the dequantized value of the corresponding cell of `input`.
#[derive(CubeType, IntoRuntime, Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeTileCastMicrokernel {}

impl CubeTileCastMicrokernel {
    /// Creates a tile cast microkernel.
    pub const fn new() -> Self {
        Self {}
    }
}

#[cube]
impl CubeTileCastMicrokernel {
    /// Decodes `input` into `output` through [`Tile::dequantize_from`].
    pub fn tile_cast(&self, input: &Tile, output: &mut Tile) {
        output.dequantize_from(input);
    }
}
