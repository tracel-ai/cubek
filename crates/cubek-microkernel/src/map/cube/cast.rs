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
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeTileCastMicrokernel {
    #[cube(comptime)]
    per_word_count: usize,
}

impl CubeTileCastMicrokernel {
    /// Creates a tile cast microkernel unpacking `per_word_count` values per word.
    pub const fn new(per_word_count: usize) -> Self {
        Self { per_word_count }
    }

    /// Returns the number of packed fields decoded per 32-bit word.
    pub const fn per_word_count(&self) -> usize {
        self.per_word_count
    }
}

#[cube]
impl CubeTileCastMicrokernel {
    /// Decodes `input` into `output` through [`Tile::dequantize_from`].
    pub fn map(&self, input: &Tile, output: &mut Tile) {
        output.dequantize_from(input);
    }
}
