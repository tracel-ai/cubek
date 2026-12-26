#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

#[cfg(feature = "benchmarks")]
pub mod eval;

#[cfg(feature = "kernels")]
pub mod dequantize;

#[cfg(feature = "kernels")]
pub mod dequantize_tiled;

#[cfg(feature = "kernels")]
mod launcher;

#[cfg(feature = "kernels")]
pub mod problem;

#[cfg(feature = "kernels")]
pub mod quantize;

#[cfg(feature = "kernels")]
mod tile_tensor;
#[cfg(feature = "kernels")]
pub use tile_tensor::quantized_arg;

#[cfg(feature = "kernels")]
pub mod layout;

#[cfg(feature = "kernels")]
pub mod scale;

pub use cubecl_common::quant::scheme;

#[cfg(feature = "kernels")]
use cubecl::{
    prelude::VectorSize,
    tensor_vector_size_parallel,
    zspace::{Shape, Strides},
};

/// Native values share a shape and a vector width, but each buffer has its own strides.
/// CubeCL offers power-of-two widths, so the smaller layout limit works for both.
#[cfg(feature = "kernels")]
fn native_vector_size(
    candidates: impl Iterator<Item = VectorSize> + Clone,
    scheme: &scheme::QuantScheme,
    shape: &Shape,
    input_strides: &Strides,
    output_strides: &Strides,
) -> VectorSize {
    let axis = shape.len() - 1;
    let row_len = shape[axis];
    // Each vector reads its first lane's scales. Only boundaries inside a row constrain it.
    let candidates = candidates.filter(|&width| {
        scheme.levels().all(|level| {
            let block = level.size.extents[0].values_of_axis(row_len);
            block >= row_len || block.is_multiple_of(width)
        })
    });
    let input = tensor_vector_size_parallel(candidates.clone(), shape, input_strides, axis);
    let output = tensor_vector_size_parallel(candidates, shape, output_strides, axis);
    input.min(output)
}

#[cfg(feature = "kernels")]
pub(crate) mod utils {
    use crate::scheme::{BlockExtent, QuantScheme, QuantStore};
    use cubecl::ir::{ElemType, UIntKind};

    pub(crate) fn check_block_size_compat(scheme: &QuantScheme, div: usize) {
        for level in scheme.levels() {
            if let BlockExtent::Values(block_size) = level.size.extents[0] {
                let block_size = block_size.get() as usize;
                assert!(
                    block_size.is_multiple_of(div),
                    "Block size must be divisible by {div}, got block_size={block_size}"
                );
            }
        }
    }

    pub(crate) fn packed_storage_elem(scheme: &QuantScheme) -> ElemType {
        match scheme.store {
            QuantStore::PackedU32(_) => ElemType::UInt(UIntKind::U32),
            store => panic!("Unsupported packed storage {store:?}"),
        }
    }
}

#[cfg(all(test, feature = "kernels"))]
mod tests {
    use super::native_vector_size;
    use crate::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubecl::zspace::{shape, strides};

    fn grid_width(block_cols: u8, output_pitch: usize) -> usize {
        let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::Native)
            .with_levels([BlockScale::per_block([2, block_cols], ScaleDtype::F32)]);
        native_vector_size(
            [8, 4, 2, 1].into_iter(),
            &scheme,
            &shape![4, 8],
            &strides![8, 1],
            &strides![output_pitch, 1],
        )
    }

    #[test]
    fn native_width_stops_at_the_next_scale() {
        assert_eq!(grid_width(4, 8), 4);
    }

    #[test]
    fn native_width_respects_output_pitch() {
        assert_eq!(grid_width(4, 9), 1);
    }

    #[test]
    fn native_width_can_span_a_single_partial_block() {
        assert_eq!(grid_width(9, 8), 8);
    }
}
