use cubecl::{
    client::Client,
    ir::{ElemType, FloatKind, UIntKind},
    std::tensor::TensorHandle,
    zspace::shape,
};
use cubecl_common::{
    e4m3,
    quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype},
};

use crate::stubs::quant::dequantize;

/// `e2m1` values a `u32` word holds.
const VALUES_PER_WORD: usize = 8;

/// An NVFP4 `[rows, dim]` output a kernel encodes into: `e2m1` values packed eight a `u32` word,
/// its first in the lowest bits, under a `ue4m3` scale every sixteen along the row, all under one
/// `f32` scale over the whole matrix.
pub struct Nvfp4Out {
    /// The packed values, `[rows, dim / 8]` words.
    pub words: TensorHandle,
    /// The block scales, `[rows, dim / 16]` `ue4m3` bytes.
    pub scales: TensorHandle,
    /// The scale over the whole matrix, `[1, 1]` in `f32`.
    pub tensor_scale: TensorHandle,
    pub rows: usize,
    pub dim: usize,
}

impl Nvfp4Out {
    /// Values under one `ue4m3` block scale.
    pub const BLOCK: usize = 16;

    /// A `[rows, dim]` output, its words and block scales zeroed and `tensor_scale` written.
    ///
    /// # Assumptions
    ///
    /// `dim` is a multiple of sixteen.
    pub fn new(client: &Client, rows: usize, dim: usize, tensor_scale: f32) -> Self {
        let words = TensorHandle::zeros(
            client,
            shape![rows, dim / VALUES_PER_WORD],
            ElemType::UInt(UIntKind::U32),
        );
        let scales = TensorHandle::new_contiguous(
            shape![rows, dim / Self::BLOCK],
            client.create_from_slice(&vec![0u8; rows * dim / Self::BLOCK]),
            ElemType::from_scale_dtype(ScaleDtype::UE4M3),
        );
        let tensor_scale = TensorHandle::new_contiguous(
            shape![1, 1],
            client.create_from_slice(&tensor_scale.to_le_bytes()),
            ElemType::Float(FloatKind::F32),
        );
        Self {
            words,
            scales,
            tensor_scale,
            rows,
            dim,
        }
    }

    /// The values the output holds, read back and decoded on the host, row-major: each `e2m1`
    /// code times its block's scale and the tensor scale.
    pub fn decoded(&self, client: &Client) -> Vec<f32> {
        let read = |handle: &TensorHandle| {
            client
                .read_one_unchecked_tensor(handle.clone().into_copy_descriptor())
                .to_vec()
        };
        let tensor_scale = f32::from_le_bytes(
            read(&self.tensor_scale)[..4]
                .try_into()
                .expect("the tensor scale should be four bytes"),
        );
        let scales: Vec<f32> = read(&self.scales)
            .into_iter()
            .map(|bits| e4m3::from_bits(bits).to_f32() * tensor_scale)
            .collect();
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([BlockScale::per_block(
                [Self::BLOCK as u8],
                ScaleDtype::UE4M3,
            )])
            .with_store(QuantStore::PackedU32(0));
        dequantize(
            &read(&self.words),
            &[self.rows, self.dim],
            &scales,
            &[1, Self::BLOCK],
            &scheme,
        )
    }
}
