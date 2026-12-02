//! The cube routine encoding the gate into NVFP4, as a product reads its lhs: `e2m1` values under
//! a `ue4m3` scale every sixteen, all under one `f32` scale over the whole matrix that the caller
//! wrote before the launch, as a calibrated scale is. The output is decoded on the host and held to
//! the gate's reference at what `e2m1` keeps of a value.

use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::quant::scheme::ScaleDtype;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubecl::{e2m1, e4m3};
use cubek_matmul::kernels::select::packed::nvfp4_scheme;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M};
use cubek_swiglu::kernels::{CubeSwigluRoutine, SwigluRoutineCandidate};
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

use crate::swiglu::{F32, FusedRows};

/// The scale over the whole matrix the caller writes: far from one, so block scales calibrated
/// without it decode a long way off the gate, and at least the gate's largest magnitude (below
/// 16) over the largest `e2m1` value times the largest `ue4m3` scale (6 · 448), as the launch
/// assumes.
const TENSOR_SCALE: f32 = 1.0 / 64.0;

/// Values under one `ue4m3` block scale.
const NVFP4_BLOCK: usize = 16;

/// `e2m1` values a word holds.
const VALUES_PER_WORD: usize = 8;

/// The largest error left, each value measured in its block's largest magnitude over six. A code
/// from one up is off by at most half its step of the grid, a quarter of itself; below one it is
/// off by at most a quarter of the block scale, which `ue4m3` rounds up by at most an eighth, so
/// at most 0.28.
const TOLERANCE: f32 = 0.3;

/// The cases: a decode step's `d_ff`, and a prompt's few short rows, neither extent a power of two,
/// each row whole words of scales.
fn cases() -> [FusedRows; 2] {
    [
        FusedRows { rows: 1, dim: 2816 },
        FusedRows { rows: 3, dim: 192 },
    ]
}

/// The cube routine encodes every setting it serves under the written tensor scale.
#[test]
fn cube_routine_encodes_under_the_written_tensor_scale() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let cases: Vec<_> = SwigluRoutineCandidate::list(CubeSwigluRoutine, &hw)
        .into_iter()
        .flat_map(|candidate| {
            cases().map(move |rows| EncodedCase {
                candidate: candidate.clone(),
                rows,
            })
        })
        .collect();
    EncodedSwiglu.check_some(cases);
}

/// The cube routine at one of its settings, encoding one case.
#[derive(Clone)]
struct EncodedCase {
    candidate: SwigluRoutineCandidate<CubeSwigluRoutine>,
    rows: FusedRows,
}

impl core::fmt::Debug for EncodedCase {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} {:?} into NVFP4",
            self.candidate.settings(),
            self.rows
        )
    }
}

/// The cube routine encoding into NVFP4, decoded and held to the gate's reference, each value
/// measured in its block's unit ([`block_units`]).
struct EncodedSwiglu;

/// An NVFP4 `[rows, dim]` output, its words and block scales zeroed and its tensor scale written.
struct Nvfp4Out {
    words: TensorHandle,
    scales: TensorHandle,
    tensor_scale: TensorHandle,
}

impl Nvfp4Out {
    fn new(client: &Client, rows: usize, dim: usize) -> Self {
        let u32 = ElemType::UInt(UIntKind::U32);
        let words = TensorHandle::zeros(client, shape![rows, dim / VALUES_PER_WORD], u32);
        let blocks = rows * dim / NVFP4_BLOCK;
        let scales = TensorHandle::new_contiguous(
            shape![rows, dim / NVFP4_BLOCK],
            client.create_from_slice(&vec![0u8; blocks]),
            ElemType::from_scale_dtype(ScaleDtype::UE4M3),
        );
        let tensor_scale = TensorHandle::new_contiguous(
            shape![1, 1],
            client.create_from_slice(&TENSOR_SCALE.to_le_bytes()),
            F32,
        );
        Self {
            words,
            scales,
            tensor_scale,
        }
    }

    fn stored(&self, rows: usize, dim: usize) -> StoredTensor {
        StoredTensor::new(
            PlainTensor::of_handle(self.words.clone()),
            PlainTensor::of_handle(self.scales.clone()),
            Some(PlainTensor::of_handle(self.tensor_scale.clone())),
            nvfp4_scheme(),
            K,
            None,
            [(M, rows), (K, dim)],
        )
    }

    /// The values the output holds, decoded on the host: each `e2m1` code, its first in a word's
    /// lowest bits, times its block's scale and the tensor scale, as read back.
    fn decoded(&self, client: &Client, rows: usize, dim: usize) -> Vec<f32> {
        let read = |handle: &TensorHandle| {
            client
                .read_one_unchecked_tensor(handle.clone().into_copy_descriptor())
                .to_vec()
        };
        let (words, scales) = (read(&self.words), read(&self.scales));
        let tensor_scale = f32::from_le_bytes(read(&self.tensor_scale)[..4].try_into().unwrap());
        (0..rows * dim)
            .map(|value| {
                let word = value / VALUES_PER_WORD;
                let bytes = words[word * 4..word * 4 + 4].try_into().unwrap();
                let shift = (value % VALUES_PER_WORD) * 4;
                let code = ((u32::from_le_bytes(bytes) >> shift) & 0xF) as u8;
                let block_scale = e4m3::from_bits(scales[value / NVFP4_BLOCK]).to_f32();
                e2m1::from_bits(code).to_f32() * block_scale * tensor_scale
            })
            .collect()
    }
}

/// Each block's unit: its largest magnitude in the reference over the largest `e2m1` value, the
/// scale an exact encoding would give it, one where the block is all zeros.
fn block_units(reference: &[f32]) -> Vec<f32> {
    reference
        .chunks(NVFP4_BLOCK)
        .map(|block| {
            let most = block.iter().fold(0f32, |most, value| most.max(value.abs()));
            if most == 0.0 { 1.0 } else { most / 6.0 }
        })
        .collect()
}

/// `values` each divided by its block's unit.
fn in_block_units(values: &[f32], units: &[f32]) -> Vec<f32> {
    values
        .iter()
        .enumerate()
        .map(|(i, value)| value / units[i / NVFP4_BLOCK])
        .collect()
}

/// The gate's reference, as `f32` values in row-major order.
fn reference_values(rows: &FusedRows) -> Vec<f32> {
    let reference = rows.reference(F32);
    (0..rows.rows * rows.dim)
        .map(|i| reference.get_f32(&[i / rows.dim, i % rows.dim]))
        .collect()
}

impl ScopeChecker for EncodedSwiglu {
    type Case = EncodedCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let FusedRows { rows, dim } = case.rows;
        let out = Nvfp4Out::new(client, rows, dim);
        case.candidate
            .launch_encoded(&case.rows.call(client, F32), out.stored(rows, dim))?;
        let units = block_units(&reference_values(&case.rows));
        let decoded = TestInput::builder(client.clone(), shape![rows, dim])
            .dtype(F32)
            .custom(in_block_units(&out.decoded(client, rows, dim), &units))
            .generate_without_host_data();
        Ok(vec![
            Written {
                name: "decoded",
                tensor: decoded,
                host: HostDataType::F32,
            },
            Written {
                name: "tensor scale",
                tensor: out.tensor_scale,
                host: HostDataType::F32,
            },
        ])
    }

    /// The gate in its blocks' units, and the tensor scale as the caller wrote it, which the
    /// launch only reads.
    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let FusedRows { rows, dim } = case.rows;
        let reference = reference_values(&case.rows);
        let units = block_units(&reference);
        vec![
            HostData::row_major(
                HostDataVec::F32(in_block_units(&reference, &units)),
                shape![rows, dim],
            ),
            HostData::row_major(HostDataVec::F32(vec![TENSOR_SCALE]), shape![1, 1]),
        ]
    }

    fn tolerance(&self, _case: &Self::Case) -> f32 {
        TOLERANCE
    }

    /// The tensor scale is left bit for bit.
    fn tolerance_of(&self, case: &Self::Case, name: &'static str) -> f32 {
        match name {
            "tensor scale" => 0.0,
            _ => self.tolerance(case),
        }
    }
}
