//! Cube RMS-norm candidates encoding into NVFP4 under a caller-provided tensor scale.

use cubecl::client::Client;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, shape};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_rms_norm::kernels::{RmsNormCall, RmsNormCandidate};
use cubek_std::Hardware;
use cubek_std::layout::tile_order::nvfp4_row_scheme;
use cubek_std::matmul_dimensions::{K, M};
use cubek_test_utils::{
    HostData, HostDataType, HostDataVec, Nvfp4Out, ScopeChecker, TestInput, Written,
};

use crate::rms_norm::{EPSILON, F32, RmsNorm, Rows};

const TENSOR_SCALE: f32 = 1.0 / 256.0;
const TOLERANCE: f32 = 0.3;

fn cases() -> [Rows; 2] {
    [Rows::new(1, 2560), Rows::new(3, 192)]
}

#[test]
fn cube_routine_encodes_under_the_written_tensor_scale() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    EncodedRmsNorm.check_some(encoded_cases(RmsNormCandidate::list_cube(&hw)));
}

#[test]
fn cube_groups_routine_encodes_under_the_written_tensor_scale() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    EncodedRmsNorm.check_some(encoded_cases(RmsNormCandidate::list_cube_groups(&hw)));
}

#[derive(Clone)]
struct EncodedCase {
    candidate: RmsNormCandidate,
    rows: Rows,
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

fn encoded_cases(candidates: Vec<RmsNormCandidate>) -> Vec<EncodedCase> {
    candidates
        .into_iter()
        .flat_map(|candidate| {
            cases().map(move |rows| EncodedCase {
                candidate: candidate.clone(),
                rows,
            })
        })
        .collect()
}

struct EncodedRmsNorm;

fn stored(out: &Nvfp4Out) -> StoredTensor {
    StoredTensor::new(
        PlainTensor::from_handle(out.words.clone()),
        PlainTensor::from_handle(out.scales.clone()),
        Some(PlainTensor::from_handle(out.tensor_scale.clone())),
        nvfp4_row_scheme(),
        K,
        None,
        [(M, out.rows), (K, out.dim)],
    )
}

impl ScopeChecker for EncodedRmsNorm {
    type Case = EncodedCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let Rows { rows, dim, .. } = case.rows;
        let tensor = |values, shape: Shape| RmsNorm::tensor(client, values, shape, F32);
        let call = RmsNormCall {
            client: client.clone(),
            input: tensor(case.rows.input(), shape![rows, dim]),
            weight: tensor(case.rows.weight(), shape![case.rows.weight().len()]),
            epsilon: EPSILON,
        };
        let out = Nvfp4Out::new(client, rows, dim, TENSOR_SCALE);
        case.candidate.launch_encoded(&call, stored(&out))?;
        let decoded = TestInput::builder(client.clone(), shape![rows, dim])
            .dtype(F32)
            .custom(out.decoded(client))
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

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        vec![
            case.rows.reference(F32),
            HostData::row_major(HostDataVec::F32(vec![TENSOR_SCALE]), shape![1, 1]),
        ]
    }

    fn tolerance(&self, _case: &Self::Case) -> f32 {
        TOLERANCE
    }

    fn tolerance_of(&self, case: &Self::Case, name: &'static str) -> f32 {
        match name {
            "tensor scale" => 0.0,
            _ => self.tolerance(case),
        }
    }
}
