//! The cube routines encoding the norm into NVFP4, as a product reads its lhs: `e2m1` values under
//! a `ue4m3` scale every sixteen, all under one `f32` scale over the whole matrix that the caller
//! wrote before the launch, as a calibrated scale is. The output is decoded on the host and held to
//! the norm's reference at what `e2m1` keeps of a value.

use cubecl::client::Client;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, shape};
use cubek_matmul::kernels::select::packed::nvfp4_scheme;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_rms_norm::kernels::{
    CubeGroupsRmsNormRoutine, CubeRmsNormRoutine, RmsNormCall, RmsNormRoutine,
    RmsNormRoutineCandidate,
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M};
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::{
    HostData, HostDataType, HostDataVec, Nvfp4Out, ScopeChecker, TestInput, Written,
};

use crate::rms_norm::{EPSILON, F32, RmsNorm, Rows};

/// The scale over the whole matrix the caller writes: far from one, so block scales calibrated
/// without it decode a long way off the norm, and at least the norm's largest magnitude (about 2)
/// over the largest `e2m1` value times the largest `ue4m3` scale (6 · 448), as the launch
/// assumes.
const TENSOR_SCALE: f32 = 1.0 / 256.0;

/// The largest error left. A value of at least its block's scale is off by at most half its step
/// of the `e2m1` grid, a quarter of itself, whatever the `ue4m3` rounding of the scale; the norm's
/// block scales are below one (its largest magnitude about 2, over 6, rounded up by at most an
/// eighth), so every value of one or more is one of them, and a value below one, held to an
/// absolute error, is off by at most a quarter of its block scale, below 0.1. The quarter plus a
/// margin is 0.3.
const TOLERANCE: f32 = 0.3;

/// The cases: a decode step's model row, and a prompt's few short rows, neither extent a power of
/// two, each row whole words of scales.
fn cases() -> [Rows; 2] {
    [Rows::new(1, 2560), Rows::new(3, 192)]
}

/// The cube routine encodes every setting it serves under the written tensor scale.
#[test]
fn cube_routine_encodes_under_the_written_tensor_scale() {
    let encoded = EncodedRmsNorm::<CubeRmsNormRoutine, _>::new(CubeRmsNormRoutine);
    encoded.check_some(encoded.every_case());
}

/// The cube groups routine encodes every setting it serves under the written tensor scale.
#[test]
fn cube_groups_routine_encodes_under_the_written_tensor_scale() {
    let encoded = EncodedRmsNorm::<CubeGroupsRmsNormRoutine, _>::new(CubeGroupsRmsNormRoutine);
    encoded.check_some(encoded.every_case());
}

/// A routine at one of its settings, encoding one case.
#[derive(Clone)]
struct EncodedCase<R: RmsNormRoutine<M>, M: Microkernel> {
    candidate: RmsNormRoutineCandidate<R>,
    rows: Rows,
    microkernel: core::marker::PhantomData<M>,
}

impl<R: RmsNormRoutine<M>, M: Microkernel> core::fmt::Debug for EncodedCase<R, M> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} {:?} into NVFP4",
            self.candidate.settings(),
            self.rows
        )
    }
}

/// An RMS-norm routine encoding into NVFP4, decoded and held to the norm's reference.
struct EncodedRmsNorm<R, M> {
    routine: R,
    microkernel: core::marker::PhantomData<M>,
}

impl<R: RmsNormRoutine<M> + Copy, M: Microkernel> EncodedRmsNorm<R, M> {
    fn new(routine: R) -> Self {
        Self {
            routine,
            microkernel: core::marker::PhantomData,
        }
    }

    /// Every setting the routine lists on the test device, on every case, in `f32`.
    fn every_case(&self) -> Vec<EncodedCase<R, M>> {
        let hw = Hardware::from_client(&cubecl::test_device().client());
        RmsNormRoutineCandidate::list(self.routine, &hw)
            .into_iter()
            .flat_map(|candidate| {
                cases().map(move |rows| EncodedCase {
                    candidate: candidate.clone(),
                    rows,
                    microkernel: core::marker::PhantomData,
                })
            })
            .collect()
    }
}

/// `out` as the encoded output a launch takes.
fn stored(out: &Nvfp4Out) -> StoredTensor {
    StoredTensor::new(
        PlainTensor::of_handle(out.words.clone()),
        PlainTensor::of_handle(out.scales.clone()),
        Some(PlainTensor::of_handle(out.tensor_scale.clone())),
        nvfp4_scheme(),
        K,
        None,
        [(M, out.rows), (K, out.dim)],
    )
}

impl<R: RmsNormRoutine<M> + Copy, M: Microkernel> ScopeChecker for EncodedRmsNorm<R, M> {
    type Case = EncodedCase<R, M>;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let Rows { rows, dim, .. } = case.rows;
        let tensor = |values, shape: Shape| RmsNorm::<R, M>::tensor(client, values, shape, F32);
        let call = RmsNormCall {
            client: client.clone(),
            input: tensor(case.rows.input(), shape![rows, dim]),
            weight: tensor(case.rows.weight(), shape![case.rows.weight().len()]),
            epsilon: EPSILON,
        };
        let out = Nvfp4Out::new(client, rows, dim, TENSOR_SCALE);
        case.candidate
            .launch_encoded(&call, stored(&out))?;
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

    /// The norm, and the tensor scale as the caller wrote it, which the launch only reads.
    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        vec![
            case.rows.reference(F32),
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
