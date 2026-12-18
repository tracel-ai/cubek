use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    ir::ElemType,
    std::tensor::TensorHandle,
    zspace::Shape,
};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_std::{
    Hardware,
    layout::tile_order::nvfp4_row_scheme,
    matmul_dimensions::{K, M},
    microkernel::Microkernel,
};
use cubek_test_utils::{Nvfp4Out, RunSamples, TestInput};

use crate::kernels::{
    CubeGroupsRmsNormRoutine, CubeRmsNormRoutine, PlaneRmsNormRoutine, RmsNormCall, RmsNormRoutine,
    RmsNormRoutineCandidate,
};

use super::{RmsNormOutput, RmsNormSpec, RmsNormStrategy};

const EPSILON: f32 = 1e-5;
const TENSOR_SCALE: f32 = 1.0 / 256.0;

/// Benchmarks RMSNorm for `spec` under `strategy`.
///
/// # Assumptions
///
/// `spec.rows` and `spec.dim` are positive. [`RmsNormOutput::EncodedNvfp4`] requires `spec.dim` to
/// be a multiple of the NVFP4 block size (16).
///
/// # Panics
///
/// Panics if `num_samples == 0`.
pub fn bench(
    strategy: &RmsNormStrategy,
    spec: &RmsNormSpec,
    num_samples: usize,
) -> Result<RunSamples, String> {
    if spec.rows == 0 || spec.dim == 0 {
        return Err(format!(
            "RMSNorm dimensions must be positive, got {}x{}",
            spec.rows, spec.dim
        ));
    }
    if spec.output == RmsNormOutput::EncodedNvfp4 && !spec.dim.is_multiple_of(Nvfp4Out::BLOCK) {
        return Err(format!(
            "dim ({}) must be a multiple of NVFP4 block size ({})",
            spec.dim,
            Nvfp4Out::BLOCK
        ));
    }
    let bench = RmsNormBench {
        spec: *spec,
        strategy: *strategy,
        client: cubecl::test_device().client(),
        samples: num_samples,
    };
    let durations = bench
        .run(cubek_test_utils::timing_method(TimingMethod::System))
        .map_err(|e| format!("benchmark failed: {e}"))?
        .durations;
    Ok(RunSamples::new(durations))
}

struct RmsNormBench {
    spec: RmsNormSpec,
    strategy: RmsNormStrategy,
    client: Client,
    samples: usize,
}

#[derive(Clone)]
enum RmsNormCandidate {
    CubeGroups(RmsNormRoutineCandidate<CubeGroupsRmsNormRoutine>),
    Plane(RmsNormRoutineCandidate<PlaneRmsNormRoutine>),
    Cube(RmsNormRoutineCandidate<CubeRmsNormRoutine>),
}

impl RmsNormCandidate {
    fn launch_into(&self, call: &RmsNormCall, out: StoredTensor) -> Result<(), String> {
        match self {
            Self::CubeGroups(c) => c.launch_into(call, out).map_err(|e| format!("{e}")),
            Self::Plane(c) => c.launch_into(call, out).map_err(|e| format!("{e}")),
            Self::Cube(c) => c.launch_into(call, out).map_err(|e| format!("{e}")),
        }
    }
}

#[derive(Clone)]
struct RmsNormInputs {
    candidate: RmsNormCandidate,
    input: TensorHandle,
    weight: TensorHandle,
    out: StoredTensor,
}

fn uniform(client: &Client, shape: Vec<usize>, elem: ElemType, seed: u64) -> TensorHandle {
    TestInput::builder(client.clone(), Shape::from(shape))
        .dtype(elem)
        .uniform(seed, -1.0, 1.0)
        .generate_without_host_data()
}

fn nvfp4_stored(client: &Client, rows: usize, dim: usize) -> StoredTensor {
    let encoded = Nvfp4Out::new(client, rows, dim, TENSOR_SCALE);
    StoredTensor::new(
        PlainTensor::from_handle(encoded.words),
        PlainTensor::from_handle(encoded.scales),
        Some(PlainTensor::from_handle(encoded.tensor_scale)),
        nvfp4_row_scheme(),
        K,
        None,
        [(M, encoded.rows), (K, encoded.dim)],
    )
}

fn first_candidate<R: RmsNormRoutine<Mk> + Copy, Mk: Microkernel>(
    routine: R,
    hw: &Hardware,
) -> Result<RmsNormRoutineCandidate<R>, String> {
    RmsNormRoutineCandidate::list(routine, hw)
        .into_iter()
        .next()
        .ok_or_else(|| "routine lists no candidate on this device".to_string())
}

fn select_candidate(strategy: RmsNormStrategy, hw: &Hardware) -> Result<RmsNormCandidate, String> {
    match strategy {
        RmsNormStrategy::CubeGroups => {
            first_candidate(CubeGroupsRmsNormRoutine, hw).map(RmsNormCandidate::CubeGroups)
        }
        RmsNormStrategy::Plane => {
            first_candidate(PlaneRmsNormRoutine, hw).map(RmsNormCandidate::Plane)
        }
        RmsNormStrategy::Cube => {
            first_candidate(CubeRmsNormRoutine, hw).map(RmsNormCandidate::Cube)
        }
    }
}

impl Benchmark for RmsNormBench {
    type Input = Result<RmsNormInputs, String>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let s = self.spec;
        let hw = Hardware::from_client(&self.client);
        let candidate = select_candidate(self.strategy, &hw)?;
        let elem = s.dtype.as_elem();
        let input = uniform(&self.client, vec![s.rows, s.dim], elem, 0);
        let weight = uniform(&self.client, vec![s.dim], elem, 1);
        let out = match s.output {
            RmsNormOutput::Plain => StoredTensor::plain(PlainTensor::from_handle(
                TensorHandle::zeros(&self.client, Shape::new([s.rows, s.dim]), elem),
            )),
            RmsNormOutput::EncodedNvfp4 => nvfp4_stored(&self.client, s.rows, s.dim),
        };
        Ok(RmsNormInputs {
            candidate,
            input,
            weight,
            out,
        })
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let input = input?;
        let call = RmsNormCall {
            client: self.client.clone(),
            input: PlainTensor::from_handle(input.input),
            weight: PlainTensor::from_handle(input.weight),
            epsilon: EPSILON,
        };
        input.candidate.launch_into(&call, input.out)
    }

    fn num_samples(&self) -> usize {
        self.samples
    }

    fn name(&self) -> String {
        let s = self.spec;
        format!(
            "{}-rms-norm-{:?}-{}-{}-{}x{}",
            self.client.name(),
            self.strategy,
            s.output.as_tag(),
            s.dtype.as_tag(),
            s.rows,
            s.dim
        )
        .to_lowercase()
    }

    fn sync(&self) -> Result<(), String> {
        future::block_on(self.client.sync()).map_err(|err| format!("{err}"))
    }

    fn profile(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        cubek_test_utils::profile_launch(&self.client, "rms-norm-bench", || self.execute(args))
    }
}
