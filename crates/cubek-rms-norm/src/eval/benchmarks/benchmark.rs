use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    ir::ElemType,
    std::tensor::TensorHandle,
    tile::launch::Decline,
    zspace::Shape,
};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_std::{
    Hardware,
    layout::tile_order::nvfp4_row_scheme,
    matmul_dimensions::{K, M},
};
use cubek_test_utils::{Nvfp4Out, RunSamples, TestInput};

use crate::kernels::{RmsNormCall, RmsNormCandidate, RmsNormTensors};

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
        .run(cubek_test_utils::timing_method(TimingMethod::Device))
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
enum RmsNormOut {
    Plain(TensorHandle),
    Encoded(Box<StoredTensor>),
}

#[derive(Clone)]
struct RmsNormInputs {
    candidate: RmsNormCandidate,
    input: TensorHandle,
    weight: TensorHandle,
    out: RmsNormOut,
    residual: Option<RmsNormResidual>,
}

#[derive(Clone)]
struct RmsNormResidual {
    addend: TensorHandle,
    sum: TensorHandle,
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

fn select_candidate(strategy: RmsNormStrategy, hw: &Hardware) -> Result<RmsNormCandidate, String> {
    let list = match strategy {
        RmsNormStrategy::CubeGroups => RmsNormCandidate::list_cube_groups(hw),
        RmsNormStrategy::Plane => RmsNormCandidate::list_plane(hw),
        RmsNormStrategy::Cube => RmsNormCandidate::list_cube(hw),
    };
    list.into_iter()
        .next()
        .ok_or_else(|| "strategy lists no candidate on this device".to_string())
}

fn launch_plain(
    candidate: &RmsNormCandidate,
    call: &RmsNormCall,
    out: RmsNormOut,
) -> Result<(), Decline> {
    match out {
        RmsNormOut::Plain(handle) => candidate.launch_contiguous(call, handle).map(|_| ()),
        RmsNormOut::Encoded(stored) => candidate.launch_encoded(call, *stored),
    }
}

fn launch_residual(
    candidate: &RmsNormCandidate,
    call: &RmsNormCall,
    out: RmsNormOut,
    residual: RmsNormResidual,
) -> Result<(), Decline> {
    let hw = Hardware::from_client(&call.client);
    let (input, weight) = (call.input.clone(), call.weight.clone());
    let addend = PlainTensor::from_handle(residual.addend);
    let sum = Some(residual.sum);
    match out {
        RmsNormOut::Plain(handle) => {
            RmsNormTensors::contiguous(&call.client, &hw, input, weight, handle)
                .and_then(|tensors| tensors.with_residual(&hw, addend, sum))
                .and_then(|tensors| candidate.launch_staged(&tensors, call.epsilon))
        }
        RmsNormOut::Encoded(stored) => {
            RmsNormTensors::encoded(&call.client, &hw, input, weight, *stored)
                .and_then(|tensors| tensors.with_residual(&hw, addend, sum))
                .and_then(|tensors| candidate.launch_staged_encoded(&tensors, call.epsilon))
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
            RmsNormOutput::Plain => RmsNormOut::Plain(TensorHandle::zeros(
                &self.client,
                Shape::new([s.rows, s.dim]),
                elem,
            )),
            RmsNormOutput::EncodedNvfp4 => {
                RmsNormOut::Encoded(Box::new(nvfp4_stored(&self.client, s.rows, s.dim)))
            }
        };
        let residual = s.residual.then(|| RmsNormResidual {
            addend: uniform(&self.client, vec![s.rows, s.dim], elem, 2),
            sum: TensorHandle::zeros(&self.client, Shape::new([s.rows, s.dim]), elem),
        });
        Ok(RmsNormInputs {
            candidate,
            input,
            weight,
            out,
            residual,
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
        let launched = match input.residual {
            Some(residual) => launch_residual(&input.candidate, &call, input.out, residual),
            None => launch_plain(&input.candidate, &call, input.out),
        };
        launched.map_err(|e| format!("{e}"))
    }

    fn num_samples(&self) -> usize {
        self.samples
    }

    fn name(&self) -> String {
        let s = self.spec;
        format!(
            "{}-rms-norm-{:?}-{}{}-{}-{}x{}",
            self.client.name(),
            self.strategy,
            if s.residual { "residual-" } else { "" },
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
