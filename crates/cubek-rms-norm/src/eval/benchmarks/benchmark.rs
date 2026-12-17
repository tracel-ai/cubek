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

pub fn bench(
    strategy: &RmsNormStrategy,
    spec: &RmsNormSpec,
    num_samples: usize,
) -> Result<RunSamples, String> {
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
    input: TensorHandle,
    weight: TensorHandle,
    out: RmsNormOut,
}

fn uniform(client: &Client, shape: Vec<usize>, elem: ElemType, seed: u64) -> TensorHandle {
    TestInput::builder(client.clone(), Shape::from(shape))
        .dtype(elem)
        .uniform(seed, -1.0, 1.0)
        .generate_without_host_data()
}

fn launch_lead<R: RmsNormRoutine<Mk> + Copy, Mk: Microkernel>(
    routine: R,
    hw: &Hardware,
    call: &RmsNormCall,
    out: RmsNormOut,
) -> Result<(), String> {
    let candidate = RmsNormRoutineCandidate::list(routine, hw)
        .into_iter()
        .next()
        .ok_or_else(|| "routine lists no candidate on this device".to_string())?;
    match out {
        RmsNormOut::Plain(handle) => candidate
            .launch_contiguous(call, handle)
            .map(|_| ())
            .map_err(|e| format!("{e}")),
        RmsNormOut::Encoded(stored) => candidate
            .launch_encoded(call, *stored)
            .map_err(|e| format!("{e}")),
    }
}

impl Benchmark for RmsNormBench {
    type Input = RmsNormInputs;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let s = self.spec;
        let elem = s.dtype.elem();
        let input = uniform(&self.client, vec![s.rows, s.dim], elem, 0);
        let weight = uniform(&self.client, vec![s.dim], elem, 1);
        let out = match s.output {
            RmsNormOutput::Plain => RmsNormOut::Plain(TensorHandle::zeros(
                &self.client,
                Shape::new([s.rows, s.dim]),
                elem,
            )),
            RmsNormOutput::EncodedNvfp4 => {
                let encoded = Nvfp4Out::new(&self.client, s.rows, s.dim, TENSOR_SCALE);
                RmsNormOut::Encoded(Box::new(StoredTensor::new(
                    PlainTensor::from_handle(encoded.words),
                    PlainTensor::from_handle(encoded.scales),
                    Some(PlainTensor::from_handle(encoded.tensor_scale)),
                    nvfp4_row_scheme(),
                    K,
                    None,
                    [(M, encoded.rows), (K, encoded.dim)],
                )))
            }
        };
        RmsNormInputs { input, weight, out }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let hw = Hardware::from_client(&self.client);
        let call = RmsNormCall {
            client: self.client.clone(),
            input: PlainTensor::from_handle(input.input),
            weight: PlainTensor::from_handle(input.weight),
            epsilon: EPSILON,
        };
        match self.strategy {
            RmsNormStrategy::CubeGroups => {
                launch_lead(CubeGroupsRmsNormRoutine, &hw, &call, input.out)
            }
            RmsNormStrategy::Plane => launch_lead(PlaneRmsNormRoutine, &hw, &call, input.out),
            RmsNormStrategy::Cube => launch_lead(CubeRmsNormRoutine, &hw, &call, input.out),
        }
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
            s.output.tag(),
            s.dtype.tag(),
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
