use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    prelude::*,
    std::tensor::TensorHandle,
    zspace::Shape,
};
use cubek_std::{InputBinding, MatrixLayout};
use cubek_test_utils::{RunSamples, TestInput};

use crate::{
    definition::{MatmulElems, MatmulGlobalElems},
    eval::benchmarks::gemm::problem::{GemmProblem, Precision},
    launch::launch_ref,
    strategy::Strategy,
};

pub fn bench(
    strategy: &Strategy,
    problem: &GemmProblem,
    num_samples: usize,
) -> Result<RunSamples, String> {
    let dtype = match problem.precision {
        Precision::F32 => f32::elem_type_native(),
        Precision::F16 => half::f16::elem_type_native(),
        Precision::Bf16 => half::bf16::elem_type_native(),
    };
    bench_with_dtype(dtype, problem, strategy, num_samples)
}

fn bench_with_dtype(
    dtype: ElemType,
    problem: &GemmProblem,
    strategy: &Strategy,
    num_samples: usize,
) -> Result<RunSamples, String> {
    let device = cubecl::test_device();
    let client = device.client();
    let elems = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype,
        rhs: dtype,
        out: dtype,
    });

    let bench = GemmBench {
        b: problem.b,
        m: problem.m,
        n: problem.n,
        k: problem.k,
        lhs_layout: problem.lhs_layout,
        rhs_layout: problem.rhs_layout,
        strategy: strategy.clone(),
        client,
        device,
        dtypes: elems,
        samples: num_samples,
    };

    let durations = bench
        .run(cubek_test_utils::timing_method(TimingMethod::System))
        .map_err(|e| format!("benchmark failed: {e}"))?
        .durations;

    Ok(RunSamples::new(durations))
}

struct GemmBench {
    b: usize,
    m: usize,
    n: usize,
    k: usize,
    lhs_layout: MatrixLayout,
    rhs_layout: MatrixLayout,
    strategy: Strategy,
    device: cubecl::Device,
    client: Client,
    dtypes: MatmulElems,
    samples: usize,
}

fn make_uniform(
    client: &Client,
    shape: [usize; 3],
    dtype: ElemType,
    seed: u64,
    lo: f32,
    hi: f32,
) -> TensorHandle {
    TestInput::builder(client.clone(), Shape::new(shape))
        .dtype(dtype)
        .uniform(seed, lo, hi)
        .generate_without_host_data()
}

impl Benchmark for GemmBench {
    type Input = (TensorHandle, TensorHandle, TensorHandle);
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let client = self.device.client();
        let tl = matches!(self.lhs_layout, MatrixLayout::ColMajor);
        let tr = matches!(self.rhs_layout, MatrixLayout::ColMajor);

        let mut lhs = make_uniform(
            &client,
            match tl {
                // Initialize [b, k, m] so the `m` axis is contiguous.
                true => [self.b, self.k, self.m],
                false => [self.b, self.m, self.k],
            },
            self.dtypes.lhs_global,
            0,
            0.0,
            1.0,
        );
        if tl {
            // Then swap shape and strides in the metadata.
            let len = lhs.metadata.rank();
            lhs.metadata.shape_mut().swap(len - 2, len - 1);
            lhs.metadata.strides_mut().swap(len - 2, len - 1);
        }

        let mut rhs = make_uniform(
            &client,
            match tr {
                // Initialize [b, n, k] so the `k` axis is contiguous.
                true => [self.b, self.n, self.k],
                false => [self.b, self.k, self.n],
            },
            self.dtypes.rhs_global,
            1,
            0.0,
            1.1,
        );
        if tr {
            // Then swap shape and strides in the metadata.
            let len = rhs.metadata.rank();
            rhs.metadata.shape_mut().swap(len - 2, len - 1);
            rhs.metadata.strides_mut().swap(len - 2, len - 1);
        }

        let out = TensorHandle::empty(
            &client,
            vec![self.b, self.m, self.n],
            self.dtypes.acc_global,
        );

        (lhs, rhs, out)
    }

    fn execute(&self, (lhs, rhs, out): Self::Input) -> Result<Self::Output, String> {
        launch_ref(
            &self.strategy,
            &self.client,
            InputBinding::Normal(lhs.binding(), self.dtypes.lhs_global),
            InputBinding::Normal(rhs.binding(), self.dtypes.rhs_global),
            out.binding(),
            &mut self.dtypes.clone(),
        )
        .map_err(|err| format!("{err:?}"))?;
        Ok(())
    }

    fn num_samples(&self) -> usize {
        self.samples
    }

    fn name(&self) -> String {
        let client = self.device.client();
        format!(
            "{}-matmul-Lhs<{}-{}-{}>-Rhs<{}-{}-{}>-{}-{}-{}",
            client.name(),
            self.dtypes.lhs_global,
            self.dtypes.lhs_stage,
            self.dtypes.lhs_register,
            self.dtypes.rhs_global,
            self.dtypes.rhs_stage,
            self.dtypes.rhs_register,
            self.dtypes.acc_register,
            self.dtypes.acc_global,
            self.strategy,
        )
        .to_lowercase()
    }

    fn sync(&self) -> Result<(), String> {
        future::block_on(self.client.sync()).map_err(|err| format!("{err}"))
    }

    fn profile(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        cubek_test_utils::profile_launch(&self.client, "matmul-bench", || self.execute(args))
    }
}
