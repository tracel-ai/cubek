use cubecl::{
    ir::ElemType,
    prelude::*,
    std::tensor::TensorHandle,
    zspace::{Shape, Strides},
};
use cubecl_common::quant::scheme::QuantScheme;
use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::test_tensor::{
    TestInputBuilder,
    arange::build_arange,
    custom::build_custom,
    eye::build_eye,
    host_data::{HostData, HostDataType},
    quant::apply_quantization,
    random::build_random,
    strides::LayoutSpec,
    zeros::build_zeros,
};

#[derive(Clone)]
/// Information about a quantized tensor in tests.
/// This allows marking a tensor as quantized for the kernel dispatcher
/// while keeping the original unquantized data on the host for reference.
pub struct QuantizationInfo {
    /// The scale tensor on the device.
    pub scale: TensorHandle,
    /// The quantization scheme (e.g., Symmetric, Tensor-wise, etc.)
    pub scheme: QuantScheme,
    /// The original unquantized shape of the tensor.
    pub shape: Shape,
}

#[derive(Clone)]
/// A test tensor which might be marked as quantized.
///
/// This structure couples the device handle, the host reference data,
/// and optional quantization metadata. If `quantization` is `Some`,
/// the handle on the device is expected to contain quantized data
/// (unless it's a dummy quantization for testing purposes).
pub struct TestTensor {
    /// The device handle.
    pub handle: TensorHandle,
    /// The host data, usually stored in f32 for easy reference comparison.
    pub host: HostData,
    /// Optional quantization info.
    pub quantization: Option<QuantizationInfo>,
}

#[derive(Clone, Debug)]
pub enum InputDataType {
    Standard(ElemType),
    Quantized(QuantScheme),
}

impl From<ElemType> for InputDataType {
    fn from(dtype: ElemType) -> Self {
        InputDataType::Standard(dtype)
    }
}

impl InputDataType {
    pub fn elem_type(&self) -> ElemType {
        match self {
            InputDataType::Standard(elem_type) => *elem_type,
            InputDataType::Quantized(_) => todo!(),
        }
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, InputDataType::Quantized(_))
    }

    pub fn scheme(&self) -> Option<QuantScheme> {
        match self {
            InputDataType::Quantized(scheme) => Some(*scheme),
            _ => None,
        }
    }
}

pub struct TestInput {
    base_spec: BaseInputSpec,
    data_kind: DataKind,
    input_dtype: InputDataType,
}

pub enum DataKind {
    Arange {
        scale: Option<f32>,
    },
    Eye,
    Zeros,
    Random {
        seed: u64,
        distribution: Distribution,
    },
    Custom {
        data: Vec<f32>,
    },
}

impl TestInput {
    /// Start a fluent builder for a test input.
    ///
    /// Defaults: `dtype = f32`, `layout = StridedLayout::RowMajor`. Call
    /// `.dtype(_)` / `.layout(_)` to override, then a finalizer such as
    /// `.arange()`,
    /// `.eye()`, `.zeros()`, `.uniform(seed, lo, hi)`, `.bernoulli(seed, p)`,
    /// or `.custom(data)` to produce a [`TestInput`] ready to generate.
    pub fn builder(client: Client, shape: impl Into<Shape>) -> TestInputBuilder {
        TestInputBuilder::new(client, shape.into())
    }

    pub fn new(
        client: Client,
        shape: impl Into<Shape>,
        dtype: impl Into<InputDataType>,
        layout: impl Into<LayoutSpec>,
        data_kind: DataKind,
    ) -> Self {
        let dtype = dtype.into();
        let storage_type = match &dtype {
            InputDataType::Standard(dtype) => *dtype,
            InputDataType::Quantized(_scheme) => {
                // For quantized input, the initial data is generated as f32 (Standard)
                // then it will be quantized in generate_test_tensor.
                f32::elem_type_native()
            }
        };

        let base_spec = BaseInputSpec {
            client,
            shape: shape.into(),
            dtype: storage_type,
            layout: layout.into(),
        };

        Self {
            base_spec,
            data_kind,
            input_dtype: dtype,
        }
    }

    pub fn generate_with_f32_host_data(self) -> (TensorHandle, HostData) {
        self.generate_with_host_data(HostDataType::F32)
    }

    pub fn generate_with_f64_host_data(self) -> (TensorHandle, HostData) {
        self.generate_with_host_data(HostDataType::F64)
    }

    pub fn generate_with_bool_host_data(self) -> (TensorHandle, HostData) {
        self.generate_with_host_data(HostDataType::Bool)
    }

    pub fn generate_test_tensor(self) -> TestTensor {
        let input_dtype = self.input_dtype.clone();
        let client = self.base_spec.client.clone();
        let (handle, host) = self.generate_with_host_data(HostDataType::F32);

        let mut tensor = TestTensor {
            handle,
            host,
            quantization: None,
        };

        if let InputDataType::Quantized(scheme) = input_dtype {
            apply_quantization(&client, &mut tensor, scheme);
        }

        tensor
    }

    pub fn f32_host_data(self) -> HostData {
        self.generate_with_host_data(HostDataType::F32).1
    }

    pub fn bool_host_data(self) -> HostData {
        self.generate_with_host_data(HostDataType::Bool).1
    }

    // Public API returning only TensorHandle
    pub fn generate_without_host_data(self) -> TensorHandle {
        let (shape, strides, dtype) = (
            self.base_spec.shape.clone(),
            self.base_spec.strides(),
            self.base_spec.dtype,
        );

        let mut handle = match self.data_kind {
            DataKind::Arange { scale } => build_arange(self.base_spec, scale),
            DataKind::Eye => build_eye(self.base_spec),
            DataKind::Random { seed, distribution } => {
                build_random(self.base_spec, seed, distribution)
            }
            DataKind::Zeros => build_zeros(self.base_spec),
            DataKind::Custom { data } => build_custom(self.base_spec, data),
        };
        handle.metadata.shape = shape;
        handle.metadata.strides = strides;
        handle.dtype = dtype;

        handle
    }

    pub fn generate_with_host_data(self, host_data_type: HostDataType) -> (TensorHandle, HostData) {
        let client = self.base_spec.client.clone();
        let tensor_handle = self.generate_without_host_data();
        let host_data =
            HostData::from_tensor_handle(&client, tensor_handle.clone(), host_data_type);
        (tensor_handle, host_data)
    }
}

pub struct BaseInputSpec {
    pub client: Client,
    pub shape: Shape,
    pub dtype: ElemType,
    pub layout: LayoutSpec,
}

impl BaseInputSpec {
    pub(crate) fn strides(&self) -> Strides {
        self.layout.compute_strides(&self.shape)
    }
}

pub struct RandomInputSpec {
    pub seed: u64,
    pub distribution: Distribution,
}

#[derive(Copy, Clone)]
pub enum Distribution {
    /// Uniform random over `[lower, upper]`.
    Uniform(f32, f32),
    /// Bernoulli random with probability `prob` of `1`.
    Bernoulli(f32),
    /// Normal (Gaussian) random with the given `mean` and `std`.
    Normal { mean: f32, std: f32 },
}

impl Distribution {
    /// `count` values of the distribution, drawn by a generator seeded with `seed`.
    ///
    /// # Guarantees
    ///
    /// The same `seed` and `count` give the same values on every call, each one a value its
    /// variant describes.
    pub fn sample(self, seed: u64, count: usize) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..count).map(|_| self.draw(&mut rng)).collect()
    }
}

impl Distribution {
    /// One value of the distribution, from `rng`'s next draw, or next two for a normal one.
    fn draw(self, rng: &mut StdRng) -> f32 {
        match self {
            Distribution::Uniform(lo, hi) => lo + (hi - lo) * rng.random::<f32>(),
            Distribution::Bernoulli(p) => f32::from(rng.random::<f32>() < p),
            Distribution::Normal { mean, std } => normal(rng, mean, std),
        }
    }
}

/// One value of the normal of `mean` and `std` by the Box–Muller transform, from two of `rng`'s
/// draws, which keeps `rand_distr` out of the dependencies.
fn normal(rng: &mut StdRng, mean: f32, std: f32) -> f32 {
    let u1 = rng.random::<f32>().max(f32::MIN_POSITIVE);
    let u2 = rng.random::<f32>();
    mean + std * (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: u64 = 42;
    const OTHER_SEED: u64 = 43;

    const N: usize = 100_000;

    fn mean(data: &[f32]) -> f32 {
        data.iter().sum::<f32>() / data.len() as f32
    }

    fn std_dev(data: &[f32], mean: f32) -> f32 {
        let var = data.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / data.len() as f32;
        var.sqrt()
    }

    #[test]
    fn same_seed_is_deterministic() {
        let dist = Distribution::Normal {
            mean: 1.0,
            std: 2.0,
        };
        assert_eq!(
            dist.sample(SEED, N),
            dist.sample(SEED, N),
            "same seed must reproduce data"
        );
    }

    #[test]
    fn different_seed_differs() {
        let dist = Distribution::Uniform(0.0, 1.0);
        assert_ne!(
            dist.sample(SEED, N),
            dist.sample(OTHER_SEED, N),
            "different seeds should differ"
        );
    }

    #[test]
    fn uniform_stays_in_range_with_expected_mean() {
        let (lo, hi) = (-3.0_f32, 5.0_f32);
        let data = Distribution::Uniform(lo, hi).sample(SEED, N);

        assert!(
            data.iter().all(|&x| x >= lo && x <= hi),
            "uniform values must land in [{lo}, {hi}]",
        );
        // Expected mean of U[lo, hi] is the midpoint.
        let expected = (lo + hi) / 2.0;
        assert!(
            (mean(&data) - expected).abs() < 0.05,
            "uniform mean {} too far from {expected}",
            mean(&data),
        );
    }

    #[test]
    fn bernoulli_is_binary_with_expected_rate() {
        let p = 0.3_f32;
        let data = Distribution::Bernoulli(p).sample(SEED, N);

        assert!(
            data.iter().all(|&x| x == 0.0 || x == 1.0),
            "bernoulli values must be 0 or 1",
        );
        assert!(
            (mean(&data) - p).abs() < 0.01,
            "bernoulli rate {} too far from {p}",
            mean(&data),
        );
    }

    #[test]
    fn normal_matches_mean_and_std() {
        let (m, s) = (1.5_f32, 0.5_f32);
        let data = Distribution::Normal { mean: m, std: s }.sample(SEED, N);

        let got_mean = mean(&data);
        let got_std = std_dev(&data, got_mean);
        assert!(
            (got_mean - m).abs() < 0.02,
            "normal mean {got_mean} too far from {m}",
        );
        assert!(
            (got_std - s).abs() < 0.02,
            "normal std {got_std} too far from {s}",
        );
    }
}
