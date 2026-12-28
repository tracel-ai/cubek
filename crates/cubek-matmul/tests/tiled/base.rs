//! A tile-DSL routine setting reached by name against the host's product: a dense one
//! ([`Product`]), or one an index or a packing makes ([`RoutineProduct`]).

use core::fmt::{Debug, Display, Formatter};
use core::marker::PhantomData;

use cubecl::bytes::Bytes;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::{CubeElement, Scalar};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, shape};
use cubek_matmul::Matmul;
use cubek_matmul::kernels::{
    MatmulPrepared, MatmulRoutineSettings, MatmulTensors, MatmulWorkspace, MatmulWorkspaceBytes,
    tensor::{PlainTensor, StoredTensor},
};
use cubek_std::Hardware;
use cubek_test_utils::{HostData, ScopeChecker, TestInput, Written};

use crate::matmul::{Declines, F16, F32, I32, Product};

/// A workspace of `bytes` on `client` whose partials carry non-zero bytes from an earlier launch
/// while its arrival counters start zeroed.
pub(crate) fn used_workspace(client: &Client, bytes: MatmulWorkspaceBytes) -> MatmulWorkspace {
    let partials_len = usize::try_from(bytes.partials_bytes.max(size_of::<u32>() as u64))
        .expect("workspace partials bytes fit in usize");
    MatmulWorkspace {
        partials: client.create_from_slice(&vec![7; partials_len]),
        ..MatmulWorkspace::allocate(client, bytes)
    }
}

/// Whether `settings` requires a caller-owned last-arrival workspace.
pub(crate) const fn uses_workspace(settings: MatmulRoutineSettings) -> bool {
    matches!(
        settings,
        MatmulRoutineSettings::HypercubeLastArrival(_)
            | MatmulRoutineSettings::HypercubeShuffleLastArrival(_)
    )
}

/// A product a routine setting launches: the tensors it hands the setting, and what the host says
/// the setting writes.
pub(crate) trait RoutineProduct: Debug + Clone {
    /// `settings` launched on this product, and the output it wrote.
    ///
    /// # Errors
    ///
    /// Why `settings` runs no such product on `hw`.
    fn launch(
        &self,
        hw: &Hardware,
        client: &Client,
        settings: MatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline>;

    /// What the routine writes, computed on the host.
    fn reference(&self) -> HostData;

    /// An output of `shape` in `element` holding NaN, so a cell the routine never writes fails
    /// the comparison: the tensor, and the same as the routine writes into it.
    fn poisoned(client: &Client, shape: Shape, element: ElemType) -> (TensorHandle, PlainTensor) {
        let cells = shape.num_elements();
        let handle = TestInput::builder(client.clone(), shape)
            .dtype(element)
            .custom(vec![f32::NAN; cells])
            .generate_without_host_data();
        (handle.clone(), PlainTensor::from_handle(handle))
    }

    /// The largest difference from the reference accepted.
    fn tolerance(&self) -> f32;
}

impl RoutineProduct for Product {
    fn launch(
        &self,
        hw: &Hardware,
        client: &Client,
        settings: MatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline> {
        let (lhs, rhs, out) = self.tensors(client);
        let tensors = MatmulTensors::writing_into(
            client,
            StoredTensor::plain(PlainTensor::from_handle(lhs)),
            StoredTensor::plain(PlainTensor::from_handle(rhs)),
            PlainTensor::from_handle(out.clone()),
            settings.rows_kind(),
        )?;
        let tensors = if uses_workspace(settings) {
            match Matmul::workspace_bytes_for_problem(hw, &tensors.problem()) {
                Some(bytes) => tensors.with_workspace(used_workspace(client, bytes)),
                None => tensors,
            }
        } else {
            tensors
        };
        let prepared = MatmulPrepared::prepare(hw, &tensors.problem(), settings)?;
        prepared.launch(&tensors)?;
        Ok(out)
    }

    fn reference(&self) -> HostData {
        Product::reference(self)
    }

    fn tolerance(&self) -> f32 {
        Product::tolerance(self, &cubecl::test_device().client())
    }
}

/// A routine setting on one product.
pub(crate) struct AtSetting<S, P> {
    pub settings: S,
    pub product: P,
}

impl<S: Clone, P: Clone> AtSetting<S, P> {
    /// Each of `settings` on each of `products`.
    pub(crate) fn every(settings: impl IntoIterator<Item = S>, products: &[P]) -> Vec<Self> {
        settings
            .into_iter()
            .flat_map(|settings| {
                products.iter().map(move |product| AtSetting {
                    settings: settings.clone(),
                    product: product.clone(),
                })
            })
            .collect()
    }
}

impl<S: Display, P: Debug> Debug for AtSetting<S, P> {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} on {:?}", self.settings, self.product)
    }
}

/// Checks matmul routine settings against the host's product.
pub(crate) struct ByRoutine<P = Product> {
    hw: Hardware,
    declines: Declines,
    product: PhantomData<P>,
}

impl<P: RoutineProduct> ByRoutine<P> {
    pub(crate) fn new(declines: Declines) -> Self {
        Self {
            hw: Hardware::from_client(&cubecl::test_device().client()),
            declines,
            product: PhantomData,
        }
    }

    /// Each of `settings` on each of `products`.
    pub(crate) fn at<S: Into<MatmulRoutineSettings>>(
        &self,
        settings: impl IntoIterator<Item = S>,
        products: &[P],
    ) -> Vec<AtSetting<MatmulRoutineSettings, P>> {
        AtSetting::every(settings.into_iter().map(Into::into), products)
    }

    /// The first setting of `settings` on each of `products`.
    pub(crate) fn at_lead<S: Into<MatmulRoutineSettings>>(
        &self,
        settings: impl IntoIterator<Item = S>,
        products: &[P],
    ) -> Vec<AtSetting<MatmulRoutineSettings, P>> {
        self.at(settings.into_iter().take(1), products)
    }

    /// The device settings are listed and launched for.
    pub(crate) fn hw(&self) -> &Hardware {
        &self.hw
    }
}

impl<P: RoutineProduct> ScopeChecker for ByRoutine<P> {
    type Case = AtSetting<MatmulRoutineSettings, P>;

    /// # Panics
    ///
    /// Where a routine that declines nothing refuses a product.
    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let launched = case.product.launch(&self.hw, client, case.settings);
        let on_cpu = client.properties().hardware.num_cpu_cores.is_some();
        match (launched, self.declines) {
            (Ok(out), _) => Ok(Product::written(out)),
            (Err(why), Declines::AsItStates) => Err(why),
            (Err(why @ Decline::CubePastDevice { .. }), Declines::Never) if on_cpu => Err(why),
            (Err(why), Declines::Never) => panic!("{case:?} refused: {why:?}"),
        }
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        vec![case.product.reference()]
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        case.product.tolerance()
    }
}

/// The products the routines are held to, by how many rows they hold.
impl Product {
    /// Products of many rows, for the routines that tile them: square in both elements, a
    /// rectangle, batches, an lhs laid along `m`, an rhs laid along `k` at a depth no line wider
    /// than eight divides, and extents no tile divides.
    pub(crate) fn many_rows() -> Vec<Self> {
        vec![
            Self::of(F32).m(256).n(256).k(256),
            Self::of(F16).m(256).n(256).k(256),
            Self::of(F32).m(64).n(128).k(32),
            Self::of(F32)
                .m(64)
                .n(64)
                .k(64)
                .batched(shape![3], shape![3]),
            Self::of(F32).m(256).n(128).k(64).lhs_along_m(),
            Self::of(F16).m(256).n(128).k(64).lhs_along_m(),
            Self::of(F32).m(200).n(48).k(56).rhs_along_k(),
            Self::of(F32).m(37).n(41).k(53),
        ]
    }

    /// Products of at most eight rows, a decode step's, for the routines that hold their rows
    /// whole: an rhs laid either way, a depth no line wider than one divides, and a model's
    /// projection in `f16`.
    pub(crate) fn few_rows() -> Vec<Self> {
        vec![
            Self::of(F32).m(4).n(24).k(40),
            Self::of(F32).m(4).n(24).k(40).rhs_along_k(),
            Self::of(F32).m(3).n(40).k(41).rhs_along_k(),
            Self::of(F16).m(1).n(256).k(256).rhs_along_k(),
            Self::of(F16).m(8).n(96).k(128),
        ]
    }

    /// `m` rows of an `i32` product, its rhs laid either way: summed exactly, in `i32`.
    pub(crate) fn integers(m: usize) -> Vec<Self> {
        let product = Self::of(I32).m(m).n(24).k(40);
        vec![product.clone(), product.rhs_along_k()]
    }
}

/// `values` uploaded as a dense row-major tensor of `shape`.
pub(crate) fn upload<E: CubeElement + Scalar>(
    client: &Client,
    shape: &[usize],
    values: &[E],
) -> PlainTensor {
    let handle = TensorHandle::new_contiguous(
        Shape::from(shape.to_vec()),
        client.create(Bytes::from_elems(values.to_vec())),
        E::elem_type_native(),
    );
    PlainTensor::from_handle(handle)
}
