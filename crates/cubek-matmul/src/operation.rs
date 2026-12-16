//! Top-level [`Matmul`] operation facade delegating tiled execution to `cubek-compose` while
//! preserving legacy `multi-level` execution when enabled.

use cubecl::client::Client;
#[cfg(feature = "multi-level")]
use cubecl::prelude::TensorBinding;
#[cfg(feature = "multi-level")]
use cubek_std::InputBinding;
#[cfg(feature = "tiled")]
use cubek_std::tensor::PlainTensor;

#[cfg(feature = "multi-level")]
use crate::definition::{MatmulElems, MatmulSetupError};
use crate::error::MatmulError;
#[cfg(feature = "multi-level")]
use crate::launch::ComplexMatmulOptions;
use crate::strategy::MatmulStrategy;

/// Top-level matrix multiplication facade.
#[derive(Clone, Default)]
pub struct Matmul {
    strategy: MatmulStrategy,
}

impl Matmul {
    /// Creates a [`Matmul`] operation configured with `strategy`.
    pub fn new(strategy: MatmulStrategy) -> Self {
        Self { strategy }
    }

    /// Executes `out = lhs @ rhs` on `client` over [`PlainTensor`] operands via `cubek-compose`.
    ///
    /// # Errors
    ///
    /// Returns [`MatmulError::Declined`] if tensor shapes are incompatible or planning fails.
    #[cfg(feature = "tiled")]
    pub fn execute(
        &self,
        client: &Client,
        lhs: PlainTensor,
        rhs: PlainTensor,
        out: PlainTensor,
    ) -> Result<(), MatmulError> {
        let compose_strategy = self.strategy.as_compose_strategy();
        crate::tiled::execute_tiled(client, lhs, rhs, out, &compose_strategy)?;
        Ok(())
    }

    /// Executes `out = lhs @ rhs + bias` in one fused `cubek-compose` launch.
    ///
    /// # Errors
    ///
    /// Returns [`MatmulError::Declined`] if tensor shapes are incompatible or planning fails.
    #[cfg(feature = "tiled")]
    pub fn execute_with_bias(
        &self,
        client: &Client,
        lhs: PlainTensor,
        rhs: PlainTensor,
        bias: PlainTensor,
        out: PlainTensor,
    ) -> Result<(), MatmulError> {
        let compose_strategy = self.strategy.as_compose_strategy();
        crate::tiled::execute_tiled_with_bias(client, lhs, rhs, bias, out, &compose_strategy)?;
        Ok(())
    }

    /// Executes `out = lhs @ rhs` over low-level [`InputBinding`] / [`TensorBinding`] bindings and
    /// [`MatmulElems`] (serving legacy `multi-level` callers).
    ///
    /// # Errors
    ///
    /// Returns [`MatmulError::Setup`] if configuration or launch fails.
    #[cfg(feature = "multi-level")]
    pub fn execute_bindings(
        &self,
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &mut MatmulElems,
    ) -> Result<(), MatmulError> {
        self.execute_bindings_setup(client, lhs, rhs, out, dtypes)
            .map_err(MatmulError::from)
    }

    /// Executes a complex (`c32`) matmul on `client` over interleaved `[..., 2]` `f32` bindings.
    ///
    /// # Errors
    ///
    /// Returns [`MatmulError::Setup`] if validation or launch fails.
    #[cfg(feature = "multi-level")]
    pub fn execute_complex(
        &self,
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &mut MatmulElems,
        options: ComplexMatmulOptions,
    ) -> Result<(), MatmulError> {
        crate::launch::launch_c32_ref(&self.strategy, client, lhs, rhs, out, dtypes, options)
            .map_err(MatmulError::from)
    }
}

#[cfg(feature = "multi-level")]
impl Matmul {
    #[allow(clippy::result_large_err)]
    pub(crate) fn execute_bindings_setup(
        &self,
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &mut MatmulElems,
    ) -> Result<(), MatmulSetupError> {
        match &self.strategy {
            MatmulStrategy::MultiLevel(strategy) => {
                strategy.launch_ref(client, lhs, rhs, out, dtypes)
            }
            #[cfg(feature = "tiled")]
            MatmulStrategy::Configured(settings) => {
                let lhs_p = PlainTensor::new(lhs.data().clone(), dtypes.lhs_global);
                let rhs_p = PlainTensor::new(rhs.data().clone(), dtypes.rhs_global);
                let out_p = PlainTensor::new(out, dtypes.acc_global);
                crate::tiled::execute_tiled(
                    client,
                    lhs_p,
                    rhs_p,
                    out_p,
                    &cubek_compose::Strategy::Configured(settings.clone()),
                )
                .map_err(MatmulSetupError::from)
            }
            MatmulStrategy::Heuristic => {
                let (first_lhs, first_rhs, first_out) = (lhs.clone(), rhs.clone(), out.clone());
                launch_with_fallback(
                    dtypes,
                    move |dtypes| {
                        crate::multi_level::Strategy::SimpleCyclicCmma(Default::default())
                            .launch_ref(client, first_lhs, first_rhs, first_out, dtypes)
                    },
                    move |dtypes| {
                        crate::multi_level::Strategy::SimpleUnit(Default::default())
                            .launch_ref(client, lhs, rhs, out, dtypes)
                    },
                )
            }
        }
    }
}

#[cfg(feature = "multi-level")]
#[allow(clippy::result_large_err)]
fn launch_with_fallback(
    dtypes: &mut MatmulElems,
    first: impl FnOnce(&mut MatmulElems) -> Result<(), MatmulSetupError>,
    fallback: impl FnOnce(&mut MatmulElems) -> Result<(), MatmulSetupError>,
) -> Result<(), MatmulSetupError> {
    let passed = dtypes.clone();
    let first = first(dtypes);
    if !matches!(
        first,
        Err(MatmulSetupError::Unavailable(_)
            | MatmulSetupError::InvalidConfig(_)
            | MatmulSetupError::Vectorization(_))
    ) {
        return first;
    }
    *dtypes = passed;
    fallback(dtypes)
}
