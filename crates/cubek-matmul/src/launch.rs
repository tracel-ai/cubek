//! Launch entry points delegating to [`Matmul`] and complex matmul execution.

use cubecl::{client::Client, prelude::TensorBinding};
use cubek_std::InputBinding;

use crate::{
    Matmul,
    definition::{MatmulElems, MatmulSetupError},
    strategy::Strategy,
};

mod complex;
pub use complex::{ComplexMatmulOptions, launch_c32_ref};

/// Launches a matrix multiplication kernel via [`Matmul::execute_bindings`], under its assumptions.
///
/// # Errors
///
/// Returns [`MatmulSetupError`] if the strategy declines or cannot configure the problem on
/// `client`'s device.
#[allow(clippy::result_large_err)]
pub fn launch_ref(
    strategy: &Strategy,
    client: &Client,
    lhs: InputBinding,
    rhs: InputBinding,
    out: TensorBinding,
    dtypes: &mut MatmulElems,
) -> Result<(), MatmulSetupError> {
    Matmul::new(strategy.clone()).execute_bindings_setup(client, lhs, rhs, out, dtypes)
}
