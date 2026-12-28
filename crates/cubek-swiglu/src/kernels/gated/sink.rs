//! Sink launch facade ([`GatedProductSink`]) and shared region decline constants for fused
//! gated-product launches.

use cubecl::tile::launch::{Decline, DestinationLaunch, SinkLaunch, Unbound};
use cubek_compose::PreparedSink;
use cubek_std::sink::{SinkContract, SinkOutputShape};

/// Declined when the product's rows, by its roles, by one role's columns, count past `u32`, which
/// the gated launch indexes the product in, whatever its sink.
pub const GATED_PRODUCT_PAST_32_BITS: Decline = cubek_compose::REGION_PRODUCT_PAST_32_BITS;

/// Declined when a float output records `amax` on a device without shared/global `Atomic<u32>`
/// max.
pub const GATED_AMAX_ATOMIC_UNSUPPORTED: Decline = cubek_compose::REGION_AMAX_ATOMIC_UNSUPPORTED;

/// Non-generic prepared gated-product sink ready to stream its float SwiGLU output into a
/// caller-supplied [`DestinationLaunch`] sink.
///
/// # Assumptions
///
/// - External callers satisfy the [`SinkContract`] validated when this sink was prepared.
/// - The closure passed to [`SinkLaunch::launch`] builds its operand from the handed [`Unbound`].
///
/// # Guarantees
///
/// - Delegates directly to `cubek-compose`'s [`PreparedSink`] over the fused region-contraction
///   launch, preserving uniform control flow across all cubes and units.
pub struct GatedProductSink {
    inner: PreparedSink,
}

impl GatedProductSink {
    /// Returns the immutable output shape and dispatch grid of this sink.
    pub fn output_shape(&self) -> SinkOutputShape {
        self.inner.output_shape()
    }

    /// Returns the [`SinkContract`] validated when this sink was prepared.
    pub fn contract(&self) -> SinkContract {
        self.inner.contract()
    }
}

impl GatedProductSink {
    pub(crate) fn new(inner: PreparedSink) -> Self {
        Self { inner }
    }
}

impl SinkLaunch for GatedProductSink {
    fn width(&self) -> usize {
        self.inner.width()
    }

    fn elements(&self) -> usize {
        self.inner.elements()
    }

    fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        self.inner.launch::<O>(sink);
    }
}
