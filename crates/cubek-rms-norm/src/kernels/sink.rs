//! Prepared RMS-norm sink adapter ([`RmsNormSinkLaunch`]).

use cubecl::tile::Geometry;
use cubecl::tile::launch::{DestinationLaunch, SinkLaunch, Unbound};
use cubek_compose::PreparedLaunch;

use crate::kernels::{RmsNormBinding, RmsNormCandidate, RmsNormTensors};

/// RMS-norm launch prepared for a caller-supplied [`DestinationLaunch`] sink.
pub struct RmsNormSinkLaunch {
    tensors: RmsNormTensors<Geometry>,
    prepared: PreparedLaunch,
    epsilon: f32,
    binding: RmsNormBinding<Unbound>,
}

impl RmsNormSinkLaunch {
    pub(crate) fn new(
        tensors: RmsNormTensors<Geometry>,
        prepared: PreparedLaunch,
        epsilon: f32,
        binding: RmsNormBinding<Unbound>,
    ) -> Self {
        Self {
            tensors,
            prepared,
            epsilon,
            binding,
        }
    }
}

impl core::fmt::Debug for RmsNormSinkLaunch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RmsNormSinkLaunch")
            .field("tensors", &self.tensors)
            .field("prepared", &self.prepared)
            .field("epsilon", &self.epsilon)
            .finish_non_exhaustive()
    }
}

impl SinkLaunch for RmsNormSinkLaunch {
    fn width(&self) -> usize {
        self.prepared.width()
    }

    fn elements(&self) -> usize {
        self.tensors.out().shape().iter().product()
    }

    fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        let binding = self.binding.map_out(sink);
        RmsNormCandidate::dispatch_prepared::<O, _>(
            &self.tensors,
            binding,
            &self.prepared,
            self.epsilon,
        )
        .expect("validated RMS-norm sink launch executes");
    }
}
