//! Non-generic prepared sink launch ([`MatmulSink`]) wrapping `cubek-compose`'s [`PreparedSink`].

use crate::kernels::setting_launcher::MatmulSettingLauncher;
use crate::kernels::{MatmulRoutineSettings, MatmulSinkOutput, MatmulTensors};
use cubecl::tile::launch::{Decline, DestinationLaunch, SinkLaunch, Unbound};
use cubek_compose::{
    HypercubeExchange, KernelOperandsLaunch, PreparedLaunch, PreparedSink, SinkOperands,
};
use cubek_std::Hardware;
use cubek_std::routine::Breakable;
use cubek_std::scope::Scope;

const SINK_REQUIRES_CONTRACT_META: &str =
    "a prepared matmul sink launch carries tiled-contraction binding metadata";

/// Non-generic prepared matmul ready to write into a caller-supplied [`DestinationLaunch`] sink.
pub struct MatmulSink {
    inner: PreparedSink,
}

impl MatmulSink {
    /// Prepares `settings` on `hw` for a caller-bound sink over `tensors`.
    pub(crate) fn prepare(
        hw: &Hardware,
        tensors: MatmulTensors<MatmulSinkOutput>,
        settings: MatmulRoutineSettings,
    ) -> Result<Self, Decline> {
        let tensors = tensors.into_rows_kind(settings.rows_kind())?;
        let problem = tensors.problem();
        let contract = MatmulSettingLauncher::sink_contract_for_settings(settings);
        let prepared = PreparedLaunch::prepare_composable_with_contract(
            hw,
            &problem,
            &settings.scope_settings(),
            MatmulSettingLauncher::workspace_policy_of(&problem),
            Some(&contract),
        )?;
        let Some(meta) = prepared.contract_meta() else {
            return Breakable::broken(SINK_REQUIRES_CONTRACT_META);
        };
        let binding = tensors.bind_prepared(&prepared)?;
        let hypercube = match prepared.blueprint().scope() == Scope::Hypercube {
            true => {
                let merge = tensors.bind_last_arrival_prepared(&prepared, &binding.launcher)?;
                Some(HypercubeExchange {
                    slots: merge.slots.arg(),
                    arrivals: merge.arrivals,
                })
            }
            false => None,
        };
        let inner = PreparedSink::from_prepared(
            hw,
            &prepared,
            contract,
            SinkOperands {
                client: tensors.client().clone(),
                partitioning: binding.launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
                unbound: binding.out,
                hypercube,
                elements: meta.kernel_elements,
            },
        )?;
        Ok(Self { inner })
    }
}

impl SinkLaunch for MatmulSink {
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
