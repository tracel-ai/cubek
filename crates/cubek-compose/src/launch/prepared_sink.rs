//! Public prepared-sink facade ([`PreparedSink`]).

use cubecl::tile::launch::{Decline, DestinationLaunch, SinkLaunch, Unbound};
use cubek_std::Hardware;
use cubek_std::sink::{SinkContract, SinkOutputShape};

use crate::launch::cube_sink_launcher::{CubeSinkBinding, CubeSinkLauncher};
use crate::launch::hypercube_sink_launcher::{HypercubeSinkBinding, HypercubeSinkLauncher};
use crate::launch::plane_sink_launcher::{PlaneSinkBinding, PlaneSinkLauncher};
use crate::launch::sink_binding::SinkBinding;
use crate::launch::sink_launcher::SinkLauncher;
use crate::launch::sink_validator::SinkValidator;
use crate::launch::unit_sink_launcher::{UnitSinkBinding, UnitSinkLauncher};

/// Non-generic prepared composition launch ready to stream its output into a caller-supplied
/// [`DestinationLaunch`] sink.
///
/// # Assumptions
///
/// - External callers satisfy the [`SinkContract`] validated at construction (for example,
///   checking collective failure flags and calling [`validate_peer_agreement`](Self::validate_peer_agreement)
///   before launching).
/// - The closure passed to [`SinkLaunch::launch`] builds its operand from the handed [`Unbound`].
///
/// # Guarantees
///
/// - Every unit of every cube executes `O::serve` and `dest.finish` once per launch under uniform
///   control flow, with no early termination on idle cubes.
/// - [`output_shape`](Self::output_shape), [`width`](SinkLaunch::width), and
///   [`elements`](SinkLaunch::elements) are immutable and inspectable before
///   [`SinkLaunch::launch`].
/// - All contract validation and operand binding complete before construction returns, so
///   [`SinkLaunch::launch`] is infallible.
pub struct PreparedSink {
    launcher: SinkLauncher,
    contract: SinkContract,
    output_shape: SinkOutputShape,
}

impl PreparedSink {
    /// Validates `binding` against `hw` and builds a scope-matched prepared sink.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `binding` violates its [`SinkContract`] on `hw`.
    pub fn try_new(hw: &Hardware, binding: SinkBinding) -> Result<Self, Decline> {
        match binding {
            SinkBinding::Unit(inner) => Self::new_unit(hw, *inner),
            SinkBinding::Plane(inner) => Self::new_plane(hw, *inner),
            SinkBinding::Cube(inner) => Self::new_cube(hw, *inner),
            SinkBinding::Hypercube(inner) => Self::new_hypercube(hw, *inner),
        }
    }

    /// Validates `binding` against `hw` and builds a unit-scope prepared sink.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `binding` violates its [`SinkContract`] on `hw`.
    pub fn new_unit(hw: &Hardware, binding: UnitSinkBinding) -> Result<Self, Decline> {
        let contract = binding.contract;
        let output_shape = binding.output_shape.clone();
        let launcher = SinkLauncher::unit(UnitSinkLauncher::try_new(hw, binding)?);
        Ok(Self {
            launcher,
            contract,
            output_shape,
        })
    }

    /// Validates `binding` against `hw` and builds a plane-scope prepared sink.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `binding` violates its [`SinkContract`] on `hw`.
    pub fn new_plane(hw: &Hardware, binding: PlaneSinkBinding) -> Result<Self, Decline> {
        let contract = binding.contract;
        let output_shape = binding.output_shape.clone();
        let launcher = SinkLauncher::plane(PlaneSinkLauncher::try_new(hw, binding)?);
        Ok(Self {
            launcher,
            contract,
            output_shape,
        })
    }

    /// Validates `binding` against `hw` and builds a cube-scope prepared sink.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `binding` violates its [`SinkContract`] on `hw`.
    pub fn new_cube(hw: &Hardware, binding: CubeSinkBinding) -> Result<Self, Decline> {
        let contract = binding.contract;
        let output_shape = binding.output_shape.clone();
        let launcher = SinkLauncher::cube(CubeSinkLauncher::try_new(hw, binding)?);
        Ok(Self {
            launcher,
            contract,
            output_shape,
        })
    }

    /// Validates `binding` against `hw` and builds a hypercube-scope prepared sink.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `hw` lacks cube-meeting support or `binding` violates
    /// its [`SinkContract`] on `hw`.
    pub fn new_hypercube(hw: &Hardware, binding: HypercubeSinkBinding) -> Result<Self, Decline> {
        let contract = binding.contract;
        let output_shape = binding.output_shape.clone();
        let launcher = SinkLauncher::hypercube(HypercubeSinkLauncher::try_new(hw, binding)?);
        Ok(Self {
            launcher,
            contract,
            output_shape,
        })
    }

    /// Returns the immutable output shape and dispatch grid of this sink.
    pub fn output_shape(&self) -> SinkOutputShape {
        self.launcher.output_shape()
    }

    /// Returns the [`SinkContract`] validated when this sink was prepared.
    pub fn contract(&self) -> SinkContract {
        self.contract
    }

    /// Verifies that every peer sink shares identical vector width, element count, element byte
    /// size, static grid dimensions, cube order, and [`SinkContract`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if any peer disagrees with the first or uses a dynamic cube
    /// count that cannot be compared on the host.
    pub fn validate_peer_agreement(peers: &[&PreparedSink]) -> Result<(), Decline> {
        validate_peers(peers)
    }
}

impl SinkLaunch for PreparedSink {
    fn width(&self) -> usize {
        self.output_shape.width_count
    }

    fn elements(&self) -> usize {
        self.output_shape.element_count
    }

    fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        self.launcher.launch::<O>(sink);
    }
}

fn validate_peers(peers: &[&PreparedSink]) -> Result<(), Decline> {
    let pairs: Vec<(&SinkOutputShape, &SinkContract)> = peers
        .iter()
        .map(|peer| (&peer.output_shape, &peer.contract))
        .collect();
    SinkValidator::new().validate_peer_agreement(&pairs)
}

#[cfg(test)]
mod tests {
    use super::PreparedSink;
    use crate::blueprint::CompositionBlueprint;
    use crate::compile::{MicrokernelComposition, MicrokernelNode};
    use crate::launch::cube_sink_launcher::CubeSinkBinding;
    use crate::launch::operands::KernelOperandsLaunch;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::space::CubeOrder;
    use cubecl::tile::{Dimension, Geometry, Launcher, Levels, Partitioning, Space, StageStorage};
    use cubek_std::devices;
    use cubek_std::routine::{CubeResources, Grid};
    use cubek_std::scope::Scope;
    use cubek_std::sink::{SinkContract, SinkOutputShape};
    use cubek_std::tensor::PlainTensor;
    use cubek_test_utils::client;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    fn dummy_sink(
        width_count: usize,
        elem_size_bytes: usize,
        contract: SinkContract,
    ) -> PreparedSink {
        let client = client();
        let hw = devices::h100();
        let space = Space::new(&[(M, 16), (N, 16), (K, 16)]);
        let levels = Levels::leaf(&[(M, 16), (N, 16)]).cubes(&[M, N]).build();
        let partitioning = Partitioning::new(space.clone(), levels);
        let grid = Grid::new(
            &hw,
            &partitioning,
            CubeResources {
                plane_width: 32,
                shared_memory: 0,
            },
        )
        .expect("grid fits");
        let launcher = Launcher::new(
            &client,
            partitioning.clone(),
            &space,
            cubecl::tile::launch::Grid::Stated {
                cube_count: grid.launch.cube_count.clone(),
                cube_dim: grid.launch.cube_dim,
            },
        )
        .expect("launcher builds");
        let elem = ElemType::Float(FloatKind::F32);
        let lhs_t = PlainTensor::zeros(&client, &[16, 16], [16, 1], elem);
        let rhs_t = PlainTensor::zeros(&client, &[16, 16], [16, 1], elem);
        let lhs = launcher
            .arg(lhs_t.binding().clone(), elem)
            .dimensions(&[M, K])
            .vectorize(1)
            .build()
            .expect("lhs binds")
            .arg();
        let rhs = launcher
            .arg(rhs_t.binding().clone(), elem)
            .dimensions(&[K, N])
            .vectorize(1)
            .build()
            .expect("rhs binds")
            .arg();
        let geom = Geometry::row_major(&[16, 16]);
        let unbound = launcher
            .unbound(&geom)
            .dimensions(&[M, N])
            .vectorize(width_count)
            .build_spec()
            .expect("unbound builds");
        let output_shape = SinkOutputShape {
            width_count,
            element_count: 256,
            elem_size_bytes,
            cube_dim: grid.launch.cube_dim,
            cube_count: grid.launch.cube_count.clone(),
            cube_order: CubeOrder::RowMajor,
        };
        let blueprint = CompositionBlueprint {
            partitioning,
            composition: MicrokernelComposition {
                scope: Scope::Cube,
                nodes: vec![MicrokernelNode::Load],
                tile_slot_count: 1,
                max_unroll_count: 1,
            },
            storage: StageStorage::STRIDED,
            reduction_unroll_count: 1,
        };
        let binding = CubeSinkBinding {
            client,
            partitioning: launcher.partitioning_arg(),
            operands: KernelOperandsLaunch::two_inputs(lhs, rhs),
            unbound,
            tma_output: None,
            elements: [elem; 4],
            output_shape,
            contract,
            blueprint,
            grid,
            output_scope: Scope::Cube,
            supports_sink: true,
            supports_region_handoff: false,
        };
        PreparedSink::new_cube(&hw, binding).expect("sink validates")
    }

    #[test]
    fn peer_agreement_accepts_matching_sinks() {
        let contract = SinkContract::default();
        let first = dummy_sink(4, 4, contract);
        let second = dummy_sink(4, 4, contract);
        assert_eq!(
            PreparedSink::validate_peer_agreement(&[&first, &second]),
            Ok(())
        );
    }

    #[test]
    fn peer_agreement_returns_broken_on_width_mismatch() {
        let contract = SinkContract::default();
        let first = dummy_sink(4, 4, contract);
        let second = dummy_sink(2, 4, contract);
        let err = PreparedSink::validate_peer_agreement(&[&first, &second])
            .expect_err("width mismatch must decline");
        assert!(err.is_broken());
    }

    #[test]
    fn peer_agreement_returns_broken_on_contract_mismatch() {
        let first = dummy_sink(4, 4, SinkContract::default());
        let other = SinkContract {
            single_write_per_cell: true,
            ..SinkContract::default()
        };
        let second = dummy_sink(4, 4, other);
        let err = PreparedSink::validate_peer_agreement(&[&first, &second])
            .expect_err("contract mismatch must decline");
        assert!(err.is_broken());
    }
}
