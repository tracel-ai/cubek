//! Output-sink contract and peer-agreement validation ([`SinkValidator`]).

use cubecl::CubeCount;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};

/// Candidate launch attributes checked against a [`SinkContract`].
#[derive(Debug, Clone)]
pub struct SinkValidationInput {
    /// Contract imposed by the caller's output sink.
    pub contract: SinkContract,
    /// Output shape and dispatch grid of the candidate launch.
    pub output_shape: SinkOutputShape,
    /// Producer shared memory footprint before adding the sink's requirement, in bytes.
    pub base_shared_memory_bytes: usize,
    /// Scope owning the output region handed to the sink.
    pub scope: Scope,
    /// Whether the candidate supports attaching an external sink at all.
    pub supports_sink: bool,
    /// Whether every unit of every cube executes the sink handoff uniformly.
    pub has_uniform_control_flow: bool,
    /// Whether the candidate implements explicit region handoff.
    pub supports_region_handoff: bool,
}

/// Validates a candidate launch against a [`SinkContract`] and verifies agreement across peer
/// sinks participating in a collective launch.
#[derive(Debug, Default)]
pub struct SinkValidator {}

impl SinkValidator {
    /// Creates a sink validator instance.
    pub const fn new() -> Self {
        Self {}
    }

    /// Validates `input` against `hw` and its embedded [`SinkContract`].
    ///
    /// # Errors
    ///
    /// Returns the specific [`SinkError`] describing the first unsatisfied requirement.
    pub fn validate(&self, hw: &Hardware, input: &SinkValidationInput) -> Result<(), SinkError> {
        check_capabilities(input)?;
        check_whole_planes(hw, input)?;
        check_cube_order(input)?;
        check_total_units(input)?;
        check_shared_memory(hw, input)
    }

    /// Verifies that every peer sink shares identical output geometry, static grid dimensions,
    /// cube order, and [`SinkContract`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] (from [`SinkError::PeerMismatch`]) if any peer disagrees with
    /// the first, or if any peer uses a dynamic cube count that cannot be compared on the host.
    pub fn validate_peer_agreement(
        &self,
        peers: &[(&SinkOutputShape, &SinkContract)],
    ) -> Result<(), Decline> {
        let Some((first_shape, first_contract)) = peers.first().copied() else {
            return Ok(());
        };
        for &(shape, contract) in &peers[1..] {
            if !peers_match(first_shape, first_contract, shape, contract) {
                return Err(SinkError::PeerMismatch.into_decline());
            }
        }
        Ok(())
    }
}

fn check_capabilities(input: &SinkValidationInput) -> Result<(), SinkError> {
    if !input.supports_sink {
        return Err(SinkError::SinkUnsupported);
    }
    if input.contract.require_region_handoff && !input.supports_region_handoff {
        return Err(SinkError::RegionHandoffUnsupported);
    }
    if input.contract.requires_uniform_control_flow && !input.has_uniform_control_flow {
        return Err(SinkError::NonUniformControlFlow);
    }
    if !input.contract.allow_plane_group_region && matches!(input.scope, Scope::PlaneGroup(_)) {
        return Err(SinkError::PlaneGroupOutputForbidden);
    }
    Ok(())
}

fn check_whole_planes(hw: &Hardware, input: &SinkValidationInput) -> Result<(), SinkError> {
    if !input.contract.requires_whole_planes {
        return Ok(());
    }
    let plane_width_units_count = hw.plane_dim().map_err(|_| SinkError::SinkUnsupported)?;
    let cube_dim_units_count = input.output_shape.cube_dim.num_elems();
    if !cube_dim_units_count.is_multiple_of(plane_width_units_count) {
        return Err(SinkError::CubeDimNotPlaneMultiple {
            cube_dim_units_count,
            plane_width_units_count,
        });
    }
    Ok(())
}

fn check_cube_order(input: &SinkValidationInput) -> Result<(), SinkError> {
    if let Some(required) = input.contract.required_cube_order
        && required != input.output_shape.cube_order
    {
        return Err(SinkError::SinkUnsupported);
    }
    Ok(())
}

fn check_total_units(input: &SinkValidationInput) -> Result<(), SinkError> {
    let Some(max_total_unit_count) = input.contract.max_total_unit_count else {
        return Ok(());
    };
    let CubeCount::Static(x, y, z) = input.output_shape.cube_count else {
        return Err(SinkError::DynamicCubeCountBounded);
    };
    let total_units_count = u128::from(x)
        * u128::from(y)
        * u128::from(z)
        * u128::from(input.output_shape.cube_dim.num_elems());
    if total_units_count > u128::from(max_total_unit_count) {
        return Err(SinkError::TotalUnitsExceeded {
            total_units_count,
            max_total_unit_count,
        });
    }
    Ok(())
}

fn check_shared_memory(hw: &Hardware, input: &SinkValidationInput) -> Result<(), SinkError> {
    let required_bytes = input
        .base_shared_memory_bytes
        .saturating_add(input.contract.extra_shared_memory_bytes);
    let budget_bytes = hw.shared_memory_budget();
    if required_bytes > budget_bytes {
        return Err(SinkError::SharedMemoryExceeded {
            required_bytes,
            budget_bytes,
        });
    }
    Ok(())
}

fn peers_match(
    left_shape: &SinkOutputShape,
    left_contract: &SinkContract,
    right_shape: &SinkOutputShape,
    right_contract: &SinkContract,
) -> bool {
    left_contract == right_contract
        && left_shape.width_count == right_shape.width_count
        && left_shape.element_count == right_shape.element_count
        && left_shape.elem_size_bytes == right_shape.elem_size_bytes
        && left_shape.cube_dim == right_shape.cube_dim
        && left_shape.cube_order == right_shape.cube_order
        && static_cube_counts_equal(&left_shape.cube_count, &right_shape.cube_count)
}

fn static_cube_counts_equal(left: &CubeCount, right: &CubeCount) -> bool {
    match (left, right) {
        (CubeCount::Static(lx, ly, lz), CubeCount::Static(rx, ry, rz)) => {
            lx == rx && ly == ry && lz == rz
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::CubeDim;
    use cubecl::device::DeviceId;
    use cubecl::server::Handle;
    use cubecl::tile::space::CubeOrder;
    use cubecl_common::device::ServiceId;
    use cubecl_environment::stream::StreamId;
    use cubek_std::devices;

    fn base_input() -> SinkValidationInput {
        SinkValidationInput {
            contract: SinkContract {
                requires_uniform_control_flow: true,
                single_write_per_cell: true,
                allow_plane_group_region: false,
                requires_whole_planes: true,
                extra_shared_memory_bytes: 1024,
                max_total_unit_count: Some(1_000_000),
                required_cube_order: Some(CubeOrder::RowMajor),
                require_region_handoff: false,
            },
            output_shape: SinkOutputShape {
                width_count: 4,
                element_count: 4096,
                elem_size_bytes: 2,
                cube_dim: CubeDim::new_1d(64),
                cube_count: CubeCount::Static(16, 1, 1),
                cube_order: CubeOrder::RowMajor,
            },
            base_shared_memory_bytes: 4096,
            scope: Scope::Cube,
            supports_sink: true,
            has_uniform_control_flow: true,
            supports_region_handoff: true,
        }
    }

    #[test]
    fn accepts_valid_sink_input() {
        assert_eq!(
            SinkValidator::new().validate(&devices::h100(), &base_input()),
            Ok(())
        );
    }

    #[test]
    fn detects_u128_overflow_beyond_u64_max() {
        let mut input = base_input();
        input.contract.max_total_unit_count = Some(u64::MAX);
        input.output_shape.cube_count = CubeCount::Static(u32::MAX, u32::MAX, 4);
        input.output_shape.cube_dim = CubeDim::new_1d(32);
        let result = SinkValidator::new().validate(&devices::h100(), &input);
        assert!(matches!(result, Err(SinkError::TotalUnitsExceeded { .. })));
    }

    #[test]
    fn declines_dynamic_cube_count_when_bounded() {
        let mut input = base_input();
        let service = ServiceId::of::<()>(DeviceId::new(0, 0));
        let count = Handle::new(service, StreamId::current(), 12).binding();
        input.output_shape.cube_count = CubeCount::Dynamic(count);
        assert_eq!(
            SinkValidator::new().validate(&devices::h100(), &input),
            Err(SinkError::DynamicCubeCountBounded)
        );
    }

    #[test]
    fn declines_cumulative_shared_memory_over_budget() {
        let hw = devices::h100();
        let mut input = base_input();
        input.base_shared_memory_bytes = hw.shared_memory_budget();
        input.contract.extra_shared_memory_bytes = 1;
        assert!(matches!(
            SinkValidator::new().validate(&hw, &input),
            Err(SinkError::SharedMemoryExceeded { .. })
        ));
    }

    #[test]
    fn declines_plane_group_when_forbidden_and_non_uniform() {
        let hw = devices::h100();
        let mut pg = base_input();
        pg.scope = Scope::PlaneGroup(core::num::NonZeroU32::new(2).unwrap());
        assert_eq!(
            SinkValidator::new().validate(&hw, &pg),
            Err(SinkError::PlaneGroupOutputForbidden)
        );

        let mut non_uniform = base_input();
        non_uniform.has_uniform_control_flow = false;
        assert_eq!(
            SinkValidator::new().validate(&hw, &non_uniform),
            Err(SinkError::NonUniformControlFlow)
        );
    }

    #[test]
    fn declines_non_multiple_cube_dim_and_missing_handoff_and_order() {
        let hw = devices::h100();
        let mut odd = base_input();
        odd.output_shape.cube_dim = CubeDim::new_1d(48);
        assert!(matches!(
            SinkValidator::new().validate(&hw, &odd),
            Err(SinkError::CubeDimNotPlaneMultiple {
                cube_dim_units_count: 48,
                plane_width_units_count: 32
            })
        ));

        let mut no_handoff = base_input();
        no_handoff.contract.require_region_handoff = true;
        no_handoff.supports_region_handoff = false;
        assert_eq!(
            SinkValidator::new().validate(&hw, &no_handoff),
            Err(SinkError::RegionHandoffUnsupported)
        );

        let mut bad_order = base_input();
        bad_order.output_shape.cube_order = CubeOrder::SwizzleRow(4);
        assert_eq!(
            SinkValidator::new().validate(&hw, &bad_order),
            Err(SinkError::SinkUnsupported)
        );
    }

    #[test]
    fn peer_agreement_returns_broken_on_elem_size_or_contract_mismatch() {
        let input = base_input();
        assert_eq!(
            SinkValidator::new().validate_peer_agreement(&[
                (&input.output_shape, &input.contract),
                (&input.output_shape, &input.contract),
            ]),
            Ok(())
        );

        let mut diff_elem = input.output_shape.clone();
        diff_elem.elem_size_bytes = 4;
        let err = SinkValidator::new()
            .validate_peer_agreement(&[
                (&input.output_shape, &input.contract),
                (&diff_elem, &input.contract),
            ])
            .expect_err("elem_size_bytes mismatch must fail");
        assert!(err.is_broken());

        let mut diff_contract = input.contract;
        diff_contract.single_write_per_cell = false;
        let err = SinkValidator::new()
            .validate_peer_agreement(&[
                (&input.output_shape, &input.contract),
                (&input.output_shape, &diff_contract),
            ])
            .expect_err("contract mismatch must fail");
        assert!(err.is_broken());
    }
}
