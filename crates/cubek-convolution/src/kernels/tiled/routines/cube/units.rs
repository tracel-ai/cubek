use core::num::NonZeroUsize;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeWindowedContractSettings, ScopeSettings,
};
use cubek_microkernel::matmul::cube::{
    CubeUnitsMatmulMicrokernelSettings, MatmulPlaneLayout, MatmulUnitLayout,
};
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernelSettings;
use cubek_std::Hardware;

/// The units a plane lays on a device that commits to no width, the narrowest the settings were
/// measured at.
const UNCOMMITTED_PLANE_UNIT_COUNT: usize = 32;

/// A setting measured fastest for some convolution or gradient, whatever the width of a plane.
#[derive(Debug, Clone, Copy)]
struct MeasuredSetting {
    /// The rows, the columns and the depth of a unit's block.
    pub block: [usize; 3],
    /// Units a plane lays along the columns, the rest along the rows.
    pub unit_column_count: usize,
    /// Planes a cube lays along the rows and the columns.
    pub planes: [usize; 2],
    pub stage_step_count: usize,
}

const fn measured(
    block: [usize; 3],
    unit_column_count: usize,
    planes: [usize; 2],
    stage_step_count: usize,
) -> MeasuredSetting {
    MeasuredSetting {
        block,
        unit_column_count,
        planes,
        stage_step_count,
    }
}

const MEASURED: [MeasuredSetting; 13] = [
    measured([8, 4, 4], 2, [1, 4], 4),
    measured([8, 4, 4], 4, [1, 4], 4),
    measured([4, 4, 4], 4, [1, 2], 4),
    measured([8, 8, 4], 4, [2, 2], 8),
    measured([8, 4, 4], 2, [1, 4], 8),
    measured([8, 8, 4], 4, [1, 2], 8),
    measured([8, 4, 4], 2, [1, 2], 4),
    measured([4, 4, 4], 2, [1, 4], 4),
    measured([8, 4, 4], 4, [1, 4], 8),
    measured([8, 8, 4], 2, [1, 4], 4),
    measured([4, 4, 4], 4, [1, 4], 4),
    measured([4, 8, 4], 2, [2, 4], 4),
    measured([8, 8, 2], 4, [1, 2], 2),
];

impl MeasuredSetting {
    /// This setting over planes of `plane_width` units, `None` where they do not divide into its
    /// columns.
    fn over(self, plane_width: usize) -> Option<CubeUnitsMatmulMicrokernelSettings> {
        if !plane_width.is_multiple_of(self.unit_column_count) {
            return None;
        }
        let [rows, columns, depth] = self.block.map(NonZeroUsize::new);
        let [planes_along_m, planes_along_n] = self.planes;
        Some(CubeUnitsMatmulMicrokernelSettings {
            unit: UnitRegistersMatmulMicrokernelSettings {
                rows: rows?,
                columns: columns?,
                depth: depth?,
            },
            units: MatmulUnitLayout::new(
                plane_width / self.unit_column_count,
                self.unit_column_count,
            ),
            planes: MatmulPlaneLayout::new(planes_along_m, planes_along_n),
            stage_step_count: NonZeroUsize::new(self.stage_step_count)?,
        })
    }
}

/// How the output is cut over a cube's planes, a plane's units and each unit's registers: the
/// settings of the convolution that needs no matrix instruction and stages both operands in shared
/// memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeUnitsConvSettings {
    /// The cube's microkernel, its block, its units, its planes and its stages.
    pub microkernel: CubeUnitsMatmulMicrokernelSettings,
}

impl CubeUnitsConvSettings {
    /// Every setting worth measuring on `hw`, none where a plane is a single unit.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let width = hw
            .plane_size()
            .map_or(UNCOMMITTED_PLANE_UNIT_COUNT, |width| width as usize);
        let most_planes = hw.properties.hardware.max_units_per_cube as usize / width;
        MEASURED
            .into_iter()
            .filter_map(|setting| setting.over(width))
            .filter(|microkernel| microkernel.planes.count() <= most_planes)
            .map(|microkernel| Self { microkernel })
            .collect()
    }
}

impl CubeUnitsConvSettings {
    /// Converts these settings into `cubek-compose` [`ScopeSettings`].
    pub(crate) fn to_scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: self.microkernel.planes.count() as u32,
            contract: Some(CubeWindowedContractSettings::Units(self.microkernel)),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

impl core::fmt::Display for CubeUnitsConvSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let CubeUnitsMatmulMicrokernelSettings {
            unit,
            units,
            planes,
            stage_step_count,
        } = self.microkernel;
        write!(
            f,
            "B{}X{}X{}_U{}X{}_P{}X{}_S{stage_step_count}",
            unit.rows,
            unit.columns,
            unit.depth,
            units.along_m,
            units.along_n,
            planes.along_m,
            planes.along_n,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::ConvolutionOperation;
    use crate::eval::benchmarks::{Conv2dElement, Conv2dProblem};
    use crate::kernels::tiled::routines::test_support::{cpu, dense};
    use crate::kernels::tiled::{ConvBias, ConvLauncher, ConvProblem};
    use cubek_compose::{ContractMicrokernel, MicrokernelNode, PreparedLaunch};
    use cubek_std::devices;

    /// The layer the tests share as the launcher prepares it, in `f32`, which most devices have no
    /// matrix instruction for.
    fn on(operation: ConvolutionOperation) -> ConvProblem {
        ConvProblem::from(&Conv2dProblem {
            operation,
            element: Conv2dElement::F32,
            ..dense()
        })
        .flattened_if_flattenable()
    }

    fn contracts_in_units(prepared: &PreparedLaunch) -> bool {
        matches!(
            prepared.blueprint().node_at(0),
            Some(MicrokernelNode::Contract(ContractMicrokernel::CubeUnits(_)))
        )
    }

    #[test]
    fn every_operation_prepares_without_any_feature() {
        let hw = devices::lacking_every_feature(devices::bare_h100());
        for operation in [
            ConvolutionOperation::Forward,
            ConvolutionOperation::BackwardData,
            ConvolutionOperation::BackwardWeight,
        ] {
            let prepared = ConvLauncher::prepare_first_cube_units(&hw, &on(operation))
                .unwrap_or_else(|refusal| panic!("{operation:?}: {refusal:?}"));
            assert!(contracts_in_units(&prepared), "{operation:?}");
        }
    }

    /// A width the runtime made up lays no unit, and the cube keeps within what the device holds.
    #[test]
    fn a_device_committing_to_no_plane_width_is_laid_in_planes_of_its_own() {
        let hw = devices::wgpu_no_subgroups();
        let settings = CubeUnitsConvSettings::list(&hw);
        assert!(!settings.is_empty());
        for CubeUnitsConvSettings {
            microkernel: settings,
        } in settings
        {
            assert_eq!(settings.units.count(), UNCOMMITTED_PLANE_UNIT_COUNT);
            assert!(settings.units.count() * settings.planes.count() <= 256);
        }
    }

    /// The bias is added by the device's planes, whatever planes the cube is laid in.
    #[test]
    fn a_bias_is_declined_where_the_device_commits_to_no_plane_width() {
        let hw = devices::wgpu_no_subgroups();
        let plain = on(ConvolutionOperation::Forward);
        let biased = ConvProblem {
            bias: ConvBias::PerChannel,
            ..plain.clone()
        };
        assert!(ConvLauncher::prepare_first_cube_units(&hw, &plain).is_ok());
        assert!(ConvLauncher::prepare_first_cube_units(&hw, &biased).is_err());
        let committed = devices::bare_h100();
        assert!(ConvLauncher::prepare_first_cube_units(&committed, &biased).is_ok());
    }

    #[test]
    fn planes_of_one_unit_list_no_setting() {
        assert!(CubeUnitsConvSettings::list(&cpu(12, 12)).is_empty());
    }
}
