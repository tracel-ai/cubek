use core::num::NonZeroUsize;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeUnitsContractSettings, CubeWindowedContractSettings, ScopeSettings,
};
use cubek_microkernel::matmul::cube::{MatmulPlaneLayout, MatmulUnitLayout};
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernelSettings;
use cubek_std::Hardware;

/// The units a plane lays on a device that commits to no width, the narrowest the settings were
/// measured at.
const UNCOMMITTED_PLANE_UNIT_COUNT: usize = 32;

/// A block of `rows` by `columns` outputs, `depth` contracted values a step.
const fn block(
    rows: usize,
    columns: usize,
    depth: usize,
) -> UnitRegistersMatmulMicrokernelSettings {
    UnitRegistersMatmulMicrokernelSettings {
        rows: NonZeroUsize::new(rows).unwrap(),
        columns: NonZeroUsize::new(columns).unwrap(),
        depth: NonZeroUsize::new(depth).unwrap(),
    }
}

/// The settings measured fastest for some convolution or gradient: a unit's block, the units a
/// plane lays along the columns, the planes of a cube and the steps of a stage.
const MEASURED: [(
    UnitRegistersMatmulMicrokernelSettings,
    usize,
    MatmulPlaneLayout,
    usize,
); 13] = [
    (block(8, 4, 4), 2, MatmulPlaneLayout::new(1, 4), 4),
    (block(8, 4, 4), 4, MatmulPlaneLayout::new(1, 4), 4),
    (block(4, 4, 4), 4, MatmulPlaneLayout::new(1, 2), 4),
    (block(8, 8, 4), 4, MatmulPlaneLayout::new(2, 2), 8),
    (block(8, 4, 4), 2, MatmulPlaneLayout::new(1, 4), 8),
    (block(8, 8, 4), 4, MatmulPlaneLayout::new(1, 2), 8),
    (block(8, 4, 4), 2, MatmulPlaneLayout::new(1, 2), 4),
    (block(4, 4, 4), 2, MatmulPlaneLayout::new(1, 4), 4),
    (block(8, 4, 4), 4, MatmulPlaneLayout::new(1, 4), 8),
    (block(8, 8, 4), 2, MatmulPlaneLayout::new(1, 4), 4),
    (block(4, 4, 4), 4, MatmulPlaneLayout::new(1, 4), 4),
    (block(4, 8, 4), 2, MatmulPlaneLayout::new(2, 4), 4),
    (block(8, 8, 2), 4, MatmulPlaneLayout::new(1, 2), 2),
];

/// How the output is cut over a cube's planes, a plane's units and each unit's registers: the
/// settings of the convolution that needs no matrix instruction and stages both operands in shared
/// memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeUnitsConvSettings {
    /// The block each unit holds.
    pub block: UnitRegistersMatmulMicrokernelSettings,
    /// Units a plane lays along the rows and the columns.
    pub units: MatmulUnitLayout,
    /// Planes a cube lays along the rows and the columns.
    pub planes: MatmulPlaneLayout,
    /// Block steps of the contraction one stage holds at most.
    pub stage_steps: NonZeroUsize,
}

impl CubeUnitsConvSettings {
    /// Every setting worth measuring on `hw`, none where a plane is a single unit.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let width = hw
            .plane_size()
            .map_or(UNCOMMITTED_PLANE_UNIT_COUNT, |width| width as usize);
        let full = hw.properties.hardware.max_units_per_cube as usize / width;
        MEASURED
            .into_iter()
            .filter(|(_, columns, planes, _)| {
                width >= *columns && width.is_multiple_of(*columns) && planes.count() <= full
            })
            .filter_map(|(block, columns, planes, stage_steps)| {
                Some(Self {
                    block,
                    units: MatmulUnitLayout::new(width / columns, columns),
                    planes,
                    stage_steps: NonZeroUsize::new(stage_steps)?,
                })
            })
            .collect()
    }
}

impl CubeUnitsConvSettings {
    /// Converts these settings into `cubek-compose` [`ScopeSettings`].
    pub(crate) fn to_scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: self.planes.count() as u32,
            contract: Some(CubeWindowedContractSettings::Units(
                CubeUnitsContractSettings {
                    block: self.block,
                    units: self.units,
                    planes: self.planes,
                    stage_step_count: self.stage_steps,
                },
            )),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

impl core::fmt::Display for CubeUnitsConvSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "B{}X{}X{}_U{}X{}_P{}X{}_S{}",
            self.block.rows,
            self.block.columns,
            self.block.depth,
            self.units.along_m,
            self.units.along_n,
            self.planes.along_m,
            self.planes.along_n,
            self.stage_steps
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

    /// The layer the tests share in `f32`, which most devices have no matrix instruction for.
    fn on(operation: ConvolutionOperation) -> ConvProblem {
        ConvProblem::from(&Conv2dProblem {
            operation,
            element: Conv2dElement::F32,
            ..dense()
        })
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
        for settings in settings {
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

    /// Why `settings` decline the forward on `hw`.
    fn declined(hw: &Hardware, settings: CubeUnitsConvSettings) -> String {
        let problem = on(ConvolutionOperation::Forward);
        let scope = settings.to_scope_settings();
        match PreparedLaunch::prepare_composable(hw, &problem, &scope) {
            Ok(_) => panic!("{settings} was served"),
            Err(why) => format!("{why:?}"),
        }
    }

    #[test]
    fn a_setting_larger_than_a_cube_is_declined() {
        let hw = devices::bare_h100();
        let settings = CubeUnitsConvSettings {
            planes: MatmulPlaneLayout::new(64, 64),
            ..CubeUnitsConvSettings::list(&hw)[0]
        };
        assert!(declined(&hw, settings).contains("more units than a cube"));
    }

    #[test]
    fn a_stage_past_the_shared_memory_is_declined() {
        let mut hw = devices::bare_h100();
        let settings = CubeUnitsConvSettings::list(&hw)[0];
        devices::topology(&mut hw).max_shared_memory_size = 1024;
        assert!(declined(&hw, settings).contains("more shared memory"));
    }

    #[test]
    fn planes_of_one_unit_list_no_setting() {
        assert!(CubeUnitsConvSettings::list(&cpu(12, 12)).is_empty());
    }
}
