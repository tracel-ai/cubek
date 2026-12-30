//! The workspace sizes a process has worked out ([`WorkspaceSizer`]).

use crate::kernels::{
    HypercubeLastArrivalMatmulRoutineSettings, HypercubeShuffleLastArrivalMatmulRoutineSettings,
    MatmulKey, MatmulWorkspaceBytes,
};
use cubecl::ir::{DeviceProperties, TargetProperties};
use cubecl_environment::sync::{Arc, Mutex};
use cubek_std::Hardware;
use std::collections::HashMap;

/// Sizes the workspace of each kind of product once a device: sizing prepares every last-arrival
/// setting, which for a packed input takes milliseconds of the host's time, at every launch.
pub struct WorkspaceSizer {
    /// Arrival Usage: one entry a device, in the order the process met them.
    devices: Mutex<Vec<SizedDevice>>,
}

struct SizedDevice {
    properties: Arc<DeviceProperties>,
    target: Arc<TargetProperties>,
    /// Keyed Usage: `None` where no last-arrival setting admits the key.
    sized: HashMap<MatmulKey, Option<MatmulWorkspaceBytes>>,
}

impl WorkspaceSizer {
    /// A sizer that has sized nothing.
    pub const fn new() -> Self {
        Self {
            devices: Mutex::new(Vec::new()),
        }
    }

    /// The bytes every last-arrival setting that admits `key` on `hw` fits in, or `None` where none
    /// does.
    pub fn size(&self, hw: &Hardware, key: &MatmulKey) -> Option<MatmulWorkspaceBytes> {
        // No last-arrival setting serves an index table, whose exact slab count would fill the map.
        if key.index.is_some() {
            return None;
        }
        if let Some(sized) = self.sized(hw, key) {
            return sized;
        }
        let bytes = key.to_problem(hw).and_then(|problem| {
            let staged =
                HypercubeLastArrivalMatmulRoutineSettings::max_workspace_bytes(hw, &problem);
            let shuffle =
                HypercubeShuffleLastArrivalMatmulRoutineSettings::max_workspace_bytes(hw, &problem);
            match (staged, shuffle) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            }
        });
        self.keep(hw, key, bytes);
        bytes
    }
}

impl WorkspaceSizer {
    fn sized(&self, hw: &Hardware, key: &MatmulKey) -> Option<Option<MatmulWorkspaceBytes>> {
        let devices = self.devices.lock();
        let device = devices.iter().find(|device| device.is(hw))?;
        device.sized.get(key).copied()
    }

    fn keep(&self, hw: &Hardware, key: &MatmulKey, bytes: Option<MatmulWorkspaceBytes>) {
        let mut devices = self.devices.lock();
        let known = devices.iter().position(|device| device.is(hw));
        let place = known.unwrap_or_else(|| {
            devices.push(SizedDevice::of(hw));
            devices.len() - 1
        });
        devices[place].sized.insert(key.clone(), bytes);
    }
}

impl SizedDevice {
    fn of(hw: &Hardware) -> Self {
        Self {
            properties: hw.properties.clone(),
            target: hw.target.clone(),
            sized: HashMap::new(),
        }
    }

    /// Whether `hw` is this device: a client hands out one shared value of its properties.
    fn is(&self, hw: &Hardware) -> bool {
        Arc::ptr_eq(&self.properties, &hw.properties) && self.target == hw.target
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{MatmulBatching, MatmulIndexKey, OperandKey};
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, N};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn offering_mma() -> Hardware {
        devices::offering_cmma(
            devices::without_matrix_instructions(devices::strix_halo()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 16,
            }],
        )
    }

    fn dense_key() -> MatmulKey {
        let operand = |along| OperandKey::float(Some(along), MatmulBatching::Shared);
        MatmulKey::dense(F16, 256, 256, 512, 1, operand(K), operand(N))
    }

    #[test]
    fn sizes_again_as_it_sized_first_on_each_device() {
        let key = dense_key();
        let served = offering_mma();
        let mut unserved = served.clone();
        devices::features(&mut unserved).types.atomic.clear();
        let sizer = WorkspaceSizer::new();
        let first = sizer.size(&served, &key);
        assert!(first.is_some());
        assert_eq!(sizer.size(&unserved, &key), None);
        assert_eq!(sizer.size(&served, &key), first);
        assert_eq!(sizer.size(&unserved, &key), None);
    }

    #[test]
    fn keeps_nothing_for_an_indexed_key() {
        let key = MatmulKey {
            index: Some(MatmulIndexKey::Slab {
                slab_count: 3,
                grouped: false,
            }),
            ..dense_key()
        };
        let sizer = WorkspaceSizer::new();
        assert_eq!(sizer.size(&offering_mma(), &key), None);
        assert!(sizer.devices.lock().is_empty());
    }
}
