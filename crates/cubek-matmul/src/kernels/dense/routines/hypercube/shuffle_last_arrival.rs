//! Settings, workspace sizing, and listing for hypercube shuffle last-arrival (Stream-K) matmul
//! ([`HypercubeShuffleLastArrivalMatmulRoutineSettings`]).

use crate::kernels::{MatmulRoutineProblem, MatmulWorkspaceBytes};
use core::num::NonZeroUsize;
use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type, UIntKind};
use cubek_compose::settings::{
    HypercubeCompositionSettings, HypercubeTiledContractSettings, ScopeSettings,
};
use cubek_compose::{PreparedLaunch, WorkspacePolicy};
use cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::{
    PlaneFragmentDecoding, PlaneFragmentMatmulMicrokernel, PlaneFragmentRowsAlong,
};
use cubek_std::Hardware;

/// Configuration settings for hypercube shuffle last-arrival (Stream-K) matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeShuffleLastArrivalMatmulRoutineSettings {
    /// Tensor-core fragment cube-shuffle microkernel run over each cube's portion of a box's `K`.
    pub microkernel: CubeShuffleMatmulMicrokernelSettings,
    /// Target cubes launched per hardware worker (capped to the flattened `boxes × k_steps` line).
    pub cubes_per_worker: NonZeroUsize,
}

impl HypercubeShuffleLastArrivalMatmulRoutineSettings {
    /// Default few-rows Stream-K setting: `16 × 16` fragment box (`along_m = 1, along_n = 2`),
    /// two planes per cube along `K`, and two cubes per hardware worker.
    pub const DEFAULT: Self = Self {
        microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
            1,
            2,
            8,
            2,
            PlaneFragmentRowsAlong::M,
        ),
        cubes_per_worker: NonZeroUsize::new(2).unwrap(),
    };

    /// Whether cross-cube last-arrival synchronization is supported on `hw`: device-scope memory
    /// visibility, a positive reported worker count, and `u32` add/load-store atomics.
    pub fn runs_on(hw: &Hardware) -> bool {
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        hw.properties.features.device_memory_scope
            && hw.workers().is_some_and(|workers| workers > 0)
            && hw
                .properties
                .atomic_type_usage(u32_atomic)
                .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Hypercube(HypercubeCompositionSettings {
            contract: Some(HypercubeTiledContractSettings::Shuffle {
                microkernel: self.microkernel,
                cubes_per_worker_count: self.cubes_per_worker,
            }),
            ..HypercubeCompositionSettings::DEFAULT
        })
    }

    /// Float list is empty (hypercube shuffle last-arrival targets packed weights only).
    pub fn list(_hw: &Hardware) -> Vec<Self> {
        Vec::new()
    }

    /// Packed few-rows Stream-K settings worth racing on `hw`.
    pub fn packed_list(hw: &Hardware) -> Vec<Self> {
        if !Self::runs_on(hw)
            || PlaneFragmentMatmulMicrokernel::decoding_on(hw)
                != PlaneFragmentDecoding::EachCodeOnce
        {
            return Vec::new();
        }
        use PlaneFragmentRowsAlong as Rows;
        type Spec = (usize, usize, usize, usize, Rows, &'static [usize]);
        let specs: &[Spec] = &[
            (1, 1, 8, 2, Rows::M, &[2, 3]),
            (1, 1, 8, 4, Rows::M, &[2, 3]),
            (1, 1, 8, 5, Rows::M, &[2, 3]),
            (1, 1, 8, 8, Rows::M, &[2, 3]),
            (1, 2, 8, 2, Rows::M, &[1, 2, 3]),
            (1, 2, 8, 4, Rows::M, &[1, 2, 3]),
            (1, 2, 8, 5, Rows::M, &[1, 2, 3]),
            (1, 2, 8, 8, Rows::M, &[1, 2]),
            (1, 2, 4, 4, Rows::M, &[1, 2]),
            (1, 2, 4, 8, Rows::M, &[1, 2]),
            (1, 4, 8, 2, Rows::M, &[1, 2, 3]),
            (1, 4, 8, 4, Rows::M, &[1, 2]),
            (1, 4, 8, 5, Rows::M, &[1, 2]),
            (1, 4, 8, 8, Rows::M, &[1, 2]),
            (1, 4, 4, 4, Rows::M, &[1, 2]),
            (1, 4, 4, 8, Rows::M, &[1, 2]),
            (2, 1, 8, 4, Rows::M, &[2, 3]),
            (2, 1, 8, 5, Rows::M, &[2, 3]),
            (2, 1, 8, 8, Rows::M, &[2, 3]),
            (2, 2, 8, 2, Rows::M, &[1, 2, 3]),
            (2, 2, 8, 4, Rows::M, &[1, 2, 3]),
            (2, 2, 8, 5, Rows::M, &[1, 2, 3]),
            (2, 2, 8, 8, Rows::M, &[1, 2]),
            (2, 2, 4, 4, Rows::M, &[1, 2]),
            (2, 2, 4, 8, Rows::M, &[1, 2]),
            (2, 4, 8, 2, Rows::M, &[1, 2, 3]),
            (2, 4, 8, 4, Rows::M, &[1, 2, 3]),
            (2, 4, 8, 5, Rows::M, &[1, 2, 3]),
            (2, 4, 8, 8, Rows::M, &[1, 2, 3]),
            (2, 4, 4, 4, Rows::M, &[1, 2]),
            (2, 4, 4, 8, Rows::M, &[1, 2]),
            (1, 1, 8, 2, Rows::N, &[1, 2]),
            (2, 1, 8, 2, Rows::N, &[1, 2]),
            (4, 1, 8, 2, Rows::N, &[2]),
            (4, 1, 8, 4, Rows::N, &[1, 2, 3]),
            (4, 2, 8, 2, Rows::N, &[1, 2, 3]),
            (4, 2, 8, 4, Rows::N, &[1, 2]),
        ];
        let mut settings = Vec::new();
        for &(along_m, along_n, depth, planes, rows_along, cpws) in specs {
            let microkernel = CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                along_m, along_n, depth, planes, rows_along,
            );
            for &cpw in cpws {
                settings.push(Self {
                    microkernel,
                    cubes_per_worker: NonZeroUsize::new(cpw).expect("cubes per worker is non-zero"),
                });
            }
        }
        settings
    }

    /// Required scratch workspace bytes for `settings` on `hw` for `problem`, or `None` if
    /// `settings` declines `problem` even with an unbounded workspace.
    pub fn workspace_bytes(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self,
    ) -> Option<MatmulWorkspaceBytes> {
        let prepared = PreparedLaunch::prepare_composable_with_workspace(
            hw,
            problem,
            &settings.scope_settings(),
            WorkspacePolicy::Unbounded,
        )
        .ok()?;
        let layout = prepared.workspace_layout()?;
        Some(MatmulWorkspaceBytes {
            partials_bytes: layout.partials_bytes as u64,
            arrivals_bytes: layout.arrivals_bytes as u64,
        })
    }

    /// Upper bound on workspace bytes across every setting listed by [`packed_list`](Self::packed_list)
    /// that admits `problem` on `hw`, or `None` if no setting admits `problem`.
    pub fn max_workspace_bytes(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Option<MatmulWorkspaceBytes> {
        problem.inputs.rhs.packing()?;
        let mut max: Option<MatmulWorkspaceBytes> = None;
        for setting in &Self::packed_list(hw) {
            if let Some(bytes) = Self::workspace_bytes(hw, problem, setting) {
                max = Some(match max {
                    None => bytes,
                    Some(prev) => prev.max(bytes),
                });
            }
        }
        max
    }
}

impl core::fmt::Display for HypercubeShuffleLastArrivalMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "hypercube-shuffle-last-arrival-matmul {} cubes_per_worker={}",
            self.microkernel, self.cubes_per_worker
        )
    }
}
