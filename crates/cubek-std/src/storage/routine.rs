//! Routine and settings for storage relayout ([`CubeRelayoutRoutine`]).

use core::fmt::{self, Display};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::{
    CopyEngine, Decline, Grid as TileGrid, MoveFill, VectorRequirement, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Geometry, Launcher, Level, Levels, Partitioning, Space};
use cubecl::tune::Work;

use crate::Hardware;
use crate::microkernel::{
    ArithmeticInstruction, CubePlanes, CubeStaging, GlobalStream, KernelEstimate, Microkernel,
    UnitWork,
};
use crate::routine::{CubeResources, EstimatedProblem, Grid, Routine};

use super::kernel::cube_relayout_kernel;
use super::layout::RelayoutGeometry;

/// Operand identity for [`CubeRelayoutRoutine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelayoutOperand {
    Src,
    Dst,
}

/// Unit settings for [`CubeRelayoutMicrokernel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CubeRelayoutMicrokernelSettings;

impl Display for CubeRelayoutMicrokernelSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("default")
    }
}

/// Marker microkernel for [`CubeRelayoutRoutine`]: one cube copies one storage tile across its
/// units.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CubeRelayoutMicrokernel;

impl Microkernel for CubeRelayoutMicrokernel {
    type WorkItem = ();
    type Settings = CubeRelayoutMicrokernelSettings;
    type Operand = RelayoutOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "cube relayout microkernel has no candidate on this device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![CubeRelayoutMicrokernelSettings]
    }

    fn candidates(
        _hw: &Hardware,
        _item: &(),
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self)
    }

    fn vectorize(&self, _space: &(), vectorization: &mut Vectorization<RelayoutOperand>) {
        vectorization.require(VectorRequirement::Together {
            operand: RelayoutOperand::Src,
            with: RelayoutOperand::Dst,
        });
    }

    fn estimate(
        &self,
        _work_item: &(),
        _space: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: 4,
        });
    }
}

/// Tunable settings for [`CubeRelayoutRoutine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRelayoutRoutineSettings {
    /// Planes per cube copying one storage tile.
    pub plane_count: usize,
}

impl CubeRelayoutRoutineSettings {
    /// Default relayout settings: one plane per cube.
    pub const DEFAULT: Self = Self { plane_count: 1 };
}

impl Display for CubeRelayoutRoutineSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "planes={}", self.plane_count)
    }
}

/// Host problem description for one storage relayout launch.
#[derive(Debug, Clone)]
pub struct RelayoutProblem {
    pub dtype: ElemType,
    pub src_geometry: Geometry,
    pub dst_geometry: Geometry,
    pub src_start_bytes: u64,
    pub dst_start_bytes: u64,
    pub geometry: RelayoutGeometry,
}

impl RelayoutProblem {
    pub fn total_element_count(&self) -> usize {
        let batch_product: usize = self.geometry.batches.iter().product();
        let extent_product: usize = self.geometry.extents.iter().map(|&(_, e)| e).product();
        batch_product.saturating_mul(extent_product)
    }
}

impl EstimatedProblem for RelayoutProblem {
    fn demand(&self) -> Work {
        let bytes = self.total_element_count().saturating_mul(self.dtype.size());
        Work {
            compute_ops: 0,
            bytes: bytes.saturating_mul(2),
        }
    }
}

/// Compiled launch decisions for [`CubeRelayoutRoutine`].
#[derive(Debug, Clone, PartialEq)]
pub struct CubeRelayoutRoutineBlueprint {
    pub partitioning: Partitioning,
    pub level: Level,
    /// Trailing named dimensions in logical order, iterated and indexed at launch to bind `src`
    /// and `dst` and compute tile element counts in `estimate`.
    pub named: Vec<Dimension>,
    /// Leading batch dimensions outside `named`, passed to `Arg::batches` at launch.
    pub batch_dimensions: Vec<Dimension>,
    pub vector_size: usize,
}

const TILE_PAST_32_BITS: Decline = Decline::Unserved {
    why: "relayout tile element count exceeds u32::MAX",
};

/// Copies a storage-tiled tensor to or from row-major layout, one cube per outermost tile.
#[derive(Debug, Clone, Copy, Default)]
pub struct CubeRelayoutRoutine;

impl Routine for CubeRelayoutRoutine {
    type Problem = RelayoutProblem;
    type Microkernel = CubeRelayoutMicrokernel;
    type Settings = CubeRelayoutRoutineSettings;
    type Blueprint = CubeRelayoutRoutineBlueprint;
    type Partitioning = ();

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![CubeRelayoutRoutineSettings::DEFAULT]
    }

    fn vectorize(
        microkernel: &Self::Microkernel,
        partitioning: &(),
        vectorization: &mut Vectorization<RelayoutOperand>,
    ) {
        microkernel.vectorize(partitioning, vectorization);
    }

    fn prepare(
        hw: &Hardware,
        problem: &Self::Problem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let RelayoutGeometry {
            batches,
            extents,
            tiles,
        } = &problem.geometry;
        let named: Vec<Dimension> = extents.iter().map(|&(dimension, _)| dimension).collect();
        let batch_dimensions: Vec<Dimension> = (0..=u8::MAX)
            .map(Dimension)
            .filter(|dimension| !named.contains(dimension))
            .take(batches.len())
            .collect();
        let batch: Vec<(Dimension, usize)> = batch_dimensions
            .iter()
            .copied()
            .zip(batches.iter().copied())
            .filter(|&(_, b)| b > 1)
            .collect();
        let space = Space::new(&batch.iter().chain(extents).copied().collect::<Vec<_>>());
        let held_whole = named.len().saturating_sub(3);
        let leaf: Vec<(Dimension, usize)> = extents
            .iter()
            .zip(tiles)
            .enumerate()
            .map(
                |(at, (&(dimension, extent), &(_, tile)))| match at < held_whole {
                    true => (dimension, extent),
                    false => (dimension, tile),
                },
            )
            .collect();
        let tile_elements = leaf
            .iter()
            .try_fold(1u64, |acc, &(_, e)| acc.checked_mul(e as u64))
            .ok_or(TILE_PAST_32_BITS)?;
        if u32::try_from(tile_elements).is_err() {
            return Err(TILE_PAST_32_BITS);
        }
        let level = Levels::leaf(&leaf)
            .cubes(&named[held_whole..])
            .batches(&batch.iter().map(|&(a, _)| a).collect::<Vec<_>>())
            .build()
            .remove(0);
        let partitioning = Partitioning::new(space, vec![level.clone()]);
        let limits = &hw.properties.hardware;
        let plane_width = hw
            .dispatch_plane_size()
            .min(limits.max_units_per_cube)
            .min(limits.max_cube_dim.0)
            .max(1);
        let cube_units = plane_width
            .saturating_mul(settings.plane_count.max(1) as u32)
            .min(limits.max_units_per_cube)
            .min(limits.max_cube_dim.0)
            .max(1);
        let grid = Grid::new(
            hw,
            &partitioning,
            CubeResources {
                plane_width: cube_units,
                shared_memory: 0,
            },
        )?;
        let vector_size = settle_vector_size(hw, problem, &partitioning, &named)?;
        Ok((
            CubeRelayoutRoutineBlueprint {
                partitioning,
                level,
                named,
                batch_dimensions,
                vector_size,
            },
            grid,
        ))
    }

    fn estimate(
        problem: &Self::Problem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        CubeRelayoutMicrokernel.estimate(&(), &(), grid.planes(), estimate);
        let cube_box = blueprint.partitioning.box_of(ComputeScope::Cube);
        let tile_elems: usize = blueprint
            .named
            .iter()
            .map(|&dim| cube_box.extent(dim))
            .product();
        let bytes = (tile_elems * problem.dtype.size()) as u64;
        let run_bytes = blueprint.vector_size.max(1) * problem.dtype.size();
        estimate.staging = Some(CubeStaging {
            operations: 0.0,
            reads: vec![GlobalStream::new(bytes, run_bytes)],
            writes: vec![GlobalStream::new(bytes, run_bytes)],
            stages: 1,
            slot_count: 1,
            drain_atomics: 0,
            shared_reads: 0,
            shared_writes: 0,
            pipelining: Pipelining::SINGLE,
            engine: CopyEngine::Units,
            fill: MoveFill::AsStored,
        });
    }
}

impl CubeRelayoutRoutine {
    /// Launches `dst = src` using a prepared `blueprint` and `grid`.
    pub fn launch(
        client: &Client,
        src: TensorBinding,
        dst: TensorBinding,
        dtype: ElemType,
        blueprint: CubeRelayoutRoutineBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let concrete = blueprint.partitioning.space().clone();
        let launcher = Launcher::new(
            client,
            blueprint.partitioning.all_dynamic(),
            &concrete,
            TileGrid::Stated {
                cube_count: grid.launch.cube_count.clone(),
                cube_dim: grid.launch.cube_dim,
            },
        )?;
        let s = launcher
            .arg(src, dtype)
            .dimensions(&blueprint.named)
            .batches(&blueprint.batch_dimensions)
            .vectorize(blueprint.vector_size)
            .build()?;
        let d = launcher
            .arg(dst, dtype)
            .dimensions(&blueprint.named)
            .batches(&blueprint.batch_dimensions)
            .vectorize(blueprint.vector_size)
            .build()?;
        cube_relayout_kernel::launch(
            client,
            grid.launch.cube_count,
            grid.launch.cube_dim,
            blueprint.vector_size,
            s.arg(),
            d.arg(),
            launcher.partitioning_arg(),
            blueprint.level,
            dtype,
        );
        Ok(())
    }
}

fn settle_vector_size(
    hw: &Hardware,
    problem: &RelayoutProblem,
    partitioning: &Partitioning,
    named: &[Dimension],
) -> Result<usize, Decline> {
    let innermost = *named.last().expect("named dimensions checked non-empty");
    let src_labels = problem.src_geometry.labels(named)?;
    let dst_labels = problem.dst_geometry.labels(named)?;
    if src_labels.last() != Some(&innermost) || dst_labels.last() != Some(&innermost) {
        return Ok(1);
    }
    let elem_size = problem.dtype.size();
    let ceiling = hw.load_values(problem.dtype);
    let mut vectorization = Vectorization::new();
    CubeRelayoutRoutine::vectorize(&CubeRelayoutMicrokernel, &(), &mut vectorization);
    vectorization.require(VectorRequirement::Aligned {
        operand: RelayoutOperand::Src,
        alignment: ElemAlignment::new(problem.src_geometry.shape(), problem.src_geometry.strides()),
    });
    vectorization.require(VectorRequirement::Aligned {
        operand: RelayoutOperand::Src,
        alignment: ElemAlignment::at_start(problem.src_start_bytes, elem_size),
    });
    vectorization.require(VectorRequirement::Aligned {
        operand: RelayoutOperand::Dst,
        alignment: ElemAlignment::new(problem.dst_geometry.shape(), problem.dst_geometry.strides()),
    });
    vectorization.require(VectorRequirement::Aligned {
        operand: RelayoutOperand::Dst,
        alignment: ElemAlignment::at_start(problem.dst_start_bytes, elem_size),
    });
    let leaf_innermost = partitioning.box_of(ComputeScope::Cube).extent(innermost);
    let mut width = vectorization
        .width(RelayoutOperand::Src, |_| ceiling)
        .max(1);
    while width > 1 {
        if leaf_innermost.is_multiple_of(width)
            && problem
                .src_geometry
                .serves(&[(innermost, width)], &src_labels)
                .is_ok()
            && problem
                .dst_geometry
                .serves(&[(innermost, width)], &dst_labels)
                .is_ok()
        {
            break;
        }
        width /= 2;
    }
    Ok(width)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices;
    use cubecl::ir::FloatKind;

    #[test]
    fn prepares_lacking_every_feature() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let m = Dimension(0);
        let n = Dimension(1);
        let geometry = Geometry::row_major(&[8, 16]);
        let problem = RelayoutProblem {
            dtype: ElemType::Float(FloatKind::F32),
            src_geometry: geometry.clone(),
            dst_geometry: geometry,
            src_start_bytes: 0,
            dst_start_bytes: 0,
            geometry: RelayoutGeometry {
                batches: Vec::new(),
                extents: vec![(m, 8), (n, 16)],
                tiles: vec![(m, 4), (n, 4)],
            },
        };
        let (blueprint, grid) =
            CubeRelayoutRoutine::prepare(&hw, &problem, &CubeRelayoutRoutineSettings::DEFAULT)
                .expect("relayout prepares without GPU features");
        let mut estimate = KernelEstimate::from(&grid);
        CubeRelayoutRoutine::estimate(&problem, &blueprint, &grid, &mut estimate);
        assert!(estimate.staging.is_some());
    }
}
