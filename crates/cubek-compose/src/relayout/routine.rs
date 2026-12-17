//! Routine and settings for storage relayout ([`CubeRelayoutRoutine`]).

use core::fmt::{self, Display};

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::{ComptimeOptionArgs, TensorBinding};
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{
    Buffered, CopyEngine, Decline, DestinationLaunch, Grid as TileGrid, MoveFill,
    StoredTileOperand, VectorRequirement, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Geometry, Launcher, Levels, Partitioning, Space};
use cubecl::tune::Work;
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, EstimatedProblem, Grid, Routine};
use cubek_std::storage::RelayoutGeometry;

use crate::blueprint::CompositionBlueprint;
use crate::launch::kernels::cube::cube_composition_kernel;
use crate::launch::operands::KernelOperandsLaunch;

use super::microkernel::{CubeRelayoutMicrokernel, RelayoutOperand};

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
    /// Storage element type of source and destination.
    pub dtype: ElemType,
    /// Logical geometry of the source tensor.
    pub src_geometry: Geometry,
    /// Logical geometry of the destination tensor.
    pub dst_geometry: Geometry,
    /// Starting byte offset of the source buffer view.
    pub src_start_bytes: u64,
    /// Starting byte offset of the destination buffer view.
    pub dst_start_bytes: u64,
    /// Shared tiling/untiling geometry.
    pub geometry: RelayoutGeometry,
}

impl RelayoutProblem {
    /// Total number of elements copied by this relayout.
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
    /// Partitioning with a single cube level covering each storage tile.
    pub partitioning: Partitioning,
    /// Trailing named dimensions in logical order.
    pub named: Vec<Dimension>,
    /// Leading batch dimensions outside `named`.
    pub batch_dimensions: Vec<Dimension>,
    /// Vector width in elements shared by source and destination.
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
        let partitioning = Partitioning::new(space, vec![level]);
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
            reads: vec![GlobalStream { bytes, run_bytes }],
            writes: vec![GlobalStream { bytes, run_bytes }],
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
    /// Launches `dst = src` through [`cube_composition_kernel`] using a prepared `blueprint` and
    /// `grid`.
    pub fn launch(
        client: &Client,
        src: TensorBinding,
        dst: TensorBinding,
        dtype: ElemType,
        blueprint: CubeRelayoutRoutineBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let concrete = blueprint.partitioning.space().clone();
        let dynamic_partitioning = blueprint.partitioning.all_dynamic();
        let launcher = Launcher::new(
            client,
            dynamic_partitioning.clone(),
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
        let composed = CompositionBlueprint::for_cube_relayout(dynamic_partitioning);
        // SAFETY: `s` and `d` are bound through the launcher, which masks overhanging coordinates;
        // the relayout loop strides strictly within each tile's element count `total`.
        unsafe {
            cube_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                client,
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.vector_size,
                KernelOperandsLaunch::one_input(s.arg()),
                ComptimeOptionArgs::None,
                Buffered::arg((d, Write::Replace)),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                launcher.partitioning_arg(),
                composed,
                [dtype, dtype, dtype, dtype],
            );
        }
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
    use cubecl::ir::FloatKind;
    use cubek_std::devices;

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
