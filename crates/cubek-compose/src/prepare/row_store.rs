//! Generic row-store launch finalization and vector-width helpers shared by row-wise map and
//! row-reduce launch preparers.

use cubecl::ir::ElemType;
use cubecl::quant::scheme::{BlockExtent, QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Partitioning;
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::row_reduce::B;
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::blueprint::CompositionBlueprint;
use crate::planning::{MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageExtractor, StageSinkCheck};
use crate::prepare::preparer::PreparedStage;

const UNSUPPORTED_OUTPUT_SCHEME: &str = "row output quantization scheme is not served by RowStore";

/// Dispatch geometry passed to [`RowStorePreparer::finalize`].
pub struct RowStoreLaunch {
    /// Execution scope hosting the row kernel.
    pub scope: Scope,
    /// Full partitioning before marking runtime-dynamic dimensions.
    pub partitioning: Partitioning,
    /// Cube resource footprint for the launch grid.
    pub resources: CubeResources,
    /// Vector lane count of the row operand.
    pub lane_count: usize,
    /// Total logical output elements.
    pub element_count: usize,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Whether the leading batch axis `B` is dynamic.
    pub include_batch: bool,
    /// Output row storage layout.
    pub store: RowStore,
}

/// Shared finalizer and width-settlement helper for row-store stages.
pub struct RowStorePreparer;

impl RowStorePreparer {
    /// Marks the runtime-dynamic dimensions on a row-store kernel partitioning.
    pub fn with_dynamic_dims(
        partitioning: &Partitioning,
        include_batch: bool,
        store: RowStore,
    ) -> Partitioning {
        let mut dynamic = Vec::new();
        if include_batch {
            dynamic.push(B);
        }
        dynamic.extend_from_slice(store.dynamic_dimensions());
        StageExtractor::with_dynamic_dims(partitioning, &dynamic)
    }

    /// Builds the launch grid, checks `contract`, populates the estimate, and wraps `node` into a
    /// [`PreparedStage`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `Grid::new` or `contract` validation declines on `hw`.
    pub fn finalize(
        hw: &Hardware,
        stage: &StagePlan,
        contract: Option<&SinkContract>,
        launch: RowStoreLaunch,
        node: MicrokernelNode,
        estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
    ) -> Result<PreparedStage, Decline> {
        let grid = Grid::new(hw, &launch.partitioning, launch.resources)?;
        let output_shape = StageSinkCheck::row_major(
            launch.scope,
            launch.lane_count,
            launch.element_count,
            launch.out_elem_size_bytes,
            true,
        )
        .validate(hw, &grid, contract)?;
        let mut estimate = KernelEstimate::from(&grid);
        estimate_fn(&grid, &mut estimate);
        let kernel_partitioning =
            Self::with_dynamic_dims(&launch.partitioning, launch.include_batch, launch.store);
        let blueprint = CompositionBlueprint::single(launch.scope, kernel_partitioning, node);
        Ok(PreparedStage {
            blueprint,
            grid,
            output_shape,
            workspace_bytes: StageExtractor::new(stage).workspace_bytes(),
            estimate: Some(estimate),
        })
    }

    /// Resolves `scheme` into the [`RowStore`] serving a row of `dim_count` elements.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `scheme` is not supported by [`RowStore`].
    pub fn row_store_of_scheme(
        scheme: &QuantScheme,
        dim_count: usize,
    ) -> Result<RowStore, Decline> {
        if scheme.levels().next().is_none() && scheme.store == QuantStore::Native {
            return Ok(RowStore::Plain);
        }
        if scheme.store == QuantStore::Native
            && matches!(scheme.value, QuantValue::E4M3 | QuantValue::E5M2)
            && scheme.levels().count() == 1
            && matches!(
                scheme.levels().next().map(|l| l.size.extents[0]),
                Some(BlockExtent::WholeAxis)
            )
        {
            return Ok(RowStore::Scaled);
        }
        RowStore::packed(scheme, dim_count).map_err(|_| Decline::Unserved {
            why: UNSUPPORTED_OUTPUT_SCHEME,
        })
    }

    /// Computes the widest vector lane count admitted for a row operand on `hw`.
    pub fn widest_row_lane_count<O: Copy + Eq>(
        hw: &Hardware,
        stage: &StagePlan,
        element: ElemType,
        operand: O,
        requirements: impl IntoIterator<Item = VectorRequirement<O>>,
    ) -> usize {
        let mut vectorization = Vectorization::new();
        for requirement in requirements {
            vectorization.require(requirement);
        }
        StageExtractor::new(stage).apply_binding_alignment(&mut vectorization, operand, element);
        vectorization.width(operand, |_| hw.vector_ceiling(element))
    }

    /// Settles the shared row vector width against `vectorize`, stage bindings, and overhang masks.
    pub fn settle_row_width<O: Copy + Eq>(
        hw: &Hardware,
        stage: &StagePlan,
        element: ElemType,
        store: RowStore,
        partitioning: &Partitioning,
        operands: &[O],
        vectorize: impl FnOnce(&mut Vectorization<O>),
    ) -> usize {
        let primary = operands[0];
        let mut vectorization = Vectorization::new();
        vectorize(&mut vectorization);
        StageExtractor::new(stage).apply_binding_alignment(&mut vectorization, primary, element);
        for &operand in operands {
            if let Some(mask) = store.mask(operand, partitioning) {
                vectorization.require(mask);
            }
        }
        vectorization.width(primary, |_| hw.vector_ceiling(element))
    }

    /// Builds a single-stage direct-global-memory [`CubeStaging`] estimate.
    pub fn single_stage_cube_staging(
        operations: f64,
        reads: Vec<GlobalStream>,
        writes: Vec<GlobalStream>,
    ) -> CubeStaging {
        CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations,
            reads,
            writes,
            stages: 1,
            slot_count: 1,
            pipelining: Pipelining::SINGLE,
            engine: CopyEngine::Units,
            fill: MoveFill::AsStored,
            drain_atomics: 0,
        }
    }
}
