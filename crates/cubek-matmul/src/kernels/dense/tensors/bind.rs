//! Tile-DSL operand and output binding for [`MatmulTensors`].

use super::super::counters::ZeroedCounters;
use super::base::{MatmulLastArrivalBinding, MatmulTensors};
use crate::kernels::tensor::{PlainTensor, PlainTensorMatmulExt, StoredRead, StoredTensor};
use crate::kernels::{
    MatmulBinding, MatmulBlueprint, MatmulLanding, MatmulOutput, MatmulRegionBinding,
    MatmulRegionOutput, TablePlacement,
};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::{BufferArg, TensorBinding};
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{Arg, Bound, Decline, Labelled, Unbound};
use cubecl::tile::{Dimension, Geometry, Indexing, Launcher, TileSpec, TileTensorLaunch};
use cubecl::zspace::Tiling;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_microkernel::matmul::{MatmulBlocks, MatmulMicrokernel, MatmulOperand};
use cubek_std::layout::stored::BlockScales;
use cubek_std::matmul_dimensions::{K, M, N, S};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable, Grid};

impl MatmulTensors {
    /// The three operands bound as `blueprint` states them, on `grid`: under its partitioning, at
    /// its widths, the output its buffer.
    pub fn bind<Mk: MatmulMicrokernel, SM>(
        &self,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<MatmulBinding<Bound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        match (&self.lhs, &self.rhs) {
            (lhs, rhs) if lhs.read() == StoredRead::Float && rhs.read() == StoredRead::Float => {
                let (lhs, rhs) = (lhs.values(), rhs.values());
                self.bind_float(lhs, rhs, blueprint, grid)
            }
            _ => self.bind_packed(blueprint, grid),
        }
    }

    fn bind_float<Mk: MatmulMicrokernel, SM>(
        &self,
        lhs: &PlainTensor,
        rhs: &PlainTensor,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<MatmulBinding<Bound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        let (launcher, [lhs, rhs]) = self.bind_operands(lhs, rhs, blueprint, grid)?;
        let batches = self.batches_of(MatmulOperand::Out, self.batch_dimensions());
        let out = launcher
            .arg(self.out.bound.binding().clone(), self.out.bound.elem())
            .dimensions(&[M, N])
            .batches(&batches)
            .vectorize(blueprint.widths.out)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        let masks = blueprint
            .microkernel
            .masks_output(self.problem().layouts.out);
        let out = match masks && !out.spec().is_checked() {
            true => Self::masked_rows(out).or_broken(ADMITTED_PLAN_RUNS)?,
            false => out,
        };
        let out = self.output_through_table(out)?;
        if !masks {
            blueprint
                .partitioning
                .check_masked_where_overhanging(out.spec())?;
        }
        Ok(MatmulBinding {
            launcher,
            lhs,
            rhs,
            out,
        })
    }

    fn masked_rows(out: Bound) -> Result<Bound, Decline> {
        let masked: Vec<_> = (out.spec().dimensions().iter())
            .map(|&dimension| (dimension == M).then_some(Boundary::Zero))
            .collect();
        out.with_boundaries(&masked)
    }

    fn bind_packed<Mk: MatmulMicrokernel, SM>(
        &self,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<MatmulBinding<Bound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        let launcher = self.packed_launcher(blueprint, grid)?;
        let blocks = self.blocks_of(MatmulOperand::Out, &self.out.bound, self.blocks());
        let batches = self.batches_of(MatmulOperand::Out, self.table_batches());
        let (out, out_dimensions) = self.out.bound.restated(&blocks, M, N, &batches);
        let out = launcher
            .arg(out.binding().clone(), out.elem())
            .dimensions(&out_dimensions)
            .batches(&batches)
            .vectorize(blueprint.widths.out)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        let out = self.output_through_table(out)?;
        self.bind_packed_inputs(launcher, blueprint, out)
    }
}

impl MatmulTensors<Geometry> {
    /// The three operands bound as `blueprint` states them, on `grid`, the output derived over the
    /// sink's layout rather than a buffer.
    pub fn bind<Mk: MatmulMicrokernel, SM>(
        &self,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<MatmulBinding<Unbound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        match (&self.lhs, &self.rhs) {
            (lhs, rhs) if lhs.read() == StoredRead::Float && rhs.read() == StoredRead::Float => {
                let (lhs, rhs) = (lhs.values(), rhs.values());
                self.bind_float(lhs, rhs, blueprint, grid)
            }
            _ => self.bind_packed(blueprint, grid),
        }
    }

    fn bind_float<Mk: MatmulMicrokernel, SM>(
        &self,
        lhs: &PlainTensor,
        rhs: &PlainTensor,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<MatmulBinding<Unbound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        let (launcher, [lhs, rhs]) = self.bind_operands(lhs, rhs, blueprint, grid)?;
        let out = launcher
            .unbound(&self.out)
            .dimensions(&[M, N])
            .batches(&self.batch_dimensions())
            .vectorize(blueprint.widths.out)
            .build_spec()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        blueprint
            .partitioning
            .check_masked_where_overhanging(&out.spec)?;
        Ok(MatmulBinding {
            launcher,
            lhs,
            rhs,
            out,
        })
    }

    fn bind_packed<Mk: MatmulMicrokernel, SM>(
        &self,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<MatmulBinding<Unbound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        let launcher = self.packed_launcher(blueprint, grid)?;
        let dims = self
            .blocks()
            .restated_dims(M, N, self.rhs.extent([K, N], N));
        let geometry: Vec<_> = dims
            .iter()
            .map(|&(_, extent, stride)| (extent, stride))
            .collect();
        let dimensions: Vec<_> = dims.iter().map(|&(dimension, _, _)| dimension).collect();
        let out = launcher
            .unbound(&Geometry::new(&geometry))
            .dimensions(&dimensions)
            .vectorize(blueprint.widths.out)
            .build_spec()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        self.bind_packed_inputs(launcher, blueprint, out)
    }
}

impl MatmulTensors<MatmulRegionOutput> {
    /// What the destination of a launch `blueprint` states is built from, on `grid`, and the
    /// launcher its inputs bind under.
    pub(crate) fn bind_region<Mk: MatmulMicrokernel, SM>(
        &self,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<(Launcher, MatmulRegionBinding), Decline> {
        let launcher = self.packed_launcher(blueprint, grid)?;
        let blocks = self.blocks();
        let roles = self.out.roles.count();
        let columns = blocks.n;
        let (half, half_dimensions) = self.out.half.restated(&blocks, M, N, &[]);
        let half = launcher
            .arg(half.binding().clone(), half.elem())
            .dimensions(&half_dimensions)
            .vectorize(blueprint.widths.out)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?
            .arg();
        let mut product_dims = blocks.restated_dims(M, N, roles * columns);
        let column_dimensions = blocks.dimensions(N).map(|(dimension, _)| dimension);
        let first_column = product_dims
            .iter()
            .position(|&(dimension, _, _)| column_dimensions.contains(&dimension))
            .expect("restated dims should keep the columns' inside");
        product_dims.insert(first_column, (S, roles, columns));
        let geometry: Vec<_> = product_dims
            .iter()
            .map(|&(_, extent, stride)| (extent, stride))
            .collect();
        let product_dimensions: Vec<_> = product_dims
            .iter()
            .map(|&(dimension, _, _)| dimension)
            .collect();
        let product = launcher
            .unbound(&Geometry::new(&geometry))
            .dimensions(&product_dimensions)
            .vectorize(blueprint.widths.out)
            .build_spec()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok((launcher, MatmulRegionBinding { product, half }))
    }
}

impl<Out: MatmulLanding> MatmulTensors<Out> {
    /// Binds last-arrival partial slots and arrival counters, using the caller-owned
    /// [`MatmulWorkspace`](crate::kernels::MatmulWorkspace) when attached.
    pub(crate) fn bind_last_arrival<Mk: MatmulMicrokernel, SM>(
        &self,
        blueprint: &MatmulBlueprint<Mk, SM>,
        launcher: &Launcher,
    ) -> Result<MatmulLastArrivalBinding, Decline>
    where
        Out: MatmulOutput,
    {
        let partitioning = blueprint.partitioning.as_tile();
        let output: Vec<Dimension> = match self.read(|view| view.blocks()) {
            None => vec![M, N],
            Some(blocks) => blocks
                .restated_dims(M, N, 1)
                .into_iter()
                .map(|(dimension, _, _)| dimension)
                .collect(),
        };
        let dimensions: Vec<Dimension> = blueprint
            .partitioning
            .batch_dimensions()
            .iter()
            .copied()
            .chain(output)
            .collect();
        let sum = self.problem().sum();
        let slots_shape = partitioning.arrival_slots(&dimensions);
        let counters = partitioning.arrival_counters();
        let (slots_binding, arrivals) = match &self.workspace {
            Some(workspace) => {
                let strides = row_major_contiguous_strides(&slots_shape);
                let slots_binding = TensorBinding {
                    handle: workspace.partials.clone().binding(),
                    strides,
                    shape: slots_shape,
                    tiling: Tiling::UNTILED,
                };
                // Safety: `HypercubeLastArrivalMatmulRoutine::prepare` validates that
                // `workspace.arrivals` holds at least `counters * size_of::<u32>()` bytes.
                let arrivals = unsafe {
                    BufferArg::from_raw_parts_binding(
                        workspace.arrivals.clone().binding(),
                        counters,
                    )
                };
                (slots_binding, arrivals)
            }
            None => {
                let (_, slots) = PlainTensor::empty(&self.client, slots_shape, sum);
                let arrivals = ZeroedCounters::new(counters, &self.client).into_arg();
                (slots.into_binding(), arrivals)
            }
        };
        Ok(MatmulLastArrivalBinding {
            slots: launcher
                .arg(slots_binding, sum)
                .dimensions(&dimensions)
                .vectorize(blueprint.widths.out)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)?,
            arrivals,
        })
    }

    pub(super) fn packed_launcher<Mk, SM>(
        &self,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<Launcher, Decline> {
        grid.launcher(self.client(), || {
            (
                blueprint
                    .partitioning
                    .kernel_compiling(&self.blocks().scaled_dimensions()),
                blueprint.partitioning.as_tile().space().clone(),
            )
        })
    }

    pub(super) fn planned_reads(&self, planned: Option<MatmulBlocks>) -> [StoredRead; 2] {
        [
            (&self.lhs, MatmulOperand::Lhs),
            (&self.rhs, MatmulOperand::Rhs),
        ]
        .map(|(operand, input)| {
            match (
                operand.read(),
                planned.and_then(|space| space.packings.get(input)),
            ) {
                (StoredRead::Blocks(_), Some(packing)) => StoredRead::Blocks(packing.operand),
                (read, _) => read,
            }
        })
    }

    fn bind_packed_inputs<Mk: MatmulMicrokernel, SM, O>(
        &self,
        launcher: Launcher,
        blueprint: &MatmulBlueprint<Mk, SM>,
        out: O,
    ) -> Result<MatmulBinding<O, TileTensorLaunch, TileTensorLaunch>, Decline> {
        let blocks = self.blocks();
        let outer_scale = blueprint
            .microkernel
            .outer_scale()
            .read_in(self.decoded_element());
        let values = |operand: MatmulOperand,
                      tensor: &PlainTensor,
                      [rows, columns]: [Dimension; 2],
                      width: usize| {
            let batches = self.batches_of(operand, self.table_batches());
            let (tensor, dimensions) =
                self.restated_input(operand, tensor, blocks, [rows, columns], &batches);
            launcher
                .arg(tensor.binding().clone(), tensor.elem())
                .dimensions(&dimensions)
                .batches(&batches)
                .vectorize(width)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)
                .map(Bound::arg)
        };
        let bind = |which: MatmulOperand,
                    operand: &StoredTensor,
                    read: StoredRead,
                    dimensions: [Dimension; 2],
                    width: usize| match read {
            StoredRead::Float => values(which, operand.values(), dimensions, width),
            StoredRead::ScalesAlong(_) => operand.bind_scales_along(
                &launcher,
                &blocks,
                values(which, operand.values(), dimensions, width)?,
            ),
            StoredRead::Blocks(planned) => operand.bind(
                &launcher,
                planned,
                width,
                match blueprint.microkernel.fills_by_tma() {
                    true => BlockScales::Fields,
                    false => blueprint.microkernel.block_scales(),
                },
                outer_scale,
            ),
        };
        let [lhs_read, rhs_read] = self.planned_reads(blueprint.microkernel.planned_space());
        let lhs = bind(
            MatmulOperand::Lhs,
            &self.lhs,
            lhs_read,
            [M, K],
            blueprint.widths.lhs,
        )?;
        let rhs = bind(
            MatmulOperand::Rhs,
            &self.rhs,
            rhs_read,
            [K, N],
            blueprint.widths.rhs,
        )?;
        let lhs = self.read_through_table(MatmulOperand::Lhs, lhs)?;
        let rhs = self.read_through_table(MatmulOperand::Rhs, rhs)?;
        Ok(MatmulBinding {
            launcher,
            lhs,
            rhs,
            out,
        })
    }

    fn bind_operands<Mk: MatmulMicrokernel, SM>(
        &self,
        lhs: &PlainTensor,
        rhs: &PlainTensor,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<(Launcher, [TileTensorLaunch; 2]), Decline> {
        let partitioning = blueprint.partitioning.as_tile();
        let launcher = grid.launcher(self.client(), || {
            (
                blueprint.partitioning.kernel(),
                partitioning.space().clone(),
            )
        })?;
        let (batch_dimensions, widths) = (self.batch_dimensions(), blueprint.widths);
        let lhs_batches = self.batches_of(MatmulOperand::Lhs, batch_dimensions.clone());
        let decoded = blueprint.microkernel.decoded_stage();
        let source = |tensor: &PlainTensor, dimensions: &'static [Dimension]| {
            Self::float_arg(&launcher, tensor, dimensions, decoded)
        };
        let orders = blueprint.microkernel.orders();
        let stack_dimensions = self
            .table
            .as_ref()
            .and_then(|table| table.index().dimension())
            .map(|(stacked, _)| [stacked, K, N]);
        let rhs_source = match &stack_dimensions {
            Some(dimensions) => Self::float_arg(&launcher, rhs, dimensions, decoded),
            None => source(rhs, &[K, N]).batches(&batch_dimensions),
        };
        let lhs = match self.placement(MatmulOperand::Lhs) {
            Some(TablePlacement::RowPages { rows }) => {
                Self::pool_of_rows_arg(&launcher, lhs, rows, blueprint)?
            }
            _ => orders
                .lhs
                .applied(source(lhs, &[M, K]).batches(&lhs_batches))
                .vectorize(widths.lhs)
                .build()?
                .arg(),
        };
        let rhs = orders
            .rhs
            .applied(rhs_source)
            .vectorize(widths.rhs)
            .build()?;
        let lhs = self.read_through_table(MatmulOperand::Lhs, lhs)?;
        let rhs = self.read_through_table(MatmulOperand::Rhs, rhs.arg())?;
        Ok((launcher, [lhs, rhs]))
    }

    fn pool_of_rows_arg<Mk: MatmulMicrokernel, SM>(
        launcher: &Launcher,
        lhs: &PlainTensor,
        rows: Dimension,
        blueprint: &MatmulBlueprint<Mk, SM>,
    ) -> Result<TileTensorLaunch, Decline> {
        let dimensions = [TablePlacement::page_group(), rows, K];
        let decoded = blueprint.microkernel.decoded_stage();
        Ok(
            Self::float_arg(launcher, &lhs.pool_of_rows(), &dimensions, decoded)
                .vectorize(blueprint.widths.lhs)
                .build()?
                .arg(),
        )
    }

    fn float_arg<'a>(
        launcher: &'a Launcher,
        tensor: &PlainTensor,
        dimensions: &'a [Dimension],
        decoded: Option<ElemType>,
    ) -> Arg<'a, Labelled> {
        match (tensor.elem(), decoded) {
            (ElemType::Float(kind), Some(decoded)) if decoded != tensor.elem() => launcher
                .arg(tensor.binding().clone(), ElemType::UInt(UIntKind::U32))
                .dimensions(dimensions)
                .packed(kind),
            _ => launcher
                .arg(tensor.binding().clone(), tensor.elem())
                .dimensions(dimensions),
        }
    }

    fn read_through_table(
        &self,
        operand: MatmulOperand,
        bound: TileTensorLaunch,
    ) -> Result<TileTensorLaunch, Decline> {
        match self.table_placing(operand) {
            Some((table, indexing)) => bound
                .indexed_covering(table, indexing)
                .or_broken(ADMITTED_PLAN_RUNS),
            None => Ok(bound),
        }
    }

    fn output_through_table(&self, out: Bound) -> Result<Bound, Decline> {
        match self.table_placing(MatmulOperand::Out) {
            Some((table, indexing)) => out.indexed(table, indexing).or_broken(ADMITTED_PLAN_RUNS),
            None => Ok(out),
        }
    }

    fn table_placing(&self, operand: MatmulOperand) -> Option<(TileTensorLaunch, Indexing)> {
        let table = self.table.as_ref()?;
        let placement = self.placement(operand)?;
        let tensor = table.buffer(placement.buffer());
        let launch = TileTensorLaunch::new(
            tensor.binding().clone().into_tensor_arg(),
            tensor.elem(),
            1,
            TileSpec::direct(&placement.keys(self.table_batches())),
        );
        Some((launch, placement.indexing()))
    }

    fn placement(&self, operand: MatmulOperand) -> Option<TablePlacement> {
        *self.problem().placements().get_ref(operand)
    }

    fn batches_of(&self, operand: MatmulOperand, batches: Vec<Dimension>) -> Vec<Dimension> {
        match self.placement(operand) {
            Some(TablePlacement::RowRuns { .. } | TablePlacement::RowPages { .. }) => Vec::new(),
            Some(TablePlacement::SlabPerEntry | TablePlacement::RunsOfK) | None => batches,
        }
    }

    fn restated_input(
        &self,
        operand: MatmulOperand,
        tensor: &PlainTensor,
        blocks: MatmulBlocks,
        [rows, columns]: [Dimension; 2],
        batches: &[Dimension],
    ) -> (PlainTensor, Vec<Dimension>) {
        match self.placement(operand) {
            Some(TablePlacement::RowPages { .. }) => {
                tensor.restated_pool(&blocks, [rows, columns], TablePlacement::page_group())
            }
            _ => tensor.restated(
                &self.blocks_of(operand, tensor, blocks),
                rows,
                columns,
                batches,
            ),
        }
    }

    fn blocks_of(
        &self,
        operand: MatmulOperand,
        tensor: &PlainTensor,
        blocks: MatmulBlocks,
    ) -> MatmulBlocks {
        match self.placement(operand) {
            Some(TablePlacement::RowRuns { .. }) => MatmulBlocks {
                m: tensor.shape()[0],
                ..blocks
            },
            _ => blocks,
        }
    }
}
