//! Core [`MatmulTensors`] struct, decline constants, and shared accessors.

use super::admit::MatmulAdmitter;
use super::bind::MatmulBinder;
use super::{problem, tma};
use crate::kernels::dense::workspace::{MatmulReading, MatmulWorkspace};
use crate::kernels::tensor::{PlainTensor, StoredRead, StoredTensor};
use crate::kernels::{
    MatmulBinding, MatmulBlueprint, MatmulIndexTable, MatmulLanding, MatmulOutput,
    MatmulOutputBuffer, MatmulRegionBinding, MatmulRegionOutput, MatmulRoutineProblem,
    MatmulSinkOutput, MatmulView,
};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{Bound, Decline, Unbound};
use cubecl::tile::{Dimension, Launcher, StageStorage, TileTensorLaunch};
use cubecl_environment::sync::{Arc, SyncOnceCell};
use cubek_compose::PreparedLaunch;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulMicrokernel, MatmulOperands, MatmulRowsKind, MatmulStage, MatmulWorkItem,
};
use cubek_std::layout::stored::BlockScales;
use cubek_std::layout::{BindingOrder, ColumnRoles};
use cubek_std::routine::Grid;
use cubek_std::tensor::ArrivalCounters;
use std::borrow::Cow;

/// What a launch writing into its caller's output declines: an output of another shape than the
/// product's, of an element the routines do not write, stored in tiles, overlapping, or, read for
/// every row whole, whose leading dims do not merge into rows.
pub const MATMUL_OUTPUT_UNREAD: Decline = Decline::Unserved {
    why: "the output handed in is not the product's shape, in an element the routines write, laid in non-overlapping rows",
};

/// What a launch beside a packed input declines before preparing anything: a float operand of an
/// element it is not verified at.
pub const MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED: Decline = Decline::Unserved {
    why: "the packed routines are verified at f32, f16 or bf16 float operands",
};

/// What a launch declines of tensors a caller read for another way of holding the rows than its
/// routine's ([`MatmulRoutine::ROWS_KIND`](crate::kernels::MatmulRoutine::ROWS_KIND)).
pub const MATMUL_TENSORS_READ_FOR_OTHER_ROWS: Decline = Decline::Unserved {
    why: "the tensors were read for a launch holding its rows another way than this routine",
};

/// What a product of 8-bit floats under scales declines: another input that is not packed, or a
/// stack read slab by slab.
pub const MATMUL_SCALED_BESIDE_FLOAT: Decline = Decline::Unserved {
    why: "8-bit floats under scales are multiplied with a packed input, as one matrix",
};

/// What a product reading a table declines of 8-bit floats under scales whose rows it does not
/// group.
pub const MATMUL_SCALED_ROWS_UNGROUPED: Decline = Decline::Unserved {
    why: "a product reading a table multiplies 8-bit floats under scales as groups of rows",
};

/// What a product reading a table declines of packed rows beside a float stack.
pub const MATMUL_PACKED_ROWS_BESIDE_FLOAT: Decline = Decline::Unserved {
    why: "a product reading a table multiplies packed rows with a packed stack",
};

/// What a routine streaming the `[k, n]` input packed declines: a float one.
pub const MATMUL_STREAMED_INPUT_FLOAT: Decline = Decline::Unserved {
    why: "the packed placement walks the block-split space of the [k, n] input it streams, and this one is float",
};

/// What a launch declines before preparing anything: operands of two elements, or of one the
/// routines do not take.
pub const MATMUL_ELEMENT_UNVERIFIED: Decline = Decline::Unserved {
    why: "the microkernel matmul takes f64, f32, f16, bf16 and i32 operands of one element",
};

/// A table of entries other than untiled `u32`.
pub const MATMUL_TABLE_NOT_U32: Decline = Decline::Unserved {
    why: "a product reading a table reads untiled u32 entries",
};

/// A stack a table does not fit.
pub const MATMUL_STACK_NOT_THE_TABLES: Decline = Decline::Unserved {
    why: "a product reading a table reads the stack its index names: the table's slabs, their dim \
          stored as one dim of its buffer, or one matrix it reads runs of",
};

/// Row group ends that are not one untiled `u32` end per row group.
pub const MATMUL_GROUP_ENDS_NOT_ONE_PER_GROUP: Decline = Decline::Unserved {
    why: "grouped rows read one `u32` end per row group, in a table shaped as the entries",
};

/// Inputs of a product that are no two matrices sharing their contraction.
pub const MATMUL_CONTRACTIONS_DISAGREE: Decline = Decline::Unserved {
    why: "a product's inputs are matrices sharing their contraction",
};

/// Inputs of a product tiling its rows whose batch dims do not broadcast against each other.
pub const MATMUL_BATCHES_DO_NOT_BROADCAST: Decline = Decline::Unserved {
    why: "a product's inputs have batch dims that agree, or where they differ, one of them is one",
};

/// An operand stored in tiles that each step down a column first.
pub const MATMUL_COLUMN_FIRST_TILES: Decline = Decline::Unserved {
    why: "the matmul kernels read storage tiles stored a row at a time; this operand's are \
              stored a column at a time",
};

/// What a launch tiling the rows declines before preparing anything: operands of two ranks.
pub const MATMUL_TILED_ROWS_RANKS_DIFFER: Decline = Decline::Unserved {
    why: "a matmul tiling its rows reads operands of one rank",
};

/// What a launch holding every row whole declines before preparing anything: an rhs contiguous
/// along neither of its dimensions, or one stored in tiles.
pub const MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED: Decline = Decline::Unserved {
    why: "a matmul holding every row whole reads one rhs matrix contiguous along `k` or `n`",
};

/// What a launch handing whole Regions to a destination declines of a weight its tile order does
/// not lay in the roles the launch reads it in, or of one whose roles do not divide its columns.
pub const MATMUL_REGION_ROLES_UNLAID: Decline = Decline::Unserved {
    why: "the weight is not laid in tile order in the roles its Regions are read in",
};

/// What a launch handing whole Regions to a destination declines of an output it writes other
/// than the product's rows by one role's columns, untiled, nonoverlapping and in a verified
/// element.
pub const MATMUL_REGION_OUTPUT_MISSHAPEN: Decline = Decline::Unserved {
    why: "a region output is the product's rows by one role's columns, untiled, nonoverlapping, in a verified element",
};

/// The gated product's name for [`MATMUL_REGION_OUTPUT_MISSHAPEN`]: the half it writes is the
/// region output.
pub const GATED_HALF_MISSHAPEN: Decline = MATMUL_REGION_OUTPUT_MISSHAPEN;

/// The tensors of one product, the output among them, from which the problem they state is read
/// ([`problem`](Self::problem)).
#[derive(Clone)]
pub struct MatmulTensors<Out = MatmulOutputBuffer> {
    pub(super) client: Client,
    pub(super) lhs: StoredTensor,
    pub(super) rhs: StoredTensor,
    pub(super) out: Out,
    pub(super) rows_kind: MatmulRowsKind,
    pub(super) table: Option<MatmulIndexTable>,
    pub(super) reading: MatmulReading,
    pub(super) workspace: Option<MatmulWorkspace>,
    /// The problem the tensors state, read the first time it is asked.
    pub(super) stated: StatedProblem,
}

/// A problem read once off the tensors it is stated by, shared by their clones.
#[derive(Clone, Default)]
pub struct StatedProblem(pub Arc<SyncOnceCell<MatmulRoutineProblem>>);

impl<Out: core::fmt::Debug> core::fmt::Debug for MatmulTensors<Out> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MatmulTensors")
            .field("lhs", &self.lhs)
            .field("rhs", &self.rhs)
            .field("out", &self.out)
            .field("rows_kind", &self.rows_kind)
            .field("table", &self.table)
            .field("reading", &self.reading)
            .field("has_workspace", &self.workspace.is_some())
            .finish()
    }
}

impl MatmulTensors<MatmulOutputBuffer> {
    /// The product of `lhs` and `rhs`, both on `client`'s device, its output allocated in a float
    /// input's element.
    pub fn new(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        MatmulAdmitter::admit_new(client, lhs, rhs, rows_kind)
    }

    /// [`new`](Self::new) into an output of `out`: what a product whose lhs is packed, and
    /// so names no float element, is written in.
    pub fn written_in(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: ElemType,
    ) -> Result<Self, Decline> {
        MatmulAdmitter::admit_written_in(client, lhs, rhs, out)
    }

    /// The product of `lhs` and `rhs`, both on `client`'s device, written into `out`.
    pub fn writing_into(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: PlainTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        MatmulAdmitter::admit_writing_into(client, lhs, rhs, out, rows_kind)
    }

    /// `lhs` against `rhs`, every batch reading its entry of `table`, written into `out`. A
    /// packed `lhs` takes a packed `rhs`, and `out` states the element the product is written in.
    pub fn indexed(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        table: MatmulIndexTable,
        out: PlainTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        MatmulAdmitter::admit_indexed(client, lhs, rhs, table, out, rows_kind)
    }

    /// `tensor`, a float operand over `dimensions`, as a product beside a packed input reads it.
    pub fn beside_packed(
        client: &Client,
        tensor: PlainTensor,
        dimensions: [Dimension; 2],
        k: usize,
    ) -> Result<PlainTensor, Decline> {
        MatmulAdmitter::admit_beside_packed(client, tensor, dimensions, k)
    }

    /// The three operands bound as `blueprint` states them, on `grid`: under its partitioning, at
    /// its widths, the output its buffer.
    pub fn bind<Mk: MatmulMicrokernel, SM>(
        &self,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<MatmulBinding<Bound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        MatmulBinder::bind_buffer(self, blueprint, grid)
    }

    /// The output as a launch wrote it where the launch allocated it; `None` where the caller
    /// handed its own ([`writing_into`](Self::writing_into)).
    pub fn into_out(self) -> Option<TensorHandle> {
        self.out.into_tensor()
    }
}

impl MatmulTensors<MatmulSinkOutput> {
    /// The product of `lhs` and `rhs`, handed to a sink the caller binds.
    ///
    /// # Assumptions
    ///
    /// - `lhs` and `rhs` live on `client`'s device.
    ///
    /// # Guarantees
    ///
    /// - Produces row-major output geometry matching `rows_kind` (or whole merged rows when either
    ///   input is packed) and eagerly resolves the output element type from the inputs.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if the operand shapes, layouts, element types, or device capabilities
    /// are outside the matmul domain.
    pub fn sink(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        MatmulAdmitter::admit_sink(client, lhs, rhs, rows_kind)
    }

    /// [`sink`](Self::sink) whose output is written in `out` rather than inferred from the inputs
    /// (for example `bf16` or `f16` when both inputs are packed).
    ///
    /// # Assumptions
    ///
    /// - `lhs` and `rhs` live on `client`'s device.
    ///
    /// # Guarantees
    ///
    /// - Validates `out` against the input element family and `client` before copying either
    ///   input, and produces row-major output geometry matching `rows_kind` (or whole merged rows
    ///   when either input is packed) with its output element resolved to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `out` is unverified, incompatible with the input element family, or
    /// unsupported on `client`, or if the operand shapes or layouts are outside the matmul domain.
    pub fn sink_written_in(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: ElemType,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        MatmulAdmitter::admit_sink_written_in(client, lhs, rhs, out, rows_kind)
    }

    /// The three operands bound as `blueprint` states them, on `grid`, the output derived over the
    /// sink's layout rather than a buffer.
    ///
    /// # Assumptions
    ///
    /// - `blueprint` and `grid` were prepared for `self.problem()` on `self.client()`'s hardware.
    ///
    /// # Guarantees
    ///
    /// - Produces an [`Unbound`] output spec over the sink's row-major geometry (for float inputs)
    ///   or block-split dimensions (for packed inputs), vectorized at `blueprint.widths.out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if the grid or operand bindings decline, or [`Decline::Broken`] if
    /// binding finds false a condition preparation claimed.
    pub fn bind<Mk: MatmulMicrokernel, SM>(
        &self,
        blueprint: &MatmulBlueprint<Mk, SM>,
        grid: &Grid,
    ) -> Result<MatmulBinding<Unbound, TileTensorLaunch, TileTensorLaunch>, Decline> {
        MatmulBinder::bind_sink(self, blueprint, grid)
    }
}

impl MatmulTensors<MatmulRegionOutput> {
    /// The product of `lhs` and the packed weight `rhs`, whose columns hold `roles`, each cube's
    /// Region of it handed whole to a destination writing `half`.
    pub fn for_region(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        roles: ColumnRoles,
        half: PlainTensor,
    ) -> Result<Self, Decline> {
        MatmulAdmitter::admit_for_region(client, lhs, rhs, roles, half)
    }

    /// Like [`for_region`](Self::for_region), without binding an intermediate float `half` buffer:
    /// each cube drains its Region in `elem` into shared memory, and the destination writes its
    /// own output buffers directly.
    pub fn for_region_unbound(
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        roles: ColumnRoles,
        elem: ElemType,
    ) -> Result<Self, Decline> {
        MatmulAdmitter::admit_for_region_unbound(client, lhs, rhs, roles, elem)
    }

    /// Binds `lhs`, `rhs`, and any `half` float output under `prepared`'s cached tile launcher.
    ///
    /// # Assumptions
    ///
    /// - `prepared` was prepared for `self.problem()` on `self.client()`'s hardware with region
    ///   handoff enabled.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if `prepared` lacks tiled-contraction metadata, was prepared
    /// for different column roles, or fails descriptor or operand binding.
    pub fn bind_region_prepared(
        &self,
        prepared: &PreparedLaunch,
    ) -> Result<(Launcher, TileTensorLaunch, TileTensorLaunch, Option<Bound>), Decline> {
        MatmulBinder::bind_region_prepared(self, prepared)
    }

    /// Binds `lhs`, `rhs`, and an [`Unbound`] half-output specification under `prepared`'s cached
    /// tile launcher for an external sink launch.
    ///
    /// # Assumptions
    ///
    /// - `prepared` was prepared for `self.problem()` on `self.client()`'s hardware with region
    ///   handoff and external sink support enabled.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] if `prepared` lacks tiled-contraction metadata, was prepared
    /// for different column roles, or fails descriptor or operand binding.
    pub fn bind_region_sink_prepared(
        &self,
        prepared: &PreparedLaunch,
    ) -> Result<(Launcher, TileTensorLaunch, TileTensorLaunch, Unbound), Decline> {
        MatmulBinder::bind_region_sink_prepared(self, prepared)
    }
}

impl<Out> MatmulTensors<Out> {
    /// Attaches caller-explicit lossy input rounding mode to these tensors.
    pub fn with_reading(mut self, reading: MatmulReading) -> Self {
        self.reading = reading;
        self.stated = StatedProblem::default();
        self
    }

    /// Attaches a caller-owned scratch [`MatmulWorkspace`] to these tensors.
    pub fn with_workspace(mut self, workspace: MatmulWorkspace) -> Self {
        self.workspace = Some(workspace);
        self.stated = StatedProblem::default();
        self
    }

    /// The configured input rounding mode.
    pub fn reading(&self) -> MatmulReading {
        self.reading
    }

    /// The attached caller-owned scratch workspace, if any.
    pub fn workspace(&self) -> Option<&MatmulWorkspace> {
        self.workspace.as_ref()
    }

    /// Whether the tensors were read for a launch holding its rows as `rows_kind` says.
    pub fn is_read_for(&self, rows_kind: MatmulRowsKind) -> bool {
        is_read_for(&self.lhs, &self.rhs, self.rows_kind, rows_kind)
    }

    /// The lhs, as the launch reads it.
    pub fn lhs(&self) -> &StoredTensor {
        &self.lhs
    }

    /// The rhs, as the launch reads it.
    pub fn rhs(&self) -> &StoredTensor {
        &self.rhs
    }

    /// The output target.
    pub fn out(&self) -> &Out {
        &self.out
    }

    /// The client the operands live on.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// The attached index table, if any.
    pub fn table(&self) -> Option<&MatmulIndexTable> {
        self.table.as_ref()
    }

    /// How these tensors currently organize their rows.
    pub fn rows_kind(&self) -> MatmulRowsKind {
        self.rows_kind
    }
}

impl<Out: MatmulLanding> MatmulTensors<Out> {
    /// The problem the three tensors state.
    pub fn problem(&self) -> MatmulRoutineProblem {
        self.stated
            .0
            .get_or_init(|| problem::state_problem(self))
            .clone()
    }

    /// The work item the launch they were read for hands its microkernel.
    pub fn work_item(&self) -> MatmulWorkItem {
        read(self, |view| view.work_item())
    }
}

impl MatmulTensors<MatmulOutputBuffer> {
    /// Returns a view of these tensors read for `rows_kind`, borrowing `self` when already
    /// compatible and re-validating with the same `reading` and `workspace` otherwise.
    pub(crate) fn as_rows_kind(&self, rows_kind: MatmulRowsKind) -> Result<Cow<'_, Self>, Decline> {
        if self.is_read_for(rows_kind) {
            return Ok(Cow::Borrowed(self));
        }
        let mut rebuilt = match &self.table {
            Some(table) => Self::indexed(
                &self.client,
                self.lhs.clone(),
                self.rhs.clone(),
                table.clone(),
                self.out.plain().clone(),
                rows_kind,
            )?,
            None => Self::writing_into(
                &self.client,
                self.lhs.clone(),
                self.rhs.clone(),
                self.out.plain().clone(),
                rows_kind,
            )?,
        };
        rebuilt.out.set_tensor(self.out.tensor_cloned());
        rebuilt.reading = self.reading;
        rebuilt.workspace = self.workspace.clone();
        Ok(Cow::Owned(rebuilt))
    }

    /// Replaces `lhs` with `new_lhs`, preserving `rhs`, output, `table`, `reading`, and
    /// `workspace`, re-validated for `rows_kind`.
    pub(crate) fn with_lhs(
        &self,
        new_lhs: StoredTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        let mut rebuilt = match &self.table {
            Some(table) => Self::indexed(
                &self.client,
                new_lhs,
                self.rhs.clone(),
                table.clone(),
                self.out.plain().clone(),
                rows_kind,
            )?,
            None => Self::writing_into(
                &self.client,
                new_lhs,
                self.rhs.clone(),
                self.out.plain().clone(),
                rows_kind,
            )?,
        };
        rebuilt.out.set_tensor(self.out.tensor_cloned());
        rebuilt.reading = self.reading;
        rebuilt.workspace = self.workspace.clone();
        Ok(rebuilt)
    }

    /// Replaces both `lhs` and `rhs`, preserving output, `table`, `reading`, and `workspace`,
    /// re-validated for `rows_kind`.
    pub(crate) fn with_inputs(
        &self,
        new_lhs: StoredTensor,
        new_rhs: StoredTensor,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        let mut rebuilt = match &self.table {
            Some(table) => Self::indexed(
                &self.client,
                new_lhs,
                new_rhs,
                table.clone(),
                self.out.plain().clone(),
                rows_kind,
            )?,
            None => Self::writing_into(
                &self.client,
                new_lhs,
                new_rhs,
                self.out.plain().clone(),
                rows_kind,
            )?,
        };
        rebuilt.out.set_tensor(self.out.tensor_cloned());
        rebuilt.reading = self.reading;
        rebuilt.workspace = self.workspace.clone();
        Ok(rebuilt)
    }
}

impl MatmulTensors<MatmulSinkOutput> {
    /// Returns these sink tensors read for `rows_kind`, returning `self` unchanged when already
    /// compatible.
    pub(crate) fn into_rows_kind(self, rows_kind: MatmulRowsKind) -> Result<Self, Decline> {
        MatmulAdmitter::admit_sink_into_rows_kind(self, rows_kind)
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
        MatmulBinder::bind_region(self, blueprint, grid)
    }

    /// Binds the packed/float inputs of a non-TMA region launch under `launcher`.
    ///
    /// # Assumptions
    ///
    /// When `launcher.space()` contains `S` and a packed `rhs` uses paired tile order, its block
    /// scales are stored in tiles and bound as fields (not packed `u32` words), and it has no
    /// per-column outer scales.
    pub(crate) fn bind_packed_inputs<Mk: MatmulMicrokernel, SM, O>(
        &self,
        launcher: Launcher,
        blueprint: &MatmulBlueprint<Mk, SM>,
        out: O,
    ) -> Result<MatmulBinding<O, TileTensorLaunch, TileTensorLaunch>, Decline> {
        MatmulBinder::bind_packed_inputs(self, launcher, blueprint, out)
    }
}

impl<Out> MatmulTensors<Out> {
    /// Whether either operand is stored packed or under scales rather than as plain floats.
    pub(crate) fn is_packed(&self) -> bool {
        has_packed_input(&self.lhs, &self.rhs)
    }
}

impl<Out: MatmulOutput> MatmulTensors<Out> {
    /// The output's tensor map, its descriptor moving `stage`'s box of the output, dense.
    pub(crate) fn tma_output(&self, stage: &MatmulStage) -> Result<TileTensorLaunch, Decline> {
        tma::tma_output(self, stage)
    }
}

impl<Out: MatmulLanding> MatmulTensors<Out> {
    /// Binds last-arrival partial slots and arrival counters from the caller-owned
    /// [`MatmulWorkspace`](crate::kernels::MatmulWorkspace).
    pub(crate) fn bind_last_arrival<Mk: MatmulMicrokernel, SM>(
        &self,
        blueprint: &MatmulBlueprint<Mk, SM>,
        launcher: &Launcher,
    ) -> Result<MatmulLastArrivalBinding, Decline>
    where
        Out: MatmulOutput,
    {
        MatmulBinder::bind_last_arrival(self, blueprint, launcher)
    }

    /// The lhs's and the rhs's tensor maps for float inputs.
    pub(crate) fn tma_operands(
        &self,
        stage: &MatmulStage,
        storage: &StageStorage,
        orders: MatmulOperands<BindingOrder>,
    ) -> Result<(TileTensorLaunch, TileTensorLaunch), Decline> {
        tma::tma_operands(self, stage, storage, orders)
    }

    /// A packed product's inputs for stages the TMA engine fills.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tma_packed_operands(
        &self,
        launcher: &Launcher,
        stage: &MatmulStage,
        storage: &StageStorage,
        orders: MatmulOperands<BindingOrder>,
        widths: MatmulOperands<usize>,
        scales: BlockScales,
        planned: Option<MatmulBlocks>,
    ) -> Result<(TileTensorLaunch, TileTensorLaunch), Decline> {
        tma::tma_packed_operands(
            self, launcher, stage, storage, orders, widths, scales, planned,
        )
    }
}

fn has_packed_input(lhs: &StoredTensor, rhs: &StoredTensor) -> bool {
    lhs.read() != StoredRead::Float || rhs.read() != StoredRead::Float
}

fn is_read_for(
    lhs: &StoredTensor,
    rhs: &StoredTensor,
    current: MatmulRowsKind,
    target: MatmulRowsKind,
) -> bool {
    has_packed_input(lhs, rhs) || current == target
}

pub fn plain<Out>(tensors: &MatmulTensors<Out>) -> [&PlainTensor; 2] {
    [&tensors.lhs, &tensors.rhs].map(|operand| match operand.read() {
        StoredRead::Float => operand.values(),
        StoredRead::ScalesAlong(_) | StoredRead::Blocks(_) => panic!("both inputs are float"),
    })
}

pub fn batch_dimensions<Out>(tensors: &MatmulTensors<Out>) -> Vec<Dimension> {
    let dims = match &tensors.table {
        Some(table) => table.entries().shape().rank(),
        None => tensors.lhs.values().shape().rank() - 2,
    };
    MatmulRoutineProblem::batch_dimensions_of(dims)
}

pub fn table_batches<Out>(tensors: &MatmulTensors<Out>) -> Vec<Dimension> {
    tensors.table.as_ref().map_or_else(Vec::new, |table| {
        MatmulRoutineProblem::batch_dimensions_of(table.entries().shape().rank())
    })
}

pub fn rows<Out: MatmulLanding>(tensors: &MatmulTensors<Out>) -> usize {
    read(tensors, |view| view.rows())
}

pub fn read<Out: MatmulLanding, T>(
    tensors: &MatmulTensors<Out>,
    f: impl FnOnce(MatmulView<'_>) -> T,
) -> T {
    let problem = tensors.problem();
    let view = MatmulView::new(&problem, tensors.rows_kind)
        .expect("tensors read for a rows' kind hold their rows as it reads them");
    f(view)
}

pub fn blocks<Out: MatmulLanding>(tensors: &MatmulTensors<Out>) -> MatmulBlocks {
    read(tensors, |view| view.blocks())
        .expect("a packed input puts the product in a block-split space")
}

/// What a launch whose cubes share its boxes' `K` binds beside its operands.
pub struct MatmulLastArrivalBinding {
    /// Two cube boxes a cube, in the sum's element, for the parts of the boxes it shares.
    pub slots: Bound,
    /// An arrival counter a box.
    pub arrivals: ArrivalCounters,
}
