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
use cubecl::prelude::BufferArg;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{Bound, Decline, Unbound};
use cubecl::tile::{Dimension, Launcher, StageStorage, TileTensorLaunch};
use cubecl_environment::sync::{Arc, SyncOnceCell};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulMicrokernel, MatmulOperands, MatmulRowsKind, MatmulStage, MatmulWorkItem,
};
use cubek_std::layout::stored::BlockScales;
use cubek_std::layout::{BindingOrder, ColumnRoles};
use cubek_std::routine::Grid;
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

/// What a routine streaming the `[k, n]` input packed declines: a float one.
pub const MATMUL_STREAMED_INPUT_FLOAT: Decline = Decline::Unserved {
    why: "the packed placement walks the block-split space of the [k, n] input it streams, and this one is float",
};

/// What a launch declines before preparing anything: operands of two elements, or of one the
/// routines do not take.
pub const MATMUL_ELEMENT_UNVERIFIED: Decline = Decline::Unserved {
    why: "the microkernel matmul takes f32, f16, bf16 and i32 operands of one element",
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

/// What a launch handing whole Regions to a destination declines for a misshapen or overlapping
/// half output.
pub const GATED_HALF_MISSHAPEN: Decline = Decline::Unserved {
    why: "the half is the product's rows by one role's columns",
};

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

    /// The float `lhs` against `rhs`, every batch reading its entry of `table`, written into
    /// `out`.
    pub fn indexed(
        client: &Client,
        lhs: PlainTensor,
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
                self.lhs.values().clone(),
                self.rhs.clone(),
                table.clone(),
                self.out.bound().clone(),
                rows_kind,
            )?,
            None => Self::writing_into(
                &self.client,
                self.lhs.clone(),
                self.rhs.clone(),
                self.out.bound().clone(),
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
                new_lhs.values().clone(),
                self.rhs.clone(),
                table.clone(),
                self.out.bound().clone(),
                rows_kind,
            )?,
            None => Self::writing_into(
                &self.client,
                new_lhs,
                self.rhs.clone(),
                self.out.bound().clone(),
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
                new_lhs.values().clone(),
                new_rhs,
                table.clone(),
                self.out.bound().clone(),
                rows_kind,
            )?,
            None => Self::writing_into(
                &self.client,
                new_lhs,
                new_rhs,
                self.out.bound().clone(),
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
    /// An arrival counter a box, holding zero.
    pub arrivals: BufferArg,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::MatmulInputs;
    use crate::kernels::tensor::ELEMENT_NOT_ON_DEVICE;
    use cubecl::ir::{FloatKind, IntKind, UIntKind};
    use cubek_std::layout::tile_order::nvfp4_row_scheme;
    use cubek_std::matmul_dimensions::{K, M, N};
    use cubek_test_utils::client;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F64: ElemType = ElemType::Float(FloatKind::F64);
    const I32: ElemType = ElemType::Int(IntKind::I32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    fn zeros(client: &Client, shape: &[usize], elem: ElemType) -> PlainTensor {
        PlainTensor::from_handle(TensorHandle::zeros(client, shape.to_vec(), elem))
    }

    fn nvfp4_operand(client: &Client, across: Dimension, rows: usize, k: usize) -> StoredTensor {
        let scheme = nvfp4_row_scheme();
        let words = zeros(client, &[rows, k / scheme.num_quants()], U32);
        let block_scales = zeros(client, &[rows, k / 16 / 4], U32);
        StoredTensor::new(
            words,
            block_scales,
            Some(zeros(client, &[1, 1], U32)),
            scheme,
            K,
            None,
            [(across, rows), (K, k)],
        )
    }

    fn supported_float_override(client: &Client) -> Option<ElemType> {
        [F16, BF16]
            .into_iter()
            .find(|&elem| PlainTensor::elem_runs_on(client, elem))
    }

    #[test]
    fn sink_written_in_sets_explicit_output_element_for_float() {
        let client = client();
        let Some(out_elem) = supported_float_override(&client) else {
            return;
        };
        let sink = MatmulTensors::sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            out_elem,
            MatmulRowsKind::Tiled,
        )
        .expect("supported float output element is admitted");

        assert_eq!(sink.out().elem, out_elem);
        assert_eq!(sink.problem().elements.out, out_elem);
    }

    #[test]
    fn sink_written_in_sets_explicit_output_element_for_packed() {
        let client = client();
        let Some(out_elem) = supported_float_override(&client) else {
            return;
        };
        let sink = MatmulTensors::sink_written_in(
            &client,
            nvfp4_operand(&client, M, 4, 64),
            nvfp4_operand(&client, N, 16, 64),
            out_elem,
            MatmulRowsKind::Whole,
        )
        .expect("supported float output element is admitted for packed inputs");

        assert_eq!(sink.out().elem, out_elem);
        assert_eq!(sink.problem().elements.out, out_elem);
    }

    #[test]
    fn sink_written_in_declines_unverified_output_element() {
        let client = client();
        let declined = MatmulTensors::sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            F64,
            MatmulRowsKind::Tiled,
        )
        .err();

        assert_eq!(declined, Some(MATMUL_OUTPUT_UNREAD));
    }

    #[test]
    fn sink_written_in_declines_unsupported_device_element() {
        let client = client();
        let Some(unsupported) = MatmulInputs::FLOATS
            .into_iter()
            .find(|&elem| !PlainTensor::elem_runs_on(&client, elem))
        else {
            return;
        };
        let declined = MatmulTensors::sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            unsupported,
            MatmulRowsKind::Tiled,
        )
        .err();

        assert_eq!(declined, Some(ELEMENT_NOT_ON_DEVICE));
    }

    #[test]
    fn sink_written_in_declines_integer_output_for_packed_inputs() {
        let client = client();
        let declined = MatmulTensors::sink_written_in(
            &client,
            nvfp4_operand(&client, M, 4, 64),
            nvfp4_operand(&client, N, 16, 64),
            I32,
            MatmulRowsKind::Whole,
        )
        .err();

        assert_eq!(declined, Some(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED));
    }

    #[test]
    fn sink_written_in_declines_cross_family_output_for_float_inputs() {
        let client = client();
        let declined = MatmulTensors::sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            I32,
            MatmulRowsKind::Tiled,
        )
        .err();

        assert_eq!(declined, Some(MATMUL_OUTPUT_UNREAD));
    }

    #[test]
    fn sink_written_in_declines_cross_family_output_for_integer_inputs() {
        let client = client();
        let declined = MatmulTensors::sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], I32)),
            StoredTensor::plain(zeros(&client, &[8, 16], I32)),
            BF16,
            MatmulRowsKind::Tiled,
        )
        .err();

        assert_eq!(declined, Some(MATMUL_OUTPUT_UNREAD));
    }

    #[test]
    fn sink_into_rows_kind_preserves_output_element() {
        let client = client();
        let Some(out_elem) = supported_float_override(&client) else {
            return;
        };
        let tiled = MatmulTensors::sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            out_elem,
            MatmulRowsKind::Tiled,
        )
        .expect("supported float output element is admitted");

        let whole = tiled
            .into_rows_kind(MatmulRowsKind::Whole)
            .expect("converting rows kind preserves explicit output element");

        assert_eq!(whole.rows_kind(), MatmulRowsKind::Whole);
        assert_eq!(whole.out().elem, out_elem);
        assert_eq!(whole.problem().elements.out, out_elem);
    }

    #[test]
    fn sink_into_rows_kind_keeps_compatible_tensors() {
        let client = client();
        let out_elem = supported_float_override(&client).unwrap_or(F32);
        let tiled = MatmulTensors::sink_written_in(
            &client,
            StoredTensor::plain(zeros(&client, &[4, 8], F32)),
            StoredTensor::plain(zeros(&client, &[8, 16], F32)),
            out_elem,
            MatmulRowsKind::Tiled,
        )
        .expect("supported float output element is admitted");

        let kept = tiled
            .into_rows_kind(MatmulRowsKind::Tiled)
            .expect("compatible rows kind returns tensors unchanged");

        assert_eq!(kept.rows_kind(), MatmulRowsKind::Tiled);
        assert_eq!(kept.out().elem, out_elem);
    }
}
