//! Core [`MatmulTensors`] struct, decline constants, and shared accessors.

use crate::kernels::dense::workspace::{MatmulReading, MatmulWorkspace};
use crate::kernels::tensor::{PlainTensor, StoredRead, StoredTensor};
use crate::kernels::{
    MatmulIndexTable, MatmulLanding, MatmulOutputBuffer, MatmulRoutineProblem, MatmulView,
};
use cubecl::client::Client;
use cubecl::prelude::BufferArg;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{Bound, Decline};
use cubecl::tile::{Dimension, Geometry};
use cubecl_environment::sync::{Arc, SyncOnceCell};
use cubek_microkernel::matmul::{MatmulBlocks, MatmulRowsKind, MatmulWorkItem};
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
pub(super) struct StatedProblem(pub(super) Arc<SyncOnceCell<MatmulRoutineProblem>>);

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
    /// The output as a launch wrote it where the launch allocated it; `None` where the caller
    /// handed its own ([`writing_into`](Self::writing_into)).
    pub fn into_out(self) -> Option<TensorHandle> {
        self.out.tensor
    }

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
                self.out.bound.clone(),
                rows_kind,
            )?,
            None => Self::writing_into(
                &self.client,
                self.lhs.clone(),
                self.rhs.clone(),
                self.out.bound.clone(),
                rows_kind,
            )?,
        };
        rebuilt.out.tensor = self.out.tensor.clone();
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
                self.out.bound.clone(),
                rows_kind,
            )?,
            None => Self::writing_into(
                &self.client,
                new_lhs,
                self.rhs.clone(),
                self.out.bound.clone(),
                rows_kind,
            )?,
        };
        rebuilt.out.tensor = self.out.tensor.clone();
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
                self.out.bound.clone(),
                rows_kind,
            )?,
            None => Self::writing_into(
                &self.client,
                new_lhs,
                new_rhs,
                self.out.bound.clone(),
                rows_kind,
            )?,
        };
        rebuilt.out.tensor = self.out.tensor.clone();
        rebuilt.reading = self.reading;
        rebuilt.workspace = self.workspace.clone();
        Ok(rebuilt)
    }
}

impl MatmulTensors<Geometry> {
    /// Returns these sink tensors read for `rows_kind`, returning `self` unchanged when already
    /// compatible.
    pub(crate) fn into_rows_kind(self, rows_kind: MatmulRowsKind) -> Result<Self, Decline> {
        if self.is_read_for(rows_kind) {
            return Ok(self);
        }
        let mut rebuilt = Self::sink(&self.client, self.lhs, self.rhs, rows_kind)?;
        rebuilt.reading = self.reading;
        rebuilt.workspace = self.workspace;
        Ok(rebuilt)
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
        let packed = self.lhs.read() != StoredRead::Float || self.rhs.read() != StoredRead::Float;
        packed || self.rows_kind == rows_kind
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
        self.stated.0.get_or_init(|| self.state_problem()).clone()
    }

    /// The work item the launch they were read for hands its microkernel.
    pub fn work_item(&self) -> MatmulWorkItem {
        self.read(|view| view.work_item())
    }

    pub(super) fn plain(&self) -> [&PlainTensor; 2] {
        [&self.lhs, &self.rhs].map(|operand| match operand.read() {
            StoredRead::Float => operand.values(),
            StoredRead::ScalesAlong(_) | StoredRead::Blocks(_) => panic!("both inputs are float"),
        })
    }

    pub(super) fn batch_dimensions(&self) -> Vec<Dimension> {
        let dims = match &self.table {
            Some(table) => table.entries().shape().rank(),
            None => self.lhs.values().shape().rank() - 2,
        };
        MatmulRoutineProblem::batch_dimensions_of(dims)
    }

    pub(super) fn table_batches(&self) -> Vec<Dimension> {
        self.table.as_ref().map_or_else(Vec::new, |table| {
            MatmulRoutineProblem::batch_dimensions_of(table.entries().shape().rank())
        })
    }

    pub(super) fn rows(&self) -> usize {
        self.read(|view| view.rows())
    }

    pub(super) fn read<T>(&self, f: impl FnOnce(MatmulView<'_>) -> T) -> T {
        let problem = self.problem();
        let view = MatmulView::new(&problem, self.rows_kind)
            .expect("tensors read for a rows' kind hold their rows as it reads them");
        f(view)
    }

    pub(super) fn blocks(&self) -> MatmulBlocks {
        self.read(|view| view.blocks())
            .expect("a packed input puts the product in a block-split space")
    }
}

/// What a launch whose cubes share its boxes' `K` binds beside its operands.
pub struct MatmulLastArrivalBinding {
    /// Two cube boxes a cube, in the sum's element, for the parts of the boxes it shares.
    pub slots: Bound,
    /// An arrival counter a box, holding zero.
    pub arrivals: BufferArg,
}
