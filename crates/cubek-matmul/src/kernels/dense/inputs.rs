use crate::kernels::tensor::{ELEMENT_NOT_ON_DEVICE, PlainTensor};
use crate::kernels::{GroupedLhs, MATMUL_ELEMENT_UNVERIFIED, MatmulIndex, SlabRows, TableBuffer};
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, IntKind};
use cubecl::tile::launch::Decline;

/// A product's two operands, on one device and of one element the routines are
/// verified at: what every launch's tensors are read from, before a launch prepares them as it
/// reads them.
#[derive(Debug, Clone)]
pub struct MatmulInputs {
    lhs: PlainTensor,
    rhs: PlainTensor,
}

impl MatmulInputs {
    /// The float elements the routines are verified at: what a packed operand decodes into.
    pub const FLOATS: [ElemType; 3] = [
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::BF16),
    ];

    /// The elements the routines are verified at, inputs and output alike: the floats, and `i32`,
    /// which sums in itself ([`MatmulRoutineProblem::sum`](crate::kernels::MatmulRoutineProblem::sum)).
    pub const VERIFIED: [ElemType; 4] = [
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::BF16),
        ElemType::Int(IntKind::I32),
    ];

    pub(super) fn plain_input(elem: ElemType) -> bool {
        elem == ElemType::Float(FloatKind::F64) || Self::VERIFIED.contains(&elem)
    }

    // Only homogeneous plain products may read or write doubles.
    pub(super) fn plain_output(input: ElemType, output: ElemType) -> bool {
        if input == ElemType::Float(FloatKind::F64) {
            return input == output;
        }
        Self::VERIFIED.contains(&output)
    }

    /// `lhs` and `rhs`, on `client`'s device, checked as every routine needs them.
    ///
    /// # Errors
    ///
    /// [`MATMUL_ELEMENT_UNVERIFIED`]: what the routines decline whatever the device, and
    /// [`ELEMENT_NOT_ON_DEVICE`]: an element this device's runtime does not run.
    pub fn new(client: &Client, lhs: PlainTensor, rhs: PlainTensor) -> Result<Self, Decline> {
        if lhs.elem() != rhs.elem() || !Self::plain_input(lhs.elem()) {
            return Err(MATMUL_ELEMENT_UNVERIFIED);
        }
        if !lhs.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        Ok(Self { lhs, rhs })
    }

    /// Both operands where they lie, unless one aliases itself: what a launch tiling the rows
    /// reads, by strides.
    pub fn addressable(self, client: &Client) -> Self {
        Self {
            lhs: self.lhs.make_addressable(client),
            rhs: self.rhs.make_addressable(client),
        }
    }

    /// The operands, the lhs first: the only way out of the check, so no launch reads them
    /// unchecked.
    pub fn into_parts(self) -> (PlainTensor, PlainTensor) {
        (self.lhs, self.rhs)
    }
}

/// A table a product's operands read one entry of per batch, `u32` entries whose dims are the
/// product's batches, and how they place the operands.
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per indexed launch, moved into it once and read there"
)]
pub enum MatmulIndexTable {
    /// Each entry names the slab of a stack of `slabs` the batch reads, and `groups`, where the
    /// table groups the rows, where each batch's rows end ([`MatmulIndex::Slab`]).
    Slab {
        slabs: usize,
        entries: PlainTensor,
        groups: Option<RowGroups>,
    },
    /// Each entry is where the batch's run of `K` ends ([`MatmulIndex::RunOfK`]).
    RunOfK { ends: PlainTensor },
}

/// Where each batch's row group ends, nondecreasing and at most the flat rows, the one before it
/// being where it starts; and the most rows any row group holds, past which its later output rows
/// are left unwritten.
///
/// Where the lhs is a buffer of source rows rather than the flat rows themselves,
/// `source_rows` is `[groups, max_rows]` `u32` entries: row `i` of group `g` reads source row
/// `source_rows[g, i]` ([`GroupedLhs::Gathered`]).
///
/// # Assumptions
///
/// Every `source_rows` entry of a row inside its group is below the lhs's source count. An entry
/// past its group's end may hold anything, its row never written.
#[derive(Debug, Clone)]
pub struct RowGroups {
    pub ends: PlainTensor,
    pub max_rows: NonZeroUsize,
    pub source_rows: Option<PlainTensor>,
}

/// What a table holds whose index reads its groups.
const TABLE_HOLDS_THE_GROUPS_ITS_INDEX_READS: &str =
    "a table whose index reads its groups should hold them";

impl MatmulIndexTable {
    /// How the entries place the inputs.
    pub fn index(&self) -> MatmulIndex {
        match self {
            Self::Slab { slabs, groups, .. } => MatmulIndex::Slab {
                slabs: *slabs,
                rows: match groups {
                    Some(groups) => SlabRows::Grouped {
                        lhs: match groups.source_rows {
                            Some(_) => GroupedLhs::Gathered,
                            None => GroupedLhs::Runs,
                        },
                    },
                    None => SlabRows::PerBatch,
                },
            },
            Self::RunOfK { .. } => MatmulIndex::RunOfK,
        }
    }

    /// The table read one entry of per batch.
    pub fn entries(&self) -> &PlainTensor {
        match self {
            Self::Slab { entries, .. } => entries,
            Self::RunOfK { ends } => ends,
        }
    }

    /// The row groups, where the table groups the rows.
    pub fn groups(&self) -> Option<&RowGroups> {
        match self {
            Self::Slab { groups, .. } => groups.as_ref(),
            Self::RunOfK { .. } => None,
        }
    }

    /// The buffer an operand that reads `buffer` of this table reads.
    ///
    /// # Assumptions
    ///
    /// `buffer` is what a placement of this table's [`index`](Self::index) reads.
    ///
    /// # Panics
    ///
    /// Where `buffer` names one this table does not hold, breaking the assumption.
    pub fn buffer(&self, buffer: TableBuffer) -> &PlainTensor {
        match buffer {
            TableBuffer::Entries => self.entries(),
            TableBuffer::Ends => {
                &self
                    .groups()
                    .expect(TABLE_HOLDS_THE_GROUPS_ITS_INDEX_READS)
                    .ends
            }
            TableBuffer::SourceRows => self
                .source_rows()
                .expect(TABLE_HOLDS_THE_GROUPS_ITS_INDEX_READS),
        }
    }
}

impl MatmulIndexTable {
    /// The table of source rows each row of each group reads, where the lhs is gathered.
    fn source_rows(&self) -> Option<&PlainTensor> {
        self.groups()?.source_rows.as_ref()
    }
}
