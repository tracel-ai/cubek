use crate::kernels::tensor::{ELEMENT_NOT_ON_DEVICE, PlainTensor};
use crate::kernels::{GroupedLhs, MATMUL_ELEMENT_UNVERIFIED, MatmulIndex, SlabRows, TableBuffer};
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, IntKind};
use cubecl::tile::launch::Decline;

/// Two plain operands of the same supported element type on one device.
#[derive(Debug, Clone)]
pub struct MatmulInputs {
    lhs: PlainTensor,
    rhs: PlainTensor,
}

impl MatmulInputs {
    /// Input and output elements accepted by plain tiled matmul, subject to device support.
    pub const SUPPORTED_ELEMENTS: [ElemType; 5] = [
        ElemType::Float(FloatKind::F64),
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::BF16),
        ElemType::Int(IntKind::I32),
    ];

    /// Floating-point elements accepted beside packed operands, for decoding and by packed sinks.
    pub const PACKED_FLOAT_ELEMENTS: [ElemType; 3] = [
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::BF16),
    ];

    /// Packed products can also cast the floating-point sum to `i32` when writing a buffer.
    pub const PACKED_OUTPUT_ELEMENTS: [ElemType; 4] = [
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::BF16),
        ElemType::Int(IntKind::I32),
    ];

    /// Checks the element types of two plain operands.
    ///
    /// # Assumptions
    ///
    /// Both operands reside on `client`'s device.
    ///
    /// # Guarantees
    ///
    /// Both operands use the same type from [`Self::SUPPORTED_ELEMENTS`], and the
    /// device supports arithmetic and buffer storage for that type.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_ELEMENT_UNVERIFIED`] for mismatched or unsupported types
    /// and [`ELEMENT_NOT_ON_DEVICE`] if the device cannot use the type.
    pub fn new(client: &Client, lhs: PlainTensor, rhs: PlainTensor) -> Result<Self, Decline> {
        if lhs.elem() != rhs.elem() || !Self::SUPPORTED_ELEMENTS.contains(&lhs.elem()) {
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
            lhs: cubek_compose::Relayout::make_addressable(self.lhs, client),
            rhs: cubek_compose::Relayout::make_addressable(self.rhs, client),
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
