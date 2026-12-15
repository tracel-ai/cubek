//! The problem a routine computes.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Space};
use cubecl::tune::Work;
use cubek_microkernel::sort::{BATCH, ROW, SortWorkItem};
use cubek_std::Hardware;
use cubek_std::routine::EstimatedProblem;

/// The longest row a routine sorts: a merge of a longer one spans `2^32` positions, past a 32-bit
/// `usize`.
pub const MAX_ROW_LEN: usize = 1 << 31;

/// Rows of a tensor sorted along `axis`, as the host describes them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SortRoutineProblem {
    /// The dim sorted along.
    pub axis: usize,
    /// Positions in one row: `shape[axis]`.
    pub row_len: usize,
    /// Rows sorted: the product of every other dim.
    pub rows: usize,
    pub item: SortWorkItem,
}

impl SortRoutineProblem {
    /// The rows of a tensor of `shape` along `axis`.
    pub fn new(shape: &[usize], axis: usize, item: SortWorkItem) -> Self {
        let rows = shape
            .iter()
            .enumerate()
            .filter(|&(dim, _)| dim != axis)
            .map(|(_, &extent)| extent)
            .product();
        Self {
            axis,
            row_len: shape[axis],
            rows,
            item,
        }
    }

    /// The rows, then the positions of one.
    pub fn space(&self) -> Space {
        Space::new(&[(BATCH, self.rows), (ROW, self.row_len)])
    }

    /// Whether every routine sorts a row this long and of this element on `hw`, and the caller's
    /// index element holds each of its positions.
    ///
    /// # Errors
    ///
    /// [`Decline::Unserved`] for a row longer than [`MAX_ROW_LEN`] positions, bf16 values on the
    /// CPU runtime, an index element that is no integer, or one too narrow for the row's last
    /// position.
    pub fn admitted(&self, hw: &Hardware) -> Result<(), Decline> {
        if self.row_len > MAX_ROW_LEN {
            return Err(Decline::Unserved {
                why: "a row longer than 2^31 positions",
            });
        }
        // The CPU runtime's JIT links no `__truncsfbf2`, which a bf16 sort kernel calls.
        if hw.properties.hardware.num_cpu_cores.is_some()
            && self.item.element == ElemType::Float(FloatKind::BF16)
        {
            return Err(Decline::Unserved {
                why: "bf16 values on the CPU runtime, whose JIT links no bf16 conversion",
            });
        }
        match self.item.index {
            Some(index) if !holds_position(index, self.row_len.saturating_sub(1)) => {
                Err(Decline::Unserved {
                    why: "an index element that cannot hold every position of a row",
                })
            }
            _ => Ok(()),
        }
    }

    /// `binding`, an operand of the input's shape, with the dimension each of its axes carries:
    /// [`ROW`] for the sorted axis, [`BATCH`] for every other, as
    /// `cubek_reduce`'s `ReduceRoutineProblem::labelled` labels its operands. A batch axis one long
    /// is left out, neighbouring batch axes that step as one merge, and an operand with no batch
    /// axis left is given one of extent one.
    pub fn labelled(&self, mut binding: TensorBinding) -> (TensorBinding, Vec<Dimension>) {
        let shape = &binding.shape;
        let strides = &binding.strides;
        let mut labelled: Vec<(Dimension, (usize, usize))> = Vec::new();
        for d in (0..shape.len()).filter(|&d| d == self.axis || shape[d] != 1) {
            let dimension = if d == self.axis { ROW } else { BATCH };
            let axis = (shape[d], strides[d]);
            match labelled.last_mut() {
                Some((BATCH, outer)) if dimension == BATCH && outer.1 == axis.0 * axis.1 => {
                    *outer = (outer.0 * axis.0, axis.1)
                }
                _ => labelled.push((dimension, axis)),
            }
        }
        if !labelled.iter().any(|&(dimension, _)| dimension == BATCH) {
            labelled.insert(0, (BATCH, (1, 1)));
        }
        binding.shape = labelled.iter().map(|&(_, (extent, _))| extent).collect();
        binding.strides = labelled.iter().map(|&(_, (_, stride))| stride).collect();
        let dimensions = labelled
            .into_iter()
            .map(|(dimension, _)| dimension)
            .collect();
        (binding, dimensions)
    }
}

/// Whether an integer `index` element holds `position`.
fn holds_position(index: ElemType, position: usize) -> bool {
    let bits = 8 * index.size() as u32;
    let max = match index {
        ElemType::Int(_) => (1u128 << (bits - 1)) - 1,
        ElemType::UInt(_) => (1u128 << bits) - 1,
        _ => return false,
    };
    position as u128 <= max
}

impl EstimatedProblem for SortRoutineProblem {
    /// A lower bound: every value and index read once and written once.
    fn demand(&self) -> Work {
        let index = self.item.index.map_or(0, |index| index.size());
        Work {
            compute_ops: 0,
            bytes: self.rows * self.row_len * (self.item.element.size() + index) * 2,
        }
    }
}
