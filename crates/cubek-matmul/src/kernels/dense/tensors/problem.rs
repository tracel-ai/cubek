//! Derivation of [`MatmulRoutineProblem`] from validated [`MatmulTensors`].

use super::base::MatmulTensors;
use crate::kernels::dense::workspace::MatmulWorkspace;
use crate::kernels::tensor::{PlainTensor, PlainTensorMatmulExt, StoredRead, StoredTensor};
use crate::kernels::{MatmulIndexTable, MatmulLanding, MatmulRoutineProblem};
use cubecl::ir::ElemType;
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::matmul::{MatmulLayout, MatmulOperands};
use cubek_std::layout::stored::StoredInput;
use cubek_std::matmul_dimensions::{K, N};

impl<Out: MatmulLanding> MatmulTensors<Out> {
    /// The element the packed inputs are decoded in: the other input's, or the output's where both
    /// are packed.
    pub(super) fn decoded_element(&self) -> ElemType {
        [&self.lhs, &self.rhs]
            .into_iter()
            .find(|input| input.read().sums_values())
            .map(|input| input.values().elem())
            .unwrap_or_else(|| self.problem().elements.out)
    }

    /// The problem these tensors state, read off them.
    pub(super) fn state_problem(&self) -> MatmulRoutineProblem {
        let mut problem = match (&self.lhs, &self.rhs) {
            (lhs, rhs) if lhs.read() == StoredRead::Float && rhs.read() == StoredRead::Float => {
                let (lhs, rhs) = (lhs.values(), rhs.values());
                match &self.table {
                    None => self.out.problem(lhs, rhs),
                    Some(table) => self.indexed_problem(lhs, rhs, table),
                }
            }
            (lhs, rhs) => self.packed_problem(lhs, rhs),
        };
        problem.reading = self.reading;
        problem.workspace = self.workspace.as_ref().map(MatmulWorkspace::capacity);
        problem
    }

    fn packed_problem(&self, lhs: &StoredTensor, rhs: &StoredTensor) -> MatmulRoutineProblem {
        let k = rhs.extent([K, N], K);
        let packings = MatmulOperands {
            lhs: lhs.packing(),
            rhs: rhs.packing(),
            out: None,
        };
        let element = |operand: &StoredTensor| match operand.read().sums_values() {
            true => operand.values().elem(),
            false => MatmulRoutineProblem::PACKED,
        };
        let out = self.out.element(lhs, rhs);
        let packed = MatmulRoutineProblem::packed(
            MatmulTensors::rows_of(lhs),
            rhs.extent([K, N], N),
            k,
            out,
            packings,
        );
        let input = |operand: &StoredTensor, stated: StoredInput| match operand.read().sums_values()
        {
            true => StoredInput::plain(operand.values().elem()),
            false => stated,
        };
        let alignment =
            |operand: &StoredTensor, dense: ElemAlignment| match operand.packing().is_none()
                && operand.values().is_tiled()
            {
                true => operand.values().elem_alignment(),
                false => dense,
            };
        let alignments = MatmulOperands {
            lhs: alignment(lhs, packed.elem_alignments.lhs),
            rhs: alignment(rhs, packed.elem_alignments.rhs),
            out: self.out.out_alignment(packed.elem_alignments.out),
        };
        let problem = MatmulRoutineProblem {
            destination: Out::DESTINATION,
            elem_alignments: alignments,
            buffer_alignments: alignments,
            start_bytes: MatmulOperands {
                lhs: lhs.values().start_bytes(),
                rhs: rhs.values().start_bytes(),
                out: self.out.start_bytes(),
            },
            stored_tiles: MatmulOperands {
                lhs: lhs.stored_tile(),
                rhs: rhs.stored_tile(),
                out: None,
            },
            elements: MatmulOperands {
                lhs: element(lhs),
                rhs: element(rhs),
                out,
            },
            inputs: MatmulOperands {
                lhs: input(lhs, packed.inputs.lhs),
                rhs: input(rhs, packed.inputs.rhs),
                out: packed.inputs.out,
            },
            ..packed
        }
        .in_roles(self.out.roles());
        match &self.table {
            None => problem,
            Some(table) => Self::indexed_packed_problem(problem, lhs, table),
        }
    }

    fn indexed_packed_problem(
        problem: MatmulRoutineProblem,
        lhs: &StoredTensor,
        table: &MatmulIndexTable,
    ) -> MatmulRoutineProblem {
        let shape = lhs.values().shape();
        let rank = shape.rank();
        let batches = table.entries().shape().to_vec();
        let count = |dims: &[usize]| dims.iter().product();
        let problem = match table.groups() {
            Some(groups) => problem.batched_by_groups(groups.max_rows, batches),
            None => MatmulRoutineProblem {
                stated_rows: shape[rank - 2],
                batches_held: MatmulOperands {
                    lhs: count(&shape[..rank - 2]),
                    rhs: 1,
                    out: count(&batches),
                },
                batches,
                ..problem
            },
        };
        MatmulRoutineProblem {
            index: Some(table.index()),
            ..problem
        }
    }

    fn indexed_problem(
        &self,
        lhs: &PlainTensor,
        rhs: &PlainTensor,
        table: &MatmulIndexTable,
    ) -> MatmulRoutineProblem {
        let rank = match table.groups() {
            Some(_) => 2,
            None => table.entries().shape().rank() + 2,
        };
        let matrix = MatmulTensors::matrix_of(rhs, table.index());
        let problem = self.out.problem(
            &lhs.broadcast_to_rank(rank),
            &matrix.broadcast_to_rank(rank),
        );
        let rhs_layout = match problem.layouts.rhs {
            MatmulLayout::Strided => Self::stacked_layout(&matrix),
            layout => layout,
        };
        let problem = match table.groups() {
            Some(groups) => {
                problem.batched_by_groups(groups.max_rows, table.entries().shape().to_vec())
            }
            None => problem,
        };
        MatmulRoutineProblem {
            elem_alignments: MatmulOperands {
                rhs: rhs.elem_alignment(),
                ..problem.elem_alignments
            },
            layouts: MatmulOperands {
                rhs: rhs_layout,
                ..problem.layouts
            },
            buffer_alignments: MatmulOperands {
                rhs: rhs.buffer_alignment(rhs_layout),
                ..problem.buffer_alignments
            },
            index: Some(table.index()),
            ..problem
        }
    }

    fn stacked_layout(slab: &PlainTensor) -> MatmulLayout {
        let (shape, strides) = (&slab.binding().shape, &slab.binding().strides);
        match ([shape[0], shape[1]], [strides[0], strides[1]]) {
            ([_, 1], [_, 1]) => MatmulLayout::Row,
            ([1, _], [1, _]) => MatmulLayout::Col,
            _ => MatmulLayout::Strided,
        }
    }
}
