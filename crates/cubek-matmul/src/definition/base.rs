use std::cmp::max;

use crate::definition::MatmulGlobalElems;
use cubecl::{
    prelude::*,
    quant::scheme::QuantScheme,
    zspace::{Shape, Strides},
};
use cubek_std::MatrixLayout;

#[derive(Clone, Debug)]
/// Description of a matmul problem to solve, regardless of actual data
pub struct MatmulProblem {
    /// Number of rows in the output matrix
    pub m: usize,
    /// Number of columns in the output matrix
    pub n: usize,
    /// Reduction dimension
    pub k: usize,

    /// Batch shape for Lhs tensor
    pub lhs_batches: Shape,
    /// Batch shape for Rhs tensor
    pub rhs_batches: Shape,
    /// Batch shape for Out tensor
    pub out_batches: Shape,

    /// Shape of Lhs tensor
    pub lhs_shape: Shape,
    /// Shape of Rhs tensor
    pub rhs_shape: Shape,
    /// Shape of Out tensor
    pub out_shape: Shape,

    /// Strides for the Lhs tensor
    pub lhs_strides: Strides,
    /// Strides for the Rhs tensor
    pub rhs_strides: Strides,
    /// Strides for the Out tensor
    pub out_strides: Strides,

    /// Memory layout of the Lhs matrix.
    pub lhs_layout: MatrixLayout,
    /// Memory layout of the Rhs matrix.
    pub rhs_layout: MatrixLayout,
    /// Memory layout of the Out matrix.
    pub out_layout: MatrixLayout,

    /// Quantization scheme of lhs, if present
    pub lhs_scheme: Option<QuantScheme>,
    /// Quantization scheme of rhs, if present
    pub rhs_scheme: Option<QuantScheme>,

    pub global_dtypes: MatmulGlobalElems,

    /// Address type, defined by the max of each handle's `required_address_type`
    pub address_type: AddressType,
}

impl MatmulProblem {
    /// Broadcasts two batch shapes under right-aligned NumPy rules.
    ///
    /// Returns `None` if any axis pair is neither equal nor `1`.
    pub fn broadcast_batches(lhs: &[usize], rhs: &[usize]) -> Option<Shape> {
        let max_len = max(lhs.len(), rhs.len());
        let lhs_padded = std::iter::repeat_n(1, max_len - lhs.len()).chain(lhs.iter().copied());
        let rhs_padded = std::iter::repeat_n(1, max_len - rhs.len()).chain(rhs.iter().copied());

        lhs_padded
            .zip(rhs_padded)
            .map(|(l, r)| match (l, r) {
                (l, r) if l == r => Some(l),
                (1, r) => Some(r),
                (l, 1) => Some(l),
                _ => None,
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parameters(
        m: usize,
        n: usize,
        k: usize,
        lhs_batches: Shape,
        rhs_batches: Shape,
        lhs_layout: MatrixLayout,
        rhs_layout: MatrixLayout,
        out_layout: MatrixLayout,
        lhs_scheme: Option<&QuantScheme>,
        rhs_scheme: Option<&QuantScheme>,
        global_dtypes: MatmulGlobalElems,
        address_type: AddressType,
    ) -> Self {
        let out_batches =
            Self::broadcast_batches(&lhs_batches, &rhs_batches).expect("Batches should match");

        let lhs_shape: Shape = lhs_batches.iter().cloned().chain([m, k]).collect();
        let rhs_shape: Shape = rhs_batches.iter().cloned().chain([k, n]).collect();
        let out_shape: Shape = out_batches.iter().cloned().chain([m, n]).collect();

        let lhs_strides = lhs_layout.to_strides(&lhs_shape);
        let rhs_strides = rhs_layout.to_strides(&rhs_shape);
        let out_strides = out_layout.to_strides(&out_shape);

        Self {
            m,
            n,
            k,
            lhs_batches,
            rhs_batches,
            out_batches,
            lhs_shape,
            rhs_shape,
            out_shape,
            lhs_strides,
            rhs_strides,
            out_strides,
            lhs_layout,
            rhs_layout,
            out_layout,
            lhs_scheme: lhs_scheme.copied(),
            rhs_scheme: rhs_scheme.copied(),
            global_dtypes,
            address_type,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_batches_preserves_zero_against_one() {
        assert_eq!(
            MatmulProblem::broadcast_batches(&[0], &[1]),
            Some(Shape::from([0]))
        );
        assert_eq!(
            MatmulProblem::broadcast_batches(&[1], &[0]),
            Some(Shape::from([0]))
        );
        assert_eq!(
            MatmulProblem::broadcast_batches(&[0], &[0]),
            Some(Shape::from([0]))
        );
        assert_eq!(MatmulProblem::broadcast_batches(&[0], &[2]), None);
    }

    #[test]
    fn broadcast_batches_right_aligns_ranks() {
        assert_eq!(
            MatmulProblem::broadcast_batches(&[2, 1], &[3]),
            Some(Shape::from([2, 3]))
        );
        assert_eq!(
            MatmulProblem::broadcast_batches(&[4], &[2, 1]),
            Some(Shape::from([2, 4]))
        );
        assert_eq!(MatmulProblem::broadcast_batches(&[2, 3], &[2, 4]), None);
    }
}
