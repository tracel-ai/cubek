use std::cmp::max;

use crate::definition::{MatmulGlobalElems, MatmulSetupError};
use cubecl::{
    prelude::*,
    quant::scheme::QuantScheme,
    zspace::{Shape, Strides},
};
use cubek_std::{MatmulProblemSize, MatrixLayout, StageIdent, config::MatmulConfig};
use serde::{Deserialize, Serialize};

/// Whether the launch feeds an accumulator operand alongside lhs and rhs.
///
/// A present accumulator is read into the registers before the k-loop, through
/// a stage of its own that the cube allocates on top of the operand and output
/// stages. Nothing else in the problem says it is there, so a blueprint chosen
/// without this lands on a launch that requests more shared memory than the
/// blueprint was checked against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccumulatorOperand {
    /// The launch reads no accumulator: `out = lhs @ rhs`.
    Absent,
    /// The launch reads an accumulator: `out = lhs @ rhs + acc`.
    Present,
}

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

    /// Whether automatic F32-to-TF32 conversion is allowed for this operation.
    /// Constructors use the process's matmul defaults unless an explicit
    /// configuration is supplied to [`Self::from_parameters_with_config`].
    pub allow_tf32: bool,

    /// Address type, defined by the max of each handle's `required_address_type`
    pub address_type: AddressType,

    /// Whether the launch reads an accumulator operand. All constructors leave
    /// it [`Absent`](AccumulatorOperand::Absent); a caller that passes one says
    /// so, so the shared-memory budget charges its stage.
    pub accumulator: AccumulatorOperand,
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
            .map(|(l, r)| {
                if l == r {
                    Some(l)
                } else if l == 1 {
                    Some(r)
                } else if r == 1 {
                    Some(l)
                } else {
                    None
                }
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_shapes_and_strides(
        lhs_shape: Shape,
        rhs_shape: Shape,
        out_shape: Shape,
        lhs_strides: Strides,
        rhs_strides: Strides,
        out_strides: Strides,
        global_dtypes: MatmulGlobalElems,
        address_type: AddressType,
        lhs_scheme: Option<&QuantScheme>,
        rhs_scheme: Option<&QuantScheme>,
    ) -> Result<Self, MatmulSetupError> {
        let lhs_layout =
            MatrixLayout::from_shape_and_strides(&lhs_shape, &lhs_strides, lhs_scheme)?;
        let rhs_layout =
            MatrixLayout::from_shape_and_strides(&rhs_shape, &rhs_strides, rhs_scheme)?;
        let out_layout = MatrixLayout::from_shape_and_strides(&out_shape, &out_strides, None)?;

        Ok(Self {
            // Each extent read off the rank of the shape it belongs to, which
            // is what the batch lines below already do. Taking one rank from
            // the *output* and indexing the operands with it is the same
            // number only while every rank agrees, and out of bounds when they
            // do not: a folded projection contracts a rank-2 `[rows, k]` and
            // reshapes the product to `[batch, seq, n]`, so `lhs_shape[2]` of a
            // length-2 shape is the panic rather than the wrong answer.
            m: lhs_shape[lhs_shape.len() - 2],
            n: rhs_shape[rhs_shape.len() - 1],
            k: lhs_shape[lhs_shape.len() - 1],
            lhs_batches: lhs_shape[..lhs_shape.len() - 2].into(),
            rhs_batches: rhs_shape[..rhs_shape.len() - 2].into(),
            out_batches: out_shape[..out_shape.len() - 2].into(),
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
            allow_tf32: MatmulConfig::get().allow_tf32,
            address_type,
            accumulator: AccumulatorOperand::Absent,
        })
    }

    /// Constructs a problem using the process's matmul configuration.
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
        Self::from_parameters_with_config(
            m,
            n,
            k,
            lhs_batches,
            rhs_batches,
            lhs_layout,
            rhs_layout,
            out_layout,
            lhs_scheme,
            rhs_scheme,
            global_dtypes,
            address_type,
            *MatmulConfig::get(),
        )
    }

    /// Constructs a problem with explicit configuration without reading or
    /// initializing the process's matmul configuration.
    ///
    /// Operations that reuse matmul routines, such as convolution, can supply
    /// their own precision permission independently of the matmul defaults.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parameters_with_config(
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
        config: MatmulConfig,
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
            allow_tf32: config.allow_tf32,
            address_type,
            accumulator: AccumulatorOperand::Absent,
        }
    }

    /// Returns the total number of batches of the output
    pub fn num_batches(&self) -> usize {
        self.out_batches.iter().product()
    }
}

#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize)]
/// Interpretation of matrix multiplication based on input shapes.
pub enum MatmulKind {
    /// (M, K) @ (K, N) → (M, N), with M, K, N > 1
    General,

    /// (M, K) @ (K, 1) → (M, 1)
    MatVec,

    /// (1, K) @ (K, N) → (1, N)
    VecMat,

    /// (1, 1) @ (1, N) → (1, N)
    ScalarVec,

    /// (M, 1) @ (1, 1) → (M, 1)
    VecScalar,

    /// (1, K) @ (K, 1) → (1, 1)
    InnerProduct,

    /// (M, 1) @ (1, N) → (M, N)
    OuterProduct,

    /// (1, 1) @ (1, 1) → (1, 1)
    ScalarProduct,
}

impl From<MatmulProblemSize> for MatmulKind {
    fn from(matmul_size: MatmulProblemSize) -> Self {
        enum DimKind {
            Scalar,
            Vector,
        }

        impl From<u32> for DimKind {
            fn from(x: u32) -> Self {
                match x {
                    1 => DimKind::Scalar,
                    _ => DimKind::Vector,
                }
            }
        }

        use DimKind::*;
        match (
            matmul_size.m().into(),
            matmul_size.n().into(),
            matmul_size.k().into(),
        ) {
            (Scalar, Scalar, Scalar) => MatmulKind::ScalarProduct,
            (Scalar, Scalar, Vector) => MatmulKind::InnerProduct,
            (Scalar, Vector, Scalar) => MatmulKind::ScalarVec,
            (Scalar, Vector, Vector) => MatmulKind::VecMat,
            (Vector, Scalar, Scalar) => MatmulKind::VecScalar,
            (Vector, Scalar, Vector) => MatmulKind::MatVec,
            (Vector, Vector, Scalar) => MatmulKind::OuterProduct,
            (Vector, Vector, Vector) => MatmulKind::General,
        }
    }
}

impl From<MatmulProblem> for MatmulProblemSize {
    fn from(problem: MatmulProblem) -> Self {
        MatmulProblemSize::new(problem.m as u32, problem.n as u32, problem.k as u32)
    }
}

impl From<MatmulProblem> for MatmulKind {
    fn from(problem: MatmulProblem) -> Self {
        MatmulProblemSize::new(problem.m as u32, problem.n as u32, problem.k as u32).into()
    }
}

impl From<&MatmulProblem> for MatmulKind {
    fn from(problem: &MatmulProblem) -> Self {
        MatmulProblemSize::new(problem.m as u32, problem.n as u32, problem.k as u32).into()
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
/// Identifier for all three tensors in a matmul
///
/// Useful to specialize some functions depending on the tensor
pub enum MatmulIdent {
    Lhs,
    Rhs,
    Out,
}

impl MatmulIdent {
    /// Equivalent to into, but type inference works better within Cube functions
    pub fn into_stage(self) -> StageIdent {
        self.into()
    }
}

impl From<MatmulIdent> for StageIdent {
    fn from(matmul_ident: MatmulIdent) -> Self {
        match matmul_ident {
            MatmulIdent::Lhs => StageIdent::Lhs,
            MatmulIdent::Rhs => StageIdent::Rhs,
            MatmulIdent::Out => StageIdent::Acc,
        }
    }
}

impl From<StageIdent> for MatmulIdent {
    fn from(matmul_ident: StageIdent) -> Self {
        match matmul_ident {
            StageIdent::Lhs => MatmulIdent::Lhs,
            StageIdent::Rhs => MatmulIdent::Rhs,
            StageIdent::Acc => MatmulIdent::Out,
            StageIdent::Out => MatmulIdent::Out,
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
