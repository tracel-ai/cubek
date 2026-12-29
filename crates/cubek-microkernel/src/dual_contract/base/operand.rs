use crate::dual_contract::{D, DV, S};
use crate::matmul::MatmulOperand;
use cubecl::tile::Dimension;
use cubecl::tile::launch::Vectorization;
use cubek_std::layout::BindingOrder;
use cubek_std::microkernel::Microkernel;

/// One of the operands of `out = softmax(lhs · rhs0ᵀ · scale) · rhs1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DualContractOperand {
    /// `[b, kv, g, q, d]`: grouped row operand paired with each step group.
    Lhs,
    /// `[b, kv, s, d]`, or `[b, kv, d, s]` where a microkernel reads steps along `s`.
    Rhs0,
    /// `[b, kv, s, dv]`.
    Rhs1,
    /// `[b, kv, g, q, dv]`.
    Out,
}

impl DualContractOperand {
    /// The four operands in canonical order.
    pub const ALL: [Self; 4] = [Self::Lhs, Self::Rhs0, Self::Rhs1, Self::Out];

    /// The line orientation this operand is bound in under `order`.
    pub fn lines(self, order: CacheOrder) -> CacheLines {
        match self {
            Self::Rhs0 => order.rhs0,
            Self::Rhs1 => order.rhs1,
            Self::Lhs | Self::Out => CacheLines::AsStored,
        }
    }

    /// The innermost dimension this operand is bound along under `order`.
    pub fn innermost(self, order: CacheOrder) -> Dimension {
        let stored = match self {
            Self::Lhs | Self::Rhs0 => D,
            Self::Rhs1 | Self::Out => DV,
        };
        match self.lines(order) {
            CacheLines::AsStored => stored,
            CacheLines::AlongSteps => S,
        }
    }
}

impl DualContractOperand {
    /// Restates the first contraction's (`lhs · rhs0ᵀ`) vectorization requirements on `Lhs` and
    /// `Rhs0`.
    pub(crate) fn restate_score<Score>(score: &Score, vectorization: &mut Vectorization<Self>)
    where
        Score: Microkernel<Operand = MatmulOperand, CubeSpace = ()>,
    {
        let mut reads = Vectorization::new();
        score.vectorize(&(), &mut reads);
        vectorization.restate(reads, Self::of_score);
    }

    /// Restates both contractions' vectorization requirements onto `Lhs`, `Rhs0`, `Rhs1`, and
    /// `Out`.
    pub(crate) fn restate_products<Score, Value>(
        score: &Score,
        value: &Value,
        vectorization: &mut Vectorization<Self>,
    ) where
        Score: Microkernel<Operand = MatmulOperand, CubeSpace = ()>,
        Value: Microkernel<Operand = MatmulOperand, CubeSpace = ()>,
    {
        Self::restate_score(score, vectorization);
        let mut reads = Vectorization::new();
        value.vectorize(&(), &mut reads);
        vectorization.restate(reads, Self::of_value);
    }

    fn of_score(operand: MatmulOperand) -> Option<Self> {
        match operand {
            MatmulOperand::Lhs => Some(Self::Lhs),
            MatmulOperand::Rhs => Some(Self::Rhs0),
            MatmulOperand::Out => None,
        }
    }

    fn of_value(operand: MatmulOperand) -> Option<Self> {
        match operand {
            MatmulOperand::Lhs => None,
            MatmulOperand::Rhs => Some(Self::Rhs1),
            MatmulOperand::Out => Some(Self::Out),
        }
    }
}

/// Which dimension the vector lines of a step-indexed operand run along when bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheLines {
    /// Contiguous stored dimension (`D` for `Rhs0`, `DV` for `Rhs1`).
    AsStored,
    /// Along the step axis `S` (strided over the stored buffer).
    AlongSteps,
}

impl From<BindingOrder> for CacheLines {
    fn from(order: BindingOrder) -> Self {
        match order {
            BindingOrder::InBufferOrder => Self::AsStored,
            BindingOrder::Stated => Self::AlongSteps,
        }
    }
}

/// Vector line orientation of both step-indexed operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheOrder {
    pub rhs0: CacheLines,
    pub rhs1: CacheLines,
}

impl CacheOrder {
    /// Both step-indexed operands bound along their stored contiguous dimensions.
    pub const AS_STORED: Self = Self {
        rhs0: CacheLines::AsStored,
        rhs1: CacheLines::AsStored,
    };
}

/// One value per [`DualContractOperand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DualContractOperands<T> {
    pub lhs: T,
    pub rhs0: T,
    pub rhs1: T,
    pub out: T,
}

impl<T: Copy> DualContractOperands<T> {
    /// Returns the value held for `operand`.
    pub fn get(&self, operand: DualContractOperand) -> T {
        match operand {
            DualContractOperand::Lhs => self.lhs,
            DualContractOperand::Rhs0 => self.rhs0,
            DualContractOperand::Rhs1 => self.rhs1,
            DualContractOperand::Out => self.out,
        }
    }

    /// Maps each operand and its value through `f`.
    pub fn map<U>(&self, f: impl Fn(DualContractOperand, T) -> U) -> DualContractOperands<U> {
        DualContractOperands {
            lhs: f(DualContractOperand::Lhs, self.lhs),
            rhs0: f(DualContractOperand::Rhs0, self.rhs0),
            rhs1: f(DualContractOperand::Rhs1, self.rhs1),
            out: f(DualContractOperand::Out, self.out),
        }
    }
}
