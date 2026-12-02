use cubek_microkernel::matmul::MatmulOperand;

/// Which operands a launch reads through a stage, as against straight from global memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvStaging {
    /// The inputs are read by a stage fill and the output is written by the units' own cells,
    /// masked only where its extent needs it.
    Staged,
    /// As [`Staged`](Self::Staged), the output always masked: a cmma fragment's store writes its
    /// whole window a row at a time, adjacent rows adjacent in the buffer, so it can be neither cut
    /// short, laid with its rows innermost nor split into phases, and the fragment's cells are
    /// written under the mask, out of its units' registers or through a scratch.
    Masked,
    /// Every operand is read or written from global memory, at the widths its accesses admit.
    Direct,
}

impl ConvStaging {
    /// Whether the output is masked whatever its extent.
    pub(super) fn masks_out(self) -> bool {
        self == Self::Masked
    }

    pub(super) fn operands(self) -> &'static [MatmulOperand] {
        match self {
            Self::Staged | Self::Masked => &[MatmulOperand::Lhs, MatmulOperand::Rhs],
            Self::Direct => &MatmulOperand::ALL,
        }
    }
}
