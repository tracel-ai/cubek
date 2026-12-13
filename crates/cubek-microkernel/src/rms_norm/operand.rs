use cubecl::tile::launch::VectorRequirement;

/// One of the operands of `out = x / sqrt(mean(x²) + eps) · weight`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RmsNormOperand {
    /// `[r, d]`: the rows normalized.
    Input,
    /// `[d]`: the scale every row is multiplied by once normalized.
    Weight,
    /// `[r, d]`.
    Out,
}

impl RmsNormOperand {
    /// The three operands, in the order this kind names them.
    pub const ALL: [Self; 3] = [Self::Input, Self::Weight, Self::Out];

    /// What every microkernel of this kind requires of the operands, each reading and writing a
    /// run of `elements` of the row one line of each at a time.
    ///
    /// # Guarantees
    ///
    /// - An access of `elements` for each operand, and the weight and the output together with
    ///   the input: the three share one width, and it divides the run.
    pub fn along_run(elements: usize) -> impl Iterator<Item = VectorRequirement<Self>> {
        let accesses = Self::ALL.map(|operand| VectorRequirement::Access { operand, elements });
        let together = [Self::Weight, Self::Out].map(|with| VectorRequirement::Together {
            operand: Self::Input,
            with,
        });
        accesses.into_iter().chain(together)
    }
}

/// One value per operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RmsNormOperands<T> {
    pub input: T,
    pub weight: T,
    pub out: T,
}

impl<T: Copy> RmsNormOperands<T> {
    /// The value `operand` holds.
    pub fn get(&self, operand: RmsNormOperand) -> T {
        match operand {
            RmsNormOperand::Input => self.input,
            RmsNormOperand::Weight => self.weight,
            RmsNormOperand::Out => self.out,
        }
    }
}
