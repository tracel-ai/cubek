use cubecl::tile::launch::VectorRequirement;

/// One of the tile operands bound by a row-reduce microkernel for vectorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowReduceOperand {
    /// Primary input rows (`[b, r, d]`).
    Input,
    /// Optional auxiliary row or broadcast tile read by the epilogue (`[d]` or `[r, d]`).
    Aux,
    /// Output rows (`[b, r, d]`).
    Out,
}

impl RowReduceOperand {
    /// All three operand slots in declaration order.
    pub const ALL: [Self; 3] = [Self::Input, Self::Aux, Self::Out];

    /// Input and output operand slots when no auxiliary tile is bound.
    pub const WITHOUT_AUX: [Self; 2] = [Self::Input, Self::Out];

    /// Active operand slots for a program whose auxiliary tile presence is `has_aux`.
    pub const fn active_with_aux(has_aux: bool) -> &'static [Self] {
        match has_aux {
            true => &Self::ALL,
            false => &Self::WITHOUT_AUX,
        }
    }

    /// Vectorization requirements for reading and writing runs of `elements` contiguous elements
    /// at one shared vector width across all active operands.
    ///
    /// # Guarantees
    ///
    /// - Emits an `Access` of `elements` for every active operand, and ties each active operand's
    ///   vector width together with [`Input`](Self::Input).
    pub fn along_run(
        elements: usize,
        has_aux: bool,
    ) -> impl Iterator<Item = VectorRequirement<Self>> {
        let active = Self::active_with_aux(has_aux);
        let accesses = active
            .iter()
            .copied()
            .map(move |operand| VectorRequirement::Access { operand, elements });
        let together = active
            .iter()
            .copied()
            .skip(1)
            .map(|with| VectorRequirement::Together {
                operand: Self::Input,
                with,
            });
        accesses.chain(together)
    }
}

/// One value per row-reduce operand slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowReduceOperands<T> {
    /// Value for [`RowReduceOperand::Input`].
    pub input: T,
    /// Value for [`RowReduceOperand::Aux`].
    pub aux: T,
    /// Value for [`RowReduceOperand::Out`].
    pub out: T,
}

impl<T: Copy> RowReduceOperands<T> {
    /// Value associated with `operand`.
    pub fn get(&self, operand: RowReduceOperand) -> T {
        match operand {
            RowReduceOperand::Input => self.input,
            RowReduceOperand::Aux => self.aux,
            RowReduceOperand::Out => self.out,
        }
    }
}
