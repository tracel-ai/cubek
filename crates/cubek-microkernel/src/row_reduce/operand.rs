use crate::row_reduce::RowReduceProgram;
use cubecl::tile::launch::VectorRequirement;

/// One of the tile operands bound by a row-reduce microkernel for vectorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowReduceOperand {
    /// Primary input rows (`[b, r, d]`).
    Input,
    /// Optional secondary input rows read by the prologue (`[b, r, d]`).
    Input1,
    /// Optional auxiliary row or broadcast tile read by the epilogue (`[d]` or `[r, d]`).
    Aux,
    /// Primary output rows (`[b, r, d]`).
    Out,
    /// Optional live side output rows capturing the held prologue value (`[b, r, d]`).
    SideOut,
}

impl RowReduceOperand {
    /// All five operand slots in declaration order.
    pub const ALL: [Self; 5] = [
        Self::Input,
        Self::Input1,
        Self::Aux,
        Self::Out,
        Self::SideOut,
    ];

    const BASE: [Self; 2] = [Self::Input, Self::Out];
    const SIDE: [Self; 3] = [Self::Input, Self::Out, Self::SideOut];
    const AUX: [Self; 3] = [Self::Input, Self::Aux, Self::Out];
    const AUX_SIDE: [Self; 4] = [Self::Input, Self::Aux, Self::Out, Self::SideOut];
    const IN1: [Self; 3] = [Self::Input, Self::Input1, Self::Out];
    const IN1_SIDE: [Self; 4] = [Self::Input, Self::Input1, Self::Out, Self::SideOut];
    const IN1_AUX: [Self; 4] = [Self::Input, Self::Input1, Self::Aux, Self::Out];

    /// Active tile operand slots for `program`, always led by [`Input`](Self::Input).
    ///
    /// # Guarantees
    ///
    /// - The returned slice is non-empty and its first element is always [`Input`](Self::Input).
    /// - Contains [`Input1`](Self::Input1) iff `program.has_second_input`, [`Aux`](Self::Aux) iff
    ///   `program.has_aux_input`, and [`SideOut`](Self::SideOut) iff `program.has_side_output`.
    pub const fn active_for(program: RowReduceProgram) -> &'static [Self] {
        match (
            program.has_second_input,
            program.has_aux_input,
            program.has_side_output,
        ) {
            (false, false, false) => &Self::BASE,
            (false, false, true) => &Self::SIDE,
            (false, true, false) => &Self::AUX,
            (false, true, true) => &Self::AUX_SIDE,
            (true, false, false) => &Self::IN1,
            (true, false, true) => &Self::IN1_SIDE,
            (true, true, false) => &Self::IN1_AUX,
            (true, true, true) => &Self::ALL,
        }
    }

    /// Vectorization requirements for reading and writing runs of `elements` contiguous elements
    /// at one shared vector width across all active operands of `program`.
    ///
    /// # Guarantees
    ///
    /// - Emits an `Access` of `elements` for every active operand, and ties each active operand's
    ///   vector width together with [`Input`](Self::Input).
    pub fn along_run(
        elements: usize,
        program: RowReduceProgram,
    ) -> impl Iterator<Item = VectorRequirement<Self>> {
        let active = Self::active_for(program);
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
    /// Value for [`RowReduceOperand::Input1`].
    pub input1: T,
    /// Value for [`RowReduceOperand::Aux`].
    pub aux: T,
    /// Value for [`RowReduceOperand::Out`].
    pub out: T,
    /// Value for [`RowReduceOperand::SideOut`].
    pub side_out: T,
}

impl<T: Copy> RowReduceOperands<T> {
    /// Value associated with `operand`.
    pub fn get(&self, operand: RowReduceOperand) -> T {
        match operand {
            RowReduceOperand::Input => self.input,
            RowReduceOperand::Input1 => self.input1,
            RowReduceOperand::Aux => self.aux,
            RowReduceOperand::Out => self.out,
            RowReduceOperand::SideOut => self.side_out,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_flag_programs() -> impl Iterator<Item = RowReduceProgram> {
        let base = RowReduceProgram::max_center_fixture();
        [false, true].into_iter().flat_map(move |has_second_input| {
            [false, true].into_iter().flat_map(move |has_aux_input| {
                [false, true]
                    .into_iter()
                    .map(move |has_side_output| RowReduceProgram {
                        has_second_input,
                        has_aux_input,
                        has_side_output,
                        ..base
                    })
            })
        })
    }

    #[test]
    fn active_for_covers_all_eight_operand_combinations() {
        for program in all_flag_programs() {
            let active = RowReduceOperand::active_for(program);
            assert_eq!(active[0], RowReduceOperand::Input);
            assert!(active.contains(&RowReduceOperand::Out));
            assert_eq!(
                active.contains(&RowReduceOperand::Input1),
                program.has_second_input
            );
            assert_eq!(
                active.contains(&RowReduceOperand::Aux),
                program.has_aux_input
            );
            assert_eq!(
                active.contains(&RowReduceOperand::SideOut),
                program.has_side_output
            );
            let expected_len = 2
                + usize::from(program.has_second_input)
                + usize::from(program.has_aux_input)
                + usize::from(program.has_side_output);
            assert_eq!(active.len(), expected_len);
        }
    }

    #[test]
    fn along_run_emits_access_and_together_requirements_for_all_active_operands() {
        for program in all_flag_programs() {
            let active_len = RowReduceOperand::active_for(program).len();
            let reqs: Vec<_> = RowReduceOperand::along_run(64, program).collect();
            assert_eq!(reqs.len(), 2 * active_len - 1);
        }
    }
}
