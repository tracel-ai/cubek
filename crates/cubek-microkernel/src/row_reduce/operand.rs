use crate::row_reduce::held_row::window_optional;
use crate::row_reduce::{MAX_ROW_REDUCE_AUX_COUNT, RowReduceProgram};
use cubecl::std::tensor::layout::Coords1d;
use cubecl::tile::kind::Masked;
use cubecl::tile::launch::VectorRequirement;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, cube, prelude::*};

/// One of the tile operands bound by a row-reduce microkernel for vectorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowReduceOperand {
    /// Primary input rows (`[b, r, d]`).
    Input,
    /// Optional secondary input rows read by the prologue (`[b, r, d]`).
    Input1,
    /// Optional auxiliary row or broadcast tile at index `0..MAX_ROW_REDUCE_AUX_COUNT` read by
    /// the epilogue (`[d]`, `[r, d]`, `[b, d]`, or `[b, r, d]`).
    Aux(u8),
    /// Primary output rows (`[b, r, d]`).
    Out,
    /// Optional live side output rows capturing the held prologue value (`[b, r, d]`).
    SideOut,
}

impl RowReduceOperand {
    /// All operand slots in declaration order.
    pub const ALL: [Self; 8] = [
        Self::Input,
        Self::Input1,
        Self::Aux(0),
        Self::Aux(1),
        Self::Aux(2),
        Self::Aux(3),
        Self::Out,
        Self::SideOut,
    ];

    /// Active tile operand slots for `program`, always led by [`Input`](Self::Input).
    ///
    /// # Guarantees
    ///
    /// - The returned iterator is non-empty and its first element is always [`Input`](Self::Input).
    /// - Yields [`Input1`](Self::Input1) iff `program.has_second_input`,
    ///   `Aux(0..program.aux_input_count.min(MAX_ROW_REDUCE_AUX_COUNT))`, [`Out`](Self::Out), and
    ///   [`SideOut`](Self::SideOut) iff `program.has_side_output`.
    pub fn active_for(program: RowReduceProgram) -> impl Iterator<Item = Self> {
        let aux_count = program.aux_input_count.min(MAX_ROW_REDUCE_AUX_COUNT);
        core::iter::once(Self::Input)
            .chain(program.has_second_input.then_some(Self::Input1))
            .chain((0..aux_count).map(|i| Self::Aux(i as u8)))
            .chain(core::iter::once(Self::Out))
            .chain(program.has_side_output.then_some(Self::SideOut))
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
        let accesses = Self::active_for(program)
            .map(move |operand| VectorRequirement::Access { operand, elements });
        let together = Self::active_for(program)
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
    /// Values for [`RowReduceOperand::Aux`] slots `0..MAX_ROW_REDUCE_AUX_COUNT`.
    pub aux: [T; MAX_ROW_REDUCE_AUX_COUNT],
    /// Value for [`RowReduceOperand::Out`].
    pub out: T,
    /// Value for [`RowReduceOperand::SideOut`].
    pub side_out: T,
}

impl<T: Copy> RowReduceOperands<T> {
    /// Value associated with `operand`.
    ///
    /// # Assumptions
    ///
    /// - For [`RowReduceOperand::Aux`], the slot index lies in `0..MAX_ROW_REDUCE_AUX_COUNT`.
    ///
    /// # Panics
    ///
    /// Panics if `operand` is `Aux(i)` with `usize::from(i) >= MAX_ROW_REDUCE_AUX_COUNT`,
    /// violating `# Assumptions`.
    pub fn get(&self, operand: RowReduceOperand) -> T {
        match operand {
            RowReduceOperand::Input => self.input,
            RowReduceOperand::Input1 => self.input1,
            RowReduceOperand::Aux(i) => self.aux[usize::from(i)],
            RowReduceOperand::Out => self.out,
            RowReduceOperand::SideOut => self.side_out,
        }
    }
}

/// Optional auxiliary tile slots (`aux0..aux3`) read by a row-reduce epilogue, compiling away
/// absent slots via [`ComptimeOption`].
///
/// # Assumptions
///
/// - Slots `0..program.aux_input_count` are `ComptimeOption::Some` and bind at the primary
///   input's vector width.
///
/// # Guarantees
///
/// - Absent slots emit no runtime bindings or address arithmetic.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct RowReduceAuxTiles {
    /// Auxiliary tile slot 0.
    pub aux0: ComptimeOption<Tile>,
    /// Auxiliary tile slot 1.
    pub aux1: ComptimeOption<Tile>,
    /// Auxiliary tile slot 2.
    pub aux2: ComptimeOption<Tile>,
    /// Auxiliary tile slot 3.
    pub aux3: ComptimeOption<Tile>,
}

#[cube]
impl RowReduceAuxTiles {
    /// Constructs an auxiliary tile bundle with every slot absent.
    pub fn empty() -> Self {
        RowReduceAuxTiles {
            aux0: ComptimeOption::new_None(),
            aux1: ComptimeOption::new_None(),
            aux2: ComptimeOption::new_None(),
            aux3: ComptimeOption::new_None(),
        }
    }

    /// Windows every present auxiliary tile onto `region`.
    pub fn window(&self, region: &Region) -> Self {
        RowReduceAuxTiles {
            aux0: window_optional(&self.aux0, region),
            aux1: window_optional(&self.aux1, region),
            aux2: window_optional(&self.aux2, region),
            aux3: window_optional(&self.aux3, region),
        }
    }
}

#[cube]
impl RowReduceAuxTiles {
    /// Hoists flat masked readers for the active `0..count` auxiliary tiles.
    ///
    /// # Assumptions
    ///
    /// - `count <= MAX_ROW_REDUCE_AUX_COUNT` and slots `0..count` are `ComptimeOption::Some`.
    pub(crate) fn flat_sequence<E: Float, N: Size>(
        &self,
        #[comptime] count: usize,
    ) -> Sequence<Masked<'_, Vector<E, N>, Coords1d>> {
        comptime!(assert!(
            count <= MAX_ROW_REDUCE_AUX_COUNT,
            "RowReduceAuxTiles::flat_sequence: count ({count}) must be <= {MAX_ROW_REDUCE_AUX_COUNT}",
        ));
        let mut flats = Sequence::<Masked<'_, Vector<E, N>, Coords1d>>::new();
        #[unroll]
        for idx in 0..count {
            flats.push(select_aux_tile(self, idx).flat::<E, N>());
        }
        flats
    }
}

#[cube]
fn select_aux_tile(aux: &RowReduceAuxTiles, #[comptime] idx: usize) -> &Tile {
    match idx {
        0usize => unwrap_aux_tile(&aux.aux0),
        1usize => unwrap_aux_tile(&aux.aux1),
        2usize => unwrap_aux_tile(&aux.aux2),
        _ => unwrap_aux_tile(&aux.aux3),
    }
}

#[cube]
fn unwrap_aux_tile(tile: &ComptimeOption<Tile>) -> &Tile {
    tile.as_ref()
        .unwrap_or_else(|| comptime!(panic!("RowReduceProgram referenced an absent aux tile")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_flag_programs() -> impl Iterator<Item = RowReduceProgram> {
        let base = RowReduceProgram::max_center_fixture();
        [false, true].into_iter().flat_map(move |has_second_input| {
            (0..=MAX_ROW_REDUCE_AUX_COUNT).flat_map(move |aux_input_count| {
                [false, true]
                    .into_iter()
                    .map(move |has_side_output| RowReduceProgram {
                        has_second_input,
                        aux_input_count,
                        has_side_output,
                        ..base
                    })
            })
        })
    }

    #[test]
    fn active_for_covers_all_operand_combinations() {
        for program in all_flag_programs() {
            let active: Vec<_> = RowReduceOperand::active_for(program).collect();
            assert_eq!(active[0], RowReduceOperand::Input);
            assert!(active.contains(&RowReduceOperand::Out));
            assert_eq!(
                active.contains(&RowReduceOperand::Input1),
                program.has_second_input
            );
            for i in 0..MAX_ROW_REDUCE_AUX_COUNT {
                assert_eq!(
                    active.contains(&RowReduceOperand::Aux(i as u8)),
                    i < program.aux_input_count
                );
            }
            assert_eq!(
                active.contains(&RowReduceOperand::SideOut),
                program.has_side_output
            );
            let expected_len = 2
                + usize::from(program.has_second_input)
                + program.aux_input_count
                + usize::from(program.has_side_output);
            assert_eq!(active.len(), expected_len);
        }
    }

    #[test]
    fn along_run_emits_access_and_together_requirements_for_all_active_operands() {
        for program in all_flag_programs() {
            let active_len = RowReduceOperand::active_for(program).count();
            let reqs: Vec<_> = RowReduceOperand::along_run(64, program).collect();
            assert_eq!(reqs.len(), 2 * active_len - 1);
        }
    }
}
