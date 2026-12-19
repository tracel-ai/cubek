use cubecl::tile::launch::VectorRequirement;

/// Tile operand slot bound by a map microkernel for vectorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapTileOperand {
    /// Input tile operand at index `0..MAX_MAP_INPUT_COUNT`.
    Input(u8),
    /// Output tile operand.
    Out,
}

impl MapTileOperand {
    /// Vectorization requirements for `operand_count` input tiles and one output tile reading and
    /// writing runs of `elements` contiguous elements at one shared vector width.
    ///
    /// # Assumptions
    ///
    /// - `operand_count <= MAX_MAP_INPUT_COUNT`.
    ///
    /// # Guarantees
    ///
    /// - Emits an `Access` of `elements` for every active input and the output, and ties each
    ///   active input's vector width together with the output's.
    pub fn along_run(
        operand_count: usize,
        elements: usize,
    ) -> impl Iterator<Item = VectorRequirement<Self>> {
        let input_reqs = (0..operand_count).flat_map(move |idx| {
            let operand = Self::Input(idx as u8);
            [
                VectorRequirement::Access { operand, elements },
                VectorRequirement::Together {
                    operand,
                    with: Self::Out,
                },
            ]
        });
        let out_req = core::iter::once(VectorRequirement::Access {
            operand: Self::Out,
            elements,
        });
        input_reqs.chain(out_req)
    }
}
