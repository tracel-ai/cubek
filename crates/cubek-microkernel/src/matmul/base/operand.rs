use crate::matmul::{MatmulDim, MatmulDimensions};
use cubecl::ir::FloatKind;
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::StagedOperands;
use cubecl::tile::{BaseRegion, Dimension, Space, Tile, VectorRegion};
use cubecl::{self as cubecl, cube, ir::ElemType, prelude::*};
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::Operand;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::{Hardware, Instructions, block_scaled_mma};

/// What a launch of this kind declines whatever the routine: a packed input a read of which
/// straddles two scale tiles, or an `n` or a `k` that the [vector
/// region](cubecl::tile::VectorRegion) does not divide.
pub const MATMUL_READS_UNCLOSED: Decline = Decline::ShapeUnserved {
    why: "the packed routines read packed inputs whose reads sit inside one scale tile, and whose \
          n and k are whole reads: the least box every load of the inputs' values and of their \
          scales fills whole",
};

/// What a product of two packed inputs declines where a read of one along `K` splits a word of
/// the other: the two are contracted a read at a time.
pub const MATMUL_PACKED_READS_SPLIT: Decline = Decline::FormatUnserved {
    why: "two packed inputs are contracted a read along k at a time, and a read of one splits a \
          word of the other",
};

/// One of the three operands of `out = lhs · rhs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulOperand {
    /// `[.., m, k]`.
    Lhs,
    /// `[.., k, n]`.
    Rhs,
    /// `[.., m, n]`.
    Out,
}

impl MatmulOperand {
    pub const ALL: [Self; 3] = [Self::Lhs, Self::Rhs, Self::Out];

    /// The product's two inputs.
    pub const INPUTS: [Self; 2] = [Self::Lhs, Self::Rhs];

    /// The dimensions the product names it by, in that order: `[m, k]`, `[k, n]` or `[m, n]`.
    pub fn dims(self) -> [MatmulDim; 2] {
        match self {
            Self::Lhs => [MatmulDim::M, MatmulDim::K],
            Self::Rhs => [MatmulDim::K, MatmulDim::N],
            Self::Out => [MatmulDim::M, MatmulDim::N],
        }
    }

    /// The inputs `staged` names.
    pub fn staged(staged: StagedOperands) -> impl Iterator<Item = Self> {
        Self::INPUTS
            .into_iter()
            .filter(move |operand| operand.staged_by(staged))
    }

    /// Whether a walk staging the inputs `staged` names stages it.
    pub fn staged_by(self, staged: StagedOperands) -> bool {
        match self {
            Self::Lhs => staged.lhs(),
            Self::Rhs => staged.rhs(),
            Self::Out => false,
        }
    }

    /// The dimension it is bound innermost along in `order`: the one its lines run along, the
    /// last the product names it by, or the first where it is bound as its buffer steps.
    pub fn innermost(self, order: BindingOrder) -> MatmulDim {
        let [outer, inner] = self.dims();
        match order {
            BindingOrder::Stated => inner,
            BindingOrder::InBufferOrder => outer,
        }
    }

    /// The dimensions the product names it by, in that order.
    pub fn dimensions(self) -> [Dimension; 2] {
        self.dims().map(|dim| MatmulDimensions::MNK.of(dim))
    }

    /// The region a load stores this input in on `hw`: the input read as `operand`, its values
    /// `values`, against the other input at `contracted`, the element the product is contracted
    /// at, under the largest instruction `hw` offers to contract it, its stages filled by the TMA
    /// engine where `hw` has one. The decode routines take no instruction, and their vector region
    /// divides this one, so one stored tile serves both.
    ///
    /// Packed codes on a device that contracts them as stored, under a block-scaled instruction
    /// that reads them for this input at their block along `k`, take the largest such instruction:
    /// NVFP4's `128 × 8`. Under an `8 × 8 × 8` instruction NVFP4 against an `f16` input takes
    /// `64 × 8`, and a float input `8 × 8`. `None` on a device that offers no instruction to
    /// contract it: there a tile would feed no fragment, and the input stays as it was laid down.
    pub fn stored_region(
        self,
        hw: &Hardware,
        operand: Operand,
        values: ElemType,
        contracted: ElemType,
    ) -> Option<BaseRegion> {
        let f32 = ElemType::Float(FloatKind::F32);
        let block_scaled = operand.scale(K).and_then(|block| {
            block_scaled_mma(hw)
                .filter(|instruction| {
                    instruction.shape.cd_type == f32
                        && instruction.holds(self == Self::Lhs, values, block)
                })
                .map(|instruction| instruction.shape)
                .largest()
        });
        let shape = match block_scaled {
            Some(shape) => Some(shape),
            None => hw
                .properties
                .features
                .matmul
                .cmma
                .iter()
                .copied()
                .for_triple(contracted, contracted, f32)
                .largest(),
        }?;
        let operands = MatmulOperands::all(Operand::plain()).with(self, operand);
        let elements = MatmulOperands::all(contracted).with(self, values);
        let region = BaseRegion::new(
            &operands.vector_region(hw, &elements),
            Space::new(&[
                (M, shape.m as usize),
                (N, shape.n as usize),
                (K, shape.k as usize),
            ]),
        );
        Some(match hw.bulk_tensor_copy() {
            true => region.divided_by(operand.tma_row(values)),
            false => region,
        })
    }
}

/// One value per operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct MatmulOperands<T> {
    pub lhs: T,
    pub rhs: T,
    pub out: T,
}

impl<T> MatmulOperands<T> {
    /// The value of `operand`, where `T` is not `Copy`.
    pub fn get_ref(&self, operand: MatmulOperand) -> &T {
        match operand {
            MatmulOperand::Lhs => &self.lhs,
            MatmulOperand::Rhs => &self.rhs,
            MatmulOperand::Out => &self.out,
        }
    }
}

impl<T: Copy> MatmulOperands<T> {
    /// `value` for every operand.
    pub fn all(value: T) -> Self {
        Self {
            lhs: value,
            rhs: value,
            out: value,
        }
    }

    pub fn get(&self, operand: MatmulOperand) -> T {
        *self.get_ref(operand)
    }

    /// These values with `operand`'s replaced by `value`.
    pub fn with(self, operand: MatmulOperand, value: T) -> Self {
        self.map(|other, current| if other == operand { value } else { current })
    }

    /// A value per operand, computed from each operand and its value here.
    pub fn map<U>(&self, f: impl Fn(MatmulOperand, T) -> U) -> MatmulOperands<U> {
        MatmulOperands {
            lhs: f(MatmulOperand::Lhs, self.lhs),
            rhs: f(MatmulOperand::Rhs, self.rhs),
            out: f(MatmulOperand::Out, self.out),
        }
    }
}

impl MatmulOperands<Operand> {
    /// The vector region of a product of inputs read so and loaded at `elements` on `hw`: each
    /// packed input's read and its scales' as its operand states them, and each float input one
    /// of the device's loads along the dimension the other input's reads run along where it has
    /// that dimension, one value where it does not and each of its values meets a whole line of
    /// the other.
    ///
    /// NVFP4 in tile order against an `f16` input on a device of 128-bit loads: the `f16` input
    /// loaded eight of `k` at a time, a word of four scales covering sixty-four of `k`, and the
    /// values two words, one block, down `k` a read: one column by sixty-four of `k`.
    ///
    /// # Assumptions
    ///
    /// - Each input's operand states its reads over the product's dimensions it names, `M` and `K`
    ///   for the lhs, `K` and `N` for the rhs.
    pub fn vector_region(
        &self,
        hw: &Hardware,
        elements: &MatmulOperands<ElemType>,
    ) -> VectorRegion {
        let [first, second] = MatmulOperand::INPUTS;
        let mut vector_tiles = Vec::new();
        for (input, other) in [(first, second), (second, first)] {
            let operand = self.get(input);
            let lined = self.get(other).lined();
            match operand.scaled_along() {
                Some(_) => vector_tiles.extend(
                    [operand.read_space()]
                        .into_iter()
                        .chain(operand.scale_read_space()),
                ),
                None if input.dimensions().contains(&lined) => {
                    vector_tiles.push(Space::new(&[(lined, hw.load_values(elements.get(input)))]))
                }
                None => {}
            }
        }
        VectorRegion::new(vector_tiles)
    }

    /// Whether a product of `n` columns and `k` deep, its inputs read so and loaded at `elements`,
    /// is whole reads along both, each read of a packed input either inside one scale tile or
    /// spanning whole scale tiles, and two packed inputs' reads along `K` whole words of each
    /// other.
    ///
    /// # Assumptions
    ///
    /// - Each input's operand states its reads over the product's dimensions it names, `M` and `K`
    ///   for the lhs, `K` and `N` for the rhs.
    ///
    /// # Errors
    ///
    /// [`MATMUL_READS_UNCLOSED`], and [`MATMUL_PACKED_READS_SPLIT`].
    pub fn check_reads(
        &self,
        hw: &Hardware,
        elements: &MatmulOperands<ElemType>,
        n: usize,
        k: usize,
    ) -> Result<(), Decline> {
        let straddles = MatmulOperand::INPUTS.into_iter().any(|input| {
            let operand = self.get(input);
            let lined = operand.lined();
            let read = operand.read(lined);
            operand
                .scale(lined)
                .is_some_and(|tile| !(tile.is_multiple_of(read) || read.is_multiple_of(tile)))
        });
        let vectors = self.vector_region(hw, elements);
        let closes = n.is_multiple_of(vectors.along(N)) && k.is_multiple_of(vectors.along(K));
        if !closes || straddles {
            return Err(MATMUL_READS_UNCLOSED);
        }
        let [first, second] = MatmulOperand::INPUTS.map(|input| self.get(input));
        let both_packed = first.scaled_along().is_some() && second.scaled_along().is_some();
        let [short, long] = [
            first.read(K).min(second.read(K)),
            first.read(K).max(second.read(K)),
        ];
        match both_packed && !long.is_multiple_of(short) {
            true => Err(MATMUL_PACKED_READS_SPLIT),
            false => Ok(()),
        }
    }
}

impl MatmulOperands<BindingOrder> {
    /// The dimension `operand` is bound innermost along, in the order it is bound in.
    pub fn innermost(&self, operand: MatmulOperand) -> MatmulDim {
        operand.innermost(self.get(operand))
    }
}

/// How a matmul microkernel's leaves read an operand they are handed: as it is bound, or, for a
/// packed operand, dequantized at the element its leaves contract.
///
/// A packed operand read as bound decodes at `f32`. A product contracting at another element
/// names it here, where the kernel is built: each leaf then dequantizes its window of the operand
/// into the fragments it contracts, and a stage the fill decodes holds that element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulRead {
    /// As bound: a float operand as it is, a packed one decoded at `f32`.
    AsBound,
    /// Dequantized at this element.
    Dequantized(ElemType),
}

impl MatmulOperands<MatmulRead> {
    /// Every operand read as bound.
    pub const AS_BOUND: Self = Self {
        lhs: MatmulRead::AsBound,
        rhs: MatmulRead::AsBound,
        out: MatmulRead::AsBound,
    };

    /// Both inputs read at `element`, the output as bound.
    pub fn inputs_at(element: ElemType) -> Self {
        Self {
            lhs: MatmulRead::Dequantized(element),
            rhs: MatmulRead::Dequantized(element),
            out: MatmulRead::AsBound,
        }
    }
}

impl MatmulOperands<MatmulRead> {
    /// The common element of inputs decoded by the stage fill, or `None` if both are read as bound.
    pub(crate) fn decoded_stage(&self) -> Option<ElemType> {
        self.lhs.staged().or(self.rhs.staged())
    }
}

impl MatmulRead {
    /// The element a stage of the operand decoded by its fill holds: `f32` where `None`.
    pub fn staged(self) -> Option<ElemType> {
        match self {
            Self::AsBound => None,
            Self::Dequantized(element) => Some(element),
        }
    }
}

#[cube]
impl MatmulRead {
    /// `operand`, a leaf's window of it, as the leaf `sum` contracts it read as `read` says.
    pub fn leaf(sum: &Tile, operand: &Tile, #[comptime] read: MatmulRead) -> Tile {
        match read {
            MatmulRead::AsBound => operand.clone(),
            MatmulRead::Dequantized(element) => sum.dequantized(operand, element),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{MatmulOperand, MatmulOperands};
    use cubecl::features::{MmaConfig, Tma};
    use cubecl::ir::ElemType;
    use cubecl::ir::{FloatKind, OpaqueType, UIntKind};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubecl::tile::stage::StagedOperands;
    use cubecl::tile::{BaseRegion, Dimension, Space, VectorRegion};
    use cubek_std::Hardware;
    use cubek_std::devices;
    use cubek_std::layout::stored::Operand;
    use cubek_std::layout::tile_order;
    use cubek_std::matmul_dimensions::{K, M, N};

    #[test]
    fn staging_the_rhs_leaves_the_lhs_where_it_lies() {
        assert!(!MatmulOperand::Lhs.staged_by(StagedOperands::Rhs));
    }

    #[test]
    fn the_output_is_never_staged_as_an_input() {
        assert!(!MatmulOperand::Out.staged_by(StagedOperands::Both));
    }

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// A float `[m, k]` input of `element` against a `[k, n]` input read as `packed`.
    fn against(packed: &Operand) -> MatmulOperands<Operand> {
        MatmulOperands {
            rhs: *packed,
            ..MatmulOperands::all(Operand::plain())
        }
    }

    /// The vector region of a float `[m, k]` input of `element` against a `[k, n]` input read as
    /// `packed`.
    fn vector_region_against(hw: &Hardware, packed: &Operand, element: ElemType) -> VectorRegion {
        against(packed).vector_region(hw, &MatmulOperands::all(element))
    }

    /// How many reads a region takes of a float input of `element`, and of `packed`'s values and
    /// its scales.
    fn reads(
        hw: &Hardware,
        region: impl Fn(Dimension) -> usize,
        packed: &Operand,
        element: ElemType,
    ) -> [usize; 3] {
        let region = Space::new(&[M, N, K].map(|dimension| (dimension, region(dimension))));
        let float = Space::new(&[(packed.lined(), hw.load_values(element))]);
        let scales = packed
            .scale_read_space()
            .expect("a packed input has scales");
        [float, packed.read_space(), scales].map(|tile| region.tiles(&tile))
    }

    /// NVFP4 in tile order as the writer stores it for a 128-bit load.
    fn tile_order() -> Operand {
        Operand::packed(K, 8, K, cubek_std::NVFP4_BLOCK, 4)
            .in_tile_order(
                tile_order::TileOrder::laid(
                    &tile_order::nvfp4_scheme(),
                    tile_order::TileWords::RowByRow,
                    (128, 8),
                )
                .expect("NVFP4 is tile order"),
                N,
                4,
            )
            .expect("tile order is read")
    }

    /// `value` packed along `dimension` of a `[k, n]` rhs under `f16` scales of 32 along it.
    fn in_rows(value: QuantValue, dimension: Dimension) -> Operand {
        let (block, store) = match dimension {
            K => (vec![32, 1], QuantStore::PackedU32(1)),
            _ => (vec![1, 32], QuantStore::PackedU32(0)),
        };
        let scheme = QuantScheme::default()
            .with_value(value)
            .with_levels([BlockScale::per_block(block, ScaleDtype::F16)])
            .with_store(store);
        Operand::of_scheme(&scheme, dimension, [K, N]).expect("one dimension a block")
    }

    /// The `16 × 8 × 64` block-scaled instruction over NVFP4.
    fn block_scaled() -> Space {
        Space::new(&[(M, 16), (N, 8), (K, 64)])
    }

    /// NVFP4 in tile order on a device of 128-bit loads: a step of one word of scales, sixty-four
    /// of `k`, by one column: eight loads of the `f16` input, four of values and one of scales,
    /// each read inside one block.
    #[test]
    fn an_nvfp4_step_is_one_word_of_scales_deep() {
        let hw = devices::m2_pro();
        let vectors = vector_region_against(&hw, &tile_order(), F16);
        assert_eq!(
            [M, N, K].map(|dimension| vectors.along(dimension)),
            [1, 1, 64]
        );
        let along = |dimension| vectors.along(dimension);
        assert_eq!(reads(&hw, along, &tile_order(), F16), [8, 4, 1]);
    }

    /// MXFP4's blocks of thirty-two make the step twice as deep as NVFP4's in rows: a word of
    /// scales covers four blocks either way.
    #[test]
    fn an_mxfp4_step_is_twice_as_deep() {
        let hw = devices::m2_pro();
        let nvfp4 = vector_region_against(&hw, &Operand::packed(K, 8, K, 16, 4), F16);
        let mxfp4 = vector_region_against(&hw, &Operand::packed(K, 8, K, 32, 4), F16);
        assert_eq!((nvfp4.along(K), mxfp4.along(K)), (64, 128));
        let along = |dimension| mxfp4.along(dimension);
        let packed = Operand::packed(K, 8, K, 32, 4);
        assert_eq!(reads(&hw, along, &packed, F16), [16, 16, 1]);
    }

    /// Under an `8 × 8 × 8` instruction the NVFP4 step keeps its depth, eight calls down, and
    /// takes the instruction's rows and columns.
    #[test]
    fn an_instruction_joins_the_region_where_the_reads_leave_it() {
        let region = BaseRegion::new(
            &vector_region_against(&devices::m2_pro(), &tile_order(), F16),
            Space::new(&[(M, 8), (N, 8), (K, 8)]),
        );
        assert_eq!(
            [M, N, K].map(|dimension| region.along(dimension)),
            [8, 8, 64]
        );
        assert_eq!(
            [M, N, K].map(|dimension| region.instructions(dimension)),
            [1, 1, 8]
        );
    }

    /// A stage the TMA engine fills moves rows of sixty-four bytes: a hundred and twenty-eight
    /// `e2m1` values of `k`, which deepens a step of one block, scales one to a word, eightfold,
    /// and one of a word of four blocks twofold.
    #[test]
    fn a_tma_row_deepens_a_step_to_its_row() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let hw = devices::m2_pro();
        let one_block = Operand::packed(K, 8, K, 16, 1);
        let value = Space::new(&[(K, 1)]);
        let shallow = BaseRegion::new(&vector_region_against(&hw, &one_block, F16), value.clone());
        let filled = shallow.divided_by(one_block.tma_row(e2m1));
        assert_eq!((shallow.along(K), filled.along(K)), (16, 128));
        assert_eq!(filled.along(N), shallow.along(N));

        let deep = BaseRegion::new(&vector_region_against(&hw, &tile_order(), F16), value);
        let filled = deep.divided_by(tile_order().tma_row(e2m1));
        assert_eq!((deep.along(K), filled.along(K)), (64, 128));
    }

    /// Which input is packed never changes the step along `K`: NVFP4 down the `k` of an `[m, k]`
    /// input against a float `[k, n]` one steps as deep as NVFP4 down the `k` of a `[k, n]` input
    /// against a float `[m, k]` one, and two NVFP4 inputs step alike.
    #[test]
    fn which_input_is_packed_never_changes_the_depth() {
        let hw = devices::m2_pro();
        let nvfp4 = Operand::packed(K, 8, K, 16, 4);
        let float = MatmulOperands::all(F16);
        let packed_rhs = against(&nvfp4).vector_region(&hw, &float);
        let packed_lhs = MatmulOperands {
            lhs: nvfp4,
            ..MatmulOperands::all(Operand::plain())
        }
        .vector_region(&hw, &float);
        let both = MatmulOperands {
            lhs: nvfp4,
            ..against(&nvfp4)
        }
        .vector_region(&hw, &float);
        assert_eq!(packed_lhs.along(K), packed_rhs.along(K));
        assert_eq!(both.along(K), packed_rhs.along(K));
    }

    /// Two packed inputs are refused where a read of one along `K` splits a word of the other.
    #[test]
    fn two_packed_reads_that_split_a_word_are_refused() {
        let hw = devices::m2_pro();
        let (word, half) = (
            Operand::packed(K, 8, K, 16, 4),
            Operand::packed(K, 4, K, 16, 4),
        );
        let both = MatmulOperands {
            lhs: half,
            ..against(&word)
        };
        let float = MatmulOperands::all(F16);
        assert_eq!(both.check_reads(&hw, &float, 64, 64), Ok(()));
        let split = MatmulOperands {
            lhs: Operand::packed(K, 3, K, 24, 4),
            ..against(&word)
        };
        assert_eq!(
            split.check_reads(&hw, &float, 64, 1536),
            Err(MATMUL_PACKED_READS_SPLIT)
        );
    }

    /// An rhs in rows steps a word of scales along the dimension its words run along, and one read
    /// across it: `q4` under `f16` scales of 32, two to a word, steps sixty-four of `k` or of `n`.
    #[test]
    fn an_rhs_in_rows_steps_a_word_of_scales_along_its_words() {
        let hw = devices::m2_pro();
        let along_k = vector_region_against(&hw, &in_rows(QuantValue::Q4S, K), F16);
        assert_eq!((along_k.along(K), along_k.along(N)), (64, 1));
        let along_n = vector_region_against(&hw, &in_rows(QuantValue::Q4S, N), F16);
        assert_eq!((along_n.along(K), along_n.along(N)), (1, 64));
    }

    /// An rhs is served where the vector region divides `n` and `k`, though the block-scaled
    /// instruction's region overhangs `n`.
    #[test]
    fn an_rhs_whole_reads_wide_is_served() {
        let float = MatmulOperands::all(F16);
        let rhs = against(&tile_order());
        assert_eq!(
            rhs.check_reads(&devices::m2_pro(), &float, 4092, 4096),
            Ok(())
        );
    }

    /// An rhs is refused where `k` cuts a read short.
    #[test]
    fn an_rhs_short_of_a_whole_read_is_refused() {
        let float = MatmulOperands::all(F16);
        let rhs = against(&tile_order());
        assert_eq!(
            rhs.check_reads(&devices::m2_pro(), &float, 4096, 4104),
            Err(MATMUL_READS_UNCLOSED)
        );
    }

    /// An rhs stored in tile order is a whole number of steps on every load width a device
    /// offers, at each tile a load picks: the step under the block-scaled instruction with TMA
    /// rows, under an `8 × 8 × 8` instruction, and under none. A stored tile never cuts one.
    #[test]
    fn a_stored_tile_is_whole_reads() {
        for (k, n) in [(128, 8), (64, 8), (64, 1)] {
            for load_width in [32, 64, 128] {
                let hw = {
                    let mut hw = devices::m2_pro();
                    devices::topology(&mut hw).load_width = load_width;
                    hw
                };
                let words = hw.load_values(ElemType::UInt(UIntKind::U32));
                let rhs = Operand::packed(K, 8, K, cubek_std::NVFP4_BLOCK, 4)
                    .in_tile_order(
                        tile_order::TileOrder::laid(
                            &tile_order::nvfp4_scheme(),
                            tile_order::TileWords::RowByRow,
                            (k, n),
                        )
                        .expect("NVFP4 is tile order"),
                        N,
                        words,
                    )
                    .expect("tile order is read at every load");
                assert_eq!(
                    against(&rhs).check_reads(&hw, &MatmulOperands::all(F16), n, k),
                    Ok(()),
                    "{k} × {n}, {load_width}-bit loads"
                );
            }
        }
    }

    /// The step of an NVFP4 product under the block-scaled instruction, its stages filled by the
    /// TMA engine, is `128 × 8` in tile order and in rows alike, on every load width: the tile a
    /// load stores in on a device with that instruction, one call's operand.
    #[test]
    fn the_block_scaled_step_is_two_calls_deep() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        for load_width in [32, 64, 128] {
            let hw = {
                let mut hw = devices::m2_pro();
                devices::topology(&mut hw).load_width = load_width;
                hw
            };
            let words = hw.load_values(ElemType::UInt(UIntKind::U32));
            let in_rows = Operand::packed(K, 8, K, cubek_std::NVFP4_BLOCK, 4);
            let stored = in_rows
                .in_tile_order(
                    tile_order::TileOrder::laid(
                        &tile_order::nvfp4_scheme(),
                        tile_order::TileWords::RowByRow,
                        (128, 8),
                    )
                    .expect("NVFP4 is tile order"),
                    N,
                    words,
                )
                .expect("tile order is read at every load");
            for rhs in [in_rows, stored] {
                let region =
                    BaseRegion::new(&vector_region_against(&hw, &rhs, e2m1), block_scaled())
                        .divided_by(rhs.tma_row(e2m1));
                assert_eq!(
                    (region.along(K), region.along(N)),
                    (128, 8),
                    "{load_width}-bit loads, {rhs:?}"
                );
                assert_eq!(
                    [M, N, K].map(|dimension| region.instructions(dimension)),
                    [1, 1, 2]
                );
            }
        }
    }

    /// A load stores an rhs in its step under the device's largest instruction. NVFP4 takes
    /// `128 × 8` under the block-scaled one with TMA rows and `64 × 8` under an `8 × 8 × 8` one; a
    /// float rhs `8 × 8`. Under none, neither is stored in tiles.
    #[test]
    fn a_load_stores_in_the_region_under_the_largest_instruction() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let mma = |a_type, m, n, k| MmaConfig {
            a_type,
            b_type: a_type,
            cd_type: F32,
            m,
            n,
            k,
        };
        let none = devices::without_matrix_instructions(devices::m2_pro());
        let simdgroup = devices::offering_cmma(none.clone(), [mma(F16, 8, 8, 8)]);
        let mut block_scaled = devices::offering_nvfp4(simdgroup.clone());
        let features = devices::features(&mut block_scaled);
        features.tma = Tma::Base.into();
        features.types.opaque.insert(OpaqueType::Barrier);
        let nvfp4 = Operand::packed(K, 8, K, cubek_std::NVFP4_BLOCK, 4);
        let float = Operand::plain();
        let tile = |hw: &Hardware, rhs: &Operand, values| {
            MatmulOperand::Rhs
                .stored_region(hw, *rhs, values, F16)
                .map(|region| (region.along(K), region.along(N)))
        };
        assert_eq!(tile(&block_scaled, &nvfp4, e2m1), Some((128, 8)));
        assert_eq!(tile(&simdgroup, &nvfp4, e2m1), Some((64, 8)));
        assert_eq!(tile(&none, &nvfp4, e2m1), None);
        assert_eq!(tile(&simdgroup, &float, F16), Some((8, 8)));
        assert_eq!(tile(&none, &float, F16), None);
    }

    /// A whole-multi-block load (two 16-value NVFP4 blocks = 32 values) passes `check_reads`,
    /// whereas a load straddling part of a second block (24 values) is declined.
    #[test]
    fn whole_multi_block_loads_pass_check_reads_and_partial_straddles_decline() {
        let hw = devices::rtx_pro_6000();
        let wide = tile_order()
            .by_load(N, 4)
            .expect("4-word NVFP4 row-by-row spans two whole blocks");
        assert_eq!(wide.read(K), 32);
        assert_eq!(
            against(&wide).check_reads(&hw, &MatmulOperands::all(F16), 256, 512),
            Ok(())
        );

        let partial = Operand::packed(K, 24, K, cubek_std::NVFP4_BLOCK, 4);
        assert_eq!(
            against(&partial).check_reads(&hw, &MatmulOperands::all(F16), 256, 384),
            Err(MATMUL_READS_UNCLOSED)
        );
    }
}
