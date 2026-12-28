use crate::dual_contract::{
    B, CacheOrder, D, DV, DualContractOperand, DualContractOperands, G, KV, Q, S,
};
use crate::matmul::{
    MatmulDestination, MatmulDimensions, MatmulLayout, MatmulOperands, MatmulReading, MatmulRows,
    MatmulWorkItem,
};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, FragmentSource, Space};
use cubek_std::microkernel::OperandSource;
use cubek_std::microkernel::{CubeStaging, GlobalStream, StagedOperand};

/// A work item of this kind as its microkernels see it: the elements it reads and writes, the
/// one it sums in, the query heads that share each key head, and the dims a row of the query and
/// of the output spans, which every owner holds whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DualContractWorkItem {
    pub elements: DualContractOperands<ElemType>,
    pub sum: ElemType,
    /// Which elements the query, keys and values may be read in.
    pub reading: DualContractReading,
    /// How the keys and values lie in memory.
    pub cache: DualContractCacheKind,
    /// Query heads per key head.
    pub group: usize,
    pub head_dim: usize,
    pub val_dim: usize,
}

/// Which elements an attention's operands may be read in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DualContractReading {
    /// As stored, or rounded to an element a matrix instruction takes.
    Rounded,
    /// The keys and values as stored only, never decoded from words. The query may still be
    /// converted.
    AsStored,
}

/// How an attention's keys and values lie in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DualContractCacheKind {
    /// As sequences of floats, each side in its own element.
    Sequences,
    /// In pools of pages of `page_size` positions of floats, each side in its own element.
    Pages { page_size: usize },
    /// Codebook indices packed into words, which a stage's fill decodes as it reads them, and a
    /// plane shuffle where it uses them.
    Packed(PackedCodes),
}

/// The codes a packed cache stores its keys and values as.
///
/// # Assumptions
///
/// - `key_lookups` is not zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackedCodes {
    pub key_bits: u32,
    pub value_bits: u32,
    /// How many shares of the head dim read the same codes, each through a codebook of its own:
    /// two under a QJL fix-up.
    pub key_lookups: usize,
}

impl PackedCodes {
    /// Bits the codes of `coords` elements of a key's head dim take.
    pub(crate) fn code_bits_of_key_coords(self, coords: usize) -> usize {
        coords.div_ceil(self.key_lookups) * self.key_bits as usize
    }

    /// Bytes of shared memory a cube that stages every codebook it reads holds them in: an `f32`
    /// a code of the keys, of their fix-up and of the values.
    pub fn staged_codebook_bytes(self) -> usize {
        let entries = (self.key_lookups << self.key_bits) + (1 << self.value_bits);
        entries * size_of::<f32>()
    }

    /// Bits the codes of `coords` elements of a value take.
    pub(crate) fn code_bits_of_value_coords(self, coords: usize) -> usize {
        coords * self.value_bits as usize
    }
}

/// The elements an attention's operands reach its two matrix instructions in: the query and the
/// keys reach the score's in `score`; the values, and the probabilities cast to sit beside them,
/// reach the value's in `value`. Each side of a cache may be stored in its own element, as an FP8
/// cache's `e4m3` keys beside 16-bit values, so the two may differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DualContractRead {
    pub score: ElemType,
    pub value: ElemType,
}

impl DualContractRead {
    /// Every operand read in `element`.
    pub fn all(element: ElemType) -> Self {
        Self {
            score: element,
            value: element,
        }
    }

    /// The power of two an online softmax stores the probabilities times before they are cast to
    /// the values' element, summed against the values in `sum`
    /// ([`OnlineSoftmax::with_probability_scale`](cubecl::tile::ops::softmax::OnlineSoftmax::with_probability_scale)):
    /// the largest power of two below the values' element's largest value, as far as the sums
    /// leave room for it. It keeps the smallest probabilities above the element's least value, so
    /// a narrow element loses fewer of a long row's.
    ///
    /// # Assumptions
    ///
    /// - A row sums fewer than `2^32` keys: a key count is a `u32`.
    /// - The value's matrix instruction forms each product of a probability and a value in `sum`'s
    ///   range.
    /// - `sum` is the element the softmax computes in, which holds a score and its kept max to at
    ///   least `f32`'s precision where the exponent is above 0.
    ///
    /// # Guarantees
    ///
    /// - `2^e` is below the values' element's largest finite value, so the largest probability, a
    ///   rounding above `2^e`, casts finite.
    /// - Where `e` is above 0, `2^32` keys of values as large as their element holds, under `2^e`,
    ///   sum finite in `sum`, so a row's running sum and its sum against the values stay finite.
    ///   At 0 they are the plain softmax's sums.
    /// - It is 0, the plain softmax, where either element is not a float, and where the sums
    ///   leave no room, as beside values as wide as `f32`.
    pub fn probability_scale_exponent(&self, sum: ElemType) -> u32 {
        let (Some(value), Some(sum)) = (self.value.as_float(), sum.as_float()) else {
            return 0;
        };
        let largest = value.largest_finite();
        let held = largest.log2().ceil() - 1.0;
        let summable = (sum.largest_finite() / largest).log2().floor() - u32::BITS as f64;
        held.min(summable).max(0.0) as u32
    }
}

impl DualContractWorkItem {
    /// The elements a kernel of this kind defines, in the order it names them: the sum, then the
    /// query's, the one its operands are read at.
    pub fn kernel_elements(&self) -> [ElemType; 2] {
        [self.sum, self.elements.lhs]
    }

    /// The elements a kernel that reads each operand at its own element defines, in the order it
    /// names them: the sum, the query's, the keys', the values' and the output's. A shuffle widens
    /// each into the sum as it reads it, so an FP8 cache's `e4m3` keys sit beside 16-bit values.
    pub fn operand_elements(&self) -> [ElemType; 5] {
        let DualContractOperands {
            lhs: query,
            rhs0: key,
            rhs1: value,
            out,
        } = self.elements;
        [self.sum, query, key, value, out]
    }

    /// Whether its query, keys and values are one element: what a microkernel that computes in
    /// its operands' element reads. An FP8 score's `e4m3` query and keys beside 16-bit values
    /// are not: the plane fragments multiply each on its own instruction, and the plane shuffle
    /// widens each into the sum as it reads it.
    pub fn in_one_element(&self) -> bool {
        let DualContractOperands {
            lhs: query,
            rhs0: key,
            rhs1: value,
            ..
        } = self.elements;
        query == key && key == value
    }

    /// The elements a kernel that writes the output from partial sums defines, in the order it
    /// names them: the sum, then the output's. The output's is the query's but beside an FP8
    /// score, where the output takes the values' element.
    pub fn written_elements(&self) -> [ElemType; 2] {
        [self.sum, self.elements.out]
    }

    /// The elements a kernel that may read its operands at another element than they are stored
    /// in defines, in the order it names them: the sum, the output's, the one the keys are read in,
    /// and the one the values are read in. Where a read element differs from the one its operands
    /// are stored in, they are bound as their `u32` words, a value each, which the kernel's stages
    /// decode at the read element; their arguments say so.
    pub fn served_kernel_elements(&self) -> [ElemType; 4] {
        [
            self.sum,
            self.elements.out,
            self.elements.rhs0,
            self.elements.rhs1,
        ]
    }

    /// The elements its operands may reach its two matrix instructions in, the cache as stored
    /// first. The score is read at the keys' element, the query converted to it as it is staged,
    /// as an FP8 cache's keys are multiplied on the FP8 instruction; and, where the reading allows
    /// it, at the query's, the keys widened to it. The value is read at the values' element, and,
    /// where the reading allows it, at the query's, the values widened to the element the model
    /// computes in. `f32` throughout is also rounded to tf32, ten bits of mantissa, the
    /// instruction an NVIDIA GPU offers `f32` operands, the sum staying `f32`.
    #[cfg(feature = "testing")]
    pub fn readings(&self) -> impl Iterator<Item = DualContractRead> {
        self.readings_iter()
    }

    /// The score, `query · keyᵀ`, as a shared multiplication microkernel is handed it: rows `Q` by
    /// columns `S`, contracting `D`, into a score of `score` elements its owner keeps. The keys lie
    /// contiguous along `D`, the contraction, as a col weight does.
    pub fn score(&self, score: ElemType) -> MatmulWorkItem {
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: self.elements.lhs,
                rhs: self.elements.rhs0,
                out: score,
            },
            sum: self.sum,
            layouts: MatmulOperands {
                rhs: MatmulLayout::Col,
                ..MatmulOperands::all(MatmulLayout::Row)
            },
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions { m: Q, n: S, k: D },
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// The value, `probabilities · value`, as a shared multiplication microkernel is handed it:
    /// rows `Q` by columns `DV`, contracting `S`, out of probabilities of `probabilities` elements
    /// its owner keeps. The values lie contiguous along `DV`, the columns, as a row weight does.
    pub fn value(&self, probabilities: ElemType) -> MatmulWorkItem {
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: probabilities,
                rhs: self.elements.rhs1,
                out: self.elements.out,
            },
            sum: self.sum,
            layouts: MatmulOperands {
                rhs: MatmulLayout::Row,
                ..MatmulOperands::all(MatmulLayout::Row)
            },
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions { m: Q, n: DV, k: S },
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// One stage of `keys` keys and their values, each over its own dimensions and bound innermost
    /// along the dimension its lines run along in `order`.
    pub fn stage(&self, keys: usize, order: CacheOrder) -> [StagedOperand; 2] {
        let operand = |operand: DualContractOperand, row: Dimension, extent: usize| {
            StagedOperand::new(
                self.elements.get(operand),
                Space::new(&[(S, keys), (row, extent)]),
                operand.innermost(order),
            )
        };
        [
            operand(DualContractOperand::Rhs0, D, self.head_dim),
            operand(DualContractOperand::Rhs1, DV, self.val_dim),
        ]
    }

    /// What one cube writes of its partial of a box covering `cube_space`: every row of the value
    /// dim, its max and its sum, in the sum's element.
    pub fn partial_stream(&self, cube_space: &Space) -> GlobalStream {
        let rows = (cube_space.extent(Q) * cube_space.extent(G)) as u64;
        let size = self.sum.size();
        GlobalStream::new(
            rows * (self.val_dim as u64 + 2) * size as u64,
            self.val_dim * size,
        )
    }
}

impl DualContractWorkItem {
    /// Bytes `operand` stores `elements` consecutive elements of one of its rows in, a packed
    /// cache's their codes.
    pub(crate) fn stored_bytes(&self, operand: DualContractOperand, elements: usize) -> usize {
        match (operand, self.cache) {
            (DualContractOperand::Rhs0, DualContractCacheKind::Packed(codes)) => {
                codes.code_bits_of_key_coords(elements).div_ceil(8)
            }
            (DualContractOperand::Rhs1, DualContractCacheKind::Packed(codes)) => {
                codes.code_bits_of_value_coords(elements).div_ceil(8)
            }
            _ => elements * self.elements.get(operand).size(),
        }
    }

    /// The elements its operands may reach its two matrix instructions in, the cache as stored
    /// first.
    pub(crate) fn readings_iter(&self) -> impl Iterator<Item = DualContractRead> {
        let DualContractOperands {
            lhs: query,
            rhs0: key,
            rhs1: value,
            ..
        } = self.elements;
        let converted = self.reading == DualContractReading::Rounded;
        let scores = [Some(key), (converted && query != key).then_some(query)];
        let values = [Some(value), (converted && query != value).then_some(query)];
        let f32 = ElemType::Float(FloatKind::F32);
        let tf32 = (converted
            && DualContractRead::all(f32) == DualContractRead { score: key, value }
            && query == f32)
            .then(|| DualContractRead::all(ElemType::Float(FloatKind::TF32)));
        scores
            .into_iter()
            .flatten()
            .flat_map(move |score| {
                values
                    .into_iter()
                    .flatten()
                    .map(move |value| DualContractRead { score, value })
            })
            .chain(tf32)
    }

    /// The keys and the values as a kernel reading them at `read` opens its sums on them, in the
    /// order [`stage`](Self::stage) stages them: values its stages' fill decodes
    /// ([`FragmentSource::Decoded`]) where they lie packed, or are read at another element than
    /// they are stored in, bound as their words ([`served_kernel_elements`]); values of their
    /// element otherwise.
    ///
    /// [`served_kernel_elements`]: Self::served_kernel_elements
    pub(crate) fn stage_sources(&self, read: DualContractRead) -> [FragmentSource; 2] {
        let source = |stored: ElemType, read: ElemType| match (self.cache, stored == read) {
            (DualContractCacheKind::Sequences | DualContractCacheKind::Pages { .. }, true) => {
                FragmentSource::Values(read)
            }
            (DualContractCacheKind::Packed(_), _) | (_, false) => FragmentSource::Decoded,
        };
        [
            source(self.elements.rhs0, read.score),
            source(self.elements.rhs1, read.value),
        ]
    }

    /// This work item with its query and keys read in `read.score` and its values in
    /// `read.value`; the output stays as it is stored.
    pub(crate) fn read_as(&self, read: DualContractRead) -> DualContractWorkItem {
        DualContractWorkItem {
            elements: DualContractOperands {
                lhs: read.score,
                rhs0: read.score,
                rhs1: read.value,
                out: self.elements.out,
            },
            ..*self
        }
    }

    /// The query as a cube stages it once for its walk: one batch and one head of keys, `queries`
    /// rows of each of `heads` of its heads, over the whole head dim, its lines along it.
    pub(crate) fn staged_query(&self, heads: usize, queries: usize) -> StagedOperand {
        StagedOperand::new(
            self.elements.get(DualContractOperand::Lhs),
            Space::new(&[
                (B, 1),
                (KV, 1),
                (G, heads),
                (Q, queries),
                (D, self.head_dim),
            ]),
            D,
        )
    }

    /// `staging` with one cube's partial of a box covering `cube_space` written to its slot
    /// ([`partial_stream`](Self::partial_stream)); none where there is no staging.
    pub(crate) fn with_partial_write(
        &self,
        staging: Option<CubeStaging>,
        cube_space: &Space,
    ) -> Option<CubeStaging> {
        staging.map(|mut staging| {
            staging.writes.push(self.partial_stream(cube_space));
            staging
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn values_in(kind: FloatKind) -> DualContractRead {
        DualContractRead::all(ElemType::Float(kind))
    }

    #[test]
    fn a_narrow_reading_scales_by_the_largest_power_of_two_its_element_holds() {
        assert_eq!(
            values_in(FloatKind::E4M3).probability_scale_exponent(F32),
            8
        );
        assert_eq!(
            values_in(FloatKind::E5M2).probability_scale_exponent(F32),
            15
        );
        assert_eq!(
            values_in(FloatKind::F16).probability_scale_exponent(F32),
            15
        );
    }

    #[test]
    fn a_wide_reading_keeps_its_probabilities_unscaled() {
        for kind in [FloatKind::BF16, FloatKind::TF32, FloatKind::F32] {
            assert_eq!(
                values_in(kind).probability_scale_exponent(F32),
                0,
                "{kind:?}"
            );
        }
    }

    /// `2^32` keys of `e4m3` values summed in `f16` already pass `f16`'s largest value.
    #[test]
    fn a_narrow_sum_keeps_the_probabilities_unscaled() {
        let f16 = ElemType::Float(FloatKind::F16);
        assert_eq!(
            values_in(FloatKind::E4M3).probability_scale_exponent(f16),
            0
        );
    }

    #[test]
    fn an_element_with_no_range_keeps_the_probabilities_unscaled() {
        let word = ElemType::UInt(cubecl::ir::UIntKind::U32);
        assert_eq!(
            DualContractRead::all(word).probability_scale_exponent(F32),
            0
        );
        assert_eq!(
            values_in(FloatKind::F16).probability_scale_exponent(word),
            0
        );
    }
}
