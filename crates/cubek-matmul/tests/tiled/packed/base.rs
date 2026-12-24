//! Packed matrices as the tiled tests build them: block-scaled values a quantizer reads back
//! exactly, bound as the words and scales a kernel reads.

use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::Scalar;
use cubecl::prelude::TensorBinding;
use cubecl::quant::scheme::{
    BlockExtent, BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::Dimension;
use cubecl::tile::kind::Field;
use cubecl::tile::layout::Stagger;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides};
use cubecl_common::{e4m3, ue8m0};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::tiled::storage;
use cubek_microkernel::matmul::MatmulOperand;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::Operand;
use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;
use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
use cubek_std::matmul_dimensions::{K, N};
use cubek_test_utils::{HostData, HostDataType, InputDataType, TestInput};

use crate::tiled::upload;

/// The scale a format with one for the whole matrix is built under.
const GLOBAL_SCALE: f32 = 2.;

/// The scales of a format with one for each row, dealt over the rows in turn.
const ROW_SCALES: [f32; 5] = [2., 0.25, 1., 4., 0.5];

/// [`ROW_SCALES`] spread from `2^-6` to `2^6`, the span of a checkpoint's per-row scales against
/// block scales this test does not shrink to match: the product of a block scale and its row's
/// stays a normal `f16`.
const WIDE_ROW_SCALES: [f32; 5] = [64., 0.015_625, 1., 8., 0.125];

/// Scales a row that no power of two is among, so the product of a block scale and its row's
/// scale, kept in the values, rounds in the element they are decoded in.
const ODD_ROW_SCALES: [f32; 5] = [1.7, 0.3, 2.9, 0.65, 1.1];

/// Scales a row from `2^-10` to `2^6`, neighbours far apart.
const UNEVEN_ROW_SCALES: [f32; 5] = [64., 0.000_976_562_5, 1., 8., 0.125];

/// Scales a row that bring a sum of `e4m3`'s smallest values well above the tolerance, so a kernel
/// that flushes them fails.
const LARGE_ROW_SCALES: [f32; 5] = [512., 1024., 2048., 256., 4096.];

/// Block scales with one or two mantissa bits, which the quantizer and a `ue4m3` byte hold exactly;
/// a `ue8m0` byte holds only the first.
const MANTISSAS: [f32; 4] = [1., 1.5, 2., 3.];

/// The block-scaled formats a packed test matrix is built in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PackedFormat {
    Q8,
    Q8F,
    Q4,
    Q4F,
    Nvfp4,
    Mxfp4,
    /// MXFP4 under one more scale a row, its block scales at most one.
    Mxfp4RowFactored,
    /// NVFP4 under one more scale a row in place of its one over the matrix.
    Nvfp4RowFactored,
    /// [`Nvfp4RowFactored`](Self::Nvfp4RowFactored) under [`WIDE_ROW_SCALES`].
    Nvfp4RowFactoredWide,
    /// [`Nvfp4RowFactored`](Self::Nvfp4RowFactored) under [`ODD_ROW_SCALES`].
    Nvfp4RowFactoredOdd,
    /// NVFP4 with block scales from near `ue4m3`'s largest, where a checkpoint's writer puts its
    /// own, down to `2^-4`, a power of two a row: a value under them passes 448, `e4m3`'s largest,
    /// or is a small one, and each is exact in `e4m3` at an eighth.
    Nvfp4WideBlockScales,
    /// [`Nvfp4WideBlockScales`](Self::Nvfp4WideBlockScales) under one more scale a row in place of
    /// its one over the matrix.
    Nvfp4WideBlockScalesRowFactored,
    Mxfp8,
    Mxfp8E5M2,
    /// 8-bit floats under one scale a row, stated as blocks: every `e4m3` code, each block's first
    /// value 448, under block scales all one and the row's scale outside them.
    Fp8UnitBlocks,
    /// [`Fp8UnitBlocks`](Self::Fp8UnitBlocks) under [`UNEVEN_ROW_SCALES`].
    Fp8UnitBlocksUneven,
    /// [`Fp8UnitBlocks`](Self::Fp8UnitBlocks) holding only `e4m3`'s subnormals, from `2^-9`, under
    /// [`LARGE_ROW_SCALES`].
    Fp8UnitBlocksSmallest,
}

impl PackedFormat {
    /// Whether its outer level holds one scale a row.
    pub(crate) fn scaled_by_row(self) -> bool {
        self.scheme()
            .levels()
            .nth(1)
            .is_some_and(|outer| outer.size != BlockSize::TENSOR)
    }

    /// Whether its block scales are all one.
    fn has_unit_blocks(self) -> bool {
        matches!(
            self,
            Self::Fp8UnitBlocks | Self::Fp8UnitBlocksUneven | Self::Fp8UnitBlocksSmallest
        )
    }

    pub(crate) fn scheme(self) -> QuantScheme {
        let blocks_of_32 = |value| {
            QuantScheme::default()
                .with_value(value)
                .with_levels([BlockScale::per_block([32], ScaleDtype::F32)])
                .with_store(QuantStore::PackedU32(0))
        };
        match self {
            Self::Q8 => blocks_of_32(QuantValue::Q8S),
            Self::Q8F => blocks_of_32(QuantValue::Q8F),
            Self::Q4 => blocks_of_32(QuantValue::Q4S),
            Self::Q4F => blocks_of_32(QuantValue::Q4F),
            Self::Nvfp4 | Self::Nvfp4WideBlockScales => nvfp4_scheme(),
            Self::Mxfp4 => QuantScheme::default()
                .with_value(QuantValue::E2M1)
                .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
                .with_store(QuantStore::PackedU32(0)),
            Self::Mxfp4RowFactored => QuantScheme::mxfp4_row_factored(),
            Self::Nvfp4RowFactored
            | Self::Nvfp4RowFactoredWide
            | Self::Nvfp4RowFactoredOdd
            | Self::Nvfp4WideBlockScalesRowFactored => nvfp4_scheme().with_levels([
                block_scales(&nvfp4_scheme()),
                BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32),
            ]),
            Self::Mxfp8 => QuantScheme::default()
                .with_value(QuantValue::E4M3)
                .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
                .with_store(QuantStore::PackedU32(0)),
            Self::Mxfp8E5M2 => QuantScheme::default()
                .with_value(QuantValue::E5M2)
                .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
                .with_store(QuantStore::PackedU32(0)),
            Self::Fp8UnitBlocks | Self::Fp8UnitBlocksUneven | Self::Fp8UnitBlocksSmallest => {
                QuantScheme::default()
                    .with_value(QuantValue::E4M3)
                    .with_levels([
                        BlockScale::per_block([32], ScaleDtype::UE8M0),
                        BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32),
                    ])
                    .with_store(QuantStore::PackedU32(0))
            }
        }
    }
}

/// How a test matrix's words lie: in rows, a row's words one run, or in tile order, in tiles of
/// `(k, rows)` whose words lie as the [`TileWords`] says.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PackedWords {
    InRows,
    InTiles(TileWords, (usize, usize)),
}

/// `slabs` matrices of `rows` rows of `k` values, laid one after the other along the dimension of
/// `operand` beside `K`, packed along `k` in `format`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PackedSlabsSpec {
    pub format: PackedFormat,
    pub operand: MatmulOperand,
    pub slabs: usize,
    pub rows: usize,
    pub k: usize,
    pub seed: usize,
}

/// A packed matrix of slabs with the dequantized values it holds. Its words run along `k`, a row
/// each, as a checkpoint stores them whichever dimension the rows are.
pub(crate) struct PackedSlabs {
    spec: PackedSlabsSpec,
    tensor: StoredTensor,
    host: HostSlabs,
}

/// The dequantized values of a packed matrix of slabs, on the host: what a routine reading it
/// multiplies.
#[derive(Debug, Clone)]
pub(crate) struct HostSlabs {
    rows: usize,
    k: usize,
    values: Vec<f32>,
}

impl HostSlabs {
    /// The value at `k` and row `row` of slab `slab`.
    pub(crate) fn cell(&self, slab: usize, k: usize, row: usize) -> f32 {
        self.values[(slab * self.rows + row) * self.k + k]
    }
}

impl PackedSlabs {
    pub(crate) fn new(client: &Client, spec: PackedSlabsSpec) -> Self {
        Self::pitched(client, spec, None)
    }

    /// [`new`](Self::new) with each row of block scales stored in `pitch_bytes` bytes, as an
    /// allocator that rounds row pitches lays them.
    pub(crate) fn pitched(
        client: &Client,
        spec: PackedSlabsSpec,
        pitch_bytes: Option<usize>,
    ) -> Self {
        let scheme = spec.format.scheme();
        let rows = spec.slabs * spec.rows;
        let exact = spec.exact_values(&scheme);
        let blocks = (rows, spec.k / block_of(&scheme));
        let (words, scales) = match spec.format.has_unit_blocks() {
            true => {
                assert!(pitch_bytes.is_none(), "unit blocks are built unpitched");
                (
                    e4m3_words(client, &exact, spec.k),
                    PlainTensor::from_handle(unit_scales(client, blocks)),
                )
            }
            false => {
                let quantized = TestInput::builder(client.clone(), Shape::from(vec![rows, spec.k]))
                    .dtype(InputDataType::Quantized(block_level(&scheme)))
                    .custom(exact)
                    .generate_test_tensor();
                let scales = quantized.quantization.expect("a quantized tensor").scale;
                (
                    PlainTensor::from_handle(quantized.handle),
                    PlainTensor::from_handle(stored_scales(
                        client,
                        &scheme,
                        scales,
                        blocks,
                        pitch_bytes,
                    )),
                )
            }
        };
        let outer_scales = outer_scales(spec.format, rows)
            .map(|scales| upload(client, &[scales.len(), 1], &scales));
        let across = across(spec.operand);
        let tensor = StoredTensor::new(
            words,
            scales,
            outer_scales,
            scheme,
            K,
            None,
            [(across, rows), (K, spec.k)],
        );
        let slabs = Self {
            spec,
            tensor,
            host: spec.dequantized(),
        };
        slabs.assert_distinct(&scheme);
        slabs
    }

    /// The matrix whole, its slabs not yet read as such.
    pub(crate) fn matrix(&self) -> StoredTensor {
        self.tensor.clone()
    }

    /// The matrix whole, its words lying as `words` says.
    pub(crate) fn stored(&self, client: &Client, words: PackedWords) -> StoredTensor {
        match words {
            PackedWords::InRows => self.matrix(),
            PackedWords::InTiles(words, tile) => self.in_tile_order(client, words, tile),
        }
    }

    /// The matrix read as the stack of its slabs.
    pub(crate) fn stack(&self) -> StoredTensor {
        self.matrix()
            .stacked(self.spec.slabs, across(self.spec.operand))
            .expect("whole slabs of whole blocks")
    }

    /// The matrix whole, an NVFP4 `[k, rows]` weight, its values and block scales laid in tile
    /// order as a writer lays one for this device's readers, its tiles `tile` and their words as
    /// `words` asks, its strips staggered where that pads them: the bytes a model's routed
    /// experts are stored in. Its slabs are not yet read as such.
    ///
    /// # Panics
    ///
    /// On a format other than NVFP4, or an operand other than the rhs.
    pub(crate) fn in_tile_order(
        &self,
        client: &Client,
        words: TileWords,
        tile: (usize, usize),
    ) -> StoredTensor {
        self.in_tile_order_as(client, words, tile, ColumnRoles::Single)
    }

    /// [`in_tile_order`](Self::in_tile_order), its columns laid as `roles` says: in pairs, the
    /// first half of its rows and the second stored strip by strip, as a gated product's gate and
    /// up are.
    ///
    /// # Panics
    ///
    /// On a format other than NVFP4, an operand other than the rhs, or rows the roles do not split
    /// into whole strips.
    pub(crate) fn in_tile_order_as(
        &self,
        client: &Client,
        words: TileWords,
        tile: (usize, usize),
        roles: ColumnRoles,
    ) -> StoredTensor {
        let mut down_k = self.spec.format.scheme();
        down_k.swap_block_dims(2, 0, 1);
        down_k.store = QuantStore::PackedU32(1);
        assert!(
            TileOrder::stores(&down_k),
            "tile order does not store {:?}",
            self.spec.format
        );
        let across_dim = across(self.spec.operand);
        let scheme = match self.spec.operand {
            MatmulOperand::Lhs => self.spec.format.scheme(),
            _ => down_k,
        };
        let hw = Hardware::from_client(client);
        let (k, rows) = (self.spec.k, self.spec.slabs * self.spec.rows);
        let byte_bits = u8::BITS as usize;
        let transaction =
            Stagger::new(hw.transaction_bytes() * byte_bits, byte_bits).expect("bytes divide it");
        let order = TileOrder::laid(&down_k, words, tile)
            .expect("format is tile order")
            .staggered(transaction)
            .for_matrix(k, rows)
            .in_roles(roles);
        let word = ElemType::UInt(UIntKind::U32);
        let words_per_load = hw.load_values(word);
        let blocks = k / order.block();
        let relayout = |source: TensorBinding, dimensions: &[Dimension], field, storage| {
            storage::tile(client, source, dimensions, word, Some(field), storage)
                .unwrap_or_else(|err| panic!("the stack lays out in tile order: {err:?}"))
        };
        // `[rows, ...]` of `strides`, its rows split by role where the columns are read in pairs:
        // the first half of the rows role `0`, the second role `1`.
        let by_role = |shape: &[usize], strides: &[usize]| {
            let (rows, finer) = shape.split_first().expect("a matrix has rows");
            let (shape, strides) = match roles {
                ColumnRoles::Single => (shape.to_vec(), strides.to_vec()),
                ColumnRoles::Pairs => (
                    [&[2, rows / 2][..], finer].concat(),
                    [&[rows / 2 * strides[0]][..], strides].concat(),
                ),
            };
            Metadata::new(Shape::from(shape), Strides::from(strides))
        };
        // The values as the kernel names them, `[rows, k/block, block]`, counted in values.
        let packed = self.tensor.values();
        let row_words = packed.binding().strides[0];
        let values = packed.bound_as(by_role(
            &[rows, blocks, order.block()],
            &[row_words * scheme.num_quants(), order.block(), 1],
        ));
        let values = relayout(
            values,
            &order.values_dimensions(across_dim),
            Field::from(scheme.value),
            order.values_storage(across_dim, words_per_load),
        );
        // Row by row the scales stay the rows they are unless tiles hold whole scale words;
        // otherwise laid in tiles of their own beside the values.
        let scales = self
            .tensor
            .scales()
            .next()
            .expect("a block-scaled matrix")
            .clone();
        let scales =
            match order.scales_storage(across_dim, order.rows_a_load(across_dim, words_per_load)) {
                None => scales,
                Some(storage) => PlainTensor::from_handle(relayout(
                    scales.bound_as(by_role(&[rows, blocks], &[blocks, 1])),
                    &order.scales_dimensions(across_dim),
                    Field::of_scale(block_scales(&scheme).dtype),
                    storage,
                )),
            };
        let matrix_meta = tile_order::matrix_values(&values.metadata);
        let (words_meta, sized, dims) = match self.spec.operand {
            MatmulOperand::Lhs => (
                tile_order::swapped(&matrix_meta),
                [(across_dim, rows), (K, k)],
                [across_dim, K],
            ),
            _ => (matrix_meta, [(K, k), (across_dim, rows)], [K, across_dim]),
        };
        let words = PlainTensor::from_handle(values.clone()).viewed(words_meta);
        let operand = Operand::of_scheme(&scheme, K, dims).expect("format blocks k");
        let tiles = StoredTensor::read_in_tiles(&hw, sized, operand, &words.meta())
            .expect("a matrix laid in tile order reads in its tiles");
        StoredTensor::new(
            words,
            scales,
            self.tensor.scales().nth(1).cloned(),
            scheme,
            K,
            Some(tiles),
            sized,
        )
    }

    /// The dequantized value at `k` and row `row` of slab `slab`.
    pub(crate) fn cell(&self, slab: usize, k: usize, row: usize) -> f32 {
        self.host.cell(slab, k, row)
    }

    /// Slabs, rows and the words of a block all hold different values, so a read of the wrong one
    /// cannot match. A matrix of one row, a decode step's activation, has no other row to differ
    /// from.
    fn assert_distinct(&self, scheme: &QuantScheme) {
        let PackedSlabsSpec { rows, k, .. } = self.spec;
        let slabs: Vec<&[f32]> = self.host.values.chunks(rows * k).collect();
        for (i, a) in slabs.iter().enumerate() {
            for b in &slabs[i + 1..] {
                assert!(mostly_differ(a, b), "two slabs hold the same values");
            }
        }
        assert!(
            self.host.values.len() < 2 * k
                || mostly_differ(&self.host.values[..k], &self.host.values[k..2 * k]),
            "two rows hold the same values"
        );
        let words: Vec<&[f32]> = self.host.values[..block_of(scheme)]
            .chunks(scheme.num_quants())
            .collect();
        for (i, a) in words.iter().enumerate() {
            for b in &words[i + 1..] {
                assert_ne!(a, b, "two words of a block hold the same values");
            }
        }
    }
}

impl PackedSlabsSpec {
    /// The values the matrix holds, dequantized, computed on the host alone: the exact values,
    /// under the outer scales where the format has some.
    pub(crate) fn dequantized(&self) -> HostSlabs {
        let scheme = self.format.scheme();
        let exact = self.exact_values(&scheme);
        let values = match outer_scales(self.format, self.slabs * self.rows) {
            Some(scales) => exact
                .chunks(self.k)
                .enumerate()
                .flat_map(|(row, values)| {
                    let scale = scales[row % scales.len()];
                    values.iter().map(move |value| value * scale)
                })
                .collect(),
            None => exact,
        };
        HostSlabs {
            rows: self.rows,
            k: self.k,
            values,
        }
    }

    /// Values in blocks, each holding its peak and codes of the scheme under its own scale, so the
    /// quantizer rounds nothing and the host's values are the dequantized ones.
    fn exact_values(&self, scheme: &QuantScheme) -> Vec<f32> {
        let block = block_of(scheme);
        let (range_min, peak) = scheme.value.range();
        let codes: Vec<f32> = match scheme.value {
            QuantValue::E2M1 => vec![0., 0.5, 1., 1.5, 2., 3., 4., 6.],
            QuantValue::E4M3 if self.format == PackedFormat::Fp8UnitBlocksSmallest => {
                e4m3_codes()[..8].to_vec()
            }
            QuantValue::E4M3 => e4m3_codes(),
            QuantValue::E5M2 => e5m2_codes(),
            _ => (0..=peak as usize).map(|code| code as f32).collect(),
        };
        let anchor = match self.format {
            PackedFormat::Fp8UnitBlocksSmallest => codes[1],
            _ if range_min.abs() > peak => range_min,
            _ => peak,
        };
        let headroom = anchor.abs().log2().ceil() as i32 + 2;
        (0..self.slabs * self.rows * self.k)
            .map(|i| {
                let (block_at, within) = (i / block, i % block);
                let h = hashed(block_at, self.seed);
                let mantissa = match block_scales(scheme).dtype {
                    ScaleDtype::UE8M0 => MANTISSAS[0],
                    _ => MANTISSAS[h % 4],
                };
                let exponent = match self.format {
                    PackedFormat::Nvfp4WideBlockScales
                    | PackedFormat::Nvfp4WideBlockScalesRowFactored => 7 - (i / self.k % 12) as i32,
                    format if format.has_unit_blocks() => 0,
                    _ => -headroom - ((h / 4) % 3) as i32,
                };
                let scale = mantissa * 2f32.powi(exponent);
                let pick = hashed(i, self.seed) % (2 * codes.len());
                let code = match within {
                    0 => anchor,
                    _ if pick < codes.len() => codes[pick],
                    _ => -codes[pick - codes.len()],
                };
                code * scale
            })
            .collect()
    }
}

/// Every finite non-negative value `e4m3` holds: its 127 codes below the NaN, so a block of them
/// quantizes to itself. The integers up to its peak do not: 17 already rounds.
fn e4m3_codes() -> Vec<f32> {
    (0..0x7f_u8)
        .map(|code| {
            let (exponent, mantissa) = (i32::from(code >> 3), f32::from(code & 0b111));
            match exponent {
                0 => mantissa / 8. * 2f32.powi(-6),
                _ => (1. + mantissa / 8.) * 2f32.powi(exponent - 7),
            }
        })
        .collect()
}

/// Every finite non-negative value `e5m2` holds: its 124 codes below inf/NaN, so a block of them
/// quantizes to itself.
fn e5m2_codes() -> Vec<f32> {
    (0..0x7c_u8)
        .map(|code| {
            let (exponent, mantissa) = (i32::from(code >> 2), f32::from(code & 0b11));
            match exponent {
                0 => mantissa / 4. * 2f32.powi(-14),
                _ => (1. + mantissa / 4.) * 2f32.powi(exponent - 15),
            }
        })
        .collect()
}

/// A well-mixed number from `i` and `seed`, so no pattern of the indices repeats at a slab, a row
/// or a word.
fn hashed(i: usize, seed: usize) -> usize {
    let mut x = (i as u64) ^ ((seed as u64) << 32);
    x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (x ^ (x >> 32)) as usize
}

/// Whether more than a quarter of the cells of `a` and `b` differ.
fn mostly_differ(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).filter(|(a, b)| a != b).count() * 4 > a.len()
}

/// `scheme`'s innermost level: the block scales laid beside its words.
pub(crate) fn block_scales(scheme: &QuantScheme) -> BlockScale {
    scheme
        .levels()
        .next()
        .expect("a packed test scheme should state its block scales")
}

/// The values one of `scheme`'s block scales covers along a row.
pub(crate) fn block_of(scheme: &QuantScheme) -> usize {
    match block_scales(scheme).size.extents[0] {
        BlockExtent::Values(values) => values.get() as usize,
        BlockExtent::WholeAxis => panic!("a block-scaled scheme"),
    }
}

/// The scales of `scheme`'s outer level for a matrix of `rows` rows, where it has one: one over all
/// of it, or one for each row.
fn outer_scales(format: PackedFormat, rows: usize) -> Option<Vec<f32>> {
    format.scheme().levels().nth(1)?;
    let row_scales = match format {
        PackedFormat::Nvfp4RowFactoredWide => WIDE_ROW_SCALES,
        PackedFormat::Nvfp4RowFactoredOdd => ODD_ROW_SCALES,
        PackedFormat::Fp8UnitBlocksUneven => UNEVEN_ROW_SCALES,
        PackedFormat::Fp8UnitBlocksSmallest => LARGE_ROW_SCALES,
        _ => ROW_SCALES,
    };
    Some(match format.scaled_by_row() {
        false if format == PackedFormat::Nvfp4WideBlockScales => vec![0.5],
        false => vec![GLOBAL_SCALE],
        true => (0..rows)
            .map(|row| row_scales[row % row_scales.len()])
            .collect(),
    })
}

/// The dimension of `operand` beside `K`, which a packed matrix's rows run along.
fn across(operand: MatmulOperand) -> Dimension {
    operand
        .dimensions()
        .into_iter()
        .find(|&dimension| dimension != K)
        .expect("an operand has a dimension beside K")
}

/// `scheme` as the reference quantizer takes it, which has no per-tensor level and no `ue4m3`:
/// the words it writes are the scheme's own.
fn block_level(scheme: &QuantScheme) -> QuantScheme {
    QuantScheme::default()
        .with_value(scheme.value)
        .with_levels([BlockScale::per_block(
            [block_of(scheme) as u8],
            ScaleDtype::F32,
        )])
        .with_store(scheme.store)
}

/// `values`, each one `e4m3` holds, in rows of `k`, four to a word.
fn e4m3_words(client: &Client, values: &[f32], k: usize) -> PlainTensor {
    let bits = |value: &f32| e4m3::from_f32(*value).to_bits();
    let words: Vec<u32> = values
        .chunks(4)
        .map(|word| u32::from_le_bytes(core::array::from_fn(|at| bits(&word[at]))))
        .collect();
    upload(client, &[values.len() / k, k / 4], &words)
}

/// `[rows, blocks]` block scales of `ue8m0`, all one.
fn unit_scales(client: &Client, (rows, blocks): (usize, usize)) -> TensorHandle {
    TensorHandle::new_contiguous(
        Shape::from(vec![rows, blocks]),
        client.create_from_slice(&vec![ue8m0::from_f32(1.).to_bits(); rows * blocks]),
        ElemType::from_scale_dtype(ScaleDtype::UE8M0),
    )
}

/// `scales`, `f32` block scales of `[rows, blocks]`, stored in the type `scheme` states.
fn stored_scales(
    client: &Client,
    scheme: &QuantScheme,
    scales: TensorHandle,
    (rows, blocks): (usize, usize),
    pitch_bytes: Option<usize>,
) -> TensorHandle {
    let stored = block_scales(scheme).dtype;
    if stored == ScaleDtype::F32 {
        return scales;
    }
    let host = HostData::from_tensor_handle(client, scales, HostDataType::F32);
    let byte = |scale: f32| match stored {
        ScaleDtype::UE4M3 => e4m3::from_f32(scale).to_bits(),
        ScaleDtype::UE8M0 => ue8m0::from_f32(scale).to_bits(),
        other => panic!("only `f32`, `ue4m3` and `ue8m0` scales are built here, not {other:?}"),
    };
    let bytes: Vec<u8> = (0..rows * blocks)
        .map(|i| byte(host.get_f32(&[i / blocks, i % blocks])))
        .collect();
    let Some(pitch) = pitch_bytes else {
        return TensorHandle::new_contiguous(
            Shape::from(vec![rows, blocks]),
            client.create_from_slice(&bytes),
            ElemType::from_scale_dtype(stored),
        );
    };
    assert!(pitch >= blocks, "a row pitch holds its row of scales");
    let mut padded = vec![0u8; rows * pitch];
    for (row, scales) in bytes.chunks(blocks).enumerate() {
        padded[row * pitch..row * pitch + blocks].copy_from_slice(scales);
    }
    TensorHandle::new(
        client.create_from_slice(&padded),
        Shape::from(vec![rows, blocks]),
        Strides::from(vec![pitch, 1]),
        ElemType::from_scale_dtype(stored),
    )
}
