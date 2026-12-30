//! A packed cache as the attention reads it: each operand's codebook indices packed into words,
//! its per-vector norms and the codebook, and the keys' QJL fix-up where there is one.

use crate::kernels::{KvSource, PACKED_WIDTH_UNREAD, PackedCacheBinding};
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::tile::kind::Field;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Indexing, Launcher, TileSpec, TileTensorLaunch};
use cubecl::zspace::metadata::Metadata;
use cubek_compose::settings::{B, D, DV, DualContractOperands, KV, PackedCodes, S};
use cubek_std::routine::Breakable;
use cubek_std::tensor::PlainTensor;
use serde::{Deserialize, Serialize};

/// What a packed launch declines before preparing anything: a packed cache whose buffers are not as
/// [`PackedAttentionCache`] says.
pub const PACKED_CACHE_UNREAD: Decline = Decline::Unserved {
    why: "a packed cache is u32 words whose fields of a row are adjacent, f32 norms of the same \
          rows, and f32 codebooks with an entry for every index",
};

/// The element of a packed operand's words.
const WORD: ElemType = ElemType::UInt(UIntKind::U32);
/// The element of a packed operand's norms and codebook.
const TABLE: ElemType = ElemType::Float(FloatKind::F32);

/// A packed cache: both operands at their bit widths, and the keys' fix-up where they carry one.
///
/// Each buffer is a `T`: a caller states the cache in its own tensors and converts it to the
/// default, [`PlainTensor`], which is what a kernel reads: `u32` words whose fields of a row are
/// adjacent, and every norm and codebook in `f32`, the sum's element ([`new`](Self::new)).
#[derive(Debug, Clone)]
pub struct PackedAttentionCache<T = PlainTensor> {
    pub key: PackedAttentionOperand<T>,
    pub value: PackedAttentionOperand<T>,
    pub bits: KvBitWidths,
    pub fixup: Option<QjlFixup<T>>,
}

/// The keys or the values of a packed cache: `words` `[b, kv, s, w]`, each vector's coordinates
/// packed low first as `bits`-wide indices into `codebook`, and the vector scaled by its entry of
/// `norms` `[b, kv, s, 1]`, or laid out as [`KvSource::pages`] states.
///
/// [`KvSource::pages`]: crate::kernels::KvSource::pages
#[derive(Debug, Clone)]
pub struct PackedAttentionOperand<T = PlainTensor> {
    pub words: T,
    pub norms: T,
    pub codebook: T,
}

/// The keys' QJL fix-up: each key's residual length `errs` `[b, kv, s, 1]`, laid out as the keys'
/// norms are, and `sign_codebook`, the codebook its indices read the residual's projected sign
/// through.
#[derive(Debug, Clone)]
pub struct QjlFixup<T = PlainTensor> {
    pub errs: T,
    pub sign_codebook: T,
}

/// What a launch compiles about a packed cache: each operand's bit width, and whether the keys
/// carry the QJL fix-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PackedLayout {
    pub bits: KvBitWidths,
    pub fixup: KeyFixup,
}

impl PackedLayout {
    /// Bytes a key of `coords` coordinates is stored in: its codes, its norm, and its residual
    /// length where the keys carry the fix-up.
    pub fn key_row_bytes(self, coords: usize) -> usize {
        let residual = self.fixup.bits() as usize * TABLE.size();
        Self::codes_bytes(coords, self.bits.key_bits) + TABLE.size() + residual
    }

    /// Bytes a value of `coords` coordinates is stored in: its codes and its norm.
    pub fn value_row_bytes(self, coords: usize) -> usize {
        Self::codes_bytes(coords, self.bits.value_bits) + TABLE.size()
    }
}

impl PackedLayout {
    /// What a microkernel reads of it.
    pub(crate) fn codes(self) -> PackedCodes {
        PackedCodes {
            key_bits: self.bits.key_bits,
            value_bits: self.bits.value_bits,
            key_lookups: 1 + self.fixup.bits() as usize,
        }
    }

    fn codes_bytes(coords: usize, bits: u32) -> usize {
        (coords * bits as usize).div_ceil(u8::BITS as usize)
    }
}

/// The per-coordinate widths a packed cache's codes are stored at: `32 / bits` coordinates share
/// each `u32` word. Keys and values need not agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvBitWidths {
    /// Per-coordinate width of the packed keys.
    pub key_bits: u32,
    /// Per-coordinate width of the packed values.
    pub value_bits: u32,
}

/// Whether a cached vector spends one bit per coordinate on the QJL sign fix-up of its rounding
/// residual.
///
/// Two different algorithms rather than a flag: [`Qjl`](Self::Qjl) emits three extra `O(d²)`
/// passes, writes a second scalar buffer, and shifts every packed index up by one bit. Naming them
/// keeps the choice legible at a call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyFixup {
    /// Round-only (Q_mse): the packed field is entirely the centroid index.
    RoundOnly,
    /// Q_prod: the field's low bit is the sign of the residual's projection, and the residual's
    /// length is stored beside the vector's own.
    Qjl,
}

impl KeyFixup {
    /// Bits per coordinate the fix-up spends, `0` or `1`. The rounding index gets whatever the
    /// packed field has left.
    pub fn bits(self) -> u32 {
        match self {
            KeyFixup::RoundOnly => 0,
            KeyFixup::Qjl => 1,
        }
    }
}

impl PackedAttentionCache {
    /// A packed cache of `key` and `value` at `bits`, the keys carrying `fixup` where there is one.
    ///
    /// [`AttentionTensors::attention`](crate::kernels::AttentionTensors::attention) declines the
    /// caches [`PACKED_CACHE_UNREAD`] names: what a caller converts before handing one over.
    pub fn new(
        key: PackedAttentionOperand,
        value: PackedAttentionOperand,
        bits: KvBitWidths,
        fixup: Option<QjlFixup>,
    ) -> Self {
        Self {
            key,
            value,
            bits,
            fixup,
        }
    }

    /// Coordinates a vector holds: the head dim of the codes.
    pub fn coords(&self) -> usize {
        self.key.words.shape()[3] * 32 / self.bits.key_bits as usize
    }

    /// What a launch over this cache compiles about it.
    pub fn layout(&self) -> PackedLayout {
        PackedLayout {
            bits: self.bits,
            fixup: match self.fixup {
                Some(_) => KeyFixup::Qjl,
                None => KeyFixup::RoundOnly,
            },
        }
    }
}

impl PackedAttentionCache {
    /// Whether the attention reads the cache's buffers as they are: widths it decodes, each
    /// buffer of rank four and of the same rows as the keys' words, `u32` words whose fields of a
    /// row are adjacent, `f32` norms, codebooks and fix-up, and a codebook entry for every index.
    ///
    /// # Errors
    ///
    /// [`PACKED_WIDTH_UNREAD`] and [`PACKED_CACHE_UNREAD`].
    pub(crate) fn admit(&self) -> Result<(), Decline> {
        let widths = [self.bits.key_bits, self.bits.value_bits];
        if !widths.iter().all(|bits| matches!(bits, 2 | 4 | 8)) {
            return Err(PACKED_WIDTH_UNREAD);
        }
        let rows = self.key.words.shape();
        if rows.rank() != 4 {
            return Err(PACKED_CACHE_UNREAD);
        }
        let norms = [&self.key.norms, &self.value.norms]
            .into_iter()
            .chain(self.fixup.as_ref().map(|fixup| &fixup.errs));
        let words = [&self.key.words, &self.value.words];
        let of_the_rows = |buffer: &PlainTensor| {
            let shape = buffer.shape();
            shape.rank() == 4 && shape[..3] == rows[..3]
        };
        if !words.into_iter().all(|words| {
            of_the_rows(words) && words.elem() == WORD && words.binding().strides[3] == 1
        }) {
            return Err(PACKED_CACHE_UNREAD);
        }
        if !norms
            .into_iter()
            .all(|norms| of_the_rows(norms) && norms.elem() == TABLE)
        {
            return Err(PACKED_CACHE_UNREAD);
        }
        let mut codebooks = [
            (&self.key.codebook, self.bits.key_bits),
            (&self.value.codebook, self.bits.value_bits),
        ]
        .into_iter()
        .chain(
            self.fixup
                .as_ref()
                .map(|fixup| (&fixup.sign_codebook, self.bits.key_bits)),
        );
        if !codebooks.all(|(table, bits)| {
            let shape = table.shape();
            table.elem() == TABLE && shape.rank() == 1 && shape[0] >= 1 << bits
        }) {
            return Err(PACKED_CACHE_UNREAD);
        }
        if self.value.words.shape()[3] * 32 / (self.bits.value_bits as usize) < self.coords() {
            return Err(PACKED_CACHE_UNREAD);
        }
        Ok(())
    }
}

impl PackedAttentionCache {
    /// The cache bound under `launcher`, each operand a tile its kernel decodes as it reads it
    /// ([`Tile::decoded`](cubecl::tile::Tile::decoded)): the keys along the head dim `D`, the
    /// values along `DV`, and the keys' fix-up, the same words read through the sign codebook
    /// under the residual lengths, where they carry one. Every operand is read through `pages`
    /// where it is the cache's page table ([`KvSource::pages`](crate::kernels::KvSource::pages)).
    /// The keys and the values are served as many values a load as `widths` settled for them, or
    /// as their layout allows.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] for buffers or a table other than
    /// [`AttentionTensors::attention`](crate::kernels::AttentionTensors::attention) checks first.
    pub(crate) fn bind(
        &self,
        launcher: &Launcher,
        source: &KvSource,
        widths: DualContractOperands<usize>,
    ) -> Result<PackedCacheBinding, Decline> {
        let (key_width, value_width) = (widths.rhs0, widths.rhs1);
        Ok(PackedCacheBinding {
            key: self
                .key
                .bind(launcher, self.bits.key_bits, D, source, key_width)?,
            value: self
                .value
                .bind(launcher, self.bits.value_bits, DV, source, value_width)?,
            fixup: self
                .fixup
                .as_ref()
                .map(|fixup| {
                    let fixup = PackedAttentionOperand {
                        words: self.key.words.clone(),
                        norms: fixup.errs.clone(),
                        codebook: fixup.sign_codebook.clone(),
                    };
                    fixup.bind(launcher, self.bits.key_bits, D, source, key_width)
                })
                .transpose()?,
        })
    }
}

/// The dimension of a codebook's table, its positions: outside every kernel's space.
const CODEBOOK: Dimension = Dimension(7);

impl PackedAttentionOperand {
    /// The operand bound under `launcher` along `[B, KV, S, head]`: its words' `bits`-wide fields
    /// indices into its codebook, each vector under its norm, served at most `widest` values a
    /// load, as its words lie. The norms are paged by `pages` before the words are stated under
    /// them, as a pool's scales must be.
    fn bind(
        &self,
        launcher: &Launcher,
        bits: u32,
        head: Dimension,
        source: &KvSource,
        widest: usize,
    ) -> Result<TileTensorLaunch, Decline> {
        let dimensions = [B, KV, S, head];
        // A norm per vector, `[b, kv, s, 1]`, scales the vector along `[b, kv, s]`.
        let binding = self.norms.binding();
        let rows = self.norms.viewed(Metadata::new(
            binding.shape[..3].to_vec(),
            binding.strides[..3].to_vec(),
        ));
        let norms = launcher
            .arg(rows.into_binding(), TABLE)
            .dimensions(&dimensions[..3])
            .build()
            .or_broken(CHECKED_BY_ATTENTION)?
            .arg();
        let norms = paged(norms, source)?;
        let codebook = TileTensorLaunch::new(
            self.codebook.binding().clone().into_tensor_arg(),
            TABLE,
            1,
            TileSpec::direct(&[CODEBOOK]),
        );
        // A packed binding is stated in the values its words hold.
        let per_word = 32 / bits as usize;
        let binding = self.words.binding();
        let mut shape = binding.shape.to_vec();
        shape[3] *= per_word;
        let strides = binding.strides[..3]
            .iter()
            .map(|stride| stride * per_word)
            .chain([1])
            .collect::<Vec<_>>();
        let values = self.words.viewed(Metadata::new(shape, strides));
        let words = launcher
            .arg(values.into_binding(), ElemType::UInt(UIntKind::U32))
            .dimensions(&dimensions)
            .vectorize(self.words_per_load(head, widest / per_word) * per_word)
            .packed(Field::Index {
                bits: bits as usize,
            })
            .build()
            .or_broken(CHECKED_BY_ATTENTION)?
            .arg()
            .codebook(codebook)
            .or_broken(CHECKED_BY_ATTENTION)?
            .scales(norms);
        paged(words, source)
    }
}

impl PackedAttentionOperand {
    /// The most words, up to `widest`, a load along `head` brings of one row and no other.
    fn words_per_load(&self, head: Dimension, widest: usize) -> usize {
        let mut vectorization = Vectorization::new();
        for alignment in [
            self.words.elem_alignment(),
            ElemAlignment::at_start(self.words.start_bytes(), WORD.size()),
        ] {
            vectorization.require(VectorRequirement::Aligned {
                operand: head,
                alignment,
            });
        }
        vectorization.width(head, |_| widest)
    }
}

/// `operand`, a buffer over `[B, KV, S, ·]`, read through `source`'s page table where there is
/// one ([`KvSource::to_page_table`]).
fn paged(operand: TileTensorLaunch, source: &KvSource) -> Result<TileTensorLaunch, Decline> {
    match source.to_page_table() {
        Some(table) => operand
            .indexed_covering(table, Indexing::Coordinate(B))
            .or_broken(CHECKED_BY_ATTENTION),
        None => Ok(operand),
    }
}

/// What every packed binding rests on, checked by
/// [`AttentionTensors::attention`](crate::kernels::AttentionTensors::attention).
const CHECKED_BY_ATTENTION: &str =
    "a packed cache and its table are as AttentionTensors::attention checks them";
