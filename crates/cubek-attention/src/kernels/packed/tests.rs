//! Packed caches read on a device: every reader against the host's decode, and the pages each
//! reads.

use crate::AttentionStrategy;
use crate::kernels::test_support::{assert_past_reads_as_within, attention_into, execute, written};
use crate::kernels::*;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::zspace::Shape;
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::{
    HostAttention, HostData, HostDataType, HostDataVec, PackedVectors, TestInput, TestOutcome,
    ValidationResult,
};
use std::collections::HashSet;

const SEQUENCES_COUNT: usize = 3;
const KV_HEADS_COUNT: usize = 2;
/// Query heads a key head serves.
const GROUP_HEADS_COUNT: usize = 2;
/// Coordinates a packed key or value holds: at four bits, several words to some units of a key and
/// none to others.
const COORDS_COUNT: usize = 160;
const FOUR_BITS: KvBitWidths = KvBitWidths {
    key_bits: 4,
    value_bits: 4,
};
const EIGHT_BITS: KvBitWidths = KvBitWidths {
    key_bits: 8,
    value_bits: 8,
};
const EIGHT_BIT_KEYS_FOUR_BIT_VALUES: KvBitWidths = KvBitWidths {
    key_bits: 8,
    value_bits: 4,
};
/// Positions a page holds: no multiple of any step of keys a routine walks, so a step's window
/// straddles pages.
const PAGE_POSITIONS_COUNT: usize = 6;
/// Pages a row of the table names: 300 positions, so the cubes splitting a sequence's keys
/// each walk several steps.
const ROW_PAGES_COUNT: usize = 50;
/// Pages of the pool: page 0 the null page, and pages no sequence names among the rest.
const POOL_PAGES_COUNT: usize = 89;
/// How far apart the pool places a sequence's consecutive pages: coprime with the pool's other
/// pages, so every one is reached once.
const SCATTER_STRIDE_PAGES: usize = 31;
/// Keys each sequence attends, every one ending inside a page.
const LENGTHS: [u32; SEQUENCES_COUNT] = [293, 151, 40];
/// Queries each sequence has where its queries lie end to end, the last of its keys.
const RUN_QUERIES: [usize; SEQUENCES_COUNT] = [4, 3, 1];
/// The most an output differs from the host's, its query and decoded lines rounded to `f16`.
const TOLERANCE: f32 = 5e-3;

const STAGED_CUBE: AttentionKernel = AttentionKernel::CubeStaged;
const LAST_ARRIVAL_SHUFFLE: AttentionKernel = AttentionKernel::HypercubeLastArrivalShuffle;
const SECOND_LAUNCH_SHUFFLE: AttentionKernel = AttentionKernel::HypercubeShufflePartial;
/// The kernels that read round-only keys at a decode step.
const ROUND_ONLY_DECODE_READERS: [AttentionKernel; 3] =
    [STAGED_CUBE, LAST_ARRIVAL_SHUFFLE, SECOND_LAUNCH_SHUFFLE];
/// The kernels that read keys under the QJL fix-up at a decode step.
const QJL_DECODE_READERS: [AttentionKernel; 2] = [LAST_ARRIVAL_SHUFFLE, SECOND_LAUNCH_SHUFFLE];
/// The kernels that read round-only keys under queries that lie end to end.
const QUERY_RUN_READERS: [AttentionKernel; 1] = [STAGED_CUBE];

/// What a paged case reads: its keys' fix-up and how its queries are stated.
#[derive(Clone, Copy, Debug)]
enum PagedCaseKind {
    /// Round-only keys, one query a sequence seeing every attended key.
    RoundOnlyDecode,
    /// Keys under the QJL fix-up, one query a sequence seeing every attended key.
    QjlDecode,
    /// Round-only keys, [`RUN_QUERIES`] queries a sequence end to end, causal.
    RoundOnlyRuns,
}

impl PagedCaseKind {
    const ALL: [Self; 3] = [Self::RoundOnlyDecode, Self::QjlDecode, Self::RoundOnlyRuns];

    fn fixup(self) -> KeyFixup {
        match self {
            Self::QjlDecode => KeyFixup::Qjl,
            Self::RoundOnlyDecode | Self::RoundOnlyRuns => KeyFixup::RoundOnly,
        }
    }

    fn readers(self) -> &'static [AttentionKernel] {
        match self {
            Self::RoundOnlyDecode => &ROUND_ONLY_DECODE_READERS,
            Self::QjlDecode => &QJL_DECODE_READERS,
            Self::RoundOnlyRuns => &QUERY_RUN_READERS,
        }
    }

    /// Queries each sequence has.
    fn runs(self) -> [usize; SEQUENCES_COUNT] {
        match self {
            Self::RoundOnlyRuns => RUN_QUERIES,
            Self::RoundOnlyDecode | Self::QjlDecode => [1; SEQUENCES_COUNT],
        }
    }

    /// Coordinates of a query and of a key's line: twice a vector's under the fix-up.
    fn line_coords(self) -> usize {
        COORDS_COUNT * (1 + self.fixup().bits() as usize)
    }

    fn scoring(self) -> AttentionScoring {
        let visibility = match self {
            Self::RoundOnlyRuns => AttentionVisibility::Causal {
                anchor: QueryPlacement::Last,
            },
            Self::RoundOnlyDecode | Self::QjlDecode => AttentionVisibility::All,
        };
        AttentionScoring::standard(visibility)
    }

    /// Every query's coordinates, row after row of `[Σ q_b, h, d]`, rounded to `f16`.
    fn query_values(self) -> Vec<f32> {
        let count: usize = self.runs().iter().sum::<usize>()
            * KV_HEADS_COUNT
            * GROUP_HEADS_COUNT
            * self.line_coords();
        (0..count)
            .map(|at| half::f16::from_f32(unit(at, 9) * 2. - 1.).to_f32())
            .collect()
    }

    /// The queries on `client`, each sequence attending its entry of `lengths`: dense
    /// `[b, h, 1, d]` at a decode step, end to end otherwise.
    fn queries(self, client: &Client, lengths: &[u32; SEQUENCES_COUNT]) -> AttentionQueries {
        let heads = KV_HEADS_COUNT * GROUP_HEADS_COUNT;
        let lengths = PlainTensor::from_u32s(client, &[SEQUENCES_COUNT], lengths);
        let query = |shape: &[usize]| {
            PlainTensor::from_handle(
                TestInput::builder(client.clone(), Shape::from(shape.to_vec()))
                    .dtype(half::f16::elem_type_native())
                    .custom(self.query_values())
                    .generate_without_host_data(),
            )
        };
        let ends: Vec<u32> = self
            .runs()
            .iter()
            .scan(0, |end, &run| {
                *end += run as u32;
                Some(*end)
            })
            .collect();
        match self {
            Self::RoundOnlyRuns => AttentionQueries::Packed {
                query: query(&[
                    ends[SEQUENCES_COUNT - 1] as usize,
                    heads,
                    self.line_coords(),
                ]),
                ends: PlainTensor::from_u32s(client, &[SEQUENCES_COUNT], &ends),
                longest: RUN_QUERIES.into_iter().max().unwrap_or(0),
                lengths,
            },
            Self::RoundOnlyDecode | Self::QjlDecode => AttentionQueries::Dense {
                query: query(&[SEQUENCES_COUNT, heads, 1, self.line_coords()]),
                lengths,
            },
        }
    }
}

/// A value of `[0, 1)` drawn from position `at` and `salt`, the same on every call.
fn unit(at: usize, salt: u64) -> f32 {
    (noise(at, salt) % 4096) as f32 / 4096.
}

fn noise(at: usize, salt: u64) -> u64 {
    (at as u64 + 1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(salt.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        >> 32
}

/// `values` as `f32`s of `shape` on `client`.
fn on_device(client: &Client, shape: &[usize], values: Vec<f32>) -> PlainTensor {
    PlainTensor::from_handle(
        TestInput::builder(client.clone(), Shape::from(shape.to_vec()))
            .dtype(f32::elem_type_native())
            .custom(values)
            .generate_without_host_data(),
    )
}

/// Words a vector takes, its coordinates packed in fields of `field_bits`.
fn words_per_vector(field_bits: u32) -> usize {
    COORDS_COUNT * field_bits as usize / 32
}

/// A packed cache in a pool of [`POOL_PAGES_COUNT`] pages, on the host: every page filled,
/// the null page and the pages no sequence names as any other, so a read through the wrong page
/// or past a sequence's length reads values the host does not attend.
struct PagedPool {
    pub bits: KvBitWidths,
    pub key_words: Vec<u32>,
    pub key_norms: Vec<f32>,
    pub value_words: Vec<u32>,
    pub value_norms: Vec<f32>,
    /// The keys' residual lengths under the QJL fix-up.
    pub errs: Vec<f32>,
    pub key_codebook: Vec<f32>,
    pub value_codebook: Vec<f32>,
    pub sign_codebook: Vec<f32>,
    /// `[b, ROW_PAGES_COUNT]`: each sequence's pages, as many as its length reaches, scattered
    /// over the pool, then the null page, page 0.
    pub table: Vec<u32>,
}

impl PagedPool {
    fn new() -> Self {
        Self::packed_in(FOUR_BITS)
    }

    /// The pool, its coordinates packed in fields of `bits`.
    fn packed_in(bits: KvBitWidths) -> Self {
        let vectors = POOL_PAGES_COUNT * KV_HEADS_COUNT * PAGE_POSITIONS_COUNT;
        let words = |salt, field_bits| -> Vec<u32> {
            (0..vectors * words_per_vector(field_bits))
                .map(|at| noise(at, salt) as u32)
                .collect()
        };
        let norms = |salt| -> Vec<f32> { (0..vectors).map(|at| 0.5 + unit(at, salt)).collect() };
        let codebook = |salt, field_bits: u32| -> Vec<f32> {
            (0..1 << field_bits)
                .map(|at| unit(at, salt) * 2. - 1.)
                .collect()
        };
        Self {
            bits,
            key_words: words(1, bits.key_bits),
            key_norms: norms(2),
            value_words: words(3, bits.value_bits),
            value_norms: norms(4),
            errs: norms(5),
            key_codebook: codebook(6, bits.key_bits),
            value_codebook: codebook(7, bits.value_bits),
            sign_codebook: codebook(8, bits.key_bits),
            table: Self::table(),
        }
    }

    fn table() -> Vec<u32> {
        let mut placed = 0;
        let mut table = Vec::with_capacity(SEQUENCES_COUNT * ROW_PAGES_COUNT);
        for length in LENGTHS {
            let used = (length as usize).div_ceil(PAGE_POSITIONS_COUNT);
            table.extend(
                (placed..placed + used).map(|page| {
                    ((page * SCATTER_STRIDE_PAGES) % (POOL_PAGES_COUNT - 1) + 1) as u32
                }),
            );
            table.extend(core::iter::repeat_n(0, ROW_PAGES_COUNT - used));
            placed += used;
        }
        table
    }

    /// The pool on `client`, read through its table, the keys under `fixup`.
    fn source(&self, client: &Client, fixup: KeyFixup) -> KvSource {
        let rows = [POOL_PAGES_COUNT, KV_HEADS_COUNT, PAGE_POSITIONS_COUNT];
        let pages =
            PlainTensor::from_u32s(client, &[SEQUENCES_COUNT, ROW_PAGES_COUNT], &self.table);
        let vectors: Vec<usize> = (0..rows.iter().product()).collect();
        KvSource::new(self.cache(client, fixup, rows, &vectors)).paged(pages)
    }

    /// The positions each sequence's row of the table names, laid end to end on `client` as
    /// `[b, kv, s, ·]`, the keys under `fixup`.
    fn sequences(&self, client: &Client, fixup: KeyFixup) -> KvSource {
        let positions = ROW_PAGES_COUNT * PAGE_POSITIONS_COUNT;
        let vectors: Vec<usize> = (0..SEQUENCES_COUNT)
            .flat_map(|sequence| (0..KV_HEADS_COUNT).map(move |kv| (sequence, kv)))
            .flat_map(|(sequence, kv)| {
                (0..positions).map(move |position| self.vector(sequence, kv, position))
            })
            .collect();
        let rows = [SEQUENCES_COUNT, KV_HEADS_COUNT, positions];
        KvSource::new(self.cache(client, fixup, rows, &vectors))
    }

    /// The pool's `vectors`, in order, laid out as `rows` on `client`, the keys under `fixup`.
    fn cache(
        &self,
        client: &Client,
        fixup: KeyFixup,
        rows: [usize; 3],
        vectors: &[usize],
    ) -> AttentionCache {
        let table = |values: &[f32]| on_device(client, &[values.len()], values.to_vec());
        let lengths = |values: &[f32]| {
            let lengths = vectors.iter().map(|&vector| values[vector]).collect();
            on_device(client, &[&rows[..], &[1]].concat(), lengths)
        };
        let operand = |words: &[u32], norms: &[f32], codebook: &[f32], field_bits| {
            let words_per_vector = words_per_vector(field_bits);
            let words: Vec<u32> = vectors
                .iter()
                .flat_map(|vector| &words[vector * words_per_vector..][..words_per_vector])
                .copied()
                .collect();
            PackedAttentionOperand {
                words: PlainTensor::from_u32s(
                    client,
                    &[&rows[..], &[words_per_vector]].concat(),
                    &words,
                ),
                norms: lengths(norms),
                codebook: table(codebook),
            }
        };
        let fixup = match fixup {
            KeyFixup::Qjl => Some(QjlFixup {
                errs: lengths(&self.errs),
                sign_codebook: table(&self.sign_codebook),
            }),
            KeyFixup::RoundOnly => None,
        };
        AttentionCache::Packed(PackedAttentionCache::new(
            operand(
                &self.key_words,
                &self.key_norms,
                &self.key_codebook,
                self.bits.key_bits,
            ),
            operand(
                &self.value_words,
                &self.value_norms,
                &self.value_codebook,
                self.bits.value_bits,
            ),
            self.bits,
            fixup,
        ))
    }

    /// The vector of key head `kv` at position `position` of sequence `sequence`, in the pool.
    fn vector(&self, sequence: usize, kv: usize, position: usize) -> usize {
        let page = self.table[sequence * ROW_PAGES_COUNT + position / PAGE_POSITIONS_COUNT];
        (page as usize * KV_HEADS_COUNT + kv) * PAGE_POSITIONS_COUNT
            + position % PAGE_POSITIONS_COUNT
    }

    /// The attention `kind` states over the pool, as the host computes it over the decoded
    /// vectors each query sees: the output `[b, 1, h, dv]` at a decode step, `[Σ q_b, h, dv]`
    /// under queries end to end.
    fn reference(&self, kind: PagedCaseKind) -> HostData {
        let packed = |words, norms, codebook, bits| PackedVectors {
            words,
            norms,
            codebook,
            bits,
            coords: COORDS_COUNT,
        };
        let keys = packed(
            &self.key_words,
            &self.key_norms,
            &self.key_codebook,
            self.bits.key_bits,
        );
        let fixup = packed(
            &self.key_words,
            &self.errs,
            &self.sign_codebook,
            self.bits.key_bits,
        );
        let values = packed(
            &self.value_words,
            &self.value_norms,
            &self.value_codebook,
            self.bits.value_bits,
        );
        let host = HostAttention {
            scale: kind.scoring().scale.value_for_head_dim(COORDS_COUNT) as f64,
        };
        let (heads, line) = (KV_HEADS_COUNT * GROUP_HEADS_COUNT, kind.line_coords());
        let queries = kind.query_values();
        let mut out = Vec::new();
        let mut row = 0;
        for (sequence, (&length, run)) in LENGTHS.iter().zip(kind.runs()).enumerate() {
            for i in 0..run {
                let seen: Vec<usize> = (0..=length as usize - run + i).collect();
                for h in 0..heads {
                    let kv = h / GROUP_HEADS_COUNT;
                    let at = (row * heads + h) * line;
                    let query: Vec<f64> =
                        queries[at..at + line].iter().map(|&q| q as f64).collect();
                    let key = |j, d| {
                        let vector = self.vector(sequence, kv, j);
                        match d < COORDS_COUNT {
                            true => keys.decoded(vector, d),
                            false => fixup.decoded(vector, d - COORDS_COUNT),
                        }
                    };
                    let value = |j, c| values.decoded(self.vector(sequence, kv, j), c);
                    out.extend(host.attend(&query, &seen, key, value, COORDS_COUNT).out);
                }
                row += 1;
            }
        }
        let out: Vec<f32> = out.into_iter().map(|value| value as f32).collect();
        let shape: Vec<usize> = match kind {
            PagedCaseKind::RoundOnlyRuns => vec![row, heads, COORDS_COUNT],
            PagedCaseKind::RoundOnlyDecode | PagedCaseKind::QjlDecode => {
                vec![SEQUENCES_COUNT, 1, heads, COORDS_COUNT]
            }
        };
        HostData::row_major(HostDataVec::F32(out), Shape::from(shape))
    }
}

/// The attention `kind` states over a paged pool, on `client`, and its output.
fn paged_attention(
    client: &Client,
    pool: &PagedPool,
    kind: PagedCaseKind,
) -> (AttentionTensors, TensorHandle) {
    attention_attending(client, pool, kind, &LENGTHS)
}

/// [`paged_attention`], each sequence attending its entry of `lengths`.
fn attention_attending(
    client: &Client,
    pool: &PagedPool,
    kind: PagedCaseKind,
    lengths: &[u32; SEQUENCES_COUNT],
) -> (AttentionTensors, TensorHandle) {
    attention_into(
        client,
        kind.queries(client, lengths),
        pool.source(client, kind.fixup()),
        kind.scoring(),
    )
    .expect("the case's tensors are verified")
}

/// `kernel`'s read of the paged pool `kind` states, against the host's attention over the
/// vectors each query sees through the table. A kernel that declines on this device, and a
/// device without the committed plane width every packed reader runs on, report a skip.
fn check_paged_read(kind: PagedCaseKind, kernel: AttentionKernel) {
    let client: Client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    if let Err(decline) = hw.plane_dim() {
        let why = format!("no packed reader runs on this device: {decline:?}");
        return TestOutcome::Validated(ValidationResult::Skipped(why)).enforce();
    }
    let pool = PagedPool::new();
    let (tensors, out) = paged_attention(&client, &pool, kind);
    match execute(AttentionStrategy::Specific(kernel), tensors) {
        Ok(()) => cubek_test_utils::assert_equals_approx(
            &HostData::from_tensor_handle(&client, out, HostDataType::F32),
            &pool.reference(kind),
            TOLERANCE,
        )
        .as_test_outcome()
        .enforce(),
        Err(decline) => TestOutcome::refused(&kernel, &decline).enforce(),
    }
}

#[test]
fn the_staged_cube_reads_round_only_pages_at_a_decode_step() {
    check_paged_read(PagedCaseKind::RoundOnlyDecode, STAGED_CUBE);
}

#[test]
fn the_last_arrival_shuffle_reads_round_only_pages_at_a_decode_step() {
    check_paged_read(PagedCaseKind::RoundOnlyDecode, LAST_ARRIVAL_SHUFFLE);
}

#[test]
fn the_second_launch_shuffle_reads_round_only_pages_at_a_decode_step() {
    check_paged_read(PagedCaseKind::RoundOnlyDecode, SECOND_LAUNCH_SHUFFLE);
}

#[test]
fn the_last_arrival_shuffle_reads_qjl_pages_at_a_decode_step() {
    check_paged_read(PagedCaseKind::QjlDecode, LAST_ARRIVAL_SHUFFLE);
}

#[test]
fn the_second_launch_shuffle_reads_qjl_pages_at_a_decode_step() {
    check_paged_read(PagedCaseKind::QjlDecode, SECOND_LAUNCH_SHUFFLE);
}

#[test]
fn the_staged_cube_reads_round_only_pages_under_query_runs() {
    check_paged_read(PagedCaseKind::RoundOnlyRuns, STAGED_CUBE);
}

/// The first setting `kernel` lists of each of its planes: a plane is what decodes the lines it
/// reads, whatever the planes and the cubes that share the keys with it.
fn setting_of_each_plane(hw: &Hardware, kernel: AttentionKernel) -> Vec<AttentionRoutineSettings> {
    let mut planes = HashSet::new();
    AttentionExecutor::settings(hw, kernel)
        .into_iter()
        .filter(|settings| {
            planes.insert(match settings {
                AttentionRoutineSettings::HypercubeLastArrivalShuffle(settings) => {
                    settings.microkernel.cube.plane.to_string()
                }
                AttentionRoutineSettings::CubeStaged(settings) => {
                    settings.microkernel.plane.to_string()
                }
                _ => panic!("{kernel} reads no packed cache here"),
            })
        })
        .collect()
}

/// Every plane of `kernel`, which a race over a packed cache may elect a setting of, against the
/// host's attention over the vectors `kind` attends, packed in fields of `bits`, in pages and laid
/// end to end. A setting that declines on this device is left out, and a kernel none of whose
/// settings serve reports a skip.
fn check_every_plane(kind: PagedCaseKind, kernel: AttentionKernel, bits: KvBitWidths) {
    let client: Client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let pool = PagedPool::packed_in(bits);
    let expected = pool.reference(kind);
    let mut served = 0;
    let settings = setting_of_each_plane(&hw, kernel);
    for settings in &settings {
        let strategy = AttentionStrategy::Configured(*settings);
        for source in [
            pool.source(&client, kind.fixup()),
            pool.sequences(&client, kind.fixup()),
        ] {
            let lies = source.layout();
            let queries = kind.queries(&client, &LENGTHS);
            match written(&client, strategy, queries, source, kind.scoring()) {
                Ok(actual) => {
                    let checked =
                        cubek_test_utils::assert_equals_approx(&actual, &expected, TOLERANCE);
                    assert!(
                        matches!(checked, ValidationResult::Pass),
                        "{settings} over {lies:?}: {checked:?}"
                    );
                    served += 1;
                }
                Err(decline) => {
                    assert!(!decline.is_broken(), "{settings} over {lies:?}: {decline}");
                }
            }
        }
    }
    if served == 0 {
        let why = format!("none of the {} settings of {kernel} serve", settings.len());
        TestOutcome::Validated(ValidationResult::Skipped(why)).enforce();
    }
}

#[test]
fn every_last_arrival_plane_reads_four_bit_round_only_keys() {
    check_every_plane(
        PagedCaseKind::RoundOnlyDecode,
        LAST_ARRIVAL_SHUFFLE,
        FOUR_BITS,
    );
}

#[test]
fn every_last_arrival_plane_reads_eight_bit_round_only_keys() {
    check_every_plane(
        PagedCaseKind::RoundOnlyDecode,
        LAST_ARRIVAL_SHUFFLE,
        EIGHT_BITS,
    );
}

#[test]
fn every_last_arrival_plane_reads_four_bit_qjl_keys() {
    check_every_plane(PagedCaseKind::QjlDecode, LAST_ARRIVAL_SHUFFLE, FOUR_BITS);
}

#[test]
fn every_last_arrival_plane_reads_eight_bit_qjl_keys() {
    check_every_plane(PagedCaseKind::QjlDecode, LAST_ARRIVAL_SHUFFLE, EIGHT_BITS);
}

#[test]
fn every_last_arrival_plane_reads_keys_wider_than_their_values() {
    let bits = EIGHT_BIT_KEYS_FOUR_BIT_VALUES;
    check_every_plane(PagedCaseKind::RoundOnlyDecode, LAST_ARRIVAL_SHUFFLE, bits);
}

#[test]
fn every_staged_plane_reads_eight_bit_keys_under_query_runs() {
    check_every_plane(PagedCaseKind::RoundOnlyRuns, STAGED_CUBE, EIGHT_BITS);
}

/// A length past the keys a sequence's row of the table reaches attends as a length of those
/// keys, for every reader of every case: the staged cube, and both hypercube shuffles decoding
/// their keys at a decode step, round-only and under the QJL fix-up, and causal runs of
/// queries end to end.
#[test]
fn a_length_past_the_pages_attends_the_pages() {
    let keys = (ROW_PAGES_COUNT * PAGE_POSITIONS_COUNT) as u32;
    check_past_reads(|client, kind, past| {
        let length = match past {
            true => 3 * keys,
            false => keys,
        };
        attention_attending(client, &PagedPool::new(), kind, &[length; SEQUENCES_COUNT])
    });
}

/// A page of a sequence's row of the table past the pool reads the pool's last page, for every
/// reader of every case: the same as an entry naming that page.
#[test]
fn a_page_past_the_pool_reads_its_last_page() {
    check_past_reads(|client, kind, past| {
        let mut pool = PagedPool::new();
        pool.table[0] = match past {
            true => 100 * POOL_PAGES_COUNT as u32,
            false => POOL_PAGES_COUNT as u32 - 1,
        };
        paged_attention(client, &pool, kind)
    });
}

/// Every reader of every case on the tensors `attend` states with a value past its range where
/// told so, against the same within range
/// ([`assert_past_reads_as_within`]).
/// A device without the committed plane width every packed reader runs on reports a skip.
fn check_past_reads(
    attend: impl Fn(&Client, PagedCaseKind, bool) -> (AttentionTensors, TensorHandle),
) {
    let client: Client = cubecl::test_device().client();
    if let Err(decline) = Hardware::from_client(&client).plane_dim() {
        let why = format!("no packed reader runs on this device: {decline:?}");
        return TestOutcome::Validated(ValidationResult::Skipped(why)).enforce();
    }
    for kind in PagedCaseKind::ALL {
        let readers: Vec<(String, AttentionStrategy)> = kind
            .readers()
            .iter()
            .map(|&kernel| (kernel.to_string(), AttentionStrategy::Specific(kernel)))
            .collect();
        assert_past_reads_as_within(&readers, &[kind], |strategy, kind, past| {
            let (tensors, out) = attend(&client, kind, past);
            execute(strategy, tensors)?;
            Ok(HostData::from_tensor_handle(
                &client,
                out,
                HostDataType::F32,
            ))
        });
    }
}

/// No kernel but a case's readers reads its paged pool: each other one declines it as a pool it
/// does not read, and none finds it broken.
#[test]
fn no_kernel_but_the_readers_reads_a_paged_pool() {
    let client: Client = cubecl::test_device().client();
    let pool = PagedPool::new();
    let read: Vec<(PagedCaseKind, AttentionKernel)> = PagedCaseKind::ALL
        .into_iter()
        .flat_map(|kind| AttentionKernel::ALL.map(move |kernel| (kind, kernel)))
        .filter(|(kind, kernel)| !kind.readers().contains(kernel))
        .filter(|&(kind, kernel)| {
            let (tensors, _) = paged_attention(&client, &pool, kind);
            execute(AttentionStrategy::Specific(kernel), tensors)
                .err()
                .is_none_or(|decline| decline.is_broken())
        })
        .collect();
    assert!(
        read.is_empty(),
        "read, or found broken, by a kernel outside its readers: {read:?}"
    );
}
