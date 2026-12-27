mod microkernel;

use crate::attention::plane::{PlaneShuffleAttentionMicrokernelSettings, StepReads};
use crate::attention::{
    AttentionCacheKind, AttentionMicrokernel, AttentionOperand, AttentionOperands,
    AttentionStagingCount, AttentionWorkItem, CacheOrder, G, Q, S, StepRange, VisibleKeys,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{CopyEngine, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::{Levels, Space};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, CubeStaging, KernelEstimate, Microkernel, UnitWork,
};

/// A few rows of one head a plane owns in its units' registers, the head and value dims split
/// between the units: each step of keys is read straight from where it lies, scored, taken into
/// the rows' softmax and summed against its values with no shared memory and no barrier.
///
/// What few rows against many keys want, a decode step's above all: the rows are too few to fill
/// a matrix instruction, and each key is read by one plane only, so staging it buys nothing. The
/// plane's units form teams of [`units_per_key`](PlaneShuffleAttentionMicrokernelSettings) units,
/// each team scoring its own keys of every step: a unit holds every `units_per_key`-th line of
/// each row's query and output, a key's score is its team's partial dots summed across the team,
/// and every team keeps its own softmax state until `close` merges them.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShuffleAttentionMicrokernel {
    /// Rows the plane holds.
    #[cube(comptime)]
    seq_q: usize,
    /// Units of a team, which share one key.
    #[cube(comptime)]
    units_per_key: usize,
    /// Keys each team reads at once.
    #[cube(comptime)]
    keys_in_flight: usize,
    /// Teams a plane holds: the device's plane width over the units each team puts on a key, the
    /// stride between one team's keys of a step. A count a blueprint holds, an exception to the
    /// crate's rule: the teams' partials are summed across exactly this many lanes.
    #[cube(comptime)]
    teams: usize,
}

#[cube]
impl PlaneShuffleAttentionMicrokernel {
    /// One plane's rows: each step of `steps` read where it lies into the rows, a few keys in
    /// flight a team, then the rows written normalized into `out`, and each row's logsumexp where
    /// the caller asks for it. Run by one plane, whose units call it together; it issues no
    /// barrier.
    ///
    /// `rows` holds the plane's rows: the region the plane owns, or a cube's whose planes each take
    /// their window of it, its walk the steps of keys; `out`, `logsumexp` and `query` are windowed
    /// to it. The query is read in `E` and the output written in `EO`, the
    /// keys and values in what `key` and `value` read them in, `value_dim` elements a value, each
    /// row seeing the keys `visible` admits.
    ///
    /// # Assumptions
    ///
    /// - The plane's rows span this microkernel's [`tiling`](Self::tiling), `query` spans a static
    ///   `Q` extent covering `rows`, and `steps.first_step + steps.step_count <= rows.walk().total()`.
    ///
    /// # Guarantees
    ///
    /// - Each row of `out` that sees a key holds `softmax(query · keyᵀ · scale) · value` over the
    ///   keys of `steps` that `visible` admits it, normalized, and its row of `logsumexp`, where
    ///   it is given, the log-sum-exp of those scores.
    /// - Writes every row of `out`, and of `logsumexp` where it is given, and no other cell.
    #[allow(clippy::too_many_arguments)]
    pub fn attention<EA: Float, E: Float, EO: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
        &self,
        rows: &Region,
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        query: &Tile,
        key: &K,
        value: &L,
        visible: &VisibleKeys,
        steps: StepRange,
        scale: EA,
        #[comptime] value_dim: usize,
    ) {
        microkernel::plane_shuffle_attention_microkernel::<EA, E, EO, N, K, L>(
            rows,
            out,
            logsumexp,
            query,
            key,
            value,
            visible,
            steps,
            scale,
            value_dim,
            comptime!(PlaneShuffleAttentionMicrokernel {
                seq_q: self.seq_q,
                units_per_key: self.units_per_key,
                keys_in_flight: self.keys_in_flight,
                teams: self.teams,
            }),
        )
    }
}

/// Its settings.
impl core::fmt::Display for PlaneShuffleAttentionMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.listed_as().fmt(f)
    }
}

impl Microkernel for PlaneShuffleAttentionMicrokernel {
    type WorkItem = AttentionWorkItem;
    type Settings = PlaneShuffleAttentionMicrokernelSettings;
    type Operand = AttentionOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "the plane shuffle sums a key's partial dots across its team, \
         which needs a plane width the device commits to and its settings' units per key divide, \
         a power of two, and holds at most `PlaneShuffleAttentionMicrokernel::MAX_ROWS` rows";

    /// A star off the default: eight rows a plane, thirty-two units on a key, four keys in flight.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        let lead = Self::Settings::DEFAULT;
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        vec![
            lead,
            Self::Settings {
                seq_q: count(8),
                ..lead
            },
            Self::Settings {
                units_per_key: count(32),
                ..lead
            },
            Self::Settings {
                keys_in_flight: count(4),
                ..lead
            },
        ]
    }

    /// The one its settings size, where the device commits to a plane width that the units per
    /// key divide, its teams summing their partials across exactly that many lanes, and its rows
    /// are at most 8. The width is a power of two, and so the units
    /// per key that divide it: a team is the lanes a mask of the low bits groups.
    fn candidates(
        hw: &Hardware,
        _item: &AttentionWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let settings = *settings;
        let width = hw.plane_dim().ok().map(|width| width as usize);
        width
            .filter(|width| {
                width.is_power_of_two()
                    && width.is_multiple_of(settings.units_per_key.get())
                    && settings.seq_q.get() <= Self::MAX_ROWS
            })
            .map(|width| Self {
                seq_q: settings.seq_q.get(),
                units_per_key: settings.units_per_key.get(),
                keys_in_flight: settings.keys_in_flight.get(),
                teams: width / settings.units_per_key,
            })
            .into_iter()
    }

    /// The query, keys and values lined alike: a unit's line of a row's query meets the same
    /// line of each key, and its line of the row's output sums the same line of each value.
    fn vectorize(&self, _cube_space: &Space, vectorization: &mut Vectorization<AttentionOperand>) {
        for operand in [
            AttentionOperand::Key,
            AttentionOperand::Value,
            AttentionOperand::Out,
        ] {
            vectorization.require(VectorRequirement::Together {
                operand,
                with: AttentionOperand::Query,
            });
        }
    }

    /// Its plane's reads, each key and value once for the plane's rows, a step in flight; and its
    /// units' work, in registers on the device's vector arithmetic.
    fn estimate(
        &self,
        item: &AttentionWorkItem,
        cube_space: &Space,
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.staging = Some(plane_staging(self.seq_kv(), item, cube_space));
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: registers_per_unit(self.listed_as(), item),
        });
    }
}

impl AttentionMicrokernel for PlaneShuffleAttentionMicrokernel {
    /// A unit reads a key's lines along the head dim and a value's along the value dim.
    fn cache_order(&self) -> CacheOrder {
        CacheOrder::AS_STORED
    }
}

/// What a cube holding it on its planes reads of it.
impl PlaneShuffleAttentionMicrokernel {
    /// What the routines whose cubes hold it are named after.
    pub const NAME: &'static str = "shuffle";

    /// Units the plane holds: its teams, each of its units per key.
    pub fn units(&self) -> usize {
        self.teams * self.units_per_key
    }

    /// Its rows of one head against a step of keys, the head and value dims whole. The plane's
    /// units lie over them in teams it places itself.
    pub fn tiling(&self) -> Levels {
        plane_tiling(self.seq_q(), self.seq_kv())
    }

    /// Rows the plane holds, of one head.
    pub fn seq_q(&self) -> usize {
        self.seq_q
    }

    /// Every team's keys in flight.
    pub fn seq_kv(&self) -> usize {
        self.teams * self.keys_in_flight
    }

    /// None: its rows and their keys stay in registers.
    pub fn window_bytes(&self, _item: &AttentionWorkItem) -> usize {
        0
    }
}

impl PlaneShuffleAttentionMicrokernel {
    /// The most rows a plane holds: each row's query and output lines sit in every unit's
    /// registers, so past this many the registers, not the keys, bound the kernel.
    pub(crate) const MAX_ROWS: usize = 8;
}

impl PlaneShuffleAttentionMicrokernel {
    /// Units of a team, which share one key.
    pub(crate) fn units_per_key(&self) -> usize {
        self.units_per_key
    }

    /// Keys each team reads at once.
    pub(crate) fn keys_in_flight(&self) -> usize {
        self.keys_in_flight
    }

    /// Teams a plane holds.
    pub(crate) fn teams(&self) -> usize {
        self.teams
    }

    /// The settings it was resolved from, which tell its candidates apart.
    pub(crate) fn listed_as(&self) -> PlaneShuffleAttentionMicrokernelSettings {
        let count = |count: usize| NonZeroUsize::new(count).expect("a resolved count is positive");
        PlaneShuffleAttentionMicrokernelSettings {
            seq_q: count(self.seq_q),
            units_per_key: count(self.units_per_key),
            keys_in_flight: count(self.keys_in_flight),
        }
    }
}

/// `seq_q` rows of one head against a step of `seq_kv` keys, the head and value dims whole.
fn plane_tiling(seq_q: usize, seq_kv: usize) -> Levels {
    Levels::leaf(&[(Q, seq_q), (G, 1), (S, seq_kv)])
}

/// What one plane reads of each operand over `cube_space`: each key and value of its walk once
/// for its rows, `seq_kv` keys a step, a step in flight.
fn plane_staging(seq_kv: usize, item: &AttentionWorkItem, cube_space: &Space) -> CubeStaging {
    let count = AttentionStagingCount {
        seq_kv,
        ring: AttentionStagingCount::UNPIPELINED,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
        runs: AttentionOperands {
            query: item.head_dim,
            key: item.head_dim,
            value: item.val_dim,
            out: item.val_dim,
        },
        readers: AttentionOperands {
            query: 1,
            key: 1,
            value: 1,
            out: 1,
        },
    };
    count.staging(item, cube_space)
}

/// 32-bit registers one unit at `settings` keeps for `item`: its lines of every row's query and
/// output and their softmax state, and the lines of each key in flight, a packed cache's as the
/// words that store them beside the key's and the value's norms and the key's dot with every row.
/// The compiler adds addressing on top.
fn registers_per_unit(
    settings: PlaneShuffleAttentionMicrokernelSettings,
    item: &AttentionWorkItem,
) -> u32 {
    let units_per_key = settings.units_per_key.get();
    let held = settings.seq_q.get() * ((item.head_dim + item.val_dim).div_ceil(units_per_key) + 2);
    let step_bytes = match item.cache {
        AttentionCacheKind::Packed(codes) => {
            let word_bytes =
                |code_bits: usize| code_bits.div_ceil(u32::BITS as usize) * size_of::<u32>();
            word_bytes(codes.key_code_bits(item.head_dim.div_ceil(units_per_key)))
                + word_bytes(codes.value_code_bits(item.val_dim.div_ceil(units_per_key)))
                + 2 * size_of::<f32>()
                + settings.seq_q.get() * item.sum.size()
        }
        AttentionCacheKind::Sequences | AttentionCacheKind::Pages { .. } => {
            item.head_dim.div_ceil(units_per_key) * item.elements.key.size()
                + item.val_dim.div_ceil(units_per_key) * item.elements.value.size()
        }
    };
    let in_flight = settings.keys_in_flight.get() * step_bytes;
    (held * item.sum.size() + in_flight).div_ceil(4) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{AttentionReading, PackedCodes};
    use cubecl::ir::{ElemType, FloatKind};

    /// A unit's values in flight count at the value's element: an `e4m3` cache's keys beside
    /// `f16` values keep more registers than the same keys beside `e4m3` values.
    #[test]
    fn values_in_flight_count_at_their_own_element() {
        let (e4m3, f16) = (
            ElemType::Float(FloatKind::E4M3),
            ElemType::Float(FloatKind::F16),
        );
        let item = |value| AttentionWorkItem {
            elements: AttentionOperands {
                query: f16,
                key: e4m3,
                value,
                out: f16,
            },
            sum: ElemType::Float(FloatKind::F32),
            reading: AttentionReading::Rounded,
            cache: AttentionCacheKind::Sequences,
            group: 4,
            head_dim: 128,
            val_dim: 128,
        };
        let settings = PlaneShuffleAttentionMicrokernelSettings::DEFAULT;
        // Two keys in flight, each unit holding 8 of a value's 128 elements, one byte more each.
        assert_eq!(
            registers_per_unit(settings, &item(f16)) - registers_per_unit(settings, &item(e4m3)),
            2 * 8 / 4
        );
    }

    /// A packed cache's lines in flight count as the words that store them, once for both halves
    /// of a key that carries a fix-up.
    #[test]
    fn packed_lines_in_flight_count_as_their_words() {
        let f16 = ElemType::Float(FloatKind::F16);
        let registers = |key_lookups, keys_in_flight| {
            let item = AttentionWorkItem {
                elements: AttentionOperands {
                    query: f16,
                    key: f16,
                    value: f16,
                    out: f16,
                },
                sum: ElemType::Float(FloatKind::F32),
                reading: AttentionReading::Rounded,
                cache: AttentionCacheKind::Packed(PackedCodes {
                    key_bits: 4,
                    value_bits: 8,
                    key_lookups,
                }),
                group: 4,
                head_dim: 128 * key_lookups,
                val_dim: 128,
            };
            let settings = PlaneShuffleAttentionMicrokernelSettings {
                keys_in_flight: NonZeroUsize::new(keys_in_flight).unwrap(),
                ..PlaneShuffleAttentionMicrokernelSettings::DEFAULT
            };
            registers_per_unit(settings, &item)
        };
        let rows = PlaneShuffleAttentionMicrokernelSettings::DEFAULT
            .seq_q
            .get() as u32;
        // Each unit holds 8 of a key's 128 codes in one word, 8 of a value's in two, both norms
        // and a dot a row.
        for key_lookups in [1, 2] {
            assert_eq!(
                registers(key_lookups, 2) - registers(key_lookups, 1),
                1 + 2 + 2 + rows
            );
        }
    }
}
