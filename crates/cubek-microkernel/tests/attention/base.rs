//! What every attention microkernel computes alone: `softmax(scale · q · kᵀ) · v` over one batch
//! and one head, each query over the keys a visibility lets it see, all row-major, and each
//! query's `ln Σ exp(scale · q · kᵀ)` over the same keys.

use crate::launch::Lines;
use crate::launch::attention::{AttentionElements, AttentionLaunch};
use core::fmt::Debug;
use core::marker::PhantomData;
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_microkernel::attention::{AttentionVisibility, QueryPlacement};
use cubek_std::Hardware;
use cubek_test_utils::{
    HostData, HostDataType, HostDataVec, HostQueries, HostQueryPlacement, HostRoundedBlock,
    ScopeChecker, TestInput, Written,
};

use crate::matmul::{F16, F32};

/// The rows of the query and key, and of the value.
pub(crate) const DIMS: [usize; 2] = [64, 64];

/// The distances a distance bias holds a cell for: fewer than the keys, so the farthest keys take
/// none.
pub(crate) const DISTANCE_EXTENT: usize = 9;

/// The bias of query `query` over the key `distance` positions before it: it differs from query to
/// query and from distance to distance, so a microkernel that reads another cell is caught.
fn distance_cell(query: usize, distance: usize) -> f32 {
    ((5 * query + 7 * distance) % 13) as f32 / 4.0 - 1.5
}

/// The visibilities that hide keys from a query: causal with the queries the first positions and
/// the last, sliding windows placed first and last (both narrower and wider than a step), and the
/// most recent keys. Non-power-of-two widths place window boundaries inside steps.
pub const HIDING: [AttentionVisibility; 6] = [
    AttentionVisibility::Causal {
        queries: QueryPlacement::First,
    },
    AttentionVisibility::Causal {
        queries: QueryPlacement::Last,
    },
    AttentionVisibility::Windowed {
        window: NonZeroUsize::new(5).unwrap(),
        queries: QueryPlacement::Last,
    },
    AttentionVisibility::Windowed {
        window: NonZeroUsize::new(7).unwrap(),
        queries: QueryPlacement::First,
    },
    AttentionVisibility::Windowed {
        window: NonZeroUsize::new(29).unwrap(),
        queries: QueryPlacement::Last,
    },
    AttentionVisibility::Recent {
        window: NonZeroUsize::new(7).unwrap(),
    },
];

/// How a microkernel takes the dots its scores are of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostDots {
    /// Of the rows as they are.
    Exact,
    /// Of the rows rounded to 8-bit integers, every `values_per_scale` values of one under their
    /// largest magnitude over 127.
    Rounded { values_per_scale: usize },
}

impl HostDots {
    /// The dot of `query` and `key`.
    fn of(self, query: &[f32], key: &[f32]) -> f32 {
        match self {
            Self::Exact => query.iter().zip(key).map(|(q, k)| q * k).sum(),
            Self::Rounded { values_per_scale } => {
                let [query, key] = [query, key].map(|row| {
                    row.chunks_exact(values_per_scale)
                        .map(|block| HostRoundedBlock::new(block.iter().map(|&x| x.into())))
                });
                let dots = query.zip(key).map(|(query, key)| {
                    let dot: i32 = query.codes.iter().zip(&key.codes).map(|(q, k)| q * k).sum();
                    f64::from(dot) * key.scale * query.scale
                });
                dots.sum::<f64>() as f32
            }
        }
    }
}

/// An attention on the host: its query, keys and values, small values so the scores stay in a
/// range `f16` holds and the softmax spreads, and what it writes.
pub(crate) struct HostAttention {
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    /// The queries and the keys.
    seq: [usize; 2],
    /// The rows of the query and key, and of the value.
    dims: [usize; 2],
    dots: HostDots,
    /// What every score is multiplied by.
    pub scale: f32,
}

impl HostAttention {
    /// The inputs of `seq` queries and keys, with rows of `dims` in the query and key and in the
    /// value.
    pub(crate) fn new(seq: [usize; 2], dims: [usize; 2]) -> Self {
        let [queries, keys] = seq;
        let [head, val] = dims;
        let values = |len: usize, modulo: usize, offset: f32| -> Vec<f32> {
            (0..len)
                .map(|i| ((i % modulo) as f32 - offset) / 4.0)
                .collect()
        };
        Self {
            query: values(queries * head, 7, 3.0),
            key: values(keys * head, 5, 2.0),
            value: values(keys * val, 11, 5.0),
            seq,
            dims,
            dots: HostDots::Exact,
            scale: 1.0 / (head as f32).sqrt(),
        }
    }

    /// [`new`](Self::new) with rows that rounding moves: one value of each query and key, its first
    /// or its last, is ten times the others, which leaves them few integers. None lies near the
    /// middle of two, where a device's division would decide.
    pub(crate) fn uneven(seq: [usize; 2], dims: [usize; 2], dots: HostDots) -> Self {
        let [queries, keys] = seq;
        let head = dims[0];
        let rows = |count: usize, step: f32, largest: f32| -> Vec<f32> {
            (0..count * head)
                .map(|i| {
                    let (row, position) = (i / head, i % head);
                    let sign = if row % 4 < 2 { 1.0 } else { -1.0 };
                    match position == (row % 2) * (head - 1) {
                        true => sign * largest,
                        false => (((7 * row + 5 * position) % 13) as f32 - 6.0) * step,
                    }
                })
                .collect()
        };
        Self {
            query: rows(queries, 0.137, 9.0),
            key: rows(keys, 0.131, 11.0),
            dots,
            scale: 0.5,
            ..Self::new(seq, dims)
        }
    }

    /// The queries of `seq` among its keys under `visibility`.
    fn queries(seq: [usize; 2], visibility: AttentionVisibility) -> HostQueries {
        let [query_count, key_count] = seq;
        let placement = match visibility.queries() {
            Some(QueryPlacement::First) => HostQueryPlacement::First,
            Some(QueryPlacement::Last) => HostQueryPlacement::Last,
            None => HostQueryPlacement::Unplaced,
        };
        HostQueries {
            query_count,
            key_count,
            placement,
        }
    }

    /// Whether `query` sees `key` under `visibility`, over `seq` queries and keys: the rule
    /// [`VisibleKeys`](cubek_microkernel::attention::VisibleKeys) states, the queries' end the
    /// keys' where they are the last positions and their own count where they are the first.
    pub(crate) fn sees(
        seq: [usize; 2],
        visibility: AttentionVisibility,
        query: usize,
        key: usize,
    ) -> bool {
        let [queries, keys] = seq;
        let queries_end = Self::queries(seq, visibility).end_position();
        let before_own = key + queries <= query + queries_end;
        match visibility {
            AttentionVisibility::Attended => true,
            AttentionVisibility::Causal { .. } => before_own,
            AttentionVisibility::Windowed { window, .. } => {
                before_own && key + queries + window.get() > query + queries_end
            }
            AttentionVisibility::Recent { window } => key + window.get() >= keys,
        }
    }

    /// Whether some query of `seq` sees no key under `visibility`: its output is no attention's.
    pub(crate) fn hides_every_key_from_a_query(
        seq: [usize; 2],
        visibility: AttentionVisibility,
    ) -> bool {
        let [queries, keys] = seq;
        (0..queries).any(|query| (0..keys).all(|key| !Self::sees(seq, visibility, query, key)))
    }

    /// The bias the score of `query` over `key` takes under `visibility`: the table's cell at
    /// their distance, none past the table.
    fn bias(seq: [usize; 2], visibility: AttentionVisibility, query: usize, key: usize) -> f32 {
        Self::queries(seq, visibility)
            .biased_distance(query, key, DISTANCE_EXTENT)
            .map_or(0.0, |distance| distance_cell(query, distance))
    }

    /// The table `[queries, DISTANCE_EXTENT]` of a distance bias, row-major.
    pub(crate) fn distance_table(&self) -> Vec<f32> {
        let [queries, _] = self.seq;
        (0..queries)
            .flat_map(|query| {
                (0..DISTANCE_EXTENT).map(move |distance| distance_cell(query, distance))
            })
            .collect()
    }

    /// The output over `[B, KV, G, Q, DV]`, and the logsumexp over `[B, KV, G, Q]`, each query
    /// over the keys it sees under `visibility`, each seen score summed with the distance bias's
    /// cell where `distance_bias` is set.
    pub(crate) fn out(
        &self,
        visibility: AttentionVisibility,
        distance_bias: bool,
    ) -> [HostData; 2] {
        let [queries, keys] = self.seq;
        let [head, val] = self.dims;
        let scale = self.scale;
        let mut out = vec![0.0; queries * val];
        let mut logsumexp = vec![0.0; queries];
        for i in 0..queries {
            let seen: Vec<usize> = (0..keys)
                .filter(|&j| Self::sees(self.seq, visibility, i, j))
                .collect();
            let scores: Vec<f32> = seen
                .iter()
                .map(|&j| {
                    let bias = match distance_bias {
                        true => Self::bias(self.seq, visibility, i, j),
                        false => 0.0,
                    };
                    scale
                        * self.dots.of(
                            &self.query[i * head..][..head],
                            &self.key[j * head..][..head],
                        )
                        + bias
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f32 = weights.iter().sum();
            logsumexp[i] = max + total.ln();
            for d in 0..val {
                out[i * val + d] = seen
                    .iter()
                    .zip(&weights)
                    .map(|(&j, weight)| weight * self.value[j * val + d])
                    .sum::<f32>()
                    / total;
            }
        }
        [
            HostData::row_major(HostDataVec::F32(out), shape![1, 1, 1, queries, val]),
            HostData::row_major(HostDataVec::F32(logsumexp), shape![1, 1, 1, queries]),
        ]
    }
}

/// An attention microkernel's settings, and the launch alone they pick on a device.
pub(crate) trait AttentionSettings: Debug + Copy {
    /// Every setting the device lists.
    fn listed(hw: &Hardware) -> Vec<Self>;

    type Launch: AttentionLaunch;

    /// The steps of a case that hides keys: enough for a cube to walk at least as many keys as it
    /// holds queries, so that a causal one leaves every query a key.
    const HIDING_STEPS: usize = 3;

    /// The attention its microkernels are checked against, over `seq` queries and keys.
    fn host(seq: [usize; 2]) -> HostAttention {
        HostAttention::new(seq, DIMS)
    }

    /// How far from the host's an output of `elements` may lie: `f16` inputs, and a softmax the
    /// device's `exp` takes.
    fn tolerance(_elements: &AttentionElements) -> f32 {
        2e-2
    }

    /// # Errors
    ///
    /// Why the device runs no such microkernel.
    fn launch(
        &self,
        hw: &Hardware,
        elements: AttentionElements,
        lines: Lines,
        steps: usize,
    ) -> Result<Self::Launch, Decline>;
}

/// An attention of `elements` at `settings`, `steps` of the microkernel's step of keys long, its
/// operands bound as `lines` says, each query seeing the keys `visibility` lets it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttentionCase<S> {
    pub elements: AttentionElements,
    pub settings: S,
    pub lines: Lines,
    pub visibility: AttentionVisibility,
    pub steps: usize,
    /// Whether each seen score is summed with a distance bias of `DISTANCE_EXTENT` distances.
    pub distance_bias: bool,
}

/// The attention microkernel `hw` picks at each case's settings.
pub(crate) struct Attention<S> {
    pub hw: Hardware,
    settings: PhantomData<S>,
}

impl<S: AttentionSettings> Attention<S> {
    pub(crate) fn new(hw: Hardware) -> Self {
        Self {
            hw,
            settings: PhantomData,
        }
    }

    /// Every setting the device lists: for `f16` and `f32` inputs summed in `f32` and written in
    /// their own element, one step of keys and three, the operands one value a line and as wide
    /// as a routine binds them, every key attended; then, at each setting, `f32` over
    /// [`HIDING_STEPS`](AttentionSettings::HIDING_STEPS) under each visibility that hides keys
    /// ([`HIDING`]) and leaves every query one.
    pub(crate) fn every_setting(&self) -> Vec<AttentionCase<S>> {
        S::listed(&self.hw)
            .into_iter()
            .flat_map(|settings| {
                let attended = [F16, F32].into_iter().flat_map(move |input| {
                    let elements = AttentionElements {
                        input,
                        sum: F32,
                        out: input,
                    };
                    Lines::EVERY.into_iter().flat_map(move |lines| {
                        [1, 3].map(|steps| AttentionCase {
                            elements,
                            settings,
                            lines,
                            visibility: AttentionVisibility::Attended,
                            steps,
                            distance_bias: false,
                        })
                    })
                });
                let hiding = HIDING.map(|visibility| AttentionCase {
                    elements: AttentionElements {
                        input: F32,
                        sum: F32,
                        out: F32,
                    },
                    settings,
                    lines: Lines::One,
                    visibility,
                    steps: S::HIDING_STEPS,
                    distance_bias: false,
                });
                let hiding = hiding.into_iter().filter(|case| {
                    match case
                        .settings
                        .launch(&self.hw, case.elements, case.lines, case.steps)
                    {
                        Ok(launch) => !HostAttention::hides_every_key_from_a_query(
                            launch.seq(),
                            case.visibility,
                        ),
                        // The decline shows when the case runs.
                        Err(_) => true,
                    }
                });
                attended.chain(hiding)
            })
            .collect()
    }

    /// The first setting the device lists that `runs`, at `f32` throughout, one value a line, over
    /// [`HIDING_STEPS`](AttentionSettings::HIDING_STEPS) under the causal visibility with its
    /// queries last, each score summed with a distance bias.
    pub(crate) fn with_distance_bias(&self, runs: impl Fn(&S) -> bool) -> Vec<AttentionCase<S>> {
        S::listed(&self.hw)
            .into_iter()
            .filter(|settings| runs(settings))
            .take(1)
            .map(|settings| AttentionCase {
                elements: AttentionElements {
                    input: F32,
                    sum: F32,
                    out: F32,
                },
                settings,
                lines: Lines::One,
                visibility: AttentionVisibility::Causal {
                    queries: QueryPlacement::Last,
                },
                steps: S::HIDING_STEPS,
                distance_bias: true,
            })
            .collect()
    }
}

impl<S: AttentionSettings> ScopeChecker for Attention<S> {
    type Case = AttentionCase<S>;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let launch = case
            .settings
            .launch(&self.hw, case.elements, case.lines, case.steps)?;
        let [queries, keys] = launch.seq();
        let [head, val] = DIMS;
        let attention = S::host(launch.seq());
        if HostAttention::hides_every_key_from_a_query(launch.seq(), case.visibility) {
            return Err(Decline::Unserved {
                why: "a query sees no key, so no attention defines its output",
            });
        }
        let item = launch.item();
        let input = item.elements.query;
        let tensor = |data: Vec<f32>, shape, element| {
            TestInput::builder(client.clone(), shape)
                .dtype(element)
                .custom(data)
                .generate_without_host_data()
        };
        let out = tensor(
            vec![-1e4; queries * val],
            shape![1, 1, 1, queries, val],
            item.elements.out,
        );
        let logsumexp = tensor(vec![-1e4; queries], shape![1, 1, 1, queries], item.sum);
        let lengths = tensor(vec![keys as f32], shape![1], ElemType::UInt(UIntKind::U32));
        let scale = attention.scale;
        let distance_bias = case.distance_bias.then(|| {
            tensor(
                attention.distance_table(),
                shape![1, 1, 1, queries, DISTANCE_EXTENT],
                item.sum,
            )
            .binding()
        });
        launch.launch(
            client,
            tensor(attention.query, shape![1, 1, 1, queries, head], input).binding(),
            tensor(attention.key, shape![1, 1, keys, head], input).binding(),
            tensor(attention.value, shape![1, 1, keys, val], input).binding(),
            out.clone().binding(),
            Some(logsumexp.clone().binding()),
            distance_bias,
            lengths.binding().into_tensor_arg(),
            scale,
            case.visibility,
        )?;
        Ok(vec![
            Written {
                name: "out",
                tensor: out,
                host: HostDataType::F32,
            },
            Written {
                name: "logsumexp",
                tensor: logsumexp,
                host: HostDataType::F32,
            },
        ])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let launch = case
            .settings
            .launch(&self.hw, case.elements, case.lines, case.steps)
            .unwrap_or_else(|why| panic!("{case:?} launched: {why:?}"));
        S::host(launch.seq())
            .out(case.visibility, case.distance_bias)
            .into()
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        S::tolerance(&case.elements)
    }
}
