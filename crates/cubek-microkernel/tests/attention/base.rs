//! What every attention microkernel computes alone: `softmax(scale · q · kᵀ) · v` over one batch
//! and one head, each query over the keys a visibility lets it see, all row-major, and each
//! query's `ln Σ exp(scale · q · kᵀ)` over the same keys. Where a case has sinks, each query's
//! logit is one more score of those keys, with a value of zero.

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
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

use crate::matmul::{F16, F32};

/// The rows of the query and key, and of the value.
pub(crate) const DIMS: [usize; 2] = [64, 64];

/// The visibilities that hide keys from a query: causal with the queries the first positions and
/// the last, a sliding window of five, and the seven most recent keys. Five and seven divide no
/// step, so a window's edge falls inside one.
pub(crate) const HIDING: [AttentionVisibility; 4] = [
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
    AttentionVisibility::Recent {
        window: NonZeroUsize::new(7).unwrap(),
    },
];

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
        }
    }

    /// The scale every score is multiplied by: one over the root of the head.
    pub(crate) fn scale(&self) -> f32 {
        1.0 / (self.dims[0] as f32).sqrt()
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
        let queries_end = match visibility.queries() {
            Some(QueryPlacement::First) => queries,
            Some(QueryPlacement::Last) | None => keys,
        };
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

    /// The logit with no value that query `query` takes in where a case has sinks: a few tenths
    /// either side of the scores, which differs from query to query.
    pub(crate) fn sink(query: usize) -> f32 {
        sink_logit(query, 0)
    }

    /// The output over `[B, KV, G, Q, DV]`, and the logsumexp over `[B, KV, G, Q]`, each query
    /// over the keys it sees under `visibility`, and its logit ([`sink`](Self::sink)) where
    /// `sinks`.
    pub(crate) fn out(&self, visibility: AttentionVisibility, sinks: bool) -> [HostData; 2] {
        let [queries, keys] = self.seq;
        let [head, val] = self.dims;
        let scale = self.scale();
        let mut out = vec![0.0; queries * val];
        let mut logsumexp = vec![0.0; queries];
        for i in 0..queries {
            let seen: Vec<usize> = (0..keys)
                .filter(|&j| Self::sees(self.seq, visibility, i, j))
                .collect();
            let scores: Vec<f32> = seen
                .iter()
                .map(|&j| {
                    scale
                        * (0..head)
                            .map(|d| self.query[i * head + d] * self.key[j * head + d])
                            .sum::<f32>()
                })
                .collect();
            let sink = sinks.then(|| Self::sink(i));
            let max = scores
                .iter()
                .copied()
                .chain(sink)
                .fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f32 =
                weights.iter().sum::<f32>() + sink.map_or(0.0, |sink| (sink - max).exp());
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
    type Microkernel: Microkernel<Settings = Self>;
    type Launch: AttentionLaunch;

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

/// A logit with no value for query `query`, a few tenths either side of zero and differing from
/// query to query; `shift` moves the ramp so two tests' logits differ.
pub(crate) fn sink_logit(query: usize, shift: usize) -> f32 {
    ((3 * query + shift) % 11) as f32 / 4.0 - 1.0
}

/// An attention of `elements` at `settings`, `steps` of the microkernel's step of keys long, its
/// operands bound as `lines` says, each query seeing the keys `visibility` lets it, and taking in
/// a logit with no value where `sinks`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttentionCase<S> {
    pub elements: AttentionElements,
    pub settings: S,
    pub lines: Lines,
    pub visibility: AttentionVisibility,
    pub steps: usize,
    pub sinks: bool,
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
    /// as a routine binds them, every key attended; then, at each setting, `f32` over three steps
    /// under each visibility that hides keys ([`HIDING`]).
    pub(crate) fn every_setting(&self) -> Vec<AttentionCase<S>> {
        S::Microkernel::settings(&self.hw)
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
                            sinks: false,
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
                    steps: 3,
                    sinks: false,
                });
                attended.chain(hiding)
            })
            .collect()
    }
}

impl<S: AttentionSettings + PartialEq> Attention<S> {
    /// `cases` at the first listed setting of each kind `kind` names, each taking in a logit a
    /// query: one setting per code path the sink goes through, not every setting.
    pub(crate) fn first_settings_taking_sinks<K: PartialEq>(
        cases: Vec<AttentionCase<S>>,
        kind: impl Fn(&S) -> K,
    ) -> Vec<AttentionCase<S>> {
        let mut firsts: Vec<S> = Vec::new();
        for case in &cases {
            if !firsts
                .iter()
                .any(|first| kind(first) == kind(&case.settings))
            {
                firsts.push(case.settings);
            }
        }
        cases
            .into_iter()
            .filter(|case| firsts.contains(&case.settings))
            .map(|case| AttentionCase {
                sinks: true,
                ..case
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
        let attention = HostAttention::new(launch.seq(), DIMS);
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
        let sinks = case.sinks.then(|| {
            let logits = (0..queries).map(HostAttention::sink).collect();
            tensor(logits, shape![1, 1, 1, queries], item.sum).binding()
        });
        let scale = attention.scale();
        launch.launch(
            client,
            tensor(attention.query, shape![1, 1, 1, queries, head], input).binding(),
            tensor(attention.key, shape![1, 1, keys, head], input).binding(),
            tensor(attention.value, shape![1, 1, keys, val], input).binding(),
            out.clone().binding(),
            Some(logsumexp.clone().binding()),
            sinks,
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
        HostAttention::new(launch.seq(), DIMS)
            .out(case.visibility, case.sinks)
            .into()
    }

    /// `f16` inputs, and a softmax the device's `exp` takes.
    fn tolerance(&self, _case: &Self::Case) -> f32 {
        2e-2
    }
}
