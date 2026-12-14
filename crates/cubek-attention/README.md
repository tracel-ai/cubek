# CubeCL Attention Kernels Engine

## Running an attention

`Attention::new(strategy).execute(&tensors)` runs one call's `AttentionTensors`. The strategy
(`AttentionStrategy`) is `Heuristic`, the kernels in rule order, falling back only on an
unsupported decline and ending on the unit routine over a float cache; `Specific(kernel)`, one
kernel at its lead; or `Configured(settings)`, one kernel at one setting. A caller that measures
the kernels races the `AttentionCandidate`s of a call, keyed by `AttentionKey`, and runs the
measured setting as a configured strategy. The kernels are compiled by the `tiled` feature, on by
default.

`execute` allocates nothing. The caller owns every buffer:

- the output, `[b, q, h, dv]` (`[Σ q_b, h, dv]` under packed queries), written at its strides;
- where attached (`with_logsumexp`), each query's logsumexp, `[b, h, q]` at any strides;
- the workspace (`AttentionWorkspace`, attached with `with_workspace`), sized by
  `Attention::workspace_bytes`: the partials and arrival counters of the kernels that split the
  keys across cubes, and a query converted ahead of a kernel reading another element. A kernel
  that keeps anything there declines (`ATTENTION_WORKSPACE_ABSENT`) where none is attached. Its
  counters are zero again after every launch that returns `Ok`, so one workspace serves call
  after call.

## What an attention is given

Every attention goes through one entry,
`AttentionTensors::attention(client, queries, kv, scoring, out)`. `AttentionTensors::new`,
`paged` and `packed` are that call on one kind of source. `with_lengths`, `with_mask`,
`with_distance_bias`, `with_sinks`, `with_logsumexp` and `with_workspace` attach the rest.

**Queries** (`AttentionQueries`), one of:

- `Dense`: every sequence's `q` queries, `[b, h, q, d]`.
- `Packed`: the sequences' queries one after another, `[Σ q_b, h, d]`, sequence `b`'s queries
  `ends[b - 1] .. ends[b]` along the first dim (from `0` for the first), of the `u32` cumulative
  counts `ends` `[b]`, and `longest`, the most queries any sequence has, which the launch's grid
  covers.

A decode step is either kind with one query per sequence.

**Lengths**, `u32` `[b]` on the device (or `[1]` for every sequence), travel with the queries.
Sequence `b` attends its first `lengths[b]` keys, and its `q_b` queries are the last `q_b` of them:
they sit at positions `lengths[b] - q_b .. lengths[b]`, causal from there. A caller holding the
cached length `c_b` passes `c_b + q_b`.

**Keys and values** (`KvSource`), choices that combine:

| Choice | Field | Options |
|---|---|---|
| What is stored | `cache` | float keys and values (`AttentionCache::Float`), or a packed cache (codes, norms, codebooks) |
| What a float side is multiplied by | `AttentionCache::Float::scales` | nothing, or one `f32` over all its keys or all its values |
| Which positions a sequence reads | `AttentionCache::Float::blocks` | every attended one, or blocks of `position_count` consecutive positions, a `u32` list `[b, n]` of block numbers: sequence `b`'s keys are its listed blocks laid end to end, and its length counts them |
| Where a position lies | `pages` | each sequence's own positions `[b, kv, s, ·]`, or pools of pages `[pages, kv, page_size, ·]` named by a `u32` table `[b, pages_per_sequence]` |

A source only says how a tile of positions `[p, p + T)` of sequence `b` and key head `h` is
loaded. The attention's answer doesn't depend on where pages break or which list is read, so neither
is an axis of the attention's space.

**Scoring** (`AttentionScoring`): which keys a query sees, and the scale its scores take.

**Distance bias** (`with_distance_bias`): a table `[b, h, q, extent]`, or `[Σ q_b, h, extent]`
under packed queries, whose cell `d` is added to the score of its query over the key `d` positions
before it, after the scale. A farther key takes nothing. A causal visibility places each query;
without one only a single position of dense queries, the last, takes a bias
(`ATTENTION_DISTANCE_BIAS_QUERIES_UNPLACED`). Listed keys have no position and take none
(`ATTENTION_DISTANCE_BIAS_OVER_LISTED_KEYS`). The logsumexp holds the bias and no backward pass
takes it, so a backward pass that reads it computes wrong gradients.

**Sinks** (`with_sinks`): one `f32` logit a query with no value, `[b, h, q]`, or `[Σ q_b, h]`
under packed queries, read where it lies, so one logit a head is a view at stride zero. Each row's
softmax takes it in once, where its keys are whole: a query writes the softmax over its seen keys
and its logit, the logit's value zero, and a query that sees no key writes zeros. Every routine,
cache and query layout takes them, listed keys included. The logsumexp counts the sink, so a query
that sees no key holds it, and a backward pass leaves the sink's own gradient to its caller.

## What the routines read

| Queries | Cache | Pages | Blocks | |
|---|---|---|---|---|
| `Dense` | float | either | none | read |
| `Dense` | float | either | a list | read as pages of one block each, at `Attended` visibility (else `INDEXED_VISIBILITY_UNREAD`), a block within one page (else `KEY_BLOCK_SPLITS_A_PAGE`) |
| `Dense` | packed | either | none | read by the staged cube (round-only keys) and the hypercube shuffles |
| `Packed` | float | either | none | read by the cube routines; the unit and hypercube routines decline (`PACKED_QUERIES_UNREAD`) |
| `Packed` | packed | either | none | read by the staged cube, round-only keys only (`STAGED_FIXUP_UNREAD`) |

A packed cache in pages is read where it lies: its words, its norms and the keys' residual lengths
are each a pool `[pages, kv, page_size, ·]` placed by the one table. The norms are paged by the
table first, then the words are stated under them and paged too, and every read decodes through
the table.

Packed queries are one launch for every sequence. Each sequence's run of the queries and of the
output is placed by its entry of `ends` (the tile DSL's `Indexing::Run` along the queries, keyed by
the batch) at the sequence's own cube level, and the cube level below cuts that run in boxes. The
grid covers `sequences × longest`: a cube past a sequence's run attends no key.

A listed source is read as an ordinary paged one, once admission has checked everything else: each
buffer is viewed as a pool of pages of one block, the key head a stride of the view, and the
block-pages routine composes the list with the cache's page table (a cache laid out as sequences is each sequence's one
page). The routines then read the blocks through the page table, each block's positions contiguous.
