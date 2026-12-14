//! The problem a routine computes, and the dimension its queries are read along.

use crate::kernels::{AttentionVisibility, PackedLayout, QueryPlacement};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::Space;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::attention::{
    AttentionCacheKind, AttentionOperand, AttentionOperands, AttentionReading, AttentionWorkItem,
    B, D, DV, G, KV, Q, S,
};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::PlainTensor;

/// `out[b, q, h] = softmax(query[b, h, q] · key[b, h / group]ᵀ · scale) · value[b, h / group]`, as
/// the host describes it, its queries along the dimension [`QueryDimension`] says: a single
/// position's `group` heads are `group` queries of one head.
///
/// The queries are the last `queries` positions of the attended keys, whose count `len` only the
/// device holds: `keys` is the capacity the key and value buffers are allocated to, of which the
/// kernel reads the first `len`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionRoutineProblem {
    pub batch: usize,
    pub num_kv_heads: usize,
    /// Query heads per key head.
    pub group: usize,
    pub seq_q: usize,
    /// The keys the buffers hold, attended or not.
    pub seq_kv: usize,
    pub head_dim: usize,
    pub val_dim: usize,
    /// Which of the attended keys a query sees.
    pub visibility: AttentionVisibility,
    /// The element each operand is stored in.
    pub elements: AttentionOperands<ElemType>,
    /// The alignment of each operand's buffer in elements, over the dimensions this kind names.
    pub elem_alignments: AttentionOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start.
    pub start_bytes: AttentionOperands<u64>,
    /// How the keys and values lie.
    pub cache: AttentionCacheLayout,
    /// Whether every sequence's queries lie end to end, each sequence's run placed by its
    /// cumulative count: `seq_q` is then the longest run.
    pub packed_queries: bool,
    /// Total queries across all sequences when [`packed_queries`](Self::packed_queries) is set
    /// and the caller's packed query buffer is known; `None` for dense queries or abstract keys.
    pub packed_query_count: Option<usize>,
}

/// How an attention's keys and values lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionCacheLayout {
    /// As sequences, `[b, kv, s, ·]`.
    Sequences,
    /// In two pools of pages of `page_size` positions, each sequence's pages named in order by a
    /// table.
    Pages { page_size: usize },
    /// Packed into words of codebook indices, as the layout states.
    Packed(PackedLayout),
}

impl AttentionCacheLayout {
    /// How a microkernel sees the keys and values lie: a packed cache's bit widths and fix-up are
    /// its kernel's to read.
    pub fn kind(&self) -> AttentionCacheKind {
        match *self {
            Self::Sequences => AttentionCacheKind::Sequences,
            Self::Pages { page_size } => AttentionCacheKind::Pages { page_size },
            Self::Packed(_) => AttentionCacheKind::Packed,
        }
    }
}

impl AttentionRoutineProblem {
    /// The element every microkernel of this kind sums in, whatever it reads and writes.
    pub const SUM: ElemType = ElemType::Float(FloatKind::F32);

    /// The widest capacity [`capacity_classes`](Self::capacity_classes) lists: a multiple of
    /// every step of keys a routine walks.
    pub const WIDEST_CAPACITY_CLASS: usize = 2048;

    /// A multiple of every step of keys a routine walks, at every setting it lists: a cache
    /// holding a multiple of it binds its keys as whole steps, so no launch over it masks its
    /// reads. A capacity off it compiles the bounded launch, which masks every read of its walk
    /// rather than its last step's alone.
    pub const WIDEST_STEP: usize = 256;

    /// The capacities, up to `limit`, a caller compiling ahead of time runs a prefill at: every
    /// power of two from 2 to [`WIDEST_CAPACITY_CLASS`](Self::WIDEST_CAPACITY_CLASS), the last
    /// one inside `limit` standing for it.
    ///
    /// A routine's launch compiles apart where the capacity is not a multiple of its step of keys,
    /// the walk's last step then bounded. Two is a multiple of no step wider than it, and the
    /// widest class of every step, so a walk over the classes compiles both launches of every
    /// setting; the powers between land the tuning key's buckets
    /// ([`AttentionKey`](crate::kernels::AttentionKey)).
    pub fn capacity_classes(limit: usize) -> Vec<usize> {
        let mut classes = Vec::new();
        for class in std::iter::successors(Some(2usize), |class| Some(class * 2)) {
            classes.push(class.min(limit));
            if class >= limit || class >= Self::WIDEST_CAPACITY_CLASS {
                break;
            }
        }
        classes
    }

    /// What every microkernel of this problem is handed.
    pub fn work_item(&self) -> AttentionWorkItem {
        AttentionWorkItem {
            elements: self.elements,
            sum: Self::SUM,
            reading: match self.cache {
                AttentionCacheLayout::Pages { .. } => AttentionReading::AsStored,
                AttentionCacheLayout::Sequences | AttentionCacheLayout::Packed(_) => {
                    AttentionReading::Rounded
                }
            },
            cache: self.cache.kind(),
            group: self.group,
            head_dim: self.head_dim,
            val_dim: self.val_dim,
        }
    }

    /// Query heads.
    pub fn heads(&self) -> usize {
        self.num_kv_heads * self.group
    }

    /// Every dimension of the problem at its extent: what a routine partitions.
    pub fn space(&self) -> Space {
        Space::new(&[
            (B, self.batch),
            (KV, self.num_kv_heads),
            (G, self.group),
            (Q, self.seq_q),
            (S, self.seq_kv),
            (D, self.head_dim),
            (DV, self.val_dim),
        ])
    }

    /// A problem of dense operands of `element` throughout, their views starting where their
    /// buffers do: what a routine's pure tests prepare against.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dense(
        (batch, heads, kv_heads): (usize, usize, usize),
        (queries, keys): (usize, usize),
        (head, value): (usize, usize),
        element: ElemType,
    ) -> Self {
        let aligned = |innermost: usize| ElemAlignment::new(&[1, innermost], &[innermost, 1]);
        Self {
            batch,
            num_kv_heads: kv_heads,
            group: heads / kv_heads,
            seq_q: queries,
            seq_kv: keys,
            head_dim: head,
            val_dim: value,
            visibility: AttentionVisibility::Attended,
            elements: AttentionOperands {
                query: element,
                key: element,
                value: element,
                out: element,
            },
            elem_alignments: AttentionOperands {
                query: aligned(head),
                key: aligned(head),
                value: aligned(value),
                // The output's heads are adjacent, so a query head's row starts a row apart.
                out: aligned(value),
            },
            start_bytes: AttentionOperands {
                query: 0,
                key: 0,
                value: 0,
                out: 0,
            },
            cache: AttentionCacheLayout::Sequences,
            packed_queries: false,
            packed_query_count: None,
        }
    }

    /// Elements `operand` holds.
    pub fn elements_of(&self, operand: AttentionOperand) -> usize {
        let (queries, keys) = (
            self.batch * self.heads() * self.seq_q,
            self.batch * self.num_kv_heads * self.seq_kv,
        );
        match operand {
            AttentionOperand::Query => queries * self.head_dim,
            AttentionOperand::Key => keys * self.head_dim,
            AttentionOperand::Value => keys * self.val_dim,
            AttentionOperand::Out => queries * self.val_dim,
        }
    }
}

impl EstimatedProblem for AttentionRoutineProblem {
    /// Two operations per multiply-add of both contractions, every query against every key the
    /// buffers hold, and every operand's elements once. The attended keys are the device's: a
    /// problem is sized to its capacity, and one whose queries see fewer to all of it.
    fn demand(&self) -> Work {
        let pairs = self.batch * self.heads() * self.seq_q * self.seq_kv;
        Work {
            compute_ops: 2 * pairs * (self.head_dim + self.val_dim),
            bytes: AttentionOperand::ALL
                .iter()
                .map(|&operand| self.elements_of(operand) * self.elements.get(operand).size())
                .sum(),
        }
    }
}

/// What a routine that reads float keys and values declines on a packed cache.
pub const ATTENTION_PACKED_UNREAD: Decline = Decline::Unserved {
    why: "this attention routine reads float keys and values, not a packed cache",
};

/// What a problem's query dimension `Q` walks: the query positions of one head, or the heads of one
/// key head's group at a single position.
///
/// A single position of a group of heads is the same attention as each head at that position: it
/// sees every attended key, or the last of them a window spans, and the heads of a group read the
/// same keys. Walked along `Q`, the group fills the part of a fragment one position would leave
/// empty, and its keys are walked once for all of it; the heads are read at their own stride, so
/// nothing is copied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueryDimension {
    /// The query positions of one head, the heads of a group beside them.
    Positions,
    /// A single position's group of heads.
    GroupHeads,
}

impl QueryDimension {
    /// The query dimension of an attention of `queries` positions seeing the keys `visibility`
    /// says. Only a position that is the last attended one reads the group's heads along the query
    /// dimension: a causal query placed first sees the first key alone, which no visibility of a
    /// group's heads states.
    pub fn new(queries: usize, visibility: AttentionVisibility) -> Self {
        match (queries, visibility.queries()) {
            (1, None | Some(QueryPlacement::Last)) => Self::GroupHeads,
            _ => Self::Positions,
        }
    }

    /// An attention of `group` heads a key head and `queries` positions seeing the keys
    /// `visibility` says, as a problem along this dimension states it: the heads beside each query,
    /// the queries, and which keys a query sees.
    pub fn read(
        self,
        group: usize,
        queries: usize,
        visibility: AttentionVisibility,
    ) -> (usize, usize, AttentionVisibility) {
        match self {
            Self::Positions => (group, queries, visibility),
            Self::GroupHeads => (1, group * queries, visibility.of_last_position()),
        }
    }

    /// `tensor`'s heads split into a group per key head over the same buffer, the queries along
    /// this dimension: `[b, kv, g, q, x]`, or where it walks the group's heads `[b, kv, q, g, x]`,
    /// the single position and the heads trading places. `dims` names which of the tensor's four
    /// dims are the batch, the heads, the queries and the last.
    pub(crate) fn view(self, tensor: &PlainTensor, group: usize, dims: [usize; 4]) -> PlainTensor {
        let (shape, strides) = (&tensor.binding().shape, &tensor.binding().strides);
        let [batch, heads, queries, last] = dims;
        let (heads_beside, along_queries) = match self {
            Self::Positions => ((group, strides[heads]), (shape[queries], strides[queries])),
            Self::GroupHeads => ((shape[queries], strides[queries]), (group, strides[heads])),
        };
        let view_shape = vec![
            shape[batch],
            shape[heads] / group,
            heads_beside.0,
            along_queries.0,
            shape[last],
        ];
        let view_strides = vec![
            strides[batch],
            strides[heads] * group,
            heads_beside.1,
            along_queries.1,
            strides[last],
        ];
        tensor.viewed(Metadata::new(view_shape, view_strides))
    }
}

#[cfg(test)]
mod tests {
    use crate::kernels::test_support::{offering, qwen};
    use crate::kernels::*;

    use cubek_microkernel::attention::{AttentionRead, S};
    use cubek_std::Hardware;
    use cubek_std::devices;
    use cubek_std::routine::Routine;

    /// Every power of two up to the widest class, the last inside the limit standing for it.
    #[test]
    fn capacity_classes_are_the_powers_of_two_to_the_widest() {
        assert_eq!(
            AttentionRoutineProblem::capacity_classes(1 << 20),
            vec![2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
        );
        assert_eq!(
            AttentionRoutineProblem::capacity_classes(100),
            vec![2, 4, 8, 16, 32, 64, 100]
        );
        assert_eq!(
            AttentionRoutineProblem::capacity_classes(64),
            vec![2, 4, 8, 16, 32, 64]
        );
    }

    /// The widest step is a multiple of every step of keys a routine walks, at every setting it
    /// lists on every device the fleet names and on an M2 Pro offering its square instruction, so
    /// a cache of whole widest steps is read unmasked; and the widest class is a multiple of it,
    /// so the classes compile every setting's launch over whole steps as well as its bounded one.
    #[test]
    fn every_step_of_keys_divides_the_widest_class() {
        assert!(
            AttentionRoutineProblem::WIDEST_CAPACITY_CLASS
                .is_multiple_of(AttentionRoutineProblem::WIDEST_STEP)
        );
        let fleet = [
            offering(devices::m2_pro(), 8),
            devices::cpu_12(),
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
            devices::m2_pro(),
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::h100(),
        ];
        let prepared = [
            fleet
                .iter()
                .map(assert_steps_divide::<_, _, UnitAttentionRoutine>)
                .sum::<usize>(),
            fleet
                .iter()
                .map(assert_steps_divide::<_, _, CubeStagedAttentionRoutine>)
                .sum(),
            fleet
                .iter()
                .map(assert_steps_divide::<_, _, HypercubeLastArrivalShuffleAttentionRoutine>)
                .sum(),
            fleet
                .iter()
                .map(assert_steps_divide::<_, _, HypercubeShufflePartialAttentionRoutine>)
                .sum(),
        ];
        assert!(
            prepared.iter().all(|&count| count > 0),
            "prepared {prepared:?}"
        );
    }

    /// A problem read from pools of pages reads its operands as stored: a table binds no
    /// operand as words, so an `f32` cache is never read as tf32.
    #[test]
    fn a_paged_problem_reads_as_stored() {
        const F32: cubecl::ir::ElemType = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32);
        let f32 = AttentionRoutineProblem::dense((1, 32, 8), (1, 4096), (128, 128), F32);
        let paged = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Pages { page_size: 16 },
            ..f32
        };
        assert_eq!(f32.work_item().readings().count(), 2);
        assert_eq!(
            paged.work_item().readings().collect::<Vec<_>>(),
            [AttentionRead::all(F32)]
        );
    }

    /// A cube whose planes read keys where they lie walks a paged cache a page at a time only
    /// where a page holds a whole number of its steps, more than one; a staging cube never does.
    #[test]
    fn a_cube_walks_pages_only_where_a_page_holds_several_whole_steps() {
        use cubek_std::routine::Routine;
        const F16: cubecl::ir::ElemType = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16);
        let hw = devices::m2_pro();
        let dense = AttentionRoutineProblem::dense((1, 32, 8), (1, 4096), (128, 128), F16);
        let paged = |page_size| AttentionRoutineProblem {
            cache: AttentionCacheLayout::Pages { page_size },
            ..dense
        };
        let shuffle = &CubeShuffleAttentionRoutine::settings(&hw)[0];
        let page_steps = |problem: &AttentionRoutineProblem| {
            let (blueprint, _) = CubeShuffleAttentionRoutine::prepare(&hw, problem, shuffle)
                .expect("the decode step prepares");
            blueprint
                .microkernel
                .page_steps
                .map(core::num::NonZeroUsize::get)
        };
        let keys = CubeShuffleAttentionRoutine::prepare(&hw, &dense, shuffle)
            .expect("the decode step prepares")
            .0
            .microkernel
            .seq_kv();
        assert_eq!(page_steps(&dense), None);
        assert_eq!(page_steps(&paged(4 * keys)), Some(4));
        assert_eq!(page_steps(&paged(keys)), None);
        assert_eq!(page_steps(&paged(3 * keys / 2)), None);
        // The M2 as Metal reports it, offering its plane fragments their simdgroup matrix.
        let fragments = offering(hw, 8);
        let staged_settings = &CubeStagedAttentionRoutine::settings(&fragments)[0];
        let (blueprint, _) =
            CubeStagedAttentionRoutine::prepare(&fragments, &paged(4 * keys), staged_settings)
                .expect("the decode step prepares");
        assert_eq!(blueprint.microkernel.page_steps, None);
    }

    /// Every routine but the two hypercube shuffles and the staged cube declines a packed cache, at
    /// every setting it lists; each of those three prepares a round-only one.
    #[test]
    fn only_the_hypercube_shuffles_and_the_staged_cube_read_a_packed_cache() {
        fn reads<R: Routine<Problem = AttentionRoutineProblem>>(
            hw: &Hardware,
            problem: &AttentionRoutineProblem,
        ) -> bool {
            R::settings(hw)
                .iter()
                .any(|settings| R::prepare(hw, problem, settings).is_ok())
        }
        fn declines<R: Routine<Problem = AttentionRoutineProblem>>(
            hw: &Hardware,
            problem: &AttentionRoutineProblem,
        ) {
            for settings in R::settings(hw) {
                assert_eq!(
                    R::prepare(hw, problem, &settings).err(),
                    Some(ATTENTION_PACKED_UNREAD),
                    "{settings}"
                );
            }
        }
        let hw = offering(devices::h100(), 16);
        let layout = PackedLayout {
            bits: crate::kernels::KvBitWidths { key: 4, value: 4 },
            fixup: crate::kernels::KeyFixup::RoundOnly,
        };
        let packed = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Packed(layout),
            ..qwen(1, 4096)
        };
        assert!(reads::<HypercubeLastArrivalShuffleAttentionRoutine>(
            &hw, &packed
        ));
        assert!(reads::<HypercubeShufflePartialAttentionRoutine>(
            &hw, &packed
        ));
        assert!(reads::<CubeStagedAttentionRoutine>(&hw, &packed));
        declines::<UnitAttentionRoutine>(&hw, &packed);
        declines::<CubeShuffleAttentionRoutine>(&hw, &packed);
        declines::<HypercubeFragmentPartialAttentionRoutine>(&hw, &packed);

        // The staged cube stages its keys from one tile, which a QJL fix-up's second is not.
        use cubek_std::routine::Routine;
        let qjl = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Packed(PackedLayout {
                fixup: crate::kernels::KeyFixup::Qjl,
                ..layout
            }),
            ..packed
        };
        for settings in CubeStagedAttentionRoutine::settings(&hw) {
            assert_eq!(
                CubeStagedAttentionRoutine::prepare(&hw, &qjl, &settings).err(),
                Some(STAGED_FIXUP_UNREAD),
                "{settings}"
            );
        }
    }

    fn assert_steps_divide<M, SM, R>(hw: &Hardware) -> usize
    where
        R: Routine<
                Problem = AttentionRoutineProblem,
                Microkernel = M,
                Blueprint = AttentionBlueprint<M, SM>,
            >,
    {
        let problems = [qwen(512, 512), qwen(1, 4096)];
        let mut prepared = 0;
        for settings in R::settings(hw) {
            for problem in &problems {
                let Ok((blueprint, _)) = R::prepare(hw, problem, &settings) else {
                    continue;
                };
                prepared += 1;
                let step = blueprint.partitioning.stage().extent(S);
                assert!(
                    AttentionRoutineProblem::WIDEST_STEP.is_multiple_of(step),
                    "{settings} on {hw:?} steps {step} keys"
                );
            }
        }
        prepared
    }

    /// A single position reads its group as rows of one head, every one attending every key: a
    /// causal single position placed last sees every attended key, so nothing is masked
    /// differently. Placed first, it sees the first key alone, so it keeps its own rows, as more
    /// positions do.
    #[test]
    fn a_single_position_reads_its_group_as_rows() {
        let causal = |queries| AttentionVisibility::Causal { queries };
        let last = causal(QueryPlacement::Last);
        let first = causal(QueryPlacement::First);
        assert_eq!(
            QueryDimension::new(1, last).read(4, 1, last),
            (1, 4, AttentionVisibility::Attended)
        );
        assert_eq!(QueryDimension::new(7, last).read(4, 7, last), (4, 7, last));
        assert_eq!(
            QueryDimension::new(1, first).read(4, 1, first),
            (4, 1, first)
        );
    }

    /// A windowed single position keeps its window as rows: every head of the group sees the
    /// last keys the window spans, which no longer depends on which row it is. More positions
    /// keep their own window.
    #[test]
    fn a_single_position_keeps_its_window_as_rows() {
        let window = core::num::NonZeroUsize::new(512).unwrap();
        let windowed = AttentionVisibility::new(true, Some(window), QueryPlacement::Last);
        assert_eq!(
            windowed,
            AttentionVisibility::Windowed {
                window,
                queries: QueryPlacement::Last
            }
        );
        assert_eq!(
            QueryDimension::new(1, windowed).read(4, 1, windowed),
            (1, 4, AttentionVisibility::Recent { window })
        );
        assert_eq!(
            QueryDimension::new(7, windowed).read(4, 7, windowed),
            (4, 7, windowed)
        );
        assert!(windowed.is_causal());
        assert!(!AttentionVisibility::Recent { window }.is_causal());
    }

    /// Serializing fragment partial drains through a single-plane scratch lets a 6-head,
    /// head-dim-256 verification problem fit in 64 KiB shared memory as a single box in both
    /// `HypercubeFragmentPartialAttentionRoutine` (up to 64 cubes) and
    /// `HypercubeStreamFragmentAttentionRoutine` on an RDNA4-like 64 KiB manual-MMA device, and
    /// lets 4 heads fit on a CMMA-only 64 KiB device where the previous all-planes drain alone
    /// exceeded 64 KiB.
    #[test]
    fn hypercube_fragments_share_kv_across_group_on_64k_lds() {
        use cubecl::features::MmaConfig;
        use cubecl::ir::TargetProperties;
        use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};
        use cubek_microkernel::attention::G;
        use cubek_std::routine::Routine;
        const F16: cubecl::ir::ElemType = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16);
        const E4M3: cubecl::ir::ElemType = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::E4M3);
        const F32: cubecl::ir::ElemType = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32);
        let squares = [F16, E4M3].map(|element| {
            [16, 32].map(|k| MmaConfig {
                a_type: element,
                b_type: element,
                cd_type: F32,
                m: 16,
                n: 16,
                k,
            })
        });
        let squares = squares.as_flattened();
        let hw = devices::offering_cmma(devices::h100(), squares.to_vec());
        let mut hw = devices::offering_mma(hw, squares.to_vec());
        devices::topology(&mut hw).max_shared_memory_size = 64 * 1024;
        let target = TargetProperties {
            mma: AmdMatrixCore::Wmma(AmdWmma::Rdna4).mma_properties(),
        };
        let hw_mma = Hardware::new(hw.properties, &target);
        assert_eq!(hw_mma.properties.hardware.max_shared_memory_size, 65_536);

        let mut problem = AttentionRoutineProblem::dense((1, 6, 1), (8, 4096), (256, 256), F16);
        problem.elements.key = E4M3;
        problem.elements.value = E4M3;

        let frag_settings = HypercubeFragmentPartialAttentionRoutine::settings(&hw_mma);
        let has_64_cube_full_group = frag_settings.iter().any(|settings| {
            settings.cubes_along_keys.get() == 64
                && HypercubeFragmentPartialAttentionRoutine::prepare(&hw_mma, &problem, settings)
                    .is_ok_and(|(bp, _)| bp.partitioning.cube_space().extent(G) == 6)
        });
        assert!(
            has_64_cube_full_group,
            "expected a 64-cube multi-head fragment candidate sharing all 6 GQA heads in 64 KiB LDS"
        );

        let stream_settings = HypercubeStreamFragmentAttentionRoutine::settings(&hw_mma);
        let has_stream_full_group = stream_settings.iter().any(|settings| {
            HypercubeStreamFragmentAttentionRoutine::prepare(&hw_mma, &problem, settings)
                .is_ok_and(|(bp, _)| bp.partitioning.cube_space().extent(G) == 6)
        });
        assert!(
            has_stream_full_group,
            "expected a stream-fragment candidate sharing all 6 GQA heads in 64 KiB LDS"
        );

        // CMMA-only 64 KiB device: 4 heads fit (previously declined from 64.5 KiB drain scratch).
        let hw_cmma = offering(devices::strix_halo(), 16);
        let has_cmma_four_heads = HypercubeFragmentPartialAttentionRoutine::settings(&hw_cmma)
            .iter()
            .any(|settings| {
                HypercubeFragmentPartialAttentionRoutine::prepare(&hw_cmma, &problem, settings)
                    .is_ok_and(|(bp, _)| bp.partitioning.cube_space().extent(G) == 4)
            });
        assert!(
            has_cmma_four_heads,
            "expected a 4-head fragment candidate to fit in 64 KiB LDS on a CMMA-only device"
        );
    }
}
