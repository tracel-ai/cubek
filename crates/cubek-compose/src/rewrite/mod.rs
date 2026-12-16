//! Pass 1 exact algebraic rewrites over [`ProblemComposition`](crate::problem::ProblemComposition).

mod map_fusion;
mod online_softmax;
mod shared_input;

pub use map_fusion::fuse_maps;
pub use online_softmax::{CoupledOnlineSoftmax, couple_online_softmax};
pub use shared_input::{PAIRED_ROLE, SharedInputGroup, find_shared_input_groups};

use crate::problem::ProblemComposition;

/// Output of Pass 1 algebraic rewrites: the rewritten composition plus detected algebraic pairings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewrittenComposition<E = ()> {
    pub composition: ProblemComposition<E>,
    pub shared_input_groups: Vec<SharedInputGroup>,
    pub coupled_softmaxes: Vec<CoupledOnlineSoftmax>,
}

/// Apply all exact algebraic rewrites (Map fusion, online-softmax coupling, shared-input pairing).
pub fn rewrite<E: Clone>(composition: &ProblemComposition<E>) -> RewrittenComposition<E> {
    let fused = fuse_maps(composition);
    let (coupled, coupled_softmaxes) = couple_online_softmax(&fused);
    let shared_input_groups = find_shared_input_groups(&coupled);
    RewrittenComposition {
        composition: coupled,
        shared_input_groups,
        coupled_softmaxes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Semiring, Space};
    use cubek_std::expr::{ExprTree, ReductionAlgebra};

    use crate::problem::ValueSpec;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);
    const H: Dimension = Dimension(2);
    const Q: Dimension = Dimension(3);
    const KV: Dimension = Dimension(4);
    const D: Dimension = Dimension(5);
    const DV: Dimension = Dimension(6);

    #[test]
    fn rewrites_swiglu_shared_input_and_flash_attention_softmax() {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let space = Space::new(&[(M, 8), (K, 16), (H, 32)]);
        let mut g: ProblemComposition = ProblemComposition::new(space);
        let x = g.add_input(ValueSpec::input(vec![M, K], f32_ty));
        let wg = g.add_input(ValueSpec::input(vec![K, H], f32_ty));
        let wu = g.add_input(ValueSpec::input(vec![K, H], f32_ty));
        let gate = g.contract(Semiring::SumProd, vec![K], x, wg, f32_ty);
        let up = g.contract(Semiring::SumProd, vec![K], x, wu, f32_ty);
        let out = g.map(
            vec![gate, up],
            ExprTree::swiglu(),
            ValueSpec::intermediate(vec![M, H], f32_ty),
        );
        g.mark_output(out);

        let rw = rewrite(&g);
        assert_eq!(rw.shared_input_groups.len(), 1);
        assert_eq!(rw.shared_input_groups[0].weights, vec![wg, wu]);

        let attn_space = Space::new(&[(Q, 8), (KV, 16), (D, 8), (DV, 8)]);
        let mut ag: ProblemComposition = ProblemComposition::new(attn_space);
        let q_in = ag.add_input(ValueSpec::input(vec![Q, D], f32_ty));
        let k_in = ag.add_input(ValueSpec::input(vec![KV, D], f32_ty));
        let v_in = ag.add_input(ValueSpec::input(vec![KV, DV], f32_ty));
        let s = ag.contract(Semiring::SumProd, vec![D], q_in, k_in, f32_ty);
        let ml = ag.reduce(ReductionAlgebra::OnlineSoftmax, vec![KV], s, f32_ty);
        let p = ag.map(
            vec![s, ml],
            ExprTree::identity(),
            ValueSpec::intermediate(vec![Q, KV], f32_ty),
        );
        let o = ag.contract(Semiring::SumProd, vec![KV], p, v_in, f32_ty);
        ag.mark_output(o);

        let arw = rewrite(&ag);
        assert_eq!(arw.coupled_softmaxes.len(), 1);
        assert_eq!(arw.composition.nodes.len(), 2); // Contract(Q,K) + Reduce(OnlineSoftmaxProduct)
    }
}
