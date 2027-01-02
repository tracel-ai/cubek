//! Elementary problems ([`ElementaryProblem`]) forming the nodes of a problem composition.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Semiring};
use cubek_std::algebra::Algebra;
use cubek_std::band::BandVisibility;
use cubek_std::operand::TensorId;

use crate::planning::{ContractProblemRef, ReduceProblemRef};

use super::{DomainTransformKind, MapOp};

/// One elementary mathematical problem over a subspace of the enclosing composition's space.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ElementaryProblem {
    /// Pointwise map over each coordinate.
    Map(MapOp),
    /// Reduction combining values along `dims` using `algebra`.
    Reduce {
        /// Associative combining algebra.
        algebra: Algebra,
        /// Dimensions eliminated by the reduction. Arrival Usage and Membership Usage.
        dims: Vec<Dimension>,
        /// Optional runtime scalar operand providing `k` for [`Algebra::TopK`].
        runtime_k_input: Option<TensorId>,
    },
    /// Contraction pairing two inputs and combining along `dims` using `semiring`.
    Contract {
        /// Semiring defining the pairing and accumulation operations.
        semiring: Semiring,
        /// Shared dimensions contracted away. Arrival Usage and Membership Usage.
        dims: Vec<Dimension>,
        /// Element type used to accumulate partial results.
        accum_elem: ElemType,
    },
    /// Running prefix combination along `dim` using `algebra`.
    Scan {
        /// Associative combining algebra.
        algebra: Algebra,
        /// Dimension scanned in order.
        dim: Dimension,
        /// Whether each output excludes the element at its own position.
        exclusive: bool,
    },
    /// Routes input values to coordinates given by `index_input`, combining collisions with
    /// `algebra`.
    Scatter {
        /// Algebra combining colliding writes.
        algebra: Algebra,
        /// Tensor supplying target coordinates.
        index_input: TensorId,
        /// Dimensions addressed by `index_input`. Arrival Usage and Membership Usage.
        dims: Vec<Dimension>,
    },
    /// Irreducible domain-specific transform.
    DomainTransform(DomainTransformKind),
}

impl ElementaryProblem {
    /// Returns the inner [`MapOp`] when this problem is [`ElementaryProblem::Map`].
    pub(crate) const fn as_map(&self) -> Option<MapOp> {
        match *self {
            Self::Map(op) => Some(op),
            _ => None,
        }
    }

    /// Returns a borrowed [`ReduceProblemRef`] when this problem is [`ElementaryProblem::Reduce`].
    pub(crate) fn as_reduce(&self) -> Option<ReduceProblemRef<'_>> {
        match self {
            Self::Reduce {
                algebra,
                dims,
                runtime_k_input,
            } => Some(ReduceProblemRef {
                algebra: *algebra,
                dims: dims.as_slice(),
                runtime_k_input: *runtime_k_input,
            }),
            _ => None,
        }
    }

    /// Returns whether this is the ordinary matmul contracting exactly `dims`.
    pub(crate) fn is_sum_prod_over(&self, dims: &[Dimension]) -> bool {
        self.as_contract()
            .is_some_and(|contract| contract.semiring == Semiring::SumProd && contract.dims == dims)
    }

    /// Returns a borrowed [`ContractProblemRef`] when this problem is
    /// [`ElementaryProblem::Contract`].
    pub(crate) fn as_contract(&self) -> Option<ContractProblemRef<'_>> {
        match self {
            Self::Contract {
                semiring,
                dims,
                accum_elem,
            } => Some(ContractProblemRef {
                semiring: *semiring,
                dims: dims.as_slice(),
                accum_elem: *accum_elem,
            }),
            _ => None,
        }
    }

    /// Returns the inner [`DomainTransformKind`] when this problem is
    /// [`ElementaryProblem::DomainTransform`].
    pub(crate) const fn as_domain_transform(&self) -> Option<DomainTransformKind> {
        match *self {
            Self::DomainTransform(kind) => Some(kind),
            _ => None,
        }
    }

    /// Returns `true` when this problem is a reduction whose algebra is a streaming bridge.
    pub(crate) fn is_streaming_bridge(&self) -> bool {
        matches!(
            self,
            Self::Reduce { algebra, .. } if algebra.is_streaming_bridge()
        )
    }

    /// Returns `true` when this problem is a top-`k` selection reduction.
    pub(crate) const fn is_selection(&self) -> bool {
        matches!(
            self,
            Self::Reduce {
                algebra: Algebra::TopK | Algebra::ArgTopK,
                ..
            }
        )
    }

    /// Returns `true` when this problem is a non-selection reduction.
    pub(crate) const fn is_non_selection_reduce(&self) -> bool {
        match self {
            Self::Reduce {
                algebra: Algebra::TopK | Algebra::ArgTopK,
                ..
            } => false,
            Self::Reduce { .. } => true,
            _ => false,
        }
    }

    /// Returns the auxiliary tensor identifier referenced by this problem (runtime `k` for a
    /// reduction or `index_input` for a scatter), if any.
    pub(crate) const fn auxiliary_tensor(&self) -> Option<TensorId> {
        match *self {
            Self::Reduce {
                runtime_k_input, ..
            } => runtime_k_input,
            Self::Scatter { index_input, .. } => Some(index_input),
            _ => None,
        }
    }

    /// Returns the slice of coordinate dimensions explicitly referenced by this problem.
    pub(crate) fn referenced_dims(&self) -> &[Dimension] {
        match self {
            Self::Map(MapOp::DivExtent { dim } | MapOp::Restrict { dim, .. })
            | Self::Scan { dim, .. }
            | Self::DomainTransform(DomainTransformKind::Fft { dim, .. }) => {
                core::slice::from_ref(dim)
            }
            Self::Reduce { dims, .. }
            | Self::Contract { dims, .. }
            | Self::Scatter { dims, .. } => dims.as_slice(),
            Self::Map(_) => &[],
        }
    }

    /// Returns the [`BandVisibility`] carried by a [`MapOp::BandMask`] problem, if any.
    pub(crate) const fn band_visibility(&self) -> Option<BandVisibility> {
        match *self {
            Self::Map(op) => op.band_visibility(),
            _ => None,
        }
    }

    /// Returns this problem with any auxiliary tensor identifier transformed by `map`.
    pub(crate) fn map_auxiliary_tensor(self, map: impl FnOnce(TensorId) -> TensorId) -> Self {
        match self {
            Self::Reduce {
                algebra,
                dims,
                runtime_k_input,
            } => Self::Reduce {
                algebra,
                dims,
                runtime_k_input: runtime_k_input.map(map),
            },
            Self::Scatter {
                algebra,
                index_input,
                dims,
            } => Self::Scatter {
                algebra,
                index_input: map(index_input),
                dims,
            },
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Monoid, Semiring};
    use cubek_std::algebra::Algebra;
    use cubek_std::band::{BandAnchor, BandVisibility};
    use cubek_std::operand::{FftLayout, FftStageKind, TensorId};

    use super::ElementaryProblem;
    use crate::planning::{ContractProblemRef, ReduceProblemRef};
    use crate::problem::{DomainTransformKind, MapOp};

    #[test]
    fn elementary_problem_queries_cover_all_variants() {
        const D0: Dimension = Dimension(0);
        const D1: Dimension = Dimension(1);
        const F32: ElemType = ElemType::Float(FloatKind::F32);
        let aux = TensorId::new(7);
        let causal = BandVisibility::Causal {
            anchor: BandAnchor::First,
        };

        let plain_map = ElementaryProblem::Map(MapOp::Mul);
        assert_eq!(plain_map.as_map(), Some(MapOp::Mul));
        assert_eq!(plain_map.as_reduce(), None);
        assert_eq!(plain_map.as_contract(), None);
        assert_eq!(plain_map.as_domain_transform(), None);
        assert!(!plain_map.is_streaming_bridge());
        assert!(!plain_map.is_selection());
        assert!(!plain_map.is_non_selection_reduce());
        assert_eq!(plain_map.auxiliary_tensor(), None);
        assert_eq!(plain_map.referenced_dims(), &[]);
        assert_eq!(plain_map.band_visibility(), None);

        let dim_map = ElementaryProblem::Map(MapOp::DivExtent { dim: D0 });
        assert_eq!(dim_map.referenced_dims(), &[D0]);

        let restrict_map = ElementaryProblem::Map(MapOp::Restrict { dim: D1, index: 0 });
        assert_eq!(restrict_map.referenced_dims(), &[D1]);

        let band_map = ElementaryProblem::Map(MapOp::BandMask {
            visibility: causal,
            has_external_mask: true,
            has_lengths: false,
        });
        assert_eq!(band_map.band_visibility(), Some(causal));
        assert_eq!(band_map.referenced_dims(), &[]);

        let sum_reduce = ElementaryProblem::Reduce {
            algebra: Algebra::Monoid(Monoid::Sum),
            dims: vec![D1],
            runtime_k_input: None,
        };
        assert_eq!(
            sum_reduce.as_reduce(),
            Some(ReduceProblemRef {
                algebra: Algebra::Monoid(Monoid::Sum),
                dims: &[D1],
                runtime_k_input: None,
            })
        );
        assert!(!sum_reduce.is_streaming_bridge());
        assert!(!sum_reduce.is_selection());
        assert!(sum_reduce.is_non_selection_reduce());
        assert_eq!(sum_reduce.auxiliary_tensor(), None);
        assert_eq!(sum_reduce.referenced_dims(), &[D1]);

        let bridge_reduce = ElementaryProblem::Reduce {
            algebra: Algebra::OnlineSoftmax,
            dims: vec![D1],
            runtime_k_input: None,
        };
        assert!(bridge_reduce.is_streaming_bridge());
        assert!(!bridge_reduce.is_selection());
        assert!(bridge_reduce.is_non_selection_reduce());

        let topk_reduce = ElementaryProblem::Reduce {
            algebra: Algebra::TopK,
            dims: vec![D0, D1],
            runtime_k_input: Some(aux),
        };
        assert!(!topk_reduce.is_streaming_bridge());
        assert!(topk_reduce.is_selection());
        assert!(!topk_reduce.is_non_selection_reduce());
        assert_eq!(topk_reduce.auxiliary_tensor(), Some(aux));
        assert_eq!(topk_reduce.referenced_dims(), &[D0, D1]);

        let arg_topk = ElementaryProblem::Reduce {
            algebra: Algebra::ArgTopK,
            dims: vec![D0],
            runtime_k_input: None,
        };
        assert!(arg_topk.is_selection());
        assert!(!arg_topk.is_non_selection_reduce());

        let contract = ElementaryProblem::Contract {
            semiring: Semiring::SumProd,
            dims: vec![D0],
            accum_elem: F32,
        };
        assert_eq!(
            contract.as_contract(),
            Some(ContractProblemRef {
                semiring: Semiring::SumProd,
                dims: &[D0],
                accum_elem: F32,
            })
        );
        assert_eq!(contract.auxiliary_tensor(), None);
        assert_eq!(contract.referenced_dims(), &[D0]);
        assert_eq!(contract.band_visibility(), None);

        let scan = ElementaryProblem::Scan {
            algebra: Algebra::Monoid(Monoid::Sum),
            dim: D0,
            exclusive: false,
        };
        assert_eq!(scan.auxiliary_tensor(), None);
        assert_eq!(scan.referenced_dims(), &[D0]);

        let scatter = ElementaryProblem::Scatter {
            algebra: Algebra::Monoid(Monoid::Sum),
            index_input: aux,
            dims: vec![D0, D1],
        };
        assert_eq!(scatter.auxiliary_tensor(), Some(aux));
        assert_eq!(scatter.referenced_dims(), &[D0, D1]);

        let fft = DomainTransformKind::Fft {
            inverse: false,
            real: false,
            stage: FftStageKind::Direct,
            layout: FftLayout::Planar,
            dim: D1,
        };
        let domain = ElementaryProblem::DomainTransform(fft);
        assert_eq!(domain.as_domain_transform(), Some(fft));
        assert_eq!(domain.auxiliary_tensor(), None);
        assert_eq!(domain.referenced_dims(), &[D1]);

        let mapped_id = TensorId::new(19);
        assert_eq!(
            topk_reduce
                .clone()
                .map_auxiliary_tensor(|_| mapped_id)
                .auxiliary_tensor(),
            Some(mapped_id)
        );
        assert_eq!(
            scatter
                .clone()
                .map_auxiliary_tensor(|_| mapped_id)
                .auxiliary_tensor(),
            Some(mapped_id)
        );
        assert_eq!(
            plain_map
                .clone()
                .map_auxiliary_tensor(|_| mapped_id)
                .auxiliary_tensor(),
            None
        );
    }
}
