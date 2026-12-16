//! Single canonical `f64` host reference evaluator ([`CompositionReference`]) for any
//! [`ProblemComposition`].

use std::collections::HashMap;

use cubecl::tile::{Dimension, Monoid};
use cubek_std::expr::{ExprInput, ReductionAlgebra};

use crate::problem::{DomainError, ProblemComposition, ProblemNode, ValueId};
use crate::reference::HostTensor;

/// Canonical `f64` host reference evaluator for any validated [`ProblemComposition`].
///
/// # Assumptions
///
/// Input tensors supplied to [`evaluate`](Self::evaluate) cover every input [`ValueId`] declared
/// on the composition with matching dimensions and extents.
///
/// # Guarantees
///
/// Computes exact `f64` mathematical semantics for `Map`, `Reduce`, `Contract`, `Scan`, and
/// `Scatter` over any shared `Space` without hardware approximation.
#[derive(Debug, Clone)]
pub struct CompositionReference {
    composition: ProblemComposition<()>,
}

impl CompositionReference {
    /// Validate `composition` and wrap it in a host reference evaluator.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `composition` fails validation.
    pub fn new(composition: ProblemComposition<()>) -> Result<Self, DomainError> {
        composition.validate()?;
        Ok(Self { composition })
    }

    /// Borrow the underlying validated composition.
    pub fn composition(&self) -> &ProblemComposition<()> {
        &self.composition
    }

    /// Validate `composition` and evaluate it directly on ordered `inputs` and `scalars`,
    /// returning the declared output tensors in `ValueId` order.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `composition` fails validation.
    pub fn eval(
        composition: &ProblemComposition<()>,
        inputs: &[HostTensor],
        scalars: &[f64],
    ) -> Result<Vec<HostTensor>, DomainError> {
        let reference = Self::new(composition.clone())?;
        let mut map = HashMap::new();
        for (vid, tensor) in composition.inputs().into_iter().zip(inputs) {
            map.insert(vid, tensor.clone());
        }
        let outputs = reference.evaluate(&map, scalars);
        Ok(composition
            .outputs()
            .into_iter()
            .map(|vid| outputs[&vid].clone())
            .collect())
    }

    /// Evaluate all nodes in topological order and return the requested output tensors.
    pub fn evaluate(
        &self,
        inputs: &HashMap<ValueId, HostTensor>,
        scalars: &[f64],
    ) -> HashMap<ValueId, HostTensor> {
        let mut env: HashMap<ValueId, HostTensor> = inputs.clone();
        let space = &self.composition.space;

        for node in &self.composition.nodes {
            match node {
                ProblemNode::Map {
                    inputs: in_ids,
                    expr,
                    out,
                } => {
                    let out_spec = self.composition.value(*out);
                    let mut out_tensor = HostTensor::zeros(out_spec.dimensions.clone(), space);
                    let out_dims = out_tensor.dimensions.clone();
                    let out_extents = out_tensor.extents.clone();
                    for_each_point(&out_dims, &out_extents, |coords| {
                        let lookup = |d: Dimension| *coords.get(&d).unwrap_or(&0);
                        let in_vals: Vec<f64> =
                            in_ids.iter().map(|id| env[id].get(&lookup)).collect();
                        let restricted = |slot: ExprInput, role_dim: Dimension, role_idx: u32| {
                            let mut overridden = coords.clone();
                            overridden.insert(role_dim, role_idx as usize);
                            env[&in_ids[usize::from(slot.0)]]
                                .get(&|d| *overridden.get(&d).unwrap_or(&0))
                        };
                        let val = expr.eval_f64(&in_vals, &restricted, &lookup, scalars);
                        out_tensor.set(&lookup, val);
                    });
                    env.insert(*out, out_tensor);
                }
                ProblemNode::Contract {
                    semiring,
                    dims,
                    lhs,
                    rhs,
                    out,
                } => {
                    let out_spec = self.composition.value(*out);
                    let mut out_tensor = HostTensor::zeros(out_spec.dimensions.clone(), space);
                    let out_dims = out_tensor.dimensions.clone();
                    let out_extents = out_tensor.extents.clone();
                    let red_extents: Vec<usize> = dims.iter().map(|&d| space.extent(d)).collect();
                    let lhs_t = &env[lhs];
                    let rhs_t = &env[rhs];
                    for_each_point(&out_dims, &out_extents, |out_coords| {
                        let mut acc = monoid_identity_f64(semiring.add());
                        for_each_point(dims, &red_extents, |red_coords| {
                            let lookup = |d: Dimension| {
                                red_coords
                                    .get(&d)
                                    .or_else(|| out_coords.get(&d))
                                    .copied()
                                    .unwrap_or(0)
                            };
                            let prod =
                                monoid_combine_f64(semiring.mul(), lhs_t.get(&lookup), rhs_t.get(&lookup));
                            acc = monoid_combine_f64(semiring.add(), acc, prod);
                        });
                        out_tensor.set(&|d| *out_coords.get(&d).unwrap_or(&0), acc);
                    });
                    env.insert(*out, out_tensor);
                }
                ProblemNode::Reduce {
                    algebra,
                    dims,
                    input,
                    auxiliary,
                    out,
                } => {
                    let out_spec = self.composition.value(*out);
                    let mut out_tensor = HostTensor::zeros(out_spec.dimensions.clone(), space);
                    let out_dims = out_tensor.dimensions.clone();
                    let out_extents = out_tensor.extents.clone();
                    let red_extents: Vec<usize> = dims.iter().map(|&d| space.extent(d)).collect();
                    let in_t = &env[input];
                    for_each_point(&out_dims, &out_extents, |out_coords| {
                        let val = match algebra {
                            ReductionAlgebra::Scalar(m) => {
                                let mut acc = monoid_identity_f64(*m);
                                for_each_point(dims, &red_extents, |red_coords| {
                                    let lookup = |d: Dimension| {
                                        red_coords
                                            .get(&d)
                                            .or_else(|| out_coords.get(&d))
                                            .copied()
                                            .unwrap_or(0)
                                    };
                                    acc = monoid_combine_f64(*m, acc, in_t.get(&lookup));
                                });
                                acc
                            }
                            ReductionAlgebra::MaxAbs => {
                                let mut acc = 0.0f64;
                                for_each_point(dims, &red_extents, |red_coords| {
                                    let lookup = |d: Dimension| {
                                        red_coords
                                            .get(&d)
                                            .or_else(|| out_coords.get(&d))
                                            .copied()
                                            .unwrap_or(0)
                                    };
                                    let v = in_t.get(&lookup).abs();
                                    if v.is_finite() && v > acc {
                                        acc = v;
                                    }
                                });
                                acc
                            }
                            ReductionAlgebra::SumOfSquares => {
                                let mut acc = 0.0f64;
                                for_each_point(dims, &red_extents, |red_coords| {
                                    let lookup = |d: Dimension| {
                                        red_coords
                                            .get(&d)
                                            .or_else(|| out_coords.get(&d))
                                            .copied()
                                            .unwrap_or(0)
                                    };
                                    let x = in_t.get(&lookup);
                                    acc += x * x;
                                });
                                acc
                            }
                            ReductionAlgebra::ArgMax | ReductionAlgebra::ArgMin => {
                                let is_max = matches!(algebra, ReductionAlgebra::ArgMax);
                                let mut best_val =
                                    if is_max { f64::NEG_INFINITY } else { f64::INFINITY };
                                let mut best_idx = 0usize;
                                let mut linear = 0usize;
                                for_each_point(dims, &red_extents, |red_coords| {
                                    let lookup = |d: Dimension| {
                                        red_coords
                                            .get(&d)
                                            .or_else(|| out_coords.get(&d))
                                            .copied()
                                            .unwrap_or(0)
                                    };
                                    let v = in_t.get(&lookup);
                                    let wins = if is_max { v > best_val } else { v < best_val };
                                    if wins {
                                        best_val = v;
                                        best_idx = linear;
                                    }
                                    linear += 1;
                                });
                                best_idx as f64
                            }
                            ReductionAlgebra::Welford => {
                                let mut count = 0.0f64;
                                let mut mean = 0.0f64;
                                let mut m2 = 0.0f64;
                                for_each_point(dims, &red_extents, |red_coords| {
                                    let lookup = |d: Dimension| {
                                        red_coords
                                            .get(&d)
                                            .or_else(|| out_coords.get(&d))
                                            .copied()
                                            .unwrap_or(0)
                                    };
                                    let x = in_t.get(&lookup);
                                    count += 1.0;
                                    let delta = x - mean;
                                    mean += delta / count;
                                    m2 += delta * (x - mean);
                                });
                                if count > 0.0 { m2 / count } else { 0.0 }
                            }
                            ReductionAlgebra::OnlineSoftmax => {
                                let mut m = f64::NEG_INFINITY;
                                let mut l = 0.0f64;
                                for_each_point(dims, &red_extents, |red_coords| {
                                    let lookup = |d: Dimension| {
                                        red_coords
                                            .get(&d)
                                            .or_else(|| out_coords.get(&d))
                                            .copied()
                                            .unwrap_or(0)
                                    };
                                    let x = in_t.get(&lookup);
                                    let new_m = m.max(x);
                                    let rescale = if l > 0.0 { (m - new_m).exp() } else { 0.0 };
                                    let p = if x.is_finite() { (x - new_m).exp() } else { 0.0 };
                                    l = l * rescale + p;
                                    m = new_m;
                                });
                                m + l.ln()
                            }
                            ReductionAlgebra::OnlineSoftmaxProduct => {
                                let v_t = &env[&auxiliary
                                    .expect("OnlineSoftmaxProduct should carry auxiliary value")];
                                let mut m = f64::NEG_INFINITY;
                                let mut l = 0.0f64;
                                let mut o = 0.0f64;
                                for_each_point(dims, &red_extents, |red_coords| {
                                    let lookup = |d: Dimension| {
                                        red_coords
                                            .get(&d)
                                            .or_else(|| out_coords.get(&d))
                                            .copied()
                                            .unwrap_or(0)
                                    };
                                    let s = in_t.get(&lookup);
                                    let v = v_t.get(&lookup);
                                    let new_m = m.max(s);
                                    let rescale = if l > 0.0 { (m - new_m).exp() } else { 0.0 };
                                    let p = if s.is_finite() { (s - new_m).exp() } else { 0.0 };
                                    l = l * rescale + p;
                                    o = o * rescale + p * v;
                                    m = new_m;
                                });
                                if l > 0.0 { o / l } else { 0.0 }
                            }
                            ReductionAlgebra::TopK { .. } => {
                                let mut max_val = f64::NEG_INFINITY;
                                for_each_point(dims, &red_extents, |red_coords| {
                                    let lookup = |d: Dimension| {
                                        red_coords
                                            .get(&d)
                                            .or_else(|| out_coords.get(&d))
                                            .copied()
                                            .unwrap_or(0)
                                    };
                                    max_val = max_val.max(in_t.get(&lookup));
                                });
                                max_val
                            }
                        };
                        out_tensor.set(&|d| *out_coords.get(&d).unwrap_or(&0), val);
                    });
                    env.insert(*out, out_tensor);
                }
                ProblemNode::Scan {
                    algebra,
                    dim,
                    inclusive,
                    input,
                    out,
                } => {
                    let out_spec = self.composition.value(*out);
                    let mut out_tensor = HostTensor::zeros(out_spec.dimensions.clone(), space);
                    let in_t = &env[input];
                    let outer_dims: Vec<Dimension> = out_spec
                        .dimensions
                        .iter()
                        .copied()
                        .filter(|d| d != dim)
                        .collect();
                    let outer_extents: Vec<usize> =
                        outer_dims.iter().map(|&d| space.extent(d)).collect();
                    let scan_len = space.extent(*dim);
                    let m = match algebra {
                        ReductionAlgebra::Scalar(m) => *m,
                        _ => Monoid::Sum,
                    };
                    for_each_point(&outer_dims, &outer_extents, |outer_coords| {
                        let mut acc = monoid_identity_f64(m);
                        for idx in 0..scan_len {
                            let lookup = |d: Dimension| {
                                if d == *dim {
                                    idx
                                } else {
                                    *outer_coords.get(&d).unwrap_or(&0)
                                }
                            };
                            let val = in_t.get(&lookup);
                            if *inclusive {
                                acc = monoid_combine_f64(m, acc, val);
                                out_tensor.set(&lookup, acc);
                            } else {
                                out_tensor.set(&lookup, acc);
                                acc = monoid_combine_f64(m, acc, val);
                            }
                        }
                    });
                    env.insert(*out, out_tensor);
                }
                ProblemNode::Scatter {
                    algebra,
                    index,
                    index_inputs,
                    input,
                    out,
                } => {
                    let out_spec = self.composition.value(*out);
                    let m = match algebra {
                        ReductionAlgebra::Scalar(m) => *m,
                        _ => Monoid::Sum,
                    };
                    let mut out_tensor = HostTensor::zeros(out_spec.dimensions.clone(), space);
                    for v in &mut out_tensor.data {
                        *v = monoid_identity_f64(m);
                    }
                    let in_t = &env[input];
                    for_each_point(&in_t.dimensions, &in_t.extents, |coords| {
                        let lookup = |d: Dimension| *coords.get(&d).unwrap_or(&0);
                        let idx_vals: Vec<f64> =
                            index_inputs.iter().map(|id| env[id].get(&lookup)).collect();
                        let dst_linear = index
                            .eval_f64(&idx_vals, &|_, _, _| 0.0, &lookup, scalars)
                            .round() as usize;
                        if dst_linear < out_tensor.data.len() {
                            out_tensor.data[dst_linear] =
                                monoid_combine_f64(m, out_tensor.data[dst_linear], in_t.get(&lookup));
                        }
                    });
                    env.insert(*out, out_tensor);
                }
                ProblemNode::Extension { .. } => {}
            }
        }

        self.composition
            .outputs()
            .into_iter()
            .map(|id| {
                let t = env
                    .remove(&id)
                    .expect("validated output should exist in environment");
                (id, t)
            })
            .collect()
    }
}

fn monoid_identity_f64(m: Monoid) -> f64 {
    match m {
        Monoid::Sum => 0.0,
        Monoid::Prod => 1.0,
        Monoid::Max => f64::NEG_INFINITY,
        Monoid::Min => f64::INFINITY,
    }
}

fn monoid_combine_f64(m: Monoid, a: f64, b: f64) -> f64 {
    match m {
        Monoid::Sum => a + b,
        Monoid::Prod => a * b,
        Monoid::Max => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.max(b)
            }
        }
        Monoid::Min => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.min(b)
            }
        }
    }
}

fn for_each_point(
    dims: &[Dimension],
    extents: &[usize],
    mut f: impl FnMut(&HashMap<Dimension, usize>),
) {
    let total: usize = extents.iter().product::<usize>();
    if total == 0 {
        if dims.is_empty() {
            f(&HashMap::new());
        }
        return;
    }
    let mut coords = HashMap::with_capacity(dims.len());
    for linear in 0..total {
        let mut rem = linear;
        for (&dim, &ext) in dims.iter().zip(extents).rev() {
            coords.insert(dim, rem % ext);
            rem /= ext;
        }
        f(&coords);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::tile::Semiring;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Space;
    use cubek_std::expr::ExprTree;

    use crate::problem::ValueSpec;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);
    const H: Dimension = Dimension(2);
    const N: Dimension = Dimension(3);

    #[test]
    fn reference_evaluates_full_swiglu_ffn() {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let space = Space::new(&[(M, 2), (K, 3), (H, 2), (N, 2)]);
        let mut g = ProblemComposition::new(space.clone());
        let x = g.add_input(ValueSpec::input(vec![M, K], f32_ty));
        let wg = g.add_input(ValueSpec::input(vec![K, H], f32_ty));
        let wu = g.add_input(ValueSpec::input(vec![K, H], f32_ty));
        let wd = g.add_input(ValueSpec::input(vec![H, N], f32_ty));

        let gate = g.contract(Semiring::SumProd, vec![K], x, wg, f32_ty);
        let up = g.contract(Semiring::SumProd, vec![K], x, wu, f32_ty);
        let h = g.map(
            vec![gate, up],
            ExprTree::swiglu(),
            ValueSpec::intermediate(vec![M, H], f32_ty),
        );
        let out = g.contract(Semiring::SumProd, vec![H], h, wd, f32_ty);
        g.mark_output(out);

        let reference = CompositionReference::new(g).expect("valid graph");
        let mut inputs = HashMap::new();
        inputs.insert(
            x,
            HostTensor::from_data(vec![M, K], vec![2, 3], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        );
        inputs.insert(
            wg,
            HostTensor::from_data(vec![K, H], vec![3, 2], vec![1.0, 2.0, 0.5, -1.0, 0.0, 0.0]),
        );
        inputs.insert(
            wu,
            HostTensor::from_data(vec![K, H], vec![3, 2], vec![2.0, 1.0, 1.0, 2.0, 0.0, 0.0]),
        );
        inputs.insert(
            wd,
            HostTensor::from_data(vec![H, N], vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
        );

        let outputs = reference.evaluate(&inputs, &[]);
        let res = &outputs[&out].data;
        let silu = |v: f64| v / (1.0 + (-v).exp());
        assert!((res[0] - silu(1.0) * 2.0).abs() < 1e-12);
        assert!((res[1] - silu(2.0) * 1.0).abs() < 1e-12);
        assert!((res[2] - silu(0.5) * 1.0).abs() < 1e-12);
        assert!((res[3] - silu(-1.0) * 2.0).abs() < 1e-12);
    }
}
