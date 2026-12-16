//! Host `f64` reference evaluator ([`CompositionReference`]) interpreting every standard
//! [`ProblemComposition`] node.

use std::collections::HashMap;

use cubecl::tile::{Dimension, Monoid, Semiring, Space};
use cubek_std::expr::{ExprInput, ReductionAlgebra};

use crate::problem::{DomainError, ProblemComposition, ProblemNode, ValueId};
use crate::reference::HostTensor;

/// Single reference implementation evaluating any standard [`ProblemComposition`] in `f64`.
///
/// # Assumptions
///
/// The composition contains no `Extension` nodes, and supplied inputs/scalars match its declared
/// inputs, extents, and scalar count.
///
/// # Guarantees
///
/// Evaluates `Map`, `Reduce`, `Contract`, `Scan`, and `Scatter` nodes in topological order in
/// `f64` and returns one [`HostTensor`] per declared output.
#[derive(Debug, Clone)]
pub struct CompositionReference<E = ()> {
    composition: ProblemComposition<E>,
}

impl<E: Clone> CompositionReference<E> {
    /// Validate `composition` and construct a host evaluator.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `composition` fails domain validation.
    pub fn new(composition: ProblemComposition<E>) -> Result<Self, DomainError> {
        composition.validate()?;
        Ok(Self { composition })
    }

    /// Borrow the validated [`ProblemComposition`].
    pub fn composition(&self) -> &ProblemComposition<E> {
        &self.composition
    }

    /// Validate and evaluate `composition` on positional `inputs` and `scalars`.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `composition` fails validation.
    ///
    /// # Panics
    ///
    /// Panics if `inputs.len()` does not match `composition.inputs().len()` or if an `Extension`
    /// node is encountered.
    pub fn eval(
        composition: &ProblemComposition<E>,
        inputs: &[HostTensor],
        scalars: &[f64],
    ) -> Result<Vec<HostTensor>, DomainError> {
        ReferenceEvaluator::eval_positional(composition, inputs, scalars)
    }

    /// Evaluate `self.composition` on keyed `inputs` and `scalars`.
    ///
    /// # Panics
    ///
    /// Panics if any declared input is missing or an `Extension` node is encountered.
    pub fn evaluate(
        &self,
        inputs: HashMap<ValueId, HostTensor>,
        scalars: &[f64],
    ) -> Vec<HostTensor> {
        ReferenceEvaluator::evaluate(&self.composition, inputs, scalars)
    }
}

struct ReferenceEvaluator;

impl ReferenceEvaluator {
    fn eval_positional<E: Clone>(
        composition: &ProblemComposition<E>,
        inputs: &[HostTensor],
        scalars: &[f64],
    ) -> Result<Vec<HostTensor>, DomainError> {
        let reference = CompositionReference::new(composition.clone())?;
        assert_eq!(
            inputs.len(),
            composition.inputs().len(),
            "input count {} != expected {}",
            inputs.len(),
            composition.inputs().len()
        );
        let mut map = HashMap::with_capacity(inputs.len());
        for (&id, tensor) in composition.inputs().iter().zip(inputs.iter()) {
            map.insert(id, tensor.clone());
        }
        Ok(reference.evaluate(map, scalars))
    }

    fn evaluate<E>(
        composition: &ProblemComposition<E>,
        mut env: HashMap<ValueId, HostTensor>,
        scalars: &[f64],
    ) -> Vec<HostTensor> {
        let space = &composition.space;
        for node in &composition.nodes {
            let (out_id, tensor) = eval_node(composition, space, node, &env, scalars);
            env.insert(out_id, tensor);
        }
        composition
            .outputs()
            .iter()
            .map(|id| env.remove(id).expect("validated output must exist"))
            .collect()
    }
}

fn eval_node<E>(
    composition: &ProblemComposition<E>,
    space: &Space,
    node: &ProblemNode<E>,
    env: &HashMap<ValueId, HostTensor>,
    scalars: &[f64],
) -> (ValueId, HostTensor) {
    match node {
        ProblemNode::Map { inputs, expr, out } => {
            (*out, eval_map(composition, space, inputs, expr, *out, env, scalars))
        }
        ProblemNode::Contract {
            semiring,
            dims,
            lhs,
            rhs,
            out,
        } => (
            *out,
            eval_contract(composition, space, *semiring, dims, *lhs, *rhs, *out, env),
        ),
        ProblemNode::Reduce {
            algebra,
            dims,
            input,
            auxiliary,
            out,
        } => (
            *out,
            eval_reduce(composition, space, *algebra, dims, *input, *auxiliary, *out, env),
        ),
        ProblemNode::Scan {
            algebra,
            dim,
            inclusive,
            input,
            out,
        } => (
            *out,
            eval_scan(composition, space, *algebra, *dim, *inclusive, *input, *out, env),
        ),
        ProblemNode::Scatter {
            algebra,
            index,
            index_inputs,
            input,
            out,
        } => (
            *out,
            eval_scatter(
                composition,
                space,
                *algebra,
                index,
                index_inputs,
                *input,
                *out,
                env,
                scalars,
            ),
        ),
        ProblemNode::Extension { .. } => {
            panic!("CompositionReference cannot evaluate domain Extension nodes")
        }
    }
}

fn allocate_output<E>(
    composition: &ProblemComposition<E>,
    space: &Space,
    out: ValueId,
) -> (Vec<Dimension>, Vec<usize>, HostTensor) {
    let dims = composition.value(out).dimensions.clone();
    let extents: Vec<usize> = dims.iter().map(|&d| space.extent(d)).collect();
    let tensor = HostTensor::zeros(dims.clone(), extents.clone());
    (dims, extents, tensor)
}

fn eval_map<E>(
    composition: &ProblemComposition<E>,
    space: &Space,
    inputs: &[ValueId],
    expr: &cubek_std::expr::ExprTree,
    out: ValueId,
    env: &HashMap<ValueId, HostTensor>,
    scalars: &[f64],
) -> HostTensor {
    let (out_dims, out_extents, mut out_tensor) = allocate_output(composition, space, out);
    let mut in_vals = vec![0.0f64; inputs.len()];
    for_each_point(&out_extents, |coords| {
        for (slot, &vid) in inputs.iter().enumerate() {
            in_vals[slot] = read_projected(&env[&vid], &out_dims, coords, None);
        }
        let restricted = |slot: ExprInput, role_dim: Dimension, role_idx: u32| {
            read_projected(
                &env[&inputs[usize::from(slot.0)]],
                &out_dims,
                coords,
                Some((role_dim, role_idx as usize)),
            )
        };
        let coord_lookup = |dim: Dimension| {
            out_dims
                .iter()
                .position(|&d| d == dim)
                .map_or(0, |pos| coords[pos])
        };
        let val = expr.eval_f64(&in_vals, &restricted, &coord_lookup, scalars);
        let idx = out_tensor.linear_index(coords);
        out_tensor.data[idx] = val;
    });
    out_tensor
}

#[allow(clippy::too_many_arguments)]
fn eval_contract<E>(
    composition: &ProblemComposition<E>,
    space: &Space,
    semiring: Semiring,
    dims: &[Dimension],
    lhs: ValueId,
    rhs: ValueId,
    out: ValueId,
    env: &HashMap<ValueId, HostTensor>,
) -> HostTensor {
    let (out_dims, out_extents, mut out_tensor) = allocate_output(composition, space, out);
    let red_extents: Vec<usize> = dims.iter().map(|&d| space.extent(d)).collect();
    let lhs_t = &env[&lhs];
    let rhs_t = &env[&rhs];

    for_each_point(&out_extents, |out_coords| {
        let mut acc = monoid_identity_f64(semiring.add());
        for_each_point(&red_extents, |red_coords| {
            let a = read_combined(lhs_t, &out_dims, out_coords, dims, red_coords);
            let b = read_combined(rhs_t, &out_dims, out_coords, dims, red_coords);
            let prod = semiring_mul_f64(semiring, a, b);
            acc = monoid_combine_f64(semiring.add(), acc, prod);
        });
        let idx = out_tensor.linear_index(out_coords);
        out_tensor.data[idx] = acc;
    });
    out_tensor
}

#[allow(clippy::too_many_arguments)]
fn eval_reduce<E>(
    composition: &ProblemComposition<E>,
    space: &Space,
    algebra: ReductionAlgebra,
    dims: &[Dimension],
    input: ValueId,
    auxiliary: Option<ValueId>,
    out: ValueId,
    env: &HashMap<ValueId, HostTensor>,
) -> HostTensor {
    let (out_dims, out_extents, mut out_tensor) = allocate_output(composition, space, out);
    let red_extents: Vec<usize> = dims.iter().map(|&d| space.extent(d)).collect();
    let in_t = &env[&input];
    let aux_t = auxiliary.map(|id| &env[&id]);

    for_each_point(&out_extents, |out_coords| {
        let val = reduce_one_point(
            algebra,
            in_t,
            aux_t,
            &out_dims,
            out_coords,
            dims,
            &red_extents,
        );
        let idx = out_tensor.linear_index(out_coords);
        out_tensor.data[idx] = val;
    });
    out_tensor
}

fn reduce_one_point(
    algebra: ReductionAlgebra,
    in_t: &HostTensor,
    aux_t: Option<&HostTensor>,
    out_dims: &[Dimension],
    out_coords: &[usize],
    red_dims: &[Dimension],
    red_extents: &[usize],
) -> f64 {
    match algebra {
        ReductionAlgebra::Scalar(monoid) => {
            let mut acc = monoid_identity_f64(monoid);
            for_each_point(red_extents, |rc| {
                acc = monoid_combine_f64(monoid, acc, read_combined(in_t, out_dims, out_coords, red_dims, rc));
            });
            acc
        }
        ReductionAlgebra::MaxAbs => {
            let mut acc = 0.0f64;
            for_each_point(red_extents, |rc| {
                acc = acc.max(read_combined(in_t, out_dims, out_coords, red_dims, rc).abs());
            });
            acc
        }
        ReductionAlgebra::SumOfSquares => {
            let mut acc = 0.0f64;
            for_each_point(red_extents, |rc| {
                let v = read_combined(in_t, out_dims, out_coords, red_dims, rc);
                acc += v * v;
            });
            acc
        }
        ReductionAlgebra::ArgMax => reduce_arg_extrema_f64(in_t, out_dims, out_coords, red_dims, red_extents, true),
        ReductionAlgebra::ArgMin => reduce_arg_extrema_f64(in_t, out_dims, out_coords, red_dims, red_extents, false),
        ReductionAlgebra::Welford => reduce_welford_f64(in_t, out_dims, out_coords, red_dims, red_extents),
        ReductionAlgebra::OnlineSoftmax => {
            reduce_online_softmax_f64(in_t, out_dims, out_coords, red_dims, red_extents)
        }
        ReductionAlgebra::OnlineSoftmaxProduct => reduce_online_softmax_product_f64(
            in_t,
            aux_t.expect("OnlineSoftmaxProduct requires auxiliary tensor"),
            out_dims,
            out_coords,
            red_dims,
            red_extents,
        ),
        ReductionAlgebra::TopK { .. } => {
            panic!("TopK reduction algebra is not supported by CompositionReference")
        }
    }
}

fn reduce_arg_extrema_f64(
    in_t: &HostTensor,
    out_dims: &[Dimension],
    out_coords: &[usize],
    red_dims: &[Dimension],
    red_extents: &[usize],
    find_max: bool,
) -> f64 {
    let mut best_val = if find_max { f64::NEG_INFINITY } else { f64::INFINITY };
    let mut best_idx = 0usize;
    let mut flat = 0usize;
    for_each_point(red_extents, |rc| {
        let v = read_combined(in_t, out_dims, out_coords, red_dims, rc);
        let better = if find_max { v > best_val } else { v < best_val };
        if better {
            best_val = v;
            best_idx = flat;
        }
        flat += 1;
    });
    best_idx as f64
}

fn reduce_welford_f64(
    in_t: &HostTensor,
    out_dims: &[Dimension],
    out_coords: &[usize],
    red_dims: &[Dimension],
    red_extents: &[usize],
) -> f64 {
    let mut count = 0.0f64;
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    for_each_point(red_extents, |rc| {
        let x = read_combined(in_t, out_dims, out_coords, red_dims, rc);
        count += 1.0;
        let delta = x - mean;
        mean += delta / count;
        m2 += delta * (x - mean);
    });
    if count > 0.0 { m2 / count } else { 0.0 }
}

fn reduce_online_softmax_f64(
    in_t: &HostTensor,
    out_dims: &[Dimension],
    out_coords: &[usize],
    red_dims: &[Dimension],
    red_extents: &[usize],
) -> f64 {
    let mut m = f64::NEG_INFINITY;
    let mut l = 0.0f64;
    for_each_point(red_extents, |rc| {
        let x = read_combined(in_t, out_dims, out_coords, red_dims, rc);
        let m_new = m.max(x);
        let scale = if m == f64::NEG_INFINITY { 0.0 } else { (m - m_new).exp() };
        let term = if x == f64::NEG_INFINITY { 0.0 } else { (x - m_new).exp() };
        l = l * scale + term;
        m = m_new;
    });
    m + l.ln()
}

fn reduce_online_softmax_product_f64(
    scores_t: &HostTensor,
    values_t: &HostTensor,
    out_dims: &[Dimension],
    out_coords: &[usize],
    red_dims: &[Dimension],
    red_extents: &[usize],
) -> f64 {
    let mut m = f64::NEG_INFINITY;
    let mut l = 0.0f64;
    let mut acc = 0.0f64;
    for_each_point(red_extents, |rc| {
        let s = read_combined(scores_t, out_dims, out_coords, red_dims, rc);
        let v = read_combined(values_t, out_dims, out_coords, red_dims, rc);
        let m_new = m.max(s);
        let alpha = if l > 0.0 { (m - m_new).exp() } else { 0.0 };
        let p = if s > f64::NEG_INFINITY { (s - m_new).exp() } else { 0.0 };
        l = l * alpha + p;
        acc = acc * alpha + p * v;
        m = m_new;
    });
    if l > 0.0 { acc / l } else { 0.0 }
}

#[allow(clippy::too_many_arguments)]
fn eval_scan<E>(
    composition: &ProblemComposition<E>,
    space: &Space,
    algebra: ReductionAlgebra,
    dim: Dimension,
    inclusive: bool,
    input: ValueId,
    out: ValueId,
    env: &HashMap<ValueId, HostTensor>,
) -> HostTensor {
    let monoid = match algebra {
        ReductionAlgebra::Scalar(m) => m,
        _ => panic!("Scan requires a scalar Monoid"),
    };
    let (out_dims, out_extents, mut out_tensor) = allocate_output(composition, space, out);
    let in_t = &env[&input];
    let scan_axis = out_dims
        .iter()
        .position(|&d| d == dim)
        .expect("scan dim in output");
    let scan_ext = out_extents[scan_axis];
    let mut other_extents = out_extents.clone();
    other_extents[scan_axis] = 1;

    for_each_point(&other_extents, |base_coords| {
        let mut coords = base_coords.to_vec();
        let mut acc = monoid_identity_f64(monoid);
        for s in 0..scan_ext {
            coords[scan_axis] = s;
            let x = in_t.get(&coords);
            let next = monoid_combine_f64(monoid, acc, x);
            let idx = out_tensor.linear_index(&coords);
            out_tensor.data[idx] = if inclusive { next } else { acc };
            acc = next;
        }
    });
    out_tensor
}

#[allow(clippy::too_many_arguments)]
fn eval_scatter<E>(
    composition: &ProblemComposition<E>,
    space: &Space,
    algebra: ReductionAlgebra,
    index: &cubek_std::expr::ExprTree,
    index_inputs: &[ValueId],
    input: ValueId,
    out: ValueId,
    env: &HashMap<ValueId, HostTensor>,
    scalars: &[f64],
) -> HostTensor {
    let monoid = match algebra {
        ReductionAlgebra::Scalar(m) => m,
        _ => panic!("Scatter requires a scalar Monoid"),
    };
    let (_, _, mut out_tensor) = allocate_output(composition, space, out);
    let ident = monoid_identity_f64(monoid);
    out_tensor.data.fill(ident);

    let in_t = &env[&input];
    let in_dims = &in_t.dimensions;
    let in_extents = &in_t.extents;
    let mut idx_vals = vec![0.0f64; index_inputs.len()];

    for_each_point(in_extents, |coords| {
        for (slot, &vid) in index_inputs.iter().enumerate() {
            idx_vals[slot] = read_projected(&env[&vid], in_dims, coords, None);
        }
        let restricted = |slot: ExprInput, role_dim: Dimension, role_idx: u32| {
            read_projected(
                &env[&index_inputs[usize::from(slot.0)]],
                in_dims,
                coords,
                Some((role_dim, role_idx as usize)),
            )
        };
        let coord_lookup = |dim: Dimension| {
            in_dims
                .iter()
                .position(|&d| d == dim)
                .map_or(0, |pos| coords[pos])
        };
        let dst = index.eval_f64(&idx_vals, &restricted, &coord_lookup, scalars) as usize;
        if dst < out_tensor.data.len() {
            let v = in_t.get(coords);
            out_tensor.data[dst] = monoid_combine_f64(monoid, out_tensor.data[dst], v);
        }
    });
    out_tensor
}

fn semiring_mul_f64(semiring: Semiring, a: f64, b: f64) -> f64 {
    match semiring {
        Semiring::SumProd => a * b,
        Semiring::MinSum | Semiring::MaxSum => a + b,
    }
}

fn monoid_identity_f64(monoid: Monoid) -> f64 {
    match monoid {
        Monoid::Sum => 0.0,
        Monoid::Prod => 1.0,
        Monoid::Max => f64::NEG_INFINITY,
        Monoid::Min => f64::INFINITY,
    }
}

fn monoid_combine_f64(monoid: Monoid, a: f64, b: f64) -> f64 {
    match monoid {
        Monoid::Sum => a + b,
        Monoid::Prod => a * b,
        Monoid::Max => a.max(b),
        Monoid::Min => a.min(b),
    }
}

fn read_projected(
    tensor: &HostTensor,
    out_dims: &[Dimension],
    out_coords: &[usize],
    override_dim: Option<(Dimension, usize)>,
) -> f64 {
    let coords: Vec<usize> = tensor
        .dimensions
        .iter()
        .zip(&tensor.extents)
        .map(|(&dim, &ext)| lookup_dim_coord(dim, ext, out_dims, out_coords, override_dim))
        .collect();
    tensor.get(&coords)
}

fn lookup_dim_coord(
    dim: Dimension,
    ext: usize,
    out_dims: &[Dimension],
    out_coords: &[usize],
    override_dim: Option<(Dimension, usize)>,
) -> usize {
    if let Some((od, oc)) = override_dim
        && od == dim
    {
        return oc;
    }
    let raw = out_dims
        .iter()
        .position(|&d| d == dim)
        .map_or(0, |pos| out_coords[pos]);
    if ext <= 1 { 0 } else { raw }
}

fn read_combined(
    tensor: &HostTensor,
    out_dims: &[Dimension],
    out_coords: &[usize],
    red_dims: &[Dimension],
    red_coords: &[usize],
) -> f64 {
    let coords: Vec<usize> = tensor
        .dimensions
        .iter()
        .zip(&tensor.extents)
        .map(|(&dim, &ext)| {
            let raw = red_dims
                .iter()
                .position(|&d| d == dim)
                .map(|pos| red_coords[pos])
                .or_else(|| out_dims.iter().position(|&d| d == dim).map(|pos| out_coords[pos]))
                .unwrap_or(0);
            if ext <= 1 { 0 } else { raw }
        })
        .collect();
    tensor.get(&coords)
}

fn for_each_point(extents: &[usize], mut f: impl FnMut(&[usize])) {
    if extents.is_empty() {
        f(&[]);
        return;
    }
    if extents.contains(&0) {
        return;
    }
    let mut coords = vec![0usize; extents.len()];
    loop {
        f(&coords);
        let mut axis = extents.len();
        while axis > 0 {
            axis -= 1;
            coords[axis] += 1;
            if coords[axis] < extents[axis] {
                break;
            }
            coords[axis] = 0;
            if axis == 0 {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::expr::ExprTree;

    use super::*;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn evaluates_matmul_and_reductions_and_scan() {
        let mut b = ProblemComposition::<()>::builder(Space::new(&[(M, 2), (N, 2), (K, 2)]));
        let a = b.input(&[M, K], F32);
        let w = b.input(&[K, N], F32);
        let out = b.contract(Semiring::SumProd, &[K], a, w, &[M, N], F32);
        b.output(out);
        let comp = b.build().expect("valid");

        let lhs = HostTensor::from_data(vec![M, K], vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let rhs = HostTensor::from_data(vec![K, N], vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);
        let res = CompositionReference::eval(&comp, &[lhs, rhs], &[]).expect("eval");
        assert_eq!(res[0].data, vec![19.0, 22.0, 43.0, 50.0]);

        let mut sb = ProblemComposition::<()>::builder(Space::new(&[(M, 4)]));
        let x = sb.input(&[M], F32);
        let scanned = sb.scan(Monoid::Sum, M, true, x, F32);
        sb.output(scanned);
        let scan_comp = sb.build().expect("valid");
        let in_t = HostTensor::from_data(vec![M], vec![4], vec![1.0, 2.0, 3.0, 4.0]);
        let scan_res = CompositionReference::eval(&scan_comp, &[in_t], &[]).expect("scan");
        assert_eq!(scan_res[0].data, vec![1.0, 3.0, 6.0, 10.0]);

        let mut mb = ProblemComposition::<()>::builder(Space::new(&[(M, 3)]));
        let mx = mb.input(&[M], F32);
        let sq = mb.map(&[mx], ExprTree::square(), &[M], F32);
        let sum = mb.reduce(Monoid::Sum, &[M], sq, F32);
        mb.output(sum);
        let red_comp = mb.build().expect("valid");
        let red_res = CompositionReference::eval(
            &red_comp,
            &[HostTensor::from_data(vec![M], vec![3], vec![2.0, 3.0, 4.0])],
            &[],
        )
        .expect("reduce");
        assert_eq!(red_res[0].data, vec![29.0]);
    }
}
