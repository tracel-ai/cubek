//! Declarative epilogue splicing ([`ComposedSink`]) attaching a consumer composition onto a
//! producer's output value.

use cubecl::tile::{Dimension, Space};

use crate::problem::{DomainError, ProblemComposition, ValueId};

/// Declarative epilogue [`ProblemComposition`] spliced onto a producer's output value.
///
/// # Assumptions
///
/// `entry_input` is an external input of `epilogue`, and `epilogue` is validated.
///
/// # Guarantees
///
/// [`ComposedSink::splice_onto`] produces a validated combined [`ProblemComposition`] whose space
/// is the union of producer and epilogue spaces, with non-colliding `ValueId`s and `ScalarId`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposedSink<E = ()> {
    pub epilogue: ProblemComposition<E>,
    pub entry_input: ValueId,
}

impl<E: Clone> ComposedSink<E> {
    /// Validate `epilogue` and bind `entry_input` as the splice entry point.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `epilogue` is invalid or `entry_input` is not an input of
    /// `epilogue`.
    pub fn new(epilogue: ProblemComposition<E>, entry_input: ValueId) -> Result<Self, DomainError> {
        epilogue.validate()?;
        if !epilogue.is_input(entry_input) {
            return Err(DomainError::UnknownValue(entry_input));
        }
        Ok(Self {
            epilogue,
            entry_input,
        })
    }

    /// Splice `self.epilogue` onto `producer_output` of `producer`, unioning their spaces and
    /// shifting `epilogue`'s scalar IDs past `producer.scalar_count`.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `producer_output` is not an output of `producer`, has
    /// mismatched dimensions/element type with `self.entry_input`, or the merged graph is invalid.
    pub fn splice_onto(
        &self,
        producer: &ProblemComposition<E>,
        producer_output: ValueId,
    ) -> Result<ProblemComposition<E>, DomainError> {
        producer.validate()?;
        if !producer.is_output(producer_output) {
            return Err(DomainError::UnknownValue(producer_output));
        }
        let prod_spec = producer.value(producer_output);
        let entry_spec = self.epilogue.value(self.entry_input);
        if prod_spec != entry_spec {
            return Err(DomainError::UnknownValue(producer_output));
        }

        let merged_space = union_spaces(&producer.space, &self.epilogue.space)?;
        let mut values = producer.values.clone();
        let mut inputs = producer.inputs.clone();
        let mut outputs: Vec<ValueId> = producer
            .outputs
            .iter()
            .copied()
            .filter(|&id| id != producer_output)
            .collect();

        let mut remap = vec![ValueId(0); self.epilogue.values.len()];
        for (idx, spec) in self.epilogue.values.iter().enumerate() {
            let eid = ValueId(idx as u16);
            if eid == self.entry_input {
                remap[idx] = producer_output;
                continue;
            }
            let new_id = ValueId(values.len() as u16);
            remap[idx] = new_id;
            values.push(spec.clone());
        }
        for &ein in &self.epilogue.inputs {
            if ein != self.entry_input {
                inputs.push(remap[usize::from(ein.0)]);
            }
        }
        for &eout in &self.epilogue.outputs {
            outputs.push(remap[usize::from(eout.0)]);
        }

        let scalar_offset = producer.scalar_count;
        let mut nodes = producer.nodes.clone();
        for node in &self.epilogue.nodes {
            nodes.push(node.remap_values(&remap).shift_scalars(scalar_offset));
        }

        let merged = ProblemComposition {
            space: merged_space,
            values,
            inputs,
            outputs,
            nodes,
            scalar_count: producer.scalar_count + self.epilogue.scalar_count,
        };
        merged.validate()?;
        Ok(merged)
    }
}

fn union_spaces(a: &Space, b: &Space) -> Result<Space, DomainError> {
    let mut pairs: Vec<(Dimension, usize)> = (0..a.rank())
        .map(|i| {
            let d = a.dimension_at(i);
            (d, a.extent(d))
        })
        .collect();
    for i in 0..b.rank() {
        let d = b.dimension_at(i);
        let ext = b.extent(d);
        if let Some((_, existing)) = pairs.iter().find(|(dim, _)| *dim == d) {
            if *existing != ext {
                return Err(DomainError::DimensionOutsideSpace(ValueId(0), d));
            }
        } else {
            pairs.push((d, ext));
        }
    }
    Ok(Space::new(&pairs))
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Dimension;
    use cubek_std::expr::ExprTree;

    use super::*;

    #[test]
    fn splices_epilogue_and_shifts_scalars() {
        let m = Dimension(0);
        let f32_ty = ElemType::Float(FloatKind::F32);

        let mut p = ProblemComposition::<()>::builder(Space::new(&[(m, 8)]));
        let x = p.input(&[m], f32_ty);
        let s0 = p.scalar();
        let mut pe = ExprTree::builder();
        let px = pe.input(0);
        let ps = pe.scalar(s0);
        let p_sum = pe.add(px, ps);
        let prod_out = p.map(&[x], pe.finish(p_sum), &[m], f32_ty);
        p.output(prod_out);
        let producer = p.build().expect("valid producer");

        let mut e = ProblemComposition::<()>::builder(Space::new(&[(m, 8)]));
        let entry = e.input(&[m], f32_ty);
        let es0 = e.scalar();
        let mut ee = ExprTree::builder();
        let ex = ee.input(0);
        let es = ee.scalar(es0);
        let e_prod = ee.mul(ex, es);
        let ep_out = e.map(&[entry], ee.finish(e_prod), &[m], f32_ty);
        e.output(ep_out);
        let epilogue = e.build().expect("valid epilogue");

        let sink = ComposedSink::new(epilogue, entry).expect("valid sink");
        let merged = sink.splice_onto(&producer, prod_out).expect("spliced");
        assert_eq!(merged.scalar_count, 2);
        assert_eq!(merged.nodes.len(), 2);
        assert_eq!(merged.outputs().len(), 1);
    }
}
