//! End-to-end Metal GPU tests for `cubek-random` on `cubek-compose`.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_compose::{ComposedOp, GraphInputs, Strategy, ValueSpec};
use cubek_random::{
    RandomMicrokernelSet, RandomProblem, RandomTransform, VALUES,
    assert_normal_respects_68_95_99_rule, assert_number_of_1_proportional_to_prob,
    assert_wald_wolfowitz_runs_test, next_seed, random_bernoulli, random_normal, random_uniform,
    seed,
};
use cubek_std::Hardware;
use cubek_std::expr::ExprTree;
use cubek_std::tensor::PlainTensor;

fn draw_over_zeros(
    shape: Vec<usize>,
    launch: impl FnOnce(&Client, TensorBinding, ElemType) -> Result<(), Decline>,
) -> Vec<f32> {
    let client = cubecl::test_device().client();
    let dtype = f32::elem_type_native();
    let zeros = vec![0.0f32; shape.iter().product()];
    let output = TensorHandle::new_contiguous(
        shape,
        client.create_from_slice(f32::as_bytes(&zeros)),
        dtype,
    );
    launch(&client, output.clone().binding(), dtype).expect("random launch succeeds");
    let read = client
        .read_one(output.handle)
        .expect("GPU read_one succeeds");
    f32::from_bytes(&read).to_vec()
}

#[test]
fn explicit_draws_are_deterministic_and_independent_of_global_rng() {
    let draw = |s| {
        draw_over_zeros(vec![4, 6], |client, out, dtype| {
            random_uniform(client, 0.0, 1.0, out, dtype, s)
        })
    };
    let expected = draw(7);
    seed(19);
    let next = next_seed();
    seed(19);
    assert_ne!(draw(23), expected);
    assert_eq!(draw(7), expected);
    assert_eq!(next_seed(), next);
}

#[test]
fn uniform_declines_bool_and_fp8_and_handles_empty() {
    let client = cubecl::test_device().client();
    let elements = [
        (ElemType::Bool, "bool"),
        (ElemType::Float(FloatKind::E2M1), "e2m1"),
        (ElemType::Float(FloatKind::E2M1x2), "e2m1"),
        (ElemType::Float(FloatKind::E2M3), "e2m3"),
        (ElemType::Float(FloatKind::E3M2), "e3m2"),
        (ElemType::Float(FloatKind::E4M3), "e4m3"),
        (ElemType::Float(FloatKind::E5M2), "e5m2"),
        (ElemType::Float(FloatKind::UE8M0), "ue8m0"),
    ];
    for (element, name) in elements {
        let output = TensorHandle::empty(&client, vec![4], element).binding();
        let declined = random_uniform(&client, 0.0, 1.0, output, element, 0);
        assert!(
            matches!(declined, Err(Decline::Unserved { why }) if why.ends_with(name)),
            "{element:?} gave {declined:?}"
        );
    }

    let empty = TensorHandle::empty(&client, vec![0, 4], ElemType::Float(FloatKind::E4M3)).binding();
    assert_eq!(
        random_uniform(&client, 0.0, 1.0, empty, ElemType::Float(FloatKind::E4M3), 0),
        Ok(())
    );
}

#[test]
fn uniform_normal_and_bernoulli_statistical_checks_and_non_pow2() {
    let u = draw_over_zeros(vec![100_003], |client, out, dtype| {
        random_uniform(client, 5.0, 17.0, out, dtype, 42)
    });
    assert!(u.iter().all(|&v| (5.0..17.0).contains(&v)));

    let n = draw_over_zeros(vec![256, 256], |client, out, dtype| {
        random_normal(client, 0.0, 1.0, out, dtype, 101)
    });
    assert_normal_respects_68_95_99_rule(&n, 0.0, 1.0);

    let b = draw_over_zeros(vec![256, 256], |client, out, dtype| {
        random_bernoulli(client, 0.5, out, dtype, 202)
    });
    assert_number_of_1_proportional_to_prob(&b, 0.5);
    assert_wald_wolfowitz_runs_test(&b, 0.0, 1.1);
}

#[test]
fn fused_random_plus_square_map_executes_in_one_composition() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let f32_ty = ElemType::Float(FloatKind::F32);
    let len = 1029usize;

    let mut comp = RandomProblem {
        len,
        elem: f32_ty,
        transform: RandomTransform::Uniform,
    }
    .composition();
    let raw = comp.outputs()[0];
    comp.values[usize::from(raw.0)].is_output = false;
    let sq = comp.map(
        vec![raw],
        ExprTree::square(),
        ValueSpec::intermediate(vec![VALUES], f32_ty),
    );
    comp.mark_output(sq);

    let (out_h, out_p) = PlainTensor::empty_contiguous(&client, vec![len].into(), f32_ty);
    let op = ComposedOp::<RandomTransform, RandomMicrokernelSet>::new(comp).expect("valid");
    let inputs = GraphInputs::new(Vec::new(), vec![out_p]).with_scalars(vec![7.0, 13.0, 2.0, 3.0]);
    op.launch(&client, &hw, &Strategy::Heuristic, &inputs)
        .expect("fused random + square succeeds");

    let bytes = client.read_one(out_h.handle).expect("read succeeds");
    let vals = f32::from_bytes(&bytes);
    assert_eq!(vals.len(), len);
    assert!(vals.iter().all(|&v| (4.0..9.0).contains(&v)));
}
