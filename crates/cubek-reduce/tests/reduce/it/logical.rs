//! The `Any` / `All` logical reductions over a mask whose rows hold none, every, and one of their
//! values set, so each writes both a `0` and a `1`, which random inputs (`reduce_dim.rs`) leave to
//! chance.

use cubecl::zspace::{Shape, Strides};
use cubek_test_utils::ScopeChecker;

use crate::reduce::it::test_case::{Op, ReduceScopeChecker, TestCase, UNIT};

const ROW_COUNT: usize = 3;
const ROW_VALUE_COUNT: usize = 4;

fn mask_case() -> TestCase {
    #[rustfmt::skip]
    let data = vec![
        0.0, 0.0, 0.0, 0.0,
        1.0, 1.0, 1.0, 1.0,
        0.0, 1.0, 0.0, 0.0,
    ];
    TestCase::new::<f32>(
        Shape::new([ROW_COUNT, ROW_VALUE_COUNT]),
        Strides::new(&[ROW_VALUE_COUNT, 1]),
        1,
        UNIT,
    )
    .with_data(data)
}

#[test]
fn any_writes_a_flag_a_row() {
    ReduceScopeChecker.check([mask_case().reduced_by(Op::Any)]);
}

#[test]
fn all_writes_a_flag_a_row() {
    ReduceScopeChecker.check([mask_case().reduced_by(Op::All)]);
}
