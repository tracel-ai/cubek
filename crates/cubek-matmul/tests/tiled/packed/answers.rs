use std::any::Any;
use std::collections::BTreeSet;
use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};

use cubecl::client::Client;
use cubek_matmul::kernels::MatmulRoutine;
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_std::Hardware;
use cubek_test_utils::{ScopeChecker, TestOutcome, ValidationResult};

use crate::matmul::Declines;
use crate::tiled::ByRoutine;
use crate::tiled::packed::PackedProduct;

/// How a list of candidates answered: those that launched and matched the host's product, those
/// that answered otherwise or panicked, and how many were refused, and why.
#[derive(Default)]
pub(crate) struct Answers {
    pub(crate) matched: usize,
    pub(crate) wrong: Vec<String>,
    pub(crate) refused: usize,
    pub(crate) reasons: BTreeSet<String>,
}

/// `routine` at each of `settings` on each of `products`, each checked against the host's product.
pub(crate) fn answered<R, M, SM>(
    routine: R,
    settings: impl FnOnce(&Hardware) -> Vec<R::Settings>,
    products: &[PackedProduct],
) -> Answers
where
    R: MatmulRoutine<M, SM>,
    M: MatmulMicrokernel,
    R::Settings: Clone,
{
    let checker = ByRoutine::new(routine, Declines::AsItStates);
    let client = cubecl::test_device().client();
    let cases = checker.at(settings(checker.hw()), products);
    let mut answers = Answers::default();
    for case in &cases {
        match catch_unwind(AssertUnwindSafe(|| checker.attempt(&client, case))) {
            Ok(Ok(TestOutcome::Validated(ValidationResult::Pass))) => answers.matched += 1,
            Ok(Ok(outcome)) => answers.wrong.push(format!("{case:?}: {outcome:?}")),
            Ok(Err(why)) if why.is_broken() => {
                answers.wrong.push(format!("{case:?} broken: {why:?}"));
            }
            Ok(Err(why)) => {
                answers.refused += 1;
                answers.reasons.insert(why.to_string());
            }
            Err(panic) => answers.wrong.push(drained(&client, case, panic)),
        }
    }
    answers
}

/// What `case` panicked with, once `client` is drained of the error the failed launch leaves queued,
/// which the next case would read.
fn drained(client: &Client, case: &impl Debug, panic: Box<dyn Any + Send>) -> String {
    let sync = AssertUnwindSafe(|| cubecl_common::future::block_on(client.sync()));
    let _ = catch_unwind(sync);
    let why = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or(panic.downcast_ref::<&str>().copied())
        .unwrap_or("a panic of another payload");
    format!("{case:?} panicked: {why}")
}
