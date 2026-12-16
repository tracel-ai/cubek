//! Execution helpers delegating tiled matrix multiplication to `cubek-compose`.

use cubecl::client::Client;
use cubecl::tile::launch::Decline;
use cubek_compose::{ComposedOp, GraphInputs, Strategy as ComposeStrategy};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;

use crate::tiled::problem::MatmulProblem;

/// Declined when matmul operands have incompatible ranks, shapes, or dtypes.
pub const MATMUL_SHAPE_MISMATCH: Decline = Decline::Unserved {
    why: "matmul requires matching >=2-D batch shapes and compatible [.., M, K] x [.., K, N] -> [.., M, N]",
};

/// Execute `out = lhs @ rhs` via `cubek-compose`.
///
/// # Errors
///
/// Returns [`Decline`] if tensor shapes are incompatible or composition planning fails.
pub fn execute_tiled(
    client: &Client,
    lhs: PlainTensor,
    rhs: PlainTensor,
    out: PlainTensor,
    strategy: &ComposeStrategy,
) -> Result<(), Decline> {
    let problem = validate(&lhs, &rhs, &out, None)?;
    let hw = Hardware::from_client(client);
    let op = ComposedOp::<()>::new(problem.composition()).map_err(|_| Decline::Unserved {
        why: "invalid matmul composition",
    })?;
    op.launch(
        client,
        &hw,
        strategy,
        &GraphInputs::new(vec![lhs, rhs], vec![out]),
    )
}

/// Execute `out = lhs @ rhs + bias` in one fused `cubek-compose` composition.
///
/// # Errors
///
/// Returns [`Decline`] if tensor shapes are incompatible or composition planning fails.
pub fn execute_tiled_with_bias(
    client: &Client,
    lhs: PlainTensor,
    rhs: PlainTensor,
    bias: PlainTensor,
    out: PlainTensor,
    strategy: &ComposeStrategy,
) -> Result<(), Decline> {
    let problem = validate(&lhs, &rhs, &out, Some(&bias))?;
    let hw = Hardware::from_client(client);
    let op = ComposedOp::<()>::new(problem.composition()).map_err(|_| Decline::Unserved {
        why: "invalid matmul+bias composition",
    })?;
    op.launch(
        client,
        &hw,
        strategy,
        &GraphInputs::new(vec![lhs, rhs, bias], vec![out]),
    )
}

fn validate(
    lhs: &PlainTensor,
    rhs: &PlainTensor,
    out: &PlainTensor,
    bias: Option<&PlainTensor>,
) -> Result<MatmulProblem, Decline> {
    let ls = lhs.shape();
    let rs = rhs.shape();
    let os = out.shape();
    if ls.len() < 2 || ls.len() != rs.len() || ls.len() != os.len() {
        return Err(MATMUL_SHAPE_MISMATCH);
    }
    let rank = ls.len();
    let batch = &ls[..rank - 2];
    if &rs[..rank - 2] != batch || &os[..rank - 2] != batch {
        return Err(MATMUL_SHAPE_MISMATCH);
    }
    let (m, k) = (ls[rank - 2], ls[rank - 1]);
    let (rk, n) = (rs[rank - 2], rs[rank - 1]);
    if k != rk || os[rank - 2] != m || os[rank - 1] != n {
        return Err(MATMUL_SHAPE_MISMATCH);
    }
    if let Some(b) = bias
        && b.shape().as_slice() != [n]
    {
        return Err(MATMUL_SHAPE_MISMATCH);
    }
    Ok(MatmulProblem {
        batch: batch.to_vec(),
        m,
        k,
        n,
        lhs_elem: lhs.elem(),
        rhs_elem: rhs.elem(),
        out_elem: out.elem(),
        has_bias: bias.is_some(),
    })
}
