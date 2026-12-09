//! The region SwiGLU microkernel alone: cubes gating the boxes a product drained, their gates and
//! their ups the boxes' two roles.

use crate::launch::swiglu::{RegionSwigluInput, RegionSwigluLaunch};
use crate::swiglu::{F16, F32};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

/// The input `[rows, 2, columns]` on the host, eighths between `-4` and `4`, exact in `f16`.
fn boxed(rows: usize, columns: usize) -> Vec<f32> {
    (0..rows * 2 * columns)
        .map(|i| ((i * 37) % 65) as f32 / 8.0 - 4.0)
        .collect()
}

/// `silu(gate) · up` of the input, `[rows, columns]`: the mirror of the microkernel.
fn mirror(rows: usize, columns: usize) -> HostData {
    let input = boxed(rows, columns);
    let out = (0..rows * columns)
        .map(|idx| {
            let (m, j) = (idx / columns, idx % columns);
            let gate = input[(m * 2) * columns + j];
            let up = input[(m * 2 + 1) * columns + j];
            gate / (1.0 + (-gate).exp()) * up
        })
        .collect();
    HostData::row_major(HostDataVec::F32(out), shape![rows, columns])
}

struct RegionSwiglu;

impl ScopeChecker for RegionSwiglu {
    type Case = RegionSwigluLaunch;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let [rows, roles, columns] = case.input_shape();
        let input = TestInput::builder(client.clone(), shape![rows, roles, columns])
            .dtype(case.element)
            .custom(boxed(rows, columns))
            .generate_without_host_data();
        let out = TestInput::builder(client.clone(), shape![rows, columns])
            .dtype(case.element)
            .custom(vec![-7.0; rows * columns])
            .generate_without_host_data();
        case.launch(
            client,
            input.binding().into_tensor_arg(),
            out.clone().binding().into_tensor_arg(),
        )?;
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let [rows, _, columns] = case.input_shape();
        vec![mirror(rows, columns)]
    }

    /// The output's own rounding: `f16` keeps ten bits.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F32 => 1e-5,
            _ => 2e-3,
        }
    }
}

/// Two by two cubes, each a box of 37 rows by 40 columns a role, neither a power of two, gated as
/// the host gates it: the output written at every width its rows admit, the roles read from a
/// shared-memory box one element a line, as a product drains it, and where the input lies at
/// every width too. A cube of 96 units divides none of the chunk counts, one of 37 every one: no
/// unit writes past a Region, and every Region but the first lies off the origin.
#[test]
fn cube_region_swiglu_matches_its_mirror() {
    let inputs = [RegionSwigluInput::Shared]
        .into_iter()
        .chain([1, 2, 4, 8].map(|width| RegionSwigluInput::Global { width }));
    let cases: Vec<_> = [F16, F32]
        .into_iter()
        .flat_map(|element| inputs.clone().map(move |input| (element, input)))
        .flat_map(|(element, input)| {
            [1, 2, 4, 8].into_iter().flat_map(move |width| {
                [96, 37].map(|units| RegionSwigluLaunch {
                    element,
                    rows: 37,
                    columns: 40,
                    cubes: (2, 2),
                    input,
                    width,
                    units,
                })
            })
        })
        .collect();
    RegionSwiglu.check(cases);
}
