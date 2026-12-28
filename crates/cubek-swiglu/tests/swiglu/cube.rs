//! Standalone SwiGLU candidates at every listed setting.

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_swiglu::kernels::SwigluCandidate;
use cubek_test_utils::{HostData, HostDataType, ScopeChecker, Written};

use crate::swiglu::{ELEMENTS, F32, FusedRows};

struct CubeSwiglu;

#[derive(Clone)]
struct CubeSwigluCase {
    candidate: SwigluCandidate,
    element: ElemType,
    rows: FusedRows,
}

impl core::fmt::Debug for CubeSwigluCase {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} {:?} at {:?}",
            self.candidate.settings(),
            self.rows,
            self.element
        )
    }
}

impl ScopeChecker for CubeSwiglu {
    type Case = CubeSwigluCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let out = case
            .candidate
            .launch(&case.rows.call(client, case.element))
            .unwrap_or_else(|why| panic!("{case:?} refused: {why:?}"));
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        vec![case.rows.reference(case.element)]
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        FusedRows::tolerance(case.element)
    }
}

#[test]
fn cube_routine_matches_the_reference() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let cases: Vec<_> = SwigluCandidate::list(&hw)
        .into_iter()
        .flat_map(|candidate| {
            ELEMENTS.into_iter().flat_map(move |element| {
                let candidate = candidate.clone();
                FusedRows::awkward().map(move |rows| CubeSwigluCase {
                    candidate: candidate.clone(),
                    element,
                    rows,
                })
            })
        })
        .collect();
    CubeSwiglu.check(cases);
}

#[test]
fn empty_rows_launch_nothing() {
    let client = cubecl::test_device().client();
    let floor = SwigluCandidate::floor(&Hardware::from_client(&client));
    for rows in [
        FusedRows { rows: 0, dim: 128 },
        FusedRows { rows: 3, dim: 0 },
    ] {
        let out = floor
            .launch(&rows.call(&client, F32))
            .unwrap_or_else(|why| panic!("the floor refused {rows:?}: {why:?}"));
        assert_eq!(out.shape().as_slice(), [rows.rows, rows.dim], "{rows:?}");
    }
}
