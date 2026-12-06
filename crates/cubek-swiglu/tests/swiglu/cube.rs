//! The cube routine at every setting it lists: the family's floor.

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_swiglu::kernels::{CubeSwigluRoutine, SwigluRoutineCandidate};
use cubek_test_utils::{HostData, HostDataType, ScopeChecker, Written};

use crate::swiglu::{ELEMENTS, F32, FusedRows};

/// The cube routine on the test device.
struct CubeSwiglu;

/// The routine at one of its settings, on one case, in one element.
#[derive(Clone)]
struct CubeSwigluCase {
    candidate: SwigluRoutineCandidate<CubeSwigluRoutine>,
    element: ElemType,
    rows: FusedRows,
    /// Elements of a run of a pair: the half for `[gate | up]` rows.
    run: usize,
}

impl core::fmt::Debug for CubeSwigluCase {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} {:?} run {} at {:?}",
            self.candidate.settings(),
            self.rows,
            self.run,
            self.element
        )
    }
}

impl ScopeChecker for CubeSwiglu {
    type Case = CubeSwigluCase;

    /// # Panics
    ///
    /// Where the routine refuses a case: it is the floor, which serves every one.
    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let out = case
            .candidate
            .launch(&case.rows.call_in_runs(client, case.element, case.run))
            .unwrap_or_else(|why| panic!("{case:?} refused: {why:?}"));
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        vec![case.rows.reference_in_runs(case.element, case.run)]
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        FusedRows::tolerance(case.element)
    }
}

/// Every setting serves every case: the routine is the family's floor.
#[test]
fn cube_routine_matches_the_reference() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let cases: Vec<_> = SwigluRoutineCandidate::list(CubeSwigluRoutine, &hw)
        .into_iter()
        .flat_map(|candidate| {
            ELEMENTS.into_iter().flat_map(move |element| {
                let candidate = candidate.clone();
                FusedRows::awkward().map(move |rows| CubeSwigluCase {
                    candidate: candidate.clone(),
                    element,
                    rows,
                    run: rows.dim,
                })
            })
        })
        .collect();
    CubeSwiglu.check(cases);
}

/// Rows laid out in pairs of runs of 32 gate as the same rows laid out `[gate | up]` do, the
/// reference reading each pair's runs: at every setting, in both elements, over 300 rows of a
/// prompt.
#[test]
fn a_swiglu_in_pair_runs_equals_one_in_halves() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let rows = FusedRows {
        rows: 300,
        dim: 1024,
    };
    let cases: Vec<_> = SwigluRoutineCandidate::list(CubeSwigluRoutine, &hw)
        .into_iter()
        .flat_map(|candidate| {
            ELEMENTS.map(|element| CubeSwigluCase {
                candidate: candidate.clone(),
                element,
                rows,
                run: 32,
            })
        })
        .collect();
    CubeSwiglu.check(cases);
}

/// No rows, and rows of no width: the floor launches nothing, and hands back an empty output of the
/// asked shape.
#[test]
fn empty_rows_launch_nothing() {
    let client = cubecl::test_device().client();
    let floor = SwigluRoutineCandidate::floor(&Hardware::from_client(&client));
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
