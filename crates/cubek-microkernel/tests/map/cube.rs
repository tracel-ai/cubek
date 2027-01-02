//! Component tests for [`CubeMapMicrokernel`].

use crate::launch::{Lines, RowBatch};
use crate::map::{F16, F32, MapCase, MapChecker, MapProgramKind};
use cubek_microkernel::map::cube::CubeMapMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

#[test]
fn a_cube_map_evaluates_restricted_swiglu_and_binary_scaled_programs() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let [one, widest] = Lines::EVERY.map(|lines| (lines, lines));
    let widths = [one, widest, (Lines::Widest, Lines::One)];
    let cases: Vec<_> = [
        MapProgramKind::RestrictedSwiglu,
        MapProgramKind::BinaryScaledReluMul,
    ]
    .into_iter()
    .flat_map(|kind| {
        CubeMapMicrokernel::settings(&hw)
            .into_iter()
            .flat_map(move |settings| {
                [F16, F32].into_iter().flat_map(move |element| {
                    widths.into_iter().flat_map(move |(planned, bound)| {
                        RowBatch::SHAPES.map(move |batch| MapCase {
                            kind,
                            element,
                            out_element: element,
                            batch,
                            settings,
                            planned,
                            bound,
                        })
                    })
                })
            })
    })
    .collect();
    MapChecker { hw }.check(cases);
}

#[test]
fn a_cube_map_evaluates_multi_scalar_const_f32_and_mixed_f16_to_f32() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = CubeMapMicrokernel::settings(&hw);
    let shapes = [
        RowBatch { rows: 5, dim: 111 },
        RowBatch { rows: 3, dim: 320 },
    ];
    let cases: Vec<_> = settings
        .into_iter()
        .flat_map(|settings| {
            [(F32, F32), (F16, F32)]
                .into_iter()
                .flat_map(move |(element, out_element)| {
                    shapes.into_iter().map(move |batch| MapCase {
                        kind: MapProgramKind::MultiScalarConstTanh,
                        element,
                        out_element,
                        batch,
                        settings,
                        planned: Lines::Widest,
                        bound: Lines::Widest,
                    })
                })
        })
        .collect();
    MapChecker { hw }.check(cases);
}
