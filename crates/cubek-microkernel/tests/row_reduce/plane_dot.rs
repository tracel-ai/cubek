//! Component test for [`PlaneRowDotMicrokernel`]: each row of one plane computes the dot product
//! `out = Σ_d lhs · rhs` with zero plane shuffles.

use crate::launch::row_dot::PlaneRowDotLaunch;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_microkernel::row_reduce::plane::dot::{
    PlaneRowDotMicrokernel, PlaneRowDotMicrokernelSettings, RowDotWorkItem,
};
use cubek_microkernel::row_reduce::{D, R};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);

struct PlaneRowDot {
    hw: Hardware,
}

#[derive(Debug, Clone, Copy)]
struct PlaneRowDotCase {
    element: ElemType,
    reduce_extent_count: usize,
    settings: PlaneRowDotMicrokernelSettings,
}

impl PlaneRowDot {
    fn launch_at(&self, case: &PlaneRowDotCase) -> Result<PlaneRowDotLaunch, Decline> {
        let item = RowDotWorkItem {
            row_dim: R,
            reduce_dim: D,
            unit_dim: None,
            reduce_extent_count: case.reduce_extent_count,
        };
        PlaneRowDotLaunch::new(&self.hw, item, case.element, F32, &case.settings)
    }

    fn operands(rows: usize, reduce_extent_count: usize) -> [Vec<f32>; 2] {
        let values = |modulo: usize, offset: f32| -> Vec<f32> {
            (0..rows * reduce_extent_count)
                .map(|i| ((i * 37) % modulo) as f32 / 8.0 - offset)
                .collect()
        };
        [values(23, 1.375), values(19, 1.125)]
    }
}

impl ScopeChecker for PlaneRowDot {
    type Case = PlaneRowDotCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let launch = self.launch_at(case)?;
        let (rows, reduce_extent_count) = (launch.rows(), case.reduce_extent_count);
        let [lhs, rhs] = Self::operands(rows, reduce_extent_count);
        let tensor = |values: Vec<f32>, shape, element| {
            TestInput::builder(client.clone(), shape)
                .dtype(element)
                .custom(values)
                .generate_without_host_data()
        };
        let lhs = tensor(lhs, shape![1, rows, reduce_extent_count], case.element);
        let rhs = tensor(rhs, shape![1, rows, reduce_extent_count], case.element);
        let out = tensor(vec![-7.0; rows], shape![1, rows], F32);
        launch.launch(
            client,
            lhs.binding().into_tensor_arg(),
            rhs.binding().into_tensor_arg(),
            out.clone().binding().into_tensor_arg(),
        )?;
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let launch = self
            .launch_at(case)
            .unwrap_or_else(|why| panic!("{case:?} launched: {why:?}"));
        let (rows, reduce_extent_count) = (launch.rows(), case.reduce_extent_count);
        let [lhs, rhs] = Self::operands(rows, reduce_extent_count);
        let out = (0..rows)
            .map(|r| {
                (0..reduce_extent_count)
                    .map(|d| lhs[r * reduce_extent_count + d] * rhs[r * reduce_extent_count + d])
                    .sum()
            })
            .collect();
        vec![HostData::row_major(HostDataVec::F32(out), shape![1, rows])]
    }

    fn tolerance(&self, _case: &Self::Case) -> f32 {
        1e-5
    }
}

#[test]
fn a_plane_sums_every_row_dot_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let cases: Vec<_> = PlaneRowDotMicrokernel::settings(&hw)
        .into_iter()
        .flat_map(|settings| {
            [F16, F32].into_iter().flat_map(move |element| {
                [1, 37, 96].map(|reduce_extent_count| PlaneRowDotCase {
                    element,
                    reduce_extent_count,
                    settings,
                })
            })
        })
        .collect();
    PlaneRowDot { hw }.check(cases);
}
