//! The cube staged integer microkernel alone: a cube's units fill its stages with the codes of two
//! inputs of 8-bit integers and multiply them out of their registers.

use crate::launch::Lines;
use crate::launch::matmul::{CodesArg, CubeStagedIntegerLaunch};
use core::num::NonZeroUsize;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
use cubecl::zspace::shape;
use cubek_microkernel::matmul::cube::{
    CubeStagedIntegerMatmulMicrokernel, CubeStagedIntegerMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{Microkernel, StageLayout};
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

use crate::matmul::F32;

/// One input on the host: rows of 8-bit integers under a scale a block of them.
struct HostCodes {
    codes: Vec<i8>,
    scales: Vec<f32>,
    row_value_count: usize,
}

impl HostCodes {
    /// Powers of two, so every product and sum here is exact in `f32`.
    const SCALES: [f32; 3] = [0.5, 1.0, 0.25];

    /// `row_count` rows of `row_value_count` values reaching both ends of the format, no two rows
    /// and no two blocks alike.
    fn new(row_count: usize, row_value_count: usize, stride: usize) -> Self {
        let value = |at: usize| ((at * stride + at / 7) % 255) as i32 - 127;
        let block_count = row_count * row_value_count / CubeStagedIntegerLaunch::BLOCK_VALUES;
        Self {
            codes: (0..row_count * row_value_count)
                .map(|at| value(at) as i8)
                .collect(),
            scales: (0..block_count)
                .map(|block| Self::SCALES[(block + block / 3) % Self::SCALES.len()])
                .collect(),
            row_value_count,
        }
    }

    /// The value `at` of row `row`, its scale applied.
    fn value(&self, row: usize, at: usize) -> f32 {
        let at = row * self.row_value_count + at;
        self.codes[at] as f32 * self.scales[at / CubeStagedIntegerLaunch::BLOCK_VALUES]
    }

    /// The words and the scales on `client`'s device, a row a run of `K`.
    fn upload(&self, client: &Client) -> CodesArg {
        let word_count = self.row_value_count / size_of::<u32>();
        let block_count = self.row_value_count / CubeStagedIntegerLaunch::BLOCK_VALUES;
        let row_count = self.codes.len() / self.row_value_count;
        let bytes: Vec<u8> = self.codes.iter().map(|&code| code as u8).collect();
        let scales: Vec<half::f16> = (self.scales.iter())
            .map(|&scale| half::f16::from_f32(scale))
            .collect();
        let arg = |bytes: &[u8], shape: [usize; 3], element| {
            TensorHandle::new_contiguous(shape.to_vec(), client.create_from_slice(bytes), element)
                .binding()
                .into_tensor_arg()
        };
        CodesArg {
            words: arg(
                &bytes,
                [row_count, block_count, word_count / block_count],
                u32::elem_type_native(),
            ),
            scales: TensorHandle::new_contiguous(
                vec![row_count, block_count],
                client.create_from_slice(half::f16::as_bytes(&scales)),
                half::f16::elem_type_native(),
            )
            .binding()
            .into_tensor_arg(),
        }
    }
}

/// A product at `settings`, `steps` stages deep, its inputs bound as `lines` says.
#[derive(Debug)]
struct IntegerCase {
    settings: CubeStagedIntegerMatmulMicrokernelSettings,
    lines: Lines,
    steps: usize,
}

struct IntegerMatmul {
    hw: Hardware,
}

impl IntegerMatmul {
    fn on_the_test_device() -> Self {
        Self {
            hw: Hardware::from_client(&cubecl::test_device().client()),
        }
    }

    fn launch_of(&self, case: &IntegerCase) -> Result<CubeStagedIntegerLaunch, Decline> {
        CubeStagedIntegerLaunch::new(&self.hw, &case.settings, case.lines, case.steps)
    }

    /// The rows of the lhs and the columns of the rhs of a product of `shape`.
    fn inputs([m, n, k]: [usize; 3]) -> [HostCodes; 2] {
        [HostCodes::new(m, k, 31), HostCodes::new(n, k, 57)]
    }
}

impl ScopeChecker for IntegerMatmul {
    type Case = IntegerCase;

    fn launch(&self, client: &Client, case: &IntegerCase) -> Result<Vec<Written>, Decline> {
        let launch = self.launch_of(case)?;
        let [m, n, _] = launch.shape();
        let [lhs, rhs] = Self::inputs(launch.shape()).map(|input| input.upload(client));
        let out = TestInput::builder(client.clone(), shape![m, n])
            .dtype(F32)
            .custom(vec![-1e4; m * n])
            .generate_without_host_data();
        launch.launch(client, lhs, rhs, out.clone().binding().into_tensor_arg())?;
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &IntegerCase) -> Vec<HostData> {
        let shape = self
            .launch_of(case)
            .unwrap_or_else(|why| panic!("{case:?} launched: {why:?}"))
            .shape();
        let [lhs, rhs] = Self::inputs(shape);
        let [m, n, k] = shape;
        let out = (0..m * n)
            .map(|cell| {
                (0..k)
                    .map(|at| lhs.value(cell / n, at) * rhs.value(cell % n, at))
                    .sum()
            })
            .collect();
        vec![HostData::row_major(HostDataVec::F32(out), shape![m, n])]
    }

    /// Every product and every sum is exact in `f32`.
    fn tolerance(&self, _: &IntegerCase) -> f32 {
        1e-6
    }
}

/// Every setting, over one and three stages of `K`, its words read one at a time and as wide as a
/// routine binds them, on codes reaching both ends of the format under scales that differ from one
/// block to the next.
#[test]
fn cube_staged_integer_matmul_matches_the_cpu() {
    let matmul = IntegerMatmul::on_the_test_device();
    let cases: Vec<_> = CubeStagedIntegerMatmulMicrokernel::settings(&matmul.hw)
        .into_iter()
        .flat_map(|settings| {
            Lines::EVERY.into_iter().flat_map(move |lines| {
                [1, 3].map(|steps| IntegerCase {
                    settings,
                    lines,
                    steps,
                })
            })
        })
        .collect();
    matmul.check(cases);
}

/// The default box under every stage layout, from one to three stages in flight and from one to two
/// blocks of `K` a stage.
#[test]
fn every_stage_layout_pipelining_and_depth_matches_the_cpu() {
    let cases = [
        (StageLayout::Strided, Pipelining::SINGLE, 1),
        (StageLayout::PaddedRows, Pipelining::DOUBLE, 2),
        (StageLayout::Blocks, Pipelining::TRIPLE, 1),
        (StageLayout::Blocks, Pipelining::DOUBLE, 2),
        (StageLayout::PaddedBlocks, Pipelining::DOUBLE, 1),
        (StageLayout::SwizzledBlocks, Pipelining::SINGLE, 2),
    ]
    .map(
        |(stage_layout, pipelining, stage_block_count)| IntegerCase {
            settings: CubeStagedIntegerMatmulMicrokernelSettings {
                stage_layout,
                pipelining,
                stage_block_count: NonZeroUsize::new(stage_block_count).unwrap(),
                ..CubeStagedIntegerMatmulMicrokernelSettings::DEFAULT
            },
            lines: Lines::Widest,
            steps: 4,
        },
    );
    IntegerMatmul::on_the_test_device().check(cases);
}
