//! What the routines' pure tests prepare against: devices stated as constants and the problems
//! the benchmark catalog names.

use crate::components::ConvolutionOperation;
use crate::eval::benchmarks::{Conv2dElement, Conv2dProblem};
use crate::kernels::tiled::ConvBias;
use crate::launch::ConvolutionArgs;
use cubecl::features::MmaConfig;
use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};
use cubecl::ir::{ElemType, FloatKind, FragmentPositions, MmaLanes};
use cubek_std::{Hardware, devices};
use std::sync::Arc;

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);

fn shape(element: ElemType, (m, n, k): (u32, u32, u32)) -> MmaConfig {
    MmaConfig {
        a_type: element,
        b_type: element,
        cd_type: F32,
        m,
        n,
        k,
    }
}

/// An NVIDIA GPU offering cmma `16x16x16` and `8x32x16`, and manual mma `16x8x8`, all over `f16`.
pub fn nvidia() -> Hardware {
    let hw = devices::offering_cmma(
        devices::bare_h100(),
        [shape(F16, (16, 16, 16)), shape(F16, (8, 32, 16))],
    );
    devices::offering_mma(hw, [shape(F16, (16, 8, 8))])
}

/// An NVIDIA GPU of the generation that reads `f32` rounded to tf32: [`nvidia`], its cmma
/// `16x16x16` over `f16` and `16x16x8` over tf32.
pub fn nvidia_tf32() -> Hardware {
    let tf32 = ElemType::Float(FloatKind::TF32);
    let shapes = [shape(F16, (16, 16, 16)), shape(tf32, (16, 16, 8))];
    devices::offering_cmma(nvidia(), shapes)
}

/// A device offering tf32 sixteen rows at a time and `f32` eight.
pub fn cmma_tf32_and_f32() -> Hardware {
    let tf32 = ElemType::Float(FloatKind::TF32);
    let shapes = [shape(tf32, (16, 16, 8)), shape(F32, (8, 8, 8))];
    devices::offering_cmma(devices::bare_h100(), shapes)
}

/// A device whose only instruction reads `f32` exactly, sixteen rows at a time.
pub fn cmma_f32_only() -> Hardware {
    devices::offering_cmma(devices::bare_h100(), [shape(F32, (16, 16, 16))])
}

/// A device offering the cmma instruction alone.
pub fn cmma_only() -> Hardware {
    devices::offering_cmma(devices::bare_h100(), [shape(F16, (16, 16, 16))])
}

/// A device offering the manual mma `16x8x8` alone, which the tile picks where no fragment API
/// serves.
pub fn mma_only() -> Hardware {
    let hw = devices::offering_cmma(devices::bare_h100(), []);
    devices::offering_mma(hw, [shape(F16, (16, 8, 8))])
}

/// [`cmma_only`] on a target that states which unit holds which cell of a fragment, as RDNA4 does.
pub fn cell_stating_cmma() -> Hardware {
    let mut hw = cmma_only();
    let mut target = (*hw.target).clone();
    target.mma.lanes = MmaLanes::Amd(AmdMatrixCore::Wmma(AmdWmma::Rdna4));
    target.mma.fragment_positions = FragmentPositions::AsElementPositions;
    hw.target = Arc::new(target);
    hw
}

/// A device offering the cmma instruction of eight rows alone.
pub fn cmma_8x32_only() -> Hardware {
    devices::offering_cmma(devices::bare_h100(), [shape(F16, (8, 32, 16))])
}

/// A dense NHWC forward convolution with no padding or dilation, in `f16`: the 64 channel layer of
/// a 58 wide map the tests share. Tests change the fields they study and state the problem the
/// launch sees through `ConvProblem::from`, which derives each operand's alignment from its role.
pub fn dense() -> Conv2dProblem {
    Conv2dProblem {
        input_shape: [8, 64, 58, 58],
        weight_shape: [64, 64, 3, 3],
        args: ConvolutionArgs {
            stride: [1; 2],
            padding: [0; 2],
            dilation: [1; 2],
        },
        operation: ConvolutionOperation::Forward,
        element: Conv2dElement::F16,
        bias: ConvBias::Absent,
    }
}

/// The forward of three channels under an 11 wide filter at stride four, the AlexNet-like layer.
pub fn few_channels_deep_filter() -> Conv2dProblem {
    Conv2dProblem {
        input_shape: [8, 3, 227, 227],
        weight_shape: [64, 3, 11, 11],
        args: ConvolutionArgs {
            stride: [4; 2],
            ..dense().args
        },
        ..dense()
    }
}

/// The problems the pure tests prepare, each as `(name, problem)`: few channels under a deep
/// filter, 64 channels, and a map seven wide.
pub fn problems() -> [(&'static str, Conv2dProblem); 3] {
    [
        ("few_channels_deep_filter", few_channels_deep_filter()),
        ("channels_64", dense()),
        (
            "map_7_wide",
            Conv2dProblem {
                input_shape: [8, 64, 9, 9],
                ..dense()
            },
        ),
    ]
}

/// A CPU runtime of `thread_count` hardware threads over `core_count` physical cores.
pub fn cpu(thread_count: u32, core_count: u32) -> Hardware {
    let mut hw = devices::cpu_12();
    let topology = devices::topology(&mut hw);
    topology.vector_register_count = Some(16);
    topology.num_cpu_cores = Some(thread_count);
    topology.num_cpu_physical_cores = Some(core_count);
    topology.max_units_per_cube = thread_count;
    topology.max_cube_dim = (thread_count, thread_count, thread_count);
    hw
}
