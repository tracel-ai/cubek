//! Devices a dev machine cannot show you, as functions a routine's geometry is unit-tested
//! against, and the few changes a test makes to one.

use std::sync::Arc;

use cubecl::cmma::{LdMatrixForm, MatrixLayout};
use cubecl::features::{
    AtomicUsage, Features, MmaConfig, Plane, ScaledMmaConfig, Tma, TypeUsage, WgmmaConfig,
};
use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};
use cubecl::ir::{
    DeviceIdentity, DeviceProperties, ElemType, FloatKind, FragmentPositions, HardwareProperties,
    IntKind, MemoryDeviceProperties, MmaLanes, OpaqueType, TargetProperties, Type, UIntKind,
};
use cubecl::profile::TimingMethod;

use crate::Hardware;

/// The dev machine's AMD Radeon 8060S (Strix Halo, gfx1151): wave32 planes, 1024 units per
/// cube, 64 KiB shared memory.
pub fn strix_halo() -> Hardware {
    let mut device = device(HardwareProperties {
        num_streaming_multiprocessors: Some(40),
        min_tensor_cores_dim: Some(16),
        max_vector_size: 8,
        ..gpu(32, 64 * 1024)
    });
    device.features.plane = Plane::Ops | Plane::NonUniformControlFlow;
    device.features.device_memory_scope = true;
    u32_atomic_counters(&mut device);
    f32_atomic_add(&mut device);
    shared_f32_atomic_add(&mut device);
    hardware(device)
}

/// A WebGPU adapter with no subgroup support, reporting the plane width the wgpu runtime
/// fabricates for exactly that case: the device that turns `plane_size_max > 1` into silent
/// garbage.
pub fn wgpu_no_subgroups() -> Hardware {
    hardware(device(HardwareProperties {
        plane_size_min: 8,
        plane_size_max: 128,
        max_units_per_cube: 256,
        max_cube_dim: (256, 256, 64),
        max_cube_count: (65535, 65535, 65535),
        ..gpu(32, 16 * 1024)
    }))
}

/// An adapter that supports planes but reports a range: AMD RDNA, which runs wave32 or wave64
/// depending on the shader.
pub fn rdna_range() -> Hardware {
    let mut device = device(HardwareProperties {
        plane_size_max: 64,
        num_streaming_multiprocessors: Some(40),
        cube_mma_reserved_shared_memory: 16 * 1024,
        ..gpu(32, 64 * 1024)
    });
    device.features.plane = Plane::Ops.into();
    device.features.device_memory_scope = true;
    u32_atomic_counters(&mut device);
    hardware(device)
}

/// AMD RDNA3 (`gfx11`) under ROCm: [`rdna_range`] at planes of 32, with the 16-bit `16 × 16`
/// matrix cores sixteen and thirty-two deep, its target laying out RDNA3's lanes, which hold each
/// cell of `B` in both halves of a plane.
pub fn rdna3() -> Hardware {
    rocm_rdna(AmdWmma::Rdna3)
}

/// AMD RDNA4 (`gfx12`) under ROCm: [`rdna3`] with RDNA4's lanes, which hold each cell of `B` once
/// across a plane.
pub fn rdna4() -> Hardware {
    rocm_rdna(AmdWmma::Rdna4)
}

/// AMD CDNA (MI300-class) under ROCm: an exact wave64, which halves the planes a cube can hold
/// and doubles what each split of a shared reduction costs.
pub fn cdna_wave64() -> Hardware {
    let mut device = device(HardwareProperties {
        num_streaming_multiprocessors: Some(228),
        min_tensor_cores_dim: Some(16),
        ..gpu(64, 64 * 1024)
    });
    device.features.plane = Plane::Ops | Plane::NonUniformControlFlow;
    device.features.device_memory_scope = true;
    u32_atomic_counters(&mut device);
    f32_atomic_add(&mut device);
    shared_f32_atomic_add(&mut device);
    hardware(device)
}

/// Apple M2 Pro (Metal via MSL): wave32 planes with non-uniform control flow, 1024-unit
/// cubes, 32 KiB shared memory, Metal's 30-binding cap, no TMA.
pub fn m2_pro() -> Hardware {
    let mut device = device(HardwareProperties {
        num_streaming_multiprocessors: Some(19),
        max_bindings: 30,
        ..gpu(32, 32 * 1024)
    });
    device.features.plane = Plane::Ops | Plane::NonUniformControlFlow;
    device.features.device_memory_scope = true;
    u32_atomic_counters(&mut device);
    f32_atomic_add(&mut device);
    hardware(device)
}

/// Hopper (H100): TMA, async copies and barriers, big shared memory. It offers no instruction
/// of its own: a test that needs one states it.
pub fn h100() -> Hardware {
    let mut device = device(HardwareProperties {
        num_streaming_multiprocessors: Some(132),
        num_tensor_cores: Some(4),
        min_tensor_cores_dim: Some(16),
        max_cube_dim: (1024, 1024, 64),
        max_cube_count: (2147483647, 65535, 65535),
        max_bindings: 32,
        ..gpu(32, 228 * 1024)
    });
    device.features.plane = Plane::Ops | Plane::NonUniformControlFlow;
    device.features.device_memory_scope = true;
    device.features.tma = Tma::Base.into();
    device.features.copy_async = true;
    device.features.types.opaque.insert(OpaqueType::Barrier);
    u32_atomic_counters(&mut device);
    f32_atomic_add(&mut device);
    shared_f32_atomic_add(&mut device);
    on(device, cuda_target())
}

/// The RTX PRO 6000 (Blackwell, `sm_120`), as cubecl's CUDA runtime reports it: 188 SMs, 99 KiB
/// of shared memory a cube, TMA beside async copies and barriers, and a 128 MiB L2. Like
/// [`h100`] it offers no instruction of its own: a test that needs one states it.
pub fn rtx_pro_6000() -> Hardware {
    let mut device = device(HardwareProperties {
        num_streaming_multiprocessors: Some(188),
        num_tensor_cores: Some(4),
        min_tensor_cores_dim: Some(8),
        max_cube_dim: (1024, 1024, 64),
        max_cube_count: (2147483647, 65535, 65535),
        max_bindings: 1024,
        last_level_cache_size: Some(128 * 1024 * 1024),
        ..gpu(32, 99 * 1024)
    });
    device.features.plane = Plane::Ops | Plane::Sync | Plane::NonUniformControlFlow;
    device.features.device_memory_scope = true;
    device.features.tma = Tma::Base | Tma::SwizzleAtomicity;
    device.features.copy_async = true;
    device
        .features
        .matmul
        .ldmatrix_forms
        .extend([LdMatrixForm::M8N8B16, LdMatrixForm::M16N16B8]);
    device.features.types.opaque.insert(OpaqueType::Barrier);
    u32_atomic_counters(&mut device);
    f32_atomic_add(&mut device);
    shared_f32_atomic_add(&mut device);
    on(device, cuda_target())
}

/// A 12-core CPU runtime, as cubecl's `CpuRuntime` reports it: single-unit planes with no
/// plane ops, a cube of one unit per core on every axis, its L1d as shared memory, reads sized
/// to four 128-bit registers back to back, and unbounded vectors.
pub fn cpu_12() -> Hardware {
    let mut device = device(HardwareProperties {
        plane_size_min: 1,
        plane_size_max: 1,
        max_units_per_cube: 12,
        max_cube_dim: (12, 12, 12),
        num_cpu_cores: Some(12),
        num_cpu_physical_cores: None,
        last_level_cache_size: Some(32 * 1024 * 1024),
        max_vector_size: usize::MAX,
        ..gpu(1, 64 * 1024)
    });
    device.io_width_override = Some(512);
    u32_atomic_counters(&mut device);
    f32_atomic_add(&mut device);
    shared_f32_atomic_add(&mut device);
    hardware(device)
}

/// `hw` with no planes, no stores reaching other cubes within a launch, and no atomics: what a
/// Routine's test prepares on to check it declines for want of each.
pub fn lacking_every_feature(mut hw: Hardware) -> Hardware {
    let features = features(&mut hw);
    features.plane.clear();
    features.device_memory_scope = false;
    features.types.atomic.clear();
    hw
}

/// `hw` offering exactly `shapes` through the vendor's fragment API (`cmma`).
pub fn offering_cmma(mut hw: Hardware, shapes: impl IntoIterator<Item = MmaConfig>) -> Hardware {
    features(&mut hw).matmul.cmma = shapes.into_iter().collect();
    hw
}

/// `hw` offering exactly `shapes` through the matrix intrinsics (`mma`).
pub fn offering_mma(mut hw: Hardware, shapes: impl IntoIterator<Item = MmaConfig>) -> Hardware {
    features(&mut hw).matmul.mma = shapes.into_iter().collect();
    hw
}

/// `hw` offering exactly `shapes` as block-scaled instructions.
pub fn offering_scaled_mma(
    mut hw: Hardware,
    shapes: impl IntoIterator<Item = ScaledMmaConfig>,
) -> Hardware {
    features(&mut hw).matmul.scaled_mma = shapes.into_iter().collect();
    hw
}

/// `hw` offering Blackwell's block-scaled instruction over NVFP4: `16 × 8 × 64`, `e2m1`
/// pairs under an `e4m3` scale every sixteen values of `k`, summed in `f32`.
pub fn offering_nvfp4(hw: Hardware) -> Hardware {
    let fp4 = ElemType::Float(FloatKind::E2M1x2);
    offering_scaled_mma(
        hw,
        [ScaledMmaConfig {
            a_type: fp4,
            b_type: fp4,
            cd_type: ElemType::Float(FloatKind::F32),
            scales_type: ElemType::Float(FloatKind::E4M3),
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 4,
        }],
    )
}

/// `hw` offering every block-scaled instruction Blackwell's `sm_120` does (the CUDA runtime's set
/// under a 13.1 toolkit): the 8-bit kind over every 8-, 6- and 4-bit code pair under a `ue8m0`
/// scale every thirty-two of `k`; and the 4-bit kind over `e2m1` pairs, under `ue8m0` scales of
/// thirty-two (MXFP4) or sixteen, or `e4m3` scales of sixteen (NVFP4). Each `16 × 8`, summed in
/// `f32`.
pub fn offering_block_scaled(hw: Hardware) -> Hardware {
    let f32 = ElemType::Float(FloatKind::F32);
    let ue8m0 = ElemType::Float(FloatKind::UE8M0);
    let fp4 = ElemType::Float(FloatKind::E2M1x2);
    let codes = [
        FloatKind::E4M3,
        FloatKind::E5M2,
        FloatKind::E3M2,
        FloatKind::E2M3,
        FloatKind::E2M1,
    ];
    let eight_bit = codes.iter().flat_map(|&a| {
        codes.iter().map(move |&b| ScaledMmaConfig {
            a_type: ElemType::Float(a),
            b_type: ElemType::Float(b),
            cd_type: f32,
            scales_type: ue8m0,
            m: 16,
            n: 8,
            k: 32,
            scales_factor: 1,
        })
    });
    let four_bit = [
        (ue8m0, 2),
        (ElemType::Float(FloatKind::E4M3), 4),
        (ue8m0, 4),
    ]
    .map(|(scales_type, scales_factor)| ScaledMmaConfig {
        a_type: fp4,
        b_type: fp4,
        cd_type: f32,
        scales_type,
        m: 16,
        n: 8,
        k: 64,
        scales_factor,
    });
    offering_scaled_mma(hw, eight_bit.chain(four_bit))
}

/// `hw` offering exactly `forms` as plane group MMAs.
pub fn offering_wgmma(mut hw: Hardware, forms: impl IntoIterator<Item = WgmmaConfig>) -> Hardware {
    features(&mut hw).matmul.wgmma = forms.into_iter().collect();
    hw
}

/// `hw`'s topology, for a test to change one figure of.
pub fn topology(hw: &mut Hardware) -> &mut HardwareProperties {
    &mut Arc::make_mut(&mut hw.properties).hardware
}

/// `hw`'s features, for a test to change one capability of.
pub fn features(hw: &mut Hardware) -> &mut Features {
    &mut Arc::make_mut(&mut hw.properties).features
}

/// The figures every GPU fixture shares, at `plane_size` and `shared_memory` bytes.
fn gpu(plane_size: u32, shared_memory: usize) -> HardwareProperties {
    HardwareProperties {
        load_width: 128,
        vector_register_count: None,
        plane_size_min: plane_size,
        plane_size_max: plane_size,
        max_bindings: 8,
        max_shared_memory_size: shared_memory,
        max_cube_count: (u32::MAX, u32::MAX, u32::MAX),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 1024),
        num_streaming_multiprocessors: None,
        num_cpu_cores: None,
        num_cpu_physical_cores: None,
        last_level_cache_size: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        max_vector_size: 4,
        cube_mma_reserved_shared_memory: 0,
        max_unit_register_count: None,
    }
}

/// A device of `hardware` with standard scalar types and no feature, which each fixture then grants.
fn device(hardware: HardwareProperties) -> DeviceProperties {
    let mut device = DeviceProperties::new(
        Features::default(),
        MemoryDeviceProperties::new(u64::MAX, 4),
        hardware,
        TimingMethod::System,
        DeviceIdentity {
            name: "fixture".into(),
            fingerprint: "fixture".into(),
            physical: None,
        },
    );
    standard_scalar_types(&mut device);
    device
}

/// `device` as a test states it, compiling for [`accumulator_not_a_target`]: what a test asks of
/// a device it states no target for.
pub(crate) fn hardware(device: DeviceProperties) -> Hardware {
    on(device, accumulator_not_a_target())
}

/// An RDNA GPU as ROCm reports it, its target's lanes laid out as `core`'s: planes of 32 and the
/// 16-bit `16 × 16` matrix cores, sixteen and thirty-two deep.
fn rocm_rdna(core: AmdWmma) -> Hardware {
    let mut hw = rdna_range();
    let topology = topology(&mut hw);
    topology.plane_size_min = 32;
    topology.plane_size_max = 32;
    let f16 = ElemType::Float(FloatKind::F16);
    let shapes = || {
        [16, 32].map(|k| MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 16,
            k,
        })
    };
    let hw = offering_mma(offering_cmma(hw, shapes()), shapes());
    let mut mma = AmdMatrixCore::Wmma(core).mma_properties();
    mma.fragment_positions = FragmentPositions::AsElementPositions;
    Hardware::new(hw.properties.clone(), &TargetProperties { mma })
}

/// `device` compiling for `target`.
fn on(device: DeviceProperties, target: TargetProperties) -> Hardware {
    Hardware::new(Arc::new(device), &target)
}

/// The target cubecl's CUDA compiler lays matrix fragments for: an `mma` accumulator holds its
/// cells where the `A` of the next product holds them ([`Hardware::accumulator_as_a`]).
fn cuda_target() -> TargetProperties {
    let mut target = TargetProperties::default();
    target.mma.register_layout_a = target.mma.register_layout_acc;
    target.mma.register_copy_count_a = target.mma.register_copy_count_acc;
    target.mma.lanes = MmaLanes::MmaSync;
    target
}

/// A target whose `mma` lays `A` across the layout of its accumulator, as CDNA's does: an
/// accumulator is not the next product's `A`.
fn accumulator_not_a_target() -> TargetProperties {
    let mut target = TargetProperties::default();
    target.mma.register_layout_a = MatrixLayout::ColMajor;
    target
}

fn standard_scalar_types(device: &mut DeviceProperties) {
    let usage = TypeUsage::Arithmetic | TypeUsage::Buffer | TypeUsage::Conversion;
    for elem in [
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::BF16),
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::F64),
        ElemType::Int(IntKind::I8),
        ElemType::Int(IntKind::I16),
        ElemType::Int(IntKind::I32),
        ElemType::Int(IntKind::I64),
        ElemType::UInt(UIntKind::U8),
        ElemType::UInt(UIntKind::U16),
        ElemType::UInt(UIntKind::U32),
        ElemType::UInt(UIntKind::U64),
    ] {
        device.register_type_usage(elem, usage);
    }
}

fn u32_atomic_counters(device: &mut DeviceProperties) {
    device.register_atomic_type_usage(
        Type::atomic(ElemType::UInt(UIntKind::U32)),
        AtomicUsage::Add | AtomicUsage::LoadStore,
    );
}

fn f32_atomic_add(device: &mut DeviceProperties) {
    device.register_atomic_type_usage(
        Type::atomic(ElemType::Float(FloatKind::F32)),
        AtomicUsage::Add,
    );
}

fn shared_f32_atomic_add(device: &mut DeviceProperties) {
    device.register_shared_atomic_type_usage(
        Type::atomic(ElemType::Float(FloatKind::F32)),
        AtomicUsage::Add,
    );
}
