//! Devices a dev machine cannot show you, as functions a routine's geometry is unit-tested
//! against, and the few changes a test makes to one.
//!
//! A card is what its driver would report, and cubecl decides from it what the runtime would
//! offer. An unverified card is written from published figures: it says which kernels are allowed
//! on it, never how fast they run, and no runtime ever reads it.

use std::sync::Arc;

use cubecl::cmma::MatrixLayout;
use cubecl::features::{
    AtomicUsage, Features, MmaConfig, Plane, ScaledMmaConfig, TypeUsage, WgmmaConfig,
};
use cubecl::ir::nvidia::CudaToolkitVersion;
use cubecl::ir::{
    DeviceIdentity, DeviceProperties, ElemType, FloatKind, HardwareProperties, IntKind,
    MemoryDeviceProperties, TargetProperties, Type, UIntKind,
};
use cubecl::profile::TimingMethod;
use cubecl_ir::devices::{
    Codegen, card::CardReport, cuda::CudaDeviceReport, hip::HipDeviceReport,
    metal::MetalDeviceReport,
};

use crate::Hardware;

/// A card described here, by the figures its driver would report.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescribedCard {
    /// AMD Radeon 8060S (Strix Halo). Its multiprocessors are the 20 work group processors the
    /// driver counts for 40 compute units; its memory is whatever the host sets aside, 32 GiB here.
    ///
    /// Unverified. Source: <https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html>
    StrixHalo,
    /// AMD Radeon RX 7600 (RDNA3), as its driver reports it.
    Rx7600,
    /// AMD Radeon AI PRO R9700 (RDNA4), as its driver reports it.
    R9700,
    /// AMD Instinct MI300X (CDNA3) as the one device its default partition mode presents.
    ///
    /// Unverified. Source: <https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html>
    Mi300x,
    /// Apple M2 Pro, 19 cores and 16 GiB.
    ///
    /// Unverified. Source: <https://support.apple.com/en-us/111340>
    M2Pro,
    /// Apple M4 Max, 40 cores and 128 GiB.
    ///
    /// Unverified. Sources: <https://support.apple.com/en-us/122211>, and for the working set
    /// <https://ithelp.ithome.com.tw/articles/10403674>
    M4Max,
    /// NVIDIA H100 SXM (Hopper).
    ///
    /// Unverified. Source: <https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/>
    H100,
    /// NVIDIA H200 SXM (Hopper). NVIDIA does not publish its L2.
    ///
    /// Unverified. Source: <https://www.nvidia.com/en-us/data-center/h200/>
    H200,
    /// NVIDIA B200 (Blackwell). NVIDIA does not publish its L2.
    ///
    /// Unverified. Source: <https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html>
    B200,
    /// NVIDIA B300 (Blackwell Ultra), at the most multiprocessors it is sold with. NVIDIA does not
    /// publish its L2.
    ///
    /// Unverified. Source: <https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era>
    B300,
    /// NVIDIA GeForce RTX 3070 Laptop (Ampere), 128 cores to a multiprocessor.
    ///
    /// Unverified. Source: <https://www.nvidia.com/en-us/geforce/laptops/compare/30-series/>
    Rtx3070Laptop,
    /// NVIDIA RTX PRO 6000 (Blackwell).
    ///
    /// Unverified. Source: NVIDIA RTX Blackwell PRO GPU architecture paper, v1.0.
    RtxPro6000,
    /// NVIDIA GeForce GTX 1660 SUPER (TU116, Turing without tensor cores).
    ///
    /// Limits read on the card, 2026-12-26.
    Gtx1660Super,
    /// NVIDIA GeForce RTX 2060 (TU106), the 6 GB card of 30 multiprocessors.
    ///
    /// Limits read on the card, 2026-12-26.
    Rtx2060,
    /// AMD Radeon RX 5600 XT (RDNA1), its 36 compute units being 18 work group processors. The ones
    /// at hand run on Vulkan alone, so this ROCm description of it cannot be checked.
    ///
    /// Unverified. Source: <https://www.amd.com/en/support/graphics/amd-radeon-5600-series/amd-radeon-rx-5600-series/amd-radeon-rx-5600-xt>
    Rx5600Xt,
    /// Apple M1 with 8 GiB and 7 GPU cores; it is also sold with 8.
    ///
    /// Limits read on the card, 2026-12-26.
    M1,
}

impl DescribedCard {
    /// Every card, each once.
    pub const ALL: [Self; 16] = [
        Self::StrixHalo,
        Self::Rx7600,
        Self::R9700,
        Self::Mi300x,
        Self::M2Pro,
        Self::M4Max,
        Self::H100,
        Self::H200,
        Self::B200,
        Self::B300,
        Self::Rtx3070Laptop,
        Self::RtxPro6000,
        Self::Gtx1660Super,
        Self::Rtx2060,
        Self::Rx5600Xt,
        Self::M1,
    ];

    /// The card of that [`name`](Self::name).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|card| card.name() == name)
    }

    /// The name a caller states the card by, which never changes.
    pub fn name(self) -> &'static str {
        match self {
            Self::StrixHalo => "strix-halo",
            Self::Rx7600 => "rx-7600",
            Self::R9700 => "r9700",
            Self::Mi300x => "mi300x",
            Self::M2Pro => "m2-pro",
            Self::M4Max => "m4-max",
            Self::H100 => "h100",
            Self::H200 => "h200",
            Self::B200 => "b200",
            Self::B300 => "b300",
            Self::Rtx3070Laptop => "rtx-3070-laptop",
            Self::RtxPro6000 => "rtx-pro-6000",
            Self::Gtx1660Super => "gtx-1660-super",
            Self::Rtx2060 => "rtx-2060",
            Self::Rx5600Xt => "rx-5600-xt",
            Self::M1 => "m1",
        }
    }

    /// Whether the figures are those a driver reported, rather than published ones.
    pub fn is_verified(self) -> bool {
        matches!(
            self,
            Self::Rx7600 | Self::R9700 | Self::Gtx1660Super | Self::Rtx2060 | Self::M1
        )
    }

    /// What the card's driver would report.
    pub fn to_report(self) -> CardReport {
        match self {
            Self::StrixHalo => Self::hip(HipDeviceReport {
                arch_name: "gfx1151".into(),
                name: "AMD Radeon 8060S".into(),
                memory_bytes: 32 << 30,
                multiprocessor_count: Some(20),
                integrated: true,
                ..amd_limits()
            }),
            Self::Rx7600 => Self::hip(HipDeviceReport {
                arch_name: "gfx1102".into(),
                name: "AMD Radeon RX 7600".into(),
                memory_bytes: 8_573_157_376,
                multiprocessor_count: Some(16),
                ..amd_limits()
            }),
            Self::R9700 => Self::hip(HipDeviceReport {
                arch_name: "gfx1201".into(),
                name: "AMD Radeon AI PRO R9700".into(),
                memory_bytes: 34_208_743_424,
                max_cube_count: (2_147_483_647, 65536, 65536),
                multiprocessor_count: Some(32),
                ..amd_limits()
            }),
            Self::Mi300x => Self::hip(HipDeviceReport {
                arch_name: "gfx942".into(),
                name: "AMD Instinct MI300X".into(),
                memory_bytes: 192 << 30,
                plane_lane_count: 64,
                multiprocessor_count: Some(304),
                ..amd_limits()
            }),
            Self::M2Pro => Self::metal(MetalDeviceReport {
                name: "Apple M2 Pro".into(),
                core_count: Some(19),
                recommended_max_working_set_bytes: 12_713_000_000,
                ..apple_limits(16 << 30)
            }),
            Self::M4Max => Self::metal(MetalDeviceReport {
                name: "Apple M4 Max".into(),
                core_count: Some(40),
                recommended_max_working_set_bytes: 115_448_730_000,
                ..apple_limits(128 << 30)
            }),
            Self::H100 => Self::cuda(CudaDeviceReport {
                name: "NVIDIA H100".into(),
                compute_capability: 90,
                memory_bytes: 81_559 << 20,
                max_shared_memory_bytes: 227 << 10,
                multiprocessor_count: Some(132),
                last_level_cache_bytes: Some(50 << 20),
                ..nvidia_limits()
            }),
            Self::H200 => Self::cuda(CudaDeviceReport {
                name: "NVIDIA H200".into(),
                compute_capability: 90,
                memory_bytes: 143_771 << 20,
                max_shared_memory_bytes: 227 << 10,
                multiprocessor_count: Some(132),
                ..nvidia_limits()
            }),
            Self::B200 => Self::cuda(CudaDeviceReport {
                name: "NVIDIA B200".into(),
                compute_capability: 100,
                memory_bytes: 183_359 << 20,
                max_shared_memory_bytes: 227 << 10,
                multiprocessor_count: Some(148),
                ..nvidia_limits()
            }),
            Self::B300 => Self::cuda(CudaDeviceReport {
                name: "NVIDIA B300".into(),
                compute_capability: 103,
                memory_bytes: 275_040 << 20,
                max_shared_memory_bytes: 227 << 10,
                multiprocessor_count: Some(160),
                ..nvidia_limits()
            }),
            Self::Rtx3070Laptop => Self::cuda(CudaDeviceReport {
                name: "NVIDIA GeForce RTX 3070 Laptop GPU".into(),
                compute_capability: 86,
                memory_bytes: 8 << 30,
                max_shared_memory_bytes: 99 << 10,
                multiprocessor_count: Some(40),
                ..nvidia_limits()
            }),
            Self::RtxPro6000 => Self::cuda(CudaDeviceReport {
                name: "NVIDIA RTX PRO 6000 Blackwell".into(),
                compute_capability: 120,
                memory_bytes: 96 << 30,
                max_shared_memory_bytes: 99 << 10,
                multiprocessor_count: Some(188),
                last_level_cache_bytes: Some(128 << 20),
                ..nvidia_limits()
            }),
            // The name is what tells a Turing card without tensor cores from one with them.
            Self::Gtx1660Super => Self::cuda(CudaDeviceReport {
                name: "NVIDIA GeForce GTX 1660 SUPER".into(),
                compute_capability: 75,
                memory_bytes: 6_033_047_552,
                max_shared_memory_bytes: 64 << 10,
                multiprocessor_count: Some(22),
                last_level_cache_bytes: Some(1536 << 10),
                ..nvidia_limits()
            }),
            Self::Rtx2060 => Self::cuda(CudaDeviceReport {
                name: "NVIDIA GeForce RTX 2060".into(),
                compute_capability: 75,
                memory_bytes: 6_031_605_760,
                max_shared_memory_bytes: 64 << 10,
                multiprocessor_count: Some(30),
                last_level_cache_bytes: Some(3 << 20),
                ..nvidia_limits()
            }),
            Self::Rx5600Xt => Self::hip(HipDeviceReport {
                arch_name: "gfx1010".into(),
                name: "AMD Radeon RX 5600 XT".into(),
                memory_bytes: 6 << 30,
                multiprocessor_count: Some(18),
                ..amd_limits()
            }),
            Self::M1 => Self::metal(MetalDeviceReport {
                name: "Apple M1".into(),
                recommended_max_working_set_bytes: 5_726_633_984,
                core_count: Some(7),
                ..apple_limits(8 << 30)
            }),
        }
    }

    /// The device cubecl opens on [`to_report`](Self::to_report).
    pub fn to_hardware(self) -> Hardware {
        let report = self.to_report();
        let device = report
            .to_device_properties()
            .expect("cubecl should know the architecture of a described card");
        on(device, report.to_target_properties())
    }
}

impl DescribedCard {
    /// What a build compiles HIP and CUDA kernels with unless it turns their C++ backends on.
    const CODEGEN: Codegen = Codegen::Llvm;

    fn hip(report: HipDeviceReport) -> CardReport {
        CardReport::Hip {
            report,
            codegen: Self::CODEGEN,
        }
    }

    /// Under the oldest toolkit that offers every instruction described here.
    fn cuda(report: CudaDeviceReport) -> CardReport {
        CardReport::Cuda {
            report,
            codegen: Self::CODEGEN,
            toolkit: CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1,
        }
    }

    fn metal(report: MetalDeviceReport) -> CardReport {
        CardReport::Metal { report }
    }
}

/// The device of [`DescribedCard::StrixHalo`].
pub fn strix_halo() -> Hardware {
    DescribedCard::StrixHalo.to_hardware()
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

/// The device of [`DescribedCard::Rx7600`].
pub fn rdna3() -> Hardware {
    DescribedCard::Rx7600.to_hardware()
}

/// The device of [`DescribedCard::R9700`].
pub fn rdna4() -> Hardware {
    DescribedCard::R9700.to_hardware()
}

/// The device of [`DescribedCard::Mi300x`].
pub fn cdna_wave64() -> Hardware {
    DescribedCard::Mi300x.to_hardware()
}

/// The device of [`DescribedCard::M2Pro`].
pub fn m2_pro() -> Hardware {
    DescribedCard::M2Pro.to_hardware()
}

/// The device of [`DescribedCard::M4Max`].
pub fn m4_max() -> Hardware {
    DescribedCard::M4Max.to_hardware()
}

/// The device of [`DescribedCard::H100`].
pub fn h100() -> Hardware {
    DescribedCard::H100.to_hardware()
}

/// The device of [`DescribedCard::H200`].
pub fn h200() -> Hardware {
    DescribedCard::H200.to_hardware()
}

/// The device of [`DescribedCard::B200`].
pub fn b200() -> Hardware {
    DescribedCard::B200.to_hardware()
}

/// The device of [`DescribedCard::B300`].
pub fn b300() -> Hardware {
    DescribedCard::B300.to_hardware()
}

/// The device of [`DescribedCard::Rtx3070Laptop`].
pub fn rtx_3070_laptop() -> Hardware {
    DescribedCard::Rtx3070Laptop.to_hardware()
}

/// The device of [`DescribedCard::RtxPro6000`].
pub fn rtx_pro_6000() -> Hardware {
    DescribedCard::RtxPro6000.to_hardware()
}

/// The device of [`DescribedCard::Gtx1660Super`].
pub fn gtx_1660_super() -> Hardware {
    DescribedCard::Gtx1660Super.to_hardware()
}

/// The device of [`DescribedCard::Rtx2060`].
pub fn rtx_2060() -> Hardware {
    DescribedCard::Rtx2060.to_hardware()
}

/// The device of [`DescribedCard::Rx5600Xt`].
pub fn rdna1() -> Hardware {
    DescribedCard::Rx5600Xt.to_hardware()
}

/// The device of [`DescribedCard::M1`].
pub fn m1() -> Hardware {
    DescribedCard::M1.to_hardware()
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

/// `hw` with no matrix instruction, for a test to offer the only ones it asks of.
pub fn without_matrix_instructions(mut hw: Hardware) -> Hardware {
    let matmul = &mut features(&mut hw).matmul;
    matmul.cmma.clear();
    matmul.cube_mma.clear();
    matmul.mma.clear();
    matmul.scaled_mma.clear();
    matmul.quantized_mma.clear();
    matmul.wgmma.clear();
    hw
}

/// [`without_matrix_instructions`], compiling for a target that hides which unit holds a cmma
/// fragment's cell, so its sum bounces, and whose accumulator is not the next product's `A`.
pub fn without_matrix_unit(hw: Hardware) -> Hardware {
    let hw = without_matrix_instructions(hw);
    on((*hw.properties).clone(), accumulator_not_a_target())
}

/// [`h100`] [`without_matrix_instructions`].
pub fn bare_h100() -> Hardware {
    without_matrix_instructions(h100())
}

/// [`strix_halo`] [`without_matrix_unit`]: unlike [`bare_h100`], it compiles for a target its card
/// does not have, so its sums bounce where a real one's do not.
pub fn bare_strix_halo() -> Hardware {
    without_matrix_unit(strix_halo())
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

/// The limits every CUDA device shares, for a card to fill in the rest.
///
/// Source: <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html>
fn nvidia_limits() -> CudaDeviceReport {
    CudaDeviceReport {
        name: String::new(),
        compute_capability: 0,
        memory_bytes: 0,
        plane_lane_count: 32,
        max_shared_memory_bytes: 0,
        max_cube_unit_count: 1024,
        max_cube_dim: (1024, 1024, 64),
        max_cube_count: (2_147_483_647, 65535, 65535),
        multiprocessor_count: None,
        last_level_cache_bytes: None,
        host_memory_import: true,
        physical: None,
    }
}

/// The limits the driver reports for an RX 7600, for a card to override. The R9700's driver reports
/// the same ones but those its card states; Strix Halo, the MI300X and the RX 5600 XT are taken to
/// share them.
fn amd_limits() -> HipDeviceReport {
    HipDeviceReport {
        arch_name: String::new(),
        name: String::new(),
        memory_bytes: 0,
        plane_lane_count: 32,
        multiprocessor_count: None,
        max_shared_memory_bytes: 64 << 10,
        max_cube_count: (2_147_483_647, 65535, 65535),
        max_cube_unit_count: 1024,
        max_cube_dim: (1024, 1024, 1024),
        alignment_bytes: 256,
        integrated: false,
        host_memory_import: true,
        physical: None,
    }
}

/// The limits of an M1 to M4 with `memory_bytes` of unified memory. Metal lets a buffer hold half
/// of it and recommends staying under two thirds, as an M1 reports.
///
/// Source: <https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf>
fn apple_limits(memory_bytes: u64) -> MetalDeviceReport {
    MetalDeviceReport {
        name: String::new(),
        supports_apple7: true,
        supports_apple10: false,
        supports_metal4: true,
        unified_memory: true,
        max_buffer_bytes: memory_bytes / 2,
        recommended_max_working_set_bytes: memory_bytes / 3 * 2,
        max_shared_memory_bytes: 32 << 10,
        max_cube_dim: (1024, 1024, 1024),
        core_count: None,
        physical: None,
    }
}

/// `device` compiling for `target`.
fn on(device: DeviceProperties, target: TargetProperties) -> Hardware {
    Hardware::new(Arc::new(device), &target)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_card_name_parses_back_to_its_card() {
        for card in DescribedCard::ALL {
            assert_eq!(DescribedCard::from_name(card.name()), Some(card));
        }
    }

    #[test]
    fn every_cuda_card_states_its_multiprocessor_count() {
        for card in DescribedCard::ALL {
            if let CardReport::Cuda { report, .. } = card.to_report() {
                assert!(report.multiprocessor_count.is_some(), "{}", card.name());
            }
        }
    }
}
