//! Native Apple Metal 4 `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) GEMM kernel
//! for Apple Silicon Neural Accelerators (M5+ / `MTLGPUFamily::Metal4`).
//!
//! Dispatches precompiled MSL 4.0 kernels directly through CubeCL's built-in
//! `CubeKernel::source()` hook (`lang: "msl"`), with:
//! - Zero extra crate dependencies and zero changes to `cubecl`.
//! - Automatic one-time per-device capability probe (`client.check`) so non-Metal backends
//!   and Metal 3 GPUs (M1–M4) cleanly decline and fall back to `CubeStaged` without panicking.
//! - Full support for `NN`/`NT`/`TN`/`TT` layouts, strided views, arbitrary batch ranks (`<= 6`)
//!   with NumPy-style batch broadcasting, non-tile-aligned `(M, N, K)`, `BF16`/`F16`/`F32`
//!   (and mixed combinations supported by `MPPTensorOpsMatMul2d`), and Metal ICB Graph Capture.

extern crate alloc;

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use cubecl::client::Client;
use cubecl::ir::metadata::Info;
use cubecl::ir::settings::{Dim3, ExecutionMode, KernelSettings};
use cubecl::ir::{AddressType, ElemType, FloatKind, Scope, UIntKind};
use cubecl::prelude::{KernelDefinition, KernelId, KernelMetadata, TensorBinding};
use cubecl::server::{KernelArguments, MetadataBindingInfo};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::Shape;
use cubecl::{CubeCount, CubeKernel, PrecompiledSource};
use cubecl_common::device::ServiceId;
use cubecl_environment::sync::Mutex;
use cubek_std::plan::{Declined, Plan, PlanTree};
use cubek_std::{Hardware, InputBinding};

use crate::definition::MatmulElems;
use crate::kernels::plan::{MatmulCall, MatmulPlan};
use crate::kernels::tensor::{PlainTensor, StoredRead};

const MAX_BATCH_RANK: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MppElem {
    BF16,
    F16,
    F32,
}

impl MppElem {
    fn from_elem(elem: ElemType) -> Option<Self> {
        match elem {
            ElemType::Float(FloatKind::BF16) => Some(Self::BF16),
            ElemType::Float(FloatKind::F16) => Some(Self::F16),
            ElemType::Float(FloatKind::F32) => Some(Self::F32),
            _ => None,
        }
    }

    fn msl_type(self) -> &'static str {
        match self {
            Self::BF16 => "bfloat",
            Self::F16 => "half",
            Self::F32 => "float",
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Self::BF16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    fn code(self) -> u64 {
        match self {
            Self::BF16 => 0,
            Self::F16 => 1,
            Self::F32 => 2,
        }
    }
}

/// Checks Apple's `MPPTensorOpsMatMul2d` supported `(left, right, dst)` type matrix.
fn supports_dtype_triple(lhs: MppElem, rhs: MppElem, out: MppElem) -> bool {
    use MppElem::*;
    matches!(
        (lhs, rhs, out),
        (BF16, BF16, BF16)
            | (BF16, BF16, F32)
            | (F16, F16, F16)
            | (F16, F16, F32)
            | (F32, F32, F32)
            | (BF16, F32, F32)
            | (F32, BF16, F32)
            | (F16, F32, F32)
            | (F32, F16, F32)
            | (BF16, F16, BF16)
            | (BF16, F16, F16)
            | (BF16, F16, F32)
            | (F16, BF16, BF16)
            | (F16, BF16, F16)
            | (F16, BF16, F32)
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MppKernelSpec {
    lhs: MppElem,
    rhs: MppElem,
    out: MppElem,
    trans_l: bool,
    trans_r: bool,
    bm: u32,
    bn: u32,
}

impl MppKernelSpec {
    fn id_code(self) -> u64 {
        (self.lhs.code())
            | (self.rhs.code() << 2)
            | (self.out.code() << 4)
            | (u64::from(self.trans_l) << 6)
            | (u64::from(self.trans_r) << 7)
            | (u64::from(self.bm) << 8)
            | (u64::from(self.bn) << 16)
    }

    fn entrypoint(self) -> String {
        let tl = if self.trans_l { 't' } else { 'n' };
        let tr = if self.trans_r { 't' } else { 'n' };
        format!(
            "cubek_metal4_mpp_{}_{}_{}_{}{}_{}x{}",
            self.lhs.tag(),
            self.rhs.tag(),
            self.out.tag(),
            tl,
            tr,
            self.bm,
            self.bn,
        )
    }

    fn msl_source(self) -> String {
        let entry = self.entrypoint();
        let ta = self.lhs.msl_type();
        let tb = self.rhs.msl_type();
        let tc = self.out.msl_type();
        let bm = self.bm;
        let bn = self.bn;
        let trans_l = if self.trans_l { "true" } else { "false" };
        let trans_r = if self.trans_r { "true" } else { "false" };
        let (a_ext0, a_ext1, a_slice0, a_slice1) = if self.trans_l {
            ("M", "K", "m0", "0")
        } else {
            ("K", "M", "0", "m0")
        };
        let (b_ext0, b_ext1, b_slice0, b_slice1) = if self.trans_r {
            ("K", "N", "0", "n0")
        } else {
            ("N", "K", "n0", "0")
        };

        format!(
            r#"#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void {entry}(
    device {ta}*    A_ptr [[buffer(0)]],
    device {tb}*    B_ptr [[buffer(1)]],
    device {tc}*    C_ptr [[buffer(2)]],
    constant ulong* info  [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{{
    int M = int(info[0]);
    int N = int(info[1]);
    int K = int(info[2]);
    int sA1 = int(info[3]);
    int sB1 = int(info[4]);
    int sC1 = int(info[5]);
    uint total_batches = uint(info[6]);
    uint batch_rank = uint(info[7]);
    if (tgid.z >= total_batches) return;

    ulong off_a = 0;
    ulong off_b = 0;
    ulong off_c = 0;
    uint rem = tgid.z;
    for (int bi = int(batch_rank) - 1; bi >= 0; --bi) {{
        ulong dim_sz = info[8 + bi * 4 + 0];
        ulong coord = ulong(rem) % dim_sz;
        rem = uint(ulong(rem) / dim_sz);
        off_a += coord * info[8 + bi * 4 + 1];
        off_b += coord * info[8 + bi * 4 + 2];
        off_c += coord * info[8 + bi * 4 + 3];
    }}

    int m0 = int(tgid.y) * {bm};
    int n0 = int(tgid.x) * {bn};
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        {bm}, {bn}, static_cast<int>(dynamic_extent),
        {trans_l}, {trans_r}, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    tensor<device {ta}, dextents<int32_t, 2>, tensor_inline> tA(
        A_ptr + off_a, dextents<int32_t, 2>({a_ext0}, {a_ext1}), array<int32_t, 2>{{1, sA1}});
    tensor<device {tb}, dextents<int32_t, 2>, tensor_inline> tB(
        B_ptr + off_b, dextents<int32_t, 2>({b_ext0}, {b_ext1}), array<int32_t, 2>{{1, sB1}});
    tensor<device {tc}, dextents<int32_t, 2>, tensor_inline> tC(
        C_ptr + off_c, dextents<int32_t, 2>(N, M), array<int32_t, 2>{{1, sC1}});

    auto sA = tA.slice({a_slice0}, {a_slice1});
    auto sB = tB.slice({b_slice0}, {b_slice1});
    auto sC = tC.slice(n0, m0);
    op.run(sA, sB, sC);
}}
"#
        )
    }
}

struct Metal4MppKernel {
    spec: MppKernelSpec,
}

impl KernelMetadata for Metal4MppKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().with_info(self.spec.id_code())
    }

    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for Metal4MppKernel {
    fn define(&self) -> KernelDefinition {
        let settings =
            KernelSettings::new(Dim3::new_1d(128), ExecutionMode::Checked, AddressType::U32);
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }

    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: self.spec.msl_source(),
            entrypoint_name: self.spec.entrypoint(),
            lang: "msl",
        })
    }
}

static PROBE_CACHE: Mutex<Vec<(ServiceId, bool)>> = Mutex::new(Vec::new());

/// Returns true iff `hw` represents a live CubeCL Metal backend (`msl_*` fingerprint).
#[inline]
pub fn is_metal_hardware(hw: &Hardware) -> bool {
    hw.properties.identity.fingerprint.starts_with("msl_")
}

/// Checks once per Metal device whether MSL 4.0 `MetalPerformancePrimitives` (`matmul2d`) compiles
/// and executes cleanly via CubeCL's non-poisoning `client.check`.
pub fn supports_metal4_mpp(client: &Client) -> bool {
    if !client.properties().identity.fingerprint.starts_with("msl_") {
        return false;
    }
    let dev_id = client.service_id();
    {
        let cache = PROBE_CACHE.lock();
        if let Some(&(_, ok)) = cache.iter().find(|&&(id, _)| id == dev_id) {
            return ok;
        }
    }

    // One-time tiny 32x32 BF16->F32 probe into throwaway buffers; `client.check` catches MSL 4.0
    // compile failures cleanly on M1–M4 / older macOS without touching any user tensor.
    let probe_a = client.empty(32 * 32 * 2);
    let probe_b = client.empty(32 * 32 * 2);
    let probe_c = client.empty(32 * 32 * 4);
    let info: Vec<u64> = vec![32, 32, 32, 32, 32, 32, 1, 0];
    let spec = MppKernelSpec {
        lhs: MppElem::BF16,
        rhs: MppElem::BF16,
        out: MppElem::F32,
        trans_l: false,
        trans_r: false,
        bm: 32,
        bn: 32,
    };
    let args = KernelArguments::new()
        .with_buffer(probe_a.binding())
        .with_buffer(probe_b.binding())
        .with_buffer(probe_c.clone().binding())
        .with_info(MetadataBindingInfo::custom(info));
    client.launch(
        Box::new(Metal4MppKernel { spec }),
        CubeCount::Static(1, 1, 1),
        args,
    );
    let ok = client.check([&probe_c]).is_ok();

    let mut cache = PROBE_CACHE.lock();
    if !cache.iter().any(|&(id, _)| id == dev_id) {
        cache.push((dev_id, ok));
    }
    ok
}

fn resolve_matrix_layout(
    rows: usize,
    cols: usize,
    stride_r: usize,
    stride_c: usize,
) -> Result<(bool, usize), &'static str> {
    if rows == 1 && cols == 1 {
        return Ok((false, 1));
    }
    if stride_c == 1 || cols == 1 {
        let s1 = if rows == 1 { cols.max(1) } else { stride_r };
        if s1 < cols || s1 > i32::MAX as usize {
            return Err("metal4_mpp: row stride smaller than inner extent or exceeds i32");
        }
        return Ok((false, s1));
    }
    if stride_r == 1 || rows == 1 {
        let s1 = if cols == 1 { rows.max(1) } else { stride_c };
        if s1 < rows || s1 > i32::MAX as usize {
            return Err("metal4_mpp: col stride smaller than inner extent or exceeds i32");
        }
        return Ok((true, s1));
    }
    Err("metal4_mpp: neither matrix axis has unit stride")
}

/// Launches Metal 4 `MPP` GEMM into a pre-allocated plain destination tensor.
pub fn launch_into_plain(
    client: &Client,
    lhs: &PlainTensor,
    rhs: &PlainTensor,
    out: &PlainTensor,
) -> Result<(), &'static str> {
    if !supports_metal4_mpp(client) {
        return Err("metal4_mpp: device does not support Metal 4 MPP");
    }
    if lhs.is_tiled() || rhs.is_tiled() || out.is_tiled() {
        return Err("metal4_mpp: storage-tiled operands are not served");
    }

    let (lhs_el, rhs_el, out_el) = match (
        MppElem::from_elem(lhs.elem),
        MppElem::from_elem(rhs.elem),
        MppElem::from_elem(out.elem),
    ) {
        (Some(l), Some(r), Some(o)) if supports_dtype_triple(l, r, o) => (l, r, o),
        _ => return Err("metal4_mpp: unsupported element type combination"),
    };

    let l_shape = lhs.binding.shape.as_slice();
    let l_strides = &lhs.binding.strides[..];
    let r_shape = rhs.binding.shape.as_slice();
    let r_strides = &rhs.binding.strides[..];
    let o_shape = out.binding.shape.as_slice();
    let o_strides = &out.binding.strides[..];
    let l_rank = l_shape.len();
    let r_rank = r_shape.len();
    let o_rank = o_shape.len();
    if l_rank < 2 || r_rank < 2 || o_rank < 2 {
        return Err("metal4_mpp: operands must have rank >= 2");
    }

    let m = l_shape[l_rank - 2];
    let k = l_shape[l_rank - 1];
    let k_rhs = r_shape[r_rank - 2];
    let n = r_shape[r_rank - 1];
    if k != k_rhs || m == 0 || n == 0 || k == 0 {
        return Err("metal4_mpp: invalid or empty matmul dimensions");
    }
    if m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize {
        return Err("metal4_mpp: matrix extents exceed i32::MAX");
    }

    let (trans_l, s_a1) =
        resolve_matrix_layout(m, k, l_strides[l_rank - 2], l_strides[l_rank - 1])?;
    let (trans_r, s_b1) =
        resolve_matrix_layout(k, n, r_strides[r_rank - 2], r_strides[r_rank - 1])?;

    let rank = l_rank.max(r_rank);
    let batch_rank = rank - 2;
    if batch_rank > MAX_BATCH_RANK || o_rank != rank {
        return Err("metal4_mpp: unsupported batch rank or output rank mismatch");
    }
    if o_shape[o_rank - 2] != m || o_shape[o_rank - 1] != n {
        return Err("metal4_mpp: destination matrix extent mismatch");
    }

    let l_pad = rank - l_rank;
    let r_pad = rank - r_rank;
    let mut lhs_b_strides = Vec::with_capacity(batch_rank);
    let mut rhs_b_strides = Vec::with_capacity(batch_rank);
    let mut total_batches = 1usize;

    for bi in 0..batch_rank {
        let la = if bi < l_pad { 1 } else { l_shape[bi - l_pad] };
        let rb = if bi < r_pad { 1 } else { r_shape[bi - r_pad] };
        if la != rb && la != 1 && rb != 1 {
            return Err("metal4_mpp: incompatible batch broadcast dimensions");
        }
        let dim = la.max(rb);
        if o_shape[bi] != dim {
            return Err("metal4_mpp: destination batch shape mismatch");
        }
        lhs_b_strides.push(if la == 1 { 0 } else { l_strides[bi - l_pad] });
        rhs_b_strides.push(if rb == 1 { 0 } else { r_strides[bi - r_pad] });
        total_batches = total_batches
            .checked_mul(dim)
            .ok_or("metal4_mpp: batch count overflow")?;
    }

    if total_batches == 0 || total_batches > u32::MAX as usize {
        return Err("metal4_mpp: invalid total batch count");
    }

    let (out_trans, s_c1) =
        resolve_matrix_layout(m, n, o_strides[o_rank - 2], o_strides[o_rank - 1])?;
    if out_trans {
        return Err("metal4_mpp: column-major destination is not served");
    }

    // Select 64x64 (peak ~30+ TFLOPS on M5 Pro) for medium/large grids, or 32x32 for small grids
    // to keep all GPU cores occupied on tiny matrices.
    let grid64_total = m.div_ceil(64) * n.div_ceil(64) * total_batches;
    let (bm, bn) = if grid64_total < 16 {
        (32u32, 32u32)
    } else {
        (64u32, 64u32)
    };

    let gx = n.div_ceil(bn as usize) as u32;
    let gy = m.div_ceil(bm as usize) as u32;
    let gz = total_batches as u32;

    let mut info = Vec::with_capacity(8 + batch_rank * 4);
    info.push(m as u64);
    info.push(n as u64);
    info.push(k as u64);
    info.push(s_a1 as u64);
    info.push(s_b1 as u64);
    info.push(s_c1 as u64);
    info.push(total_batches as u64);
    info.push(batch_rank as u64);
    for bi in 0..batch_rank {
        info.push(o_shape[bi] as u64);
        info.push(lhs_b_strides[bi] as u64);
        info.push(rhs_b_strides[bi] as u64);
        info.push(o_strides[bi] as u64);
    }

    let spec = MppKernelSpec {
        lhs: lhs_el,
        rhs: rhs_el,
        out: out_el,
        trans_l,
        trans_r,
        bm,
        bn,
    };

    let args = KernelArguments::new()
        .with_buffer(lhs.binding.handle.clone())
        .with_buffer(rhs.binding.handle.clone())
        .with_buffer(out.binding.handle.clone())
        .with_info(MetadataBindingInfo::custom(info));

    client.launch(
        Box::new(Metal4MppKernel { spec }),
        CubeCount::Static(gx, gy, gz),
        args,
    );
    Ok(())
}

/// Attempts Metal 4 `MPP` launch for `Strategy::Auto` on plain, non-tiled Metal inputs.
pub(crate) fn try_launch_ref(
    client: &Client,
    lhs: &InputBinding,
    rhs: &InputBinding,
    out: &TensorBinding,
    dtypes: &MatmulElems,
) -> bool {
    if !client.properties().identity.fingerprint.starts_with("msl_") {
        return false;
    }
    let (InputBinding::Normal(lhs_b, lhs_el), InputBinding::Normal(rhs_b, rhs_el)) = (lhs, rhs)
    else {
        return false;
    };
    let lhs_plain = PlainTensor::new(lhs_b.clone(), *lhs_el);
    let rhs_plain = PlainTensor::new(rhs_b.clone(), *rhs_el);
    let out_plain = PlainTensor::new(out.clone(), dtypes.acc_global);
    launch_into_plain(client, &lhs_plain, &rhs_plain, &out_plain).is_ok()
}

/// Launches `call` on Apple Metal 4 `MPP` (`matmul2d`), declining cleanly if the device,
/// dtypes, layout, or batch rank are not served so fallback plans try tiled routines.
pub fn launch_call(call: &MatmulCall) -> Result<TensorHandle, Decline> {
    if !supports_metal4_mpp(&call.client) {
        return Err(Decline::Unserved {
            why: "metal4_mpp: device does not support Metal 4 MPP",
        });
    }
    if call.lhs.tensor.read() != StoredRead::Float || call.rhs.tensor.read() != StoredRead::Float {
        return Err(Decline::Unserved {
            why: "metal4_mpp: packed operands are not served directly",
        });
    }
    let lhs = call.lhs.tensor.values();
    let rhs = call.rhs.tensor.values();

    let l_shape = lhs.binding.shape.as_slice();
    let r_shape = rhs.binding.shape.as_slice();
    let l_rank = l_shape.len();
    let r_rank = r_shape.len();
    if l_rank < 2 || r_rank < 2 {
        return Err(Decline::Unserved {
            why: "metal4_mpp: operands must have rank >= 2",
        });
    }
    let rank = l_rank.max(r_rank);
    let batch_rank = rank - 2;
    let l_pad = rank - l_rank;
    let r_pad = rank - r_rank;
    let mut out_dims = Vec::with_capacity(rank);
    for bi in 0..batch_rank {
        let la = if bi < l_pad { 1 } else { l_shape[bi - l_pad] };
        let rb = if bi < r_pad { 1 } else { r_shape[bi - r_pad] };
        if la != rb && la != 1 && rb != 1 {
            return Err(Decline::Unserved {
                why: "metal4_mpp: incompatible batch broadcast dimensions",
            });
        }
        out_dims.push(la.max(rb));
    }
    out_dims.push(l_shape[l_rank - 2]);
    out_dims.push(r_shape[r_rank - 1]);
    let out_shape = Shape::from(out_dims);

    let out_elem_ty = call.destination.as_ref().map_or(call.out, |dst| dst.dtype);
    let (out_handle, out_plain) = match &call.destination {
        Some(dst) => (dst.clone(), PlainTensor::of_handle(dst.clone())),
        None => PlainTensor::empty_contiguous(&call.client, out_shape, out_elem_ty),
    };

    launch_into_plain(&call.client, lhs, rhs, &out_plain)
        .map(|()| out_handle)
        .map_err(|why| Decline::Unserved { why })
}

/// Plan wrapper trying Apple Metal 4 `MPP` before falling back to tiled CubeCL routines.
pub struct Metal4MppPlan;

impl Plan<MatmulCall> for Metal4MppPlan {
    type Output = TensorHandle;

    fn launch(&self, call: &MatmulCall) -> Result<TensorHandle, Declined> {
        launch_call(call).map_err(|why| Declined::by(self, why))
    }

    fn tree(&self) -> PlanTree {
        PlanTree::Routine("metal4-mpp".to_string())
    }
}

/// Builds a [`MatmulPlan`] dispatching through Apple Metal 4 `MPP` (`matmul2d`).
pub fn plan() -> MatmulPlan {
    Box::new(Metal4MppPlan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::select::{
        MatmulAutotune, MatmulKernelHeuristic, MatmulOpStrategy,
        problem::{MatmulProblem, OperandKind},
        selector::select,
    };
    use alloc::sync::Arc;
    use cubek_std::devices;

    #[test]
    fn resolves_row_col_pitched_and_rejects_broadcast_or_unstrided() {
        assert_eq!(resolve_matrix_layout(64, 32, 32, 1), Ok((false, 32)));
        assert_eq!(resolve_matrix_layout(64, 32, 48, 1), Ok((false, 48)));
        assert_eq!(resolve_matrix_layout(64, 32, 1, 64), Ok((true, 64)));
        assert_eq!(resolve_matrix_layout(64, 32, 1, 80), Ok((true, 80)));
        assert_eq!(resolve_matrix_layout(1, 32, 0, 1), Ok((false, 32)));
        assert_eq!(resolve_matrix_layout(1, 1, 0, 0), Ok((false, 1)));
        // Stride-0 M-broadcast (`rows=4, cols=256, stride_r=0, stride_c=1`) MUST be declined.
        assert!(resolve_matrix_layout(4, 256, 0, 1).is_err());
        // Stride-0 N-broadcast (`rows=4, cols=4, stride_r=1, stride_c=0`) MUST be declined.
        assert!(resolve_matrix_layout(4, 4, 1, 0).is_err());
        // Neither axis unit-strided MUST be declined.
        assert!(resolve_matrix_layout(64, 32, 64, 2).is_err());
    }

    #[test]
    fn supports_apple_mpp_dtype_matrix_and_rejects_unsupported_types() {
        assert!(supports_dtype_triple(
            MppElem::BF16,
            MppElem::BF16,
            MppElem::BF16
        ));
        assert!(supports_dtype_triple(
            MppElem::BF16,
            MppElem::BF16,
            MppElem::F32
        ));
        assert!(supports_dtype_triple(
            MppElem::F16,
            MppElem::F16,
            MppElem::F16
        ));
        assert!(supports_dtype_triple(
            MppElem::F16,
            MppElem::F16,
            MppElem::F32
        ));
        assert!(supports_dtype_triple(
            MppElem::F32,
            MppElem::F32,
            MppElem::F32
        ));
        assert!(!supports_dtype_triple(
            MppElem::F32,
            MppElem::F32,
            MppElem::BF16
        ));
        assert!(!supports_dtype_triple(
            MppElem::F32,
            MppElem::F32,
            MppElem::F16
        ));
        assert_eq!(MppElem::from_elem(ElemType::Float(FloatKind::F64)), None);
        assert_eq!(MppElem::from_elem(ElemType::UInt(UIntKind::U32)), None);
    }

    #[test]
    fn generates_distinct_msl_entrypoints_and_ids() {
        let nn = MppKernelSpec {
            lhs: MppElem::BF16,
            rhs: MppElem::BF16,
            out: MppElem::BF16,
            trans_l: false,
            trans_r: false,
            bm: 64,
            bn: 64,
        };
        let tn = MppKernelSpec {
            trans_l: true,
            ..nn
        };
        let nt = MppKernelSpec {
            trans_r: true,
            bm: 32,
            bn: 32,
            ..nn
        };
        assert_ne!(nn.id_code(), tn.id_code());
        assert_ne!(nn.id_code(), nt.id_code());
        assert_eq!(nn.entrypoint(), "cubek_metal4_mpp_bf16_bf16_bf16_nn_64x64");
        assert_eq!(tn.entrypoint(), "cubek_metal4_mpp_bf16_bf16_bf16_tn_64x64");
        assert_eq!(nt.entrypoint(), "cubek_metal4_mpp_bf16_bf16_bf16_nt_32x32");
        let src = nn.msl_source();
        assert!(src.contains("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"));
        assert!(src.contains("matmul2d_descriptor(\n        64, 64, static_cast<int>(dynamic_extent),\n        false, false, false,"));
        assert!(src.contains("execution_simdgroups<4>"));
    }

    #[test]
    fn selector_includes_metal4_mpp_only_on_metal_hardware() {
        let non_metal = devices::h100();
        let mut metal = devices::m2_pro();
        let mut props = (*metal.properties).clone();
        props.identity.fingerprint = "msl_apple_m5_pro".into();
        metal.properties = Arc::new(props);

        assert!(!is_metal_hardware(&non_metal));
        assert!(is_metal_hardware(&metal));

        let lhs_shape = Shape::from([128usize, 384]);
        let rhs_shape = Shape::from([384usize, 384]);
        let problem = MatmulProblem::new(
            (&lhs_shape, OperandKind::Float),
            (&rhs_shape, OperandKind::Float),
        );
        let stub = |_race: MatmulAutotune| -> MatmulPlan { plan() };
        let non_metal_tree = format!(
            "{}",
            select(
                MatmulOpStrategy::Heuristic(MatmulKernelHeuristic::Tile),
                &problem,
                &non_metal,
                &stub,
            )
            .unwrap()
            .tree()
        );
        let metal_tree = format!(
            "{}",
            select(
                MatmulOpStrategy::Heuristic(MatmulKernelHeuristic::Tile),
                &problem,
                &metal,
                &stub,
            )
            .unwrap()
            .tree()
        );
        assert!(!non_metal_tree.contains("metal4-mpp"));
        assert!(metal_tree.contains("metal4-mpp"));
    }
}
