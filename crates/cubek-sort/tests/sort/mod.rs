//! The harness every routine's tests share: a sort on the test device, and the host's answer.

use core::cmp::Ordering;
use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_sort::kernels::{SortKernel, SortStrategy, UnitSortRoutine};
use cubek_sort::sort_with_strategy;
use cubek_std::Hardware;
use cubek_std::routine::Routine;
use cubek_test_utils::{HostDataVec, TestInput};

#[macro_use]
mod rows;

mod unit {
    rows!(SortStrategy::Specific(SortKernel::Unit(
        UnitSortRoutine::settings(&super::hw())[0]
    )));

    use super::*;
    use cubek_microkernel::sort::SortWorkItem;
    use cubek_sort::kernels::SortRoutineProblem;

    #[test]
    fn rows_past_two_to_the_31_decline() {
        let hw = hw();
        let item = SortWorkItem {
            element: f32::elem_type_native(),
            index: Some(U32),
            descending: false,
        };
        let problem = |row_len| SortRoutineProblem::new(&[2, row_len], 1, item);
        assert!(problem(1 << 31).admitted(&hw).is_ok());
        let settings = UnitSortRoutine::settings(&hw)[0];
        assert!(matches!(
            UnitSortRoutine::prepare(&hw, &problem((1 << 31) + 1), &settings),
            Err(Decline::Unserved { .. })
        ));
    }
}

pub fn client() -> Client {
    cubecl::test_device().client()
}

pub fn hw() -> Hardware {
    Hardware::from_client(&client())
}

pub const F32: ElemType = ElemType::Float(FloatKind::F32);
pub const I32: ElemType = ElemType::Int(IntKind::I32);
pub const I64: ElemType = ElemType::Int(IntKind::I64);
pub const U32: ElemType = ElemType::UInt(UIntKind::U32);
pub const U8: ElemType = ElemType::UInt(UIntKind::U8);
pub const I8: ElemType = ElemType::Int(IntKind::I8);

/// Every element a value is sorted in but `f32`, which every other test sorts.
pub const VALUE_TYPES: [ElemType; 12] = [
    ElemType::Float(FloatKind::F64),
    ElemType::Float(FloatKind::F16),
    ElemType::Float(FloatKind::BF16),
    ElemType::Float(FloatKind::Flex32),
    I64,
    I32,
    ElemType::Int(IntKind::I16),
    I8,
    ElemType::UInt(UIntKind::U64),
    U32,
    ElemType::UInt(UIntKind::U16),
    U8,
];

/// The elements indices are written in that hold every row the tests sort.
pub const INDEX_TYPES: [ElemType; 3] = [I64, I32, U32];

/// `data` of `shape`, row-major and in `element`, sorted along `axis` on the test device: the
/// values read back as `f32` and the indices, where `index` names their element, as `i64`.
#[allow(clippy::too_many_arguments)]
pub fn sort_on_device(
    shape: &[usize],
    axis: usize,
    descending: bool,
    data: Vec<f32>,
    element: ElemType,
    index: Option<ElemType>,
    strategy: SortStrategy,
) -> Result<(Vec<f32>, Option<Vec<i64>>), Decline> {
    let input = upload(shape, &data, element);
    sort_binding(
        shape,
        axis,
        descending,
        input.binding(),
        element,
        index,
        strategy,
    )
}

/// [`sort_on_device`] of an `input` of `shape` already on the device, in whatever strides it holds.
pub fn sort_binding(
    shape: &[usize],
    axis: usize,
    descending: bool,
    input: TensorBinding,
    element: ElemType,
    index: Option<ElemType>,
    strategy: SortStrategy,
) -> Result<(Vec<f32>, Option<Vec<i64>>), Decline> {
    let client = client();
    let values = TensorHandle::empty(&client, shape.to_vec(), element);
    let indices = index.map(|index| TensorHandle::empty(&client, shape.to_vec(), index));
    sort_with_strategy(
        &client,
        input,
        values.clone().binding(),
        indices
            .clone()
            .zip(index)
            .map(|(indices, index)| (indices.binding(), index)),
        axis,
        descending,
        element,
        strategy,
    )?;
    let values = read(&client, values, element)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let indices = indices.zip(index).map(|(indices, index)| {
        read(&client, indices, index)
            .into_iter()
            .map(|i| i as i64)
            .collect()
    });
    Ok((values, indices))
}

/// [`sort_on_device`] of `f32` values with `u32` indices.
pub fn run(
    shape: &[usize],
    axis: usize,
    descending: bool,
    data: Vec<f32>,
    strategy: SortStrategy,
) -> (Vec<f32>, Vec<u32>) {
    let (values, indices) =
        sort_on_device(shape, axis, descending, data, F32, Some(U32), strategy).unwrap();
    let indices = indices.unwrap().into_iter().map(|i| i as u32).collect();
    (values, indices)
}

/// The host's answer: every row of `data` sorted by `sort_by` under the order rule, NaN last
/// ascending and first descending, ties to the lower index.
pub fn reference(
    shape: &[usize],
    axis: usize,
    descending: bool,
    data: &[f32],
) -> (Vec<f32>, Vec<u32>) {
    let n = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    let mut values = vec![0.0; data.len()];
    let mut indices = vec![0; data.len()];
    for o in 0..outer {
        for i in 0..inner {
            let at = |p: usize| o * n * inner + p * inner + i;
            let mut row: Vec<(f32, u32)> = (0..n).map(|p| (data[at(p)], p as u32)).collect();
            row.sort_by(|&a, &b| order(a, b, descending));
            for (p, (value, index)) in row.into_iter().enumerate() {
                values[at(p)] = value;
                indices[at(p)] = index;
            }
        }
    }
    (values, indices)
}

fn order(a: (f32, u32), b: (f32, u32), descending: bool) -> Ordering {
    let key = match (a.0.is_nan(), b.0.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.0.partial_cmp(&b.0).unwrap(),
    };
    let key = if descending { key.reverse() } else { key };
    key.then(a.1.cmp(&b.1))
}

/// Random rows of `shape` sorted along `axis` by `strategy` hold the host's answer, indices
/// exactly.
pub fn matches_reference(shape: &[usize], axis: usize, descending: bool, strategy: SortStrategy) {
    let data = random_data(shape);
    let (values, indices) = run(shape, axis, descending, data.clone(), strategy);
    let (want_values, want_indices) = reference(shape, axis, descending, &data);
    assert!(
        same_values(&values, &want_values),
        "{shape:?} along {axis}: values {values:?}, want {want_values:?}"
    );
    assert_eq!(indices, want_indices, "{shape:?} along {axis}: indices");
}

/// `shape`'s worth of uniform values in `[-1, 1)`, seed 0, row-major.
pub fn random_data(shape: &[usize]) -> Vec<f32> {
    let host = TestInput::builder(client(), shape.to_vec())
        .uniform(0, -1.0, 1.0)
        .f32_host_data();
    match host.data {
        HostDataVec::F32(data) => data,
        other => panic!("f32 host data, got {other:?}"),
    }
}

/// Whether `got` holds `want`'s values, NaN matching NaN.
pub fn same_values(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| g == w || (g.is_nan() && w.is_nan()))
}

/// `data` of `shape`, row-major, stored on the test device in `element`.
pub fn upload(shape: &[usize], data: &[f32], element: ElemType) -> TensorHandle {
    let bytes: Vec<u8> = data.iter().flat_map(|&x| encode(x, element)).collect();
    TensorHandle::new_contiguous(shape.to_vec(), client().create_from_slice(&bytes), element)
}

fn encode(x: f32, element: ElemType) -> Vec<u8> {
    match element {
        ElemType::Float(FloatKind::F64) => (x as f64).to_le_bytes().to_vec(),
        ElemType::Float(FloatKind::F32 | FloatKind::Flex32) => x.to_le_bytes().to_vec(),
        ElemType::Float(FloatKind::F16) => half::f16::from_f32(x).to_le_bytes().to_vec(),
        ElemType::Float(FloatKind::BF16) => half::bf16::from_f32(x).to_le_bytes().to_vec(),
        ElemType::Int(IntKind::I64) => (x as i64).to_le_bytes().to_vec(),
        ElemType::Int(IntKind::I32) => (x as i32).to_le_bytes().to_vec(),
        ElemType::Int(IntKind::I16) => (x as i16).to_le_bytes().to_vec(),
        ElemType::Int(IntKind::I8) => (x as i8).to_le_bytes().to_vec(),
        ElemType::UInt(UIntKind::U64) => (x as u64).to_le_bytes().to_vec(),
        ElemType::UInt(UIntKind::U32) => (x as u32).to_le_bytes().to_vec(),
        ElemType::UInt(UIntKind::U16) => (x as u16).to_le_bytes().to_vec(),
        ElemType::UInt(UIntKind::U8) => (x as u8).to_le_bytes().to_vec(),
        other => panic!("the harness stores no {other:?}"),
    }
}

fn read(client: &Client, handle: TensorHandle, element: ElemType) -> Vec<f64> {
    let len = handle.shape().iter().product();
    let bytes = client.read_one_unchecked_tensor(handle.into_copy_descriptor());
    bytes
        .chunks_exact(element.size())
        .take(len)
        .map(|b| decode(b, element))
        .collect()
}

fn decode(b: &[u8], element: ElemType) -> f64 {
    match element {
        ElemType::Float(FloatKind::F64) => f64::from_le_bytes(b.try_into().unwrap()),
        ElemType::Float(FloatKind::F32 | FloatKind::Flex32) => {
            f32::from_le_bytes(b.try_into().unwrap()) as f64
        }
        ElemType::Float(FloatKind::F16) => half::f16::from_le_bytes(b.try_into().unwrap()).into(),
        ElemType::Float(FloatKind::BF16) => half::bf16::from_le_bytes(b.try_into().unwrap()).into(),
        ElemType::Int(IntKind::I64) => i64::from_le_bytes(b.try_into().unwrap()) as f64,
        ElemType::Int(IntKind::I32) => i32::from_le_bytes(b.try_into().unwrap()) as f64,
        ElemType::Int(IntKind::I16) => i16::from_le_bytes(b.try_into().unwrap()) as f64,
        ElemType::Int(IntKind::I8) => i8::from_le_bytes(b.try_into().unwrap()) as f64,
        ElemType::UInt(UIntKind::U64) => u64::from_le_bytes(b.try_into().unwrap()) as f64,
        ElemType::UInt(UIntKind::U32) => u32::from_le_bytes(b.try_into().unwrap()) as f64,
        ElemType::UInt(UIntKind::U16) => u16::from_le_bytes(b.try_into().unwrap()) as f64,
        ElemType::UInt(UIntKind::U8) => b[0] as f64,
        other => panic!("the harness reads no {other:?}"),
    }
}

/// Whether the test device stores `element` and the sort admits it there, saying why where not.
pub fn stores(element: ElemType) -> bool {
    if !client().properties().features.supports_type(element) {
        eprintln!("skipped: the test device stores no {element:?}");
        return false;
    }
    let item = cubek_microkernel::sort::SortWorkItem {
        element,
        index: None,
        descending: false,
    };
    let problem = cubek_sort::kernels::SortRoutineProblem::new(&[1, 1], 1, item);
    let admitted = problem.admitted(&hw());
    if let Err(decline) = &admitted {
        eprintln!("skipped: the sort declines {element:?} here: {decline:?}");
    }
    admitted.is_ok()
}

/// Row lengths for the tie and NaN tests, each just past a power of two.
pub fn tie_lengths() -> Vec<usize> {
    vec![33, 4097]
}

/// Row lengths for the dtype sweep.
pub fn dtype_lengths() -> Vec<usize> {
    vec![33, 1025]
}

/// `len` values in `element`, few and repeated: `(i * 7919) % modulus`, less `offset` for a signed
/// element, and every seventh a NaN for a float.
pub fn tie_data(len: usize, modulus: usize, offset: f32, element: ElemType) -> Vec<f32> {
    let offset = if element.is_unsigned_int() {
        0.0
    } else {
        offset
    };
    (0..len)
        .map(|i| match element.is_float() && i % 7 == 0 {
            true => f32::NAN,
            false => ((i * 7919) % modulus) as f32 - offset,
        })
        .collect()
}

/// `data` of `shape` in `element` with indices in `index`, sorted along its last axis by
/// `strategy` both ways: the host's answer, values and indices exactly.
pub fn matches_reference_in(
    shape: &[usize],
    data: &[f32],
    element: ElemType,
    index: ElemType,
    strategy: SortStrategy,
) {
    let axis = shape.len() - 1;
    for descending in [false, true] {
        let (values, indices) = sort_on_device(
            shape,
            axis,
            descending,
            data.to_vec(),
            element,
            Some(index),
            strategy,
        )
        .unwrap();
        let (want_values, want_indices) = reference(shape, axis, descending, data);
        let case = format!("{shape:?} {element:?} indices {index:?} descending {descending}");
        assert!(same_values(&values, &want_values), "{case}: values");
        let want_indices: Vec<i64> = want_indices.into_iter().map(i64::from).collect();
        assert_eq!(indices.unwrap(), want_indices, "{case}: indices");
    }
}
