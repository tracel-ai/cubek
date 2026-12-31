//! The amax a norm raises in every scope, against the largest finite magnitude of the output read
//! back.

use cubecl::client::Client;
use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type, UIntKind};
use cubecl::prelude::CubeElement;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, shape};
use cubek_compose::ROW_AMAX_NEEDS_ATOMICS;
use cubek_matmul::kernels::tensor::PlainTensor;
use cubek_rms_norm::kernels::{RmsNormCandidate, RmsNormSettings, RmsNormTensors};
use cubek_std::{Hardware, devices};
use cubek_test_utils::{HostData, HostDataType, TestInput, TestOutcome, ValidationResult};

use crate::rms_norm::{BF16, EPSILON, F16, F32, RmsNorm};

const ODD_DIM: usize = 111;
/// The target row's one large input, so its output is the largest of the matrix.
const PEAK: f32 = -100.0;
/// What an output or a sum holds until a launch writes it.
const UNWRITTEN: f32 = -7.0;
/// What the word past the amax holds, which no launch writes.
const SECOND_WORD: u32 = 0xDEAD_BEEF;
/// The column whose weight takes a norm past `f16`'s largest value.
const HEAVY_COLUMN: usize = 7;
const HEAVY_WEIGHT: f32 = 30000.0;

/// Rows of an input, in `batch` entries, and the weight row they are scaled by.
#[derive(Clone)]
struct Matrix {
    batch: usize,
    rows: usize,
    dim: usize,
    input: Vec<f32>,
    weight: Vec<f32>,
}

impl Matrix {
    fn new(rows: usize, dim: usize) -> Self {
        Self {
            batch: 1,
            rows,
            dim,
            input: (0..rows * dim)
                .map(|i| ((i * 13) % 31) as f32 / 16.0 - 1.0)
                .collect(),
            weight: vec![1.0; dim],
        }
    }

    fn with(mut self, row: usize, column: usize, value: f32) -> Self {
        self.input[row * self.dim + column] = value;
        self
    }

    fn peaked_at(rows: usize, dim: usize, row: usize) -> Self {
        Self::new(rows, dim).with(row, dim - 1, PEAK)
    }

    /// These rows in `batch` entries, under a weight that differs by column.
    fn batched_and_weighted(self, batch: usize) -> Self {
        let weight = (0..self.dim).map(|d| (d % 7 + 1) as f32 / 4.0).collect();
        Self {
            batch,
            weight,
            ..self
        }
    }

    fn shape(&self) -> Shape {
        match self.batch {
            1 => shape![self.rows, self.dim],
            batch => shape![batch, self.rows / batch, self.dim],
        }
    }
}

/// The word a case raises and the one past it.
struct Words(TensorHandle);

impl Words {
    fn holding(client: &Client, first: u32) -> Self {
        let handle = client.create_from_slice(u32::as_bytes(&[first, SECOND_WORD]));
        let element = ElemType::UInt(UIntKind::U32);
        Self(TensorHandle::new_contiguous(shape![2], handle, element))
    }

    fn first(&self, client: &Client) -> u32 {
        let bytes = client.read_one(self.0.handle.clone()).expect("read words");
        let words = u32::from_bytes(&bytes);
        assert_eq!(words[1], SECOND_WORD);
        words[0]
    }
}

struct Launched {
    out: Vec<f32>,
}

impl Launched {
    /// The bits of the largest finite magnitude written, and zero where nothing is finite.
    fn amax_bits(&self) -> u32 {
        self.out
            .iter()
            .filter(|value| value.is_finite())
            .fold(0.0f32, |most, value| most.max(value.abs()))
            .to_bits()
    }
}

fn unwritten(client: &Client, shape: Shape, element: ElemType) -> TensorHandle {
    let values = vec![UNWRITTEN; shape.num_elements()];
    TestInput::builder(client.clone(), shape)
        .dtype(element)
        .custom(values)
        .generate_without_host_data()
}

fn read(client: &Client, tensor: TensorHandle) -> Vec<f32> {
    let data = HostData::from_tensor_handle(client, tensor, HostDataType::F32);
    let count = data.shape.num_elements();
    (0..count).map(|i| data.data.get_f32(i)).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Residual {
    None,
    SumUnwritten,
    SumWritten,
}

/// `tensors` normalizing the input plus zeros, the sum written where `residual` says so.
fn with_zero_residual(
    client: &Client,
    tensors: RmsNormTensors,
    element: ElemType,
    matrix: &Matrix,
    residual: Residual,
) -> RmsNormTensors {
    let Matrix { rows, dim, .. } = *matrix;
    let addend: PlainTensor =
        RmsNorm::tensor(client, vec![0.0; rows * dim], matrix.shape(), element);
    let sum =
        (residual == Residual::SumWritten).then(|| unwritten(client, matrix.shape(), element));
    tensors
        .with_residual(&Hardware::from_client(client), addend, sum)
        .expect("the residual is admitted")
}

/// The norm of `matrix`, its amax raised into `words` where given.
///
/// Only the launch may decline: not for the floor, nor where the device commits to a plane width,
/// on which every candidate runs.
fn launch(
    client: &Client,
    candidate: &RmsNormCandidate,
    element: ElemType,
    matrix: &Matrix,
    residual: Residual,
    words: Option<&Words>,
) -> Option<Launched> {
    let hw = Hardware::from_client(client);
    let Matrix { rows, dim, .. } = *matrix;
    let tensor = |values, shape| RmsNorm::tensor(client, values, shape, element);
    let out = unwritten(client, matrix.shape(), element);
    let tensors = RmsNormTensors::contiguous(
        client,
        &hw,
        tensor(matrix.input.clone(), matrix.shape()),
        tensor(matrix.weight.clone(), shape![dim]),
        out.clone(),
    )
    .expect("the norm's operands are admitted");
    let tensors = match residual {
        Residual::None => tensors,
        _ => with_zero_residual(client, tensors, element, matrix, residual),
    };
    let tensors = match words {
        Some(words) => tensors
            .with_amax(words.0.clone())
            .expect("the word is admitted"),
        None => tensors,
    };
    match candidate.launch_staged(&tensors, EPSILON) {
        Ok(()) => Some(Launched {
            out: read(client, out),
        }),
        Err(why)
            if candidate.settings() != RmsNormSettings::FLOOR
                && hw.plane_dim().is_err()
                && !why.is_broken() =>
        {
            None
        }
        Err(why) => panic!(
            "{} {rows}x{dim} at {element:?}: {why:?}",
            candidate.settings()
        ),
    }
}

/// One plane and one cube-of-planes candidate, and every cube-groups one.
fn candidates(hw: &Hardware) -> Vec<RmsNormCandidate> {
    let first = |list: Vec<RmsNormCandidate>| {
        assert!(!list.is_empty() || hw.plane_dim().is_err());
        list.into_iter().take(1)
    };
    first(RmsNormCandidate::list_plane(hw))
        .chain(first(RmsNormCandidate::list_cube(hw)))
        .chain(RmsNormCandidate::list_cube_groups(hw))
        .collect()
}

fn word_type() -> Type {
    Type::atomic(ElemType::UInt(UIntKind::U32))
}

/// Runs `check` on every candidate, or reports a skip where the device cannot raise a word.
fn for_each_candidate(check: impl Fn(&Client, &RmsNormCandidate)) {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    if !hw
        .properties
        .atomic_type_usage(word_type())
        .is_superset(AtomicUsage::LoadStore | AtomicUsage::MinMax)
    {
        let why = "no u32 min/max atomics".to_string();
        TestOutcome::Validated(ValidationResult::Skipped(why)).enforce();
        return;
    }
    for candidate in candidates(&hw) {
        check(&client, &candidate);
    }
}

/// Launches into a zeroed word and holds it to the output read back.
fn check_amax(
    client: &Client,
    candidate: &RmsNormCandidate,
    element: ElemType,
    matrix: &Matrix,
    residual: Residual,
) -> Option<Launched> {
    let words = Words::holding(client, 0);
    let launched = launch(client, candidate, element, matrix, residual, Some(&words))?;
    assert_eq!(
        words.first(client),
        launched.amax_bits(),
        "{} {}x{} at {element:?}, {residual:?}",
        candidate.settings(),
        matrix.rows,
        matrix.dim
    );
    Some(launched)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn every_scope_raises_the_amax_of_what_it_writes() {
    // Fewer rows than groups with the peak on the last line, then more rows than a cube's groups
    // with the peak in the last row and in the first, the latter in two batch entries.
    let matrices = [
        Matrix::peaked_at(3, ODD_DIM, 2),
        Matrix::peaked_at(131, 96, 130),
        Matrix::peaked_at(132, 96, 0).batched_and_weighted(2),
    ];
    for_each_candidate(|client, candidate| {
        for element in [F32, F16, BF16] {
            for matrix in &matrices {
                let Some(amaxed) = check_amax(client, candidate, element, matrix, Residual::None)
                else {
                    return;
                };
                let plain = launch(client, candidate, element, matrix, Residual::None, None)
                    .expect("the plain norm launches where its amax does");
                assert_eq!(bits(&amaxed.out), bits(&plain.out));
            }
        }
    });
}

#[test]
fn every_scope_raises_the_amax_of_a_residual_norm() {
    let matrix = Matrix::peaked_at(3, ODD_DIM, 2);
    for_each_candidate(|client, candidate| {
        for residual in [Residual::SumUnwritten, Residual::SumWritten] {
            let Some(_) = check_amax(client, candidate, F16, &matrix, residual) else {
                return;
            };
        }
    });
}

#[test]
fn every_scope_skips_non_finite_outputs_in_the_amax() {
    let mut matrix = Matrix::new(5, ODD_DIM)
        .with(1, 3, f32::NAN)
        .with(2, 3, f32::INFINITY)
        .with(3, HEAVY_COLUMN, PEAK);
    matrix.weight[HEAVY_COLUMN] = HEAVY_WEIGHT;
    for_each_candidate(|client, candidate| {
        for element in [F32, F16] {
            let launched = check_amax(client, candidate, element, &matrix, Residual::None);
            let Some(launched) = launched else {
                return;
            };
            let overflowed = launched.out[3 * ODD_DIM + HEAVY_COLUMN];
            assert_eq!(overflowed.is_infinite(), element == F16, "{overflowed}");
        }
    });
}

#[test]
fn every_scope_leaves_the_word_at_zero_where_nothing_is_finite() {
    let matrix = (0..5).fold(Matrix::new(5, ODD_DIM), |matrix, row| {
        matrix.with(row, 0, f32::NAN)
    });
    for_each_candidate(|client, candidate| {
        let words = Words::holding(client, 0);
        if launch(
            client,
            candidate,
            F16,
            &matrix,
            Residual::None,
            Some(&words),
        )
        .is_some()
        {
            assert_eq!(words.first(client), 0, "{}", candidate.settings());
        }
    });
}

#[test]
fn every_scope_only_raises_the_word() {
    let large = Matrix::peaked_at(3, ODD_DIM, 2);
    let small = Matrix::new(3, ODD_DIM);
    let preseeded = 1e9f32.to_bits();
    for_each_candidate(|client, candidate| {
        let run = |matrix: &Matrix, words: &Words| {
            launch(client, candidate, F32, matrix, Residual::None, Some(words))
        };
        let words = Words::holding(client, 0);
        let Some(first) = run(&large, &words) else {
            return;
        };
        let second = run(&small, &words).expect("the same launch again");
        assert!(second.amax_bits() < first.amax_bits());
        assert_eq!(words.first(client), first.amax_bits());

        let zeroed = Words::holding(client, 0);
        run(&small, &zeroed).expect("the same launch again");
        assert_eq!(zeroed.first(client), second.amax_bits());

        let held = Words::holding(client, preseeded);
        run(&large, &held).expect("the same launch again");
        assert_eq!(held.first(client), preseeded);
    });
}

#[test]
fn every_scope_declines_without_min_max_atomics_and_writes_nothing() {
    let client = cubecl::test_device().client();
    let mut hw = Hardware::from_client(&client);
    devices::features(&mut hw)
        .types
        .atomic
        .insert(word_type(), AtomicUsage::Add | AtomicUsage::LoadStore);
    assert!(
        !hw.properties
            .atomic_type_usage(word_type())
            .contains(AtomicUsage::MinMax)
    );
    let matrix = Matrix::peaked_at(3, ODD_DIM, 2);
    let out = unwritten(&client, shape![3, ODD_DIM], F16);
    let words = Words::holding(&client, 0);
    let tensor = |values, shape| RmsNorm::tensor(&client, values, shape, F16);
    let tensors = RmsNormTensors::contiguous(
        &client,
        &hw,
        tensor(matrix.input, shape![3, ODD_DIM]),
        tensor(matrix.weight, shape![ODD_DIM]),
        out.clone(),
    )
    .and_then(|tensors| tensors.with_amax(words.0.clone()))
    .expect("the operands are admitted");

    let declined = RmsNormCandidate::floor(&hw).launch_staged(&tensors, EPSILON);

    assert_eq!(
        declined,
        Err(Decline::Unserved {
            why: ROW_AMAX_NEEDS_ATOMICS
        })
    );
    assert!(read(&client, out).iter().all(|&value| value == UNWRITTEN));
    assert_eq!(words.first(&client), 0);
}
