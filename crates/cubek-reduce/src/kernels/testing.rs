//! Shared unit-test fixtures for reduce kernels: reductions, operands, [`ReduceScopeChecker`],
//! test-generation macros, and device sweeps.

use crate::eval::cpu_reference::ReduceReferenceEvaluator;
use crate::eval::workspace::ReduceWorkspaceAllocator;
use crate::kernels::{
    ReduceElements, ReduceOutputMode, ReduceRoutine, ReduceRoutineProblem, ReduceTensors,
    ReduceWorkspace, ReduceWorkspaceCapacity,
};
use cubecl::CubeElement;
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{Decline, StoredTileOperand, Unbound};
use cubecl::tile::{Geometry, TileTensorLaunch};
use cubecl::zspace::Shape;
use cubek_microkernel::reduce::{ReduceOperation, ReduceWrites};
use cubek_std::routine::Routine;
use cubek_std::{Hardware, devices};
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

const F32: ElemType = ElemType::Float(FloatKind::F32);
const I32: ElemType = ElemType::Int(IntKind::I32);

/// Launches a reduction on buffers, or says why the device runs none.
pub type BufferLaunch = fn(&Hardware, &ReduceTensors) -> Result<(), Decline>;

/// Launches a reduction of an input its caller binds, into an output, or says why the device runs
/// none.
pub type UnboundLaunch =
    fn(&Client, TensorBinding, TensorBinding, &Reduction) -> Result<(), Decline>;

fn product_values_of_count(value_count: usize) -> Vec<f32> {
    const FACTORS: [f32; 7] = [1.0, -1.0, 2.0, 0.5, 1.0, 2.0, 0.5];
    (0..value_count)
        .map(|i| FACTORS[i % FACTORS.len()])
        .collect()
}

fn whole_values_of_count(value_count: usize) -> Vec<f32> {
    (0..value_count).map(whole_value_at_index).collect()
}

fn whole_value_at_index(index: usize) -> f32 {
    match index % 97 {
        29 | 30 => 9.0,
        50 => 0.0,
        _ => ((index * 7) % 11) as f32 - 5.0,
    }
}

/// `shape` reduced along `axis` by `operation`.
#[derive(Debug, Clone)]
pub struct Reduction {
    /// The tested input's extent along each axis, read by axis (Position Usage) and walked in their
    /// order (Arrival Usage).
    pub shape: Vec<usize>,
    pub axis: usize,
    pub operation: ReduceOperation,
}

impl Reduction {
    /// What it reduces in: f32 values, written in f32, or their indices in i32.
    pub fn elements(&self) -> ReduceElements {
        ReduceElements {
            input: F32,
            accumulator: F32,
            out: self.out_element(),
        }
    }

    pub fn out_shape(&self) -> Vec<usize> {
        let mut out_shape = self.shape.clone();
        out_shape[self.axis] = self.operation.written_per_row();
        out_shape
    }
}

impl Reduction {
    fn out_element(&self) -> ElemType {
        match self.operation.writes() {
            ReduceWrites::Values | ReduceWrites::Both => F32,
            ReduceWrites::Indices => I32,
        }
    }

    fn input(&self) -> Vec<f32> {
        let count = self.shape.iter().product();
        match self.operation {
            ReduceOperation::Prod => product_values_of_count(count),
            _ => whole_values_of_count(count),
        }
    }
}

/// The workspace `reduction`'s caller gives it on `client`, as large as any routine asks, its
/// counters away from zero.
pub fn given_workspace(client: &Client, reduction: &Reduction) -> ReduceWorkspace {
    let workspace = ReduceWorkspaceAllocator::allocate(
        client,
        &reduction.shape,
        reduction.axis,
        reduction.operation,
        reduction.elements(),
        ReduceOutputMode::Single,
    );
    let counter_bytes = workspace.arrivals.size_in_used() as usize;
    ReduceWorkspace {
        arrivals: client.create_from_slice(&vec![7; counter_bytes]),
        ..workspace
    }
}

/// `reduction`'s output on `client`, every cell starting away from zero.
pub fn unwritten_output(client: &Client, reduction: &Reduction) -> TensorHandle {
    tensor_of(
        client,
        &reduction.out_shape(),
        reduction.out_element(),
        unwritten_cells(reduction),
    )
}

fn unwritten_cells(reduction: &Reduction) -> Vec<f32> {
    const UNWRITTEN: f32 = -7.0;
    vec![UNWRITTEN; reduction.out_shape().iter().product()]
}

fn input_buffer(client: &Client, reduction: &Reduction) -> TensorBinding {
    tensor_of(client, &reduction.shape, F32, reduction.input()).binding()
}

/// `out`, written by `reduction`, as the check reads it back.
pub fn written_output(out: TensorHandle, reduction: &Reduction) -> Written {
    let host = match reduction.out_element() {
        I32 => HostDataType::I32,
        _ => HostDataType::F32,
    };
    Written {
        name: "output",
        tensor: out,
        host,
    }
}

/// What the arrival counters of `workspace`, on `client`, hold.
pub fn arrivals_of(client: &Client, workspace: ReduceWorkspace) -> Vec<u32> {
    let counters = client
        .read_one(workspace.arrivals)
        .expect("the counters read back");
    u32::from_bytes(&counters).to_vec()
}

/// A buffer of `shape` in f32 on `client`, holding zeros.
pub fn zeros(client: &Client, shape: &[usize]) -> TensorBinding {
    let cells = shape.iter().product();
    tensor_of(client, shape, F32, vec![0.0; cells]).binding()
}

fn tensor_of(
    client: &Client,
    shape: &[usize],
    element: ElemType,
    values: Vec<f32>,
) -> TensorHandle {
    TestInput::builder(client.clone(), Shape::from(shape.to_vec()))
        .dtype(element)
        .custom(values)
        .generate_without_host_data()
}

fn buffer_tensors(
    client: &Client,
    input: TensorBinding,
    out: TensorBinding,
    reduction: &Reduction,
) -> ReduceTensors {
    ReduceTensors::new(
        client,
        input,
        out,
        reduction.axis,
        reduction.operation,
        reduction.elements(),
    )
    .expect("test fixture constructs valid tensors")
    .with_workspace(given_workspace(client, reduction))
}

/// The tensors `R` reduces unbound: `input`'s geometry, stated at the lanes the routine picks for
/// it bound, and `out`.
///
/// # Errors
///
/// Why `R` prepares no such reduction here.
pub fn unbound_tensors<R: ReduceRoutine>(
    client: &Client,
    input: &TensorBinding,
    out: TensorBinding,
    reduction: &Reduction,
) -> Result<ReduceTensors<Geometry>, Decline> {
    let buffers = buffer_tensors(client, input.clone(), out.clone(), reduction);
    let hw = Hardware::from_client(client);
    let (blueprint, _) = R::prepare_first_served(&hw, buffers.problem())?;
    Ok(ReduceTensors::unbound(
        client,
        Geometry::from(input),
        blueprint.lane_count,
        out,
        reduction.axis,
        reduction.operation,
        reduction.elements(),
    )
    .expect("test fixture constructs valid unbound tensors")
    .with_workspace(given_workspace(client, reduction)))
}

/// `input` bound back as the plain buffer it is, at the geometry, spec and lanes the launch
/// derived: its row axes may be merged into one.
pub fn bound_back(mut input: TensorBinding) -> impl FnOnce(Unbound) -> TileTensorLaunch {
    move |bound| {
        input.shape = bound.geometry.shape().iter().copied().collect();
        input.strides = bound.geometry.strides().iter().copied().collect();
        TileTensorLaunch::new(
            input.into_tensor_arg(),
            F32,
            bound.vector_value_count,
            bound.spec,
        )
    }
}

/// `reduction` by `R` launched unbound over `input`, bound back as the buffer it is, into `out`.
///
/// # Errors
///
/// As [`unbound_tensors`].
pub fn launch_unbound<R: ReduceRoutine>(
    client: &Client,
    input: TensorBinding,
    out: TensorBinding,
    reduction: &Reduction,
) -> Result<(), Decline> {
    let tensors = unbound_tensors::<R>(client, &input, out, reduction)?;
    let hw = Hardware::from_client(client);
    let (blueprint, grid) = R::prepare_first_served(&hw, tensors.problem())?;
    R::launch_unbound::<StoredTileOperand>(&tensors, blueprint, grid, bound_back(input))
}

enum ReduceCheckMode {
    Buffers(BufferLaunch),
    Unbound(UnboundLaunch),
    WithIndices(BufferLaunch),
}

/// Launches a reduction (buffers, unbound input, or values+indices) and verifies outputs against
/// the host reference.
pub struct ReduceScopeChecker {
    mode: ReduceCheckMode,
}

impl ReduceScopeChecker {
    pub fn buffers(launch: BufferLaunch) -> Self {
        Self {
            mode: ReduceCheckMode::Buffers(launch),
        }
    }

    pub fn unbound(launch: UnboundLaunch) -> Self {
        Self {
            mode: ReduceCheckMode::Unbound(launch),
        }
    }

    pub fn with_indices(launch: BufferLaunch) -> Self {
        Self {
            mode: ReduceCheckMode::WithIndices(launch),
        }
    }
}

impl ScopeChecker for ReduceScopeChecker {
    type Case = Reduction;

    fn launch(&self, client: &Client, reduction: &Reduction) -> Result<Vec<Written>, Decline> {
        match self.mode {
            ReduceCheckMode::Buffers(launch) => launch_buffers(launch, client, reduction),
            ReduceCheckMode::Unbound(launch) => launch_unbound_mode(launch, client, reduction),
            ReduceCheckMode::WithIndices(launch) => launch_with_indices(launch, client, reduction),
        }
    }

    fn reference(&self, reduction: &Reduction) -> Vec<HostData> {
        match self.mode {
            ReduceCheckMode::Buffers(_) | ReduceCheckMode::Unbound(_) => {
                vec![reference_by_operation(reduction, reduction.operation)]
            }
            ReduceCheckMode::WithIndices(_) => with_indices_reference(reduction),
        }
    }

    fn tolerance(&self, _reduction: &Reduction) -> f32 {
        TOLERANCE
    }
}

fn with_indices_reference(reduction: &Reduction) -> Vec<HostData> {
    let values = match reduction.operation {
        ReduceOperation::ArgMax => ReduceOperation::Max,
        ReduceOperation::ArgMin => ReduceOperation::Min,
        ReduceOperation::ArgTopK { k } => ReduceOperation::TopK { k },
        operation => unreachable!("{operation:?} writes no indices beside its values"),
    };
    [values, reduction.operation]
        .map(|operation| reference_by_operation(reduction, operation))
        .into()
}

fn launch_buffers(
    launch: BufferLaunch,
    client: &Client,
    reduction: &Reduction,
) -> Result<Vec<Written>, Decline> {
    let out = unwritten_output(client, reduction);
    let tensors = buffer_tensors(
        client,
        input_buffer(client, reduction),
        out.clone().binding(),
        reduction,
    );
    launch(&Hardware::from_client(client), &tensors)?;
    Ok(vec![written_output(out, reduction)])
}

fn launch_unbound_mode(
    launch: UnboundLaunch,
    client: &Client,
    reduction: &Reduction,
) -> Result<Vec<Written>, Decline> {
    let out = unwritten_output(client, reduction);
    let input = input_buffer(client, reduction);
    launch(client, input, out.clone().binding(), reduction)?;
    Ok(vec![written_output(out, reduction)])
}

fn launch_with_indices(
    launch: BufferLaunch,
    client: &Client,
    reduction: &Reduction,
) -> Result<Vec<Written>, Decline> {
    let indices = unwritten_output(client, reduction);
    let values = tensor_of(
        client,
        &reduction.out_shape(),
        F32,
        unwritten_cells(reduction),
    );
    let elements = ReduceElements {
        out: F32,
        ..reduction.elements()
    };
    let workspace = ReduceWorkspaceAllocator::allocate(
        client,
        &reduction.shape,
        reduction.axis,
        reduction.operation,
        elements,
        ReduceOutputMode::WithIndices,
    );
    let tensors = ReduceTensors::with_indices(
        client,
        input_buffer(client, reduction),
        values.clone().binding(),
        indices.clone().binding(),
        reduction.axis,
        reduction.operation,
        elements,
        I32,
    )
    .expect("test fixture constructs valid indexed tensors")
    .with_workspace(workspace);
    launch(&Hardware::from_client(client), &tensors)?;
    Ok(vec![
        Written {
            name: "values",
            tensor: values,
            host: HostDataType::F32,
        },
        written_output(indices, reduction),
    ])
}

/// How far a check lets a launch sit from the reference: whole numbers sum exactly, and a mean
/// divides once.
const TOLERANCE: f32 = 1e-6;

fn reference_by_operation(reduction: &Reduction, operation: ReduceOperation) -> HostData {
    let input = HostData::row_major(
        HostDataVec::F32(reduction.input()),
        Shape::from(reduction.shape.clone()),
    );
    ReduceReferenceEvaluator::evaluate(&input, reduction.axis, operation, None)
}

/// A sum whose rows every routine serves.
pub fn sum_of_long_rows() -> Reduction {
    Reduction {
        shape: vec![4, 9000],
        axis: 1,
        operation: ReduceOperation::Sum,
    }
}

/// A sum of one row, which a kernel splits across cubes.
pub fn sum_of_one_long_row() -> Reduction {
    Reduction {
        shape: vec![1, 70_001],
        axis: 1,
        operation: ReduceOperation::Sum,
    }
}

/// `tensors` given a workspace whose every buffer holds one cell, fewer than any row split across
/// cubes is written to.
pub fn given_too_little_scratch(tensors: &ReduceTensors) -> ReduceTensors {
    let one_cell = || tensors.client().empty(size_of::<f32>());
    tensors.with_workspace(ReduceWorkspace {
        partials: one_cell(),
        partial_indices: one_cell(),
        arrivals: one_cell(),
    })
}

/// The problems a host test sweeps: matrices reduced along each axis, from no row to as many
/// values as 32 bits count, dense and strided, by each carrier, given scratch.
pub fn swept_problems() -> Vec<ReduceRoutineProblem> {
    const EXTENT_COUNTS: [usize; 11] = [
        0,
        1,
        3,
        9,
        300,
        4097,
        65_535,
        70_001,
        (1 << 20) + 1,
        (1 << 30) + 1,
        u32::MAX as usize,
    ];
    EXTENT_COUNTS
        .iter()
        .flat_map(|&outer| EXTENT_COUNTS.map(|inner| [outer, inner]))
        .flat_map(|shape| [0, 1].map(|axis| (shape, axis)))
        .flat_map(|(shape, axis)| SWEPT_OPERATIONS.map(|operation| (shape, axis, operation)))
        .filter(|(shape, axis, operation)| {
            let values: u128 = shape.iter().map(|extent| *extent as u128).product();
            values <= u32::MAX as u128 && shape[*axis] >= operation.written_per_row()
        })
        .flat_map(|(shape, axis, operation)| {
            [1, 2].map(|step| swept_problem(shape, axis, operation, step))
        })
        .collect()
}

const SWEPT_OPERATIONS: [ReduceOperation; 5] = [
    ReduceOperation::Sum,
    ReduceOperation::ArgMax,
    ReduceOperation::TopK { k: 3 },
    ReduceOperation::ArgTopK { k: 20 },
    ReduceOperation::ArgTopK { k: 2048 },
];

fn swept_problem(
    shape: [usize; 2],
    axis: usize,
    operation: ReduceOperation,
    step: usize,
) -> ReduceRoutineProblem {
    let [outer, inner] = shape;
    let mut out_shape = shape;
    out_shape[axis] = operation.written_per_row();
    let index = ElemType::UInt(UIntKind::U32);
    let stated = ReduceRoutineProblem::stated(
        &Geometry::new(&[(outer, inner * step), (inner, step)]),
        &Geometry::row_major(&out_shape),
        axis,
        operation,
        ReduceElements::for_operation(operation, F32, Some(index)),
    );
    ReduceRoutineProblem {
        workspace_capacity: Some(ReduceWorkspaceCapacity::UNBOUNDED),
        ..stated
    }
}

/// A test of `$check` on each device a host test sweeps: each kind cubek knows.
macro_rules! on_each_device {
    ($name:ident, $check:expr) => {
        on_each_device!(@devices $name, $check, [
            strix_halo: cubek_std::devices::strix_halo(),
            wgpu_no_subgroups: cubek_std::devices::wgpu_no_subgroups(),
            rdna_range: cubek_std::devices::rdna_range(),
            cdna_wave64: cubek_std::devices::cdna_wave64(),
            m2_pro: cubek_std::devices::m2_pro(),
            h100: cubek_std::devices::h100(),
            rtx_pro_6000: cubek_std::devices::rtx_pro_6000(),
            cpu_12: cubek_std::devices::cpu_12(),
        ]);
    };
    (@devices $name:ident, $check:expr, [$($device:ident: $hw:expr),* $(,)?]) => {
        mod $name {
            use super::*;

            $(
                #[test]
                fn $device() {
                    $check(&$hw);
                }
            )*
        }
    };
}

/// A test that `$routine` prepares four row axes, more than a launch grid has: every row axis is
/// one [`BATCH`](crate::kernels::BATCH).
macro_rules! prepares_more_row_axes_than_the_grid_holds {
    ($routine:ty) => {
        #[test]
        fn prepares_more_row_axes_than_the_grid_holds() {
            let hw = cubek_std::devices::m2_pro();
            let operation = cubek_microkernel::reduce::ReduceOperation::ArgMax;
            let problem = ReduceRoutineProblem {
                workspace_capacity: Some($crate::kernels::ReduceWorkspaceCapacity::UNBOUNDED),
                ..ReduceRoutineProblem::dense(&[2, 2, 2, 2, 64], 4, operation)
            };
            let settings = <$routine>::settings(&hw)[0];
            let prepared = <$routine>::prepare(&hw, &problem, &settings).map(|_| ());
            assert!(prepared.is_ok(), "{prepared:?}");
        }
    };
}

/// A test that `$routine`, which reads a Feature, declines a sum on a device lacking every one, as
/// a launch it does not serve, not a broken one.
macro_rules! declines_lacking_every_feature {
    ($routine:ty) => {
        #[test]
        fn declines_lacking_every_feature() {
            let prepared = $crate::kernels::testing::prepared_lacking_every_feature::<$routine>();
            assert!(
                matches!(&prepared, Err(decline) if !decline.is_broken()),
                "{prepared:?}"
            );
        }
    };
}

/// A test that `$routine`, which reads no Feature, prepares a sum on a device lacking every one.
macro_rules! prepares_lacking_every_feature {
    ($routine:ty) => {
        #[test]
        fn prepares_lacking_every_feature() {
            let prepared = $crate::kernels::testing::prepared_lacking_every_feature::<$routine>();
            assert!(prepared.is_ok(), "{prepared:?}");
        }
    };
}

/// Whether `R`'s first setting prepares a sum on a device lacking every Feature.
pub fn prepared_lacking_every_feature<R: Routine<Problem = ReduceRoutineProblem>>()
-> Result<(), Decline> {
    const ROW_COUNT: usize = 4;
    const ROW_VALUE_COUNT: usize = 4096;
    const REDUCE_AXIS: usize = 1;
    let hw = devices::lacking_every_feature(devices::m2_pro());
    let problem = ReduceRoutineProblem {
        workspace_capacity: Some(ReduceWorkspaceCapacity::UNBOUNDED),
        ..ReduceRoutineProblem::dense(
            &[ROW_COUNT, ROW_VALUE_COUNT],
            REDUCE_AXIS,
            ReduceOperation::Sum,
        )
    };
    R::prepare(&hw, &problem, &R::settings(&hw)[0]).map(|_| ())
}

/// A test that `$routine`'s first setting is named `$name`, which the tuning cache keys it by.
macro_rules! names_its_setting {
    ($routine:ty, $name:expr) => {
        #[test]
        fn names_its_setting() {
            let setting = <$routine>::settings(&cubek_std::devices::m2_pro())[0];
            assert_eq!(setting.to_string(), $name);
        }
    };
}

/// A test that `$routine` populates both microkernel `work` and `staging` on its estimate.
macro_rules! estimates_its_microkernel {
    ($routine:ty, $item:expr) => {
        #[test]
        fn estimates_its_microkernel() {
            let hw = cubek_std::devices::m2_pro();
            let problem = ReduceRoutineProblem {
                workspace_capacity: Some($crate::kernels::ReduceWorkspaceCapacity::UNBOUNDED),
                ..ReduceRoutineProblem::dense(
                    &[4, 4096],
                    1,
                    cubek_microkernel::reduce::ReduceOperation::Sum,
                )
            };
            let (blueprint, grid) = <$routine>::prepare_first_served(&hw, &problem)
                .expect("an M2 Pro runs every routine");
            let mut expected = KernelEstimate::from(&grid);
            blueprint
                .microkernel
                .estimate(&$item(&problem), &(), grid.planes(), &mut expected);
            let mut estimate = KernelEstimate::from(&grid);
            <$routine>::estimate(&problem, &blueprint, &grid, &mut estimate);
            assert_eq!(estimate.work, expected.work);
            assert!(estimate.staging.is_some(), "estimate must populate staging");
        }
    };
}

/// A test for each `name: operation`, each one launch by `$launch` of `$shape` reduced along
/// `$axis`, checked by `$mode`.
macro_rules! reduction_tests {
    (
        $mode:ident,
        $launch:expr,
        $shape:expr,
        $axis:expr,
        [$($name:ident: $operation:expr),* $(,)?]
    ) => {
        $(
            #[test]
            fn $name() {
                use cubek_microkernel::reduce::ReduceOperation;
                use cubek_test_utils::ScopeChecker;
                $crate::kernels::testing::ReduceScopeChecker::$mode($launch).check([
                    $crate::kernels::testing::Reduction {
                        shape: $shape.to_vec(),
                        axis: $axis,
                        operation: $operation,
                    },
                ]);
            }
        )*
    };
}

macro_rules! every_operation {
    ($launch:expr, $shape:expr, $axis:expr) => {
        every_operation!($launch, $shape, $axis, rows_shorter_than_three);
        reduction_tests!(buffers, $launch, $shape, $axis, [
            top_3: ReduceOperation::TopK { k: 3 },
            arg_top_3: ReduceOperation::ArgTopK { k: 3 },
        ]);
    };
    ($launch:expr, $shape:expr, $axis:expr, rows_shorter_than_three) => {
        reduction_tests!(buffers, $launch, $shape, $axis, [
            sum: ReduceOperation::Sum,
            prod: ReduceOperation::Prod,
            mean: ReduceOperation::Mean,
            max: ReduceOperation::Max,
            min: ReduceOperation::Min,
            max_abs: ReduceOperation::MaxAbs,
            any: ReduceOperation::Any,
            all: ReduceOperation::All,
            arg_max: ReduceOperation::ArgMax,
            arg_min: ReduceOperation::ArgMin,
            top_1: ReduceOperation::TopK { k: 1 },
            arg_top_1: ReduceOperation::ArgTopK { k: 1 },
        ]);
    };
}

macro_rules! unbound_operations {
    ($launch:expr, $shape:expr, $axis:expr) => {
        reduction_tests!(
            unbound,
            $launch,
            $shape,
            $axis,
            [
                sum: ReduceOperation::Sum,
                max: ReduceOperation::Max,
                mean: ReduceOperation::Mean,
                arg_max: ReduceOperation::ArgMax,
            ]
        );
    };
}

macro_rules! reduces_with_indices {
    ($launch:expr) => {
        mod with_indices {
            use super::*;

            mod along_the_contiguous_dim {
                use super::*;
                reduction_tests!(with_indices, $launch, [2, 5, 300], 2, [
                    max: ReduceOperation::ArgMax,
                    top_3: ReduceOperation::ArgTopK { k: 3 },
                ]);
            }

            mod across_the_middle_dim {
                use super::*;
                reduction_tests!(with_indices, $launch, [2, 5, 300], 1, [
                    max: ReduceOperation::ArgMax,
                    top_3: ReduceOperation::ArgTopK { k: 3 },
                ]);
            }
        }
    };
}

macro_rules! reduces_each_dim {
    ($launch:expr, $unbound:expr) => {
        mod along_the_contiguous_dim {
            use super::*;
            every_operation!($launch, [2, 5, 300], 2);
        }

        mod across_the_middle_dim {
            use super::*;
            every_operation!($launch, [2, 5, 300], 1);
        }

        mod across_a_long_middle_dim {
            use super::*;
            every_operation!($launch, [3, 1001, 36], 1);
        }

        mod across_the_outer_dim {
            use super::*;
            every_operation!($launch, [2, 5, 300], 0, rows_shorter_than_three);
        }

        mod unbound {
            mod along_the_contiguous_dim {
                use super::super::*;
                unbound_operations!($unbound, [2, 5, 300], 2);
            }

            mod across_the_middle_dim {
                use super::super::*;
                unbound_operations!($unbound, [2, 5, 300], 1);
            }
        }
    };
}

macro_rules! reduces_more_row_axes_than_the_grid_has {
    ($launch:expr) => {
        mod more_row_axes_around_the_reduced_one {
            use super::*;
            reduction_tests!(
                buffers,
                $launch,
                [2, 3, 2, 2, 64],
                2,
                [
                    sum: ReduceOperation::Sum,
                    mean: ReduceOperation::Mean,
                    arg_max: ReduceOperation::ArgMax,
                ]
            );
        }

        mod more_row_axes_before_the_reduced_one {
            use super::*;
            reduction_tests!(
                buffers,
                $launch,
                [2, 3, 2, 2, 64],
                4,
                [
                    sum: ReduceOperation::Sum,
                    mean: ReduceOperation::Mean,
                    arg_max: ReduceOperation::ArgMax,
                ]
            );
        }
    };
}

macro_rules! strategy_reduces_each_problem {
    ($launch:expr) => {
        mod many_short_rows {
            use super::*;
            strategy_operations!($launch, [96, 7, 300], 2);
        }

        mod one_long_row {
            use super::*;
            strategy_operations!($launch, [1, 1, 9000], 2);
        }

        mod rows_across_the_contiguous_dim {
            use super::*;
            strategy_operations!($launch, [3, 2100, 5], 1);
        }
    };
}

macro_rules! strategy_operations {
    ($launch:expr, $shape:expr, $axis:expr) => {
        reduction_tests!(buffers, $launch, $shape, $axis, [
            sum: ReduceOperation::Sum,
            mean: ReduceOperation::Mean,
            arg_max: ReduceOperation::ArgMax,
            top_3: ReduceOperation::TopK { k: 3 },
        ]);
    };
}
