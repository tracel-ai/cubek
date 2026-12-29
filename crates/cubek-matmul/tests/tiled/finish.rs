//! The count of units reaching [`ServedDestination::finish`] is the units each routine launches: a
//! destination that counts them is launched through every routine whose launch reaches it.

use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
use cubecl::prelude::*;
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubecl::tile::launch::{
    Bound, Destination, DestinationLaunch, Output, ServedDestination, ServedDestinationExpand,
    StoredTileOperand,
};
use cubecl::tile::{Dimension, Partitioning, Region, Tile};
use cubecl::zspace::shape;
use cubek_compose::{HypercubeMergeArgs, KernelOperandsLaunch, LaunchOperands};
use cubek_matmul::Matmul;
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutineSettings, CubeStagedFillerMatmulRoutineSettings,
    CubeStagedIntegerMatmulRoutineSettings, CubeStagedMatmulRoutineSettings,
    CubeStagedRegistersMatmulRoutineSettings, CubeStagedWgmmaMatmulRoutineSettings,
    HypercubeLastArrivalMatmulRoutineSettings, MatmulPrepared, MatmulRoutineSettings,
    MatmulTensors, MatmulWorkspace, PlaneShuffleMatmulRoutineSettings,
    UnitRegistersMatmulRoutineSettings, UnitWholeKMatmulRoutineSettings,
    tensor::{PlainTensor, StoredTensor},
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::scope::Scope;
use cubek_test_utils::{StridedLayout, TestInput, TestOutcome, ValidationResult};

use crate::tiled::uses_workspace;

/// The buffered output, and the units that reached [`ServedDestination::finish`].
struct Counted;

#[derive(CubeType, CubeLaunch)]
struct CountedArg<'a, E: Numeric> {
    out: Output<'a, E>,
    units: &'a [Atomic<u32>],
}

#[cube]
impl Destination for Counted {
    type Arg<E: Numeric> = CountedArg<'static, E>;
    type Served<E: Numeric> = CountedServed;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> CountedServed {
        CountedServed {
            tile: arg.out.tile_mut(partitioning),
            units: arg.units,
        }
    }
}

/// [`Counted`] as served to the kernel: the output tile, and the counter `finish` bumps.
#[derive(CubeType)]
struct CountedServed {
    tile: Tile,
    units: &'static [Atomic<u32>],
}

#[cube]
impl ServedDestination for CountedServed {
    type Opened = Tile;

    fn tile(&self) -> Tile {
        self.tile.clone()
    }

    fn open(&self, _owner: &Region, _sum: &Tile) -> Tile {
        self.tile.clone()
    }

    fn finish(&self) {
        self.units[0].fetch_add(1);
    }
}

struct CountedOperand {
    out: Bound,
    units: BufferArg,
}

impl DestinationLaunch for Counted {
    type Operand = CountedOperand;

    fn arg<E: Numeric>(operand: CountedOperand) -> CountedArgLaunch<'static, E> {
        CountedArgLaunch::new(operand.out.output(), operand.units)
    }
}

/// The inputs of a product of `[rows, 64] x [64, 32]`.
enum Inputs {
    /// Floats, the rhs laid so.
    Float(StridedLayout),
    /// 8-bit integers under a scale a block of 32 of `k`.
    Integer,
}

/// Many rows for the routines that tile them, of floats and of 8-bit integers for the one that
/// multiplies nothing else, and for the ones that hold at most eight rows whole and sum a float rhs
/// in cols, four against a col rhs.
const MANY_ROWS: (usize, Inputs) = (32, Inputs::Float(StridedLayout::RowMajor));
const MANY_INTEGER_ROWS: (usize, Inputs) = (32, Inputs::Integer);
const FEW_ROWS: (usize, Inputs) = (4, Inputs::Float(StridedLayout::ColMajor));

impl Inputs {
    /// Both inputs on `client`'s device, all zeros.
    fn zeros(self, client: &Client, rows: usize) -> [StoredTensor; 2] {
        match self {
            Self::Float(rhs) => [
                StoredTensor::plain(zeros(client, [rows, 64], StridedLayout::RowMajor, F32)),
                StoredTensor::plain(zeros(client, [64, 32], rhs, F32)),
            ],
            Self::Integer => [
                Self::integers(
                    client,
                    QuantStore::PackedU32(0),
                    &[32],
                    [(M, rows), (K, 64)],
                ),
                Self::integers(
                    client,
                    QuantStore::PackedU32(1),
                    &[32, 1],
                    [(K, 64), (N, 32)],
                ),
            ],
        }
    }

    /// A matrix over `dimensions`, its words and its blocks along `K`.
    fn integers(
        client: &Client,
        store: QuantStore,
        block: &[u8],
        dimensions: [(Dimension, usize); 2],
    ) -> StoredTensor {
        let rows = dimensions
            .iter()
            .find(|(dimension, _)| *dimension != K)
            .map(|&(_, rows)| rows)
            .expect("a matrix has rows beside K");
        let row_major =
            |lines, element| zeros(client, [rows, lines], StridedLayout::RowMajor, element);
        StoredTensor::new(
            row_major(64 / 4, ElemType::UInt(UIntKind::U32)),
            row_major(64 / 32, ElemType::Float(FloatKind::F16)),
            None,
            QuantScheme::new(QuantValue::Q8S, store)
                .with_levels([BlockScale::per_block(block, ScaleDtype::F16)]),
            K,
            None,
            dimensions,
        )
    }
}

const F32: ElemType = ElemType::Float(FloatKind::F32);

/// `dims` zeros of `element`, laid as `layout` says.
fn zeros(
    client: &Client,
    dims: [usize; 2],
    layout: StridedLayout,
    element: ElemType,
) -> PlainTensor {
    let tensor = TestInput::builder(client.clone(), shape![dims[0], dims[1]])
        .dtype(element)
        .layout(layout)
        .zeros()
        .generate_without_host_data();
    PlainTensor::from_handle(tensor)
}

/// Launch the first served setting of `settings` on `product` through [`Counted`], asserting every
/// unit it launched reached `finish`. A routine declining the product is the error, named.
fn finishes(
    name: &str,
    settings: Vec<MatmulRoutineSettings>,
    (rows, inputs): (usize, Inputs),
) -> Result<(), String> {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let Some(&first) = settings.first() else {
        return Err(format!("{name}: no setting listed"));
    };
    let [lhs, rhs] = inputs.zeros(&client, rows);
    let out = zeros(&client, [rows, 32], StridedLayout::RowMajor, F32);
    let tensors = MatmulTensors::writing_into(&client, lhs, rhs, out, first.rows_kind())
        .expect("dense operands bind");
    let tensors = if uses_workspace(first) {
        match Matmul::workspace_bytes_for_problem(&hw, &tensors.problem()) {
            Some(bytes) => tensors.with_workspace(MatmulWorkspace::allocate(&client, bytes)),
            None => tensors,
        }
    } else {
        tensors
    };
    let problem = tensors.problem();
    let mut last_decline = String::from("no setting listed");
    let mut prepared = None;
    for setting in settings {
        match MatmulPrepared::prepare(&hw, &problem, setting) {
            Ok(p) => {
                prepared = Some(p);
                break;
            }
            Err(why) => last_decline = why.to_string(),
        }
    }
    let prepared = prepared.ok_or_else(|| format!("{name}: {last_decline}"))?;
    let launch = prepared.prepared_launch();
    let CubeCount::Static(x, y, z) = launch.grid().launch.cube_count.clone() else {
        panic!("a prepared grid is static");
    };
    let units = x * y * z * launch.grid().launch.units_per_cube();

    let counter = client.create_from_slice(u32::as_bytes(&[0]));
    let binding = tensors
        .bind_prepared(launch)
        .expect("the counted product binds as it prepared");
    let meta = launch.contract_meta().expect("contract meta present");
    let counted = CountedOperand {
        out: binding.out,
        // SAFETY: one `u32` the kernel only adds into.
        units: unsafe { BufferArg::from_raw_parts(counter.clone(), 1) },
    };
    let operands = LaunchOperands {
        partitioning: binding.launcher.partitioning_arg(),
        operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
        elements: meta.kernel_elements,
        output_width_count: launch.width(),
    };
    if launch.blueprint().scope() == Scope::Hypercube {
        let merge = tensors
            .bind_last_arrival_prepared(launch, &binding.launcher)
            .expect("hypercube merge binds as prepared");
        let arrivals = merge.arrivals.into_zeroed_arg(&client);
        launch
            .execute_hypercube::<Counted, StoredTileOperand>(
                &client,
                operands,
                None,
                counted,
                HypercubeMergeArgs {
                    aux_out0: None,
                    aux_out1: None,
                    slots: Some(merge.slots.arg()),
                    arrivals: Some(arrivals),
                    raw_outputs: None,
                },
                None,
            )
            .expect("counted hypercube launch succeeds");
    } else {
        launch
            .execute::<Counted>(&client, operands, counted, None)
            .expect("counted launch succeeds");
    }

    let finished = u32::from_bytes(&client.read_one_unchecked(counter))[0];
    assert_eq!(finished, units, "{name}: units that reached finish");
    Ok(())
}

#[test]
fn every_routine_finishes_every_unit() {
    let client = cubecl::test_device().client();
    let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
    if !client
        .properties()
        .atomic_type_usage(u32_atomic)
        .contains(AtomicUsage::Add)
    {
        let reason = "device has no u32 atomic add".to_string();
        TestOutcome::Validated(ValidationResult::Skipped(reason)).enforce();
        return;
    }
    let hw = Hardware::from_client(&client);
    let list = |v: Vec<MatmulRoutineSettings>| v;
    let launched = [
        finishes(
            "UnitRegisters",
            list(
                UnitRegistersMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
            MANY_ROWS,
        ),
        finishes(
            "UnitWholeK",
            list(
                UnitWholeKMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
            FEW_ROWS,
        ),
        finishes(
            "PlaneShuffle",
            list(
                PlaneShuffleMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
            FEW_ROWS,
        ),
        finishes(
            "CubeShuffle",
            list(
                CubeShuffleMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
            FEW_ROWS,
        ),
        finishes(
            "CubeStaged",
            list(
                CubeStagedMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
            MANY_ROWS,
        ),
        finishes(
            "CubeStagedFiller",
            list(
                CubeStagedFillerMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
            MANY_ROWS,
        ),
        finishes(
            "CubeStagedWgmma",
            list(
                CubeStagedWgmmaMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
            MANY_ROWS,
        ),
        finishes(
            "CubeStagedRegisters",
            list(
                CubeStagedRegistersMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
            MANY_ROWS,
        ),
        finishes(
            "CubeStagedInteger",
            list(
                CubeStagedIntegerMatmulRoutineSettings::packed_list(&hw)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
            MANY_INTEGER_ROWS,
        ),
        finishes(
            "HypercubeLastArrival",
            list(
                HypercubeLastArrivalMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            ),
            MANY_ROWS,
        ),
    ];
    assert!(
        launched[0].is_ok(),
        "unit registers serves any product on any device"
    );
    let declined: Vec<_> = launched.into_iter().filter_map(Result::err).collect();
    if !declined.is_empty() {
        let reason = format!("declined: {}", declined.join(", "));
        TestOutcome::Validated(ValidationResult::Skipped(reason)).enforce();
    }
}
