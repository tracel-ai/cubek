//! Component test for [`PlaneCopyCastMicrokernel`]: casts 1 or 2 `f32` tiles into target-dtype
//! tiles across planes without launching idle group planes.

use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{
    Dimension, Launcher, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch,
};
use cubecl::zspace::shape;
use cubecl::{self as cubecl, cube};
use cubek_microkernel::map::plane::{
    PlaneCopyCastMicrokernel, PlaneCopyCastMicrokernelSettings, PlaneCopyCastWorkItem,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

const B: Dimension = Dimension(0);
const ROW: Dimension = Dimension(1);
const COL0: Dimension = Dimension(2);
const COL1: Dimension = Dimension(3);

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);

/// Launches [`PlaneCopyCastMicrokernel::copy_cast`] over 1 or 2 tile pairs.
///
/// # Operands
///
/// - `src0` `[b, row, col0]`: primary source tile, read.
/// - `dst0` `[b, row, col0]`: primary destination tile, written.
/// - `src1` `[b, row, col1]`: optional paired source tile, read when present.
/// - `dst1` `[b, row, col1]`: optional paired destination tile, written when present.
/// - `partitioning`: test partitioning of the problem space.
#[cube(launch_unchecked)]
fn plane_copy_cast_kernel(
    src0: &TileTensor<'_>,
    dst0: &mut TileTensor<'_>,
    src1: ComptimeOption<&TileTensor<'static>>,
    dst1: ComptimeOption<&mut TileTensor<'static>>,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneCopyCastMicrokernel,
) {
    let s0 = src0.tile(&partitioning);
    let d0 = dst0.tile_mut(&partitioning);
    let s1 = src1.map(|t| t.tile(&partitioning));
    let d1 = dst1.map(|t| t.tile_mut(&partitioning));
    for plane in &partitioning {
        microkernel.runtime().copy_cast(&plane, &s0, &d0, &s1, &d1);
    }
}

struct PlaneCopyCastChecker {
    hw: Hardware,
}

#[derive(Debug, Clone, Copy)]
struct PlaneCopyCastCase {
    dst_elem: ElemType,
    rows: usize,
    col0: usize,
    col1: Option<usize>,
}

impl PlaneCopyCastChecker {
    fn values(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 29 + seed) % 31) as f32) / 4.0 - 3.75)
            .collect()
    }
}

impl ScopeChecker for PlaneCopyCastChecker {
    type Case = PlaneCopyCastCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let item = PlaneCopyCastWorkItem {
            row_dim: ROW,
            col0_dim: COL0,
            col0_extent_count: case.col0,
            col1: case.col1.map(|c1| (COL1, c1)),
        };
        let settings = PlaneCopyCastMicrokernelSettings {
            row_count: NonZeroUsize::new(8).expect("non-zero"),
        };
        let microkernel = PlaneCopyCastMicrokernel::best(&self.hw, &item, &settings)?;
        let plane_width = self.hw.dispatch_plane_size();
        let space = match case.col1 {
            Some(c1) => Space::new(&[(B, 1), (ROW, case.rows), (COL0, case.col0), (COL1, c1)]),
            None => Space::new(&[(B, 1), (ROW, case.rows), (COL0, case.col0)]),
        };
        let partitioning = Partitioning::new(
            space.clone(),
            microkernel
                .tiling(&item)
                .launch_planes(&[ROW, B], PlaneOrder::new(&[(ROW, 1)], CubeOrder::RowMajor))
                .build(),
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(plane_width),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;

        let tensor = |values: Vec<f32>, shape, element| {
            TestInput::builder(client.clone(), shape)
                .dtype(element)
                .custom(values)
                .generate_without_host_data()
        };
        let src0 = tensor(
            Self::values(case.rows * case.col0, 1),
            shape![1, case.rows, case.col0],
            F32,
        );
        let dst0 = tensor(
            vec![-9.0; case.rows * case.col0],
            shape![1, case.rows, case.col0],
            case.dst_elem,
        );
        let bound = |arg, element, dimensions: &[_]| {
            TileTensorLaunch::new(arg, element, 1, TileSpec::direct(dimensions))
        };

        let mut written = vec![Written {
            name: "dst0",
            tensor: dst0.clone(),
            host: HostDataType::F32,
        }];

        let (src1_arg, dst1_arg) = match case.col1 {
            Some(c1) => {
                let src1 = tensor(
                    Self::values(case.rows * c1, 13),
                    shape![1, case.rows, c1],
                    F32,
                );
                let dst1 = tensor(
                    vec![-9.0; case.rows * c1],
                    shape![1, case.rows, c1],
                    case.dst_elem,
                );
                written.push(Written {
                    name: "dst1",
                    tensor: dst1.clone(),
                    host: HostDataType::F32,
                });
                (
                    ComptimeOptionArgs::Some(bound(
                        src1.binding().into_tensor_arg(),
                        F32,
                        &[B, ROW, COL1],
                    )),
                    ComptimeOptionArgs::Some(bound(
                        dst1.binding().into_tensor_arg(),
                        case.dst_elem,
                        &[B, ROW, COL1],
                    )),
                )
            }
            None => (ComptimeOptionArgs::None, ComptimeOptionArgs::None),
        };

        // SAFETY: every operand is bound through the launcher at the problem's extents, and the
        // kernel indexes no buffer except through its tiles.
        unsafe {
            plane_copy_cast_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                bound(src0.binding().into_tensor_arg(), F32, &[B, ROW, COL0]),
                bound(
                    dst0.binding().into_tensor_arg(),
                    case.dst_elem,
                    &[B, ROW, COL0],
                ),
                src1_arg,
                dst1_arg,
                launcher.partitioning_arg(),
                microkernel,
            );
        }
        Ok(written)
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let mut out = vec![HostData::row_major(
            HostDataVec::F32(Self::values(case.rows * case.col0, 1)),
            shape![1, case.rows, case.col0],
        )];
        if let Some(c1) = case.col1 {
            out.push(HostData::row_major(
                HostDataVec::F32(Self::values(case.rows * c1, 13)),
                shape![1, case.rows, c1],
            ));
        }
        out
    }

    fn tolerance(&self, _case: &Self::Case) -> f32 {
        1e-5
    }
}

#[test]
fn plane_copy_cast_single_and_paired_match_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let cases = vec![
        PlaneCopyCastCase {
            dst_elem: F16,
            rows: 13,
            col0: 24,
            col1: None,
        },
        PlaneCopyCastCase {
            dst_elem: F32,
            rows: 19,
            col0: 32,
            col1: Some(48),
        },
        PlaneCopyCastCase {
            dst_elem: F16,
            rows: 11,
            col0: 16,
            col1: Some(20),
        },
    ];
    PlaneCopyCastChecker { hw }.check(cases);
}
