//! End-to-end `MatmulRegion` integration test: preparing and dispatching a region-handoff matmul
//! with a minimal `DestinationLaunch` sink, skipping cleanly on devices without TMA or block-scaled
//! support and failing on `Decline::Broken`.

use cubecl::{
    features::AtomicUsage,
    ir::{ElemType, FloatKind, Type, UIntKind},
    prelude::*,
    tile::{
        Partitioning, Region, Tile, TileTensor, TileTensorLaunch,
        launch::{Destination, DestinationLaunch, ServedDestination, ServedDestinationExpand},
    },
    zspace::shape,
};
use cubek_matmul::{
    MatmulRegion, MatmulRegionBinding, MatmulRegionSpec, MatmulRegionStrategy, MatmulTensors,
    kernels::tensor::PlainTensor,
    tiled::storage::{StoredValues, stored_tile, tile_words},
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_std::{
    Hardware,
    layout::{ColumnRoles, tile_order},
    matmul_dimensions::{K, N},
};
use cubek_test_utils::{TestOutcome, ValidationResult};

use crate::tiled::packed::{PackedFormat, PackedSlabs, PackedSlabsSpec};

struct RegionCounter;

#[derive(CubeType, CubeLaunch)]
struct RegionCounterArg {
    half: TileTensor<'static>,
    units: &'static [Atomic<u32>],
}

#[cube]
impl Destination for RegionCounter {
    type Arg<E: Numeric> = RegionCounterArg;
    type Served<E: Numeric> = RegionCounterServed;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> RegionCounterServed {
        RegionCounterServed {
            tile: arg.half.tile_mut(partitioning),
            units: arg.units,
        }
    }
}

#[derive(CubeType)]
struct RegionCounterServed {
    tile: Tile,
    units: &'static [Atomic<u32>],
}

#[cube]
impl ServedDestination for RegionCounterServed {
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

struct RegionCounterOperand {
    half: TileTensorLaunch,
    units: BufferArg,
}

impl DestinationLaunch for RegionCounter {
    type Operand = RegionCounterOperand;

    fn arg<E: Numeric>(operand: RegionCounterOperand) -> RegionCounterArgLaunch {
        RegionCounterArgLaunch::new(operand.half, operand.units)
    }
}

#[test]
fn matmul_region_prepares_and_dispatches_or_skips() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let f16 = ElemType::Float(FloatKind::F16);

    let Some(tile) = stored_tile(
        &hw,
        MatmulOperand::Rhs,
        StoredValues::Packed(tile_order::nvfp4_scheme()),
        f16,
    ) else {
        TestOutcome::Validated(ValidationResult::Skipped(
            "device does not store an NVFP4 weight in tiles".into(),
        ))
        .enforce();
        return;
    };

    let (rows, k, n) = (37, 256, 128);
    let lhs = PackedSlabs::new(
        &client,
        PackedSlabsSpec {
            format: PackedFormat::Nvfp4,
            operand: MatmulOperand::Lhs,
            slabs: 1,
            rows,
            k,
            seed: 1,
        },
    )
    .matrix();
    let rhs = PackedSlabs::new(
        &client,
        PackedSlabsSpec {
            format: PackedFormat::Nvfp4,
            operand: MatmulOperand::Rhs,
            slabs: 1,
            rows: n,
            k,
            seed: 2,
        },
    )
    .in_tile_order_as(
        &client,
        tile_words(&hw),
        (tile.extent(K), tile.extent(N)),
        ColumnRoles::Pairs,
    );
    let (_, half) = PlainTensor::empty_contiguous(&client, shape![rows, n / 2], f16);

    let tensors = match MatmulTensors::for_region(&client, lhs, rhs, ColumnRoles::Pairs, half) {
        Ok(tensors) => tensors,
        Err(decline) if decline.is_broken() => panic!("for_region broken: {decline}"),
        Err(decline) => {
            TestOutcome::Validated(ValidationResult::Skipped(format!(
                "for_region declined: {decline}"
            )))
            .enforce();
            return;
        }
    };

    let spec = MatmulRegionSpec::default();
    let region = MatmulRegion::new(MatmulRegionStrategy::Heuristic);
    let prepared = match region.prepare(&hw, &tensors.problem(), spec) {
        Ok(prepared) => prepared,
        Err(decline) if decline.is_broken() => panic!("MatmulRegion::prepare broken: {decline}"),
        Err(decline) => {
            TestOutcome::Validated(ValidationResult::Skipped(format!(
                "MatmulRegion::prepare declined: {decline}"
            )))
            .enforce();
            return;
        }
    };

    assert!(prepared.cube_box_row_count() > 0);
    assert!(prepared.cube_box_col_count() > 0);
    let _estimate = prepared.estimate(&tensors.problem(), spec);

    let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
    if !client
        .properties()
        .atomic_type_usage(u32_atomic)
        .contains(AtomicUsage::Add)
    {
        TestOutcome::Validated(ValidationResult::Skipped(
            "device has no u32 atomic add".into(),
        ))
        .enforce();
        return;
    }

    let CubeCount::Static(x, y, z) = prepared.grid().launch.cube_count.clone() else {
        panic!("prepared grid is static");
    };
    let expected_units = x * y * z * prepared.grid().launch.units_per_cube();
    let counter = client.create_from_slice(u32::as_bytes(&[0]));
    let counter_clone = counter.clone();

    match prepared.dispatch::<RegionCounter>(&tensors, |binding: MatmulRegionBinding| {
        RegionCounterOperand {
            half: binding.half.expect("for_region binds half"),
            // SAFETY: one `u32` the kernel only adds into.
            units: unsafe { BufferArg::from_raw_parts(counter_clone, 1) },
        }
    }) {
        Ok(()) => {
            let finished = u32::from_bytes(&client.read_one_unchecked(counter))[0];
            assert_eq!(finished, expected_units, "units reaching region finish");
        }
        Err(decline) if decline.is_broken() => panic!("MatmulRegion::dispatch broken: {decline}"),
        Err(decline) => {
            TestOutcome::Validated(ValidationResult::Skipped(format!(
                "MatmulRegion::dispatch declined: {decline}"
            )))
            .enforce();
        }
    }
}

#[test]
fn matmul_region_serves_shifted_mxfp8_and_declines_uncertified() {
    use crate::matmul::skip_unless_matrix_instruction;
    use crate::tiled::RoutineProduct;
    use crate::tiled::packed::fp8::{Fp8Layout, Fp8Rows};
    use crate::tiled::packed::{PackedProduct, Stored};
    use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernel;
    use cubek_std::layout::tile_order::TileWords;
    use cubek_test_utils::{HostData, HostDataType, assert_equals_approx};

    if skip_unless_matrix_instruction() {
        return;
    }
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
    assert!(
        client
            .properties()
            .atomic_type_usage(u32_atomic)
            .contains(AtomicUsage::Add),
        "device with matrix instructions must support u32 atomic add"
    );

    let (rows, k, n) = (128, 512, 128);
    let bf16_elem = ElemType::Float(FloatKind::BF16);
    let lhs = Fp8Rows::of([rows, k]).stored(&client, Fp8Layout::Rows);
    let rhs = PackedSlabs::new(
        &client,
        PackedSlabsSpec {
            format: PackedFormat::Mxfp8SpreadWithinBound,
            operand: MatmulOperand::Rhs,
            slabs: 1,
            rows: n,
            k,
            seed: 5,
        },
    )
    .in_tile_order_as(&client, TileWords::RowByRow, (128, 8), ColumnRoles::Single);

    let (half_handle, half) = PlainTensor::empty_contiguous(&client, shape![rows, n], bf16_elem);
    let uncertified = MatmulTensors::for_region(
        &client,
        lhs.clone(),
        rhs.clone().with_max_block_scale_exp(None),
        ColumnRoles::Single,
        half.clone(),
    )
    .expect("uncertified mxfp8 region tensors admit");
    let region = MatmulRegion::new(MatmulRegionStrategy::Heuristic);
    let spec = MatmulRegionSpec::default();
    assert_eq!(
        region.prepare(&hw, &uncertified.problem(), spec).err(),
        Some(CubeStagedMatmulMicrokernel::UNSHIFTED_FP8_SCALES),
        "uncertified mxfp8 region must decline in prepare"
    );

    let tensors = MatmulTensors::for_region(&client, lhs, rhs, ColumnRoles::Single, half)
        .expect("certified mxfp8 region tensors admit");
    let prepared = region
        .prepare(&hw, &tensors.problem(), spec)
        .expect("certified mxfp8 region prepares");
    let CubeCount::Static(x, y, z) = prepared.grid().launch.cube_count.clone() else {
        panic!("prepared grid is static");
    };
    let expected_units = x * y * z * prepared.grid().launch.units_per_cube();
    let counter = client.create_from_slice(u32::as_bytes(&[0]));
    let counter_clone = counter.clone();

    prepared
        .dispatch::<RegionCounter>(&tensors, |binding: MatmulRegionBinding| {
            RegionCounterOperand {
                half: binding.half.expect("for_region binds half"),
                // SAFETY: one `u32` the kernel only adds into.
                units: unsafe { BufferArg::from_raw_parts(counter_clone, 1) },
            }
        })
        .expect("certified mxfp8 region dispatches cleanly");

    let finished = u32::from_bytes(&client.read_one_unchecked(counter))[0];
    assert_eq!(finished, expected_units, "units reaching region finish");

    let actual = HostData::from_tensor_handle(&client, half_handle, HostDataType::F32);
    let expected = PackedProduct::of(
        Stored::Fp8Rows {
            layout: Fp8Layout::Rows,
        },
        Stored::Packed {
            format: PackedFormat::Mxfp8SpreadWithinBound,
            seed: 5,
        },
    )
    .m(rows)
    .n(n)
    .k(k)
    .reference();
    TestOutcome::Validated(assert_equals_approx(&actual, &expected, 1e-2)).enforce();
}
