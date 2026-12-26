//! Component tests for procedural resampling filters (`LinearFilter`, `CubicFilter`,
//! `LanczosFilter`) evaluated as procedural tiles against their closed forms.

use core::f32::consts::PI;

use cubecl::tile::launch::Grid;
use cubecl::tile::procedural::{Procedural, Recipe, RecipeCoords, RecipeExpand};
use cubecl::tile::*;
use cubecl::{prelude::*, std::tensor::TensorHandle, zspace::shape};
use cubecl_common::{ComptimeFloat, Ratio};
use cubek_microkernel::map::procedural::{
    CubicDimension, LanczosDimension, LinearDimension, LinearFilter, cubic_along, lanczos_along,
    linear_along,
};
use cubek_test_utils::{HostData, HostDataType, TestInput};

const ROW: Dimension = Dimension(0);
const COL: Dimension = Dimension(1);
const ROWS: usize = 4;
const COLS: usize = 6;

#[derive(CubeType, Clone)]
struct DimensionValue {
    #[cube(comptime)]
    dimension: Dimension,
    scale: f32,
}

#[cube]
impl<T: Float> Recipe<T> for DimensionValue {
    fn evaluate(&self, coordinates: &RecipeCoords) -> T {
        T::cast_from(coordinates.along(self.dimension)) * T::cast_from(self.scale)
    }
}

#[cube]
fn materialize(
    source: &Tile,
    output: &mut TileTensor<'_>,
    space: &Partitioning,
    #[comptime] level: Level,
) {
    let output = output.tile_mut(space);
    for region in source.over(&level) {
        let mut output_region = output.at(&region);
        output_region.copy_from(&source.at(&region));
    }
}

#[cube]
fn runtime_scalar<E: Numeric>(value: E) -> E {
    value + E::cast_from(0u32.runtime())
}

struct Harness {
    client: Client,
    dtype: ElemType,
    launcher: Launcher,
}

impl Harness {
    fn new() -> Self {
        Self {
            client: cubecl::test_device().client(),
            dtype: f32::elem_type_native(),
            launcher: Launcher::new(
                &cubecl::test_device().client(),
                Partitioning::new(
                    Space::new(&[(ROW, ROWS), (COL, COLS)]),
                    Levels::leaf(&[(ROW, 2), (COL, 3)])
                        .walk_every(&[ROW, COL])
                        .build(),
                ),
                &Space::new(&[(ROW, ROWS), (COL, COLS)]),
                Grid::FromLevels,
            )
            .unwrap(),
        }
    }

    fn output(&self) -> TensorHandle {
        TestInput::builder(self.client.clone(), shape![ROWS, COLS])
            .dtype(self.dtype)
            .zeros()
            .generate_without_host_data()
    }

    fn read(&self, output: TensorHandle) -> HostData {
        HostData::from_tensor_handle(&self.client, output, HostDataType::F32)
    }

    fn output_arg(&self, output: &TensorHandle) -> TileTensorLaunch {
        TileTensorLaunch::new(
            output.clone().binding().into_tensor_arg(),
            self.dtype,
            1,
            TileSpec::direct(&[ROW, COL]),
        )
    }
}

fn assert_grid(got: &HostData, expected: impl Fn(usize, usize) -> f32) {
    for row in 0..ROWS {
        for col in 0..COLS {
            let want = expected(row, col);
            let have = got.get_f32(&[row, col]);
            assert!(
                (have - want).abs() < 1e-5,
                "at ({row}, {col}): got {have}, want {want}"
            );
        }
    }
}

fn offset(value: f32) -> ComptimeFloat<f32> {
    ComptimeFloat::new(value).unwrap()
}

type LinearScaled = LinearFilter<DimensionValue>;

#[cube(launch)]
fn linear_kernel<E: Float>(
    output: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] offset: ComptimeFloat<f32>,
    #[define(E)] _dtype: ElemType,
) {
    let source = Procedural::new::<E, LinearDimension<E>>(
        comptime!(space.space().clone()),
        linear_along(
            COL,
            runtime_scalar::<E>(E::new(comptime!(f64::from(offset.get())))),
            runtime_scalar::<E>(E::new(1.0)),
        ),
    )
    .tile::<E>();
    materialize(&source, output, &space, level.clone());
}

#[cube(launch)]
fn cubic_kernel<E: Float>(
    output: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] offset: ComptimeFloat<f32>,
    #[comptime] a: Ratio,
    #[define(E)] _dtype: ElemType,
) {
    let source = Procedural::new::<E, CubicDimension<E>>(
        comptime!(space.space().clone()),
        cubic_along(
            COL,
            runtime_scalar::<E>(E::new(comptime!(f64::from(offset.get())))),
            runtime_scalar::<E>(E::new(1.0)),
            a,
        ),
    )
    .tile::<E>();
    materialize(&source, output, &space, level.clone());
}

#[cube(launch)]
fn lanczos_kernel<E: Float>(
    output: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] offset: ComptimeFloat<f32>,
    #[comptime] lobes: u8,
    #[define(E)] _dtype: ElemType,
) {
    let source = Procedural::new::<E, LanczosDimension<E>>(
        comptime!(space.space().clone()),
        lanczos_along(
            COL,
            runtime_scalar::<E>(E::new(comptime!(f64::from(offset.get())))),
            runtime_scalar::<E>(E::new(1.0)),
            lobes,
        ),
    )
    .tile::<E>();
    materialize(&source, output, &space, level.clone());
}

#[cube(launch)]
fn linear_over_dimension_value_kernel<E: Float>(
    output: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[define(E)] _dtype: ElemType,
) {
    let source = Procedural::new::<E, LinearScaled>(
        comptime!(space.space().clone()),
        LinearScaled::new(DimensionValue {
            dimension: ROW,
            scale: 0.5,
        }),
    )
    .tile::<E>();
    materialize(&source, output, &space, level.clone());
}

fn sinc(t: f32) -> f32 {
    if t.abs() < 1e-7 {
        1.0
    } else {
        (PI * t).sin() / (PI * t)
    }
}

#[test]
fn linear_is_a_triangle_with_unit_support() {
    let h = Harness::new();
    let output = h.output();
    linear_kernel::launch(
        &h.client,
        h.launcher.cube_count(),
        h.launcher.cube_dim(),
        h.output_arg(&output),
        h.launcher.partitioning_arg(),
        h.launcher.partitioning().level(0),
        offset(-2.5),
        h.dtype,
    );
    assert_grid(&h.read(output), |_, col| {
        let x = (-2.5 + col as f32).abs();
        if x < 1.0 { 1.0 - x } else { 0.0 }
    });
}

#[test]
fn a_filter_wraps_any_recipe_not_only_affine_coordinates() {
    let h = Harness::new();
    let output = h.output();
    linear_over_dimension_value_kernel::launch(
        &h.client,
        h.launcher.cube_count(),
        h.launcher.cube_dim(),
        h.output_arg(&output),
        h.launcher.partitioning_arg(),
        h.launcher.partitioning().level(0),
        h.dtype,
    );
    assert_grid(&h.read(output), |row, _| {
        let x = row as f32 / 2.0;
        if x < 1.0 { 1.0 - x } else { 0.0 }
    });
}

#[test]
fn cubic_matches_the_keys_convolution() {
    for ratio in [Ratio::new(-1, 2), Ratio::new(-3, 4)] {
        let a = ratio.as_f32();
        let h = Harness::new();
        let output = h.output();
        cubic_kernel::launch(
            &h.client,
            h.launcher.cube_count(),
            h.launcher.cube_dim(),
            h.output_arg(&output),
            h.launcher.partitioning_arg(),
            h.launcher.partitioning().level(0),
            offset(-2.5),
            ratio,
            h.dtype,
        );
        assert_grid(&h.read(output), |_, col| {
            let x = (-2.5 + col as f32).abs();
            if x <= 1.0 {
                (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0
            } else if x <= 2.0 {
                a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
            } else {
                0.0
            }
        });
    }
}

#[test]
fn lanczos_matches_the_windowed_sinc() {
    for (start, lobes) in [(-2.5f32, 2u8), (-2.0f32, 3u8)] {
        let h = Harness::new();
        let output = h.output();
        lanczos_kernel::launch(
            &h.client,
            h.launcher.cube_count(),
            h.launcher.cube_dim(),
            h.output_arg(&output),
            h.launcher.partitioning_arg(),
            h.launcher.partitioning().level(0),
            offset(start),
            lobes,
            h.dtype,
        );
        assert_grid(&h.read(output), |_, col| {
            let x = start + col as f32;
            let lobes = lobes as f32;
            if x.abs() >= lobes {
                0.0
            } else {
                sinc(x) * sinc(x / lobes)
            }
        });
    }
}
