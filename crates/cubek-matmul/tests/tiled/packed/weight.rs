//! A packed weight against a float activation.

use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::stage::Pipelining;
use cubecl::zspace::Shape;
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings,
    HypercubeLastArrivalMatmulRoutine, HypercubeLastArrivalMatmulRoutineSettings, LoadingSchedule,
    MatmulRoutine, MatmulTensors, PlaneDequantizeMatmulRoutine, PlaneShuffleMatmulRoutine,
    PlaneShuffleMatmulRoutineSettings,
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::cube::{CubeStagedMatmulMicrokernelSettings, MatmulPlaneLayout};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_std::Hardware;
use cubek_std::routine::Routine;
use cubek_test_utils::{
    HostData, HostDataType, HostDataVec, ScopeChecker, TestOutcome, ValidationResult,
    assert_equals_approx,
};

use crate::matmul::Declines;
use crate::tiled::packed::{PackedFormat, PackedProduct, PackedSlabs, PackedSlabsSpec, Stored};
use crate::tiled::{AtSetting, ByRoutine};

/// A packed matrix seen through a transposed view, as a framework hands a tied embedding to the
/// vocabulary head: [`StoredTensor::of_quantized`](cubek_matmul::kernels::tensor::StoredTensor::of_quantized)
/// reads it as the matrix it views, and the shuffle routines a decode step races answer its
/// product. It refused the view once, its words not row-major under it, and the framework
/// dequantized the whole head on every step.
#[test]
fn a_transposed_packed_matrix_is_read_as_the_matrix_it_views() {
    let head = PackedProduct::of(
        Stored::Bf16,
        Stored::PackedViewedTransposed {
            format: PackedFormat::Nvfp4,
            seed: 3,
        },
    )
    .m(4)
    .n(96)
    .k(512);
    let plane = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    plane.check_some(plane.at(
        PlaneShuffleMatmulRoutine::packed_settings(plane.hw()),
        core::slice::from_ref(&head),
    ));
    let cube = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    cube.check(cube.at(
        CubeShuffleMatmulRoutine::packed_settings(cube.hw()),
        &[head],
    ));
}

/// An MXFP4 weight whose `K` is one scale block of 32, read a block at a time: one unit of a
/// plane walks the block, the rest of the plane takes columns.
#[test]
fn a_weight_one_scale_block_deep_answers_read_by_block() {
    let weight = PackedProduct::of(
        Stored::Bf16,
        Stored::Packed {
            format: PackedFormat::Mxfp4,
            seed: 7,
        },
    );
    let products = [weight.clone().m(1).n(64).k(32), weight.m(3).n(64).k(32)];
    let settings = [PlaneShuffleMatmulRoutineSettings::PACKED_BY_BLOCK];
    let probe = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    let first = probe.at(settings, &products[..1]);
    let declines = match probe.outcome(&cubecl::test_device().client(), &first[0]) {
        TestOutcome::Validated(ValidationResult::Skipped(_)) => Declines::AsItStates,
        _ => Declines::Never,
    };
    let plane = ByRoutine::new(PlaneShuffleMatmulRoutine, declines);
    plane.check(plane.at(settings, &products));
}

/// Weights whose scale blocks along `K` are not a multiple of the plane width (e.g. `K = 2880` =
/// 90 blocks of 32 for MXFP4/Q4, or `K = 1536` = 12 scale words for MXFP8) spread across wide
/// unit groups with a partial final turn whose overhanging lanes read zero.
#[test]
fn non_power_of_two_scale_blocks_answer_with_partial_final_turn() {
    let mxfp4 = PackedProduct::of(
        Stored::Bf16,
        Stored::Packed {
            format: PackedFormat::Mxfp4,
            seed: 11,
        },
    );
    let mxfp4_products = [mxfp4.clone().m(1).n(64).k(2880), mxfp4.m(4).n(64).k(2880)];
    let by_block = [
        PlaneShuffleMatmulRoutineSettings::PACKED_BY_BLOCK,
        PlaneShuffleMatmulRoutineSettings::BY_BLOCK_TWO_COLUMNS,
    ];
    let plane = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    plane.check_some(plane.at(by_block, &mxfp4_products));

    let q4 = PackedProduct::of(
        Stored::Bf16,
        Stored::Packed {
            format: PackedFormat::Q4,
            seed: 13,
        },
    )
    .m(1)
    .n(64)
    .k(2880);
    let mxfp8 = PackedProduct::of(
        Stored::Bf16,
        Stored::Packed {
            format: PackedFormat::Mxfp8,
            seed: 17,
        },
    )
    .m(1)
    .n(64)
    .k(1536);
    plane.check_some(plane.at(
        PlaneShuffleMatmulRoutine::packed_settings(plane.hw()),
        &[q4.clone(), mxfp8.clone()],
    ));
    let cube = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    cube.check(cube.at(
        CubeShuffleMatmulRoutine::packed_settings(cube.hw()),
        &[q4, mxfp8],
    ));
}

/// The cube shuffle's split of `K` against an NVFP4 weight, as a decode step runs a projection:
/// the weight read a scale block at a time, its scales a byte each, every plane of a cube one turn
/// of `K`, the cubes walking runs of the boxes of columns. One, three and eight rows against
/// weights whose `K` takes three to twenty-four planes, their columns a whole number of
/// eight-column boxes or not, the planes taking `K` in runs or in turns
/// ([`LoadingSchedule::ONE_TRANSACTION`]), where a turn the planes do not fill is the last. Before
/// a read could take two words, the words were bound a read a stored word, so a read of a block
/// stepped its rows twice as far and read past the weight.
///
/// A device it prepares on prepares every shape here: where the first is declined, a device that
/// commits to no plane width, every one is a skip; elsewhere none may be declined.
#[test]
fn the_split_k_answers_a_decode_step() {
    let decode = PackedProduct::of(
        Stored::Bf16,
        Stored::Packed {
            format: PackedFormat::Nvfp4,
            seed: 3,
        },
    );
    let products = [
        decode.clone().m(1).n(64).k(2048),
        decode.clone().m(1).n(44).k(4096),
        decode.clone().m(3).n(40).k(1536),
        decode.clone().m(8).n(72).k(4096),
        decode.m(1).n(48).k(12288),
    ];
    let settings = [
        LoadingSchedule::SPLIT_K.settings(),
        LoadingSchedule::ONE_TRANSACTION.settings(),
    ];
    let probe = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    let first = probe.at(settings, &products[..1]);
    let declines = match probe.outcome(&cubecl::test_device().client(), &first[0]) {
        TestOutcome::Validated(ValidationResult::Skipped(_)) => Declines::AsItStates,
        _ => Declines::Never,
    };
    let split = ByRoutine::new(CubeShuffleMatmulRoutine, declines);
    split.check(split.at(settings, &products));
}

/// A packed weight against a `bf16` activation at a prompt's rows, as a 4-bit model's prefill runs
/// a projection, at every packed setting of the routines staging it, the cube staged one's and
/// the hypercube's: NVFP4, MXFP4 and MXFP8, at a whole box and at rows and columns no box
/// divides. Every box reads the weight as widely as its stage, its window and its units' runs
/// hold whole: MXFP4's four 32-wide blocks once staged 128 of `K` a step, and on an RTX PRO 6000
/// the boxes leading NVFP4 outgrew shared memory on MXFP4 alone; the copy engine's boxes staged
/// as stored once panicked compiling on MXFP4, their window of 64 holding half a word of its
/// scales, and its 32-value loads longer than a unit's run of 16.
#[test]
fn a_packed_weight_answers_a_prompt_at_every_staged_setting() {
    let products: Vec<PackedProduct> = [
        PackedFormat::Nvfp4,
        PackedFormat::Mxfp4,
        PackedFormat::Mxfp8,
    ]
    .into_iter()
    .flat_map(|format| {
        let projection = PackedProduct::of(Stored::Bf16, Stored::Packed { format, seed: 5 });
        [
            projection.clone().m(128).n(128).k(2048),
            projection.m(33).n(96).k(1024),
        ]
    })
    .collect();
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let cases = staged.at(
        CubeStagedMatmulRoutine::packed_settings(staged.hw()),
        &products,
    );
    staged.check(cases);

    let hypercube = ByRoutine::new(HypercubeLastArrivalMatmulRoutine, Declines::AsItStates);
    let cases = hypercube.at(
        HypercubeLastArrivalMatmulRoutine::packed_settings(hypercube.hw()),
        &products,
    );
    hypercube.check(cases);
}

/// A hypercube box whose stages take most of the device's shared memory, against a packed weight
/// it decodes into its stages: every byte its cubes allocate is one its prepare counted, so the
/// box answers or is declined, never accepted and then refused by the device. Four by four
/// fragments on four by two planes, a second stage in flight, against MXFP4 at a prompt's rows,
/// once asked for 65540 bytes of a 64 KiB device at launch where prepare had counted 36868.
#[test]
fn a_hypercube_box_near_the_shared_memory_limit_answers_or_is_declined() {
    let product = PackedProduct::of(
        Stored::Bf16,
        Stored::Packed {
            format: PackedFormat::Mxfp4,
            seed: 5,
        },
    )
    .m(128)
    .n(128)
    .k(2048);
    let settings = HypercubeLastArrivalMatmulRoutineSettings {
        microkernel: HypercubeStagedMatmulMicrokernelSettings {
            cube: CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::grid(4, 4, 1),
                MatmulPlaneLayout::new(4, 2),
            )
            .pipelined(Pipelining::DOUBLE),
        },
        cubes_per_worker: NonZeroUsize::MIN,
    };
    let hypercube = ByRoutine::new(HypercubeLastArrivalMatmulRoutine, Declines::AsItStates);
    hypercube.check(hypercube.at([settings], &[product]));
}

/// An MXFP4 weight against a `bf16` activation at a prompt's rows, through every packed setting
/// with more than one stage in flight whose prepared ring holds its waiting stages in registers,
/// as the tile holds them where the units fill them and their slots do not fit the shared memory:
/// at two-block stages the weight's one-byte block scales are read one at a time, which the
/// register fetch holds a word each, and the kernel that holds the packed loads in registers
/// answers. A device on which no setting holds them skips.
#[test]
fn a_weight_whose_scales_are_read_alone_answers_through_the_register_prefetch() {
    let weight = PackedProduct::of(
        Stored::Bf16,
        Stored::Packed {
            format: PackedFormat::Mxfp4,
            seed: 7,
        },
    );
    let products = [
        weight.clone().m(33).n(96).k(1024),
        weight.m(200).n(288).k(512),
    ];
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let client = cubecl::test_device().client();
    let bound: Vec<_> = products
        .iter()
        .map(|product| {
            product
                .tensors(&client, CubeStagedMatmulRoutine::ROWS_KIND)
                .ok()
        })
        .collect();
    let hw = staged.hw();
    let prefetching: Vec<_> = CubeStagedMatmulRoutine::packed_settings(hw)
        .into_iter()
        .filter(|settings| settings.microkernel.pipelining.stage_count() > 1)
        .collect();
    let held: Vec<_> = prefetching
        .into_iter()
        .flat_map(|settings| {
            products
                .iter()
                .zip(&bound)
                .filter(move |(_, tensors)| {
                    tensors
                        .as_ref()
                        .is_some_and(|tensors| holds_in_registers(hw, tensors, &settings))
                })
                .map(move |(product, _)| AtSetting {
                    settings,
                    product: product.clone(),
                })
        })
        .collect();
    if held.is_empty() {
        let reason = "no setting holds its waiting stages in registers on this device".to_string();
        TestOutcome::Validated(ValidationResult::Skipped(reason)).enforce();
        return;
    }
    staged.check(held);
}

/// A Q4 weight (whose `f32` block scales the register fetch does not hold) against a `bf16`
/// activation through every packed setting with more than one stage in flight: settings whose
/// unheld multi-slot ring exceeds the device's shared memory decline at prepare instead of
/// launching, and those that fit answer.
#[test]
fn a_q4_weight_whose_scales_are_not_held_in_registers_declines_or_answers() {
    let weight = PackedProduct::of(
        Stored::Bf16,
        Stored::Packed {
            format: PackedFormat::Q4,
            seed: 7,
        },
    );
    let products = [weight.m(33).n(96).k(1024)];
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let prefetching: Vec<_> = CubeStagedMatmulRoutine::packed_settings(staged.hw())
        .into_iter()
        .filter(|settings| settings.microkernel.pipelining.stage_count() > 1)
        .collect();
    staged.check(staged.at(prefetching, &products));
}

/// Whether `settings` prepares on `hw` for `tensors` a ring that holds its waiting stages in
/// registers.
fn holds_in_registers(
    hw: &Hardware,
    tensors: &MatmulTensors,
    settings: &CubeStagedMatmulRoutineSettings,
) -> bool {
    let Ok((blueprint, _)) = CubeStagedMatmulRoutine::prepare(hw, &tensors.problem(), settings)
    else {
        return false;
    };
    let stage = blueprint.partitioning.stage();
    blueprint
        .microkernel
        .estimated_ring(&tensors.work_item(), &stage)
        .held
}

/// One weight under one outer scale a row, no stack, decoded into floats as a float product's first
/// launch decodes it: each row comes out under its own scale, which the decode multiplies in after
/// the block scales, as it does a scale over the whole weight.
#[test]
fn a_weight_scaled_by_row_decodes_each_row_under_its_scale() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (rows, k) = (96, 128);
    let spec = PackedSlabsSpec {
        format: PackedFormat::Nvfp4RowFactoredWide,
        operand: MatmulOperand::Rhs,
        slabs: 1,
        rows,
        k,
        seed: 6,
    };
    let weight = PackedSlabs::new(&client, spec).matrix();
    let decoded = PlaneDequantizeMatmulRoutine::launch_on(
        &hw,
        &client,
        weight,
        ElemType::Float(FloatKind::F32),
        &PlaneDequantizeMatmulRoutine::for_hardware(&hw),
    )
    .unwrap_or_else(|why| panic!("the decode refused a weight it reads: {why:?}"));
    let actual = HostData::from_tensor_handle(&client, decoded, HostDataType::F32);
    let host = spec.dequantized();
    let expected = (0..k * rows)
        .map(|at| host.cell(0, at / rows, at % rows))
        .collect();
    let expected = HostData::row_major(HostDataVec::F32(expected), Shape::from(vec![k, rows]));
    assert_equals_approx(&actual, &expected, 1e-3)
        .as_test_outcome()
        .enforce();
}

/// `Q8F`, `Q4F`, and `E5M2` packed weights against a `bf16` activation at power-of-two and
/// non-power-of-two shapes: every setting that admits a format must match the host reference,
/// while unsupported settings decline cleanly as skipped.
#[test]
fn q8f_q4f_and_e5m2_packed_weights_answer_or_decline() {
    let formats = [
        PackedFormat::Q8F,
        PackedFormat::Q4F,
        PackedFormat::Mxfp8E5M2,
    ];
    let decode: Vec<PackedProduct> = formats
        .into_iter()
        .map(|format| {
            PackedProduct::of(Stored::Bf16, Stored::Packed { format, seed: 9 })
                .m(3)
                .n(64)
                .k(128)
        })
        .collect();
    let prefill: Vec<PackedProduct> = formats
        .into_iter()
        .flat_map(|format| {
            let proj = PackedProduct::of(Stored::Bf16, Stored::Packed { format, seed: 11 });
            [proj.clone().m(64).n(64).k(64), proj.m(33).n(96).k(64)]
        })
        .collect();

    let plane = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    plane.check(plane.at(
        PlaneShuffleMatmulRoutine::packed_settings(plane.hw()),
        &decode,
    ));

    let cube_shuffle = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    cube_shuffle.check(cube_shuffle.at(
        CubeShuffleMatmulRoutine::packed_settings(cube_shuffle.hw()),
        &decode,
    ));

    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedMatmulRoutine::packed_settings(staged.hw()),
        &prefill,
    ));
}

/// An MXFP8 weight stored in `128×8` row-by-row tiles against a `bf16` activation at decode
/// shapes, across the shuffle and one-step staged routines: a 16-value load consumes the two
/// innermost physical carriers (words per load and values per word), leaving them unit-extent with
/// truncated stride `0`, so contiguous-tile addressing must step along the finest non-unit carrier
/// rather than the innermost carrier.
#[test]
fn an_mxfp8_weight_in_tile_order_answers_decode_at_every_setting() {
    use cubek_matmul::kernels::HypercubeShuffleLastArrivalMatmulRoutine;
    use cubek_std::layout::tile_order::TileWords;

    let rhs = Stored::PackedInExplicitTiles {
        format: PackedFormat::Mxfp8,
        seed: 7,
        words: TileWords::RowByRow,
        tile: (128, 8),
    };
    let decode = PackedProduct::of(Stored::Bf16, rhs);
    let products = [
        decode.clone().m(1).n(16).k(256),
        decode.clone().m(1).n(128).k(1024),
        decode.m(4).n(128).k(1024),
    ];

    let plane = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    plane.check_some(plane.at(
        PlaneShuffleMatmulRoutine::packed_settings(plane.hw()),
        &products,
    ));

    let cube = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    cube.check(cube.at(
        CubeShuffleMatmulRoutine::packed_settings(cube.hw()),
        &products,
    ));

    let hypercube = ByRoutine::new(
        HypercubeShuffleLastArrivalMatmulRoutine,
        Declines::AsItStates,
    );
    hypercube.check(hypercube.at(
        HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(hypercube.hw()),
        &products,
    ));

    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedMatmulRoutine::packed_one_step_settings(),
        &products,
    ));
}

fn mxfp8_64x16_rhs() -> Stored {
    use cubek_std::layout::tile_order::TileWords;

    Stored::PackedInExplicitTiles {
        format: PackedFormat::Mxfp8,
        seed: 7,
        words: TileWords::RowByRow,
        tile: (64, 16),
    }
}

fn mxfp8_64x16_prefill_products() -> Vec<PackedProduct> {
    use crate::tiled::packed::fp8::Fp8Layout;

    let rhs = mxfp8_64x16_rhs();
    let bf16 = PackedProduct::of(Stored::Bf16, rhs);
    let fp8 = PackedProduct::of(
        Stored::Fp8Rows {
            layout: Fp8Layout::Rows,
        },
        rhs,
    );
    let mxfp8_lhs = PackedProduct::of(
        Stored::Packed {
            format: PackedFormat::Mxfp8,
            seed: 3,
        },
        rhs,
    );
    vec![
        bf16.clone().m(16).n(32).k(192),
        bf16.m(64).n(64).k(704),
        fp8.clone().m(16).n(32).k(192),
        fp8.m(64).n(64).k(704),
        mxfp8_lhs.m(16).n(32).k(192),
    ]
}

/// An MXFP8 weight stored in `64 × 16` `RowByRow` tiles on non-128-divisible `K` (`192` and `704`)
/// matches the host reference under `PlaneShuffle` across float, per-row `fp8`, and `mxfp8`
/// activations.
#[test]
fn mxfp8_64x16_row_by_row_plane_shuffle_matches_reference() {
    use crate::tiled::packed::fp8::Fp8Layout;

    let rhs = mxfp8_64x16_rhs();
    let bf16 = PackedProduct::of(Stored::Bf16, rhs);
    let fp8 = PackedProduct::of(
        Stored::Fp8Rows {
            layout: Fp8Layout::Rows,
        },
        rhs,
    );
    let mxfp8_lhs = PackedProduct::of(
        Stored::Packed {
            format: PackedFormat::Mxfp8,
            seed: 3,
        },
        rhs,
    );
    let decode_products = [
        bf16.clone().m(1).n(32).k(192),
        bf16.clone().m(1).n(64).k(704),
        bf16.m(8).n(32).k(192),
        fp8.clone().m(8).n(32).k(192),
        fp8.m(4).n(64).k(704),
    ];

    let plane = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    plane.check_some(plane.at(
        PlaneShuffleMatmulRoutine::packed_settings(plane.hw()),
        &decode_products,
    ));
    plane.check_some(plane.at(
        PlaneShuffleMatmulRoutine::packed_settings(plane.hw()),
        &[mxfp8_lhs.m(4).n(32).k(192)],
    ));
}

/// An MXFP8 weight stored in `64 × 16` `RowByRow` tiles on non-128-divisible `K` (`192` and `704`)
/// matches the host reference under `CubeStaged` for prefill shapes.
#[test]
fn mxfp8_64x16_row_by_row_cube_staged_matches_reference() {
    let prefill_products = mxfp8_64x16_prefill_products();
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedMatmulRoutine::packed_settings(staged.hw()),
        &prefill_products,
    ));
}

/// An MXFP8 weight stored in `64 × 16` `RowByRow` tiles on non-128-divisible `K` (`192` and `704`)
/// matches the host reference under `HypercubeLastArrival` for prefill shapes.
#[test]
fn mxfp8_64x16_row_by_row_hypercube_last_arrival_matches_reference() {
    let prefill_products = mxfp8_64x16_prefill_products();
    let hypercube = ByRoutine::new(HypercubeLastArrivalMatmulRoutine, Declines::AsItStates);
    hypercube.check(hypercube.at(
        HypercubeLastArrivalMatmulRoutine::packed_settings(hypercube.hw()),
        &prefill_products,
    ));
}
