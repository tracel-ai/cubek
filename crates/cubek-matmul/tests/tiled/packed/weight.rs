//! A packed weight against a float activation.

use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::stage::Pipelining;
use cubecl::zspace::Shape;
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutineSettings, CubeStagedMatmulRoutineSettings,
    HypercubeLastArrivalMatmulRoutineSettings, HypercubeShuffleLastArrivalMatmulRoutineSettings,
    LoadingSchedule, MatmulDequantizer, MatmulPrepared, MatmulTensors,
    PlaneShuffleMatmulRoutineSettings,
};
use cubek_microkernel::matmul::cube::{CubeStagedMatmulMicrokernelSettings, MatmulPlaneLayout};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_microkernel::matmul::{MatmulOperand, MatmulRowsKind};
use cubek_std::Hardware;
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
            scale_pitch_bytes: None,
            word_pitch: None,
        },
    )
    .m(4)
    .n(96)
    .k(512);
    let plane = ByRoutine::new(Declines::AsItStates);
    plane.check_some(plane.at(
        PlaneShuffleMatmulRoutineSettings::packed_list(plane.hw()),
        core::slice::from_ref(&head),
    ));
    let cube = ByRoutine::new(Declines::AsItStates);
    cube.check(cube.at(
        CubeShuffleMatmulRoutineSettings::packed_list(cube.hw()),
        &[head],
    ));
}

/// Weights whose rows of scales an allocator pitched, read where they lie, answer as dense ones
/// do: block scales a word or more apart, one outer scale a row, and MXFP4 at `K = 2880`, whose 90
/// bytes of scales end inside a word.
#[test]
fn a_weight_with_pitched_scale_rows_answers_as_a_dense_one_does() {
    let products = [
        (PackedFormat::Nvfp4, 640, 64),
        (PackedFormat::Nvfp4, 640, 44),
        (PackedFormat::Nvfp4RowFactored, 640, 64),
        (PackedFormat::Mxfp8, 640, 64),
        (PackedFormat::Mxfp4, 2880, 128),
    ]
    .map(|(format, k, pitch_bytes)| {
        PackedProduct::of(
            Stored::Bf16,
            Stored::PackedViewedTransposed {
                format,
                seed: 9,
                scale_pitch_bytes: Some(pitch_bytes),
                word_pitch: None,
            },
        )
        .m(5)
        .n(72)
        .k(k)
    });
    let plane = ByRoutine::new(Declines::AsItStates);
    plane.check_some(plane.at(
        PlaneShuffleMatmulRoutineSettings::packed_list(plane.hw()),
        &products,
    ));
    let cube = ByRoutine::new(Declines::AsItStates);
    cube.check(cube.at(
        CubeShuffleMatmulRoutineSettings::packed_list(cube.hw()),
        &products,
    ));
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check(staged.at([CubeStagedMatmulRoutineSettings::PACKED], &products));
    let hypercube = ByRoutine::new(Declines::AsItStates);
    hypercube.check(hypercube.at(
        [HypercubeLastArrivalMatmulRoutineSettings::DEFAULT],
        &products,
    ));
}

/// Weights whose rows of words an allocator pads, read where they lie, answer as dense ones do.
#[test]
fn a_weight_with_pitched_word_rows_answers_as_a_dense_one_does() {
    let product = |lhs, format, k, word_pitch| {
        PackedProduct::of(
            lhs,
            Stored::PackedViewedTransposed {
                format,
                seed: 9,
                scale_pitch_bytes: None,
                word_pitch: Some(word_pitch),
            },
        )
        .m(5)
        .n(72)
        .k(k)
    };
    let streamed = [
        product(Stored::Bf16, PackedFormat::Nvfp4, 640, 128).m(1),
        product(Stored::Bf16, PackedFormat::Nvfp4, 640, 128),
        product(Stored::Bf16, PackedFormat::Nvfp4, 640, 96),
        product(Stored::Bf16, PackedFormat::Nvfp4RowFactored, 640, 128),
        product(Stored::Bf16, PackedFormat::Mxfp8, 640, 256),
        product(Stored::Bf16, PackedFormat::Mxfp4, 2880, 384),
    ];
    let plane = ByRoutine::new(Declines::AsItStates);
    plane.check_some(plane.at(
        PlaneShuffleMatmulRoutineSettings::packed_list(plane.hw()),
        &streamed,
    ));
    let cube = ByRoutine::new(Declines::AsItStates);
    cube.check_some(cube.at(
        CubeShuffleMatmulRoutineSettings::packed_list(cube.hw()),
        &streamed,
    ));
    // Some devices offer their matrix instructions for `f16` and not for `bf16`.
    let boxed = [
        product(Stored::F16, PackedFormat::Nvfp4, 640, 128).m(33),
        product(Stored::F16, PackedFormat::Mxfp4, 2880, 384).m(33),
    ];
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check_some(staged.at(
        [
            CubeStagedMatmulRoutineSettings::PACKED,
            CubeStagedMatmulRoutineSettings::DEFAULT,
        ],
        &boxed,
    ));
    let hypercube = ByRoutine::new(Declines::AsItStates);
    hypercube
        .check_some(hypercube.at([HypercubeLastArrivalMatmulRoutineSettings::DEFAULT], &boxed));
}

/// Block scales held as `u32` words, several rows of them, step in scales where read as fields.
#[test]
fn a_weight_with_block_scales_in_words_answers_as_one_in_bytes_does() {
    let weight = PackedProduct::of(
        Stored::Bf16,
        Stored::PackedScalesInWords {
            format: PackedFormat::Nvfp4,
            seed: 9,
        },
    )
    .m(5)
    .n(72)
    .k(640);
    let plane = ByRoutine::new(Declines::AsItStates);
    plane.check_some(plane.at(
        PlaneShuffleMatmulRoutineSettings::packed_list(plane.hw()),
        core::slice::from_ref(&weight),
    ));
    let cube = ByRoutine::new(Declines::AsItStates);
    cube.check(cube.at(
        CubeShuffleMatmulRoutineSettings::packed_list(cube.hw()),
        &[weight],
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
    let probe = ByRoutine::new(Declines::AsItStates);
    let first = probe.at(settings, &products[..1]);
    let declines = match probe.outcome(&cubecl::test_device().client(), &first[0]) {
        TestOutcome::Validated(ValidationResult::Skipped(_)) => Declines::AsItStates,
        _ => Declines::Never,
    };
    let plane = ByRoutine::new(declines);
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
    let plane = ByRoutine::new(Declines::AsItStates);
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
        PlaneShuffleMatmulRoutineSettings::packed_list(plane.hw()),
        &[q4.clone(), mxfp8.clone()],
    ));
    let cube = ByRoutine::new(Declines::AsItStates);
    cube.check(cube.at(
        CubeShuffleMatmulRoutineSettings::packed_list(cube.hw()),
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
    let probe = ByRoutine::new(Declines::AsItStates);
    let first = probe.at(settings, &products[..1]);
    let declines = match probe.outcome(&cubecl::test_device().client(), &first[0]) {
        TestOutcome::Validated(ValidationResult::Skipped(_)) => Declines::AsItStates,
        _ => Declines::Never,
    };
    let split = ByRoutine::new(declines);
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
    let staged = ByRoutine::new(Declines::AsItStates);
    let cases = staged.at(
        CubeStagedMatmulRoutineSettings::packed_list(staged.hw()),
        &products,
    );
    staged.check(cases);

    let hypercube = ByRoutine::new(Declines::AsItStates);
    let cases = hypercube.at(
        HypercubeLastArrivalMatmulRoutineSettings::packed_list(hypercube.hw()),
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
    let hypercube = ByRoutine::new(Declines::AsItStates);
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
    let staged = ByRoutine::new(Declines::AsItStates);
    let client = cubecl::test_device().client();
    let bound: Vec<_> = products
        .iter()
        .map(|product| product.tensors(&client, MatmulRowsKind::Tiled).ok())
        .collect();
    let hw = staged.hw();
    let prefetching: Vec<_> = CubeStagedMatmulRoutineSettings::packed_list(hw)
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
                    settings: settings.into(),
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
    let staged = ByRoutine::new(Declines::AsItStates);
    let prefetching: Vec<_> = CubeStagedMatmulRoutineSettings::packed_list(staged.hw())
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
    MatmulPrepared::prepare(hw, &tensors.problem(), (*settings).into())
        .ok()
        .and_then(|prepared| {
            prepared
                .prepared_launch()
                .contract_meta()
                .map(|meta| meta.ring_held_in_registers)
        })
        .unwrap_or(false)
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
    let decoded = MatmulDequantizer::launch_on(
        &hw,
        &client,
        weight,
        ElemType::Float(FloatKind::F32),
        &MatmulDequantizer::for_hardware(&hw),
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

    let checker = ByRoutine::new(Declines::AsItStates);
    checker.check(checker.at(
        PlaneShuffleMatmulRoutineSettings::packed_list(checker.hw()),
        &decode,
    ));
    checker.check(checker.at(
        CubeShuffleMatmulRoutineSettings::packed_list(checker.hw()),
        &decode,
    ));
    checker.check(checker.at(
        CubeStagedMatmulRoutineSettings::packed_list(checker.hw()),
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

    let checker = ByRoutine::new(Declines::AsItStates);
    checker.check_some(checker.at(
        PlaneShuffleMatmulRoutineSettings::packed_list(checker.hw()),
        &products,
    ));
    checker.check(checker.at(
        CubeShuffleMatmulRoutineSettings::packed_list(checker.hw()),
        &products,
    ));
    checker.check(checker.at(
        HypercubeShuffleLastArrivalMatmulRoutineSettings::packed_list(checker.hw()),
        &products,
    ));
    checker.check(checker.at(
        CubeStagedMatmulRoutineSettings::packed_one_step_list(),
        &products,
    ));
}
