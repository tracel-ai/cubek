//! The tiled routines against the host's convolution: each pass through each routine, over
//! windows, extents and storages that the boxes overhang or fill exactly.

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::Strides;
use cubek_convolution::components::ConvSetupError;
use cubek_convolution::eval::benchmarks::settings;
use cubek_convolution::kernels::tiled::{
    ConvDecline, ConvRoutineKind, CubeStagedConvCandidate, CubeStagedConvSettings,
    CubeStagedConvTuneKey, CubeUnitsConvSettings, SplitWeightGrad,
};
use cubek_convolution::{ConvolutionArgs, ConvolutionInputs, Strategy, launch_ref};
use cubek_matmul::definition::{MatmulAvailabilityError, MatmulSetupError};
use cubek_std::routine::ROUTINE_LISTS_NO_SETTING;
use cubek_std::{Hardware, InputBinding};
use cubek_test_utils::{HostData, HostDataType, ScopeChecker, TestOutcome, ValidationResult};

use crate::convolution::{
    ByStrategy, Conv, ConvCase, ConvRoutine, ConvTensors, Convolves, Declines, F16, F32, Pass,
    Storage, TF32, Values,
};
use Pass::{BackwardData, BackwardWeight, Forward};

/// A value no result holds, which the output starts as so that a cell the kernel leaves alone
/// shows.
const UNTOUCHED: f32 = 100.0;

type Window = ConvolutionArgs<2>;

const fn window<const N: usize>(
    stride: [usize; N],
    padding: [usize; N],
    dilation: [usize; N],
) -> ConvolutionArgs<N> {
    ConvolutionArgs {
        stride,
        padding,
        dilation,
    }
}

const SAME: Window = window([1, 1], [1, 1], [1, 1]);
const VALID: Window = window([1, 1], [0, 0], [1, 1]);
const STRIDE_2: Window = window([2, 2], [1, 1], [1, 1]);
const DILATION_2: Window = window([1, 1], [2, 2], [2, 2]);
const DILATION_UNEQUAL: Window = window([1, 1], [1, 2], [1, 2]);
const SAME_1D: ConvolutionArgs<1> = window([1], [1], [1]);
const VALID_1D: ConvolutionArgs<1> = window([1], [0], [1]);
const SAME_3D: ConvolutionArgs<3> = window([1; 3], [1; 3], [1; 3]);
const STRIDE_2_3D: ConvolutionArgs<3> = window([2; 3], [1; 3], [1; 3]);
const ASYMMETRIC_3D: ConvolutionArgs<3> = window([1, 2, 1], [0, 1, 2], [2, 1, 1]);
const ASYMMETRIC_STRIDE_1_3D: ConvolutionArgs<3> = window([1; 3], [0, 1, 2], [2, 1, 1]);

/// A convolution of `element`, `channels` in and `filters` out, whose values the host sums
/// exactly.
fn conv_of<const N: usize>(
    element: ElemType,
    batch: usize,
    (channels, filters): (usize, usize),
    input: [usize; N],
    kernel: [usize; N],
    args: ConvolutionArgs<N>,
) -> Conv<N> {
    Conv::of(element)
        .batches(batch)
        .spatial(input)
        .channels(channels)
        .out_channels(filters)
        .kernel(kernel)
        .stride(args.stride)
        .dilation(args.dilation)
        .padded(args.padding)
        .values(Values::Ramp)
}

/// A convolution of half precision.
fn conv<const N: usize>(
    batch: usize,
    channels: (usize, usize),
    input: [usize; N],
    kernel: [usize; N],
    args: ConvolutionArgs<N>,
) -> Conv<N> {
    conv_of(F16, batch, channels, input, kernel, args)
}

/// [`conv`] over `f32`, which the CPU runtime runs.
fn conv32<const N: usize>(
    batch: usize,
    channels: (usize, usize),
    input: [usize; N],
    kernel: [usize; N],
    args: ConvolutionArgs<N>,
) -> Conv<N> {
    conv_of(F32, batch, channels, input, kernel, args)
}

fn pinned(settings: CubeStagedConvSettings) -> Strategy {
    Strategy::Tile(ConvRoutineKind::CubeStaged(Some(settings)))
}

/// The plane window routine, which reads every operand from global memory.
fn plane_window() -> Strategy {
    Strategy::Tile(ConvRoutineKind::PlaneWindow)
}

/// The first setting the device lists that serves.
fn first_served() -> Strategy {
    Strategy::Tile(ConvRoutineKind::CubeStaged(None))
}

/// Whether `client`'s device lists an instruction over tf32 inputs that sums in `f32`.
fn offers_tf32(client: &Client) -> bool {
    let features = &client.properties().features.matmul;
    (features.cmma.iter())
        .chain(&features.mma)
        .any(|offered| [offered.a_type, offered.b_type, offered.cd_type] == [TF32, TF32, F32])
}

/// The refusals a tile routine may answer a case with, by the reason it states.
#[derive(Debug, Clone, Copy)]
enum Accepts {
    /// A device that offers the setting no instruction.
    Instruction,
    /// Every refusal the routine states for a setting its device lists.
    Listed,
    /// A device that lists the routine no setting, or offers the setting no instruction.
    Unlisted,
}

impl Accepts {
    fn covers(self, error: &ConvSetupError) -> bool {
        let message = format!("{error:?}");
        let states = |refusal| message.contains(why(refusal));
        match self {
            Self::Instruction => {
                states(ConvDecline::InstructionUnoffered) || states(ConvDecline::RowsNotPicked)
            }
            Self::Listed => Self::Instruction.covers(error) || Self::listed_alone(error),
            Self::Unlisted => {
                Self::Instruction.covers(error) || message.contains(why(ROUTINE_LISTS_NO_SETTING))
            }
        }
    }

    /// The refusals only a listed setting meets: a holder other than a plane, and a stage past
    /// the device's shared memory.
    fn listed_alone(error: &ConvSetupError) -> bool {
        let message = format!("{error:?}");
        message.contains(why(ConvDecline::WgmmaUnserved))
            || message.contains(why(ConvDecline::Unflattenable))
            || matches!(
                error,
                ConvSetupError::Matmul(MatmulSetupError::Unavailable(
                    MatmulAvailabilityError::SharedMemoryTooBig { .. }
                ))
            )
    }
}

/// A tile strategy a device may decline for the reasons `accepts` names; any other refusal fails
/// the test.
#[derive(Debug)]
struct Tile {
    strategy: Strategy,
    accepts: Accepts,
}

impl<const N: usize> ConvRoutine<N> for Tile {
    /// # Panics
    ///
    /// On a refusal `accepts` does not name.
    fn launch(
        &self,
        client: &Client,
        conv: &Conv<N>,
        pass: Pass,
        tensors: &ConvTensors,
    ) -> Result<(), ConvSetupError> {
        let launched = launch_ref(
            &self.strategy,
            client,
            tensors.inputs(conv, pass),
            conv.args(),
            conv.matmul_elems(),
        );
        let must_round = conv.is_contracted_in(TF32) && offers_tf32(client);
        launched.inspect_err(|error| {
            assert!(
                !must_round && self.accepts.covers(error),
                "a setting that serves this problem refused it: {error:?}"
            )
        })
    }
}

/// `conv`'s `pass` through `strategy` matches the host's, where the device serves it.
fn check<const N: usize>(pass: Pass, strategy: Strategy, accepts: Accepts, conv: Conv<N>) {
    let scope = Convolves::new(Tile { strategy, accepts }, Declines::AsItStates);
    scope.check([ConvCase { conv, pass }]);
}

/// A module of tests with one test for each row, `name: strategy, accepts, conv`: a launch that
/// faults poisons the device for its process, so no two rows share a test.
macro_rules! cases {
    ($table:ident, $pass:ident; $($name:ident: $strategy:expr, $accepts:ident, $conv:expr;)*) => {
        mod $table {
            use super::*;

            $(#[test]
            fn $name() {
                check($pass, $strategy, Accepts::$accepts, $conv);
            })*
        }
    };
}

/// A module with a test for each row, `name: conv`, over the 2x2 grid of 16 row tiles.
macro_rules! cube {
    ($table:ident, $pass:ident; $($name:ident: $conv:expr;)*) => {
        cases! {
            $table, $pass;
            $($name: pinned(settings::F2X2_P2X2_T16), Instruction, $conv;)*
        }
    };
}

/// A module with a test for each row, `name: conv`, over the 2x2 grid of 16 row tiles with the
/// batch and the output positions flattened into one dimension.
macro_rules! cube_flattened {
    ($table:ident, $pass:ident; $($name:ident: $conv:expr;)*) => {
        cases! {
            $table, $pass;
            $($name: pinned(settings::F2X2_P2X2_T16.flattened()), Instruction, $conv;)*
        }
    };
}

/// The cube staged routine, through the instruction the tile picks for the device.
mod cube {
    use super::*;

    cube! {
        forward, Forward;
        whole_channels: conv(2, (64, 64), [9, 9], [3, 3], SAME);
        stride_2: conv(2, (64, 32), [12, 15], [3, 3], STRIDE_2);
        dilation_2: conv(2, (64, 32), [12, 12], [3, 3], DILATION_2);
        stride_unequal: conv(2, (64, 32), [12, 15], [3, 3], window([1, 2], [1, 1], [1, 1]));
        dilation_unequal: conv(2, (64, 32), [12, 12], [3, 3], DILATION_UNEQUAL);
        no_padding_overhanging_width: conv(2, (64, 32), [5, 40], [3, 3], VALID);
        overhanging_filters: conv(2, (64, 10), [20, 20], [3, 3], SAME);
        overhanging_filters_in_lines: conv(2, (64, 12), [20, 20], [3, 3], SAME);
        padded_filters_in_lines: conv(2, (64, 12), [6, 7], [3, 3], SAME).stored(Storage::Padded);
        overhanging_channels: conv(2, (12, 16), [9, 9], [3, 3], SAME);
        channels_first: conv(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst);
        padded_channels: conv(2, (60, 32), [6, 7], [3, 3], SAME).stored(Storage::Padded);
        gapped: conv(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::Gapped);
        offset: conv(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::Offset);
        channels_first_whole_boxes: conv(2, (64, 64), [4, 64], [3, 3], SAME).stored(Storage::ChannelsFirst);
        gapped_whole_boxes: conv(2, (64, 64), [4, 64], [3, 3], SAME).stored(Storage::Gapped);
        conv_1d_overhanging: conv(2, (64, 32), [37], [3], SAME_1D);
        conv_1d_three_batches: conv(3, (64, 32), [37], [3], SAME_1D);
        conv_3d_stride_2: conv(2, (32, 32), [5, 6, 7], [3, 3, 3], STRIDE_2_3D);
        conv_3d_asymmetric: conv(2, (32, 32), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D);
        conv_3d_channels_first: conv(2, (32, 32), [5, 6, 7], [3, 3, 3], SAME_3D).stored(Storage::ChannelsFirst);
    }

    // Row tiles spanning several output rows, over maps whose positions they overhang.
    cube_flattened! {
        forward_flattened, Forward;
        overhanging_filters_in_lines: conv(2, (64, 12), [20, 20], [3, 3], SAME);
        narrow_map: conv(2, (64, 64), [7, 7], [3, 3], SAME);
        odd_map_three_batches: conv(3, (64, 32), [5, 9], [3, 3], SAME);
        no_padding: conv(2, (64, 32), [9, 9], [3, 3], VALID);
        whole_tiles: conv(2, (64, 64), [8, 8], [3, 3], SAME);
        stride_2: conv(2, (64, 32), [12, 15], [3, 3], STRIDE_2);
        stride_unequal: conv(2, (64, 32), [12, 15], [3, 3], window([1, 2], [1, 1], [1, 1]));
        dilation_unequal: conv(2, (64, 32), [12, 12], [3, 3], DILATION_UNEQUAL);
        groups_2: conv(2, (64, 64), [9, 9], [3, 3], SAME).groups(2);
        depthwise: conv(2, (16, 32), [9, 9], [3, 3], SAME).groups(16);
        bias: conv(2, (64, 32), [7, 7], [3, 3], SAME).with_bias();
        channels_first: conv(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst);
        gapped: conv(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::Gapped);
        offset: conv(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::Offset);
        channels_first_whole_boxes: conv(2, (64, 64), [4, 64], [3, 3], SAME).stored(Storage::ChannelsFirst);
        gapped_whole_boxes: conv(2, (64, 64), [4, 64], [3, 3], SAME).stored(Storage::Gapped);
        gapped_rows: conv(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::GappedRows);
        overhanging_filters_over_gapped_rows: conv(2, (64, 12), [20, 20], [3, 3], SAME).stored(Storage::GappedRows);
        conv_3d_asymmetric: conv(2, (32, 32), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D);
    }

    cases! {
        forward_flattened_ring, Forward;
        many_stages: pinned(settings::F2X2_P2X2_T16.flattened().double_ring()), Instruction, conv(2, (64, 64), [9, 9], [3, 3], SAME);
        odd_map_three_batches: pinned(settings::F2X2_P2X2_T16.flattened().double_ring()), Instruction, conv(3, (64, 32), [5, 9], [3, 3], SAME);
    }

    cases! {
        weight_grad_flattened_ring, BackwardWeight;
        many_stages: pinned(settings::F2X2_P2X2_T16.flattened().double_ring()), Instruction, conv(2, (64, 64), [9, 9], [3, 3], SAME);
        odd_map_three_batches: pinned(settings::F2X2_P2X2_T16.flattened().double_ring()), Instruction, conv(3, (64, 32), [5, 9], [3, 3], SAME);
    }

    cases! {
        data_grad_flattened_ring, BackwardData;
        many_stages: pinned(settings::F2X2_P2X2_T16.flattened().double_ring()), Instruction, conv(2, (64, 64), [9, 9], [3, 3], SAME);
        odd_map_three_batches: pinned(settings::F2X2_P2X2_T16.flattened().double_ring()), Instruction, conv(3, (64, 32), [5, 9], [3, 3], SAME);
    }

    cases! {
        forward_wide_short_stages, Forward;
        many_stages: pinned(settings::F4X4_P2X2_T16.flattened().short_stages()), Instruction, conv(2, (64, 64), [9, 9], [3, 3], SAME);
        odd_map_three_batches: pinned(settings::F4X4_P2X2_T16.flattened().short_stages()), Instruction, conv(3, (64, 32), [5, 9], [3, 3], SAME);
    }

    cases! {
        weight_grad_wide_short_stages, BackwardWeight;
        many_stages: pinned(settings::F4X4_P2X2_T16.flattened().short_stages()), Instruction, conv(2, (64, 64), [9, 9], [3, 3], SAME);
        odd_map_three_batches: pinned(settings::F4X4_P2X2_T16.flattened().short_stages()), Instruction, conv(3, (64, 32), [5, 9], [3, 3], SAME);
    }

    cases! {
        data_grad_wide_short_stages, BackwardData;
        many_stages: pinned(settings::F4X4_P2X2_T16.flattened().short_stages()), Instruction, conv(2, (64, 64), [9, 9], [3, 3], SAME);
        odd_map_three_batches: pinned(settings::F4X4_P2X2_T16.flattened().short_stages()), Instruction, conv(3, (64, 32), [5, 9], [3, 3], SAME);
    }

    cases! {
        forward_middling_stages, Forward;
        many_stages: pinned(settings::F4X4_P4X1_T16_S2.flattened()), Instruction, conv(2, (64, 64), [18, 18], [3, 3], SAME);
        overhanging: pinned(settings::F4X4_P4X1_T16_S2.flattened()), Instruction, conv(3, (60, 44), [5, 9], [3, 3], SAME);
    }

    cases! {
        weight_grad_middling_stages, BackwardWeight;
        many_stages: pinned(settings::F4X4_P4X1_T16_S2.flattened()), Instruction, conv(2, (64, 64), [18, 18], [3, 3], SAME);
        overhanging: pinned(settings::F4X4_P4X1_T16_S2.flattened()), Instruction, conv(3, (60, 44), [5, 9], [3, 3], SAME);
    }

    cases! {
        data_grad_middling_stages, BackwardData;
        many_stages: pinned(settings::F4X4_P4X1_T16_S2.flattened()), Instruction, conv(2, (64, 64), [18, 18], [3, 3], SAME);
        overhanging: pinned(settings::F4X4_P4X1_T16_S2.flattened()), Instruction, conv(3, (60, 44), [5, 9], [3, 3], SAME);
    }

    cases! {
        forward_narrow_boxes, Forward;
        of_96_columns: pinned(settings::F4X3_P2X2_T16_S2.flattened()), Instruction, conv(2, (96, 96), [9, 9], [3, 3], SAME);
        of_64_columns: pinned(settings::F4X4_P2X1_T16_S2.flattened()), Instruction, conv(3, (60, 44), [5, 9], [3, 3], SAME);
        of_32_columns: pinned(settings::F4X2_P4X1_T16_S2.flattened()), Instruction, conv(3, (60, 44), [5, 9], [3, 3], SAME);
    }

    cases! {
        weight_grad_narrow_boxes, BackwardWeight;
        of_96_columns: pinned(settings::F4X3_P2X2_T16_S2.flattened()), Instruction, conv(2, (96, 96), [9, 9], [3, 3], SAME);
        of_64_columns: pinned(settings::F4X4_P2X1_T16_S2.flattened()), Instruction, conv(3, (60, 44), [5, 9], [3, 3], SAME);
        of_32_columns: pinned(settings::F4X2_P4X1_T16_S2.flattened()), Instruction, conv(3, (60, 44), [5, 9], [3, 3], SAME);
    }

    cases! {
        data_grad_narrow_boxes, BackwardData;
        of_96_columns: pinned(settings::F4X3_P2X2_T16_S2.flattened()), Instruction, conv(2, (96, 96), [9, 9], [3, 3], SAME);
        of_64_columns: pinned(settings::F4X4_P2X1_T16_S2.flattened()), Instruction, conv(3, (60, 44), [5, 9], [3, 3], SAME);
        of_32_columns: pinned(settings::F4X2_P4X1_T16_S2.flattened()), Instruction, conv(3, (60, 44), [5, 9], [3, 3], SAME);
    }

    cases! {
        planes_across_grouped_forward_flattened, Forward;
        two: pinned(settings::F1X2_P1X2_T16.across(2).flattened()), Instruction, conv(2, (64, 64), [7, 7], [3, 3], SAME).groups(2);
    }

    cases! {
        planes_across_grouped_data_grad_flattened, BackwardData;
        two: pinned(settings::F1X2_P1X2_T16.across(2).flattened()), Instruction, conv(2, (64, 64), [7, 7], [3, 3], SAME).groups(2);
    }

    cube! {
        forward_groups, Forward;
        groups_2_of_32: conv(2, (64, 64), [9, 9], [3, 3], SAME).groups(2);
        groups_32_of_4: conv(2, (128, 128), [9, 9], [3, 3], SAME).groups(32);
        groups_overhanging: conv(2, (96, 48), [9, 9], [3, 3], SAME).groups(3);
        groups_1d: conv(2, (64, 64), [37], [3], SAME_1D).groups(4);
        groups_3d: conv(2, (32, 32), [5, 6, 7], [3, 3, 3], SAME_3D).groups(4);
        groups_stride_2: conv(2, (64, 32), [12, 15], [3, 3], STRIDE_2).groups(2);
        groups_channels_first: conv(2, (64, 64), [9, 9], [3, 3], SAME).groups(2).stored(Storage::ChannelsFirst);
        groups_narrower_than_vector: conv(2, (12, 12), [9, 9], [3, 3], SAME).groups(4);
        channel_multiplier_depthwise: conv(2, (16, 32), [9, 9], [3, 3], SAME).groups(16);
    }

    cube! {
        forward_bias, Forward;
        whole_channels: conv(2, (64, 64), [9, 9], [3, 3], SAME).with_bias();
        overhanging_filters: conv(2, (64, 10), [20, 20], [3, 3], SAME).with_bias();
        channels_first: conv(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst).with_bias();
        stride_2: conv(2, (64, 32), [12, 15], [3, 3], STRIDE_2).with_bias();
        kernel_1x1: conv(2, (64, 32), [9, 9], [1, 1], window([1, 1], [0, 0], [1, 1])).with_bias();
        conv_1d_stride_2: conv(2, (64, 32), [37], [3], window([2], [1], [1])).with_bias();
        conv_3d_asymmetric: conv(2, (32, 32), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D).with_bias();
    }

    cube! {
        forward_bias_groups, Forward;
        groups_2_of_32: conv(2, (64, 64), [9, 9], [3, 3], SAME).groups(2).with_bias();
        groups_1d: conv(2, (64, 64), [37], [3], SAME_1D).groups(4).with_bias();
        groups_8_of_8: conv(2, (64, 64), [9, 9], [3, 3], SAME).groups(8).with_bias();
    }

    cases! {
        planes_across_forward_bias, Forward;
        two: pinned(settings::F1X2_P1X2_T16.across(2)), Instruction, conv(2, (64, 64), [8, 7], [3, 3], SAME).with_bias();
    }

    cube! {
        weight_grad, BackwardWeight;
        whole_channels: conv(2, (64, 64), [4, 12], [3, 3], SAME);
        stride_2: conv(2, (64, 32), [6, 20], [3, 3], STRIDE_2);
        dilation_2: conv(2, (64, 32), [12, 12], [3, 3], DILATION_2);
        dilation_unequal: conv(2, (64, 32), [12, 12], [3, 3], DILATION_UNEQUAL);
        no_padding: conv(2, (32, 32), [5, 12], [3, 3], VALID);
        overhang_channels_and_filters: conv(2, (40, 48), [9, 11], [5, 3], window([1, 1], [2, 1], [1, 1]));
        channels_3: conv(2, (3, 10), [6, 12], [3, 3], SAME);
        batch_3: conv(3, (32, 16), [4, 12], [3, 3], SAME);
        narrow_map: conv(2, (32, 16), [6, 3], [3, 3], SAME);
        channels_first: conv(2, (64, 32), [5, 12], [3, 3], SAME).stored(Storage::ChannelsFirst);
        padded_out_grad: conv(2, (64, 30), [5, 12], [3, 3], SAME).out_grad_stored(Storage::Padded);
        gapped_out_grad: conv(2, (64, 32), [5, 12], [3, 3], SAME).out_grad_stored(Storage::Gapped);
        offset: conv(2, (64, 32), [5, 12], [3, 3], SAME).stored(Storage::Offset);
        conv_1d_overhanging: conv(2, (64, 32), [37], [3], SAME_1D);
        conv_1d_short_output_beside_batch: conv(3, (32, 32), [7], [3], VALID_1D);
        conv_3d_stride_2: conv(2, (32, 32), [5, 6, 7], [3, 3, 3], STRIDE_2_3D);
        conv_3d_asymmetric: conv(2, (32, 32), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D);
    }

    // The batch and the output positions flattened into one contracted dimension, its last step
    // cut short where they do not fill it.
    cube_flattened! {
        weight_grad_flattened, BackwardWeight;
        whole_channels: conv(2, (64, 64), [4, 12], [3, 3], SAME);
        stride_2: conv(2, (64, 32), [6, 20], [3, 3], STRIDE_2);
        dilation_unequal: conv(2, (64, 32), [12, 12], [3, 3], DILATION_UNEQUAL);
        no_padding: conv(2, (32, 32), [5, 12], [3, 3], VALID);
        overhang_channels_and_filters: conv(2, (40, 48), [9, 11], [5, 3], window([1, 1], [2, 1], [1, 1]));
        batch_3_odd_map: conv(3, (32, 16), [5, 7], [3, 3], SAME);
        narrow_map: conv(2, (32, 16), [6, 3], [3, 3], SAME);
        channels_first: conv(2, (64, 32), [5, 12], [3, 3], SAME).stored(Storage::ChannelsFirst);
        padded_out_grad: conv(2, (64, 30), [5, 12], [3, 3], SAME).out_grad_stored(Storage::Padded);
        gapped_out_grad: conv(2, (64, 32), [5, 12], [3, 3], SAME).out_grad_stored(Storage::Gapped);
        offset: conv(2, (64, 32), [5, 12], [3, 3], SAME).stored(Storage::Offset);
        groups_2: conv(2, (64, 64), [4, 12], [3, 3], SAME).groups(2);
        conv_3d_stride_2: conv(2, (32, 32), [5, 6, 7], [3, 3, 3], STRIDE_2_3D);
    }

    cube! {
        weight_grad_groups, BackwardWeight;
        groups_2_of_32: conv(2, (64, 64), [4, 12], [3, 3], SAME).groups(2);
        groups_32_of_4: conv(2, (128, 128), [4, 12], [3, 3], SAME).groups(32);
        groups_1d: conv(2, (64, 64), [37], [3], SAME_1D).groups(4);
        groups_3d: conv(2, (32, 32), [5, 6, 7], [3, 3, 3], SAME_3D).groups(4);
        groups_overhanging: conv(2, (96, 48), [4, 12], [3, 3], SAME).groups(3);
    }

    cube! {
        data_grad, BackwardData;
        overhanging_channels_in_lines: conv(2, (12, 64), [20, 20], [3, 3], SAME);
        stride_2_3x3_odd: conv(2, (64, 32), [13, 11], [3, 3], STRIDE_2);
        whole_channels: conv(2, (64, 64), [6, 12], [3, 3], SAME);
        no_padding: conv(2, (32, 32), [7, 12], [3, 3], VALID);
        dilation_2: conv(2, (64, 32), [8, 17], [3, 3], DILATION_2);
        overhanging_filters: conv(2, (32, 24), [6, 12], [3, 3], SAME);
        channels_3: conv(2, (3, 16), [6, 12], [3, 3], SAME);
        batch_3: conv(3, (32, 16), [4, 12], [3, 3], SAME);
        non_square_kernel: conv(2, (32, 24), [6, 12], [5, 3], window([1, 1], [2, 1], [1, 1]));
        channels_first_out_grad: conv(2, (64, 32), [5, 12], [3, 3], SAME).out_grad_stored(Storage::ChannelsFirst);
        padded_out_grad: conv(2, (64, 30), [5, 12], [3, 3], SAME).out_grad_stored(Storage::Padded);
        gapped_out_grad: conv(2, (64, 32), [5, 12], [3, 3], SAME).out_grad_stored(Storage::Gapped);
        offset: conv(2, (64, 32), [5, 12], [3, 3], SAME).stored(Storage::Offset);
        conv_1d_overhanging: conv(2, (64, 32), [37], [3], SAME_1D);
        conv_3d_padded: conv(2, (32, 32), [5, 6, 7], [3, 3, 3], SAME_3D);
        conv_3d_asymmetric: conv(2, (32, 32), [7, 9, 7], [3, 3, 3], ASYMMETRIC_STRIDE_1_3D);
        stride_2_3x3_even: conv(2, (64, 32), [12, 16], [3, 3], STRIDE_2);
        stride_3_above_kernel: conv(2, (64, 32), [11, 10], [2, 2], window([3, 3], [0, 0], [1, 1]));
        stride_2_beside_dilation_2: conv(2, (64, 32), [12, 17], [3, 3], window([2, 1], [1, 2], [1, 2]));
        stride_2_5x5: conv(2, (64, 32), [11, 13], [5, 5], window([2, 2], [2, 2], [1, 1]));
        stride_2_1x1: conv(2, (64, 32), [9, 12], [1, 1], window([2, 2], [0, 0], [1, 1]));
        stride_2_no_padding_odd: conv(2, (64, 32), [7, 9], [3, 3], window([2, 2], [0, 0], [1, 1]));
        stride_unequal: conv(2, (64, 32), [12, 15], [3, 3], window([1, 2], [1, 1], [1, 1]));
        stride_2_offset: conv(2, (64, 32), [13, 11], [3, 3], STRIDE_2).stored(Storage::Offset);
        stride_2_padded_out_grad: conv(2, (64, 30), [13, 11], [3, 3], STRIDE_2).out_grad_stored(Storage::Padded);
        conv_1d_stride_2_odd: conv(2, (64, 32), [37], [3], window([2], [1], [1]));
        conv_3d_stride_2: conv(2, (32, 32), [5, 6, 7], [3, 3, 3], STRIDE_2_3D);
    }

    cube_flattened! {
        data_grad_flattened, BackwardData;
        gapped_rows: conv(2, (32, 64), [6, 7], [3, 3], SAME).stored(Storage::GappedRows);
        overhanging_channels_over_gapped_rows: conv(2, (12, 64), [20, 20], [3, 3], SAME).stored(Storage::GappedRows);
        groups_2_over_gapped_rows: conv(2, (64, 64), [9, 9], [3, 3], SAME).groups(2).stored(Storage::GappedRows);
    }

    cube! {
        data_grad_groups, BackwardData;
        groups_2_of_32: conv(2, (64, 64), [6, 12], [3, 3], SAME).groups(2);
        groups_32_of_4: conv(2, (128, 128), [6, 12], [3, 3], SAME).groups(32);
        groups_overhanging: conv(2, (96, 48), [6, 12], [3, 3], SAME).groups(3);
        groups_1d: conv(2, (64, 64), [37], [3], SAME_1D).groups(4);
        groups_3d: conv(2, (32, 32), [5, 6, 7], [3, 3, 3], SAME_3D).groups(4);
        groups_stride_2: conv(2, (64, 64), [13, 11], [3, 3], STRIDE_2).groups(2);
    }

    // A few channels make a step of taps, which the fragment API declines by name and a device
    // whose tile picks the manual mma serves.
    cases! {
        taps, Forward;
        channels_1: pinned(settings::F2X2_P2X2_T16), Instruction, conv(1, (1, 16), [12, 12], [3, 3], SAME);
        large_kernel: pinned(settings::F2X2_P2X2_T16), Instruction, conv(1, (3, 16), [23, 23], [11, 11], window([4, 4], [1, 1], [1, 1]));
    }

    cases! {
        taps_data_grad, BackwardData;
        filters_3: pinned(settings::F2X2_P2X2_T16), Instruction, conv(2, (32, 3), [6, 12], [3, 3], SAME);
    }

    // Planes across the rows of a cube, over a map they overhang, in every direction.
    cases! {
        planes_across_forward, Forward;
        two: pinned(settings::F1X2_P1X2_T16.across(2)), Instruction, conv(2, (64, 64), [8, 7], [3, 3], SAME);
        four: pinned(settings::F1X2_P1X2_T16.across(4)), Instruction, conv(2, (64, 64), [8, 7], [3, 3], VALID);
    }

    cases! {
        planes_across_weight_grad, BackwardWeight;
        two: pinned(settings::F1X2_P1X2_T16.across(2)), Instruction, conv(2, (16, 64), [8, 9], [3, 3], SAME);
        four: pinned(settings::F1X2_P1X2_T16.across(4)), Instruction, conv(2, (16, 64), [8, 9], [3, 3], VALID);
    }

    cases! {
        planes_across_data_grad, BackwardData;
        two: pinned(settings::F1X2_P1X2_T16.across(2)), Instruction, conv(2, (32, 32), [6, 12], [3, 3], SAME);
        four: pinned(settings::F1X2_P1X2_T16.across(4)), Instruction, conv(2, (32, 32), [6, 12], [3, 3], SAME);
        stride_2: pinned(settings::F1X2_P1X2_T16.across(2)), Instruction, conv(2, (32, 32), [13, 11], [3, 3], STRIDE_2);
    }

    // Whole steps read at width one, and the 56 row setting over a map it overhangs.
    cases! {
        other_settings, Forward;
        width_one: pinned(settings::F2X2_P2X2_T16.width_one()), Instruction, conv(2, (64, 64), [9, 9], [3, 3], SAME);
        rows_56_overhang: pinned(settings::F7X1_P1X2_T8), Instruction, conv(1, (64, 32), [3, 60], [3, 3], SAME);
    }

    cases! {
        first_served_forward, Forward;
        narrow_map: first_served(), Unlisted, conv(2, (64, 64), [7, 7], [3, 3], SAME);
    }

    /// Every setting the device lists, pinned, on one small problem of `pass`: it matches the
    /// host's result or is declined by name, and some setting serves the pass.
    fn every_listed_setting(pass: Pass) {
        let client = client();
        let list = CubeStagedConvCandidate::list(&Hardware::from_client(&client));
        // A device without planes, as a CPU runtime, lists no staged setting at all.
        if list.is_empty() {
            TestOutcome::Validated(ValidationResult::Skipped(
                "the device lists no cube staged setting".to_string(),
            ))
            .enforce();
            return;
        }
        let conv = conv(2, (64, 32), [9, 9], [3, 3], SAME);
        let mut served = 0;
        for candidate in &list {
            let strategy = pinned(*candidate.settings());
            let scope = Convolves::new(
                Tile {
                    strategy,
                    accepts: Accepts::Listed,
                },
                Declines::AsItStates,
            );
            let attempt = scope.attempt(&client, &ConvCase { conv, pass });
            served += usize::from(attempt.map(|outcome| outcome.enforce()).is_ok());
        }
        assert!(served > 0, "no listed setting serves {pass:?}");
    }

    #[test]
    fn every_listed_setting_matches_the_forward_or_is_declined_by_name() {
        every_listed_setting(Forward);
    }

    #[test]
    fn every_listed_setting_matches_the_weight_grad_or_is_declined_by_name() {
        every_listed_setting(BackwardWeight);
    }

    #[test]
    fn every_listed_setting_matches_the_data_grad_or_is_declined_by_name() {
        every_listed_setting(BackwardData);
    }
}

/// The plane window routine in `f32`, which runs on the CPU runtime.
mod plane_window {
    use super::*;

    /// A row of a table: the plane window routine, which refuses nothing here.
    macro_rules! window {
        ($table:ident, $pass:ident; $($name:ident: $conv:expr;)*) => {
            mod $table {
                use super::*;

                $(#[test]
                fn $name() {
                    let scope = Convolves::new(ByStrategy(plane_window()), Declines::Never);
                    scope.check([ConvCase { conv: $conv, pass: Pass::$pass }]);
                })*
            }
        };
    }

    window! {
        forward, Forward;
        same_3x3: conv32(2, (64, 32), [9, 9], [3, 3], SAME);
        stride_2: conv32(2, (64, 32), [12, 15], [3, 3], STRIDE_2);
        dilation_2: conv32(2, (64, 32), [12, 12], [3, 3], DILATION_2);
        no_padding: conv32(2, (64, 32), [5, 40], [3, 3], VALID);
        gapped_rows: conv32(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::GappedRows);
        overhanging_channels: conv32(2, (12, 16), [9, 9], [3, 3], SAME);
        overhanging_filters: conv32(2, (64, 10), [9, 9], [3, 3], SAME);
        channels_1: conv32(1, (1, 16), [12, 12], [3, 3], SAME);
        stride_unequal: conv32(2, (64, 32), [12, 15], [3, 3], window([1, 2], [1, 1], [1, 1]));
        dilation_unequal: conv32(2, (64, 32), [12, 12], [3, 3], DILATION_UNEQUAL);
        ragged_57x5: conv32(2, (64, 32), [57, 5], [3, 3], SAME);
        conv_1d_overhanging: conv32(2, (64, 32), [57], [3], SAME_1D);
        conv_1d_three_batches: conv32(3, (64, 32), [57], [3], SAME_1D);
        conv_3d_stride_2: conv32(2, (16, 12), [5, 6, 7], [3, 3, 3], STRIDE_2_3D);
        conv_3d_asymmetric: conv32(2, (16, 12), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D);
    }

    window! {
        forward_groups, Forward;
        groups_32_of_4: conv32(2, (128, 128), [9, 9], [3, 3], SAME).groups(32);
        groups_narrower_than_vector: conv32(2, (12, 12), [9, 9], [3, 3], SAME).groups(4);
    }

    window! {
        forward_depthwise, Forward;
        same_3x3: conv32(2, (64, 64), [9, 9], [3, 3], SAME).groups(64);
        stride_2: conv32(2, (64, 64), [12, 15], [3, 3], STRIDE_2).groups(64);
        dilation_2: conv32(2, (64, 64), [12, 12], [3, 3], DILATION_2).groups(64);
        channels_narrower_than_vector: conv32(2, (3, 3), [9, 9], [3, 3], SAME).groups(3);
        channels_first: conv32(2, (64, 64), [6, 7], [3, 3], SAME).groups(64).stored(Storage::ChannelsFirst);
        conv_1d_odd_channels: conv32(2, (301, 301), [57], [3], SAME_1D).groups(301);
        conv_3d_asymmetric: conv32(2, (16, 16), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D).groups(16);
    }

    window! {
        forward_bias, Forward;
        same_3x3: conv32(2, (64, 32), [9, 9], [3, 3], SAME).with_bias();
        overhanging_filters: conv32(2, (64, 10), [9, 9], [3, 3], SAME).with_bias();
        channels_first: conv32(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst).with_bias();
        stride_2: conv32(2, (64, 32), [12, 15], [3, 3], STRIDE_2).with_bias();
        kernel_1x1: conv32(2, (64, 32), [9, 9], [1, 1], window([1, 1], [0, 0], [1, 1])).with_bias();
        conv_1d_stride_2: conv32(2, (64, 32), [57], [3], window([2], [1], [1])).with_bias();
        conv_3d_asymmetric: conv32(2, (16, 12), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D).with_bias();
    }

    window! {
        forward_bias_groups, Forward;
        groups_2_of_32: conv32(2, (64, 64), [9, 9], [3, 3], SAME).groups(2).with_bias();
        groups_4: conv32(2, (64, 64), [9, 9], [3, 3], SAME).groups(4).with_bias();
    }

    window! {
        weight_grad_groups, BackwardWeight;
        groups_32_of_4: conv32(2, (128, 128), [4, 12], [3, 3], SAME).groups(32);
    }

    window! {
        weight_grad, BackwardWeight;
        same_3x3: conv32(2, (64, 32), [6, 12], [3, 3], SAME);
        stride_2: conv32(2, (32, 32), [7, 21], [3, 3], STRIDE_2);
        dilation_2: conv32(2, (64, 32), [12, 12], [3, 3], DILATION_2);
        dilation_unequal: conv32(2, (64, 32), [12, 12], [3, 3], DILATION_UNEQUAL);
        overhanging_channels_and_filters: conv32(2, (40, 12), [9, 11], [5, 3], window([1, 1], [2, 1], [1, 1]));
        channels_3: conv32(2, (3, 10), [6, 12], [3, 3], SAME);
        ragged_57x5: conv32(2, (64, 32), [57, 5], [3, 3], SAME);
        channels_first_output: conv32(1, (2, 2), [5, 5], [3, 3], VALID).stored(Storage::ChannelsFirst);
        conv_1d_overhanging: conv32(2, (64, 32), [57], [3], SAME_1D);
        conv_3d_stride_2: conv32(2, (16, 12), [5, 6, 7], [3, 3, 3], STRIDE_2_3D);
        conv_3d_asymmetric: conv32(2, (16, 12), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D);
    }

    window! {
        data_grad_groups, BackwardData;
        groups_2_of_32: conv32(2, (64, 64), [6, 12], [3, 3], SAME).groups(2);
        groups_stride_2: conv32(2, (64, 64), [13, 11], [3, 3], STRIDE_2).groups(2);
    }

    window! {
        data_grad, BackwardData;
        stride_2_3x3_odd: conv32(2, (64, 32), [13, 11], [3, 3], STRIDE_2);
        stride_2_no_padding_odd: conv32(2, (64, 32), [7, 9], [3, 3], window([2, 2], [0, 0], [1, 1]));
        stride_3_above_kernel: conv32(2, (64, 32), [11, 10], [2, 2], window([3, 3], [0, 0], [1, 1]));
        same_3x3: conv32(2, (64, 32), [6, 12], [3, 3], SAME);
        no_padding: conv32(2, (32, 32), [7, 12], [3, 3], VALID);
        gapped_rows: conv32(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::GappedRows);
        channels_first: conv32(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst);
        dilation_2: conv32(2, (64, 32), [8, 17], [3, 3], DILATION_2);
        overhanging_channels_and_filters: conv32(2, (40, 12), [9, 11], [3, 3], SAME);
        non_square_kernel: conv32(2, (32, 24), [6, 12], [5, 3], window([1, 1], [2, 1], [1, 1]));
        channels_3: conv32(2, (3, 16), [6, 12], [3, 3], SAME);
        ragged_57x5: conv32(2, (64, 32), [57, 5], [3, 3], SAME);
        conv_1d_overhanging: conv32(2, (64, 32), [57], [3], SAME_1D);
        conv_3d_padded: conv32(2, (16, 12), [5, 6, 7], [3, 3, 3], SAME_3D);
        conv_3d_stride_2: conv32(2, (16, 12), [5, 6, 7], [3, 3, 3], STRIDE_2_3D);
        conv_3d_asymmetric: conv32(2, (16, 12), [7, 9, 7], [3, 3, 3], ASYMMETRIC_STRIDE_1_3D);
    }
}

/// The units' registers out of shared memory, in `f32`.
mod cube_units {
    use super::*;

    /// The first setting that serves.
    fn first_served() -> Strategy {
        Strategy::Tile(ConvRoutineKind::CubeUnits(None))
    }

    /// A row of a table: the first setting that serves, which every device has.
    macro_rules! units {
        ($table:ident, $pass:ident; $($name:ident: $conv:expr;)*) => {
            mod $table {
                use super::*;

                $(#[test]
                fn $name() {
                    let scope = Convolves::new(ByStrategy(first_served()), Declines::Never);
                    scope.check([ConvCase { conv: $conv, pass: Pass::$pass }]);
                })*
            }
        };
    }

    units! {
        forward, Forward;
        same_3x3: conv32(2, (64, 32), [9, 9], [3, 3], SAME);
        stride_2: conv32(2, (64, 32), [12, 15], [3, 3], STRIDE_2);
        gapped_rows: conv32(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::GappedRows);
        channels_first: conv32(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst);
        overhanging_channels_and_filters: conv32(2, (13, 10), [9, 9], [3, 3], SAME);
        channels_3: conv32(2, (3, 16), [12, 12], [7, 7], window([2, 2], [3, 3], [1, 1]));
        groups_4: conv32(2, (64, 64), [9, 9], [3, 3], SAME).groups(4);
        conv_1d_overhanging: conv32(2, (64, 32), [57], [3], SAME_1D);
        conv_3d_asymmetric: conv32(2, (16, 12), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D);
    }

    units! {
        forward_bias, Forward;
        same_3x3: conv32(2, (64, 32), [9, 9], [3, 3], SAME).with_bias();
        overhanging_filters: conv32(2, (64, 10), [9, 9], [3, 3], SAME).with_bias();
        channels_first: conv32(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst).with_bias();
        groups_4: conv32(2, (64, 64), [9, 9], [3, 3], SAME).groups(4).with_bias();
    }

    units! {
        weight_grad, BackwardWeight;
        same_3x3: conv32(2, (64, 32), [6, 12], [3, 3], SAME);
        stride_2: conv32(2, (32, 32), [7, 21], [3, 3], STRIDE_2);
        overhanging_channels_and_filters: conv32(2, (40, 12), [9, 11], [5, 3], window([1, 1], [2, 1], [1, 1]));
        channels_first: conv32(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst);
        conv_1d_overhanging: conv32(2, (64, 32), [57], [3], SAME_1D);
        conv_3d_asymmetric: conv32(2, (16, 12), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D);
    }

    units! {
        data_grad, BackwardData;
        same_3x3: conv32(2, (64, 32), [6, 12], [3, 3], SAME);
        stride_2_3x3_odd: conv32(2, (64, 32), [13, 11], [3, 3], STRIDE_2);
        gapped_rows: conv32(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::GappedRows);
        channels_first: conv32(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst);
        overhanging_channels_and_filters: conv32(2, (40, 12), [9, 11], [3, 3], SAME);
        conv_1d_overhanging: conv32(2, (64, 32), [57], [3], SAME_1D);
        conv_3d_stride_2: conv32(2, (16, 12), [5, 6, 7], [3, 3, 3], STRIDE_2_3D);
    }

    /// Every setting the device lists, over boxes the output does not
    /// fill.
    fn every_listed_setting(pass: Pass) {
        let client = client();
        let conv = conv32(2, (20, 24), [9, 11], [3, 3], SAME);
        let mut served = 0;
        for settings in CubeUnitsConvSettings::list(&Hardware::from_client(&client)) {
            let strategy = Strategy::Tile(ConvRoutineKind::CubeUnits(Some(settings)));
            let scope = Convolves::new(ByStrategy(strategy), Declines::AsItStates);
            let attempt = scope.attempt(&client, &ConvCase { conv, pass });
            served += usize::from(attempt.map(|outcome| outcome.enforce()).is_ok());
        }
        assert!(served > 0, "no listed setting serves {pass:?}");
    }

    #[test]
    fn every_listed_setting_matches_the_forward() {
        every_listed_setting(Forward);
    }

    #[test]
    fn every_listed_setting_matches_the_weight_grad() {
        every_listed_setting(BackwardWeight);
    }

    #[test]
    fn every_listed_setting_matches_the_data_grad() {
        every_listed_setting(BackwardData);
    }
}

/// Weight gradients cut along the batch, each part contracted on its own and all of them summed.
mod split_weight_grad {
    use super::*;
    use core::num::NonZeroUsize;

    /// Holds the gradient of `conv` in parts of 16 positions or more, contracted by `routine`, to
    /// the reference.
    fn check<const N: usize>(routine: ConvRoutineKind, declines: Declines, conv: Conv<N>) {
        let split = SplitWeightGrad {
            routine,
            part_position_count: NonZeroUsize::new(16).unwrap(),
        };
        let scope = Convolves::new(ByStrategy(Strategy::SplitTile(split)), declines);
        scope.check([ConvCase {
            conv,
            pass: BackwardWeight,
        }]);
    }

    macro_rules! split {
        ($($name:ident: $conv:expr;)*) => {
            $(#[test]
            fn $name() {
                check(ConvRoutineKind::CubeUnits(None), Declines::Never, $conv);
            })*
        };
    }

    split! {
        a_batch_of_8: conv32(8, (64, 32), [6, 12], [3, 3], SAME);
        a_batch_the_parts_divide_in_two: conv32(6, (32, 32), [7, 21], [3, 3], STRIDE_2);
        few_channels_of_a_wide_filter: conv32(4, (3, 32), [12, 14], [7, 7], window([2, 2], [3, 3], [1, 1]));
        few_channels_of_a_small_filter: conv32(4, (16, 32), [12, 14], [3, 3], SAME);
        a_batch_of_1_whole: conv32(1, (32, 16), [9, 9], [3, 3], SAME);
        overhanging_channels_and_filters: conv32(4, (13, 10), [9, 11], [5, 3], window([1, 1], [2, 1], [1, 1]));
        channels_first: conv32(4, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst);
        gapped_rows: conv32(4, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::GappedRows);
        groups_whole: conv32(4, (64, 64), [9, 9], [3, 3], SAME).groups(4);
        conv_1d: conv32(4, (64, 32), [57], [3], SAME_1D);
        conv_3d_asymmetric: conv32(4, (16, 12), [7, 9, 7], [3, 3, 3], ASYMMETRIC_3D);
    }

    /// Half precision inputs, whose parts are summed in `f32`, of enough positions to be cut and
    /// of channels that fill the widest lines.
    #[test]
    fn every_listed_split_matches_in_half_precision() {
        let client = client();
        let conv = conv(8, (64, 32), [16, 18], [3, 3], SAME).values(Values::SixtyFourths);
        let mut served = 0;
        for split in SplitWeightGrad::list(&Hardware::from_client(&client)) {
            let strategy = ByStrategy(Strategy::SplitTile(split));
            let scope = Convolves::new(strategy, Declines::AsItStates);
            let attempt = scope.attempt(
                &client,
                &ConvCase {
                    conv,
                    pass: BackwardWeight,
                },
            );
            served += usize::from(attempt.map(|outcome| outcome.enforce()).is_ok());
        }
        assert!(served > 0, "no listed split serves the weight gradient");
    }

    #[test]
    fn half_precision_on_a_matrix_instruction() {
        let conv = conv(8, (64, 32), [6, 12], [3, 3], SAME);
        check(
            ConvRoutineKind::CubeStaged(None),
            Declines::AsItStates,
            conv,
        );
    }
}

fn client() -> Client {
    cubecl::test_device().client()
}

/// `shape` of `element`, all `value`, stored dense.
fn filled(client: &Client, shape: &[usize], value: f32) -> TensorHandle {
    let values = vec![value; shape.iter().product()];
    Conv::<2>::of(F16).store(client, shape, &values, Storage::Dense)
}

/// The inputs of `pass`: its lhs and rhs, and the output it writes.
fn inputs(
    pass: Pass,
    lhs: InputBinding,
    rhs: InputBinding,
    out: TensorBinding,
) -> ConvolutionInputs {
    match pass {
        Forward => ConvolutionInputs::Forward {
            input: lhs,
            weight: rhs,
            bias: None,
            out,
        },
        BackwardWeight => ConvolutionInputs::BackwardWeight {
            input: lhs,
            out_grad: rhs,
            weight_grad: out,
        },
        BackwardData => ConvolutionInputs::BackwardData {
            out_grad: lhs,
            weights: rhs,
            in_grad: out,
        },
    }
}

fn launch(
    strategy: &Strategy,
    client: &Client,
    inputs: ConvolutionInputs,
    args: Window,
) -> Result<(), String> {
    let elems = Conv::<2>::of(F16).matmul_elems();
    launch_ref::<2>(strategy, client, inputs, args, elems).map_err(|e| format!("{e:?}"))
}

/// A data gradient whose every cell sums `2048 + 1 - 2048` over the output channels: an `f16`
/// sum rounds the `1` away, an `f32` one keeps it. A routine that sums in the output's element
/// refuses it instead.
fn check_data_grad_sums_in_f32(strategy: Strategy) {
    const CHANNELS: usize = 16;
    let client = client();
    let conv = Conv::<2>::of(F16);
    let mut out_grad = vec![0.0; CHANNELS];
    out_grad[..3].copy_from_slice(&[2048.0, 1.0, -2048.0]);
    let out_grad = conv.store(&client, &[1, 1, 1, CHANNELS], &out_grad, Storage::Dense);
    let weights = filled(&client, &[CHANNELS, 1, 1, CHANNELS], 1.0);
    let in_grad = filled(&client, &[1, 1, 1, CHANNELS], UNTOUCHED);
    let binding = |tensor: &TensorHandle| InputBinding::new(tensor.clone().binding(), F16);
    let operands = inputs(
        BackwardData,
        binding(&out_grad),
        binding(&weights),
        in_grad.clone().binding(),
    );
    if launch(&strategy, &client, operands, VALID).is_err() {
        return;
    }
    let after = HostData::from_tensor_handle(&client, in_grad, HostDataType::F32);
    for channel in 0..CHANNELS {
        assert_eq!(after.get_f32(&[0, 0, 0, channel]), 1.0, "channel {channel}");
    }
}

#[test]
fn plane_window_data_grad_of_half_precision_sums_in_f32() {
    check_data_grad_sums_in_f32(plane_window());
}

#[test]
fn cube_staged_data_grad_of_half_precision_sums_in_f32() {
    check_data_grad_sums_in_f32(first_served());
}

/// The reason a refusal the routines name states.
fn why(declined: impl Into<Decline>) -> &'static str {
    match declined.into() {
        Decline::Unserved { why } => why,
        other => panic!("a refusal with no stated reason: {other:?}"),
    }
}

/// An output with no element has nothing to compute: the launch returns and writes nowhere, as
/// the sentinel the output's buffer starts as shows.
#[test]
fn an_empty_output_launches_nothing() {
    let client = client();
    let sentinel = filled(&client, &[1, 1, 1, 1], UNTOUCHED);
    let empty = TensorHandle::new(
        sentinel.handle.clone(),
        vec![1, 0, 0, 32],
        Strides::new(&[1, 1, 1, 1]),
        F16,
    );
    let dense = |shape: [usize; 4]| InputBinding::new(filled(&client, &shape, 1.0).binding(), F16);
    let operands = inputs(
        Forward,
        dense([1, 2, 2, 64]),
        dense([32, 3, 3, 64]),
        empty.binding(),
    );
    assert_eq!(launch(&first_served(), &client, operands, VALID), Ok(()));
    let after = HostData::from_tensor_handle(&client, sentinel, HostDataType::F32);
    assert_eq!(after.get_f32(&[0, 0, 0, 0]), UNTOUCHED);
}

/// `f32` inputs a caller lets be rounded to tf32, which holds the cases' values exactly. A device
/// with no tf32 or `f32` instruction of sixteen rows skips the cube staged cases, and one that offers
/// tf32 refuses none.
mod converted {
    use super::*;

    fn conv<const N: usize>(
        batch: usize,
        channels: (usize, usize),
        input: [usize; N],
        kernel: [usize; N],
        args: ConvolutionArgs<N>,
    ) -> Conv<N> {
        conv32(batch, channels, input, kernel, args).contracted_in(TF32)
    }

    cube! {
        forward, Forward;
        whole_channels: conv(2, (64, 64), [9, 9], [3, 3], SAME);
        stride_2: conv(2, (64, 32), [12, 15], [3, 3], STRIDE_2);
        dilation_2: conv(2, (64, 32), [12, 12], [3, 3], DILATION_2);
        overhanging_channels: conv(2, (12, 10), [9, 9], [3, 3], SAME);
        channels_first: conv(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::ChannelsFirst);
        offset: conv(2, (64, 32), [6, 7], [3, 3], SAME).stored(Storage::Offset);
        bias: conv(2, (64, 32), [9, 9], [3, 3], SAME).with_bias();
        groups_2: conv(2, (64, 64), [9, 9], [3, 3], SAME).groups(2);
    }

    cube_flattened! {
        forward_flattened, Forward;
        odd_map_three_batches: conv(3, (64, 32), [5, 9], [3, 3], SAME);
    }

    cube! {
        weight_grad, BackwardWeight;
        whole_channels: conv(2, (64, 64), [4, 12], [3, 3], SAME);
        stride_2: conv(2, (64, 32), [6, 20], [3, 3], STRIDE_2);
        channels_3: conv(2, (3, 10), [6, 12], [3, 3], SAME);
    }

    cube! {
        data_grad, BackwardData;
        whole_channels: conv(2, (64, 64), [6, 12], [3, 3], SAME);
        stride_2_odd: conv(2, (64, 32), [13, 11], [3, 3], STRIDE_2);
        dilation_2: conv(2, (64, 32), [8, 17], [3, 3], DILATION_2);
    }

    /// The plane window routine, which rounds nothing, still serves inputs that may be.
    #[test]
    fn plane_window_serves_them() {
        let conv = conv(2, (8, 12), [9, 9], [3, 3], SAME);
        let scope = Convolves::new(ByStrategy(plane_window()), Declines::Never);
        scope.check([ConvCase {
            conv,
            pass: Forward,
        }]);
    }
}

/// Each pass drops the bits tf32 has no room for, on a device that lists it: keeping those of either
/// input changes the sum, and a refusal there fails.
mod rounded {
    use super::*;
    use cubecl::zspace::Shape;
    use cubek_convolution::kernels::tiled::ConvTensors;
    use cubek_matmul::kernels::MatmulReading;

    const BATCHES: usize = 2;
    const SIZE: usize = 8;
    const CHANNELS: usize = 64;
    /// A quarter of tf32's step at 1, and an eighth of its step at 2.
    const DROPPED: f32 = 1.0 / 4096.0;

    /// How a caller allows its inputs to be rounded.
    #[derive(Debug, Clone, Copy)]
    enum Asks {
        ByRegisters,
        ByReading,
    }

    impl Asks {
        fn registers(self) -> ElemType {
            match self {
                Self::ByRegisters => TF32,
                Self::ByReading => F32,
            }
        }

        fn reading(self) -> MatmulReading {
            match self {
                Self::ByRegisters => MatmulReading::AsStored,
                Self::ByReading => MatmulReading::RoundedTf32,
            }
        }
    }

    /// The `pass` of a 1x1 convolution, each cell a sum of `terms` products of 1 and 2.
    fn check(pass: Pass, terms: usize, asks: Asks) {
        let client = cubecl::test_device().client();
        if !offers_tf32(&client) {
            TestOutcome::Validated(ValidationResult::Skipped(
                "the device offers no tf32 matrix instruction".to_string(),
            ))
            .enforce();
            return;
        }
        let map = Shape::from(vec![BATCHES, SIZE, SIZE, CHANNELS]);
        let weight = Shape::from(vec![CHANNELS, 1, 1, CHANNELS]);
        let filled = |shape: &Shape, value: f32| {
            let values = vec![value; shape.num_elements()];
            let handle = client.create_from_slice(bytemuck::cast_slice(&values));
            let tensor = TensorHandle::new_contiguous(shape.clone(), handle, F32);
            InputBinding::new(tensor.binding(), F32)
        };
        let [ones, twos] = [1.0, 2.0].map(|value| value + DROPPED);
        let out = match pass {
            BackwardWeight => weight.clone(),
            _ => map.clone(),
        };
        let written = TensorHandle::empty(&client, out, F32);
        let into = written.clone().binding();
        let inputs = match pass {
            Forward => ConvolutionInputs::Forward {
                input: filled(&map, ones),
                weight: filled(&weight, twos),
                bias: None,
                out: into,
            },
            BackwardWeight => ConvolutionInputs::BackwardWeight {
                input: filled(&map, ones),
                out_grad: filled(&map, twos),
                weight_grad: into,
            },
            BackwardData => ConvolutionInputs::BackwardData {
                out_grad: filled(&map, ones),
                weights: filled(&weight, twos),
                in_grad: into,
            },
        };
        let conv = Conv::<2>::of(F32).contracted_in(asks.registers());
        ConvTensors::of(&client, inputs, &VALID.windows(), conv.matmul_elems())
            .map(|tensors| tensors.with_reading(asks.reading()))
            .and_then(|tensors| {
                ConvRoutineKind::CubeStaged(None)
                    .launch_on(&Hardware::from_client(&client), tensors)
            })
            .expect("a device that lists tf32 rounds to it");
        let actual = HostData::from_tensor_handle(&client, written, HostDataType::F32);
        for cell in actual.iter_indices() {
            assert_eq!(actual.get_f32(&cell), 2.0 * terms as f32, "at {cell:?}");
        }
    }

    #[test]
    fn forward_drops_the_bits_tf32_lacks() {
        check(Forward, CHANNELS, Asks::ByRegisters);
    }

    #[test]
    fn a_forward_asked_by_its_reading_drops_the_bits_tf32_lacks() {
        check(Forward, CHANNELS, Asks::ByReading);
    }

    #[test]
    fn weight_grad_drops_the_bits_tf32_lacks() {
        check(BackwardWeight, BATCHES * SIZE * SIZE, Asks::ByRegisters);
    }

    #[test]
    fn data_grad_drops_the_bits_tf32_lacks() {
        check(BackwardData, CHANNELS, Asks::ByRegisters);
    }
}

/// A channels-first input and weight are read one element at a time along their strided channels.
#[test]
fn a_channels_first_operand_is_read_narrow() {
    let client = client();
    let conv = Conv::<2>::of(F32);
    let width = |storage: Storage| {
        let tensor = |shape: &[usize]| {
            let values = vec![0.0; shape.iter().product()];
            InputBinding::new(conv.store(&client, shape, &values, storage).binding(), F32)
        };
        let out = conv.store(
            &client,
            &[2, 6, 7, 32],
            &[0.0; 2 * 6 * 7 * 32],
            Storage::Dense,
        );
        let operands = inputs(
            Forward,
            tensor(&[2, 6, 7, 64]),
            tensor(&[32, 3, 3, 64]),
            out.binding(),
        );
        let tensors = cubek_convolution::kernels::tiled::ConvTensors::of(
            &client,
            operands,
            &SAME.windows(),
            conv.matmul_elems(),
        )
        .expect("a dense forward");
        let key = CubeStagedConvTuneKey::of(&tensors, &Hardware::from_client(&client));
        (key.lhs_width_elems, key.rhs_width_elems)
    };
    let dense = width(Storage::Dense);
    assert!(dense.0 > 1 && dense.1 > 1, "{dense:?}");
    assert_eq!(width(Storage::ChannelsFirst), (1, 1));
}
