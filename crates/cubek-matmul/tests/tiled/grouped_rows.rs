//! Row groups of a flat, unpadded activation against a packed stack: each row group reads and writes
//! only its own rows, so the poison the output starts as stays where no row group reaches. The
//! same row groups over a buffer of source rows each group gathers its rows from, against a float
//! stack. And batches each reading one slab whole, as a routed product does.

use core::num::NonZeroUsize;
use cubecl::{
    client::Client,
    ir::{ElemType, FloatKind},
    prelude::{CubeElement, Scalar},
    std::tensor::TensorHandle,
    tile::launch::Decline,
    zspace::Shape,
};
use cubek_matmul::Matmul;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutineSettings, CubeStagedMatmulRoutineSettings,
    HypercubeLastArrivalMatmulRoutineSettings, MATMUL_BLOCK_SCALED_STEP_UNWHOLE,
    MATMUL_BOX_OTHER_THAN_ROW_GROUP, MATMUL_GROUPED_ROWS_SWIZZLED, MATMUL_PACKED_WALK_PAST_K,
    MATMUL_ROW_SCALES_IN_A_RING, MatmulIndexTable, MatmulPrepared, MatmulRoutineSettings,
    MatmulTensors, PLANE_SHUFFLE_PERSISTENT_BATCHED, PlaneShuffleMatmulRoutineSettings, RowGroups,
};
use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernel;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::matmul::{MATMUL_READS_UNCLOSED, MatmulOperand};
use cubek_std::microkernel::Microkernel;
use cubek_std::{Hardware, NVFP4_BLOCK, block_scaled_nvfp4};
use cubek_test_utils::{
    HostData, HostDataVec, HostMatmul, ScopeChecker, TestOutcome, ValidationResult,
};
use half::f16;

use crate::matmul::Declines;
use crate::tiled::packed::fp8::{Fp8Layout, Fp8Rows};
use crate::tiled::packed::{PackedFormat, PackedSlabs, PackedSlabsSpec};
use crate::tiled::{ByRoutine, RoutineProduct, upload, used_workspace, uses_workspace};

const SLABS: usize = 4;
const N: usize = 96;
/// Rows past the last row group, which none covers.
const UNCOVERED_ROWS: usize = 7;

/// The row groups over a stack of packed slabs `k` deep, none longer than `max_rows`.
#[derive(Debug, Clone)]
struct GroupedRowsProduct {
    format: PackedFormat,
    k: usize,
    max_rows: usize,
}

impl GroupedRowsProduct {
    /// Each row group's `(rows, slab)`: an empty first one, one ending mid-tile, an empty middle
    /// one, a full one, one on the slab past the stack and an empty sentinel.
    fn sizes(&self) -> [(usize, usize); 6] {
        let max = self.max_rows;
        [
            (0, 0),
            (max - 1, 1),
            (0, 2),
            (max, 2),
            (2, SLABS),
            (0, SLABS),
        ]
    }

    /// Each row group's `(start, end, slab)`.
    fn groups(&self) -> Vec<(usize, usize, u32)> {
        groups_of(&self.sizes())
    }

    fn rows(&self) -> usize {
        self.sizes().iter().map(|(rows, _)| rows).sum::<usize>() + UNCOVERED_ROWS
    }

    fn stack(&self) -> PackedSlabsSpec {
        PackedSlabsSpec {
            format: self.format,
            operand: MatmulOperand::Rhs,
            slabs: SLABS,
            rows: N,
            k: self.k,
            seed: 2,
        }
    }

    fn activation(&self) -> Vec<f16> {
        activation(self.rows() * self.k, (7919, 104_729, 2003))
    }
}

/// `len` activations in `[-1, 1)`, the `i`-th `(i · step + start) mod modulus` scaled over the
/// modulus.
fn activation(len: usize, (step, start, modulus): (usize, usize, usize)) -> Vec<f16> {
    let half = modulus as f32 / 2.;
    (0..len)
        .map(|i| f16::from_f32(((i * step + start) % modulus) as f32 / half - 1.))
        .collect()
}

/// Each row group's `(start, end, slab)`, from its `(rows, slab)`.
fn groups_of(sizes: &[(usize, usize)]) -> Vec<(usize, usize, u32)> {
    let ends = sizes.iter().scan(0, |end, &(rows, _)| {
        *end += rows;
        Some(*end)
    });
    ends.zip(sizes)
        .map(|(end, &(rows, slab))| (end - rows, end, slab as u32))
        .collect()
}

/// The table of `groups` over the stack of slabs: each group's slab and end, and the table of
/// source rows where the lhs is gathered.
fn slab_table(
    client: &Client,
    groups: &[(usize, usize, u32)],
    max_rows: usize,
    source_rows: Option<PlainTensor>,
) -> MatmulIndexTable {
    let column = |at: fn(&(usize, usize, u32)) -> u32| {
        upload(
            client,
            &[groups.len()],
            &groups.iter().map(at).collect::<Vec<_>>(),
        )
    };
    MatmulIndexTable::Slab {
        slabs: SLABS,
        entries: column(|group| group.2),
        groups: Some(RowGroups {
            ends: column(|group| group.1 as u32),
            max_rows: NonZeroUsize::new(max_rows).expect("row groups hold rows"),
            source_rows,
        }),
    }
}

impl RoutineProduct for GroupedRowsProduct {
    fn launch(
        &self,
        hw: &Hardware,
        client: &Client,
        settings: MatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline> {
        let rows = self.rows();
        let lhs = upload(client, &[rows, self.k], &self.activation());
        let rhs = PackedSlabs::new(client, self.stack()).stack();
        let table = slab_table(client, &self.groups(), self.max_rows, None);
        let (out, bound) = Self::poisoned(client, Shape::from(vec![rows, N]), lhs.elem());
        let lhs = StoredTensor::plain(lhs);
        let tensors = MatmulTensors::indexed(client, lhs, rhs, table, bound, settings.rows_kind())?;
        let tensors = if uses_workspace(settings) {
            match Matmul::workspace_bytes_for_problem(hw, &tensors.problem()) {
                Some(bytes) => tensors.with_workspace(used_workspace(client, bytes)),
                None => tensors,
            }
        } else {
            tensors
        };
        let prepared = MatmulPrepared::prepare(hw, &tensors.problem(), settings)?;
        prepared.launch(&tensors)?;
        Ok(out)
    }

    fn reference(&self) -> HostData {
        let lhs: Vec<f32> = self.activation().iter().map(|half| half.to_f32()).collect();
        let stack = self.stack().dequantized();
        let rows = self.rows();
        let mut out = vec![f32::NAN; rows * N];
        for (start, end, slab) in self.groups() {
            let group_rows = end - start;
            if group_rows == 0 {
                continue;
            }
            if slab as usize >= SLABS {
                out[start * N..end * N].fill(0.0);
                continue;
            }
            let group_lhs = HostData::row_major(
                HostDataVec::F32(lhs[start * self.k..end * self.k].to_vec()),
                Shape::new([group_rows, self.k]),
            );
            let stack_ref = &stack;
            let slab_rhs_vals: Vec<f32> = (0..self.k)
                .flat_map(|k| (0..N).map(move |j| stack_ref.cell(slab as usize, k, j)))
                .collect();
            let slab_rhs =
                HostData::row_major(HostDataVec::F32(slab_rhs_vals), Shape::new([self.k, N]));
            let group_out =
                HostMatmul::evaluate(&group_lhs, &slab_rhs, ElemType::Float(FloatKind::F32), None);
            let HostDataVec::F32(vals) = group_out.data else {
                unreachable!("F32 output requested")
            };
            out[start * N..end * N].copy_from_slice(&vals);
        }
        HostData::row_major(HostDataVec::F32(out), Shape::from(vec![rows, N]))
    }

    fn tolerance(&self) -> f32 {
        1e-2
    }
}

/// Every plane shuffle setting that serves the product writes the rows of each row group and nothing
/// else. The others refuse only for what the device lacks, no microkernel among its planes
/// included, or for a capped launch, which takes no batches.
#[test]
fn plane_shuffle_settings_write_only_the_rows_of_each_row_group() {
    let shuffle = ByRoutine::new(Declines::AsItStates);
    let products = [128, 160].map(|k| GroupedRowsProduct {
        format: PackedFormat::Nvfp4,
        k,
        max_rows: 4,
    });
    let settings = PlaneShuffleMatmulRoutineSettings::indexed_packed_list(shuffle.hw());
    attempt_and_settle(
        &shuffle,
        shuffle.at(settings, &products),
        plane_shuffle_declines,
        |why| *why == PLANE_SHUFFLE_PERSISTENT_BATCHED,
    );
}

/// A cube holds a row group in one box, so only the products whose `max_rows` is as tall as the
/// box launch: at least one must, and each that does writes only the rows of each row group.
#[test]
fn cube_staged_writes_only_the_rows_of_each_row_group_a_box_holds() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let products = [16, 32, 64, 128].map(|max_rows| GroupedRowsProduct {
        format: PackedFormat::Nvfp4,
        k: 128,
        max_rows,
    });
    let settings = [CubeStagedMatmulRoutineSettings::PACKED];
    attempt_and_settle(
        &staged,
        staged.at(settings, &products),
        |why| *why == microkernel_declines::<CubeStagedMatmulMicrokernel>(),
        |why| *why == MATMUL_BOX_OTHER_THAN_ROW_GROUP,
    );
}

/// A stack under one outer scale a row, each slab's own, which a launch multiplies into the values
/// as it reads them: each row group reads its slab's scales.
#[test]
fn plane_shuffle_row_groups_read_their_slabs_row_scales() {
    let shuffle = ByRoutine::new(Declines::AsItStates);
    let products = [128, 160].map(|k| GroupedRowsProduct {
        format: PackedFormat::Nvfp4RowFactoredWide,
        k,
        max_rows: 4,
    });
    let settings = PlaneShuffleMatmulRoutineSettings::indexed_packed_list(shuffle.hw());
    attempt_and_settle(
        &shuffle,
        shuffle.at(settings, &products),
        plane_shuffle_declines,
        capped_launch_declines,
    );
}

/// [`plane_shuffle_row_groups_read_their_slabs_row_scales`] for the staged cube.
#[test]
fn cube_staged_row_groups_read_their_slabs_row_scales() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let products = [16, 32, 64, 128].map(|max_rows| GroupedRowsProduct {
        format: PackedFormat::Nvfp4RowFactoredWide,
        k: 128,
        max_rows,
    });
    let settings = cube_staged_packed_settings();
    attempt_and_settle(
        &staged,
        staged.at(settings, &products),
        |why| *why == microkernel_declines::<CubeStagedMatmulMicrokernel>(),
        over_stack_of(
            PackedFormat::Nvfp4RowFactoredWide,
            staged_row_group_declines,
        ),
    );
}

/// Batches of a few rows each, every batch reading the slab of a packed stack its entry names, the
/// last entry past the stack, so its batch sums nothing.
#[derive(Debug, Clone)]
struct RoutedProduct {
    format: PackedFormat,
    k: usize,
    rows: usize,
}

impl RoutedProduct {
    /// Each batch's slab: every slab, one twice, and one past the stack.
    const ENTRIES: [u32; 6] = [2, 0, 3, 2, 1, SLABS as u32];

    fn stack(&self) -> PackedSlabsSpec {
        PackedSlabsSpec {
            format: self.format,
            operand: MatmulOperand::Rhs,
            slabs: SLABS,
            rows: N,
            k: self.k,
            seed: 4,
        }
    }

    fn batches(&self) -> usize {
        Self::ENTRIES.len()
    }

    fn activation(&self) -> Vec<f16> {
        activation(self.batches() * self.rows * self.k, (6007, 7919, 1999))
    }
}

impl RoutineProduct for RoutedProduct {
    fn launch(
        &self,
        hw: &Hardware,
        client: &Client,
        settings: MatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline> {
        let batches = self.batches();
        let lhs = upload(client, &[batches, self.rows, self.k], &self.activation());
        let rhs = PackedSlabs::new(client, self.stack()).stack();
        let table = MatmulIndexTable::Slab {
            slabs: SLABS,
            entries: upload(client, &[batches], &Self::ENTRIES),
            groups: None,
        };
        let shape = Shape::from(vec![batches, self.rows, N]);
        let (out, bound) = Self::poisoned(client, shape, lhs.elem());
        let lhs = StoredTensor::plain(lhs);
        let tensors = MatmulTensors::indexed(client, lhs, rhs, table, bound, settings.rows_kind())?;
        let prepared = MatmulPrepared::prepare(hw, &tensors.problem(), settings)?;
        prepared.launch(&tensors)?;
        Ok(out)
    }

    fn reference(&self) -> HostData {
        let lhs: Vec<f32> = self.activation().iter().map(|half| half.to_f32()).collect();
        let stack = self.stack().dequantized();
        let (rows, k) = (self.rows, self.k);
        let out = Self::ENTRIES
            .iter()
            .enumerate()
            .flat_map(|(batch, &slab)| {
                (0..rows * N).map(move |at| (batch, slab as usize, at / N, at % N))
            })
            .map(|(batch, slab, row, j)| match slab < SLABS {
                true => (0..k)
                    .map(|kk| lhs[(batch * rows + row) * k + kk] * stack.cell(slab, kk, j))
                    .sum(),
                false => 0.,
            })
            .collect();
        let shape = Shape::from(vec![self.batches(), rows, N]);
        HostData::row_major(HostDataVec::F32(out), shape)
    }

    fn tolerance(&self) -> f32 {
        match self.format {
            PackedFormat::Nvfp4RowFactoredOdd => ODD_SCALES_TOLERANCE,
            _ => 1e-2,
        }
    }
}

/// The tolerance of a routed product whose row scales are no power of two: it covers rounding each
/// value, kept under the product of its block scale and its row's, to the `f16` it is decoded in.
const ODD_SCALES_TOLERANCE: f32 = 0.1;

/// The formats the stacks of the routed products are built in: NVFP4 under one scale over the stack,
/// and under one a row spread wide and no power of two.
const ROUTED_FORMATS: [PackedFormat; 3] = [
    PackedFormat::Nvfp4,
    PackedFormat::Nvfp4RowFactoredWide,
    PackedFormat::Nvfp4RowFactoredOdd,
];

/// The routed products over a stack of `format`: one row and three, at a depth of whole blocks and
/// at one past a power of two.
fn routed_products(format: PackedFormat) -> [RoutedProduct; 2] {
    [(1, 128), (3, 160)].map(|(rows, k)| RoutedProduct { format, k, rows })
}

/// Routed batches over each of [`ROUTED_FORMATS`] at every plane shuffle setting that reads a
/// table: each batch multiplies in its own slab's scales, and each format launches.
#[test]
fn plane_shuffle_routed_batches_read_their_slabs_scales() {
    let shuffle = ByRoutine::new(Declines::AsItStates);
    for format in ROUTED_FORMATS {
        let settings = PlaneShuffleMatmulRoutineSettings::indexed_packed_list(shuffle.hw());
        attempt_and_settle(
            &shuffle,
            shuffle.at(settings, &routed_products(format)),
            plane_shuffle_declines,
            capped_launch_declines,
        );
    }
}

/// What the plane shuffle declines over a table: a capped launch, which walks no batches.
fn capped_launch_declines(why: &Decline) -> bool {
    *why == PLANE_SHUFFLE_PERSISTENT_BATCHED
}

/// The settings the staged cube races on the test device against a stack it decodes: its packed
/// settings, the one-step boxes among them.
fn cube_staged_packed_settings() -> Vec<CubeStagedMatmulRoutineSettings> {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    CubeStagedMatmulRoutineSettings::packed_list(&hw)
}

/// What the staged cube's packed settings decline over a small stack read in row groups: a box
/// other than one row group, cubes taken in bands of cut rows, and a stage deeper than what is
/// left of `K`.
fn staged_row_group_declines(why: &Decline) -> bool {
    *why == MATMUL_BLOCK_SCALED_STEP_UNWHOLE
        || *why == MATMUL_BOX_OTHER_THAN_ROW_GROUP
        || *why == MATMUL_GROUPED_ROWS_SWIZZLED
        || *why == MATMUL_PACKED_WALK_PAST_K
}

/// What the staged cube's packed settings decline over a small routed stack: a box whose step its
/// `n` or `k` is no whole number of, and a stage deeper than what is left of `K`.
fn staged_routed_declines(why: &Decline) -> bool {
    *why == MATMUL_READS_UNCLOSED || *why == MATMUL_PACKED_WALK_PAST_K
}

/// `declines`, and over a stack of a `format` scaled by row, a ring's refusal of it.
fn over_stack_of(
    format: PackedFormat,
    declines: fn(&Decline) -> bool,
) -> impl Fn(&Decline) -> bool {
    move |why| declines(why) || (format.scaled_by_row() && *why == MATMUL_ROW_SCALES_IN_A_RING)
}

/// [`plane_shuffle_routed_batches_read_their_slabs_scales`] for the staged cube, at its packed
/// settings.
#[test]
fn cube_staged_routed_batches_read_their_slabs_scales() {
    let staged = ByRoutine::new(Declines::AsItStates);
    for format in ROUTED_FORMATS {
        attempt_and_settle(
            &staged,
            staged.at(cube_staged_packed_settings(), &routed_products(format)),
            |why| *why == microkernel_declines::<CubeStagedMatmulMicrokernel>(),
            over_stack_of(format, staged_routed_declines),
        );
    }
}

/// The element a gathered product reads and writes.
#[derive(Debug, Clone, Copy)]
enum GatheredElement {
    F32,
    F16,
}

impl GatheredElement {
    /// `value` as this element holds it.
    fn rounded(self, value: f32) -> f32 {
        match self {
            Self::F32 => value,
            Self::F16 => f16::from_f32(value).to_f32(),
        }
    }

    /// `values` uploaded as a dense tensor of `shape` in this element.
    fn upload(self, client: &Client, shape: &[usize], values: &[f32]) -> PlainTensor {
        fn held<E: CubeElement + Scalar>(
            client: &Client,
            shape: &[usize],
            values: &[f32],
            convert: fn(f32) -> E,
        ) -> PlainTensor {
            upload(
                client,
                shape,
                &values.iter().map(|v| convert(*v)).collect::<Vec<_>>(),
            )
        }
        match self {
            Self::F32 => held(client, shape, values, |value| value),
            Self::F16 => held(client, shape, values, f16::from_f32),
        }
    }

    fn tolerance(self) -> f32 {
        match self {
            Self::F32 => 2e-2,
            Self::F16 => 6e-2,
        }
    }
}

/// The stack of slabs a gathered product reads.
#[derive(Debug, Clone, Copy)]
enum GatheredStack {
    /// A float stack, in the element the activation is in.
    Float(GatheredElement),
    /// A packed stack beside an f16 activation.
    Packed(PackedFormat),
    /// A packed stack beside an activation packed in its format, the product written in f16.
    PackedRows(PackedFormat),
    /// [`PackedRows`](Self::PackedRows), the rows where their source left them, each read through
    /// the table of source rows.
    PackedPool(PackedFormat),
    /// A packed stack beside an activation of `e4m3` under one scale a row, the product written in
    /// f16, the rows in group order.
    Fp8Rows(PackedFormat),
    /// [`Fp8Rows`](Self::Fp8Rows), the rows where their source left them, each read through the
    /// table of source rows.
    Fp8Pool(PackedFormat),
}

impl GatheredStack {
    /// Whether each row is read where its source left it, through the table of source rows.
    fn gathers(self) -> bool {
        !matches!(self, Self::PackedRows(_) | Self::Fp8Rows(_))
    }
}

/// What the table of source rows holds where a group ends before its tile does.
#[derive(Debug, Clone, Copy)]
enum SourcePadding {
    /// A source row there is.
    InRange,
    /// `u32::MAX`, past every source row.
    PastSources,
}

/// Row tiles of at most `max_rows` rows over a stack of slabs, one slab spanning three consecutive
/// tiles, each tile's rows read from a buffer of source rows in shuffled order, a few of them
/// read twice.
#[derive(Debug, Clone)]
struct GatheredRowsProduct {
    stack: GatheredStack,
    k: usize,
    max_rows: usize,
    padding: SourcePadding,
    /// The bytes a row of the activation's block scales is stored in, where an allocator pads it.
    scale_pitch_bytes: Option<usize>,
}

impl GatheredRowsProduct {
    /// The element the activation is in.
    fn element(&self) -> GatheredElement {
        match self.stack {
            GatheredStack::Float(element) => element,
            GatheredStack::Packed(_)
            | GatheredStack::PackedRows(_)
            | GatheredStack::PackedPool(_)
            | GatheredStack::Fp8Rows(_)
            | GatheredStack::Fp8Pool(_) => GatheredElement::F16,
        }
    }

    fn packed_slabs(&self, format: PackedFormat) -> PackedSlabsSpec {
        PackedSlabsSpec {
            format,
            operand: MatmulOperand::Rhs,
            slabs: SLABS,
            rows: N,
            k: self.k,
            seed: 2,
        }
    }

    /// Each row tile's `(rows, slab)`: an empty first one, one ending mid-tile, an empty one, a full
    /// one, three consecutive ones of one slab whose last is padded, and an empty sentinel.
    fn sizes(&self) -> [(usize, usize); 8] {
        let max = self.max_rows;
        [
            (0, 0),
            (max - 1, 1),
            (0, 2),
            (max, 2),
            (max, SLABS - 1),
            (max, SLABS - 1),
            (2, SLABS - 1),
            (0, 0),
        ]
    }

    /// Each row group's `(start, end, slab)`.
    fn groups(&self) -> Vec<(usize, usize, u32)> {
        groups_of(&self.sizes())
    }

    fn rows(&self) -> usize {
        self.sizes().iter().map(|(rows, _)| rows).sum::<usize>() + UNCOVERED_ROWS
    }

    /// Fewer source rows than output rows, so some are read twice, and some may be read by none.
    fn sources(&self) -> usize {
        match self.stack.gathers() {
            false => self.rows(),
            true => self.rows() - UNCOVERED_ROWS - 3,
        }
    }

    /// The source row the sorted row `row` reads.
    fn source_of(&self, row: usize) -> usize {
        match self.stack.gathers() {
            false => row,
            true => (row * 5 + 2) % self.sources(),
        }
    }

    /// The table of source rows: each group's rows as `source_of` says, and `padding` where the
    /// group ends before the tile does.
    fn source_rows(&self) -> Vec<u32> {
        self.groups()
            .iter()
            .flat_map(|&(start, end, _)| {
                (0..self.max_rows).map(move |i| match start + i < end {
                    true => self.source_of(start + i) as u32,
                    false => self.padding_at(i),
                })
            })
            .collect()
    }

    /// The entry past a group's end at row `i` of its tile.
    fn padding_at(&self, i: usize) -> u32 {
        match self.padding {
            SourcePadding::InRange => ((i * 11) % self.sources()) as u32,
            SourcePadding::PastSources => u32::MAX,
        }
    }

    fn values(&self, count: usize, salt: usize) -> Vec<f32> {
        (0..count)
            .map(|i| {
                let value = ((i * 7919 + salt * 104_729) % 2003) as f32 / 1001.5 - 1.;
                self.element().rounded(value)
            })
            .collect()
    }

    /// The activation the product reads, as the device holds it.
    fn activation(&self) -> Vec<f32> {
        match self.stack {
            GatheredStack::PackedRows(format) | GatheredStack::PackedPool(format) => {
                self.held_activation(format)
            }
            GatheredStack::Fp8Rows(_) | GatheredStack::Fp8Pool(_) => self.fp8_rows().dequantized(),
            _ => self.values(self.sources() * self.k, 1),
        }
    }

    /// What the packed activation holds, row-major.
    fn held_activation(&self, format: PackedFormat) -> Vec<f32> {
        let held = self.packed_rows(format).dequantized();
        (0..self.sources())
            .flat_map(|row| (0..self.k).map(move |k| (row, k)))
            .map(|(row, k)| held.cell(0, k, row))
            .collect()
    }

    fn fp8_rows(&self) -> Fp8Rows {
        Fp8Rows::of([self.sources(), self.k])
    }

    fn packed_rows(&self, format: PackedFormat) -> PackedSlabsSpec {
        PackedSlabsSpec {
            format,
            operand: MatmulOperand::Lhs,
            slabs: 1,
            rows: self.sources(),
            k: self.k,
            seed: 1,
        }
    }

    /// The activation on the device.
    fn lhs(&self, client: &Client) -> StoredTensor {
        match self.stack {
            GatheredStack::PackedRows(format) | GatheredStack::PackedPool(format) => {
                PackedSlabs::pitched(client, self.packed_rows(format), self.scale_pitch_bytes)
                    .matrix()
            }
            GatheredStack::Fp8Rows(_) | GatheredStack::Fp8Pool(_) => {
                self.fp8_rows().stored(client, Fp8Layout::Rows)
            }
            _ => StoredTensor::plain(self.element().upload(
                client,
                &[self.sources(), self.k],
                &self.activation(),
            )),
        }
    }

    /// The stack on the device.
    fn stack(&self, client: &Client) -> StoredTensor {
        match self.stack {
            GatheredStack::Float(element) => StoredTensor::plain(element.upload(
                client,
                &[SLABS, self.k, N],
                &self.values(SLABS * self.k * N, 2),
            )),
            GatheredStack::Packed(format)
            | GatheredStack::PackedRows(format)
            | GatheredStack::PackedPool(format)
            | GatheredStack::Fp8Rows(format)
            | GatheredStack::Fp8Pool(format) => {
                PackedSlabs::new(client, self.packed_slabs(format)).stack()
            }
        }
    }

    /// Every cell of the stack, `[slab, k, j]`, as the device holds it.
    fn stack_cells(&self) -> Vec<f32> {
        match self.stack {
            GatheredStack::Float(_) => self.values(SLABS * self.k * N, 2),
            GatheredStack::Packed(format)
            | GatheredStack::PackedRows(format)
            | GatheredStack::PackedPool(format)
            | GatheredStack::Fp8Rows(format)
            | GatheredStack::Fp8Pool(format) => self.dequantized_cells(format),
        }
    }

    fn dequantized_cells(&self, format: PackedFormat) -> Vec<f32> {
        let dequantized = self.packed_slabs(format).dequantized();
        (0..SLABS)
            .flat_map(|slab| (0..self.k).map(move |k| (slab, k)))
            .flat_map(|(slab, k)| (0..N).map(move |j| (slab, k, j)))
            .map(|(slab, k, j)| dequantized.cell(slab, k, j))
            .collect()
    }
}

impl RoutineProduct for GatheredRowsProduct {
    fn launch(
        &self,
        hw: &Hardware,
        client: &Client,
        settings: MatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline> {
        let lhs = self.lhs(client);
        let rhs = self.stack(client);
        let groups = self.groups();
        let source_rows = upload(client, &[groups.len(), self.max_rows], &self.source_rows());
        let table = slab_table(
            client,
            &groups,
            self.max_rows,
            self.stack.gathers().then_some(source_rows),
        );
        let element = match self.element() {
            GatheredElement::F32 => ElemType::Float(FloatKind::F32),
            GatheredElement::F16 => ElemType::Float(FloatKind::F16),
        };
        let (out, bound) = Self::poisoned(client, Shape::from(vec![self.rows(), N]), element);
        let tensors = MatmulTensors::indexed(client, lhs, rhs, table, bound, settings.rows_kind())?;
        let prepared = MatmulPrepared::prepare(hw, &tensors.problem(), settings)?;
        prepared.launch(&tensors)?;
        Ok(out)
    }

    fn reference(&self) -> HostData {
        let (lhs, stack) = (self.activation(), self.stack_cells());
        let rows = self.rows();
        let mut out = vec![f32::NAN; rows * N];
        for (start, end, slab) in self.groups() {
            let group_rows = end - start;
            if group_rows == 0 {
                continue;
            }
            let gathered_lhs: Vec<f32> = (start..end)
                .flat_map(|row| {
                    let source = self.source_of(row);
                    lhs[source * self.k..(source + 1) * self.k].iter().copied()
                })
                .collect();
            let group_lhs = HostData::row_major(
                HostDataVec::F32(gathered_lhs),
                Shape::new([group_rows, self.k]),
            );
            let slab_offset = slab as usize * self.k * N;
            let slab_rhs = HostData::row_major(
                HostDataVec::F32(stack[slab_offset..slab_offset + self.k * N].to_vec()),
                Shape::new([self.k, N]),
            );
            let group_out =
                HostMatmul::evaluate(&group_lhs, &slab_rhs, ElemType::Float(FloatKind::F32), None);
            let HostDataVec::F32(vals) = group_out.data else {
                unreachable!("F32 output requested")
            };
            out[start * N..end * N].copy_from_slice(&vals);
        }
        HostData::row_major(HostDataVec::F32(out), Shape::from(vec![rows, N]))
    }

    fn tolerance(&self) -> f32 {
        self.element().tolerance()
    }
}

/// Every plane shuffle setting that serves the product writes the gathered rows of each row group
/// and nothing else, a slab spanning several tiles included, and whatever the table holds past
/// each group's end.
#[test]
fn plane_shuffle_gathers_the_rows_of_each_row_group() {
    let shuffle = ByRoutine::new(Declines::AsItStates);
    let shapes = [
        (128, SourcePadding::InRange),
        (160, SourcePadding::InRange),
        (128, SourcePadding::PastSources),
    ];
    let products = [GatheredElement::F32, GatheredElement::F16]
        .into_iter()
        .flat_map(|element| {
            shapes.map(|(k, padding)| GatheredRowsProduct {
                stack: GatheredStack::Float(element),
                k,
                max_rows: 4,
                padding,
                scale_pitch_bytes: None,
            })
        })
        .collect::<Vec<_>>();
    let settings = [PlaneShuffleMatmulRoutineSettings::DEFAULT];
    attempt_and_settle(
        &shuffle,
        shuffle.at(settings, &products),
        |why| *why == microkernel_declines::<PlaneShuffleMatmulMicrokernel>(),
        |_| false,
    );
}

/// A cube holds a row group in one box, so only the products whose `max_rows` is as tall as the
/// box launch: at least one must, and each that does writes the gathered rows of each row group
/// and nothing else.
#[test]
fn cube_staged_gathers_the_rows_of_each_row_group_a_box_holds() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let products = [GatheredElement::F32, GatheredElement::F16]
        .into_iter()
        .flat_map(|element| {
            [16, 32, 64, 128].map(|max_rows| GatheredRowsProduct {
                stack: GatheredStack::Float(element),
                k: 128,
                max_rows,
                padding: SourcePadding::InRange,
                scale_pitch_bytes: None,
            })
        })
        .collect::<Vec<_>>();
    let settings = [CubeStagedMatmulRoutineSettings::DEFAULT];
    attempt_and_settle(
        &staged,
        staged.at(settings, &products),
        |why| *why == microkernel_declines::<CubeStagedMatmulMicrokernel>(),
        |why| *why == MATMUL_BOX_OTHER_THAN_ROW_GROUP,
    );
}

/// The formats the packed stacks of the gathered products are built in: NVFP4, blocks of 16, under
/// one scale over the stack and under one a row, and MXFP4, blocks of 32.
const GATHERED_FORMATS: [PackedFormat; 3] = [
    PackedFormat::Nvfp4,
    PackedFormat::Mxfp4,
    PackedFormat::Nvfp4RowFactored,
];

/// Every plane shuffle setting that serves a packed stack writes the gathered rows of each row
/// group and nothing else.
#[test]
fn plane_shuffle_gathers_the_rows_of_each_row_group_over_a_packed_stack() {
    let shuffle = ByRoutine::new(Declines::AsItStates);
    for format in GATHERED_FORMATS {
        let products = [128, 160].map(|k| GatheredRowsProduct {
            stack: GatheredStack::Packed(format),
            k,
            max_rows: 4,
            padding: SourcePadding::InRange,
            scale_pitch_bytes: None,
        });
        let settings = PlaneShuffleMatmulRoutineSettings::indexed_packed_list(shuffle.hw());
        attempt_and_settle(
            &shuffle,
            shuffle.at(settings, &products),
            plane_shuffle_declines,
            capped_launch_declines,
        );
    }
}

/// A cube holds a row group in one box, so only the products whose `max_rows` is as tall as the
/// box launch, here over a packed stack at the depth the flat-row test uses: at least one must, and
/// each that does writes the gathered rows of each row group and nothing else.
#[test]
fn cube_staged_gathers_the_rows_of_each_row_group_a_box_holds_over_a_packed_stack() {
    let staged = ByRoutine::new(Declines::AsItStates);
    for format in [PackedFormat::Nvfp4, PackedFormat::Nvfp4RowFactored] {
        let products = [16, 32, 64, 128].map(|max_rows| GatheredRowsProduct {
            stack: GatheredStack::Packed(format),
            k: 128,
            max_rows,
            padding: SourcePadding::InRange,
            scale_pitch_bytes: None,
        });
        attempt_and_settle(
            &staged,
            staged.at(cube_staged_packed_settings(), &products),
            |why| *why == microkernel_declines::<CubeStagedMatmulMicrokernel>(),
            over_stack_of(format, staged_row_group_declines),
        );
    }
}

/// Launches `scope` on every case, enforcing each that launches, and settles the refusals
/// ([`settle`]).
fn attempt_and_settle<S: ScopeChecker>(
    scope: &S,
    cases: impl IntoIterator<Item = S::Case>,
    lacking: fn(&Decline) -> bool,
    expected: impl Fn(&Decline) -> bool,
) {
    let (launched, refused) = scope.attempt_all(cases);
    settle(launched, &refused, lacking, expected);
}

/// Checks every refusal is for what the device lacks, which `lacking` adds to, or one `expected`
/// names, and skips where no case launched, provided the device refused them all.
fn settle(
    launched: usize,
    refused: &[Decline],
    lacking: fn(&Decline) -> bool,
    expected: impl Fn(&Decline) -> bool,
) {
    assert!(
        refused
            .iter()
            .all(|why| refused_by_device(why) || lacking(why) || expected(why)),
        "refused: {refused:?}"
    );
    if launched == 0 {
        skip_refused_by_device(refused, lacking);
    }
}

/// A skip, provided every refusal is for what the device lacks.
fn skip_refused_by_device(refused: &[Decline], lacking: fn(&Decline) -> bool) {
    assert!(
        refused
            .iter()
            .all(|why| refused_by_device(why) || lacking(why)),
        "refused: {refused:?}"
    );
    let skipped = ValidationResult::Skipped("the device refuses every setting".into());
    TestOutcome::Validated(skipped).enforce();
}

/// Grouped rows over an NVFP4 stack on `CubeShuffleMatmulRoutineSettings`: settings that admit
/// grouped rows match the host reference, and unsupported settings skip cleanly.
#[test]
fn cube_shuffle_grouped_rows_answer_or_decline() {
    let shuffle = ByRoutine::new(Declines::AsItStates);
    let products = [128, 160].map(|k| GroupedRowsProduct {
        format: PackedFormat::Nvfp4,
        k,
        max_rows: 4,
    });
    let settings = CubeShuffleMatmulRoutineSettings::packed_list(shuffle.hw());
    shuffle.check(shuffle.at(settings, &products));
}

/// Grouped rows over an NVFP4 stack on `HypercubeLastArrivalMatmulRoutineSettings`: settings that
/// admit grouped rows match the host reference, and unsupported settings skip cleanly.
#[test]
fn hypercube_last_arrival_grouped_rows_answer_or_decline() {
    let hypercube = ByRoutine::new(Declines::AsItStates);
    let products = [16, 32, 64, 128].map(|max_rows| GroupedRowsProduct {
        format: PackedFormat::Nvfp4,
        k: 128,
        max_rows,
    });
    let settings = HypercubeLastArrivalMatmulRoutineSettings::packed_list(hypercube.hw());
    hypercube.check(hypercube.at(settings, &products));
}

/// What a routine declines where the device runs none of its microkernel's planes.
fn microkernel_declines<M: Microkernel>() -> Decline {
    Decline::Unserved { why: M::DECLINE }
}

/// Whether `why` is a microkernel decline for the plane shuffle, for plain or packed settings.
fn plane_shuffle_declines(why: &Decline) -> bool {
    *why == microkernel_declines::<PlaneShuffleMatmulMicrokernel>()
        || *why
            == Decline::Unserved {
                why: PlaneShuffleMatmulMicrokernel::decline(
                    &PlaneShuffleMatmulRoutineSettings::PACKED_BY_BLOCK.microkernel,
                ),
            }
}

/// Whether `why` names something the device lacks rather than something the product breaks.
fn refused_by_device(why: &Decline) -> bool {
    matches!(
        why,
        Decline::CubePastDevice { .. }
            | Decline::CubeShapePastDevice { .. }
            | Decline::GridPastDevice { .. }
            | Decline::SharedMemoryPastDevice { .. }
            | Decline::PlanesUnavailable
            | Decline::ImprecisePlaneDim { .. }
    )
}

/// The formats a stack beside packed or 8-bit rows is packed in.
const PACKED_ROWS_FORMATS: [PackedFormat; 3] = [
    PackedFormat::Mxfp4,
    PackedFormat::Mxfp8,
    PackedFormat::Nvfp4,
];

/// Packed rows beside a packed stack, at a row tile of a few rows and at one a box holds.
fn packed_rows_products(stack: GatheredStack) -> [GatheredRowsProduct; 3] {
    [(128, 4), (160, 4), (256, 64)].map(|(k, max_rows)| GatheredRowsProduct {
        stack,
        k,
        max_rows,
        padding: SourcePadding::PastSources,
        scale_pitch_bytes: None,
    })
}

/// Every packed product the plane shuffle holds the rows of launches some setting: one refused of
/// all of them reads nothing.
fn every_packed_product_launches(stack: impl Fn(PackedFormat) -> GatheredStack) {
    let shuffle = ByRoutine::new(Declines::AsItStates);
    for format in PACKED_ROWS_FORMATS {
        let settings = PlaneShuffleMatmulRoutineSettings::indexed_packed_list(shuffle.hw());
        let held = packed_rows_products(stack(format))
            .into_iter()
            .filter(|product| product.max_rows <= PlaneShuffleMatmulMicrokernel::MAX_ROWS);
        for product in held {
            let (launched, refused) = shuffle.attempt_all(shuffle.at(settings.clone(), &[product]));
            assert!(launched > 0, "{format:?}: no setting launched: {refused:?}");
        }
    }
}

#[test]
fn plane_shuffle_reads_packed_rows_in_group_order() {
    every_packed_product_launches(GatheredStack::PackedRows);
}

#[test]
fn plane_shuffle_reads_packed_rows_through_the_table() {
    every_packed_product_launches(GatheredStack::PackedPool);
}

#[test]
fn plane_shuffle_reads_fp8_rows_in_group_order() {
    every_packed_product_launches(GatheredStack::Fp8Rows);
}

#[test]
fn plane_shuffle_reads_fp8_rows_through_the_table() {
    every_packed_product_launches(GatheredStack::Fp8Pool);
}

#[test]
fn cube_staged_reads_fp8_rows_in_group_order() {
    cube_staged_reads_fp8_rows(GatheredStack::Fp8Rows);
}

#[test]
fn cube_staged_reads_fp8_rows_through_the_table() {
    cube_staged_reads_fp8_rows(GatheredStack::Fp8Pool);
}

/// Whether the device's matrix instructions take `e4m3` a whole NVFP4 scale block, or less, at a
/// step of `K`.
fn contracts_e4m3_a_scale_block(hw: &Hardware) -> bool {
    let e4m3 = ElemType::Float(FloatKind::E4M3);
    let mut offered = hw.properties.features.matmul.cmma.iter();
    offered.any(|shape| shape.a_type == e4m3 && NVFP4_BLOCK.is_multiple_of(shape.k as usize))
}

/// The formats a stack is staged in beside `e4m3` rows.
const STACKS_BESIDE_FP8_ROWS: [PackedFormat; 3] = [
    PackedFormat::Mxfp4,
    PackedFormat::Mxfp8,
    PackedFormat::Nvfp4WideBlockScales,
];

/// Rows of `e4m3` staged beside a stack of each format match the host reference wherever a setting
/// launches, and beside NVFP4 one does where the device contracts `e4m3` a scale block at a time.
fn cube_staged_reads_fp8_rows(stack: impl Fn(PackedFormat) -> GatheredStack) {
    let staged = ByRoutine::new(Declines::AsItStates);
    for format in STACKS_BESIDE_FP8_ROWS {
        let products = packed_rows_products(stack(format));
        let (launched, refused) =
            staged.attempt_all(staged.at(cube_staged_packed_settings(), &products));
        assert!(
            launched > 0
                || format != PackedFormat::Nvfp4WideBlockScales
                || !contracts_e4m3_a_scale_block(staged.hw()),
            "{format:?}: no setting launched: {refused:?}"
        );
        settle(
            launched,
            &refused,
            |why| *why == microkernel_declines::<CubeStagedMatmulMicrokernel>(),
            over_stack_of(format, |why| {
                staged_row_group_declines(why) || *why == MATMUL_READS_UNCLOSED
            }),
        );
    }
}

fn cube_staged_reads_packed_rows(stack: impl Fn(PackedFormat) -> GatheredStack) {
    let staged = ByRoutine::new(Declines::AsItStates);
    for format in PACKED_ROWS_FORMATS {
        let hw = Hardware::from_client(&cubecl::test_device().client());
        let settings = [
            cube_staged_packed_settings(),
            CubeStagedMatmulRoutineSettings::block_scaled_list(&hw),
        ]
        .concat();
        attempt_and_settle(
            &staged,
            staged.at(settings, &packed_rows_products(stack(format))),
            |why| *why == microkernel_declines::<CubeStagedMatmulMicrokernel>(),
            over_stack_of(format, staged_row_group_declines),
        );
    }
}

#[test]
fn cube_staged_reads_packed_rows_in_group_order() {
    cube_staged_reads_packed_rows(GatheredStack::PackedRows);
}

#[test]
fn cube_staged_reads_packed_rows_through_the_table() {
    cube_staged_reads_packed_rows(GatheredStack::PackedPool);
}

/// `format` rows of `k` values read through the table, their block scales a row stored in
/// `padded_row_bytes` as an allocator that rounds row pitches lays them, agree with the decoded
/// product: a device with a block-scaled instruction launches some block-scaled setting, and what
/// launches matches the host reference.
fn cube_staged_reads_rows_through_the_table_over_padded_scales(
    format: PackedFormat,
    k: usize,
    padded_row_bytes: usize,
) {
    let staged = ByRoutine::new(Declines::AsItStates);
    let settings = CubeStagedMatmulRoutineSettings::block_scaled_list(staged.hw());
    if settings.is_empty() {
        TestOutcome::Validated(ValidationResult::Skipped(
            "the device holds no block-scaled matrix instruction".to_string(),
        ))
        .enforce();
        return;
    }
    let product = GatheredRowsProduct {
        stack: GatheredStack::PackedPool(format),
        k,
        max_rows: 32,
        padding: SourcePadding::PastSources,
        scale_pitch_bytes: Some(padded_row_bytes),
    };
    let (launched, refused) = staged.attempt_all(staged.at(settings, &[product]));
    assert!(
        launched > 0,
        "no block-scaled setting launched of {}: {:?}",
        refused.len(),
        refused.first()
    );
}

/// NVFP4 at gpt-oss's prompt width: 192 bytes of block scales a row, stored in 256.
#[test]
fn cube_staged_reads_nvfp4_rows_through_the_table_over_scales_padded_to_256_bytes() {
    const K_OF_A_PROMPT: usize = 3072;
    const PADDED_ROW_BYTES: usize = 256;
    cube_staged_reads_rows_through_the_table_over_padded_scales(
        PackedFormat::Nvfp4,
        K_OF_A_PROMPT,
        PADDED_ROW_BYTES,
    );
}

/// MXFP4 at a width whose 92 bytes of block scales a row are stored in 128.
#[test]
fn cube_staged_reads_mxfp4_rows_through_the_table_over_scales_padded_to_128_bytes() {
    const K_OF_WHOLE_WORDS_OF_SCALES: usize = 2944;
    const PADDED_ROW_BYTES: usize = 128;
    cube_staged_reads_rows_through_the_table_over_padded_scales(
        PackedFormat::Mxfp4,
        K_OF_WHOLE_WORDS_OF_SCALES,
        PADDED_ROW_BYTES,
    );
}

/// NVFP4 rows beside an NVFP4 stack answer where `K` ends inside a stage, in group order and
/// through the table: each launches some block-scaled setting, its reads past `K` masked beside
/// the ones past a row group.
#[test]
fn cube_staged_reads_nvfp4_rows_where_k_ends_inside_a_stage() {
    let staged = ByRoutine::new(Declines::AsItStates);
    if !block_scaled_nvfp4(staged.hw()) {
        TestOutcome::Validated(ValidationResult::Skipped(
            "needs an NVFP4 matrix instruction; the device offers none".to_string(),
        ))
        .enforce();
        return;
    }
    let settings = CubeStagedMatmulRoutineSettings::block_scaled_list(staged.hw());
    for stack in [GatheredStack::PackedRows, GatheredStack::PackedPool] {
        let product = [GatheredRowsProduct {
            stack: stack(PackedFormat::Nvfp4),
            k: 2112,
            max_rows: 32,
            padding: SourcePadding::PastSources,
            scale_pitch_bytes: None,
        }];
        let (launched, refused) = staged.attempt_all(staged.at(settings.clone(), &product));
        assert!(launched > 0, "{product:?}: {refused:?}");
    }
}
