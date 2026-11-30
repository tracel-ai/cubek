//! Row groups of a flat, unpadded activation against a packed stack: each row group reads and writes
//! only its own rows, so the poison the output starts as stays where no row group reaches. The
//! same row groups over a buffer of source rows each group gathers its rows from, against a float
//! stack.

use core::num::NonZeroUsize;
use cubecl::{
    client::Client,
    prelude::{CubeElement, Scalar},
    std::tensor::TensorHandle,
    tile::launch::Decline,
    zspace::Shape,
};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings, MATMUL_BOX_OTHER_THAN_ROW_GROUP,
    MatmulIndexTable, MatmulRoutine, PlaneShuffleMatmulRoutine, PlaneShuffleMatmulRoutineSettings,
    RowGroups,
};
use cubek_microkernel::matmul::cube::CubeStagedMicrokernel;
use cubek_microkernel::matmul::plane::PlaneShuffleMicrokernel;
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::{HostData, HostDataVec, ScopeChecker, TestOutcome, ValidationResult};
use half::f16;

use crate::matmul::Declines;
use crate::tiled::packed::{PackedFormat, PackedSlabs, PackedSlabsSpec};
use crate::tiled::{ByRoutine, RoutineProduct, upload};

const SLABS: usize = 4;
const N: usize = 96;
/// Rows past the last row group, which none covers.
const UNCOVERED_ROWS: usize = 7;

/// The row groups over a stack of NVFP4 slabs `k` deep, none longer than `max_rows`.
#[derive(Debug, Clone)]
struct GroupedRowsProduct {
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

    /// Each row tile's `(start, end, slab)`.
    fn groups(&self) -> Vec<(usize, usize, u32)> {
        let sizes = self.sizes();
        let ends = sizes.iter().scan(0, |end, &(rows, _)| {
            *end += rows;
            Some(*end)
        });
        ends.zip(sizes)
            .map(|(end, (rows, slab))| (end - rows, end, slab as u32))
            .collect()
    }

    fn rows(&self) -> usize {
        self.sizes().iter().map(|(rows, _)| rows).sum::<usize>() + UNCOVERED_ROWS
    }

    fn stack(&self) -> PackedSlabsSpec {
        PackedSlabsSpec {
            format: PackedFormat::Nvfp4,
            operand: MatmulOperand::Rhs,
            slabs: SLABS,
            rows: N,
            k: self.k,
            seed: 2,
        }
    }

    fn activation(&self) -> Vec<f16> {
        (0..self.rows() * self.k)
            .map(|i| f16::from_f32(((i * 7919 + 104_729) % 2003) as f32 / 1001.5 - 1.))
            .collect()
    }
}

impl RoutineProduct for GroupedRowsProduct {
    fn launch<R, M, SM>(
        &self,
        routine: &R,
        hw: &Hardware,
        client: &Client,
        settings: &R::Settings,
    ) -> Result<TensorHandle, Decline>
    where
        R: MatmulRoutine<M, SM>,
        M: MatmulMicrokernel,
    {
        let rows = self.rows();
        let lhs = upload(client, &[rows, self.k], &self.activation());
        let rhs = PackedSlabs::new(client, self.stack()).stack();
        let groups = self.groups();
        let column = |at: fn(&(usize, usize, u32)) -> u32| {
            upload(
                client,
                &[groups.len()],
                &groups.iter().map(at).collect::<Vec<_>>(),
            )
        };
        let table = MatmulIndexTable::Slab {
            slabs: SLABS,
            entries: column(|group| group.2),
            groups: Some(RowGroups {
                ends: column(|group| group.1 as u32),
                max_rows: NonZeroUsize::new(self.max_rows).expect("row groups hold rows"),
                source_rows: None,
            }),
        };
        let (out, bound) = Self::poisoned(client, Shape::from(vec![rows, N]), lhs.elem);
        routine.launch_indexed_into(hw, client, lhs, rhs, table, bound, settings)?;
        Ok(out)
    }

    fn reference(&self) -> HostData {
        let lhs: Vec<f32> = self.activation().iter().map(|half| half.to_f32()).collect();
        let stack = self.stack().dequantized();
        let rows = self.rows();
        let mut out = vec![f32::NAN; rows * N];
        for (start, end, slab) in self.groups() {
            for (row, j) in (start..end).flat_map(|row| (0..N).map(move |j| (row, j))) {
                let past_stack = slab as usize >= SLABS;
                out[row * N + j] = (0..self.k)
                    .map(|k| match past_stack {
                        true => 0.,
                        false => lhs[row * self.k + k] * stack.cell(slab as usize, k, j),
                    })
                    .sum();
            }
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
    let shuffle = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    let products = [128, 160].map(|k| GroupedRowsProduct { k, max_rows: 4 });
    let settings = PlaneShuffleMatmulRoutine::indexed_packed_settings();
    attempt_and_settle(
        &shuffle,
        shuffle.at(settings, &products),
        |why| *why == microkernel_declines::<PlaneShuffleMicrokernel>(),
        |why| *why == PlaneShuffleMatmulRoutine::PERSISTENT_BATCHED,
    );
}

/// A cube holds a row group in one box, so only the products whose `max_rows` is as tall as the
/// box launch: at least one must, and each that does writes only the rows of each row group.
#[test]
fn cube_staged_writes_only_the_rows_of_each_row_group_a_box_holds() {
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let products = [16, 32, 64, 128].map(|max_rows| GroupedRowsProduct { k: 128, max_rows });
    let settings = [CubeStagedMatmulRoutineSettings::PACKED];
    attempt_and_settle(
        &staged,
        staged.at(settings, &products),
        |why| *why == microkernel_declines::<CubeStagedMicrokernel>(),
        |why| *why == MATMUL_BOX_OTHER_THAN_ROW_GROUP,
    );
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
}

impl GatheredRowsProduct {
    /// The element the activation is in.
    fn element(&self) -> GatheredElement {
        match self.stack {
            GatheredStack::Float(element) => element,
            GatheredStack::Packed(_) => GatheredElement::F16,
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

    /// Each row tile's `(start, end, slab)`.
    fn groups(&self) -> Vec<(usize, usize, u32)> {
        let sizes = self.sizes();
        let ends = sizes.iter().scan(0, |end, &(rows, _)| {
            *end += rows;
            Some(*end)
        });
        ends.zip(sizes)
            .map(|(end, (rows, slab))| (end - rows, end, slab as u32))
            .collect()
    }

    fn rows(&self) -> usize {
        self.sizes().iter().map(|(rows, _)| rows).sum::<usize>() + UNCOVERED_ROWS
    }

    /// Fewer source rows than output rows, so some are read twice, and some may be read by none.
    fn sources(&self) -> usize {
        self.rows() - UNCOVERED_ROWS - 3
    }

    /// The source row the sorted row `row` reads.
    fn source_of(&self, row: usize) -> usize {
        (row * 5 + 2) % self.sources()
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

    fn activation(&self) -> Vec<f32> {
        self.values(self.sources() * self.k, 1)
    }

    /// The stack on the device.
    fn stack(&self, client: &Client) -> StoredTensor {
        match self.stack {
            GatheredStack::Float(element) => StoredTensor::plain(element.upload(
                client,
                &[SLABS, self.k, N],
                &self.values(SLABS * self.k * N, 2),
            )),
            GatheredStack::Packed(format) => {
                PackedSlabs::new(client, self.packed_slabs(format)).stack()
            }
        }
    }

    /// Every cell of the stack, `[slab, k, j]`, as the device holds it.
    fn stack_cells(&self) -> Vec<f32> {
        match self.stack {
            GatheredStack::Float(_) => self.values(SLABS * self.k * N, 2),
            GatheredStack::Packed(format) => self.dequantized_cells(format),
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
    fn launch<R, M, SM>(
        &self,
        routine: &R,
        hw: &Hardware,
        client: &Client,
        settings: &R::Settings,
    ) -> Result<TensorHandle, Decline>
    where
        R: MatmulRoutine<M, SM>,
        M: MatmulMicrokernel,
    {
        let lhs = self
            .element()
            .upload(client, &[self.sources(), self.k], &self.activation());
        let rhs = self.stack(client);
        let groups = self.groups();
        let column = |at: fn(&(usize, usize, u32)) -> u32| {
            upload(
                client,
                &[groups.len()],
                &groups.iter().map(at).collect::<Vec<_>>(),
            )
        };
        let table = MatmulIndexTable::Slab {
            slabs: SLABS,
            entries: column(|group| group.2),
            groups: Some(RowGroups {
                ends: column(|group| group.1 as u32),
                max_rows: NonZeroUsize::new(self.max_rows).expect("row groups hold rows"),
                source_rows: Some(upload(
                    client,
                    &[groups.len(), self.max_rows],
                    &self.source_rows(),
                )),
            }),
        };
        let element = lhs.elem;
        let (out, bound) = Self::poisoned(client, Shape::from(vec![self.rows(), N]), element);
        routine.launch_indexed_into(hw, client, lhs, rhs, table, bound, settings)?;
        Ok(out)
    }

    fn reference(&self) -> HostData {
        let (lhs, stack) = (self.activation(), self.stack_cells());
        let rows = self.rows();
        let mut out = vec![f32::NAN; rows * N];
        for (start, end, slab) in self.groups() {
            for (row, j) in (start..end).flat_map(|row| (0..N).map(move |j| (row, j))) {
                let source = self.source_of(row);
                out[row * N + j] = (0..self.k)
                    .map(|k| lhs[source * self.k + k] * stack[(slab as usize * self.k + k) * N + j])
                    .sum();
            }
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
    let shuffle = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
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
            })
        })
        .collect::<Vec<_>>();
    let settings = [PlaneShuffleMatmulRoutineSettings::DEFAULT];
    attempt_and_settle(
        &shuffle,
        shuffle.at(settings, &products),
        |why| *why == microkernel_declines::<PlaneShuffleMicrokernel>(),
        |_| false,
    );
}

/// A cube holds a row group in one box, so only the products whose `max_rows` is as tall as the
/// box launch: at least one must, and each that does writes the gathered rows of each row group
/// and nothing else.
#[test]
fn cube_staged_gathers_the_rows_of_each_row_group_a_box_holds() {
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let products = [GatheredElement::F32, GatheredElement::F16]
        .into_iter()
        .flat_map(|element| {
            [16, 32, 64, 128].map(|max_rows| GatheredRowsProduct {
                stack: GatheredStack::Float(element),
                k: 128,
                max_rows,
                padding: SourcePadding::InRange,
            })
        })
        .collect::<Vec<_>>();
    let settings = [CubeStagedMatmulRoutineSettings::DEFAULT];
    attempt_and_settle(
        &staged,
        staged.at(settings, &products),
        |why| *why == microkernel_declines::<CubeStagedMicrokernel>(),
        |why| *why == MATMUL_BOX_OTHER_THAN_ROW_GROUP,
    );
}

/// The formats the packed stacks of the gathered products are built in: NVFP4, blocks of 16, and
/// MXFP4, blocks of 32.
const GATHERED_FORMATS: [PackedFormat; 2] = [PackedFormat::Nvfp4, PackedFormat::Mxfp4];

/// Every plane shuffle setting that serves a packed stack writes the gathered rows of each row
/// group and nothing else.
#[test]
fn plane_shuffle_gathers_the_rows_of_each_row_group_over_a_packed_stack() {
    let shuffle = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    let products = GATHERED_FORMATS
        .into_iter()
        .flat_map(|format| {
            [128, 160].map(|k| GatheredRowsProduct {
                stack: GatheredStack::Packed(format),
                k,
                max_rows: 4,
                padding: SourcePadding::InRange,
            })
        })
        .collect::<Vec<_>>();
    let settings = PlaneShuffleMatmulRoutine::indexed_packed_settings();
    attempt_and_settle(
        &shuffle,
        shuffle.at(settings, &products),
        |why| *why == microkernel_declines::<PlaneShuffleMicrokernel>(),
        |why| *why == PlaneShuffleMatmulRoutine::PERSISTENT_BATCHED,
    );
}

/// A cube holds a row group in one box, so only the products whose `max_rows` is as tall as the
/// box launch, here over a packed stack at the depth the flat-row test uses: at least one must, and
/// each that does writes the gathered rows of each row group and nothing else.
#[test]
fn cube_staged_gathers_the_rows_of_each_row_group_a_box_holds_over_a_packed_stack() {
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let products = [16, 32, 64, 128].map(|max_rows| GatheredRowsProduct {
        stack: GatheredStack::Packed(PackedFormat::Nvfp4),
        k: 128,
        max_rows,
        padding: SourcePadding::InRange,
    });
    let settings = [CubeStagedMatmulRoutineSettings::PACKED];
    attempt_and_settle(
        &staged,
        staged.at(settings, &products),
        |why| *why == microkernel_declines::<CubeStagedMicrokernel>(),
        |why| *why == MATMUL_BOX_OTHER_THAN_ROW_GROUP,
    );
}

/// Launches `scope` on every case, enforcing each that launches, and settles the refusals
/// ([`settle`]).
fn attempt_and_settle<S: ScopeChecker>(
    scope: &S,
    cases: impl IntoIterator<Item = S::Case>,
    lacking: fn(&Decline) -> bool,
    expected: fn(&Decline) -> bool,
) {
    let client = cubecl::test_device().client();
    let (mut launched, mut refused) = (0, Vec::new());
    for case in cases {
        match scope.attempt(&client, &case) {
            Ok(outcome) => launched += enforced(outcome),
            Err(why) => refused.push(why),
        }
    }
    settle(launched, &refused, lacking, expected);
}

/// One for a case that launched, its outcome enforced.
fn enforced(outcome: TestOutcome) -> usize {
    outcome.enforce();
    1
}

/// Checks every refusal is for what the device lacks, which `lacking` adds to, or one `expected`
/// names, and skips where no case launched, provided the device refused them all.
fn settle(
    launched: usize,
    refused: &[Decline],
    lacking: fn(&Decline) -> bool,
    expected: fn(&Decline) -> bool,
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

/// What a routine declines where the device runs none of its microkernel's planes.
fn microkernel_declines<M: Microkernel>() -> Decline {
    Decline::Unserved { why: M::DECLINE }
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
