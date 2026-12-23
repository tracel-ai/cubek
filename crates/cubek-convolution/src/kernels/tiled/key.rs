use crate::components::ConvolutionOperation;
use crate::kernels::tiled::{B, ConvBias, ConvFlatten, ConvProblem, ConvTensors, SpatialDim};
use cubecl::ir::ElemType;
use cubecl::tile::layout::ElemAlignment;
use cubecl::{self as cubecl, AutotuneKey};
use cubek_matmul::kernels::MatmulReading;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use serde::{Deserialize, Serialize};

/// What makes two convolutions want the same setting.
///
/// Every extent is exact, since a model has few layer shapes and anchoring would merge layers that
/// want different settings, except the batch: a caller varies it freely, so it is anchored to the
/// power of two above it. The widths are how wide each operand's alignment, and its view's start,
/// lets it be read, the output's excepted: it is taken as dense, starting at its buffer's start.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct CubeStagedConvTuneKey {
    pub operation: ConvolutionOperation,
    pub lhs: ElemType,
    pub rhs: ElemType,
    pub out: ElemType,
    pub sum: ElemType,
    #[serde(rename = "batch")]
    #[autotune(name = "Batch")]
    pub batch_count: usize,
    #[serde(rename = "groups")]
    #[autotune(name = "Groups")]
    pub group_count: usize,
    #[serde(rename = "channels_in")]
    #[autotune(name = "ChannelsIn")]
    pub in_channel_count: usize,
    #[serde(rename = "channels_out")]
    #[autotune(name = "ChannelsOut")]
    pub out_channel_count: usize,
    pub spatial: Vec<SpatialDim>,
    pub bias: ConvBias,
    #[serde(rename = "lhs_width")]
    #[autotune(name = "LhsWidth")]
    pub lhs_width_elems: usize,
    #[serde(rename = "rhs_width")]
    #[autotune(name = "RhsWidth")]
    pub rhs_width_elems: usize,
    /// Left out of a stored key where it is as stored, so a key stored without it is still found.
    #[serde(default, skip_serializing_if = "MatmulReading::is_as_stored")]
    pub reading: MatmulReading,
}

impl CubeStagedConvTuneKey {
    /// The key of the convolution `tensors` state on `hw`.
    pub fn of(tensors: &ConvTensors, hw: &Hardware) -> Self {
        Self::of_problem(&tensors.problem(), hw)
    }
}

impl CubeStagedConvTuneKey {
    /// The widest width a key tells apart is two to this power: a wider alignment shares the key.
    const MOST_WIDTH_POWER: u32 = 5;

    /// The key of `problem` on `hw`.
    pub(crate) fn of_problem(problem: &ConvProblem, hw: &Hardware) -> Self {
        let width = |operand| {
            Self::width(
                problem.alignments.get(operand),
                problem.start_alignment(operand),
            )
        };
        Self {
            operation: problem.operation,
            lhs: problem.elements.lhs,
            rhs: problem.elements.rhs,
            out: problem.elements.out,
            sum: problem.sum,
            batch_count: Self::bucketed_batch_count(problem, hw),
            group_count: problem.group_count,
            in_channel_count: problem.in_channel_count,
            out_channel_count: problem.out_channel_count,
            spatial: problem.spatial.clone(),
            bias: problem.bias,
            lhs_width_elems: width(MatmulOperand::Lhs),
            rhs_width_elems: width(MatmulOperand::Rhs),
            reading: problem
                .work_item()
                .rounded()
                .map_or(MatmulReading::AsStored, |_| problem.reading),
        }
    }

    /// The batch `problem` is keyed by: the power of two above it, unless a launch of that many
    /// batches would put more cubes along the grid's third dimension (the batches beside the
    /// positions across) than the device spawns, which settings may then disagree on within one
    /// bucket.
    fn bucketed_batch_count(problem: &ConvProblem, hw: &Hardware) -> usize {
        let free = problem.roles().free;
        let bucket = problem.batch_count.next_power_of_two();
        let grid = || free.outer.iter().chain(free.across.iter());
        let rides_grid = grid().any(|&dimension| dimension == B);
        let cubes = grid()
            .map(|&dimension| match dimension == B {
                true => bucket,
                false => problem.extent(dimension),
            })
            .fold(1, usize::saturating_mul);
        let most_cubes = hw.properties.hardware.max_cube_count.2 as usize;
        match rides_grid && cubes > most_cubes {
            true => problem.batch_count,
            false => bucket,
        }
    }

    /// The widest power-of-two width `alignment` admits for a view starting at `start`.
    fn width(alignment: ElemAlignment, start: ElemAlignment) -> usize {
        (0..=Self::MOST_WIDTH_POWER)
            .map(|power| 1usize << power)
            .take_while(|&width| alignment.admits(width) && start.admits(width))
            .last()
            .unwrap_or(1)
    }
}

/// The problem a key describes: dense operands of the key's elements at its widths, starting at
/// their buffers' starts.
impl From<&CubeStagedConvTuneKey> for ConvProblem {
    fn from(key: &CubeStagedConvTuneKey) -> Self {
        let alignments = MatmulOperands {
            lhs: ElemAlignment::dense_rows(key.lhs_width_elems),
            rhs: ElemAlignment::dense_rows(key.rhs_width_elems),
            // Replaced below: the row length is read from the built problem.
            out: ElemAlignment::dense_rows(1),
        };
        let mut problem = Self {
            operation: key.operation,
            batch_count: key.batch_count,
            group_count: key.group_count,
            in_channel_count: key.in_channel_count,
            out_channel_count: key.out_channel_count,
            spatial: key.spatial.clone(),
            elements: MatmulOperands {
                lhs: key.lhs,
                rhs: key.rhs,
                out: key.out,
            },
            sum: key.sum,
            reading: key.reading,
            alignments,
            start_bytes: MatmulOperands::all(0),
            out_strides: None,
            bias: key.bias,
            flatten: ConvFlatten::Unflattened,
        };
        let row_length = problem.extent(problem.roles().inner.out);
        problem.alignments.out = ElemAlignment::dense_rows(row_length);
        problem
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::benchmarks::{Conv2dElement, Conv2dProblem};
    use crate::kernels::tiled::routines::test_support::{dense, nvidia, problems};
    use crate::launch::SpatialWindow;
    use cubecl::ir::FloatKind;
    use cubek_std::devices::topology;

    fn key(problem: Conv2dProblem) -> CubeStagedConvTuneKey {
        CubeStagedConvTuneKey::of_problem(&ConvProblem::from(&problem), &nvidia())
    }

    /// A view starting at an odd element narrows the key's width.
    #[test]
    fn a_key_holds_the_width_a_view_start_leaves() {
        let hw = nvidia();
        let aligned = ConvProblem::from(&dense());
        let mut shifted = aligned.clone();
        shifted.start_bytes.lhs = 2;
        assert_ne!(
            CubeStagedConvTuneKey::of_problem(&aligned, &hw),
            CubeStagedConvTuneKey::of_problem(&shifted, &hw)
        );
    }

    /// The problem a key describes is keyed as the key is, a grouped one included.
    #[test]
    fn a_key_describes_a_problem_keyed_as_itself() {
        let hw = nvidia();
        let dense = ConvProblem::from(&dense());
        let grouped = ConvProblem {
            group_count: 2,
            ..dense
        };
        let named = problems().map(|(name, problem)| (name, ConvProblem::from(&problem)));
        for (name, problem) in named.into_iter().chain([("grouped", grouped)]) {
            let key = CubeStagedConvTuneKey::of_problem(&problem, &hw);
            assert_eq!(
                CubeStagedConvTuneKey::of_problem(&ConvProblem::from(&key), &hw),
                key,
                "{name}"
            );
        }
    }

    /// A grouped convolution keys apart from the dense one of its channels.
    #[test]
    fn a_grouped_key_differs_from_the_dense_one() {
        let hw = nvidia();
        let dense = ConvProblem::from(&dense());
        let grouped = ConvProblem {
            group_count: 2,
            ..dense.clone()
        };
        assert_ne!(
            CubeStagedConvTuneKey::of_problem(&grouped, &hw),
            CubeStagedConvTuneKey::of_problem(&dense, &hw)
        );
    }

    /// Batches that fill the grid's third dimension with the positions across are keyed exactly,
    /// since settings may disagree within a bucket there; below that they share their power of
    /// two.
    #[test]
    fn a_batch_is_keyed_exactly_only_where_it_fills_the_grid() {
        let batched = |batch| {
            key(Conv2dProblem {
                input_shape: [batch, 64, 58, 58],
                ..dense()
            })
        };
        assert_eq!(batched(5), batched(7));
        assert_ne!(batched(1200), batched(1201));
    }

    /// The grid limit is the device's: a device spawning few cubes along the third dimension
    /// keys a small batch exactly.
    #[test]
    fn a_batch_is_keyed_by_the_device_grid_limit() {
        let mut hw = nvidia();
        topology(&mut hw).max_cube_count.2 = 64;
        let batched = |batch| {
            let problem = Conv2dProblem {
                input_shape: [batch, 64, 58, 58],
                ..dense()
            };
            CubeStagedConvTuneKey::of_problem(&ConvProblem::from(&problem), &hw)
        };
        assert_ne!(batched(5), batched(7));
    }

    /// A weight backward's batch is contracted, never a grid dimension, so it is bucketed however
    /// large.
    #[test]
    fn a_contracted_batch_is_keyed_by_its_bucket() {
        let batched = |batch| {
            key(Conv2dProblem {
                operation: ConvolutionOperation::BackwardWeight,
                input_shape: [batch, 64, 58, 58],
                ..dense()
            })
        };
        assert_eq!(batched(1200), batched(1201));
    }

    /// Reads the field names a type's `Deserialize` declares, which are its stored names.
    struct FieldNameDeserializer<'a>(&'a mut &'static [&'static str]);

    impl<'de> serde::Deserializer<'de> for FieldNameDeserializer<'_> {
        type Error = serde::de::value::Error;

        fn deserialize_any<V: serde::de::Visitor<'de>>(
            self,
            _: V,
        ) -> Result<V::Value, Self::Error> {
            Err(serde::de::Error::custom("recorded"))
        }

        fn deserialize_struct<V: serde::de::Visitor<'de>>(
            self,
            _: &'static str,
            fields: &'static [&'static str],
            _: V,
        ) -> Result<V::Value, Self::Error> {
            *self.0 = fields;
            Err(serde::de::Error::custom("recorded"))
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
            option unit unit_struct newtype_struct seq tuple tuple_struct map enum identifier
            ignored_any
        }
    }

    fn stored_names<'de, T: Deserialize<'de>>() -> &'static [&'static str] {
        let mut names: &'static [&'static str] = &[];
        let _ = T::deserialize(FieldNameDeserializer(&mut names));
        names
    }

    /// A key and its spatial dims are stored under fixed field names, which persisted keys load by.
    #[test]
    fn a_key_keeps_the_names_it_was_stored_under() {
        assert_eq!(
            stored_names::<CubeStagedConvTuneKey>(),
            [
                "operation",
                "lhs",
                "rhs",
                "out",
                "sum",
                "batch",
                "groups",
                "channels_in",
                "channels_out",
                "spatial",
                "bias",
                "lhs_width",
                "rhs_width",
                "reading",
            ]
        );
        assert_eq!(
            stored_names::<SpatialDim>(),
            ["gathered", "kernel", "out", "window"]
        );
    }

    /// A stored key names its reading only where it rounds, so the exact ones stay found.
    #[test]
    fn a_stored_key_leaves_out_a_reading_as_stored() {
        let names_reading = |key: &CubeStagedConvTuneKey| {
            let stored = ciborium::Value::serialized(key).expect("a key is stored");
            let fields = stored.as_map().expect("a key is stored by field");
            fields
                .iter()
                .any(|(name, _)| name.as_text() == Some("reading"))
        };
        let exact = key(Conv2dProblem {
            element: Conv2dElement::F32,
            ..dense()
        });
        let rounded = CubeStagedConvTuneKey {
            reading: MatmulReading::RoundedTf32,
            ..exact.clone()
        };
        assert!(!names_reading(&exact));
        assert!(names_reading(&rounded));
    }

    /// A key logs under a fixed text: its type name, then each field by name and value.
    #[test]
    fn a_key_keeps_the_text_it_was_logged_under() {
        let element = ElemType::Float(FloatKind::F16);
        let key = CubeStagedConvTuneKey {
            operation: ConvolutionOperation::Forward,
            lhs: element,
            rhs: element,
            out: element,
            sum: element,
            batch_count: 2,
            group_count: 1,
            in_channel_count: 64,
            out_channel_count: 32,
            spatial: vec![SpatialDim {
                gathered_cells: 6,
                tap_count: 3,
                out_cells: 6,
                window: SpatialWindow {
                    stride: 1,
                    padding_start: 1,
                    dilation: 1,
                    padding_end: 1,
                },
            }],
            bias: ConvBias::Absent,
            lhs_width_elems: 8,
            rhs_width_elems: 4,
            reading: MatmulReading::AsStored,
        };
        assert_eq!(
            key.to_string(),
            "CubeStagedConvTuneKey - Operation: Forward, Lhs: Float(F16), Rhs: Float(F16), \
             Out: Float(F16), Sum: Float(F16), Batch: 2, Groups: 1, ChannelsIn: 64, \
             ChannelsOut: 32, Spatial: [SpatialDim { gathered: 6, kernel: 3, out: 6, window: \
             SpatialWindow { stride: 1, padding_start: 1, dilation: 1, padding_end: 1 } }], \
             Bias: Absent, LhsWidth: 8, RhsWidth: 4, Reading: AsStored"
        );
    }
}
