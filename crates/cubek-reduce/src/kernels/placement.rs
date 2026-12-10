//! Kernel-selection planning shared across reduce routines: hardware admission, vectorization
//! width, launch placement, split geometry, and performance staging estimates.

use crate::kernels::{BATCH, PARTIALS, REDUCED, ReduceRoutineProblem, UNBOUND_LINES_NARROWER};
use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::UnitCube;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Level, Levels, Partitioning, Space};
use cubek_microkernel::reduce::{ReduceOperand, ReduceWorkItem, ReduceWrites};
use cubek_microkernel::zero::ZeroOperand;
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, CubeStaging, GlobalStream};
use cubek_std::routine::{CubeResources, Grid};

/// Why a problem with a storage-tiled operand declines: reduce routines bind plain strided buffers.
pub const TILED_OPERAND_UNSUPPORTED: Decline = Decline::Unserved {
    why: "reduce kernels do not serve storage-tiled operands",
};

/// Upper bounds supplied by a routine when settling its vectorization width.
#[derive(Debug, Clone, Copy, Default)]
pub struct LaneCountLimits {
    /// Microkernel's widest supported vector line, if bounded.
    pub widest_line: Option<usize>,
    /// Extra element types bound at the input's lane count (such as hypercube partials).
    pub extra_elements: [Option<ElemType>; 2],
}

/// Per-cube traffic and synchronization counts used to populate [`CubeStaging`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReduceStagingShape {
    /// Arithmetic operations performed by one cube.
    pub operations: f64,
    /// Global read streams one cube issues.
    pub reads: Vec<GlobalStream>,
    /// Global write streams one cube issues.
    pub writes: Vec<GlobalStream>,
    /// Bytes one cube reads from shared memory.
    pub shared_reads: u64,
    /// Bytes one cube writes into shared memory.
    pub shared_writes: u64,
    /// Atomic operations one cube issues while draining or coordinating.
    pub drain_atomics: u64,
}

/// Plans hardware admission, vectorization widths, partitioning grids, and staging estimates for
/// every reduce routine.
pub struct ReducePlanner;

impl ReducePlanner {
    /// Checks that `hw` and the reduce kernel family can legally compile and run `problem`:
    /// plain (non-tiled) operands, numeric dtypes supported by `hw`, 32-bit index range and
    /// index output capacity for indexed carriers, and integer `Mean` divisor range.
    ///
    /// # Errors
    ///
    /// [`Decline::Unserved`] whenever any precondition is not satisfied on `hw`.
    pub fn plan_admission(hw: &Hardware, problem: &ReduceRoutineProblem) -> Result<(), Decline> {
        if problem.has_tiled_operand() {
            return Err(TILED_OPERAND_UNSUPPORTED);
        }
        check_numeric_buffer(hw, problem.elements.input, "input")?;
        check_numeric_arithmetic(hw, problem.elements.accumulator, "accumulator")?;
        check_numeric_buffer(hw, problem.elements.out, "output")?;
        if let Some(indices) = problem.indices {
            check_numeric_buffer(hw, indices.element, "indices")?;
        }
        if problem.operation.divides_by_count() {
            check_mean_division(hw, problem)?;
        }
        if problem.operation.carrier().carries_indices() {
            check_indexed_range(hw, problem)?;
        }
        Ok(())
    }

    /// Checks that `hw` can zero `problem`'s output buffer.
    ///
    /// # Errors
    ///
    /// [`Decline::Unserved`] when the output is tiled, non-numeric, or unsupported in buffers.
    pub fn plan_zero_admission(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
    ) -> Result<(), Decline> {
        if problem.out_layout.is_tiled {
            return Err(TILED_OPERAND_UNSUPPORTED);
        }
        check_numeric_buffer(hw, problem.elements.out, "output")
    }

    /// Settles the vectorization lane count for `problem` on `hw` by intersecting microkernel
    /// requirements in `vectorization`, per-operand stride and start-offset alignments, row bounds,
    /// and per-operand hardware vector ceilings.
    ///
    /// # Errors
    ///
    /// [`UNBOUND_LINES_NARROWER`] where `problem`'s input is caller-bound (`stored_piece`) and
    /// requires a narrower width than stated.
    pub fn plan_lane_count(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        mut vectorization: Vectorization<ReduceOperand>,
        limits: LaneCountLimits,
    ) -> Result<usize, Decline> {
        require_operand_alignment(
            &mut vectorization,
            ReduceOperand::Input,
            problem.input_layout,
            problem.elements.input,
        );
        require_operand_alignment(
            &mut vectorization,
            ReduceOperand::Out,
            problem.out_layout,
            problem.elements.out,
        );
        if let Some(indices) = problem.indices {
            require_operand_alignment(
                &mut vectorization,
                ReduceOperand::Out,
                indices.layout,
                indices.element,
            );
        }
        vectorization.require(VectorRequirement::Access {
            operand: ReduceOperand::Input,
            elements: problem.line_stays_in(),
        });

        let mut input_ceiling = hw.vector_ceiling(problem.elements.input);
        if let Some(widest) = limits.widest_line {
            input_ceiling = input_ceiling.min(widest);
        }
        for elem in limits.extra_elements.into_iter().flatten() {
            input_ceiling = input_ceiling.min(hw.vector_ceiling(elem));
        }

        let mut out_ceiling = hw.vector_ceiling(problem.elements.out);
        if let Some(indices) = problem.indices {
            out_ceiling = out_ceiling.min(hw.vector_ceiling(indices.element));
        }

        let lane_count = vectorization.width(ReduceOperand::Input, |operand| match operand {
            ReduceOperand::Input => input_ceiling,
            ReduceOperand::Out => out_ceiling,
        });

        let input_alignment = problem.input_layout.elem_alignment;
        if input_alignment.is_stored_piece()
            && input_alignment != ElemAlignment::stored_piece(lane_count)
        {
            return Err(UNBOUND_LINES_NARROWER);
        }
        Ok(lane_count)
    }

    /// Settles the vectorization lane count for zeroing `problem`'s output on `hw`, respecting
    /// both stride alignment and start byte offset.
    pub fn plan_zero_lane_count(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        mut vectorization: Vectorization<ZeroOperand>,
    ) -> usize {
        vectorization.require(VectorRequirement::Aligned {
            operand: ZeroOperand::Out,
            alignment: problem.out_layout.elem_alignment,
        });
        vectorization.require(VectorRequirement::Aligned {
            operand: ZeroOperand::Out,
            alignment: ElemAlignment::at_start(
                problem.out_layout.start_bytes,
                problem.elements.out.size(),
            ),
        });
        vectorization.require(VectorRequirement::Access {
            operand: ZeroOperand::Out,
            elements: problem.box_row_count_at_lane_count(problem.line_stays_in()),
        });
        let ceiling = hw.vector_ceiling(problem.elements.out);
        vectorization.width(ZeroOperand::Out, |_| ceiling)
    }

    /// Places `levels` over `space` on `hw` with cube footprint `cube`.
    ///
    /// # Errors
    ///
    /// Where `hw` cannot launch the resulting grid.
    pub fn place(
        hw: &Hardware,
        space: Space,
        levels: Vec<Level>,
        cube: CubeResources,
    ) -> Result<(Partitioning, Grid), Decline> {
        let partitioning = Partitioning::new(space, levels);
        let grid = Grid::new(hw, &partitioning, cube)?;
        Ok((partitioning, grid))
    }

    /// Plans a unit-per-owner launch of `problem` at `lane_count` with `plane_count` planes per
    /// cube. Clamps the dispatch plane width to `hw`'s per-cube and `cube_dim.x` caps so
    /// `plane_count = 1` remains launchable on narrow devices.
    ///
    /// # Errors
    ///
    /// Where `hw` cannot launch the resulting grid.
    pub fn plan_unit_launch(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        lane_count: usize,
        plane_count: usize,
    ) -> Result<(Partitioning, Grid), Decline> {
        let limits = &hw.properties.hardware;
        let plane_width = hw
            .dispatch_plane_size()
            .min(limits.max_units_per_cube)
            .min(limits.max_cube_dim.0)
            .max(1);
        let unit_cube = UnitCube {
            plane_unit_count: plane_width as usize,
            plane_count,
        };
        let levels = Levels::leaf(&problem.owner_box_at_lane_count(lane_count))
            .launch_units(&[BATCH], unit_cube)
            .build();
        let cube = CubeResources {
            plane_width,
            shared_memory: 0,
        };
        Self::place(hw, problem.space(), levels, cube)
    }

    /// Values of a row one cube of `unit_count` units reduces when a row is split across cubes,
    /// each unit reading `unit_line_count` lines of `lane_count` values.
    pub fn split_part(
        problem: &ReduceRoutineProblem,
        unit_count: usize,
        unit_line_count: usize,
        lane_count: usize,
    ) -> usize {
        unit_count * unit_line_count * problem.row_value_count_at_lane_count(lane_count)
    }

    /// The box a cube owns when a row is split across cubes: the owner's box at `lane_count`,
    /// `part` values long along [`REDUCED`].
    pub fn split_owner_box(
        problem: &ReduceRoutineProblem,
        lane_count: usize,
        part: usize,
    ) -> [(Dimension, usize); 3] {
        let [rows, slots] = problem.owner_box_at_lane_count(lane_count);
        [rows, slots, (REDUCED, part)]
    }

    /// `problem.space()` extended with a [`PARTIALS`] dimension of extent `partial_count`.
    pub fn split_space_with_partial_count(
        problem: &ReduceRoutineProblem,
        partial_count: usize,
    ) -> Space {
        let [rows, reduced, slots] = problem.extents();
        Space::new(&[rows, reduced, slots, (PARTIALS, partial_count)])
    }

    /// Plans a split-across-cubes launch of `problem`: parts ride grid `X`, boxes of rows ride the
    /// remaining axes.
    ///
    /// # Errors
    ///
    /// Where `hw` cannot launch the resulting grid.
    pub fn plan_split_launch(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        space_of_part: impl FnOnce(usize) -> Space,
        cube: CubeResources,
        unit_line_count: usize,
        lane_count: usize,
    ) -> Result<(Partitioning, Grid), Decline> {
        let part = Self::split_part(
            problem,
            cube.plane_width as usize,
            unit_line_count,
            lane_count,
        );
        let levels = Levels::leaf(&Self::split_owner_box(problem, lane_count, part))
            .cubes(&[REDUCED, BATCH])
            .build();
        Self::place(hw, space_of_part(part), levels, cube)
    }

    /// Crosses every microkernel setting with each routine knob, microkernel order outermost.
    pub fn each_microkernel_with<M: Copy, K: Copy, S, const N: usize>(
        microkernels: Vec<M>,
        knobs: [K; N],
        settings: impl Fn(M, K) -> S,
    ) -> Vec<S> {
        microkernels
            .into_iter()
            .flat_map(|microkernel| knobs.map(|knob| settings(microkernel, knob)))
            .collect()
    }

    /// Returns the work item and cube planes handed to a microkernel's `estimate`.
    pub fn estimated_work(
        problem: &ReduceRoutineProblem,
        grid: &Grid,
    ) -> (ReduceWorkItem, CubePlanes) {
        (problem.work_item(), grid.planes())
    }

    /// Builds a single-stage unit-filled [`CubeStaging`] from per-cube traffic counts.
    pub fn plan_cube_staging(shape: ReduceStagingShape) -> CubeStaging {
        CubeStaging {
            operations: shape.operations,
            reads: shape.reads,
            writes: shape.writes,
            stages: 1,
            slot_count: 1,
            drain_atomics: shape.drain_atomics,
            shared_reads: shape.shared_reads,
            shared_writes: shape.shared_writes,
            pipelining: Pipelining::SINGLE,
            engine: CopyEngine::Units,
            fill: MoveFill::AsStored,
        }
    }

    /// Builds [`CubeStaging`] for a whole-row reduction cube (unit, plane, or cube scope) that
    /// reduces `cube_rows` full rows of `problem` in one pass and writes their outputs directly.
    pub fn plan_whole_row_staging(
        problem: &ReduceRoutineProblem,
        cube_rows: usize,
        run_elements: usize,
        shared_bytes: u64,
    ) -> CubeStaging {
        let input_elems = cube_rows * problem.reduced_extent();
        let out_cells = cube_rows * problem.operation.written_per_row();
        let input_bytes = (input_elems * problem.elements.input.size()) as u64;
        let out_run = run_elements.min(out_cells).max(1);
        let mut writes = vec![GlobalStream {
            bytes: (out_cells * problem.elements.out.size()) as u64,
            run_bytes: out_run * problem.elements.out.size(),
        }];
        if let Some(indices) = problem.indices {
            writes.push(GlobalStream {
                bytes: (out_cells * indices.element.size()) as u64,
                run_bytes: out_run * indices.element.size(),
            });
        }
        Self::plan_cube_staging(ReduceStagingShape {
            operations: input_elems as f64,
            reads: vec![GlobalStream {
                bytes: input_bytes,
                run_bytes: run_elements.max(1) * problem.elements.input.size(),
            }],
            writes,
            shared_reads: shared_bytes,
            shared_writes: shared_bytes,
            drain_atomics: 0,
        })
    }
}

fn require_operand_alignment(
    vectorization: &mut Vectorization<ReduceOperand>,
    operand: ReduceOperand,
    layout: crate::kernels::ReduceOperandLayout,
    elem: ElemType,
) {
    vectorization.require(VectorRequirement::Aligned {
        operand,
        alignment: layout.elem_alignment,
    });
    vectorization.require(VectorRequirement::Aligned {
        operand,
        alignment: ElemAlignment::at_start(layout.start_bytes, elem.size()),
    });
}

fn check_numeric(elem: ElemType, role: &'static str) -> Result<(), Decline> {
    match elem {
        ElemType::Bool | ElemType::Complex(_) => Err(Decline::Unserved { why: role }),
        _ => Ok(()),
    }
}

fn check_numeric_buffer(hw: &Hardware, elem: ElemType, role: &'static str) -> Result<(), Decline> {
    check_numeric(elem, role)?;
    if !hw
        .properties
        .features
        .type_usage(elem)
        .contains(TypeUsage::Buffer)
    {
        return Err(Decline::Unserved {
            why: "the device does not support this operand element in buffers",
        });
    }
    Ok(())
}

fn check_numeric_arithmetic(
    hw: &Hardware,
    elem: ElemType,
    role: &'static str,
) -> Result<(), Decline> {
    check_numeric(elem, role)?;
    if !hw
        .properties
        .features
        .type_usage(elem)
        .contains(TypeUsage::Arithmetic)
    {
        return Err(Decline::Unserved {
            why: "the device does not support arithmetic on this element",
        });
    }
    Ok(())
}

fn check_mean_division(hw: &Hardware, problem: &ReduceRoutineProblem) -> Result<(), Decline> {
    let acc = problem.elements.accumulator;
    if acc.size() < size_of::<f32>() {
        check_numeric_arithmetic(hw, ElemType::Float(FloatKind::F32), "mean divisor")?;
        return Ok(());
    }
    let extent = problem.reduced_extent() as u128;
    if let Some(max_count) = integer_max_value(acc)
        && extent > max_count
    {
        return Err(Decline::Unserved {
            why: "the reduced axis length overflows the integer mean accumulator divisor",
        });
    }
    Ok(())
}

fn check_indexed_range(hw: &Hardware, problem: &ReduceRoutineProblem) -> Result<(), Decline> {
    check_numeric_arithmetic(hw, ElemType::UInt(UIntKind::U32), "carrier index")?;
    let extent = problem.reduced_extent();
    if u32::try_from(extent).is_err() {
        return Err(Decline::Unserved {
            why: "an indexed reduction cannot address more than u32::MAX elements along one row",
        });
    }
    let last_index = extent.saturating_sub(1) as u128;
    let index_elem = match (problem.indices, problem.operation.writes()) {
        (Some(indices), _) => Some(indices.element),
        (None, ReduceWrites::Indices) => Some(problem.elements.out),
        (None, ReduceWrites::Values | ReduceWrites::Both) => None,
    };
    if let Some(elem) = index_elem
        && let Some(max_index) = integer_max_value(elem)
        && last_index > max_index
    {
        return Err(Decline::Unserved {
            why: "the reduced axis length exceeds the maximum value representable by the index output type",
        });
    }
    Ok(())
}

fn integer_max_value(elem: ElemType) -> Option<u128> {
    match elem {
        ElemType::Int(IntKind::I8) => Some(i8::MAX as u128),
        ElemType::Int(IntKind::I16) => Some(i16::MAX as u128),
        ElemType::Int(IntKind::I32) => Some(i32::MAX as u128),
        ElemType::Int(IntKind::I64) => Some(i64::MAX as u128),
        ElemType::UInt(UIntKind::U8) => Some(u8::MAX as u128),
        ElemType::UInt(UIntKind::U16) => Some(u16::MAX as u128),
        ElemType::UInt(UIntKind::U32) => Some(u32::MAX as u128),
        ElemType::UInt(UIntKind::U64) => Some(u64::MAX as u128),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{ReduceElements, ReduceIndices, ReduceOperandLayout};
    use cubecl::prelude::CubeCount;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;
    use std::sync::Arc;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const I32: ElemType = ElemType::Int(IntKind::I32);
    const U8: ElemType = ElemType::UInt(UIntKind::U8);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);
    const U64: ElemType = ElemType::UInt(UIntKind::U64);

    #[test]
    fn settings_cross_the_microkernels_with_the_knobs() {
        let crossed =
            ReducePlanner::each_microkernel_with(vec!['a', 'b'], [1, 2], |microkernel, knob| {
                (microkernel, knob)
            });
        assert_eq!(crossed, vec![('a', 1), ('a', 2), ('b', 1), ('b', 2)]);
    }

    #[test]
    fn the_estimated_work_is_the_problems_item_on_the_grids_planes() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[64, 300], 1, ReduceOperation::Sum);
        let (_, grid) =
            ReducePlanner::plan_unit_launch(&hw, &problem, 1, 4).expect("the unit launch fits");
        let (item, planes) = ReducePlanner::estimated_work(&problem, &grid);
        assert_eq!(
            (item, planes.count),
            (problem.work_item(), grid.planes().count)
        );
    }

    #[test]
    fn levels_a_device_cannot_launch_decline() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[64, 300], 1, ReduceOperation::Sum);
        let levels = Levels::leaf(&problem.owner_box_at_lane_count(1))
            .cubes(&[BATCH])
            .build();
        let cube = CubeResources {
            plane_width: hw.dispatch_plane_size(),
            shared_memory: hw.shared_memory_budget() + 1,
        };
        assert!(ReducePlanner::place(&hw, problem.space(), levels, cube).is_err());
    }

    #[test]
    fn a_split_launch_lays_its_parts_along_x() {
        let hw = devices::m2_pro();
        let cube = CubeResources {
            plane_width: 64,
            shared_memory: 0,
        };
        let problem = ReduceRoutineProblem::dense(&[2, 3 * 64], 1, ReduceOperation::Sum);
        let (_, grid) =
            ReducePlanner::plan_split_launch(&hw, &problem, |_| problem.space(), cube, 1, 1)
                .expect("an M2 Pro launches six cubes");
        assert!(matches!(grid.launch.cube_count, CubeCount::Static(3, 2, 1)));
    }

    #[test]
    fn the_widest_line_bounds_the_width() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum);
        let lane_count = ReducePlanner::plan_lane_count(
            &hw,
            &problem,
            Vectorization::new(),
            LaneCountLimits {
                widest_line: Some(1),
                ..Default::default()
            },
        )
        .expect("a buffer's input takes any line the device reads");
        assert_eq!(lane_count, 1);
    }

    #[test]
    fn rows_across_the_axis_are_read_a_line_at_a_time() {
        let hw = devices::m2_pro();
        let dense = ReduceRoutineProblem::dense(&[4096, 4], 0, ReduceOperation::ArgMax);
        let lane_count = ReducePlanner::plan_lane_count(
            &hw,
            &dense,
            Vectorization::new(),
            LaneCountLimits::default(),
        )
        .expect("a buffer's input takes any line the device reads");
        assert!(lane_count > 1);
    }

    #[test]
    fn strided_indices_narrow_the_width() {
        let hw = devices::m2_pro();
        let dense = ReduceRoutineProblem::dense(&[4096, 4], 0, ReduceOperation::ArgMax);
        let problem = ReduceRoutineProblem {
            indices: Some(ReduceIndices {
                element: U32,
                layout: ReduceOperandLayout::dense_rows(1),
            }),
            ..dense
        };
        let mut vectorization = Vectorization::new();
        vectorization.require(problem.work_item().requirement());
        let lane_count = ReducePlanner::plan_lane_count(
            &hw,
            &problem,
            vectorization,
            LaneCountLimits::default(),
        )
        .expect("a buffer's input takes any line the device reads");
        assert_eq!(lane_count, 1);
    }

    #[test]
    fn input_start_offset_narrows_the_lane_count() {
        let hw = devices::m2_pro();
        let mut problem = ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum);
        problem.input_layout.start_bytes = 4; // 1 f32 element offset -> lane_count 1
        let lane_count = ReducePlanner::plan_lane_count(
            &hw,
            &problem,
            Vectorization::new(),
            LaneCountLimits::default(),
        )
        .expect("offset narrows lane count instead of failing");
        assert_eq!(lane_count, 1);
    }

    #[test]
    fn out_and_indices_start_offsets_narrow_the_lane_count() {
        let hw = devices::m2_pro();
        let mut out_offset = ReduceRoutineProblem::dense(&[4096, 16], 0, ReduceOperation::Sum);
        out_offset.out_layout.start_bytes = 4;
        let mut vec_out = Vectorization::new();
        vec_out.require(out_offset.work_item().requirement());
        assert_eq!(
            ReducePlanner::plan_lane_count(&hw, &out_offset, vec_out, LaneCountLimits::default()),
            Ok(1)
        );

        let mut idx_offset = ReduceRoutineProblem::dense(&[4096, 16], 0, ReduceOperation::ArgMax);
        idx_offset.indices = Some(ReduceIndices {
            element: U32,
            layout: ReduceOperandLayout {
                start_bytes: 4,
                ..ReduceOperandLayout::dense_rows(16)
            },
        });
        let mut vec_idx = Vectorization::new();
        vec_idx.require(idx_offset.work_item().requirement());
        assert_eq!(
            ReducePlanner::plan_lane_count(&hw, &idx_offset, vec_idx, LaneCountLimits::default()),
            Ok(1)
        );
    }

    #[test]
    fn out_and_indices_vector_ceilings_cap_across_axis_width() {
        let hw = devices::strix_halo(); // max_vector_size = 8, load_width = 128 -> f16 ceiling 8, u64 ceiling 2
        let mut problem = ReduceRoutineProblem::dense(&[4096, 16], 0, ReduceOperation::ArgMax);
        problem.elements = ReduceElements {
            input: F16,
            accumulator: F16,
            out: U64,
        };
        let mut vectorization = Vectorization::new();
        vectorization.require(problem.work_item().requirement());
        let lane_count = ReducePlanner::plan_lane_count(
            &hw,
            &problem,
            vectorization,
            LaneCountLimits::default(),
        )
        .expect("valid lane count");
        assert!(lane_count <= hw.vector_ceiling(U64));
    }

    #[test]
    fn extra_elements_cap_lane_count_for_partials() {
        let hw = devices::strix_halo(); // f16 ceiling 8, f32 ceiling 4
        let mut problem = ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum);
        problem.elements = ReduceElements::for_operation(ReduceOperation::Sum, F16, None);
        let lane_count = ReducePlanner::plan_lane_count(
            &hw,
            &problem,
            Vectorization::new(),
            LaneCountLimits {
                widest_line: None,
                extra_elements: [Some(F32), None],
            },
        )
        .expect("valid lane count");
        assert!(lane_count <= hw.vector_ceiling(F32));
    }

    #[test]
    fn a_unit_launch_clamps_plane_width_on_narrow_devices() {
        let mut hw = devices::wgpu_no_subgroups();
        Arc::make_mut(&mut hw.properties)
            .hardware
            .max_units_per_cube = 64;
        Arc::make_mut(&mut hw.properties).hardware.max_cube_dim.0 = 64;
        let problem = ReduceRoutineProblem::dense(&[64, 300], 1, ReduceOperation::Sum);
        let (_, grid) = ReducePlanner::plan_unit_launch(&hw, &problem, 1, 1)
            .expect("clamped single-plane unit launch fits narrow device");
        assert_eq!(grid.launch.units_per_cube(), 64);
    }

    #[test]
    fn admission_declines_tiled_operands() {
        let hw = devices::m2_pro();
        let mut problem = ReduceRoutineProblem::dense(&[4, 64], 1, ReduceOperation::Sum);
        problem.input_layout.is_tiled = true;
        assert_eq!(
            ReducePlanner::plan_admission(&hw, &problem),
            Err(TILED_OPERAND_UNSUPPORTED)
        );
    }

    #[test]
    fn admission_declines_unsupported_element_usage() {
        let mut hw = devices::m2_pro();
        devices::features(&mut hw).types.elem.remove(&F16);
        let mut problem = ReduceRoutineProblem::dense(&[4, 64], 1, ReduceOperation::Sum);
        problem.elements = ReduceElements::for_operation(ReduceOperation::Sum, F16, None);
        assert!(matches!(
            ReducePlanner::plan_admission(&hw, &problem),
            Err(Decline::Unserved { .. })
        ));
    }

    #[test]
    fn admission_declines_indexed_row_past_32_bits() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[1, 1usize << 32], 1, ReduceOperation::ArgMax);
        assert!(matches!(
            ReducePlanner::plan_admission(&hw, &problem),
            Err(Decline::Unserved { .. })
        ));
    }

    #[test]
    fn admission_declines_narrow_index_output_overflow() {
        let hw = devices::m2_pro();
        let mut problem = ReduceRoutineProblem::dense(&[2, 300], 1, ReduceOperation::ArgMax);
        problem.elements.out = U8;
        assert!(matches!(
            ReducePlanner::plan_admission(&hw, &problem),
            Err(Decline::Unserved { .. })
        ));
    }

    #[test]
    fn admission_declines_i32_mean_divisor_overflow() {
        let hw = devices::m2_pro();
        let mut problem =
            ReduceRoutineProblem::dense(&[1, (i32::MAX as usize) + 1], 1, ReduceOperation::Mean);
        problem.elements = ReduceElements::for_operation(ReduceOperation::Mean, I32, None);
        assert!(matches!(
            ReducePlanner::plan_admission(&hw, &problem),
            Err(Decline::Unserved { .. })
        ));
    }

    #[test]
    fn an_input_wider_than_the_device_can_read_declines() {
        let mut problem = ReduceRoutineProblem::dense(&[64, 4096], 1, ReduceOperation::Sum);
        problem.input_layout = ReduceOperandLayout::stored_piece(64);
        let declined = ReducePlanner::plan_lane_count(
            &devices::m2_pro(),
            &problem,
            Vectorization::new(),
            LaneCountLimits::default(),
        )
        .expect_err("the device cannot read 64 elements per line");
        assert_eq!(declined, UNBOUND_LINES_NARROWER);
    }

    #[test]
    fn a_two_wide_input_declines_when_the_row_requires_scalar_reads() {
        let mut problem = ReduceRoutineProblem::dense(&[64, 7], 1, ReduceOperation::Sum);
        problem.input_layout = ReduceOperandLayout::stored_piece(2);
        let declined = ReducePlanner::plan_lane_count(
            &devices::m2_pro(),
            &problem,
            Vectorization::new(),
            LaneCountLimits::default(),
        )
        .expect_err("a scalar read would split the caller's two-element line");
        assert_eq!(declined, UNBOUND_LINES_NARROWER);
    }
}
