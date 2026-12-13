use crate::row_store::OwnerLines;
use cubecl::ir::ElemType;
use cubecl::tile::{Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::microkernel::{ArithmeticInstruction, UnitWork};

/// How an owner's units share the run of the row they hold: `elements` of the tile, in lines of
/// the width the tile binds at, each of `units` units taking every `units`-th line, so consecutive
/// units read consecutive lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HeldRowShape {
    /// Elements of the run the owner holds, whole lines at every width the tile binds at.
    pub elements: usize,
    /// Units sharing them.
    pub units: usize,
}

impl HeldRowShape {
    /// The most lines one unit's walk of its share unrolls: past it the registers, not the row,
    /// bound the kernel, an unrolled walk takes longer to compile than the launch it serves takes
    /// to run, and the share is walked in a loop.
    pub const MAX_LINES_PER_UNIT: usize = 16;

    /// Lines of the run at `width`.
    pub fn lines_at_width(&self, width: usize) -> usize {
        self.elements.div_ceil(width.max(1))
    }

    /// Lines one unit holds at `width`: every `units`-th of the run, the last unit's share one
    /// short where the units do not divide it.
    pub fn per_unit_at_width(&self, width: usize) -> usize {
        self.lines_at_width(width).div_ceil(self.units.max(1))
    }

    /// What one unit holds of the work, its lines `width` elements of `element` wide: the lines in
    /// registers beside its partial, a lower bound counting what it keeps live and not what the
    /// compiler adds, squared with the device's vector arithmetic.
    pub fn work_at_width(&self, width: usize, element: ElemType) -> UnitWork {
        let bytes = self.per_unit_at_width(width) * width * element.size();
        UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: bytes.div_ceil(size_of::<u32>()) as u32 + 1,
        }
    }
}

/// One unit's share of an owner's row, in registers between the row's two passes: read once,
/// squared into the unit's partial in `f32` as it lands (an `f16` square-sum overflows at a
/// magnitude of about 256), then scaled and written out of the registers.
///
/// Unit `unit` holds lines `unit + i · units` of the tile it is handed ([`HeldRowShape`]), at the
/// width `N` the tile binds at; a share past
/// [`MAX_LINES_PER_UNIT`](HeldRowShape::MAX_LINES_PER_UNIT) lines is walked in a loop.
#[derive(CubeType)]
pub struct HeldRow<E: Float, N: Size> {
    lines: Array<Vector<E, N>>,
    #[cube(comptime)]
    shape: HeldRowShape,
}

#[cube]
impl<E: Float, N: Size> HeldRow<E, N> {
    /// Registers for one unit's share of a row laid out as `shape` says, holding nothing yet.
    pub fn new(#[comptime] shape: HeldRowShape) -> Self {
        let width = N::value();
        HeldRow::<E, N> {
            lines: Array::new(comptime!(shape.per_unit_at_width(width))),
            shape,
        }
    }

    /// Unit `unit`'s lines of `input`, windowed to the owner's run, read into the registers;
    /// returns the sum of their squares.
    ///
    /// A unit's last line lies past the run where the units do not divide it: it is read clamped
    /// onto the run's last, so every register holds a line, and its square counts as the sum's
    /// identity.
    pub fn load(&mut self, input: &Tile, unit: usize) -> f32 {
        let shape = comptime!(self.shape);
        let width = N::value();
        let (lines, per_unit) =
            comptime!((shape.lines_at_width(width), shape.per_unit_at_width(width)));
        let unrolled = comptime!(per_unit <= HeldRowShape::MAX_LINES_PER_UNIT);
        let read = input.flat::<E, N>();
        let identity = Vector::<f32, N>::new(Monoid::identity::<f32>(Monoid::Sum));

        let mut partial = Monoid::identity::<f32>(Monoid::Sum);
        #[unroll(unrolled)]
        for i in 0..per_unit {
            let line = unit + i * shape.units;
            let held = read.read(min(line, lines - 1));
            self.lines[i] = held;
            let wide = Vector::<f32, N>::cast_from(held);
            let in_run = lines.is_multiple_of(shape.units) || line < lines;
            let square = select(in_run, wide * wide, identity);
            partial = Monoid::Sum.combine::<f32>(
                partial,
                Monoid::reduce::<f32, N>(square, width, Monoid::Sum),
            );
        }

        partial
    }

    /// Unit `unit`'s lines written into `out`, each scaled by `factor` in `f32`, cast back, and
    /// multiplied by its line of `weight`; `out` and `weight` are the owner's run, and a line past
    /// it is not written.
    pub fn write(&self, weight: &Tile, out: &mut OwnerLines, unit: usize, factor: f32) {
        let shape = comptime!(self.shape);
        let width = N::value();
        let (lines, per_unit) =
            comptime!((shape.lines_at_width(width), shape.per_unit_at_width(width)));
        let unrolled = comptime!(per_unit <= HeldRowShape::MAX_LINES_PER_UNIT);
        let weights = weight.flat::<E, N>();
        let factor = Vector::<f32, N>::cast_from(factor);

        #[unroll(unrolled)]
        for i in 0..per_unit {
            let line = unit + i * shape.units;
            if lines.is_multiple_of(shape.units) || line < lines {
                let normalized =
                    Vector::<E, N>::cast_from(Vector::<f32, N>::cast_from(self.lines[i]) * factor);
                out.write::<E, N>(line, normalized * weights.read(line));
            }
        }
    }
}
