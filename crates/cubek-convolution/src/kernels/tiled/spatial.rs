use crate::launch::SpatialWindow;
use cubecl::tile::Dimension;
use cubecl::tile::layout::{PhysicalAxisMap, Scale};
use serde::{Deserialize, Serialize};

/// One spatial dim of a convolution: the extents it reads and writes along it and the window
/// between them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpatialDim {
    /// The extent of the gathered operand: the input, or the output gradient in the data backward.
    #[serde(rename = "gathered")]
    pub gathered_cells: usize,
    #[serde(rename = "kernel")]
    pub tap_count: usize,
    /// The output's extent.
    #[serde(rename = "out")]
    pub out_cells: usize,
    pub window: SpatialWindow,
}

/// Prints the stored names, since a tune key's text carries it into the logs.
impl std::fmt::Debug for SpatialDim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpatialDim")
            .field("gathered", &self.gathered_cells)
            .field("kernel", &self.tap_count)
            .field("out", &self.out_cells)
            .field("window", &self.window)
            .finish()
    }
}

impl SpatialDim {
    /// Whether every position the window of a forward or a weight gradient reads lies in the input,
    /// so no read needs a check of its own. A data gradient reads by another map.
    pub fn reads_inside(&self) -> bool {
        let last = self.out_cells.saturating_sub(1) * self.window.stride
            + self.tap_count.saturating_sub(1) * self.window.dilation;
        self.window.padding_start == 0 && last < self.gathered_cells
    }
}

impl SpatialDim {
    /// The cells before the input gradient's start that the phases reach, never zero where the
    /// extent overruns a whole number of strides, so the output map keeps its edge checks.
    ///
    /// # Assumptions
    ///
    /// The window's stride is at least 1.
    ///
    /// # Panics
    ///
    /// On a stride of 0, against the assumption.
    pub fn phase_lead(&self) -> usize {
        match (
            self.window.padding_start,
            self.out_cells % self.window.stride,
        ) {
            (0, 0) => 0,
            (0, _) => self.window.stride,
            (padding, _) => padding,
        }
    }

    /// The cells of one phase of the input gradient along this dim: the positions
    /// `stride * cell + phase - lead`.
    ///
    /// # Assumptions
    ///
    /// The window's stride is at least 1.
    ///
    /// # Panics
    ///
    /// On a stride of 0, against the assumption.
    pub fn phased_out(&self) -> usize {
        (self.out_cells + self.phase_lead()).div_ceil(self.window.stride)
    }

    /// The taps of one phase of the weight along this dim: the taps `stride * tap + phase`.
    ///
    /// # Assumptions
    ///
    /// The window's stride is at least 1.
    ///
    /// # Panics
    ///
    /// On a stride of 0, against the assumption.
    pub fn phased_taps(&self) -> usize {
        self.tap_count.div_ceil(self.window.stride)
    }

    /// Whether some phase has a tap past the weight's end, which must read as zero.
    ///
    /// # Assumptions
    ///
    /// The window's stride is at least 1.
    pub fn has_ragged_taps(&self) -> bool {
        !self.tap_count.is_multiple_of(self.window.stride)
    }

    /// The output gradient's axis over `out` and `tap` that a phase reads: `out - tap` less the
    /// stride's worth of rows the lead takes beyond the padding. Negative before the gradient's
    /// start, and past its end where the phase has more cells than the gradient has rows.
    ///
    /// # Assumptions
    ///
    /// The window's stride is at least 1.
    ///
    /// # Panics
    ///
    /// On a stride of 0, against the assumption.
    pub fn phased_gradient_map(&self, out: Dimension, tap: Dimension) -> PhysicalAxisMap {
        let behind = (self.phase_lead() - self.window.padding_start) / self.window.stride;
        PhysicalAxisMap::scaled(&[(out, Scale::Static(1)), (tap, Scale::Static(-1))])
            .shifted(-(behind as isize))
    }

    /// The input gradient's axis over `out` and `phase`: `stride * out + phase - lead`.
    ///
    /// # Assumptions
    ///
    /// The window's stride is at least 1.
    ///
    /// # Panics
    ///
    /// On a stride of 0, against the assumption.
    pub fn phased_out_map(&self, out: Dimension, phase: Dimension) -> PhysicalAxisMap {
        PhysicalAxisMap::disjoint(&[(out, self.window.stride), (phase, 1)])
            .shifted(-(self.phase_lead() as isize))
    }

    /// The weight's tap axis over `tap` and `phase`: `stride * tap + phase`. Where some phase has a
    /// tap past the end the stride is a launch value (`ConvProblem::phased_tap_strides`), so the map is
    /// not a radix chain that the tile would take as in bounds.
    ///
    /// # Assumptions
    ///
    /// The window's stride is at least 1.
    pub fn phased_tap_map(&self, tap: Dimension, phase: Dimension) -> PhysicalAxisMap {
        match self.has_ragged_taps() {
            true => PhysicalAxisMap::scaled(&[
                (
                    tap,
                    Scale::Dynamic {
                        max: self.window.stride,
                    },
                ),
                (phase, Scale::Static(1)),
            ]),
            false => PhysicalAxisMap::disjoint(&[(tap, self.window.stride), (phase, 1)]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::tiled::ConvDimension;
    use crate::launch::{SpatialExtent, TapCount};
    use cubecl::tile::layout::Offset;

    fn strided(kernel: usize, stride: usize, padding: usize, out: usize) -> SpatialDim {
        padded(kernel, stride, (padding, padding as isize), out)
    }

    fn padded(
        kernel: usize,
        stride: usize,
        (padding_start, padding_end): (usize, isize),
        out: usize,
    ) -> SpatialDim {
        let window = SpatialWindow {
            stride,
            padding_start,
            dilation: 1,
            padding_end,
        };
        let gathered = window.output(SpatialExtent(out), TapCount(kernel));
        SpatialDim {
            gathered_cells: gathered,
            tap_count: kernel,
            out_cells: out,
            window,
        }
    }

    /// The dims the phase tests sweep: every window whose forward output has at least one cell, its
    /// end padded as its beginning, less and more.
    fn swept_dims() -> impl Iterator<Item = SpatialDim> {
        (1..=7_usize).flat_map(|kernel| {
            (2..=4_usize).flat_map(move |stride| {
                (0..kernel).flat_map(move |padding| {
                    (-2..=2_isize).flat_map(move |uneven| {
                        let ends = (padding, padding as isize + uneven);
                        (1..=17_usize)
                            .filter(move |&out| {
                                (out + padding) as isize + ends.1 >= kernel as isize
                            })
                            .map(move |out| padded(kernel, stride, ends, out))
                    })
                })
            })
        })
    }

    /// The input gradient cells that `phase` of `dim` writes, as `(cell, position)`.
    fn written_cells(dim: &SpatialDim, phase: usize) -> impl Iterator<Item = (usize, usize)> {
        let (stride, lead, out) = (dim.window.stride, dim.phase_lead(), dim.out_cells);
        (0..dim.phased_out())
            .map(move |cell| (cell, (stride * cell + phase).wrapping_sub(lead)))
            .filter(move |&(_, position)| position < out)
    }

    /// The phases cover every input gradient cell once.
    #[test]
    fn phases_partition_the_input_gradient() {
        for dim in swept_dims() {
            let mut written = vec![0; dim.out_cells];
            for phase in 0..dim.window.stride {
                for (_, position) in written_cells(&dim, phase) {
                    written[position] += 1;
                }
            }
            assert!(written.iter().all(|&count| count == 1), "{dim:?}");
        }
    }

    /// A phase's cell and tap read the gradient row that the forward window paired with that cell
    /// and weight tap, or nothing where the forward window has no such pair.
    #[test]
    fn each_tap_pairs_the_forward_row() {
        for dim in swept_dims() {
            let (stride, padding) = (
                dim.window.stride as isize,
                dim.window.signed_padding_start(),
            );
            let rows = dim.gathered_cells as isize;
            let behind =
                ((dim.phase_lead() - dim.window.padding_start) / dim.window.stride) as isize;
            for phase in 0..dim.window.stride {
                for (cell, position) in written_cells(&dim, phase) {
                    for tap in 0..dim.phased_taps() {
                        let weight = dim.window.stride * tap + phase;
                        let row = cell as isize - tap as isize - behind;
                        let reads = weight < dim.tap_count && (0..rows).contains(&row);
                        let paired = position as isize + padding - weight as isize;
                        let pair = (paired.rem_euclid(stride) == 0)
                            .then_some(paired.div_euclid(stride))
                            .filter(|o| weight < dim.tap_count && (0..rows).contains(o));
                        assert_eq!(reads.then_some(row), pair, "{dim:?} x{position} k{weight}");
                    }
                }
            }
        }
    }

    /// A map that is a radix chain over its extents reads as in bounds, so a dim whose cells run
    /// past the buffer's end must not have one.
    #[test]
    fn a_phased_dim_that_overruns_its_axis_has_a_map_that_is_not_a_radix_chain() {
        let chain = |dim: SpatialDim| dim.phased_out() * dim.window.stride == dim.out_cells;
        let exact = strided(4, 2, 0, 8);
        assert_eq!(exact.phase_lead(), 0);
        assert!(chain(exact) && !exact.has_ragged_taps());
        let (out, phase) = (ConvDimension::Out(0), ConvDimension::Phase(0));
        let map = |dim: SpatialDim| dim.phased_out_map(out.as_dimension(), phase.as_dimension());
        assert_eq!(map(exact).offset(), Offset::Static(0));
        assert_ne!(map(strided(3, 2, 0, 7)).offset(), Offset::Static(0));
        let ragged = strided(3, 2, 0, 7);
        assert_eq!(ragged.phase_lead(), 2);
        assert!(ragged.has_ragged_taps());
        assert_eq!(strided(3, 2, 1, 7).phase_lead(), 1);
    }
}
