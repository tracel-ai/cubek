//! A `[rows, width]` quantized matrix that a row producer encodes directly into as a matmul LHS.

use crate::kernels::tensor::{StoredRead, StoredTensor};
use cubecl::tile::launch::{Bound, Decline};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Launcher, TileTensorLaunch};
use cubek_microkernel::row_store::{ROWS, RowStore, WIDTH};
use cubek_std::layout::stored::{BlockScales, OuterScale};
use cubek_std::matmul_dimensions::{K, M};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// What an encoding launch declines before preparing anything: an output that is not a product's
/// lhs (`[M, K]`) holding the producer's rows, packed in blocks along each row or as 8-bit floats
/// under one scale a row.
pub const ENCODED_ROWS_UNSERVED: Decline = Decline::Unserved {
    why: "an encoded output is a product's [M, K] lhs, the producer's rows by their width, packed \
          in blocks along each row or 8-bit floats under one scale a row",
};

/// A `[rows, width]` matrix a producer encodes its rows into, as the lhs of a product reads it:
/// packed under block scales along each row, under at most one scale over the whole matrix
/// ([`RowStore::Packed`]), or 8-bit floats under one scale a row ([`RowStore::Scaled`]), in rows
/// or in the tiles its binding states.
#[derive(Debug, Clone)]
pub struct EncodedRows {
    encoded: StoredTensor,
    store: RowStore,
}

impl EncodedRows {
    /// `out`, a quantized matrix of `rows` rows of `width` elements over the product's lhs
    /// dimensions (`[M, K]`).
    ///
    /// # Assumptions
    ///
    /// - `out`'s scales lie in the caller's buffer: block scales in rows that
    ///   [`StoredTensor::of_quantized`] took start on a `u32` word, dense or pitched by whole
    ///   words, since it copies others and the producer would write the copy.
    /// - Where `out`'s scheme has a scale over the whole matrix, `out` holds it before the launch,
    ///   at least the rows' largest magnitude over the largest value its format holds times the
    ///   largest block scale (6 · 448 for NVFP4): the producer reads it and never writes it
    ///   ([`RowStore::packed`]).
    ///
    /// # Errors
    ///
    /// [`ENCODED_ROWS_UNSERVED`] for an `out` neither packed in blocks nor scaled a row at a
    /// time, not over `[M, K]` or not `rows` by `width`, and
    /// [`PACKED_STORE_UNSERVED`](cubek_microkernel::row_store::PACKED_STORE_UNSERVED) for blocks
    /// the store does not write.
    pub fn new(out: StoredTensor, rows: usize, width: usize) -> Result<Self, Decline> {
        let packed = match out.read() {
            StoredRead::Blocks(_) => true,
            StoredRead::ScalesAlong(Some(M)) => false,
            StoredRead::Float | StoredRead::ScalesAlong(_) => return Err(ENCODED_ROWS_UNSERVED),
        };
        if out.dimensions() != [M, K]
            || [out.matrix_extent(M), out.matrix_extent(K)] != [rows, width]
        {
            return Err(ENCODED_ROWS_UNSERVED);
        }
        let store = match packed {
            true => {
                let scheme = out.scheme().ok_or(ENCODED_ROWS_UNSERVED)?;
                RowStore::packed(&scheme, width)?
            }
            false => RowStore::Scaled,
        };
        Ok(Self {
            encoded: out,
            store,
        })
    }

    /// The store that encodes the rows into the matrix.
    pub fn store(&self) -> RowStore {
        self.store
    }

    /// The matrix bound under `launcher`, its producer's rows `width` elements a line: packed, as
    /// one tile of its words under their scales, a load a line or a word, whichever is wider, so a
    /// line of the stage the rows are encoded from lies inside one load; scaled, its values over
    /// the rows and the row span, under one scale a row, a load a line in rows or, in tiles, the
    /// piece the tiles store, which a reader takes whole.
    ///
    /// # Errors
    ///
    /// As [`StoredTensor::bind`], and [`Decline::Broken`] where the tile engine refuses to bind
    /// the scaled values the routine prepared.
    pub fn bind(&self, launcher: &Launcher, width: usize) -> Result<TileTensorLaunch, Decline> {
        match self.store {
            RowStore::Scaled => self
                .encoded
                .bind_scales_of_rows(launcher, self.scaled_values(launcher, width)?),
            _ => {
                let num_quants = self
                    .encoded
                    .scheme()
                    .map_or(1, |scheme| scheme.num_quants());
                self.encoded.bind(
                    launcher,
                    self.encoded.operand(),
                    num_quants.max(width),
                    BlockScales::Fields,
                    OuterScale::Kept,
                )
            }
        }
    }
}

impl EncodedRows {
    /// The scaled matrix's values bound under `launcher` over the rows and the row span: in rows,
    /// `width` elements a load; in tiles, the piece the tiles store.
    fn scaled_values(
        &self,
        launcher: &Launcher,
        width: usize,
    ) -> Result<TileTensorLaunch, Decline> {
        let values = self.encoded.values();
        let alignment = values.elem_alignment();
        let load = match alignment.is_stored_piece() {
            true => widest_line_of(alignment),
            false => width,
        };
        launcher
            .arg(values.binding().clone(), values.elem())
            .dimensions(&[ROWS, WIDTH])
            .vectorize(load)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)
            .map(Bound::arg)
    }
}

/// The widest line, a power of two, that `alignment` takes: a tiled buffer's stored piece.
fn widest_line_of(alignment: ElemAlignment) -> usize {
    let mut width = WIDEST_PIECE;
    while !alignment.admits(width) {
        width /= 2;
    }
    width
}

/// A line wider than any piece a buffer is stored in.
const WIDEST_PIECE: usize = 64;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::tensor::PlainTensor;
    use cubecl::ir::{ElemType, UIntKind};
    use cubecl::std::tensor::TensorHandle;
    use cubek_std::layout::tile_order::nvfp4_row_scheme as nvfp4_scheme;
    use cubek_test_utils::client;

    /// A packed NVFP4 matrix over `dimensions`, sixteen rows of sixty-four values along `K`.
    fn packed(dimensions: [cubecl::tile::Dimension; 2]) -> StoredTensor {
        let scheme = nvfp4_scheme();
        let u32 = ElemType::UInt(UIntKind::U32);
        let zeros = |shape: [usize; 2]| {
            PlainTensor::from_handle(TensorHandle::zeros(&client(), shape.to_vec(), u32))
        };
        StoredTensor::new(
            zeros([16, 64 / scheme.num_quants()]),
            // A scale byte a block of sixteen values, four a word.
            zeros([16, 1]),
            Some(zeros([1, 1])),
            scheme,
            K,
            None,
            [(dimensions[0], 16), (K, 64)],
        )
    }

    #[test]
    fn a_packed_output_of_other_rows_declines() {
        let declined = EncodedRows::new(packed([M, K]), 8, 64).err();

        assert_eq!(declined, Some(ENCODED_ROWS_UNSERVED));
    }

    #[test]
    fn a_float_output_declines() {
        let float = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client(),
            vec![16, 64],
            ElemType::Float(cubecl::ir::FloatKind::F32),
        )));

        let declined = EncodedRows::new(float, 16, 64).err();

        assert_eq!(declined, Some(ENCODED_ROWS_UNSERVED));
    }

    #[test]
    fn a_packed_output_over_other_dimensions_declines() {
        let declined = EncodedRows::new(packed([cubek_std::matmul_dimensions::N, K]), 16, 64).err();

        assert_eq!(declined, Some(ENCODED_ROWS_UNSERVED));
    }
}
