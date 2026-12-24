//! A float `[rows, width]` matrix stored in tiles that a row producer writes directly into.

use crate::kernels::tensor::{Placement, PlainTensor};
use cubecl::ir::ElemType;
use cubecl::tile::Launcher;
use cubecl::tile::launch::{Bound, Decline};
use cubek_microkernel::row_store::{ROWS, WIDTH};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// What a tiled launch declines before preparing anything: an output that is not a float matrix
/// of the producer's rows stored in tiles, at the producer's element.
pub const TILED_ROWS_UNSERVED: Decline = Decline::FormatUnserved {
    why: "a tiled output is a float matrix of the producer's rows, stored in tiles, at its element",
};

/// A float `[rows, width]` matrix stored in tiles that a producer writes its rows into, as a
/// product reads an operand stored in tiles: allocated by the caller, and bound over the rows and
/// the row span with the tiling its binding states, which every store's write lands through.
/// Nothing is staged and nothing is relaid out after.
#[derive(Debug, Clone)]
pub struct TiledRows {
    tensor: PlainTensor,
}

impl TiledRows {
    /// `out`, a matrix of `rows` rows of `width` elements of `element` stored in tiles.
    ///
    /// # Errors
    ///
    /// [`TILED_ROWS_UNSERVED`].
    pub fn new(
        out: PlainTensor,
        rows: usize,
        width: usize,
        element: ElemType,
    ) -> Result<Self, Decline> {
        let fits =
            out.is_tiled() && out.elem() == element && out.shape().as_slice() == [rows, width];
        match fits {
            true => Ok(Self { tensor: out }),
            false => Err(TILED_ROWS_UNSERVED),
        }
    }

    /// The matrix bound under `launcher` over the rows and the row span, `width` elements a line.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses to bind the matrix the routine prepared.
    pub fn bind(&self, launcher: &Launcher, width: usize) -> Result<Bound, Decline> {
        launcher
            .arg(self.tensor.binding().clone(), self.tensor.elem())
            .dimensions(&[ROWS, WIDTH])
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)
    }
}

/// Where the matrix lies: the alignment its tiles give a line of the rows narrows the width every
/// operand of the producer binds at to one a stored piece of a tile holds.
impl From<&TiledRows> for Placement {
    fn from(rows: &TiledRows) -> Self {
        Self::from(&rows.tensor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiled::storage::{StorageLevels, empty};
    use cubecl::ir::FloatKind;
    use cubecl::std::tensor::TensorHandle;
    use cubecl::zspace::shape;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_test_utils::client;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn tiled_f32(rows: usize, width: usize) -> PlainTensor {
        let storage = StorageLevels::new(&[(K, 16), (M, 8)]).grid(&[K, M]);
        let handle = empty(&client(), &[rows, width], &[M, K], F32, None, storage)
            .expect("empty tiled matrix");
        PlainTensor::from_handle(handle)
    }

    #[test]
    fn wrong_dtype_declines() {
        let declined = TiledRows::new(tiled_f32(32, 64), 32, 64, F16).err();
        assert_eq!(declined, Some(TILED_ROWS_UNSERVED));
    }

    #[test]
    fn wrong_shape_declines() {
        let declined = TiledRows::new(tiled_f32(32, 64), 32, 80, F32).err();
        assert_eq!(declined, Some(TILED_ROWS_UNSERVED));
    }

    #[test]
    fn untiled_tensor_declines() {
        let plain = PlainTensor::from_handle(TensorHandle::zeros(&client(), shape![32, 64], F32));
        let declined = TiledRows::new(plain, 32, 64, F32).err();
        assert_eq!(declined, Some(TILED_ROWS_UNSERVED));
    }
}
