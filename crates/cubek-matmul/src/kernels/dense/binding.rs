use crate::kernels::tensor::{PlainTensor, StoredTensor};
use cubecl::tile::launch::{Bound, Decline};
use cubecl::tile::{Launcher, TileTensorLaunch};
use cubek_std::layout::stored::{BlockScales, OuterScale};
use cubek_std::matmul_dimensions::{K, N};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// The operands of one launch, bound under its launcher; `Out` is a buffer's [`Bound`] or a sink's
/// `Unbound`. A float operand is one [`Bound`]; the dense product binds each input as one tile
/// however it is stored, a packed one's words under its scales
/// ([`StoredTensor::bind`](crate::kernels::tensor::StoredTensor::bind)); the NVFP4 product binds
/// its words beside its scales. Not `Debug`: the tile DSL's `Launcher` is not.
pub struct MatmulBinding<Out, Lhs = Bound, Rhs = Bound> {
    pub launcher: Launcher,
    pub lhs: Lhs,
    pub rhs: Rhs,
    pub out: Out,
}

impl<Out, Lhs, Rhs> MatmulBinding<Out, Lhs, Rhs> {
    pub fn map_out<T>(self, f: impl FnOnce(Out) -> T) -> MatmulBinding<T, Lhs, Rhs> {
        MatmulBinding {
            launcher: self.launcher,
            lhs: self.lhs,
            rhs: self.rhs,
            out: f(self.out),
        }
    }
}

impl<Out, Lhs> MatmulBinding<Out, Lhs, TileTensorLaunch> {
    /// Marks the bound `rhs` operand (and any attached non-scalar scale buffers) for evict-first
    /// streaming global loads when `streaming` is `true`, leaving `lhs` cached.
    pub fn with_streaming_rhs(self, streaming: bool) -> Self {
        Self {
            rhs: self.rhs.with_streaming(streaming),
            ..self
        }
    }
}

/// A packed matrix and the float one it decodes into, bound under one launcher. Not `Debug`:
/// the tile DSL's `Launcher` is not.
pub struct MatmulDequantizeBinding {
    pub launcher: Launcher,
    /// The packed matrix as one tile: its words under their scales.
    pub packed: TileTensorLaunch,
    pub out: Bound,
}

impl MatmulDequantizeBinding {
    /// `packed`, its words `width` values wide, beside `into`, under `launcher`: a float `[k, n]`
    /// matrix in dense rows of the dimension the packed words do not run along, so each read of the
    /// words decodes into the line it writes.
    ///
    /// # Errors
    ///
    /// As [`StoredTensor::bind`].
    pub fn new(
        packed: &StoredTensor,
        into: &PlainTensor,
        launcher: Launcher,
        width: usize,
    ) -> Result<Self, Decline> {
        let operand = packed.operand();
        let lined = operand.lined();
        let across = match lined == K {
            true => N,
            false => K,
        };
        let (out, out_dimensions) = packed.restated(
            into,
            (across, packed.matrix_extent(across)),
            (lined, packed.matrix_extent(lined)),
        );
        let out = launcher
            .arg(out.binding().clone(), out.elem())
            .dimensions(&out_dimensions)
            .vectorize(operand.read(lined))
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        let packed = packed.bind(
            &launcher,
            operand,
            width,
            BlockScales::Fields,
            OuterScale::Kept,
        )?;
        Ok(Self {
            launcher,
            packed,
            out,
        })
    }
}
