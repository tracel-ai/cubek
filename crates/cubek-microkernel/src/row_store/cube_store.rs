use super::{CubeStage, OwnerLines};
use cubecl::tile::{Region, StageStorage, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// A cube's window of a producer's output, and where the cube's owners write their lines: the
/// window itself, or a stage of the cube's box that [`finish`](Self::finish) encodes into the
/// window once every owner has written its run.
///
/// The stage is the cube's alone, laid out in rows over its box, so an owner's run of it starts
/// where the owners before it end: the offset an owner hands [`owner`](Self::owner).
#[derive(CubeType)]
pub struct CubeStore {
    out: Tile,
    stage: Tile,
    #[cube(comptime)]
    form: CubeStage,
}

#[cube]
impl CubeStore {
    /// The store of `out`, the cube's window of the output, its lines `N` elements of `E` wide,
    /// written as `form` says.
    pub fn new<E: Float, N: Size>(out: Tile, #[comptime] form: CubeStage) -> CubeStore {
        let stage = match form.clone() {
            CubeStage::Direct => out.clone(),
            CubeStage::Encoded { cube_box } => {
                Tile::smem::<E>(cube_box, N::value(), StageStorage::STRIDED, 0usize)
            }
        };
        CubeStore { out, stage, form }
    }

    /// Where the owner of `region` writes its lines: its window of the output, or its run of the
    /// stage, which starts `first` lines into it.
    pub fn owner(&self, region: &Region, first: usize) -> OwnerLines {
        match comptime!(self.form.clone()) {
            CubeStage::Direct => OwnerLines::from_window(self.out.at(region)),
            CubeStage::Encoded { .. } => OwnerLines::from_stage_run(self.stage.clone(), first),
        }
    }

    /// Once every owner has written its lines: nothing more, or the cube meets and encodes its
    /// stage into its window, calibrating each block's scale from its largest magnitude.
    pub fn finish(&mut self) {
        if comptime!(matches!(self.form, CubeStage::Encoded { .. })) {
            sync_cube();
            self.out.quantize_from(&self.stage);
        }
    }
}
