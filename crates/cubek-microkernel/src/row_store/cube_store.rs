use super::{CubeStage, OwnerLines};
use cubecl::tile::{Region, StageStorage, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// A cube's window of a producer's output, and where the cube's owners write their lines: the
/// window itself, or a stage of the cube's box that [`finish`](Self::finish) encodes into the
/// window once every owner has written its run.
///
/// The stage is the cube's alone, laid out in rows over its box, so an owner's run of it starts
/// where the owners before it end: the offset an owner hands [`owner`](Self::owner).
///
/// # Assumptions
///
/// - Every unit of the cube calls [`finish`](Self::finish), after its last write through an
///   owner's lines.
///
/// # Guarantees
///
/// - Under [`CubeStage::Direct`] it allocates nothing and issues no barrier.
/// - Under [`CubeStage::Encoded`] it allocates one stage of shared memory over the cube's box,
///   and [`finish`](Self::finish) returns only once the cube has met after encoding it, so the
///   stage may be written again.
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
        let stage = stage_of::<E, N>(&out, form.clone());
        CubeStore { out, stage, form }
    }

    /// Where the owner of `region` writes its lines: its window of the output, or its run of the
    /// stage, which starts `first` lines into it.
    pub fn owner(&self, region: &Region, first: usize) -> OwnerLines {
        owner_lines(
            &self.out,
            &self.stage,
            region,
            first,
            comptime!(self.form.clone()),
        )
    }

    /// Once every owner has written its lines: nothing more, or the cube meets, encodes its
    /// stage into its window, calibrating each block's scale from its largest magnitude, and
    /// meets again.
    pub fn finish(&mut self) {
        encode_stage(&mut self.out, &self.stage, comptime!(self.form.clone()));
    }
}

/// What the owners write into under `form`: `out` itself, or a stage of the cube's box.
#[cube]
fn stage_of<E: Float, N: Size>(out: &Tile, #[comptime] form: CubeStage) -> Tile {
    match form {
        CubeStage::Direct => out.clone(),
        CubeStage::Encoded { cube_box } => {
            Tile::smem::<E>(cube_box, N::value(), StageStorage::STRIDED, 0usize)
        }
    }
}

/// The lines the owner of `region` writes under `form`: its window of `out`, or the run of
/// `stage` that starts `first` lines in.
#[cube]
fn owner_lines(
    out: &Tile,
    stage: &Tile,
    region: &Region,
    first: usize,
    #[comptime] form: CubeStage,
) -> OwnerLines {
    match form {
        CubeStage::Direct => OwnerLines::from_window(out.at(region)),
        CubeStage::Encoded { .. } => OwnerLines::from_stage_run(stage.clone(), first),
    }
}

/// Nothing under a direct `form`; under an encoded one, `stage` encoded into `out`
/// ([`encode_between_meetings`]).
#[cube]
fn encode_stage(out: &mut Tile, stage: &Tile, #[comptime] form: CubeStage) {
    match form {
        CubeStage::Direct => {}
        CubeStage::Encoded { .. } => encode_between_meetings(out, stage),
    }
}

/// `stage` encoded into `out` once the cube has met, so every owner's run is written, and the
/// cube meeting again, so the stage may be written again.
#[cube]
fn encode_between_meetings(out: &mut Tile, stage: &Tile) {
    sync_cube();
    out.quantize_from(stage);
    sync_cube();
}
