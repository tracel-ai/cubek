use crate::dual_contract::plane::ScoreHolder;
use crate::dual_contract::{B, D, DV, G, KV, Q, S};
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use cubecl::tile::stage::RowChunks;
use cubecl::tile::{Dimension, Region, StageOrder, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// A plane's windows of shared memory between a step's contractions: its scores and the gradient
/// against its probabilities, summed in `EA`, and the one of them the next contraction loads, cast
/// to the staged element. The plane meets on `sync_plane` around each.
#[derive(CubeType, Clone)]
pub struct ScoreWindows {
    pub scores: Tile,
    pub gradients: Tile,
    pub cast: Tile,
}

#[cube]
impl ScoreWindows {
    /// The windows of one step of `walk`, laid out along `dimensions`: every plane's the step
    /// holds.
    pub fn open<EA: Float, ES: Float>(
        walk: &Walk,
        #[comptime] dimensions: Vec<Dimension>,
    ) -> ScoreWindows {
        ScoreWindows {
            scores: Tile::scratch::<EA>(walk, dimensions.clone(), StageStorage::STRIDED),
            gradients: Tile::scratch::<EA>(walk, dimensions.clone(), StageStorage::STRIDED),
            cast: Tile::scratch::<ES>(walk, dimensions, StageStorage::STRIDED),
        }
    }

    /// The windows of one step of `walk` along `dimensions`, where `holder` reads the score through
    /// them; none where it holds the score in its fragments.
    pub fn held_or_open<EA: Float, ES: Float>(
        walk: &Walk,
        #[comptime] dimensions: Vec<Dimension>,
        #[comptime] holder: ScoreHolder,
    ) -> ComptimeOption<ScoreWindows> {
        match holder {
            ScoreHolder::Window => {
                ComptimeOption::new_Some(ScoreWindows::open::<EA, ES>(walk, dimensions))
            }
            ScoreHolder::Fragments => ComptimeOption::new_None(),
        }
    }

    /// What each step contracts a gradient's sum with, over the box of one step's score laid out
    /// along `dimensions`, which the sum is opened against: the windows' cast to the operands'
    /// element, or, held in fragments, an accumulator over the same box opened against `against`,
    /// which holds no memory.
    pub fn cast_box<EA: Float>(
        windows: &ComptimeOption<ScoreWindows>,
        walk: &Walk,
        #[comptime] dimensions: Vec<Dimension>,
        against: &Tile,
    ) -> Tile {
        #[comptime]
        match windows {
            ComptimeOption::Some(windows) => windows.cast.clone(),
            ComptimeOption::None => Tile::stage_accumulator::<EA>(walk, dimensions, against),
        }
    }

    /// `plane`'s windows, where there are any.
    pub fn held_at(
        windows: &ComptimeOption<ScoreWindows>,
        plane: &Region,
    ) -> ComptimeOption<ScoreWindows> {
        #[comptime]
        match windows {
            ComptimeOption::Some(windows) => ComptimeOption::new_Some(windows.at(plane)),
            ComptimeOption::None => ComptimeOption::new_None(),
        }
    }

    /// Where a step held in fragments leaves the score's gradient cast for a share of the query's
    /// gradient to read transposed: a window of the staged element over one step of `walk`, keys
    /// first, where `holder` keeps the score in its fragments, laid out as the walk's stages are
    /// for the loads that read it ([`stage_storage`](Self::stage_storage)); none where it reads
    /// the score through windows, which leave it in their own cast window.
    pub fn share_window<ES: Float>(
        walk: &Walk,
        #[comptime] holder: ScoreHolder,
        #[comptime] score: PlaneFragmentMatmulMicrokernel,
    ) -> ComptimeOption<Tile> {
        match holder {
            ScoreHolder::Fragments => ComptimeOption::new_Some(Tile::scratch::<ES>(
                walk,
                comptime!(vec![S, Q]),
                comptime!(ScoreWindows::stage_storage(holder, score)),
            )),
            ScoreHolder::Window => ComptimeOption::new_None(),
        }
    }

    /// The cast window a step read through windows leaves the score's gradient in, which a share
    /// of the query's gradient reads transposed.
    pub fn cast_of(windows: &ComptimeOption<ScoreWindows>) -> Tile {
        #[comptime]
        match windows {
            ComptimeOption::Some(windows) => windows.cast.clone(),
            ComptimeOption::None => panic!(
                "ScoreWindows::cast_of: called on the windows of a plane that reads its score \
                 through them, which a plane holding it in fragments does not open"
            ),
        }
    }

    /// `plane`'s part of `window`, where there is one.
    pub fn window_at(window: &ComptimeOption<Tile>, plane: &Region) -> ComptimeOption<Tile> {
        #[comptime]
        match window {
            ComptimeOption::Some(window) => ComptimeOption::new_Some(window.at(plane)),
            ComptimeOption::None => ComptimeOption::new_None(),
        }
    }

    /// `plane`'s windows.
    pub fn at(&self, plane: &Region) -> ScoreWindows {
        ScoreWindows {
            scores: self.scores.at(plane),
            gradients: self.gradients.at(plane),
            cast: self.cast.at(plane),
        }
    }
}

impl ScoreWindows {
    /// The storage a backward walk holds its stages in, its planes contracting through `score`'s
    /// instruction and keeping the score as `holder` says.
    ///
    /// A row of a head of 64 or 128 `f16` spans a whole number of the banks' 128 bytes, so a
    /// matrix instruction loading the same columns of several rows of a row-major stage reads one
    /// bank several times over. A plane holding its score in manual-mma fragments loads every
    /// stage by `ldmatrix`, each row at its own address, so its stages lie in tiles of the
    /// instruction's depth along every dimension, each row's chunks swizzled over the banks. A
    /// plane reading through windows loads cmma fragments, which read a tile off a pointer and a
    /// stride, so row-major.
    pub fn stage_storage(
        holder: ScoreHolder,
        score: PlaneFragmentMatmulMicrokernel,
    ) -> StageStorage {
        match holder {
            ScoreHolder::Fragments => fragment_stages(score),
            ScoreHolder::Window => StageStorage::STRIDED,
        }
    }
}

/// [`ScoreWindows::stage_storage`] for a plane holding its score in `score`'s manual-mma
/// fragments: tiles of the instruction's depth along every dimension of a row, one along the
/// batch dimensions, each row's chunks swizzled over the banks.
fn fragment_stages(score: PlaneFragmentMatmulMicrokernel) -> StageStorage {
    let [_, _, (_, depth)] = score.instruction().shape();
    let block = [B, KV, G]
        .map(|dimension| (dimension, 1))
        .into_iter()
        .chain([Q, S, D, DV].map(|dimension| (dimension, depth)))
        .collect();
    StageStorage::Tiled {
        block,
        chunks: RowChunks::Swizzled,
        order: StageOrder::AsSource,
    }
}
