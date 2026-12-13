use cubecl::{self as cubecl, CubeLaunch, CubeType, cube, prelude::*};

/// Row-major packed NVFP4 layout strides.
///
/// # Assumptions
///
/// - `row_words >= cols / 8` and `row_scale_words >= cols / 64` for every row written.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct RowsNvfp4Layout {
    pub row_words: u32,
    pub row_scale_words: u32,
}

#[cube]
impl RowsNvfp4Layout {
    /// Linear `u32` indices `(word_idx, scale_idx)` for row `r`, 64-element group starting at
    /// `k_start`, and `lane_in_group` in `0..8`.
    ///
    /// # Assumptions
    ///
    /// - `k_start` is a multiple of 64, `lane_in_group < 8`, and the resulting indices fit in
    ///   `u32`.
    ///
    /// # Guarantees
    ///
    /// - Returns the linear word and scale-word indices for `(r, k_start, lane_in_group)`.
    pub fn indices(&self, r: u32, k_start: u32, lane_in_group: u32) -> (u32, u32) {
        let word_idx = r * self.row_words + (k_start / 8u32) + lane_in_group;
        let scale_idx = r * self.row_scale_words + (k_start / 64u32);
        (word_idx, scale_idx)
    }
}

/// Row-by-row tile-order `(tile_k, tile_rows)` packed NVFP4 layout descriptor with optional strip
/// stagger.
///
/// # Assumptions
///
/// - `tile_k > 0` is a multiple of 64 and `tile_rows > 0`.
/// - `strip_words` and `strip_scale_words` are at least one full strip's word counts.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct TileOrderNvfp4Layout {
    #[cube(comptime)]
    pub tile_k: usize,
    #[cube(comptime)]
    pub tile_rows: usize,
    pub strip_words: u32,
    pub strip_scale_words: u32,
}

#[cube]
impl TileOrderNvfp4Layout {
    /// Linear `u32` indices `(word_idx, scale_idx)` for row `r`, 64-element group starting at
    /// `k_start`, and `lane_in_group` in `0..8`.
    ///
    /// # Assumptions
    ///
    /// - `k_start` is a multiple of 64, `lane_in_group < 8`, and the resulting indices fit in
    ///   `u32`.
    ///
    /// # Guarantees
    ///
    /// - Returns the tile-order linear word and scale-word indices for `(r, k_start, lane_in_group)`.
    pub fn indices(&self, r: u32, k_start: u32, lane_in_group: u32) -> (u32, u32) {
        let tile_k_u32 = comptime!(self.tile_k as u32);
        let tile_rows_u32 = comptime!(self.tile_rows as u32);
        let words_per_tile_row = comptime!((self.tile_k / 8) as u32);
        let tile_words = comptime!((self.tile_rows * (self.tile_k / 8)) as u32);
        let scale_words_per_tile_row = comptime!((self.tile_k / 64) as u32);
        let tile_scale_words = comptime!((self.tile_rows * (self.tile_k / 64)) as u32);
        let strip = r / tile_rows_u32;
        let r_in = r % tile_rows_u32;
        let k_tile = k_start / tile_k_u32;
        let k_group = (k_start % tile_k_u32) / 64u32;
        let word_idx = strip * self.strip_words
            + k_tile * tile_words
            + r_in * words_per_tile_row
            + k_group * 8u32
            + lane_in_group;
        let scale_idx = strip * self.strip_scale_words
            + k_tile * tile_scale_words
            + r_in * scale_words_per_tile_row
            + k_group;
        (word_idx, scale_idx)
    }
}

/// How packed NVFP4 words and block-scale words are laid out in global memory.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub enum Nvfp4OutputLayout {
    /// Row-major packed `u32` words and `u32` block-scale words (each holding 4 `ue4m3` bytes).
    /// Handles any row count, including ragged decode and prefill shapes.
    Rows(RowsNvfp4Layout),
    /// Row-by-row tile order `(tile_k, tile_rows)` with optional strip stagger.
    TileOrder(TileOrderNvfp4Layout),
}

#[cube]
impl Nvfp4OutputLayout {
    /// Linear `u32` indices `(word_idx, scale_idx)` into `out_words` and `out_scales` for row `r`,
    /// 64-element group starting at column `k_start` (a multiple of 64), and `lane_in_group` in
    /// `0..8`.
    ///
    /// # Assumptions
    ///
    /// - `k_start` is a multiple of 64, `lane_in_group < 8`, the active variant's layout
    ///   assumptions hold, and the resulting indices fit in `u32`.
    ///
    /// # Guarantees
    ///
    /// - Delegates to the active layout variant and returns its `(word_idx, scale_idx)`.
    pub fn indices(&self, r: u32, k_start: u32, lane_in_group: u32) -> (u32, u32) {
        match self {
            Nvfp4OutputLayout::Rows(layout) => layout.indices(r, k_start, lane_in_group),
            Nvfp4OutputLayout::TileOrder(layout) => layout.indices(r, k_start, lane_in_group),
        }
    }
}
