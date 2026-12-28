use cubecl::{self as cubecl, CubeLaunch, CubeType, cube, prelude::*};

/// Row-major packed NVFP4 layout strides.
///
/// # Assumptions
///
/// - `row_words >= cols / 8` and `row_scale_words >= cols / 64` for every row written.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct RowsNvfp4Layout {
    /// Stride between consecutive rows in `u32` packed-value words.
    pub row_words: u32,
    /// Stride between consecutive rows in `u32` packed block-scale words.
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
    /// Number of columns per stored tile (a positive multiple of 64).
    #[cube(comptime)]
    pub tile_k: usize,
    /// Number of rows per stored tile strip.
    #[cube(comptime)]
    pub tile_rows: usize,
    /// Stride between consecutive row strips in `u32` packed-value words.
    pub strip_words: u32,
    /// Stride between consecutive row strips in `u32` packed block-scale words.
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

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    #[cube(harness)]
    fn eval_rows_indices(
        row_words: u32,
        row_scale_words: u32,
        r: u32,
        k_start: u32,
        lane: u32,
    ) -> (u32, u32) {
        let layout = Nvfp4OutputLayout::new_Rows(RowsNvfp4Layout {
            row_words,
            row_scale_words,
        });
        layout.indices(r, k_start, lane)
    }

    #[cube(harness)]
    fn eval_tile_order_indices(
        #[comptime] tile_k: usize,
        #[comptime] tile_rows: usize,
        strip_words: u32,
        strip_scale_words: u32,
        r: u32,
        k_start: u32,
        lane: u32,
    ) -> (u32, u32) {
        let layout = Nvfp4OutputLayout::new_TileOrder(TileOrderNvfp4Layout {
            tile_k,
            tile_rows,
            strip_words,
            strip_scale_words,
        });
        layout.indices(r, k_start, lane)
    }

    #[test]
    fn rows_layout_computes_row_major_word_and_scale_indices() {
        let (word_idx, scale_idx) = eval_rows_indices::harness::<TestRuntime>(32, 4, 3, 128, 5);
        assert_eq!(word_idx, 3 * 32 + 128 / 8 + 5);
        assert_eq!(scale_idx, 3 * 4 + 128 / 64);
    }

    #[test]
    fn tile_order_layout_computes_tiled_word_and_scale_indices() {
        let strip_words = 2 * 16 * 16;
        let strip_scale_words = 2 * 16 * 2;
        let (word_idx, scale_idx) = eval_tile_order_indices::harness::<TestRuntime>(
            128,
            16,
            strip_words,
            strip_scale_words,
            19,
            192,
            6,
        );
        // strip = 1, r_in = 3, k_tile = 1, k_group = 1
        let expected_word = strip_words + 16 * 16 + 3 * 16 + 8 + 6;
        let expected_scale = strip_scale_words + 16 * 2 + 3 * 2 + 1;
        assert_eq!(word_idx, expected_word);
        assert_eq!(scale_idx, expected_scale);
    }
}
