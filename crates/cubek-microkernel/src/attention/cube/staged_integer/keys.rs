use super::plan::{CubeStagedIntegerAttentionPlan, LINE_WORDS, LINES_PER_SCALE};
use super::rounding::{BlockRounding, CODES_PER_WORD, largest_magnitude_bits, rounded_word};
use crate::attention::cube::cells::{window_cells, zeroed};
use crate::attention::{D, S, VisibleKeys};
use cubecl::tile::procedural::Procedural;
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Region, StageStorage, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One stage of keys rounded to 8 bits in shared memory, each block of a key under a scale of its own.
#[derive(CubeType)]
pub struct RoundedKeys {
    /// The codes, a key a row of words.
    pub codes: Tile,
    /// What the codes of each block of each key are multiplied by to be read back.
    pub scales: Tile,
    #[cube(comptime)]
    plan: CubeStagedIntegerAttentionPlan,
}

#[cube]
impl RoundedKeys {
    pub fn unfilled(#[comptime] plan: CubeStagedIntegerAttentionPlan) -> RoundedKeys {
        RoundedKeys {
            codes: Tile::smem::<u32>(
                comptime!(plan.code_space()),
                LINE_WORDS,
                StageStorage::STRIDED,
                0usize,
            ),
            scales: Tile::shared::<f32>(comptime!(plan.key_scale_space()), StageStorage::STRIDED),
            plan,
        }
    }

    /// Every key of `stage`, a stage's region, rounded out of `window`, its window of the keys, and
    /// written over the last ones; one past the attended keys as a row of zeros.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it together, and a cube barrier comes between it and every
    ///   read of these keys.
    pub fn round_from(&mut self, window: &Tile, stage: &Region, visible: &VisibleKeys) {
        let plan = comptime!(self.plan);
        let values = comptime!(LINE_WORDS * CODES_PER_WORD);
        let lines = comptime!(plan.key_lines());
        let levels = comptime!(plan.rounding_levels());
        let window = window.with_levels(0usize, levels.clone());
        let block_units = comptime!(UnitShare::Group {
            unit_bits: plan.rounding_bits()
        });
        let keys = Procedural::zero::<f32>(comptime!(
            plan.plane_space(plan.head_dim_count).subspace(&[S, D])
        ))
        .tile::<f32>()
        .with_levels(0usize, levels)
        .walk();

        for plane in keys {
            for turn in &plane {
                for unit in &turn {
                    let key = unit.origin(S);
                    let mut line = zeroed::<f32>(values);
                    if ((stage.origin(S) + key) as u32) < visible.attended() {
                        read_key_line(&mut line, &window.at(&unit), plan);
                    }
                    let own = largest_magnitude_bits(0u32, &line, values);
                    let rounding = BlockRounding::of(block_units.reduce::<u32>(own, Monoid::Max));

                    let mut words = Vector::<u32, Const<LINE_WORDS>>::empty();
                    #[unroll]
                    for word in 0..LINE_WORDS {
                        words.insert(word, rounded_word(&line, word, &rounding));
                    }
                    let part = unit.origin(D) / values;
                    self.codes
                        .flat_mut::<u32, Const<LINE_WORDS>>()
                        .write(key * lines + part, words);
                    if part % LINES_PER_SCALE == 0 {
                        let block = part / LINES_PER_SCALE;
                        self.scales.flat_mut::<f32, Const<1>>().write(
                            key * comptime!(plan.block_count()) + block,
                            Vector::new(rounding.scale),
                        );
                    }
                }
            }
        }
    }
}

/// The line of codes' worth of values `window` holds of one key in `line`, not rounded yet.
///
/// # Assumptions
///
/// - `window` lies inside the keys: nothing tests its reads.
#[cube]
fn read_key_line(
    line: &mut Array<f32>,
    window: &Tile,
    #[comptime] plan: CubeStagedIntegerAttentionPlan,
) {
    let count = comptime!(LINE_WORDS * CODES_PER_WORD);
    let define!(Key) = plan.key;
    if comptime!(plan.decodes_keys) {
        let size!(W) = count;
        let read = window.decoded::<f32, W>().read_unchecked(0usize, 0usize);
        #[unroll]
        for value in 0..count {
            line[value] = read.extract(value);
        }
    } else {
        let read = window_cells::<f32, Key>(window, count);
        #[unroll]
        for value in 0..count {
            line[value] = read[value];
        }
    }
}
