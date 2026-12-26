//! Deterministic 128-bit word-at-a-time hasher ([`DigestHasher`]) shared by blueprint digests
//! and zero-allocation problem cache keys.

use core::hash::{Hash, Hasher};

const MIX_SEED_LO: u64 = 0x517c_c1b7_2722_0a95;
const MIX_SEED_HI: u64 = 0x9e37_79b9_7f4a_7c15;
const MIX_MULT_LO: u64 = 0x9e37_79b9_7f4a_7c15;
const MIX_MULT_HI: u64 = 0xbf58_476d_1ce4_e5b9;
const FINAL_MIX_A: u64 = 0xbf58_476d_1ce4_e5b9;
const FINAL_MIX_B: u64 = 0x94d0_49bb_1331_11eb;

/// Deterministic 128-bit word-at-a-time hasher producing collision-resistant digests with zero
/// heap allocation.
#[derive(Clone, Copy)]
pub struct DigestHasher {
    lo: u64,
    hi: u64,
}

impl DigestHasher {
    /// Creates a fresh hasher initialized to the fixed 128-bit seed.
    #[inline]
    pub const fn new() -> Self {
        Self {
            lo: MIX_SEED_LO,
            hi: MIX_SEED_HI,
        }
    }

    /// Reconstructs a hasher from its raw `(lo, hi)` 64-bit lane state.
    #[inline(always)]
    pub const fn from_state(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    /// Consumes this hasher and returns its raw `(lo, hi)` 64-bit lane state.
    #[inline(always)]
    pub const fn into_state(self) -> (u64, u64) {
        (self.lo, self.hi)
    }

    /// Mixes one `u64` word into both independent 64-bit lanes.
    #[inline(always)]
    pub fn hash_u64(&mut self, word: u64) {
        self.lo = (self.lo.rotate_left(5) ^ word).wrapping_mul(MIX_MULT_LO);
        self.hi = (self.hi.rotate_left(17) ^ word).wrapping_mul(MIX_MULT_HI);
    }

    /// Mixes any [`Hash`] value through [`Hasher`].
    #[inline]
    pub fn hash_value<T: Hash + ?Sized>(&mut self, value: &T) {
        value.hash(self);
    }

    /// Returns the combined 128-bit digest after cross-lane avalanche mixing.
    #[inline]
    pub const fn finish_u128(&self) -> u128 {
        let lo = mix64(self.lo ^ (self.hi >> 17), FINAL_MIX_A, FINAL_MIX_B);
        let hi = mix64(self.hi ^ (self.lo >> 13), FINAL_MIX_B, FINAL_MIX_A);
        (lo as u128) | ((hi as u128) << 64)
    }
}

#[inline(always)]
const fn mix64(value: u64, mult_a: u64, mult_b: u64) -> u64 {
    let step1 = (value ^ (value >> 30)).wrapping_mul(mult_a);
    let step2 = (step1 ^ (step1 >> 27)).wrapping_mul(mult_b);
    step2 ^ (step2 >> 31)
}

impl Default for DigestHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher for DigestHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.lo ^ self.hi
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.hash_u64(u64::from_ne_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.hash_u64(u64::from_ne_bytes(tail));
            self.hash_u64(rem.len() as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.hash_u64(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.hash_u64(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.hash_u64(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.hash_u64(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.hash_u64(i as u64);
        self.hash_u64((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.hash_u64(i as u64);
    }
}
