//! Deterministic, pure-Rust `SplitMix64` pseudorandom number generator with no global state.

// DD:F-3 — Eliminate global RNG state by seeding randomized parsers explicitly.
// DD:DQ-122 — Implement pure safe Rust SplitMix64 PRNG without adding external RNG crates.
/// Deterministic `SplitMix64` PRNG used by randomized chart parsers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initialize a generator from an explicit 64-bit `seed`.
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advance the state and return the next uniformly distributed `u64`.
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Return an unbiased integer in `[0, upper)` using rejection sampling.
    ///
    /// Returns `0` when `upper <= 1`.
    pub(crate) fn gen_range_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        let bound = upper as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let value = self.next_u64();
            if value >= threshold {
                return (value % bound) as usize;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_is_deterministic_and_bounded() {
        let mut a = SplitMix64::new(12345);
        let mut b = SplitMix64::new(12345);
        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        for _ in 0..500 {
            let v = a.gen_range_usize(13);
            assert!(v < 13);
        }
        assert_eq!(a.gen_range_usize(0), 0);
        assert_eq!(a.gen_range_usize(1), 0);
    }
}
