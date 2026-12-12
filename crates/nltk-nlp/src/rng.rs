//! Deterministic, pure-Rust `SplitMix64` pseudorandom number generator with no global state.

// DD:F-3 — Eliminate global RNG state by seeding all randomized algorithms explicitly.
// DD:DQ-93 — Implement pure safe Rust SplitMix64 PRNG without adding external RNG crates.
/// Deterministic `SplitMix64` PRNG for reproducible clustering initialization and LM generation.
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

    /// Return a uniformly distributed `f64` in `[0.0, 1.0)`.
    pub(crate) fn next_f64_unit(&mut self) -> f64 {
        // Use the top 53 bits to match IEEE-754 f64 significand precision.
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Return an unbiased integer in `[0, upper)` using rejection sampling.
    ///
    /// Returns `0` if `upper <= 1`.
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
    fn splitmix64_is_deterministic_and_in_bounds() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        for _ in 0..1000 {
            let u = a.next_f64_unit();
            assert!((0.0..1.0).contains(&u));
            let idx = a.gen_range_usize(17);
            assert!(idx < 17);
        }
        assert_eq!(a.gen_range_usize(0), 0);
        assert_eq!(a.gen_range_usize(1), 0);
    }
}
