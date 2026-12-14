//! N-gram association measures (`BigramAssocMeasures`, `TrigramAssocMeasures`,
//! `QuadgramAssocMeasures`), contingency tables, and pure-Rust Fisher's exact test.

use nltk_resf_infra::{NltkError, Result};

/// Numerical stabilization constant (`1e-20`) matching upstream `nltk.metrics.association._SMALL`.
// DD:DQ-66 — Match upstream SMALL = 1e-20 stabilization constant.
pub const SMALL: f64 = 1e-20;

/// Default exponent (`3.0`) for `mi_like`.
// DD:DQ-66 — Named default exponent for mi_like association measure.
pub const DEFAULT_MI_LIKE_POWER: f64 = 3.0;

fn validate_finite_non_neg(param: &str, v: f64) -> Result<f64> {
    if !v.is_finite() || v < 0.0 {
        return Err(NltkError::invalid_argument(
            param,
            format!("{param} must be finite and non-negative, got {v}"),
        ));
    }
    Ok(v)
}

fn validate_finite_pos(param: &str, v: f64) -> Result<f64> {
    if !v.is_finite() || v <= 0.0 {
        return Err(NltkError::invalid_argument(
            param,
            format!("{param} must be finite and strictly positive, got {v}"),
        ));
    }
    Ok(v)
}

fn validate_cell(name: &str, v: f64) -> Result<f64> {
    if !v.is_finite() || v < 0.0 {
        return Err(NltkError::invalid_argument(
            name,
            format!("inconsistent marginals produced negative or non-finite cell {name} = {v}"),
        ));
    }
    Ok(v)
}

fn validate_result(name: &str, v: f64) -> Result<f64> {
    if !v.is_finite() {
        return Err(NltkError::invalid_argument(
            name,
            format!("association measure {name} produced a non-finite score"),
        ));
    }
    Ok(v)
}

/// 2x2 bigram contingency table `(n_ii, n_oi, n_io, n_oo)`.
// DD:DQ-66 — Explicit 4-cell bigram contingency table with validation and expected values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BigramContingency {
    /// Count of `(w1, w2)`.
    pub n_ii: f64,
    /// Count of `(~w1, w2)`.
    pub n_oi: f64,
    /// Count of `(w1, ~w2)`.
    pub n_io: f64,
    /// Count of `(~w1, ~w2)`.
    pub n_oo: f64,
}

impl BigramContingency {
    /// Construct directly from 4 cell values after validating non-negativity and positive total.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(n_ii: f64, n_oi: f64, n_io: f64, n_oo: f64) -> Result<Self> {
        validate_cell("n_ii", n_ii)?;
        validate_cell("n_oi", n_oi)?;
        validate_cell("n_io", n_io)?;
        validate_cell("n_oo", n_oo)?;
        validate_finite_pos("n_xx", n_ii + n_oi + n_io + n_oo)?;
        Ok(Self {
            n_ii,
            n_oi,
            n_io,
            n_oo,
        })
    }

    /// Derive the 4 contingency cells from marginal counts `(n_ii, (n_ix, n_xi), n_xx)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_marginals(n_ii: f64, (n_ix, n_xi): (f64, f64), n_xx: f64) -> Result<Self> {
        validate_finite_non_neg("n_ii", n_ii)?;
        validate_finite_non_neg("n_ix", n_ix)?;
        validate_finite_non_neg("n_xi", n_xi)?;
        validate_finite_pos("n_xx", n_xx)?;
        let n_oi = n_xi - n_ii;
        let n_io = n_ix - n_ii;
        let n_oo = n_xx - n_ii - n_oi - n_io;
        Self::new(n_ii, n_oi, n_io, n_oo)
    }

    /// Recover `(n_ii, (n_ix, n_xi), n_xx)` marginals from the 4 cells.
    #[must_use]
    pub fn to_marginals(&self) -> (f64, (f64, f64), f64) {
        let n_ix = self.n_io + self.n_ii;
        let n_xi = self.n_oi + self.n_ii;
        let n_xx = self.n_ii + self.n_oi + self.n_io + self.n_oo;
        (self.n_ii, (n_ix, n_xi), n_xx)
    }

    /// Return the 4 cells as an array `[n_ii, n_oi, n_io, n_oo]`.
    #[must_use]
    pub const fn as_array(&self) -> [f64; 4] {
        [self.n_ii, self.n_oi, self.n_io, self.n_oo]
    }

    /// Compute expected cell values under the independence hypothesis.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn expected_values(&self) -> Result<[f64; 4]> {
        let cont = self.as_array();
        let n_xx = validate_finite_pos("n_xx", cont.iter().sum())?;
        let mut exp = [0.0_f64; 4];
        for i in 0..4 {
            exp[i] = (cont[i] + cont[i ^ 1]) * (cont[i] + cont[i ^ 2]) / n_xx;
        }
        Ok(exp)
    }
}

/// 2x2x2 trigram contingency table `(n_iii, n_oii, n_ioi, n_ooi, n_iio, n_oio, n_ioo, n_ooo)`.
// DD:DQ-66 — Explicit 8-cell trigram contingency table matching upstream indexing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrigramContingency {
    /// Eight cells ordered by 3-bit mask.
    pub cells: [f64; 8],
}

impl TrigramContingency {
    /// Construct from 8 raw cell values after validating non-negativity and positive total.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(cells: [f64; 8]) -> Result<Self> {
        for &c in &cells {
            validate_cell("trigram_cell", c)?;
        }
        validate_finite_pos("n_xxx", cells.iter().sum())?;
        Ok(Self { cells })
    }

    /// Derive the 8 cells from trigram marginal counts.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_marginals(
        n_iii: f64,
        (n_iix, n_ixi, n_xii): (f64, f64, f64),
        (n_ixx, n_xix, n_xxi): (f64, f64, f64),
        n_xxx: f64,
    ) -> Result<Self> {
        validate_finite_non_neg("n_iii", n_iii)?;
        for v in [n_iix, n_ixi, n_xii, n_ixx, n_xix, n_xxi] {
            validate_finite_non_neg("marginal", v)?;
        }
        validate_finite_pos("n_xxx", n_xxx)?;

        let n_oii = n_xii - n_iii;
        let n_ioi = n_ixi - n_iii;
        let n_iio = n_iix - n_iii;
        let n_ooi = n_xxi - n_iii - n_oii - n_ioi;
        let n_oio = n_xix - n_iii - n_oii - n_iio;
        let n_ioo = n_ixx - n_iii - n_ioi - n_iio;
        let n_ooo = n_xxx - n_iii - n_oii - n_ioi - n_iio - n_ooi - n_oio - n_ioo;

        Self::new([n_iii, n_oii, n_ioi, n_ooi, n_iio, n_oio, n_ioo, n_ooo])
    }

    /// Recover trigram marginal tuples from the 8 contingency cells.
    #[allow(clippy::type_complexity)]
    #[must_use]
    pub fn to_marginals(&self) -> (f64, (f64, f64, f64), (f64, f64, f64), f64) {
        let [n_iii, n_oii, n_ioi, n_ooi, n_iio, n_oio, n_ioo, n_ooo] = self.cells;
        (
            n_iii,
            (n_iii + n_iio, n_iii + n_ioi, n_iii + n_oii),
            (
                n_iii + n_ioi + n_iio + n_ioo,
                n_iii + n_oii + n_iio + n_oio,
                n_iii + n_oii + n_ioi + n_ooi,
            ),
            n_iii + n_oii + n_ioi + n_ooi + n_iio + n_oio + n_ioo + n_ooo,
        )
    }

    /// Compute expected cell values under the independence hypothesis.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn expected_values(&self) -> Result<[f64; 8]> {
        let n_all = validate_finite_pos("n_xxx", self.cells.iter().sum())?;
        let denom = n_all * n_all;
        let mut exp = [0.0_f64; 8];
        for (i, slot) in exp.iter_mut().enumerate() {
            let mut prod = 1.0_f64;
            for bit in [1usize, 2, 4] {
                let mut sum = 0.0_f64;
                for (x, &cell) in self.cells.iter().enumerate() {
                    if (x & bit) == (i & bit) {
                        sum += cell;
                    }
                }
                prod *= sum;
            }
            *slot = prod / denom;
        }
        Ok(exp)
    }
}

/// 2x2x2x2 quadgram contingency table (16 cells).
// DD:DQ-66 — Explicit 16-cell quadgram contingency table matching upstream indexing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadgramContingency {
    /// Sixteen cells ordered by 4-bit mask.
    pub cells: [f64; 16],
}

impl QuadgramContingency {
    /// Construct from 16 raw cell values after validating non-negativity and positive total.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(cells: [f64; 16]) -> Result<Self> {
        for &c in &cells {
            validate_cell("quadgram_cell", c)?;
        }
        validate_finite_pos("n_xxxx", cells.iter().sum())?;
        Ok(Self { cells })
    }

    /// Derive the 16 cells from quadgram marginal counts.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_marginals(
        n_iiii: f64,
        (n_iiix, n_iixi, n_ixii, n_xiii): (f64, f64, f64, f64),
        (n_iixx, n_ixix, n_ixxi, n_xixi, n_xxii, n_xiix): (f64, f64, f64, f64, f64, f64),
        (n_ixxx, n_xixx, n_xxix, n_xxxi): (f64, f64, f64, f64),
        n_xxxx: f64,
    ) -> Result<Self> {
        validate_finite_non_neg("n_iiii", n_iiii)?;
        for v in [
            n_iiix, n_iixi, n_ixii, n_xiii, n_iixx, n_ixix, n_ixxi, n_xixi, n_xxii, n_xiix, n_ixxx,
            n_xixx, n_xxix, n_xxxi,
        ] {
            validate_finite_non_neg("marginal", v)?;
        }
        validate_finite_pos("n_xxxx", n_xxxx)?;

        let n_oiii = n_xiii - n_iiii;
        let n_ioii = n_ixii - n_iiii;
        let n_iioi = n_iixi - n_iiii;
        let n_ooii = n_xxii - n_iiii - n_oiii - n_ioii;
        let n_oioi = n_xixi - n_iiii - n_oiii - n_iioi;
        let n_iooi = n_ixxi - n_iiii - n_ioii - n_iioi;
        let n_oooi = n_xxxi - n_iiii - n_oiii - n_ioii - n_iioi - n_ooii - n_iooi - n_oioi;
        let n_iiio = n_iiix - n_iiii;
        let n_oiio = n_xiix - n_iiii - n_oiii - n_iiio;
        let n_ioio = n_ixix - n_iiii - n_ioii - n_iiio;
        let n_ooio = n_xxix - n_iiii - n_oiii - n_ioii - n_iiio - n_ooii - n_ioio - n_oiio;
        let n_iioo = n_iixx - n_iiii - n_iioi - n_iiio;
        let n_oioo = n_xixx - n_iiii - n_oiii - n_iioi - n_iiio - n_oioi - n_oiio - n_iioo;
        let n_iooo = n_ixxx - n_iiii - n_ioii - n_iioi - n_iiio - n_iooi - n_iioo - n_ioio;
        let n_oooo = n_xxxx
            - n_iiii
            - n_oiii
            - n_ioii
            - n_iioi
            - n_ooii
            - n_oioi
            - n_iooi
            - n_oooi
            - n_iiio
            - n_oiio
            - n_ioio
            - n_ooio
            - n_iioo
            - n_oioo
            - n_iooo;

        Self::new([
            n_iiii, n_oiii, n_ioii, n_ooii, n_iioi, n_oioi, n_iooi, n_oooi, n_iiio, n_oiio, n_ioio,
            n_ooio, n_iioo, n_oioo, n_iooo, n_oooo,
        ])
    }

    /// Recover quadgram marginal tuples from the 16 contingency cells.
    #[allow(clippy::type_complexity)]
    #[must_use]
    pub fn to_marginals(
        &self,
    ) -> (
        f64,
        (f64, f64, f64, f64),
        (f64, f64, f64, f64, f64, f64),
        (f64, f64, f64, f64),
        f64,
    ) {
        let [
            n_iiii,
            n_oiii,
            n_ioii,
            n_ooii,
            n_iioi,
            n_oioi,
            n_iooi,
            n_oooi,
            n_iiio,
            n_oiio,
            n_ioio,
            n_ooio,
            n_iioo,
            n_oioo,
            n_iooo,
            _,
        ] = self.cells;

        let n_iiix = n_iiii + n_iiio;
        let n_iixi = n_iiii + n_iioi;
        let n_ixii = n_iiii + n_ioii;
        let n_xiii = n_iiii + n_oiii;

        let n_iixx = n_iiii + n_iioi + n_iiio + n_iioo;
        let n_ixix = n_iiii + n_ioii + n_iiio + n_ioio;
        let n_ixxi = n_iiii + n_ioii + n_iioi + n_iooi;
        let n_xixi = n_iiii + n_oiii + n_iioi + n_oioi;
        let n_xxii = n_iiii + n_oiii + n_ioii + n_ooii;
        let n_xiix = n_iiii + n_oiii + n_iiio + n_oiio;

        let n_ixxx = n_iiii + n_ioii + n_iioi + n_iiio + n_iooi + n_iioo + n_ioio + n_iooo;
        let n_xixx = n_iiii + n_oiii + n_iioi + n_iiio + n_oioi + n_oiio + n_iioo + n_oioo;
        let n_xxix = n_iiii + n_oiii + n_ioii + n_iiio + n_ooii + n_ioio + n_oiio + n_ooio;
        let n_xxxi = n_iiii + n_oiii + n_ioii + n_iioi + n_ooii + n_iooi + n_oioi + n_oooi;

        let n_all: f64 = self.cells.iter().sum();

        (
            n_iiii,
            (n_iiix, n_iixi, n_ixii, n_xiii),
            (n_iixx, n_ixix, n_ixxi, n_xixi, n_xxii, n_xiix),
            (n_ixxx, n_xixx, n_xxix, n_xxxi),
            n_all,
        )
    }

    /// Compute expected cell values under the independence hypothesis.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn expected_values(&self) -> Result<[f64; 16]> {
        let n_all = validate_finite_pos("n_xxxx", self.cells.iter().sum())?;
        let denom = n_all.powi(3);
        let mut exp = [0.0_f64; 16];
        for (i, slot) in exp.iter_mut().enumerate() {
            let mut prod = 1.0_f64;
            for bit in [1usize, 2, 4, 8] {
                let mut sum = 0.0_f64;
                for (x, &cell) in self.cells.iter().enumerate() {
                    if (x & bit) == (i & bit) {
                        sum += cell;
                    }
                }
                prod *= sum;
            }
            *slot = prod / denom;
        }
        Ok(exp)
    }
}

/// Lanczos approximation of $\ln \Gamma(z)$ for positive real `z` (accuracy ~15 digits).
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn ln_factorial(n: u64) -> f64 {
    if n <= 1 {
        0.0
    } else {
        ln_gamma(n as f64 + 1.0)
    }
}

fn ln_choose(n: u64, k: u64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k)
}

/// Pure-Rust left-tail Fisher exact p-value $P(X \le a)$ matching
/// `scipy.stats.fisher_exact([[a, b], [c, d]], alternative="less")`.
fn fisher_exact_less(a: u64, b: u64, c: u64, d: u64) -> f64 {
    let r1 = a.saturating_add(b);
    let r2 = c.saturating_add(d);
    let c1 = a.saturating_add(c);
    let n = r1.saturating_add(r2);
    if n == 0 {
        return 1.0;
    }

    let k_min = c1.saturating_sub(r2);
    let k_max = r1.min(c1);
    if a >= k_max {
        return 1.0;
    }
    if a < k_min {
        return 0.0;
    }

    let ln_denom = ln_choose(n, c1);
    let pmf = |k: u64| -> f64 {
        let lp = ln_choose(r1, k) + ln_choose(r2, c1 - k) - ln_denom;
        lp.exp()
    };

    let left_count = a - k_min + 1;
    let right_count = k_max - a;
    let p = if left_count <= right_count {
        let mut sum = 0.0_f64;
        for k in k_min..=a {
            sum += pmf(k);
        }
        sum
    } else {
        let mut right_sum = 0.0_f64;
        for k in (a + 1)..=k_max {
            right_sum += pmf(k);
        }
        1.0 - right_sum
    };
    p.clamp(0.0, 1.0)
}

fn common_raw_freq(n_gram: f64, n_all: f64) -> Result<f64> {
    validate_finite_pos("n_gram", n_gram)?;
    validate_finite_pos("n_all", n_all)?;
    validate_result("raw_freq", n_gram / n_all)
}

fn common_student_t(n: i32, n_gram: f64, unigrams: &[f64], n_all: f64) -> Result<f64> {
    validate_finite_pos("n_gram", n_gram)?;
    validate_finite_pos("n_all", n_all)?;
    let mut prod = 1.0_f64;
    for &u in unigrams {
        prod *= validate_finite_pos("unigram", u)?;
    }
    let val = (n_gram - prod / n_all.powi(n - 1)) / (n_gram + SMALL).sqrt();
    validate_result("student_t", val)
}

fn common_mi_like(n_gram: f64, unigrams: &[f64], power: f64) -> Result<f64> {
    validate_finite_pos("n_gram", n_gram)?;
    if !power.is_finite() {
        return Err(NltkError::invalid_argument(
            "power",
            "mi_like power must be finite",
        ));
    }
    let mut prod = 1.0_f64;
    for &u in unigrams {
        prod *= validate_finite_pos("unigram", u)?;
    }
    validate_result("mi_like", n_gram.powf(power) / prod)
}

fn common_pmi(n: i32, n_gram: f64, unigrams: &[f64], n_all: f64) -> Result<f64> {
    validate_finite_pos("n_gram", n_gram)?;
    validate_finite_pos("n_all", n_all)?;
    let mut prod = 1.0_f64;
    for &u in unigrams {
        prod *= validate_finite_pos("unigram", u)?;
    }
    let val = (n_gram * n_all.powi(n - 1)).log2() - prod.log2();
    validate_result("pmi", val)
}

fn common_likelihood_ratio(cont: &[f64], exps: &[f64]) -> Result<f64> {
    let mut sum = 0.0_f64;
    for (&obs, &exp) in cont.iter().zip(exps.iter()) {
        sum += obs * (obs / (exp + SMALL) + SMALL).ln();
    }
    validate_result("likelihood_ratio", 2.0 * sum)
}

fn common_chi_sq(cont: &[f64], exps: &[f64]) -> Result<f64> {
    let mut sum = 0.0_f64;
    for (&obs, &exp) in cont.iter().zip(exps.iter()) {
        let diff = obs - exp;
        sum += (diff * diff) / (exp + SMALL);
    }
    validate_result("chi_sq", sum)
}

fn common_poisson_stirling(n: i32, n_gram: f64, unigrams: &[f64], n_all: f64) -> Result<f64> {
    validate_finite_pos("n_gram", n_gram)?;
    validate_finite_pos("n_all", n_all)?;
    let mut prod = 1.0_f64;
    for &u in unigrams {
        prod *= validate_finite_pos("unigram", u)?;
    }
    let exp = prod / n_all.powi(n - 1);
    validate_finite_pos("expected", exp)?;
    validate_result("poisson_stirling", n_gram * ((n_gram / exp).log2() - 1.0))
}

fn common_jaccard(cont: &[f64]) -> Result<f64> {
    validate_finite_pos("n_gram", cont[0])?;
    let denom: f64 = cont[..cont.len() - 1].iter().sum();
    validate_finite_pos("jaccard_denom", denom)?;
    validate_result("jaccard", cont[0] / denom)
}

/// Built-in bigram association measures.
// DD:DQ-16 — Mark extensible public enums #[non_exhaustive] for forward compatibility.
// DD:DQ-66 — Provide enum selector alongside associated methods and closures.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum BigramMeasure {
    /// Raw relative frequency `n_ii / n_xx`.
    RawFreq,
    /// Pointwise mutual information.
    Pmi,
    /// Dunning's log-likelihood ratio.
    LikelihoodRatio,
    /// Pearson's chi-square (`n_xx * phi_sq`).
    ChiSq,
    /// Student's t score.
    StudentT,
    /// Jaccard index.
    Jaccard,
    /// Mutual-information-like variant with exponent `power` (default `3.0`).
    MiLike {
        /// Numerator exponent (default `3.0`).
        power: f64,
    },
    /// Poisson-Stirling measure.
    PoissonStirling,
    /// Squared Pearson correlation coefficient ($\phi^2$).
    PhiSq,
    /// Dice coefficient `2 * n_ii / (n_ix + n_xi)`.
    Dice,
    /// Pure-Rust left-tail Fisher exact probability $P(X \le n_{ii})$.
    Fisher,
}

/// Built-in trigram association measures.
// DD:DQ-16 — Mark extensible public enums #[non_exhaustive].
// DD:DQ-66 — Provide TrigramMeasure enum selector.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum TrigramMeasure {
    /// Raw relative frequency `n_iii / n_xxx`.
    RawFreq,
    /// Pointwise mutual information.
    Pmi,
    /// Log-likelihood ratio.
    LikelihoodRatio,
    /// Pearson's chi-square across 8 cells.
    ChiSq,
    /// Student's t score.
    StudentT,
    /// Jaccard index.
    Jaccard,
    /// Mutual-information-like variant with exponent `power`.
    MiLike {
        /// Numerator exponent (default `3.0`).
        power: f64,
    },
    /// Poisson-Stirling measure.
    PoissonStirling,
}

/// Built-in quadgram association measures.
// DD:DQ-16 — Mark extensible public enums #[non_exhaustive].
// DD:DQ-66 — Provide QuadgramMeasure enum selector.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum QuadgramMeasure {
    /// Raw relative frequency `n_iiii / n_xxxx`.
    RawFreq,
    /// Pointwise mutual information.
    Pmi,
    /// Log-likelihood ratio.
    LikelihoodRatio,
    /// Pearson's chi-square across 16 cells.
    ChiSq,
    /// Student's t score.
    StudentT,
    /// Jaccard index.
    Jaccard,
    /// Mutual-information-like variant with exponent `power`.
    MiLike {
        /// Numerator exponent (default `3.0`).
        power: f64,
    },
    /// Poisson-Stirling measure.
    PoissonStirling,
}

/// Bigram association measures mirroring `nltk.metrics.association.BigramAssocMeasures`.
// DD:DQ-66 — Pure-Rust BigramAssocMeasures including Lanczos ln_gamma Fisher exact test.
#[derive(Debug, Clone, Copy, Default)]
pub struct BigramAssocMeasures;

impl BigramAssocMeasures {
    /// Compute the 4-cell bigram contingency table from marginals.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn contingency(n_ii: f64, marginals: (f64, f64), n_xx: f64) -> Result<BigramContingency> {
        BigramContingency::from_marginals(n_ii, marginals, n_xx)
    }

    /// Raw frequency `n_ii / n_xx`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn raw_freq(n_ii: f64, marginals: (f64, f64), n_xx: f64) -> Result<f64> {
        let _ = BigramContingency::from_marginals(n_ii, marginals, n_xx)?;
        common_raw_freq(n_ii, n_xx)
    }

    /// Student's t score.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn student_t(n_ii: f64, (n_ix, n_xi): (f64, f64), n_xx: f64) -> Result<f64> {
        let _ = BigramContingency::from_marginals(n_ii, (n_ix, n_xi), n_xx)?;
        common_student_t(2, n_ii, &[n_ix, n_xi], n_xx)
    }

    /// Mutual-information-like measure with configurable exponent `power` (default `3.0`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn mi_like(n_ii: f64, (n_ix, n_xi): (f64, f64), n_xx: f64, power: f64) -> Result<f64> {
        let _ = BigramContingency::from_marginals(n_ii, (n_ix, n_xi), n_xx)?;
        common_mi_like(n_ii, &[n_ix, n_xi], power)
    }

    /// Pointwise mutual information (base 2).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn pmi(n_ii: f64, (n_ix, n_xi): (f64, f64), n_xx: f64) -> Result<f64> {
        let _ = BigramContingency::from_marginals(n_ii, (n_ix, n_xi), n_xx)?;
        common_pmi(2, n_ii, &[n_ix, n_xi], n_xx)
    }

    /// Log-likelihood ratio (Manning & Schutze 5.3.4).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn likelihood_ratio(n_ii: f64, marginals: (f64, f64), n_xx: f64) -> Result<f64> {
        validate_finite_pos("n_ii", n_ii)?;
        let cont = BigramContingency::from_marginals(n_ii, marginals, n_xx)?;
        let exps = cont.expected_values()?;
        common_likelihood_ratio(&cont.as_array(), &exps)
    }

    /// Poisson-Stirling measure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn poisson_stirling(n_ii: f64, (n_ix, n_xi): (f64, f64), n_xx: f64) -> Result<f64> {
        let _ = BigramContingency::from_marginals(n_ii, (n_ix, n_xi), n_xx)?;
        common_poisson_stirling(2, n_ii, &[n_ix, n_xi], n_xx)
    }

    /// Jaccard index.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn jaccard(n_ii: f64, marginals: (f64, f64), n_xx: f64) -> Result<f64> {
        let cont = BigramContingency::from_marginals(n_ii, marginals, n_xx)?;
        common_jaccard(&cont.as_array())
    }

    /// Squared Pearson correlation coefficient ($\phi^2$).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn phi_sq(n_ii: f64, marginals: (f64, f64), n_xx: f64) -> Result<f64> {
        validate_finite_pos("n_ii", n_ii)?;
        let c = BigramContingency::from_marginals(n_ii, marginals, n_xx)?;
        let denom = (c.n_ii + c.n_oi) * (c.n_ii + c.n_io) * (c.n_oi + c.n_oo) * (c.n_io + c.n_oo);
        validate_finite_pos("phi_sq_denom", denom)?;
        let num = c.n_ii * c.n_oo - c.n_oi * c.n_io;
        validate_result("phi_sq", (num * num) / denom)
    }

    /// Bigram Pearson chi-square (`n_xx * phi_sq`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn chi_sq(n_ii: f64, marginals: (f64, f64), n_xx: f64) -> Result<f64> {
        let phi = Self::phi_sq(n_ii, marginals, n_xx)?;
        validate_result("chi_sq", n_xx * phi)
    }

    /// Dice coefficient `2 * n_ii / (n_ix + n_xi)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn dice(n_ii: f64, (n_ix, n_xi): (f64, f64), n_xx: f64) -> Result<f64> {
        validate_finite_pos("n_ii", n_ii)?;
        let _ = BigramContingency::from_marginals(n_ii, (n_ix, n_xi), n_xx)?;
        let denom = validate_finite_pos("n_ix + n_xi", n_ix + n_xi)?;
        validate_result("dice", 2.0 * n_ii / denom)
    }

    /// Pure-Rust Fisher's exact test left-tail probability $P(X \le n_{ii})$ without `scipy`.
    ///
    /// Positive fractional cells (from `window_size > 2` scaling) are truncated to integers
    /// identically to `scipy.stats.fisher_exact`, and the result is clamped to `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    // DD:DQ-60 — Pure-Rust statistical implementation without scipy dependency.
    // DD:DQ-66 — Pure-Rust Lanczos ln_gamma Fisher exact test matching alternative="less".
    pub fn fisher(n_ii: f64, marginals: (f64, f64), n_xx: f64) -> Result<f64> {
        validate_finite_pos("n_ii", n_ii)?;
        let c = BigramContingency::from_marginals(n_ii, marginals, n_xx)?;
        let a = c.n_ii.trunc() as u64;
        let b = c.n_oi.trunc() as u64;
        let d_io = c.n_io.trunc() as u64;
        let d_oo = c.n_oo.trunc() as u64;
        Ok(fisher_exact_less(a, b, d_io, d_oo))
    }

    /// Dispatch a [`BigramMeasure`] enum variant on marginal counts.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn score(
        measure: BigramMeasure,
        n_ii: f64,
        marginals: (f64, f64),
        n_xx: f64,
    ) -> Result<f64> {
        match measure {
            BigramMeasure::RawFreq => Self::raw_freq(n_ii, marginals, n_xx),
            BigramMeasure::Pmi => Self::pmi(n_ii, marginals, n_xx),
            BigramMeasure::LikelihoodRatio => Self::likelihood_ratio(n_ii, marginals, n_xx),
            BigramMeasure::ChiSq => Self::chi_sq(n_ii, marginals, n_xx),
            BigramMeasure::StudentT => Self::student_t(n_ii, marginals, n_xx),
            BigramMeasure::Jaccard => Self::jaccard(n_ii, marginals, n_xx),
            BigramMeasure::MiLike { power } => Self::mi_like(n_ii, marginals, n_xx, power),
            BigramMeasure::PoissonStirling => Self::poisson_stirling(n_ii, marginals, n_xx),
            BigramMeasure::PhiSq => Self::phi_sq(n_ii, marginals, n_xx),
            BigramMeasure::Dice => Self::dice(n_ii, marginals, n_xx),
            BigramMeasure::Fisher => Self::fisher(n_ii, marginals, n_xx),
        }
    }

    /// Evaluate a [`BigramMeasure`] directly on a [`BigramContingency`] (equivalent to `ContingencyMeasures`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn score_contingency(measure: BigramMeasure, cont: BigramContingency) -> Result<f64> {
        let (n_ii, marginals, n_xx) = cont.to_marginals();
        Self::score(measure, n_ii, marginals, n_xx)
    }
}

/// Trigram association measures mirroring `nltk.metrics.association.TrigramAssocMeasures`.
// DD:DQ-66 — Pure-Rust TrigramAssocMeasures across all 8 common N-gram measures.
#[derive(Debug, Clone, Copy, Default)]
pub struct TrigramAssocMeasures;

impl TrigramAssocMeasures {
    /// Compute the 8-cell trigram contingency table from marginals.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn contingency(
        n_iii: f64,
        pair_counts: (f64, f64, f64),
        unigram_counts: (f64, f64, f64),
        n_xxx: f64,
    ) -> Result<TrigramContingency> {
        TrigramContingency::from_marginals(n_iii, pair_counts, unigram_counts, n_xxx)
    }

    /// Raw frequency `n_iii / n_xxx`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn raw_freq(
        n_iii: f64,
        pair_counts: (f64, f64, f64),
        unigram_counts: (f64, f64, f64),
        n_xxx: f64,
    ) -> Result<f64> {
        let _ = TrigramContingency::from_marginals(n_iii, pair_counts, unigram_counts, n_xxx)?;
        common_raw_freq(n_iii, n_xxx)
    }

    /// Student's t score.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn student_t(
        n_iii: f64,
        pair_counts: (f64, f64, f64),
        unigram_counts: (f64, f64, f64),
        n_xxx: f64,
    ) -> Result<f64> {
        let _ = TrigramContingency::from_marginals(n_iii, pair_counts, unigram_counts, n_xxx)?;
        common_student_t(
            3,
            n_iii,
            &[unigram_counts.0, unigram_counts.1, unigram_counts.2],
            n_xxx,
        )
    }

    /// Pearson's chi-square across the 8 contingency cells.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn chi_sq(
        n_iii: f64,
        pair_counts: (f64, f64, f64),
        unigram_counts: (f64, f64, f64),
        n_xxx: f64,
    ) -> Result<f64> {
        validate_finite_pos("n_iii", n_iii)?;
        let cont = TrigramContingency::from_marginals(n_iii, pair_counts, unigram_counts, n_xxx)?;
        let exps = cont.expected_values()?;
        common_chi_sq(&cont.cells, &exps)
    }

    /// Mutual-information-like measure with configurable exponent `power`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn mi_like(
        n_iii: f64,
        pair_counts: (f64, f64, f64),
        unigram_counts: (f64, f64, f64),
        n_xxx: f64,
        power: f64,
    ) -> Result<f64> {
        let _ = TrigramContingency::from_marginals(n_iii, pair_counts, unigram_counts, n_xxx)?;
        common_mi_like(
            n_iii,
            &[unigram_counts.0, unigram_counts.1, unigram_counts.2],
            power,
        )
    }

    /// Pointwise mutual information (base 2).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn pmi(
        n_iii: f64,
        pair_counts: (f64, f64, f64),
        unigram_counts: (f64, f64, f64),
        n_xxx: f64,
    ) -> Result<f64> {
        let _ = TrigramContingency::from_marginals(n_iii, pair_counts, unigram_counts, n_xxx)?;
        common_pmi(
            3,
            n_iii,
            &[unigram_counts.0, unigram_counts.1, unigram_counts.2],
            n_xxx,
        )
    }

    /// Log-likelihood ratio across the 8 contingency cells.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn likelihood_ratio(
        n_iii: f64,
        pair_counts: (f64, f64, f64),
        unigram_counts: (f64, f64, f64),
        n_xxx: f64,
    ) -> Result<f64> {
        validate_finite_pos("n_iii", n_iii)?;
        let cont = TrigramContingency::from_marginals(n_iii, pair_counts, unigram_counts, n_xxx)?;
        let exps = cont.expected_values()?;
        common_likelihood_ratio(&cont.cells, &exps)
    }

    /// Poisson-Stirling measure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn poisson_stirling(
        n_iii: f64,
        pair_counts: (f64, f64, f64),
        unigram_counts: (f64, f64, f64),
        n_xxx: f64,
    ) -> Result<f64> {
        let _ = TrigramContingency::from_marginals(n_iii, pair_counts, unigram_counts, n_xxx)?;
        common_poisson_stirling(
            3,
            n_iii,
            &[unigram_counts.0, unigram_counts.1, unigram_counts.2],
            n_xxx,
        )
    }

    /// Jaccard index.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn jaccard(
        n_iii: f64,
        pair_counts: (f64, f64, f64),
        unigram_counts: (f64, f64, f64),
        n_xxx: f64,
    ) -> Result<f64> {
        let cont = TrigramContingency::from_marginals(n_iii, pair_counts, unigram_counts, n_xxx)?;
        common_jaccard(&cont.cells)
    }

    /// Dispatch a [`TrigramMeasure`] enum variant on marginal counts.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn score(
        measure: TrigramMeasure,
        n_iii: f64,
        pair_counts: (f64, f64, f64),
        unigram_counts: (f64, f64, f64),
        n_xxx: f64,
    ) -> Result<f64> {
        match measure {
            TrigramMeasure::RawFreq => Self::raw_freq(n_iii, pair_counts, unigram_counts, n_xxx),
            TrigramMeasure::Pmi => Self::pmi(n_iii, pair_counts, unigram_counts, n_xxx),
            TrigramMeasure::LikelihoodRatio => {
                Self::likelihood_ratio(n_iii, pair_counts, unigram_counts, n_xxx)
            }
            TrigramMeasure::ChiSq => Self::chi_sq(n_iii, pair_counts, unigram_counts, n_xxx),
            TrigramMeasure::StudentT => Self::student_t(n_iii, pair_counts, unigram_counts, n_xxx),
            TrigramMeasure::Jaccard => Self::jaccard(n_iii, pair_counts, unigram_counts, n_xxx),
            TrigramMeasure::MiLike { power } => {
                Self::mi_like(n_iii, pair_counts, unigram_counts, n_xxx, power)
            }
            TrigramMeasure::PoissonStirling => {
                Self::poisson_stirling(n_iii, pair_counts, unigram_counts, n_xxx)
            }
        }
    }

    /// Evaluate a [`TrigramMeasure`] directly on a [`TrigramContingency`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn score_contingency(measure: TrigramMeasure, cont: TrigramContingency) -> Result<f64> {
        let (n_iii, pairs, unis, n_xxx) = cont.to_marginals();
        Self::score(measure, n_iii, pairs, unis, n_xxx)
    }
}

/// Quadgram association measures mirroring `nltk.metrics.association.QuadgramAssocMeasures`.
// DD:DQ-66 — Pure-Rust QuadgramAssocMeasures across all 8 common N-gram measures.
#[derive(Debug, Clone, Copy, Default)]
pub struct QuadgramAssocMeasures;

impl QuadgramAssocMeasures {
    /// Compute the 16-cell quadgram contingency table from marginals.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn contingency(
        n_iiii: f64,
        triplets: (f64, f64, f64, f64),
        pairs: (f64, f64, f64, f64, f64, f64),
        unigrams: (f64, f64, f64, f64),
        n_xxxx: f64,
    ) -> Result<QuadgramContingency> {
        QuadgramContingency::from_marginals(n_iiii, triplets, pairs, unigrams, n_xxxx)
    }

    /// Raw frequency `n_iiii / n_xxxx`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn raw_freq(
        n_iiii: f64,
        triplets: (f64, f64, f64, f64),
        pairs: (f64, f64, f64, f64, f64, f64),
        unigrams: (f64, f64, f64, f64),
        n_xxxx: f64,
    ) -> Result<f64> {
        let _ = QuadgramContingency::from_marginals(n_iiii, triplets, pairs, unigrams, n_xxxx)?;
        common_raw_freq(n_iiii, n_xxxx)
    }

    /// Student's t score.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn student_t(
        n_iiii: f64,
        triplets: (f64, f64, f64, f64),
        pairs: (f64, f64, f64, f64, f64, f64),
        unigrams: (f64, f64, f64, f64),
        n_xxxx: f64,
    ) -> Result<f64> {
        let _ = QuadgramContingency::from_marginals(n_iiii, triplets, pairs, unigrams, n_xxxx)?;
        common_student_t(
            4,
            n_iiii,
            &[unigrams.0, unigrams.1, unigrams.2, unigrams.3],
            n_xxxx,
        )
    }

    /// Pearson's chi-square across the 16 contingency cells.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn chi_sq(
        n_iiii: f64,
        triplets: (f64, f64, f64, f64),
        pairs: (f64, f64, f64, f64, f64, f64),
        unigrams: (f64, f64, f64, f64),
        n_xxxx: f64,
    ) -> Result<f64> {
        validate_finite_pos("n_iiii", n_iiii)?;
        let cont = QuadgramContingency::from_marginals(n_iiii, triplets, pairs, unigrams, n_xxxx)?;
        let exps = cont.expected_values()?;
        common_chi_sq(&cont.cells, &exps)
    }

    /// Mutual-information-like measure with configurable exponent `power`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn mi_like(
        n_iiii: f64,
        triplets: (f64, f64, f64, f64),
        pairs: (f64, f64, f64, f64, f64, f64),
        unigrams: (f64, f64, f64, f64),
        n_xxxx: f64,
        power: f64,
    ) -> Result<f64> {
        let _ = QuadgramContingency::from_marginals(n_iiii, triplets, pairs, unigrams, n_xxxx)?;
        common_mi_like(
            n_iiii,
            &[unigrams.0, unigrams.1, unigrams.2, unigrams.3],
            power,
        )
    }

    /// Pointwise mutual information (base 2).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn pmi(
        n_iiii: f64,
        triplets: (f64, f64, f64, f64),
        pairs: (f64, f64, f64, f64, f64, f64),
        unigrams: (f64, f64, f64, f64),
        n_xxxx: f64,
    ) -> Result<f64> {
        let _ = QuadgramContingency::from_marginals(n_iiii, triplets, pairs, unigrams, n_xxxx)?;
        common_pmi(
            4,
            n_iiii,
            &[unigrams.0, unigrams.1, unigrams.2, unigrams.3],
            n_xxxx,
        )
    }

    /// Log-likelihood ratio across the 16 contingency cells.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn likelihood_ratio(
        n_iiii: f64,
        triplets: (f64, f64, f64, f64),
        pairs: (f64, f64, f64, f64, f64, f64),
        unigrams: (f64, f64, f64, f64),
        n_xxxx: f64,
    ) -> Result<f64> {
        validate_finite_pos("n_iiii", n_iiii)?;
        let cont = QuadgramContingency::from_marginals(n_iiii, triplets, pairs, unigrams, n_xxxx)?;
        let exps = cont.expected_values()?;
        common_likelihood_ratio(&cont.cells, &exps)
    }

    /// Poisson-Stirling measure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn poisson_stirling(
        n_iiii: f64,
        triplets: (f64, f64, f64, f64),
        pairs: (f64, f64, f64, f64, f64, f64),
        unigrams: (f64, f64, f64, f64),
        n_xxxx: f64,
    ) -> Result<f64> {
        let _ = QuadgramContingency::from_marginals(n_iiii, triplets, pairs, unigrams, n_xxxx)?;
        common_poisson_stirling(
            4,
            n_iiii,
            &[unigrams.0, unigrams.1, unigrams.2, unigrams.3],
            n_xxxx,
        )
    }

    /// Jaccard index.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn jaccard(
        n_iiii: f64,
        triplets: (f64, f64, f64, f64),
        pairs: (f64, f64, f64, f64, f64, f64),
        unigrams: (f64, f64, f64, f64),
        n_xxxx: f64,
    ) -> Result<f64> {
        let cont = QuadgramContingency::from_marginals(n_iiii, triplets, pairs, unigrams, n_xxxx)?;
        common_jaccard(&cont.cells)
    }

    /// Dispatch a [`QuadgramMeasure`] enum variant on marginal counts.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn score(
        measure: QuadgramMeasure,
        n_iiii: f64,
        triplets: (f64, f64, f64, f64),
        pairs: (f64, f64, f64, f64, f64, f64),
        unigrams: (f64, f64, f64, f64),
        n_xxxx: f64,
    ) -> Result<f64> {
        match measure {
            QuadgramMeasure::RawFreq => Self::raw_freq(n_iiii, triplets, pairs, unigrams, n_xxxx),
            QuadgramMeasure::Pmi => Self::pmi(n_iiii, triplets, pairs, unigrams, n_xxxx),
            QuadgramMeasure::LikelihoodRatio => {
                Self::likelihood_ratio(n_iiii, triplets, pairs, unigrams, n_xxxx)
            }
            QuadgramMeasure::ChiSq => Self::chi_sq(n_iiii, triplets, pairs, unigrams, n_xxxx),
            QuadgramMeasure::StudentT => Self::student_t(n_iiii, triplets, pairs, unigrams, n_xxxx),
            QuadgramMeasure::Jaccard => Self::jaccard(n_iiii, triplets, pairs, unigrams, n_xxxx),
            QuadgramMeasure::MiLike { power } => {
                Self::mi_like(n_iiii, triplets, pairs, unigrams, n_xxxx, power)
            }
            QuadgramMeasure::PoissonStirling => {
                Self::poisson_stirling(n_iiii, triplets, pairs, unigrams, n_xxxx)
            }
        }
    }

    /// Evaluate a [`QuadgramMeasure`] directly on a [`QuadgramContingency`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn score_contingency(measure: QuadgramMeasure, cont: QuadgramContingency) -> Result<f64> {
        let (n_iiii, triplets, pairs, unis, n_xxxx) = cont.to_marginals();
        Self::score(measure, n_iiii, triplets, pairs, unis, n_xxxx)
    }
}
