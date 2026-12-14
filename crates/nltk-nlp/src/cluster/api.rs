//! Clustering trait (`ClusterI`) and pure-Rust vector-space normalization and SVD projection.

use std::collections::BTreeMap;

use nltk_resf_core::probability::DictionaryProbDist;
use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

const JACOBI_TOLERANCE: f64 = 1e-12;
const JACOBI_MAX_SWEEPS: usize = 100;

// DD:F-1 — Preserve Python NLTK ClusterI surface API with thread-safe Send + Sync contract.
// DD:DQ-96 — Define ClusterI trait with cluster, classify, likelihood, and classification_probdist.
/// Interface covering unsupervised vector clustering algorithms.
pub trait ClusterI: Send + Sync {
    /// Fit clustering parameters to `vectors`, optionally returning the assigned cluster index
    /// for each input vector when `assign_clusters` is `true`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn cluster(
        &mut self,
        vectors: &[Vec<f64>],
        assign_clusters: bool,
    ) -> Result<Option<Vec<usize>>>;

    /// Assign a single `vector` to its most appropriate cluster index.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn classify(&self, vector: &[f64]) -> Result<usize>;

    /// Return the likelihood of `vector` belonging to cluster `label`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    fn likelihood(&self, vector: &[f64], label: usize) -> Result<f64> {
        if label >= self.num_clusters() {
            return Err(NltkError::invalid_argument(
                "label",
                format!(
                    "cluster label {label} out of range (num_clusters = {})",
                    self.num_clusters()
                ),
            ));
        }
        Ok(if self.classify(vector)? == label {
            1.0
        } else {
            0.0
        })
    }

    /// Return a normalized probability distribution over cluster indices for `vector`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    fn classification_probdist(&self, vector: &[f64]) -> Result<DictionaryProbDist<usize>> {
        let mut likelihoods: BTreeMap<usize, f64> = BTreeMap::new();
        let mut sum = 0.0_f64;
        for cid in self.cluster_names() {
            let l = self.likelihood(vector, cid)?;
            if !l.is_finite() || l < 0.0 {
                return Err(NltkError::domain(
                    "cluster",
                    "cluster likelihood must be finite and non-negative",
                ));
            }
            likelihoods.insert(cid, l);
            sum += l;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(NltkError::domain(
                "cluster",
                "total cluster likelihood must be strictly positive",
            ));
        }
        for value in likelihoods.values_mut() {
            *value /= sum;
        }
        DictionaryProbDist::new(likelihoods, false, false)
    }

    /// Return the number of clusters modeled by this clusterer.
    fn num_clusters(&self) -> usize;

    /// Return deterministic cluster identifiers (`0..self.num_clusters()`).
    fn cluster_names(&self) -> Vec<usize> {
        (0..self.num_clusters()).collect()
    }
}

// DD:DQ-16 — Provide Default + builder configuration for vector-space preprocessing.
// DD:DQ-96 — Configure optional L2 vector normalization, SVD dimensionality reduction, and NlpLimits.
/// Configuration for vector-space preprocessing (unit normalization and pure-Rust SVD reduction).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VectorSpaceConfig {
    /// Normalize each input vector to unit Euclidean norm before clustering and classification.
    pub normalise: bool,
    /// Optional target dimensionality for SVD projection (active when `Some(k)` with `k < dim`).
    pub svd_dimensions: Option<usize>,
    /// Global NLP resource bounds.
    pub limits: NlpLimits,
}

impl VectorSpaceConfig {
    /// Create a default [`VectorSpaceConfig`] (`normalise = false`, `svd_dimensions = None`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable or disable unit-length L2 normalization.
    pub fn with_normalise(mut self, normalise: bool) -> Self {
        self.normalise = normalise;
        self
    }

    /// Configure optional SVD target dimensionality.
    pub fn with_svd_dimensions(mut self, svd_dimensions: Option<usize>) -> Self {
        self.svd_dimensions = svd_dimensions;
        self
    }

    /// Override [`NlpLimits`].
    pub fn with_limits(mut self, limits: NlpLimits) -> Self {
        self.limits = limits;
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        if let Some(k) = self.svd_dimensions
            && (k == 0 || k > self.limits.max_vector_dim)
        {
            return Err(NltkError::invalid_argument(
                "svd_dimensions",
                format!(
                    "svd_dimensions ({k}) must be in 1..={}",
                    self.limits.max_vector_dim
                ),
            ));
        }
        Ok(())
    }
}

/// Pure safe Rust vector-space preprocessor storing an optional fitted SVD projection matrix `T^T`.
#[derive(Debug, Clone)]
pub(crate) struct VectorSpaceModel {
    config: VectorSpaceConfig,
    input_dim: Option<usize>,
    /// Row-major `k x d` projection matrix `T^T = U_k^T` when SVD reduction was fitted.
    projection_tt: Option<(usize, usize, Vec<f64>)>,
}

impl VectorSpaceModel {
    pub(crate) fn new(config: VectorSpaceConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            input_dim: None,
            projection_tt: None,
        })
    }

    /// Validate `vectors`, optionally normalize, and optionally fit pure-Rust Jacobi SVD.
    pub(crate) fn fit_transform(&mut self, vectors: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        self.config.validate()?;
        if vectors.is_empty() {
            return Err(NltkError::invalid_argument(
                "vectors",
                "clustering requires at least one input vector",
            ));
        }
        if vectors.len() > self.config.limits.max_vectors {
            return Err(NltkError::invalid_argument(
                "vectors",
                format!(
                    "vector count ({}) exceeds max_vectors ({})",
                    vectors.len(),
                    self.config.limits.max_vectors
                ),
            ));
        }
        let dim = vectors[0].len();
        if dim == 0 || dim > self.config.limits.max_vector_dim {
            return Err(NltkError::invalid_argument(
                "vectors",
                format!(
                    "vector dimensionality ({dim}) must be in 1..={}",
                    self.config.limits.max_vector_dim
                ),
            ));
        }
        for vec in vectors {
            if vec.len() != dim {
                return Err(NltkError::invalid_argument(
                    "vectors",
                    "all input vectors must share the same dimensionality",
                ));
            }
            validate_finite_slice(vec, "vectors")?;
        }

        let mut working: Vec<Vec<f64>> = if self.config.normalise {
            let mut out = Vec::with_capacity(vectors.len());
            for vec in vectors {
                out.push(normalise_vector(vec)?);
            }
            out
        } else {
            vectors.to_vec()
        };

        self.input_dim = Some(dim);
        self.projection_tt = None;

        if let Some(k) = self.config.svd_dimensions
            && k < dim
        {
            let tt = fit_svd_projection_tt(&working, dim, k)?;
            let mut projected = Vec::with_capacity(working.len());
            for vec in &working {
                projected.push(apply_projection(&tt, k, dim, vec));
            }
            working = projected;
            self.projection_tt = Some((k, dim, tt));
        }

        Ok(working)
    }

    /// Transform a single vector using the fitted normalization and SVD projection.
    pub(crate) fn transform(&self, vector: &[f64]) -> Result<Vec<f64>> {
        validate_finite_slice(vector, "vector")?;
        if let Some(expected_dim) = self.input_dim
            && vector.len() != expected_dim
        {
            return Err(NltkError::invalid_argument(
                "vector",
                format!(
                    "vector dimensionality ({}) does not match expected dimension ({expected_dim})",
                    vector.len()
                ),
            ));
        }
        let working = if self.config.normalise {
            normalise_vector(vector)?
        } else {
            vector.to_vec()
        };
        if let Some((k, d, ref tt)) = self.projection_tt {
            Ok(apply_projection(tt, k, d, &working))
        } else {
            Ok(working)
        }
    }
}

pub(crate) fn validate_finite_slice(slice: &[f64], param: &str) -> Result<()> {
    for &x in slice {
        if !x.is_finite() {
            return Err(NltkError::invalid_argument(
                param,
                "vector entries must be finite floating-point numbers",
            ));
        }
    }
    Ok(())
}

pub(crate) fn normalise_vector(vector: &[f64]) -> Result<Vec<f64>> {
    let norm_sq: f64 = vector.iter().map(|&x| x * x).sum();
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err(NltkError::domain(
            "cluster",
            "cannot normalise a zero-norm vector",
        ));
    }
    Ok(vector.iter().map(|&x| x / norm).collect())
}

fn apply_projection(tt: &[f64], k: usize, d: usize, vector: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; k];
    for (row, slot) in out.iter_mut().enumerate() {
        let base = row * d;
        let mut acc = 0.0_f64;
        for col in 0..d {
            acc += tt[base + col] * vector[col];
        }
        *slot = acc;
    }
    out
}

// DD:F-3 — Deterministic pure safe Rust cyclic Jacobi SVD with max-abs-positive sign normalization.
// DD:DQ-96 — Compute top-k left singular vectors of X^T without external linear algebra crates.
/// Compute `T^T = U_k^T` (row-major `k x d`) from `X` (`n x d`) via symmetric eigendecomposition
/// of `G = X^T X` using deterministic cyclic Jacobi rotations.
fn fit_svd_projection_tt(vectors: &[Vec<f64>], d: usize, k: usize) -> Result<Vec<f64>> {
    // Form symmetric Gram matrix G = X^T X (d x d).
    let mut a = vec![0.0_f64; d * d];
    for vec in vectors {
        for i in 0..d {
            let vi = vec[i];
            let row_i = i * d;
            for j in i..d {
                let prod = vi * vec[j];
                a[row_i + j] += prod;
            }
        }
    }
    for i in 0..d {
        for j in 0..i {
            a[i * d + j] = a[j * d + i];
        }
    }
    for &entry in &a {
        if !entry.is_finite() {
            return Err(NltkError::domain(
                "cluster",
                "Gram matrix overflowed to non-finite value during SVD",
            ));
        }
    }

    // Initialize eigenvectors matrix V = I_d (columns are eigenvectors).
    let mut v = vec![0.0_f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        let mut max_off_diag = 0.0_f64;
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = a[p * d + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off_diag {
                    max_off_diag = abs_apq;
                }
                if abs_apq <= JACOBI_TOLERANCE {
                    continue;
                }
                let app = a[p * d + p];
                let aqq = a[q * d + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * d + p] = app - t * apq;
                a[q * d + q] = aqq + t * apq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;

                for r in 0..d {
                    if r != p && r != q {
                        let arp = a[r * d + p];
                        let arq = a[r * d + q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[r * d + p] = new_rp;
                        a[p * d + r] = new_rp;
                        a[r * d + q] = new_rq;
                        a[q * d + r] = new_rq;
                    }
                }
                for r in 0..d {
                    let vrp = v[r * d + p];
                    let vrq = v[r * d + q];
                    v[r * d + p] = c * vrp - s * vrq;
                    v[r * d + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off_diag <= JACOBI_TOLERANCE {
            break;
        }
    }

    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| {
        a[j * d + j]
            .total_cmp(&a[i * d + i])
            .then_with(|| i.cmp(&j))
    });

    // Build T^T (k x d) with deterministic max-abs-positive sign normalization per singular vector.
    let mut tt = vec![0.0_f64; k * d];
    for (row, &col_idx) in order.iter().take(k).enumerate() {
        let mut max_abs = 0.0_f64;
        let mut max_val = 0.0_f64;
        for r in 0..d {
            let val = v[r * d + col_idx];
            if val.abs() > max_abs {
                max_abs = val.abs();
                max_val = val;
            }
        }
        let sign = if max_val < 0.0 { -1.0 } else { 1.0 };
        let base = row * d;
        for r in 0..d {
            tt[base + r] = sign * v[r * d + col_idx];
        }
    }

    Ok(tt)
}
