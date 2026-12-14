//! Gaussian Mixture Expectation-Maximization clusterer (`EMClusterer`) with pure-Rust LU solver.

use std::f64::consts::PI;

use nltk_resf_infra::{NltkError, Result};

use super::api::{ClusterI, VectorSpaceConfig, VectorSpaceModel, validate_finite_slice};

/// Default EM log-likelihood convergence threshold (`1e-6`).
pub const DEFAULT_EM_CONV_THRESHOLD: f64 = 1e-6;

/// Default diagonal covariance regularization bias (`0.1`).
pub const DEFAULT_EM_BIAS: f64 = 0.1;

const LU_SINGULAR_PIVOT_EPS: f64 = 1e-15;

// DD:DQ-16 — Provide Default + builder configuration for EMClusterer.
// DD:DQ-97 — Configure EM initial means, optional priors/covariances, bias, and convergence threshold.
/// Configuration for [`EMClusterer`].
#[derive(Debug, Clone, PartialEq)]
pub struct EmConfig {
    /// Initial Gaussian component means (required, non-empty).
    pub initial_means: Vec<Vec<f64>>,
    /// Optional initial mixture priors (defaults to uniform `1 / k`).
    pub priors: Option<Vec<f64>>,
    /// Optional initial covariance matrices (`k` matrices of `d x d`; defaults to `I_d`).
    pub covariance_matrices: Option<Vec<Vec<Vec<f64>>>>,
    /// Log-likelihood convergence threshold (default `1e-6`).
    pub conv_threshold: f64,
    /// Diagonal variance bias added in each M-step (default `0.1`).
    pub bias: f64,
    /// Vector-space preprocessing and resource limits.
    pub vector_space: VectorSpaceConfig,
}

impl EmConfig {
    /// Create an [`EmConfig`] from `initial_means` with default `bias = 0.1` and
    /// `conv_threshold = 1e-6`.
    pub fn new(initial_means: Vec<Vec<f64>>) -> Self {
        Self {
            initial_means,
            priors: None,
            covariance_matrices: None,
            conv_threshold: DEFAULT_EM_CONV_THRESHOLD,
            bias: DEFAULT_EM_BIAS,
            vector_space: VectorSpaceConfig::default(),
        }
    }

    /// Set explicit initial mixture priors.
    pub fn with_priors(mut self, priors: Vec<f64>) -> Self {
        self.priors = Some(priors);
        self
    }

    /// Set explicit initial covariance matrices.
    pub fn with_covariance_matrices(mut self, covariance_matrices: Vec<Vec<Vec<f64>>>) -> Self {
        self.covariance_matrices = Some(covariance_matrices);
        self
    }

    /// Set the log-likelihood convergence threshold.
    pub fn with_conv_threshold(mut self, conv_threshold: f64) -> Self {
        self.conv_threshold = conv_threshold;
        self
    }

    /// Set the diagonal covariance bias.
    pub fn with_bias(mut self, bias: f64) -> Self {
        self.bias = bias;
        self
    }

    /// Override vector-space preprocessing and limits.
    pub fn with_vector_space(mut self, vector_space: VectorSpaceConfig) -> Self {
        self.vector_space = vector_space;
        self
    }

    fn validate(&self) -> Result<()> {
        self.vector_space.validate()?;
        let k = self.initial_means.len();
        if k == 0 || k > self.vector_space.limits.max_clusters {
            return Err(NltkError::invalid_argument(
                "initial_means",
                format!(
                    "initial_means count ({k}) must be in 1..={}",
                    self.vector_space.limits.max_clusters
                ),
            ));
        }
        let dim = self.initial_means[0].len();
        if dim == 0 || dim > self.vector_space.limits.max_vector_dim {
            return Err(NltkError::invalid_argument(
                "initial_means",
                format!(
                    "mean dimensionality ({dim}) must be in 1..={}",
                    self.vector_space.limits.max_vector_dim
                ),
            ));
        }
        for mean in &self.initial_means {
            if mean.len() != dim {
                return Err(NltkError::invalid_argument(
                    "initial_means",
                    "all initial means must share the same dimensionality",
                ));
            }
            validate_finite_slice(mean, "initial_means")?;
        }
        if !self.conv_threshold.is_finite() || self.conv_threshold < 0.0 {
            return Err(NltkError::invalid_argument(
                "conv_threshold",
                "conv_threshold must be finite and non-negative",
            ));
        }
        if !self.bias.is_finite() || self.bias < 0.0 {
            return Err(NltkError::invalid_argument(
                "bias",
                "bias must be finite and non-negative",
            ));
        }
        if let Some(ref priors) = self.priors {
            if priors.len() != k {
                return Err(NltkError::invalid_argument(
                    "priors",
                    format!(
                        "priors length ({}) must equal num_clusters ({k})",
                        priors.len()
                    ),
                ));
            }
            let mut sum = 0.0_f64;
            for &p in priors {
                if !p.is_finite() || p <= 0.0 {
                    return Err(NltkError::invalid_argument(
                        "priors",
                        "all mixture priors must be finite and strictly positive",
                    ));
                }
                sum += p;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err(NltkError::invalid_argument(
                    "priors",
                    "sum of priors must be strictly positive",
                ));
            }
        }
        if let Some(ref covs) = self.covariance_matrices {
            if covs.len() != k {
                return Err(NltkError::invalid_argument(
                    "covariance_matrices",
                    format!(
                        "covariance_matrices length ({}) must equal num_clusters ({k})",
                        covs.len()
                    ),
                ));
            }
            for mat in covs {
                if mat.len() != dim || mat.iter().any(|row| row.len() != dim) {
                    return Err(NltkError::invalid_argument(
                        "covariance_matrices",
                        format!("each covariance matrix must have shape {dim}x{dim}"),
                    ));
                }
                for row in mat {
                    validate_finite_slice(row, "covariance_matrices")?;
                }
            }
        }
        Ok(())
    }
}

// DD:F-1 — Preserve EMClusterer API (means, priors, covariances, likelihood, classification_probdist).
// DD:DQ-97 — Implement pure safe Rust EMClusterer with partial-pivoting LU and singularity guards.
/// Gaussian Mixture Expectation-Maximization vector space clusterer.
#[derive(Debug, Clone)]
pub struct EMClusterer {
    config: EmConfig,
    vector_space: VectorSpaceModel,
    means: Vec<Vec<f64>>,
    priors: Vec<f64>,
    covariances: Vec<Vec<Vec<f64>>>,
    fitted: bool,
}

impl EMClusterer {
    /// Create a new [`EMClusterer`] from `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(config: EmConfig) -> Result<Self> {
        config.validate()?;
        let vector_space = VectorSpaceModel::new(config.vector_space)?;
        let k = config.initial_means.len();
        let dim = config.initial_means[0].len();
        let means = config.initial_means.clone();
        let priors = match &config.priors {
            Some(p) => p.clone(),
            None => vec![1.0 / (k as f64); k],
        };
        let covariances = match &config.covariance_matrices {
            Some(c) => c.clone(),
            None => (0..k).map(|_| identity_matrix(dim)).collect(),
        };
        Ok(Self {
            config,
            vector_space,
            means,
            priors,
            covariances,
            fitted: false,
        })
    }

    /// Borrow the component mean vectors.
    pub fn means(&self) -> &[Vec<f64>] {
        &self.means
    }

    /// Borrow the component mixture priors.
    pub fn priors(&self) -> &[f64] {
        &self.priors
    }

    /// Borrow the component covariance matrices (`k` matrices of `d x d`).
    pub fn covariances(&self) -> &[Vec<Vec<f64>>] {
        &self.covariances
    }
}

fn identity_matrix(dim: usize) -> Vec<Vec<f64>> {
    let mut mat = vec![vec![0.0_f64; dim]; dim];
    for (i, row) in mat.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    mat
}

/// Pure safe Rust LU decomposition with partial pivoting returning `(det, inv)`.
///
/// Rejects singular (`|pivot| <= 1e-15`) and non-positive-definite (`det <= 0.0`) matrices.
// Matrix indexing in LU elimination and back-substitution is clearer with explicit indices.
#[allow(clippy::needless_range_loop)]
fn lu_det_and_inv(matrix: &[Vec<f64>]) -> Result<(f64, Vec<Vec<f64>>)> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|row| row.len() != n) {
        return Err(NltkError::domain(
            "cluster",
            "covariance matrix must be non-empty and square",
        ));
    }

    let mut lu = matrix.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut sign = 1.0_f64;

    for col in 0..n {
        // Select row >= col maximizing |lu[row][col]|.
        let mut pivot_row = col;
        let mut max_abs = lu[col][col].abs();
        for (row, lu_row) in lu.iter().enumerate().skip(col + 1) {
            let val = lu_row[col].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs <= LU_SINGULAR_PIVOT_EPS {
            return Err(NltkError::domain(
                "cluster",
                "covariance matrix is singular or near-singular during LU decomposition",
            ));
        }
        if pivot_row != col {
            lu.swap(col, pivot_row);
            perm.swap(col, pivot_row);
            sign = -sign;
        }
        let pivot = lu[col][col];
        for row in (col + 1)..n {
            let factor = lu[row][col] / pivot;
            lu[row][col] = factor;
            for k in (col + 1)..n {
                let updated = lu[row][k] - factor * lu[col][k];
                if !updated.is_finite() {
                    return Err(NltkError::domain(
                        "cluster",
                        "LU elimination produced a non-finite value",
                    ));
                }
                lu[row][k] = updated;
            }
        }
    }

    let mut det = sign;
    for (i, row) in lu.iter().enumerate() {
        det *= row[i];
    }
    if !det.is_finite() || det <= 0.0 {
        return Err(NltkError::domain(
            "cluster",
            "covariance matrix is not positive definite (determinant <= 0)",
        ));
    }

    // Solve A * X = I_n column by column using the LU factors.
    let mut inv = vec![vec![0.0_f64; n]; n];
    for rhs_col in 0..n {
        // Forward substitution L * y = P * e_{rhs_col}.
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let mut sum = if perm[i] == rhs_col { 1.0 } else { 0.0 };
            for j in 0..i {
                sum -= lu[i][j] * y[j];
            }
            y[i] = sum;
        }
        // Backward substitution U * x = y.
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum -= lu[i][j] * x[j];
            }
            let val = sum / lu[i][i];
            if !val.is_finite() {
                return Err(NltkError::domain(
                    "cluster",
                    "matrix inversion produced a non-finite value",
                ));
            }
            x[i] = val;
        }
        for i in 0..n {
            inv[i][rhs_col] = x[i];
        }
    }

    Ok((det, inv))
}

fn gaussian_density(mean: &[f64], cov: &[Vec<f64>], x: &[f64]) -> Result<f64> {
    let m = mean.len();
    let (det, inv) = lu_det_and_inv(cov)?;
    let coeff = det.powf(-0.5) * (2.0 * PI).powf(-(m as f64) / 2.0);
    let mut dx = vec![0.0_f64; m];
    for i in 0..m {
        dx[i] = x[i] - mean[i];
    }
    let mut quad = 0.0_f64;
    for i in 0..m {
        let mut row_dot = 0.0_f64;
        for j in 0..m {
            row_dot += dx[j] * inv[j][i];
        }
        quad += row_dot * dx[i];
    }
    let exponent = -0.5 * quad;
    let density = coeff * exponent.exp();
    if !density.is_finite() || density < 0.0 {
        return Err(NltkError::domain(
            "cluster",
            "Gaussian density evaluation produced a non-finite or negative value",
        ));
    }
    Ok(density)
}

fn compute_loglikelihood(
    vectors: &[Vec<f64>],
    priors: &[f64],
    means: &[Vec<f64>],
    covariances: &[Vec<Vec<f64>>],
) -> Result<f64> {
    let mut llh = 0.0_f64;
    for vec in vectors {
        let mut p = 0.0_f64;
        for j in 0..priors.len() {
            p += priors[j] * gaussian_density(&means[j], &covariances[j], vec)?;
        }
        if !p.is_finite() || p <= 0.0 {
            return Err(NltkError::domain(
                "cluster",
                "EM log-likelihood encountered non-positive or non-finite mixture density",
            ));
        }
        llh += p.ln();
    }
    if !llh.is_finite() {
        return Err(NltkError::domain(
            "cluster",
            "EM log-likelihood diverged to a non-finite value",
        ));
    }
    Ok(llh)
}

impl ClusterI for EMClusterer {
    fn cluster(
        &mut self,
        vectors: &[Vec<f64>],
        assign_clusters: bool,
    ) -> Result<Option<Vec<usize>>> {
        let transformed = self.vector_space.fit_transform(vectors)?;
        let n = transformed.len();
        let dim = transformed[0].len();
        let k = self.config.initial_means.len();

        let mut means = Vec::with_capacity(k);
        for m in &self.config.initial_means {
            if m.len() == vectors[0].len() {
                means.push(self.vector_space.transform(m)?);
            } else if m.len() == dim {
                means.push(m.clone());
            } else {
                return Err(NltkError::invalid_argument(
                    "initial_means",
                    "initial_means dimensionality does not match input vectors",
                ));
            }
        }
        let mut priors = match &self.config.priors {
            Some(p) => p.clone(),
            None => vec![1.0 / (k as f64); k],
        };
        let mut covariances = match &self.config.covariance_matrices {
            Some(covs) => {
                if covs[0].len() != dim {
                    return Err(NltkError::invalid_argument(
                        "covariance_matrices",
                        "covariance_matrices dimensionality does not match transformed vector dimension",
                    ));
                }
                covs.clone()
            }
            None => (0..k).map(|_| identity_matrix(dim)).collect(),
        };

        let mut last_ll = compute_loglikelihood(&transformed, &priors, &means, &covariances)?;
        let max_iter = self.config.vector_space.limits.max_iterations;
        let mut converged = false;

        for _ in 0..max_iter {
            // E-step: responsibilities h[i][j].
            let mut h = vec![vec![0.0_f64; k]; n];
            for i in 0..n {
                let mut row_sum = 0.0_f64;
                for j in 0..k {
                    let val =
                        priors[j] * gaussian_density(&means[j], &covariances[j], &transformed[i])?;
                    h[i][j] = val;
                    row_sum += val;
                }
                if !row_sum.is_finite() || row_sum <= 0.0 {
                    return Err(NltkError::domain(
                        "cluster",
                        "EM E-step responsibility sum underflowed to zero or non-finite value",
                    ));
                }
                for slot in &mut h[i] {
                    *slot /= row_sum;
                }
            }

            // M-step: update covariances (using previous means[j] per upstream parity), means, priors.
            for j in 0..k {
                let mut new_cov = vec![vec![0.0_f64; dim]; dim];
                let mut new_mean = vec![0.0_f64; dim];
                let mut sum_hj = 0.0_f64;
                for i in 0..n {
                    let hij = h[i][j];
                    sum_hj += hij;
                    for d1 in 0..dim {
                        let delta1 = transformed[i][d1] - means[j][d1];
                        new_mean[d1] += hij * transformed[i][d1];
                        for d2 in 0..dim {
                            let delta2 = transformed[i][d2] - means[j][d2];
                            new_cov[d1][d2] += hij * delta1 * delta2;
                        }
                    }
                }
                if !sum_hj.is_finite() || sum_hj <= 0.0 {
                    return Err(NltkError::domain(
                        "cluster",
                        "EM M-step component responsibility sum collapsed to zero",
                    ));
                }
                for d1 in 0..dim {
                    new_mean[d1] /= sum_hj;
                    for cell in &mut new_cov[d1] {
                        *cell /= sum_hj;
                    }
                    new_cov[d1][d1] += self.config.bias;
                }
                covariances[j] = new_cov;
                means[j] = new_mean;
                priors[j] = sum_hj / (n as f64);
            }

            let ll = compute_loglikelihood(&transformed, &priors, &means, &covariances)?;
            if (last_ll - ll).abs() < self.config.conv_threshold {
                converged = true;
                break;
            }
            last_ll = ll;
        }

        if !converged {
            return Err(NltkError::domain(
                "cluster",
                format!("EMClusterer failed to converge within {max_iter} iterations"),
            ));
        }

        self.means = means;
        self.priors = priors;
        self.covariances = covariances;
        self.fitted = true;

        if assign_clusters {
            let mut assignments = Vec::with_capacity(vectors.len());
            for vec in vectors {
                assignments.push(self.classify(vec)?);
            }
            Ok(Some(assignments))
        } else {
            Ok(None)
        }
    }

    fn classify(&self, vector: &[f64]) -> Result<usize> {
        let transformed = if self.fitted {
            self.vector_space.transform(vector)?
        } else {
            validate_finite_slice(vector, "vector")?;
            if vector.len() != self.means[0].len() {
                return Err(NltkError::invalid_argument(
                    "vector",
                    "vector dimensionality does not match EMClusterer means",
                ));
            }
            vector.to_vec()
        };
        let mut best_idx = 0usize;
        let mut best_val =
            self.priors[0] * gaussian_density(&self.means[0], &self.covariances[0], &transformed)?;
        for j in 1..self.means.len() {
            let val = self.priors[j]
                * gaussian_density(&self.means[j], &self.covariances[j], &transformed)?;
            if val > best_val {
                best_val = val;
                best_idx = j;
            }
        }
        Ok(best_idx)
    }

    fn likelihood(&self, vector: &[f64], label: usize) -> Result<f64> {
        if label >= self.means.len() {
            return Err(NltkError::invalid_argument(
                "label",
                format!(
                    "cluster label {label} out of range (num_clusters = {})",
                    self.means.len()
                ),
            ));
        }
        let transformed = if self.fitted {
            self.vector_space.transform(vector)?
        } else {
            validate_finite_slice(vector, "vector")?;
            if vector.len() != self.means[0].len() {
                return Err(NltkError::invalid_argument(
                    "vector",
                    "vector dimensionality does not match EMClusterer means",
                ));
            }
            vector.to_vec()
        };
        Ok(self.priors[label]
            * gaussian_density(&self.means[label], &self.covariances[label], &transformed)?)
    }

    fn num_clusters(&self) -> usize {
        self.means.len()
    }
}
