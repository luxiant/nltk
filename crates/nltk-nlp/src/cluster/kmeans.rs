//! Deterministic K-Means vector clusterer (`KMeansClusterer`) seeded with `SplitMix64`.

use std::sync::Arc;

use nltk_resf_infra::{NltkError, Result};

use crate::rng::SplitMix64;

use super::api::{ClusterI, VectorSpaceConfig, VectorSpaceModel, validate_finite_slice};
use super::util::{DistanceEvaluator, DistanceMetric};

/// Default convergence tolerance (`1e-6`) for [`KMeansConfig`].
pub const DEFAULT_KMEANS_CONV_TEST: f64 = 1e-6;

// DD:DQ-16 — Provide Default + builder configuration for KMeansClusterer.
// DD:DQ-97 — Seed KMeans initialization explicitly via u64 without global RNG state.
/// Configuration for [`KMeansClusterer`].
#[derive(Debug, Clone, PartialEq)]
pub struct KMeansConfig {
    /// Number of clusters (`k`).
    pub num_means: usize,
    /// Number of independent randomized restarts (default `1`).
    pub repeats: usize,
    /// Maximum summed centroid movement below which K-Means stops (default `1e-6`).
    pub conv_test: f64,
    /// Optional explicit initial centroids (disallowed when `repeats > 1`).
    pub initial_means: Option<Vec<Vec<f64>>>,
    /// Explicit 64-bit seed for deterministic `SplitMix64` initial centroid selection.
    pub seed: u64,
    /// When `true`, include the prior centroid when computing the next centroid to avoid empty clusters.
    pub avoid_empty_clusters: bool,
    /// Vector-space preprocessing and resource limits.
    pub vector_space: VectorSpaceConfig,
}

impl Default for KMeansConfig {
    fn default() -> Self {
        Self {
            num_means: 2,
            repeats: 1,
            conv_test: DEFAULT_KMEANS_CONV_TEST,
            initial_means: None,
            seed: 0,
            avoid_empty_clusters: false,
            vector_space: VectorSpaceConfig::default(),
        }
    }
}

impl KMeansConfig {
    /// Create a [`KMeansConfig`] for `num_means` clusters.
    pub fn new(num_means: usize) -> Self {
        Self {
            num_means,
            ..Self::default()
        }
    }

    /// Set the number of randomized trials.
    pub fn with_repeats(mut self, repeats: usize) -> Self {
        self.repeats = repeats;
        self
    }

    /// Set the convergence tolerance.
    pub fn with_conv_test(mut self, conv_test: f64) -> Self {
        self.conv_test = conv_test;
        self
    }

    /// Provide explicit initial centroids.
    pub fn with_initial_means(mut self, initial_means: Vec<Vec<f64>>) -> Self {
        self.initial_means = Some(initial_means);
        self
    }

    /// Set the deterministic `SplitMix64` random seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enable or disable empty-cluster avoidance.
    pub fn with_avoid_empty_clusters(mut self, avoid_empty_clusters: bool) -> Self {
        self.avoid_empty_clusters = avoid_empty_clusters;
        self
    }

    /// Configure vector-space preprocessing and limits.
    pub fn with_vector_space(mut self, vector_space: VectorSpaceConfig) -> Self {
        self.vector_space = vector_space;
        self
    }

    fn validate(&self) -> Result<()> {
        self.vector_space.validate()?;
        if self.num_means == 0 || self.num_means > self.vector_space.limits.max_clusters {
            return Err(NltkError::invalid_argument(
                "num_means",
                format!(
                    "num_means ({}) must be in 1..={}",
                    self.num_means, self.vector_space.limits.max_clusters
                ),
            ));
        }
        if self.repeats == 0 || self.repeats > self.vector_space.limits.max_iterations {
            return Err(NltkError::invalid_argument(
                "repeats",
                format!(
                    "repeats ({}) must be in 1..={}",
                    self.repeats, self.vector_space.limits.max_iterations
                ),
            ));
        }
        if !self.conv_test.is_finite() || self.conv_test < 0.0 {
            return Err(NltkError::invalid_argument(
                "conv_test",
                "conv_test must be finite and non-negative",
            ));
        }
        if let Some(ref means) = self.initial_means {
            if self.repeats > 1 {
                return Err(NltkError::invalid_argument(
                    "initial_means",
                    "initial_means cannot be combined with repeats > 1",
                ));
            }
            if means.len() != self.num_means {
                return Err(NltkError::invalid_argument(
                    "initial_means",
                    format!(
                        "initial_means length ({}) must equal num_means ({})",
                        means.len(),
                        self.num_means
                    ),
                ));
            }
            for mean in means {
                if mean.is_empty() {
                    return Err(NltkError::invalid_argument(
                        "initial_means",
                        "initial mean vectors must be non-empty",
                    ));
                }
                validate_finite_slice(mean, "initial_means")?;
            }
        }
        Ok(())
    }
}

// DD:F-1 — Preserve KMeansClusterer API with built-in DistanceMetric and custom closure support.
// DD:DQ-97 — Implement deterministic SplitMix64 KMeansClusterer with lowest-index tie-breaking.
/// K-Means vector space clusterer using deterministic `SplitMix64` initialization.
#[derive(Debug, Clone)]
pub struct KMeansClusterer {
    config: KMeansConfig,
    distance: DistanceEvaluator,
    vector_space: VectorSpaceModel,
    means: Option<Vec<Vec<f64>>>,
}

impl KMeansClusterer {
    /// Construct a [`KMeansClusterer`] using a built-in [`DistanceMetric`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(config: KMeansConfig, metric: DistanceMetric) -> Result<Self> {
        config.validate()?;
        let vector_space = VectorSpaceModel::new(config.vector_space)?;
        let initial = config.initial_means.clone();
        Ok(Self {
            config,
            distance: DistanceEvaluator::Metric(metric),
            vector_space,
            means: initial,
        })
    }

    /// Construct a [`KMeansClusterer`] using a custom thread-safe distance closure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_distance_fn<F>(config: KMeansConfig, distance_fn: F) -> Result<Self>
    where
        F: Fn(&[f64], &[f64]) -> Result<f64> + Send + Sync + 'static,
    {
        config.validate()?;
        let vector_space = VectorSpaceModel::new(config.vector_space)?;
        let initial = config.initial_means.clone();
        Ok(Self {
            config,
            distance: DistanceEvaluator::Custom(Arc::new(distance_fn)),
            vector_space,
            means: initial,
        })
    }

    /// Return the learned cluster centroids, if fitted or initialized.
    pub fn means(&self) -> Option<&[Vec<f64>]> {
        self.means.as_deref()
    }

    fn classify_vectorspace(&self, vector: &[f64], means: &[Vec<f64>]) -> Result<usize> {
        if means.is_empty() {
            return Err(NltkError::domain(
                "cluster",
                "KMeansClusterer has not been clustered yet",
            ));
        }
        let mut best_index = 0usize;
        let mut best_distance = self.distance.distance(vector, &means[0])?;
        for (idx, mean) in means.iter().enumerate().skip(1) {
            let dist = self.distance.distance(vector, mean)?;
            // Strict `<` ensures ties deterministically prefer the lowest cluster index.
            if dist < best_distance {
                best_distance = dist;
                best_index = idx;
            }
        }
        Ok(best_index)
    }

    fn sum_distances(&self, lhs: &[Vec<f64>], rhs: &[Vec<f64>]) -> Result<f64> {
        let mut total = 0.0_f64;
        for (u, v) in lhs.iter().zip(rhs.iter()) {
            total += self.distance.distance(u, v)?;
        }
        Ok(total)
    }

    fn run_single_trial(
        &self,
        vectors: &[Vec<f64>],
        mut means: Vec<Vec<f64>>,
    ) -> Result<Vec<Vec<f64>>> {
        if self.config.num_means >= vectors.len() {
            return Ok(means);
        }
        let max_iter = self.config.vector_space.limits.max_iterations;
        let dim = vectors[0].len();
        for _ in 0..max_iter {
            let mut clusters: Vec<Vec<&Vec<f64>>> = vec![Vec::new(); self.config.num_means];
            for vec in vectors {
                let idx = self.classify_vectorspace(vec, &means)?;
                clusters[idx].push(vec);
            }

            let mut new_means = Vec::with_capacity(self.config.num_means);
            for (cluster, old_mean) in clusters.iter().zip(means.iter()) {
                let centroid = self.compute_centroid(cluster, old_mean, dim)?;
                new_means.push(centroid);
            }

            let diff = self.sum_distances(&means, &new_means)?;
            means = new_means;
            if diff < self.config.conv_test {
                return Ok(means);
            }
        }
        Err(NltkError::domain(
            "cluster",
            format!("KMeansClusterer failed to converge within {max_iter} iterations"),
        ))
    }

    fn compute_centroid(
        &self,
        cluster: &[&Vec<f64>],
        old_mean: &[f64],
        dim: usize,
    ) -> Result<Vec<f64>> {
        if self.config.avoid_empty_clusters {
            let mut acc = old_mean.to_vec();
            for vec in cluster {
                for (a, &v) in acc.iter_mut().zip(vec.iter()) {
                    *a += v;
                }
            }
            let denom = (1 + cluster.len()) as f64;
            for a in &mut acc {
                *a /= denom;
            }
            Ok(acc)
        } else {
            if cluster.is_empty() {
                return Err(NltkError::domain(
                    "cluster",
                    "empty cluster encountered during K-Means update; enable avoid_empty_clusters or adjust initial means",
                ));
            }
            let mut acc = vec![0.0_f64; dim];
            for vec in cluster {
                for (a, &v) in acc.iter_mut().zip(vec.iter()) {
                    *a += v;
                }
            }
            let denom = cluster.len() as f64;
            for a in &mut acc {
                *a /= denom;
            }
            Ok(acc)
        }
    }
}

fn sample_initial_means(
    vectors: &[Vec<f64>],
    k: usize,
    rng: &mut SplitMix64,
) -> Result<Vec<Vec<f64>>> {
    if vectors.len() < k {
        return Err(NltkError::invalid_argument(
            "vectors",
            format!(
                "cannot sample {k} initial centroids from only {} vectors",
                vectors.len()
            ),
        ));
    }
    let mut indices: Vec<usize> = (0..vectors.len()).collect();
    let mut chosen = Vec::with_capacity(k);
    for i in 0..k {
        let pick = i + rng.gen_range_usize(indices.len() - i);
        indices.swap(i, pick);
        chosen.push(vectors[indices[i]].clone());
    }
    Ok(chosen)
}

fn compare_vectors_by_sum(a: &[f64], b: &[f64]) -> std::cmp::Ordering {
    let sa: f64 = a.iter().sum();
    let sb: f64 = b.iter().sum();
    sa.total_cmp(&sb).then_with(|| {
        for (x, y) in a.iter().zip(b.iter()) {
            let ord = x.total_cmp(y);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        a.len().cmp(&b.len())
    })
}

impl ClusterI for KMeansClusterer {
    fn cluster(
        &mut self,
        vectors: &[Vec<f64>],
        assign_clusters: bool,
    ) -> Result<Option<Vec<usize>>> {
        let transformed = self.vector_space.fit_transform(vectors)?;
        let out_dim = transformed[0].len();

        let initial_override = match &self.config.initial_means {
            Some(init) => {
                let mut converted = Vec::with_capacity(init.len());
                for m in init {
                    if m.len() == vectors[0].len() {
                        converted.push(self.vector_space.transform(m)?);
                    } else if m.len() == out_dim {
                        converted.push(m.clone());
                    } else {
                        return Err(NltkError::invalid_argument(
                            "initial_means",
                            "initial_means dimensionality does not match input vectors",
                        ));
                    }
                }
                Some(converted)
            }
            None => None,
        };

        let mut rng = SplitMix64::new(self.config.seed);
        let mut all_means: Vec<Vec<Vec<f64>>> = Vec::with_capacity(self.config.repeats);
        for trial in 0..self.config.repeats {
            // Re-sample for every randomized trial (trial > 0 or no explicit initial_means).
            let trial_init = if let Some(ref init) = initial_override {
                if trial == 0 {
                    init.clone()
                } else {
                    sample_initial_means(&transformed, self.config.num_means, &mut rng)?
                }
            } else {
                sample_initial_means(&transformed, self.config.num_means, &mut rng)?
            };
            let learned = self.run_single_trial(&transformed, trial_init)?;
            all_means.push(learned);
        }

        if all_means.len() > 1 {
            for trial_means in &mut all_means {
                trial_means.sort_by(|a, b| compare_vectors_by_sum(a, b));
            }
            let mut best_idx = 0usize;
            let mut best_total_diff = f64::INFINITY;
            for i in 0..all_means.len() {
                let mut diff = 0.0_f64;
                for j in 0..all_means.len() {
                    if i != j {
                        diff += self.sum_distances(&all_means[i], &all_means[j])?;
                    }
                }
                if diff < best_total_diff {
                    best_total_diff = diff;
                    best_idx = i;
                }
            }
            self.means = Some(all_means.swap_remove(best_idx));
        } else {
            self.means = all_means.pop();
        }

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
        let Some(ref means) = self.means else {
            return Err(NltkError::domain(
                "cluster",
                "KMeansClusterer must be fitted before classify",
            ));
        };
        let transformed = self.vector_space.transform(vector)?;
        self.classify_vectorspace(&transformed, means)
    }

    fn num_clusters(&self) -> usize {
        match &self.means {
            Some(m) => m.len(),
            None => self.config.num_means,
        }
    }
}
