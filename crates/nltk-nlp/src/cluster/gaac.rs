//! Group Average Agglomerative Clusterer (`GAAClusterer`) with deterministic tie-breaking.

use nltk_resf_infra::{NltkError, Result};

use super::api::{ClusterI, VectorSpaceConfig, VectorSpaceModel};
use super::util::{Dendrogram, cosine_distance};

// DD:DQ-16 — Provide Default + builder configuration for GAAClusterer.
// DD:DQ-97 — Default GAAClusterer normalise=true and num_clusters=1 matching upstream NLTK.
/// Configuration for [`GAAClusterer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GaacConfig {
    /// Target number of clusters (default `1`).
    pub num_clusters: usize,
    /// Vector-space preprocessing (defaults to `normalise = true`).
    pub vector_space: VectorSpaceConfig,
}

impl Default for GaacConfig {
    fn default() -> Self {
        Self {
            num_clusters: 1,
            vector_space: VectorSpaceConfig::default().with_normalise(true),
        }
    }
}

impl GaacConfig {
    /// Create a [`GaacConfig`] targeting `num_clusters` clusters.
    pub fn new(num_clusters: usize) -> Self {
        Self {
            num_clusters,
            ..Self::default()
        }
    }

    /// Override vector-space preprocessing and limits.
    pub fn with_vector_space(mut self, vector_space: VectorSpaceConfig) -> Self {
        self.vector_space = vector_space;
        self
    }

    fn validate(&self) -> Result<()> {
        self.vector_space.validate()?;
        if self.num_clusters == 0 || self.num_clusters > self.vector_space.limits.max_clusters {
            return Err(NltkError::invalid_argument(
                "num_clusters",
                format!(
                    "num_clusters ({}) must be in 1..={}",
                    self.num_clusters, self.vector_space.limits.max_clusters
                ),
            ));
        }
        Ok(())
    }
}

// DD:F-1 — Preserve GAAClusterer API including dendrogram() and update_clusters().
// DD:DQ-97 — Merge cosine-distance pairs bottom-up breaking ties by lexicographically smallest (i, j).
/// Group Average Agglomerative Clusterer (UPGMA) over cosine distance.
#[derive(Debug, Clone)]
pub struct GAAClusterer {
    config: GaacConfig,
    num_clusters: usize,
    vector_space: VectorSpaceModel,
    dendrogram: Option<Dendrogram>,
    transformed_vectors: Vec<Vec<f64>>,
    centroids: Option<Vec<Vec<f64>>>,
}

impl GAAClusterer {
    /// Create a new [`GAAClusterer`] with `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(config: GaacConfig) -> Result<Self> {
        config.validate()?;
        let num_clusters = config.num_clusters;
        let vector_space = VectorSpaceModel::new(config.vector_space)?;
        Ok(Self {
            config,
            num_clusters,
            vector_space,
            dendrogram: None,
            transformed_vectors: Vec::new(),
            centroids: None,
        })
    }

    /// Borrow the constructed [`Dendrogram`], if [`ClusterI::cluster`] has been called.
    pub fn dendrogram(&self) -> Option<&Dendrogram> {
        self.dendrogram.as_ref()
    }

    /// Borrow the current cluster centroids in the transformed vector space, if fitted.
    pub fn centroids(&self) -> Option<&[Vec<f64>]> {
        self.centroids.as_deref()
    }

    /// Re-cut the fitted dendrogram into `num_clusters` groups and recompute centroids in the
    /// transformed vector space.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn update_clusters(&mut self, num_clusters: usize) -> Result<()> {
        if num_clusters == 0 || num_clusters > self.config.vector_space.limits.max_clusters {
            return Err(NltkError::invalid_argument(
                "num_clusters",
                format!(
                    "num_clusters ({num_clusters}) must be in 1..={}",
                    self.config.vector_space.limits.max_clusters
                ),
            ));
        }
        let Some(ref dendrogram) = self.dendrogram else {
            return Err(NltkError::domain(
                "cluster",
                "GAAClusterer must be fitted before update_clusters",
            ));
        };
        let group_indices = dendrogram.group_indices(num_clusters)?;
        let dim = match self.transformed_vectors.first() {
            Some(v) => v.len(),
            None => {
                return Err(NltkError::domain(
                    "cluster",
                    "GAAClusterer has no stored training vectors",
                ));
            }
        };

        let mut centroids = Vec::with_capacity(group_indices.len());
        for group in group_indices {
            if group.is_empty() {
                return Err(NltkError::domain(
                    "cluster",
                    "dendrogram cut produced an empty group",
                ));
            }
            let mut acc = vec![0.0_f64; dim];
            for idx in &group {
                for (a, &v) in acc.iter_mut().zip(self.transformed_vectors[*idx].iter()) {
                    *a += v;
                }
            }
            let denom = group.len() as f64;
            for a in &mut acc {
                *a /= denom;
            }
            centroids.push(acc);
        }
        self.num_clusters = centroids.len();
        self.centroids = Some(centroids);
        Ok(())
    }
}

impl ClusterI for GAAClusterer {
    fn cluster(
        &mut self,
        vectors: &[Vec<f64>],
        assign_clusters: bool,
    ) -> Result<Option<Vec<usize>>> {
        let mut dendrogram = Dendrogram::new(vectors.to_vec())?;
        let transformed = self.vector_space.fit_transform(vectors)?;
        let n = transformed.len();

        // Upper-triangular distance matrix stored flat (`n x n`).
        let mut dist = vec![f64::INFINITY; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                dist[i * n + j] = cosine_distance(&transformed[i], &transformed[j])?;
            }
        }

        let mut cluster_len = vec![1usize; n];
        let mut cluster_count = n;
        let mut index_map: Vec<usize> = (0..n).collect();

        // Build the complete binary dendrogram so update_clusters(k) works for any 1 <= k <= n.
        while cluster_count > 1 {
            // Find global minimum distance in upper triangle; strict `<` breaks ties by
            // lexicographically smallest `(i, j)`.
            let mut best_dist = f64::INFINITY;
            let mut best_pair: Option<(usize, usize)> = None;
            for i in 0..n {
                let row_offset = i * n;
                for j in (i + 1)..n {
                    let d = dist[row_offset + j];
                    if d < best_dist {
                        best_dist = d;
                        best_pair = Some((i, j));
                    }
                }
            }
            let Some((i, j)) = best_pair else {
                return Err(NltkError::domain(
                    "cluster",
                    "GAAClusterer could not find a finite distance pair to merge",
                ));
            };

            let wi = cluster_len[i] as f64;
            let wj = cluster_len[j] as f64;
            let wsum = wi + wj;

            // Update UPGMA group-average distances for x < i, i < x < j, and j < x.
            for x in 0..i {
                let d_xi = dist[x * n + i];
                let d_xj = dist[x * n + j];
                if d_xi.is_finite() && d_xj.is_finite() {
                    dist[x * n + i] = (d_xi * wi + d_xj * wj) / wsum;
                }
            }
            for x in (i + 1)..j {
                let d_ix = dist[i * n + x];
                let d_xj = dist[x * n + j];
                if d_ix.is_finite() && d_xj.is_finite() {
                    dist[i * n + x] = (d_ix * wi + d_xj * wj) / wsum;
                }
            }
            for x in (j + 1)..n {
                let d_ix = dist[i * n + x];
                let d_jx = dist[j * n + x];
                if d_ix.is_finite() && d_jx.is_finite() {
                    dist[i * n + x] = (d_ix * wi + d_jx * wj) / wsum;
                }
            }

            // Deactivate row and column j.
            for x in 0..n {
                dist[x * n + j] = f64::INFINITY;
                dist[j * n + x] = f64::INFINITY;
            }

            cluster_len[i] += cluster_len[j];
            dendrogram.merge(&[index_map[i], index_map[j]])?;
            cluster_count -= 1;

            for slot in index_map.iter_mut().skip(j + 1) {
                *slot = slot.saturating_sub(1);
            }
            index_map[j] = n;
        }

        self.dendrogram = Some(dendrogram);
        self.transformed_vectors = transformed;
        self.update_clusters(self.config.num_clusters)?;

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
        let Some(ref centroids) = self.centroids else {
            return Err(NltkError::domain(
                "cluster",
                "GAAClusterer must be fitted before classify",
            ));
        };
        if centroids.is_empty() {
            return Err(NltkError::domain(
                "cluster",
                "GAAClusterer has no centroids",
            ));
        }
        let transformed = self.vector_space.transform(vector)?;
        let mut best_idx = 0usize;
        let mut best_dist = cosine_distance(&transformed, &centroids[0])?;
        for (idx, centroid) in centroids.iter().enumerate().skip(1) {
            let d = cosine_distance(&transformed, centroid)?;
            if d < best_dist {
                best_dist = d;
                best_idx = idx;
            }
        }
        Ok(best_idx)
    }

    fn num_clusters(&self) -> usize {
        self.num_clusters
    }
}
