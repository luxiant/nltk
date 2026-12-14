//! Pure-Rust vector-space clustering algorithms ([`KMeansClusterer`], [`GAAClusterer`],
//! [`EMClusterer`]), distance metrics, pure-Rust SVD reduction, and ASCII [`Dendrogram`].
//!
//! Mirrors Python `nltk.cluster` without external BLAS/NumPy dependencies, using deterministic
//! Jacobi SVD, seeded `SplitMix64` initialization, and explicit vector/cluster limits.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_nlp::cluster::{ClusterI, DistanceMetric, GAAClusterer, GaacConfig};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let mut config = GaacConfig::default();
//! config.num_clusters = 2;
//! let mut gaac = GAAClusterer::new(config)?;
//! let vectors = vec![vec![1.0, 0.0], vec![0.99, 0.01], vec![0.0, 1.0], vec![0.01, 0.99]];
//! let labels = gaac.cluster(&vectors, true)?.expect("cluster assignments");
//! assert_eq!(labels.len(), 4);
//! assert_eq!(labels[0], labels[1]);
//! assert_ne!(labels[0], labels[2]);
//! assert_eq!(DistanceMetric::Euclidean.distance(&[0.0, 0.0], &[3.0, 4.0])?, 5.0);
//! # Ok(())
//! # }
//! ```

pub mod api;
pub mod em;
pub mod gaac;
pub mod kmeans;
pub mod util;

pub use api::{ClusterI, VectorSpaceConfig};
pub use em::{DEFAULT_EM_BIAS, DEFAULT_EM_CONV_THRESHOLD, EMClusterer, EmConfig};
pub use gaac::{GAAClusterer, GaacConfig};
pub use kmeans::{DEFAULT_KMEANS_CONV_TEST, KMeansClusterer, KMeansConfig};
pub use util::{Dendrogram, DistanceMetric, cosine_distance, euclidean_distance};

#[cfg(test)]
mod tests {
    use nltk_resf_core::probability::ProbDistI;
    use nltk_resf_infra::NltkError;

    use super::*;

    #[test]
    fn euclidean_and_cosine_distance_and_zero_vector_guards() {
        assert!((euclidean_distance(&[0.0, 0.0], &[3.0, 4.0]).unwrap() - 5.0).abs() < 1e-12);
        assert!(cosine_distance(&[1.0, 0.0], &[1.0, 0.0]).unwrap().abs() < 1e-12);
        assert!((cosine_distance(&[1.0, 0.0], &[0.0, 1.0]).unwrap() - 1.0).abs() < 1e-12);
        assert!(matches!(
            cosine_distance(&[0.0, 0.0], &[1.0, 0.0]),
            Err(NltkError::Domain { module, .. }) if module == "cluster"
        ));
        assert!(matches!(
            euclidean_distance(&[1.0, f64::NAN], &[1.0, 0.0]),
            Err(NltkError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn kmeans_deterministic_seed_and_manning_schutze_example() {
        let vectors = vec![
            vec![2.0, 1.0],
            vec![1.0, 3.0],
            vec![4.0, 7.0],
            vec![6.0, 7.0],
        ];
        let cfg = KMeansConfig::new(2).with_initial_means(vec![vec![4.0, 3.0], vec![5.0, 5.0]]);
        let mut km = KMeansClusterer::new(cfg, DistanceMetric::Euclidean).unwrap();
        let clusters = km.cluster(&vectors, true).unwrap().unwrap();
        assert_eq!(clusters, vec![0, 0, 1, 1]);
        assert_eq!(km.classify(&[1.5, 2.0]).unwrap(), 0);
        assert_eq!(km.classify(&[5.0, 7.0]).unwrap(), 1);

        // Seeded multi-repeat determinism.
        let data = vec![
            vec![3.0, 3.0],
            vec![1.0, 2.0],
            vec![4.0, 2.0],
            vec![4.0, 0.0],
            vec![2.0, 3.0],
            vec![3.0, 1.0],
        ];
        let cfg1 = KMeansConfig::new(2)
            .with_repeats(5)
            .with_seed(12345)
            .with_avoid_empty_clusters(true);
        let cfg2 = cfg1.clone();
        let mut km1 = KMeansClusterer::new(cfg1, DistanceMetric::Euclidean).unwrap();
        let mut km2 = KMeansClusterer::new(cfg2, DistanceMetric::Euclidean).unwrap();
        assert_eq!(
            km1.cluster(&data, true).unwrap(),
            km2.cluster(&data, true).unwrap()
        );
        assert_eq!(km1.means(), km2.means());

        // Custom distance closure support.
        let mut km_custom = KMeansClusterer::with_distance_fn(
            KMeansConfig::new(2).with_initial_means(vec![vec![4.0, 3.0], vec![5.0, 5.0]]),
            |u, v| {
                Ok(u.iter()
                    .zip(v.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>())
            },
        )
        .unwrap();
        assert_eq!(
            km_custom.cluster(&vectors, true).unwrap().unwrap(),
            vec![0, 0, 1, 1]
        );
    }

    #[test]
    fn kmeans_validation_and_empty_cluster_errors() {
        // initial_means + repeats > 1 must fail with InvalidArgument.
        let bad = KMeansConfig::new(2)
            .with_repeats(2)
            .with_initial_means(vec![vec![0.0, 0.0], vec![1.0, 1.0]]);
        assert!(matches!(
            KMeansClusterer::new(bad, DistanceMetric::Euclidean),
            Err(NltkError::InvalidArgument { .. })
        ));

        // Empty cluster without avoid_empty_clusters returns Domain error.
        let vectors = vec![vec![0.0, 0.0], vec![0.1, 0.1], vec![0.2, 0.0]];
        let cfg = KMeansConfig::new(2)
            .with_initial_means(vec![vec![0.0, 0.0], vec![100.0, 100.0]])
            .with_avoid_empty_clusters(false);
        let mut km = KMeansClusterer::new(cfg, DistanceMetric::Euclidean).unwrap();
        assert!(matches!(
            km.cluster(&vectors, true),
            Err(NltkError::Domain { module, .. }) if module == "cluster"
        ));
    }

    #[test]
    fn gaac_dendrogram_ascii_and_svd_update_clusters() {
        let vectors = vec![
            vec![3.0, 3.0, 0.1],
            vec![1.0, 2.0, 0.2],
            vec![4.0, 2.0, 0.1],
            vec![4.0, 0.0, 0.0],
            vec![2.0, 3.0, 0.2],
            vec![3.0, 1.0, 0.1],
        ];
        let cfg = GaacConfig::new(3).with_vector_space(
            VectorSpaceConfig::new()
                .with_normalise(true)
                .with_svd_dimensions(Some(2)),
        );
        let mut gaac = GAAClusterer::new(cfg).unwrap();
        let assigned = gaac.cluster(&vectors, true).unwrap().unwrap();
        assert_eq!(assigned.len(), 6);
        assert_eq!(gaac.num_clusters(), 3);

        let ascii = gaac.dendrogram().unwrap().format_ascii(None);
        assert!(ascii.contains('+'));
        assert!(ascii.contains('|'));

        gaac.update_clusters(2).unwrap();
        assert_eq!(gaac.num_clusters(), 2);
        let cid = gaac.classify(&[3.0, 3.0, 0.1]).unwrap();
        assert!(cid < 2);
    }

    #[test]
    fn em_converges_on_manning_schutze_and_blocks_singular_covariance() {
        let vectors = vec![vec![0.5, 0.5], vec![1.5, 0.5], vec![1.0, 3.0]];
        let cfg = EmConfig::new(vec![vec![4.0, 2.0], vec![4.0, 2.01]]).with_bias(0.1);
        let mut em = EMClusterer::new(cfg).unwrap();
        let assigned = em.cluster(&vectors, true).unwrap().unwrap();
        assert_eq!(assigned.len(), 3);
        let pdist = em.classification_probdist(&[2.0, 2.0]).unwrap();
        let prob_sum = pdist.prob(&0) + pdist.prob(&1);
        assert!((prob_sum - 1.0).abs() < 1e-9);

        // Singular covariance matrix must be rejected with Domain error.
        let singular_cov = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let bad_cfg = EmConfig::new(vec![vec![0.0, 0.0], vec![1.0, 1.0]])
            .with_covariance_matrices(vec![singular_cov.clone(), singular_cov])
            .with_bias(0.0);
        let mut bad_em = EMClusterer::new(bad_cfg).unwrap();
        assert!(matches!(
            bad_em.cluster(&vectors, false),
            Err(NltkError::Domain { module, .. }) if module == "cluster"
        ));
    }
}
