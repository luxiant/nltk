//! Classifier-backed [`SentimentAnalyzer`] pipeline over `nltk_resf_nlp::classify::ClassifierI`.
//!
//! Excludes unsafe pickle persistence (`save_file`) and avoids stdout printing side effects.
//! console side effects across training and evaluation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use nltk_resf_core::probability::FreqDist;
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_text::collocations::BigramCollocationFinder;
use nltk_resf_text::metrics::association::BigramMeasure;
use nltk_resf_text::metrics::scores::{f_measure, precision, recall};

use crate::classify::{ClassifierI, FeatureSet, accuracy as eval_accuracy};

/// Thread-safe feature extractor closure mapping a tokenized document to a [`FeatureSet`].
pub type SentimentFeatureExtractor = Arc<dyn Fn(&[&str]) -> Result<FeatureSet> + Send + Sync>;

// DD:DQ-113 — Provide classifier-backed SentimentAnalyzer without pickle save_file or stdout printing.
// DD:rej:pickle-deserialization — Omit SentimentAnalyzer::save_file pickle serialization.
/// Machine-learning sentiment analysis workflow combining feature extractors with a [`ClassifierI`].
#[derive(Clone, Default)]
pub struct SentimentAnalyzer {
    feat_extractors: Vec<SentimentFeatureExtractor>,
    classifier: Option<Arc<dyn ClassifierI<String>>>,
}

impl fmt::Debug for SentimentAnalyzer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SentimentAnalyzer")
            .field("num_feat_extractors", &self.feat_extractors.len())
            .field("has_classifier", &self.classifier.is_some())
            .finish()
    }
}

impl SentimentAnalyzer {
    /// Create an empty [`SentimentAnalyzer`] with no feature extractors and no trained classifier.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`SentimentAnalyzer`] initialized with a pre-trained `classifier`.
    #[must_use]
    pub fn with_classifier(classifier: Arc<dyn ClassifierI<String>>) -> Self {
        Self {
            feat_extractors: Vec::new(),
            classifier: Some(classifier),
        }
    }

    /// Return a reference to the attached classifier, if any.
    #[must_use]
    pub fn classifier(&self) -> Option<&Arc<dyn ClassifierI<String>>> {
        self.classifier.as_ref()
    }

    /// Return the number of registered feature extractors.
    #[must_use]
    pub fn feat_extractor_count(&self) -> usize {
        self.feat_extractors.len()
    }

    /// Register a feature extractor function to be invoked by [`Self::extract_features`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn add_feat_extractor<F>(&mut self, extractor: F)
    where
        F: Fn(&[&str]) -> Result<FeatureSet> + Send + Sync + 'static,
    {
        self.feat_extractors.push(Arc::new(extractor));
    }

    /// Flatten all tokens across unlabeled documents (preserving duplicates and order).
    #[must_use]
    pub fn all_words(documents: &[Vec<String>]) -> Vec<String> {
        let mut words = Vec::new();
        for doc in documents {
            words.extend(doc.iter().cloned());
        }
        words
    }

    /// Flatten all tokens across `(tokens, label)` labeled documents.
    #[must_use]
    pub fn all_words_labeled(documents: &[(Vec<String>, String)]) -> Vec<String> {
        let mut words = Vec::new();
        for (doc, _label) in documents {
            words.extend(doc.iter().cloned());
        }
        words
    }

    /// Return the most frequent unigram word features exceeding `min_freq`, optionally truncated to `top_n`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn unigram_word_feats(
        words: &[&str],
        top_n: Option<usize>,
        min_freq: usize,
    ) -> Result<Vec<String>> {
        let mut fd = FreqDist::new();
        for &w in words {
            fd.increment(w.to_owned())?;
        }
        let most_common = fd.most_common(top_n);
        let min_f = min_freq as u64;
        Ok(most_common
            .into_iter()
            .filter_map(|(w, f)| if f > min_f { Some(w.clone()) } else { None })
            .collect())
    }

    /// Return top bigram collocation features scored by `assoc_measure` (defaulting to PMI when `None`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn bigram_collocation_feats(
        documents: &[Vec<String>],
        top_n: Option<usize>,
        min_freq: u64,
        assoc_measure: Option<BigramMeasure>,
    ) -> Result<Vec<(String, String)>> {
        let mut finder = BigramCollocationFinder::from_documents(documents)?;
        finder.apply_freq_filter(min_freq);
        let measure = assoc_measure.unwrap_or(BigramMeasure::Pmi);
        let n = top_n.unwrap_or_else(|| finder.ngram_fd().b());
        finder.nbest(measure, n)
    }

    /// Run all registered feature extractors on `document` and merge their feature maps.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn extract_features(&self, document: &[&str]) -> Result<FeatureSet> {
        let mut all_features = FeatureSet::new();
        for extractor in &self.feat_extractors {
            let feats = extractor(document)?;
            for (k, v) in feats {
                all_features.insert(k, v);
            }
        }
        Ok(all_features)
    }

    /// Apply all registered feature extractors to a slice of unlabeled documents.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn apply_features(&self, documents: &[Vec<String>]) -> Result<Vec<FeatureSet>> {
        let mut out = Vec::with_capacity(documents.len());
        for doc in documents {
            let refs: Vec<&str> = doc.iter().map(String::as_str).collect();
            out.push(self.extract_features(&refs)?);
        }
        Ok(out)
    }

    /// Apply all registered feature extractors to a slice of labeled `(tokens, label)` documents.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn apply_features_labeled(
        &self,
        documents: &[(Vec<String>, String)],
    ) -> Result<Vec<(FeatureSet, String)>> {
        let mut out = Vec::with_capacity(documents.len());
        for (doc, label) in documents {
            let refs: Vec<&str> = doc.iter().map(String::as_str).collect();
            out.push((self.extract_features(&refs)?, label.clone()));
        }
        Ok(out)
    }

    /// Train a classifier using `trainer` on `training_set` and store it in this analyzer.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn train<F, C>(
        &mut self,
        trainer: F,
        training_set: &[(FeatureSet, String)],
    ) -> Result<Arc<dyn ClassifierI<String>>>
    where
        F: FnOnce(&[(FeatureSet, String)]) -> Result<C>,
        C: ClassifierI<String> + 'static,
    {
        let trained = trainer(training_set)?;
        let arc: Arc<dyn ClassifierI<String>> = Arc::new(trained);
        self.classifier = Some(Arc::clone(&arc));
        Ok(arc)
    }

    /// Extract features from `instance` and classify it with the trained classifier.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn classify(&self, instance: &[&str]) -> Result<String> {
        let Some(clf) = &self.classifier else {
            return Err(NltkError::domain(
                "sentiment",
                "SentimentAnalyzer has no trained classifier",
            ));
        };
        let feats = self.extract_features(instance)?;
        clf.classify(&feats)
    }

    /// Evaluate accuracy, per-label precision, recall, and F-measure on `test_set`
    /// without console printing side effects.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn evaluate(
        &self,
        test_set: &[(FeatureSet, String)],
        classifier: Option<&dyn ClassifierI<String>>,
    ) -> Result<BTreeMap<String, f64>> {
        let clf: &dyn ClassifierI<String> = match classifier {
            Some(c) => c,
            None => self.classifier.as_deref().ok_or_else(|| {
                NltkError::domain("sentiment", "SentimentAnalyzer has no trained classifier")
            })?,
        };

        let mut results = BTreeMap::new();
        let acc = eval_accuracy(clf, test_set)?;
        results.insert("Accuracy".to_owned(), acc);

        let mut gold_results: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
        let mut test_results: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
        let mut labels: BTreeSet<String> = BTreeSet::new();

        for (i, (feats, label)) in test_set.iter().enumerate() {
            labels.insert(label.clone());
            gold_results.entry(label.clone()).or_default().insert(i);
            let observed = clf.classify(feats)?;
            test_results.entry(observed).or_default().insert(i);
        }

        let empty_set: BTreeSet<usize> = BTreeSet::new();
        for label in labels {
            let gold = gold_results.get(&label).unwrap_or(&empty_set);
            let pred = test_results.get(&label).unwrap_or(&empty_set);
            if let Some(p) = precision(gold, pred)? {
                results.insert(format!("Precision [{label}]"), p);
            }
            if let Some(r) = recall(gold, pred)? {
                results.insert(format!("Recall [{label}]"), r);
            }
            if let Some(f) = f_measure(gold, pred, 0.5)? {
                results.insert(format!("F-measure [{label}]"), f);
            }
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classify::NaiveBayesClassifier;
    use crate::sentiment::util::{extract_unigram_feats, mark_negation};

    #[test]
    fn sentiment_analyzer_end_to_end_training_and_evaluation() {
        let docs: Vec<(Vec<String>, String)> = vec![
            (
                vec!["great".into(), "movie".into(), "loved".into(), "it".into()],
                "pos".into(),
            ),
            (
                vec!["wonderful".into(), "acting".into(), "great".into()],
                "pos".into(),
            ),
            (
                vec!["terrible".into(), "boring".into(), "movie".into()],
                "neg".into(),
            ),
            (
                vec!["awful".into(), "plot".into(), "terrible".into()],
                "neg".into(),
            ),
        ];

        let mut sa = SentimentAnalyzer::new();
        let all_words = SentimentAnalyzer::all_words_labeled(&docs);
        let word_refs: Vec<&str> = all_words.iter().map(String::as_str).collect();
        let unigrams = SentimentAnalyzer::unigram_word_feats(&word_refs, None, 0).unwrap();
        let unigrams_owned = unigrams.clone();

        sa.add_feat_extractor(move |doc: &[&str]| {
            let neg_doc = mark_negation(doc, false)?;
            let neg_refs: Vec<&str> = neg_doc.iter().map(String::as_str).collect();
            let urefs: Vec<&str> = unigrams_owned.iter().map(String::as_str).collect();
            extract_unigram_feats(&neg_refs, &urefs, false)
        });

        let train_set = sa.apply_features_labeled(&docs).unwrap();
        sa.train(NaiveBayesClassifier::train, &train_set).unwrap();

        assert_eq!(sa.classify(&["great", "wonderful"]).unwrap(), "pos");
        assert_eq!(sa.classify(&["terrible", "awful"]).unwrap(), "neg");
        let metrics = sa.evaluate(&train_set, None).unwrap();
        assert_eq!(metrics.get("Accuracy"), Some(&1.0));
    }
}
