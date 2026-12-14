//! Alignment evaluation metrics isolated under `nltk_resf::translate::metrics` (Issue #4044).

use nltk_resf_infra::{NltkError, Result};

use crate::translate::api::Alignment;

// DD:DQ-116 — Provide alignment_error_rate isolated under translate::metrics without shadowing nltk::metrics.
/// Compute the Alignment Error Rate (AER) between a gold `reference` alignment (sure links)
/// and a `hypothesis` alignment, optionally with a superset `possible` alignment.
///
/// Formula: `1.0 - (|H ∩ S| + |H ∩ P|) / (|H| + |S|)`.
/// Returns an error if `possible` does not contain `reference` or if both `hypothesis` and
/// `reference` are empty.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn alignment_error_rate(
    reference: &Alignment,
    hypothesis: &Alignment,
    possible: Option<&Alignment>,
) -> Result<f64> {
    let eff_possible = match possible {
        Some(p) => {
            if !reference.is_subset(p) {
                return Err(NltkError::invalid_argument(
                    "possible",
                    "reference alignment must be a subset of possible alignment",
                ));
            }
            p
        }
        None => reference,
    };

    let denom = hypothesis.len() + reference.len();
    if denom == 0 {
        return Err(NltkError::invalid_argument(
            "reference",
            "alignment_error_rate is undefined when both reference and hypothesis are empty",
        ));
    }
    let h_and_s = hypothesis.intersection(reference).len();
    let h_and_p = hypothesis.intersection(eff_possible).len();
    Ok(1.0 - ((h_and_s + h_and_p) as f64) / (denom as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aer_matches_nltk_doctest() {
        let r = Alignment::from_pairs([(0, 0), (1, 1), (2, 2)]);
        let h = Alignment::from_pairs([(0, 0), (1, 2), (2, 1)]);
        let aer = alignment_error_rate(&r, &h, None).unwrap();
        assert!((aer - (2.0 / 3.0)).abs() < 1e-12);
        assert!((alignment_error_rate(&r, &r, None).unwrap()).abs() < 1e-12);
    }
}
