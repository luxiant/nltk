//! Text segmentation evaluation metrics: `windowdiff`, Beeferman's `pk`,
//! and Generalized Hamming Distance (`ghd`).

use nltk_resf_infra::{NltkError, Result};

/// Maximum segmentation length accepted by [`ghd`] (CWE-770 quadratic DP bound).
// DD:DQ-60 — Named upper bound preventing O(boundaries^2) memory/CPU exhaustion in ghd.
// DD:DQ-65 — Align MAX_GHD_INPUT_LEN with upstream segmentation.py (10_000).
pub const MAX_GHD_INPUT_LEN: usize = 10_000;

/// Compute Pevzner & Hearst (2002) `windowdiff` in O(n) time over generic slices.
///
/// Rejects unequal lengths, empty inputs, `k == 0`, or `k > seg1.len()`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-65 — Linear sliding-window windowdiff with strict window bounds.
pub fn windowdiff<T: PartialEq>(
    seg1: &[T],
    seg2: &[T],
    k: usize,
    boundary: &T,
    weighted: bool,
) -> Result<f64> {
    if seg1.len() != seg2.len() {
        return Err(NltkError::invalid_argument(
            "seg1/seg2",
            "segmentations have unequal length",
        ));
    }
    if k == 0 {
        return Err(NltkError::invalid_argument(
            "k",
            "window width k must be at least 1",
        ));
    }
    if k > seg1.len() {
        return Err(NltkError::invalid_argument(
            "k",
            "window width k must be smaller than or equal to segmentation length",
        ));
    }

    let mut count1 = seg1[..k].iter().filter(|x| *x == boundary).count();
    let mut count2 = seg2[..k].iter().filter(|x| *x == boundary).count();
    let windows = seg1.len() - k + 1;
    let mut wd = 0usize;

    for i in 0..windows {
        if i > 0 {
            if &seg1[i + k - 1] == boundary {
                count1 += 1;
            }
            if &seg1[i - 1] == boundary {
                count1 -= 1;
            }
            if &seg2[i + k - 1] == boundary {
                count2 += 1;
            }
            if &seg2[i - 1] == boundary {
                count2 -= 1;
            }
        }
        let ndiff = count1.abs_diff(count2);
        if weighted {
            wd += ndiff;
        } else if ndiff > 0 {
            wd += 1;
        }
    }

    Ok(wd as f64 / windows as f64)
}

/// String convenience wrapper for [`windowdiff`] over Unicode characters.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-65 — Provide windowdiff_str convenience wrapper for string segmentations.
pub fn windowdiff_str(
    seg1: &str,
    seg2: &str,
    k: usize,
    boundary: char,
    weighted: bool,
) -> Result<f64> {
    let c1: Vec<char> = seg1.chars().collect();
    let c2: Vec<char> = seg2.chars().collect();
    windowdiff(&c1, &c2, k, &boundary, weighted)
}

/// Compute Beeferman's `pk` text segmentation metric in O(n) time over generic slices.
///
/// When `k` is `None`, derives `round(len / (max(ref_boundaries, 1) * 2.0)).max(1)`
/// (preventing CWE-369 division by zero on boundary-free references).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-65 — Linear sliding-window pk with CWE-369 boundary-free guard.
pub fn pk<T: PartialEq>(
    reference: &[T],
    hypothesis: &[T],
    k: Option<usize>,
    boundary: &T,
) -> Result<f64> {
    if reference.len() != hypothesis.len() {
        return Err(NltkError::invalid_argument(
            "reference/hypothesis",
            "segmentations have unequal length",
        ));
    }
    if reference.is_empty() {
        return Err(NltkError::invalid_argument(
            "reference/hypothesis",
            "pk requires non-empty segmentations",
        ));
    }

    let window = match k {
        Some(w) => w,
        None => {
            let boundaries = reference.iter().filter(|x| *x == boundary).count().max(1);
            let derived = (reference.len() as f64 / (boundaries as f64 * 2.0)).round() as usize;
            derived.max(1).min(reference.len())
        }
    };

    if window == 0 {
        return Err(NltkError::invalid_argument(
            "k",
            "window width k must be at least 1",
        ));
    }
    if window > reference.len() {
        return Err(NltkError::invalid_argument(
            "k",
            "window width k must be smaller than or equal to segmentation length",
        ));
    }

    let mut ref_count = reference[..window]
        .iter()
        .filter(|x| *x == boundary)
        .count();
    let mut hyp_count = hypothesis[..window]
        .iter()
        .filter(|x| *x == boundary)
        .count();
    let windows = reference.len() - window + 1;
    let mut err = 0usize;

    for i in 0..windows {
        if i > 0 {
            if &reference[i + window - 1] == boundary {
                ref_count += 1;
            }
            if &reference[i - 1] == boundary {
                ref_count -= 1;
            }
            if &hypothesis[i + window - 1] == boundary {
                hyp_count += 1;
            }
            if &hypothesis[i - 1] == boundary {
                hyp_count -= 1;
            }
        }
        if (ref_count > 0) != (hyp_count > 0) {
            err += 1;
        }
    }

    Ok(err as f64 / windows as f64)
}

/// String convenience wrapper for [`pk`] over Unicode characters.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-65 — Provide pk_str convenience wrapper for string segmentations.
pub fn pk_str(reference: &str, hypothesis: &str, k: Option<usize>, boundary: char) -> Result<f64> {
    let c1: Vec<char> = reference.chars().collect();
    let c2: Vec<char> = hypothesis.chars().collect();
    pk(&c1, &c2, k, &boundary)
}

/// Compute the Generalized Hamming Distance (`ghd`) in pure Rust without `numpy`.
///
/// Rejects non-finite or negative cost parameters and inputs longer than [`MAX_GHD_INPUT_LEN`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-60 — Pure-Rust 2D Vec<f64> DP replacing numpy dependency with finite cost checks.
// DD:DQ-65 — Implement bounded ghd matching Bookstein et al. (2002) and upstream NLTK.
pub fn ghd<T: PartialEq>(
    reference: &[T],
    hypothesis: &[T],
    ins_cost: f64,
    del_cost: f64,
    shift_cost_coeff: f64,
    boundary: &T,
) -> Result<f64> {
    if !ins_cost.is_finite() || ins_cost < 0.0 {
        return Err(NltkError::invalid_argument(
            "ins_cost",
            "ghd ins_cost must be finite and non-negative",
        ));
    }
    if !del_cost.is_finite() || del_cost < 0.0 {
        return Err(NltkError::invalid_argument(
            "del_cost",
            "ghd del_cost must be finite and non-negative",
        ));
    }
    if !shift_cost_coeff.is_finite() || shift_cost_coeff < 0.0 {
        return Err(NltkError::invalid_argument(
            "shift_cost_coeff",
            "ghd shift_cost_coeff must be finite and non-negative",
        ));
    }
    if reference.len() > MAX_GHD_INPUT_LEN || hypothesis.len() > MAX_GHD_INPUT_LEN {
        return Err(NltkError::invalid_argument(
            "reference/hypothesis",
            format!("segmentation length exceeds MAX_GHD_INPUT_LEN ({MAX_GHD_INPUT_LEN})"),
        ));
    }

    let ref_idx: Vec<usize> = reference
        .iter()
        .enumerate()
        .filter_map(|(i, v)| if v == boundary { Some(i) } else { None })
        .collect();
    let hyp_idx: Vec<usize> = hypothesis
        .iter()
        .enumerate()
        .filter_map(|(i, v)| if v == boundary { Some(i) } else { None })
        .collect();

    let nref = ref_idx.len();
    let nhyp = hyp_idx.len();
    if nref == 0 && nhyp == 0 {
        return Ok(0.0);
    }
    if nref > 0 && nhyp == 0 {
        return Ok(nref as f64 * ins_cost);
    }
    if nref == 0 && nhyp > 0 {
        return Ok(nhyp as f64 * del_cost);
    }

    let rows = nhyp + 1;
    let cols = nref + 1;
    let mut mat = vec![0.0_f64; rows * cols];
    for (j, cell) in mat.iter_mut().enumerate().take(cols) {
        *cell = ins_cost * j as f64;
    }
    for i in 0..rows {
        mat[i * cols] = del_cost * i as f64;
    }

    for (i, &rowi) in hyp_idx.iter().enumerate() {
        for (j, &colj) in ref_idx.iter().enumerate() {
            let shift_cost = shift_cost_coeff * (rowi.abs_diff(colj) as f64) + mat[i * cols + j];
            let tcost = if rowi == colj {
                mat[i * cols + j]
            } else if rowi > colj {
                del_cost + mat[i * cols + (j + 1)]
            } else {
                ins_cost + mat[(i + 1) * cols + j]
            };
            mat[(i + 1) * cols + (j + 1)] = tcost.min(shift_cost);
        }
    }

    Ok(mat[nhyp * cols + nref])
}

/// String convenience wrapper for [`ghd`] over Unicode characters.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-65 — Provide ghd_str convenience wrapper for string segmentations.
pub fn ghd_str(
    reference: &str,
    hypothesis: &str,
    ins_cost: f64,
    del_cost: f64,
    shift_cost_coeff: f64,
    boundary: char,
) -> Result<f64> {
    let c1: Vec<char> = reference.chars().collect();
    let c2: Vec<char> = hypothesis.chars().collect();
    ghd(&c1, &c2, ins_cost, del_cost, shift_cost_coeff, &boundary)
}
