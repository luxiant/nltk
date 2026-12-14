//! Error analysis formatting for transformation-based learning (`error_list`).

use nltk_resf_infra::{NltkError, Result};

// DD:DQ-103 — Provide NLTK-compatible error_list analysis with UTF-8 safe context slicing.
/// Return human-readable strings summarizing every tagging mismatch between `train_sents`
/// (gold reference) and `test_sents` (predicted tags).
///
/// The first entry is the column header matching NLTK's `nltk.tbl.erroranalysis.error_list`.
/// Returns [`NltkError::InvalidArgument`] if the sentence counts or any sentence's token count
/// differ between `train_sents` and `test_sents`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn error_list(
    train_sents: &[Vec<(String, Option<String>)>],
    test_sents: &[Vec<(String, Option<String>)>],
) -> Result<Vec<String>> {
    if train_sents.len() != test_sents.len() {
        return Err(NltkError::invalid_argument(
            "test_sents",
            format!(
                "sentence count mismatch: gold has {}, test has {}",
                train_sents.len(),
                test_sents.len()
            ),
        ));
    }

    let hdr = format!(
        "{:>25} | {} | {}\n{}+{}+{}",
        "left context",
        center_text("word/test->gold", 22),
        "right context",
        "-".repeat(26),
        "-".repeat(24),
        "-".repeat(26),
    );
    let mut errors = vec![hdr];

    for (sent_idx, (train_sent, test_sent)) in train_sents.iter().zip(test_sents.iter()).enumerate()
    {
        if train_sent.len() != test_sent.len() {
            return Err(NltkError::invalid_argument(
                "test_sents",
                format!(
                    "token count mismatch at sentence {sent_idx}: gold has {}, test has {}",
                    train_sent.len(),
                    test_sent.len()
                ),
            ));
        }
        for (wordnum, (word, train_pos)) in train_sent.iter().enumerate() {
            let test_pos = &test_sent[wordnum].1;
            if train_pos != test_pos {
                let left_full = format_slice(&train_sent[..wordnum]);
                let right_full = format_slice(&train_sent[wordnum + 1..]);
                let left = tail_chars(&left_full, 25);
                let right = head_chars(&right_full, 25);
                let mid = format!(
                    "{word}/{}->{}",
                    opt_tag(test_pos.as_deref()),
                    opt_tag(train_pos.as_deref())
                );
                errors.push(format!("{left:>25} | {} | {right}", center_text(&mid, 22)));
            }
        }
    }

    Ok(errors)
}

fn opt_tag(tag: Option<&str>) -> &str {
    match tag {
        Some(t) => t,
        None => "None",
    }
}

fn format_slice(tokens: &[(String, Option<String>)]) -> String {
    tokens
        .iter()
        .map(|(w, t)| format!("{w}/{}", opt_tag(t.as_deref())))
        .collect::<Vec<_>>()
        .join(" ")
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_owned()
    } else {
        s.chars().skip(count - max_chars).collect()
    }
}

fn head_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn center_text(s: &str, width: usize) -> String {
    let len = s.chars().count();
    if len >= width {
        return s.to_owned();
    }
    let total_pad = width - len;
    // Match Python str.center(): extra space goes to the left when width is odd and len is even,
    // or to the right otherwise.
    let left_pad = if width % 2 == 1 && len.is_multiple_of(2) {
        total_pad.div_ceil(2)
    } else {
        total_pad / 2
    };
    let right_pad = total_pad - left_pad;
    format!("{}{s}{}", " ".repeat(left_pad), " ".repeat(right_pad))
}
