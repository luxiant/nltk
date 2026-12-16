//! Workspace governance, decision ledger verification, and CI task runner.

#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use regex::Regex;
use serde::Deserialize;

// DD:DQ-4 — Enforce schema_version == 1 for all five decision ledger registers.
const EXPECTED_SCHEMA_VERSION: u32 = 1;

const INVARIANTS_FILE: &str = "invariants.json";
const DECISIONS_FILE: &str = "decisions.json";
const DEFERRED_FILE: &str = "deferred.json";
const REJECTED_FILE: &str = "rejected.json";
const GLOSSARY_FILE: &str = "glossary.json";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RegisterFile<T> {
    schema_version: u32,
    entries: Vec<T>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InvariantEntry {
    id: String,
    #[allow(dead_code)]
    title: String,
    #[allow(dead_code)]
    statement: String,
    #[allow(dead_code)]
    rationale: String,
    introduced_in: String,
    #[allow(dead_code)]
    enforcement: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionEntry {
    id: String,
    #[allow(dead_code)]
    title: String,
    status: String,
    phase: String,
    #[allow(dead_code)]
    decision: String,
    #[allow(dead_code)]
    rationale: String,
    #[allow(dead_code)]
    affects: Vec<String>,
    #[allow(dead_code)]
    supersedes: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DeferredEntry {
    id: String,
    #[allow(dead_code)]
    title: String,
    status: String,
    close_reason: Option<String>,
    introduced_in: String,
    #[allow(dead_code)]
    reopen_condition: String,
    #[allow(dead_code)]
    description: String,
    #[allow(dead_code)]
    resolution_note: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RejectedEntry {
    id: String,
    #[allow(dead_code)]
    title: String,
    introduced_in: String,
    #[allow(dead_code)]
    proposal: String,
    #[allow(dead_code)]
    rationale: String,
    #[allow(dead_code)]
    alternative: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GlossaryEntry {
    id: String,
    #[allow(dead_code)]
    term: String,
    introduced_in: String,
    #[allow(dead_code)]
    definition: String,
    #[allow(dead_code)]
    notes: String,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct LedgerCounts {
    invariants: usize,
    decisions: usize,
    deferred: usize,
    rejected: usize,
    glossary: usize,
}

impl LedgerCounts {
    fn total(&self) -> usize {
        self.invariants + self.decisions + self.deferred + self.rejected + self.glossary
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CheckReport {
    counts: LedgerCounts,
    dd_marker_count: usize,
    public_doc_marker_leaks: usize,
    forbidden_pattern_count: usize,
    unsafe_keyword_count: usize,
    wildcard_reexport_count: usize,
    unimplemented_citation_count: usize,
    residual_entry_cards: usize,
}

struct CompiledPatterns {
    invariant_id: Regex,
    decision_id: Regex,
    deferred_id: Regex,
    rejected_id: Regex,
    glossary_id: Regex,
    phase: Regex,
    dd_marker: Regex,
    public_doc_dd: Regex,
    public_doc_dq: Regex,
    public_doc_deferred: Regex,
    unwrap_call: Regex,
    expect_call: Regex,
    panic_macro: Regex,
    todo_macro: Regex,
    unimplemented_macro: Regex,
    unsafe_kw: Regex,
    wildcard_reexport: Regex,
    unimplemented_variant: Regex,
    error_attr: Regex,
    http_dep_token: Regex,
}

impl CompiledPatterns {
    fn new() -> Result<Self, String> {
        let compile = |pat: &str| {
            Regex::new(pat)
                .map_err(|err| format!("failed to compile internal regex `{pat}`: {err}"))
        };
        Ok(Self {
            invariant_id: compile(r"^F-[1-9][0-9]*$")?,
            decision_id: compile(r"^DQ-[1-9][0-9]*$")?,
            deferred_id: compile(r"^O-[1-9][0-9]*$")?,
            rejected_id: compile(r"^rej:[a-z0-9]+(-[a-z0-9]+)*$")?,
            glossary_id: compile(r"^term:[a-z0-9]+(-[a-z0-9]+)*$")?,
            phase: compile(r"^[a-z]+-[1-9][0-9]*$")?,
            dd_marker: compile(r"//\s*DD:([A-Za-z0-9:_-]+)")?,
            // DD:DQ-160 — Detect internal ledger markers in public docs while avoiding ISO-8859-* and YYYY-MM-DD: false positives.
            public_doc_dd: compile(r"(?:^|[^A-Za-z0-9_-])DD:")?,
            public_doc_dq: compile(r"\bDQ-[1-9][0-9]*\b")?,
            public_doc_deferred: compile(r"\bO-[1-9][0-9]*\b")?,
            unwrap_call: compile(r"\.\s*unwrap\s*\(\s*\)")?,
            expect_call: compile(r"\.\s*expect\s*\(")?,
            panic_macro: compile(r"\bpanic!\s*[\(\[\{]")?,
            todo_macro: compile(r"\btodo!\s*[\(\[\{]")?,
            unimplemented_macro: compile(r"\bunimplemented!\s*[\(\[\{]")?,
            unsafe_kw: compile(r"\bunsafe\b")?,
            wildcard_reexport: compile(r"\bpub\s+use\b[^;]*::\s*\*\s*;")?,
            unimplemented_variant: compile(
                r#"Unimplemented\s*\{[^}]*deferred_id\s*:\s*"([^"]+)""#,
            )?,
            error_attr: compile(r#"#\[error\(([^)]*)\)\]"#)?,
            http_dep_token: compile(r"\b(?:ureq|rustls)\b")?,
        })
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        eprintln!("Usage: cargo xtask <check-ledger|ci>");
        return ExitCode::FAILURE;
    };

    let root = match workspace_root() {
        Ok(path) => path,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let result = match cmd {
        // DD:DQ-6 — Provide check-ledger and ci governance subcommands.
        "check-ledger" => run_check_ledger(&root).map(print_report),
        "ci" => run_ci(&root),
        other => Err(format!(
            "unknown xtask subcommand `{other}` (expected `check-ledger` or `ci`)"
        )),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn workspace_root() -> Result<PathBuf, String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "could not determine workspace root from CARGO_MANIFEST_DIR".to_string())
}

// DD:DQ-6 — Execute the mandatory CI gates in sequence.
// DD:DQ-155 — Verify both default feature-free builds (-p nltk-infra -p nltk) and full workspace builds.
// DD:DQ-158 — Target the renamed nltk-resf-infra and nltk-resf packages in default-build CI checks.
// DD:DQ-160 — Extend cargo xtask ci to 6 stages including bidirectional doc-tests and default cargo tree HTTP isolation.
fn run_ci(root: &Path) -> Result<(), String> {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());

    println!("=== [1/6] cargo fmt --all -- --check ===");
    run_step(root, &cargo, &["fmt", "--all", "--", "--check"], None)?;

    println!(
        "=== [2/6a] cargo clippy -p nltk-resf-infra -p nltk-resf --all-targets -- -D warnings (default, http off) ==="
    );
    run_step(
        root,
        &cargo,
        &[
            "clippy",
            "-p",
            "nltk-resf-infra",
            "-p",
            "nltk-resf",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
        None,
    )?;

    println!("=== [2/6b] cargo clippy --workspace --all-targets -- -D warnings (http on) ===");
    run_step(
        root,
        &cargo,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
        None,
    )?;

    println!("=== [3/6a] cargo test -p nltk-resf-infra -p nltk-resf (default, http off) ===");
    run_step(
        root,
        &cargo,
        &["test", "-p", "nltk-resf-infra", "-p", "nltk-resf"],
        None,
    )?;

    println!("=== [3/6b] cargo test --workspace (http on) ===");
    run_step(root, &cargo, &["test", "--workspace"], None)?;

    println!("=== [4/6a] cargo test --doc -p nltk-resf-infra -p nltk-resf (default, http off) ===");
    run_step(
        root,
        &cargo,
        &["test", "--doc", "-p", "nltk-resf-infra", "-p", "nltk-resf"],
        None,
    )?;

    println!("=== [4/6b] cargo test --doc --workspace (http on) ===");
    run_step(root, &cargo, &["test", "--doc", "--workspace"], None)?;

    println!(
        "=== [5/6a] RUSTDOCFLAGS=\"-D warnings\" cargo doc -p nltk-resf-infra -p nltk-resf --no-deps (default, http off) ==="
    );
    run_step(
        root,
        &cargo,
        &[
            "doc",
            "-p",
            "nltk-resf-infra",
            "-p",
            "nltk-resf",
            "--no-deps",
        ],
        Some(("RUSTDOCFLAGS", "-D warnings")),
    )?;

    println!(
        "=== [5/6b] RUSTDOCFLAGS=\"-D warnings\" cargo doc --workspace --no-deps (http on) ==="
    );
    run_step(
        root,
        &cargo,
        &["doc", "--workspace", "--no-deps"],
        Some(("RUSTDOCFLAGS", "-D warnings")),
    )?;

    println!("=== [6/6a] cargo xtask check-ledger ===");
    let report = run_check_ledger(root)?;
    print_report(report);

    println!(
        "=== [6/6b] cargo tree default dependency isolation (nltk-resf-infra, nltk-resf: ureq=0, rustls=0) ==="
    );
    check_default_dependency_isolation(root, &cargo)?;
    Ok(())
}

// DD:DQ-160 — Enforce zero ureq and rustls dependencies in default feature-free builds.
fn check_default_dependency_isolation(root: &Path, cargo: &str) -> Result<(), String> {
    let patterns = CompiledPatterns::new()?;
    for pkg in ["nltk-resf-infra", "nltk-resf"] {
        let output = Command::new(cargo)
            .current_dir(root)
            .args(["tree", "-p", pkg, "-e", "normal"])
            .output()
            .map_err(|err| format!("failed to spawn `{cargo} tree -p {pkg} -e normal`: {err}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "command `{cargo} tree -p {pkg} -e normal` exited with status {}: {stderr}",
                output.status
            ));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        verify_tree_excludes_http_deps(pkg, &stdout, &patterns)?;
    }
    println!(
        "Default dependency tree isolation: PASS (nltk-resf-infra, nltk-resf: ureq=0, rustls=0)"
    );
    Ok(())
}

fn verify_tree_excludes_http_deps(
    pkg: &str,
    tree_output: &str,
    patterns: &CompiledPatterns,
) -> Result<(), String> {
    let mut violations = Vec::new();
    for (idx, line) in tree_output.lines().enumerate() {
        if let Some(m) = patterns.http_dep_token.find(line) {
            violations.push(format!(
                "{pkg} default normal tree line {} contains forbidden HTTP/TLS dependency `{}`: {}",
                idx + 1,
                m.as_str(),
                line.trim()
            ));
        }
    }
    if !violations.is_empty() {
        return Err(format!(
            "default dependency isolation failed for `{pkg}` ({} violation(s)):\n  - {}",
            violations.len(),
            violations.join("\n  - ")
        ));
    }
    Ok(())
}

fn run_step(
    root: &Path,
    program: &str,
    args: &[&str],
    extra_env: Option<(&str, &str)>,
) -> Result<(), String> {
    let mut cmd = Command::new(program);
    cmd.current_dir(root).args(args);
    if let Some((key, val)) = extra_env {
        cmd.env(key, val);
    }
    let status = cmd
        .status()
        .map_err(|err| format!("failed to spawn `{program} {}`: {err}", args.join(" ")))?;
    if !status.success() {
        return Err(format!(
            "command `{program} {}` exited with status {status}",
            args.join(" ")
        ));
    }
    Ok(())
}

fn print_report(report: CheckReport) {
    println!("Decision ledger check: PASS");
    println!(
        "  Ledger entries: total={} (invariants={}, decisions={}, deferred={}, rejected={}, glossary={})",
        report.counts.total(),
        report.counts.invariants,
        report.counts.decisions,
        report.counts.deferred,
        report.counts.rejected,
        report.counts.glossary,
    );
    println!("  DD markers verified: {}", report.dd_marker_count);
    println!(
        "  Public doc internal marker leaks: {}",
        report.public_doc_marker_leaks
    );
    println!(
        "  Production forbidden patterns: {}",
        report.forbidden_pattern_count
    );
    println!(
        "  Production unsafe keywords: {}",
        report.unsafe_keyword_count
    );
    println!(
        "  Facade wildcard re-exports: {}",
        report.wildcard_reexport_count
    );
    println!(
        "  Unimplemented deferred_id citations verified: {}",
        report.unimplemented_citation_count
    );
    println!(
        "  Residual ENTRY_CARD_*.json files: {}",
        report.residual_entry_cards
    );
}

// DD:DQ-6 — Implement the six-part decision ledger and code governance audit.
fn run_check_ledger(root: &Path) -> Result<CheckReport, String> {
    let patterns = CompiledPatterns::new()?;
    let mut errors = Vec::new();

    // Check 1: Validate all five decision ledger JSON files.
    let (counts, all_ids, deferred_ids) =
        validate_ledger_files(&root.join("docs/decisions"), &patterns, &mut errors);

    // Collect Rust files deterministically across workspace scopes.
    let all_rs_files = collect_workspace_rust_files(root);
    let prod_rs_files = collect_production_rust_files(root);

    // Check 2: Verify every // DD:<ID> marker exists, forbid DD: inside Display/error strings,
    // and enforce zero internal ledger markers inside public Rustdoc comments and public Markdown.
    let dd_marker_count =
        check_dd_markers_and_display(root, &all_rs_files, &all_ids, &patterns, &mut errors);
    let public_doc_marker_leaks =
        check_public_doc_internal_markers(root, &prod_rs_files, &patterns, &mut errors);

    // Check 3: Verify 0 forbidden patterns and 0 unsafe keywords in production code.
    let (forbidden_pattern_count, unsafe_keyword_count) =
        check_production_patterns(root, &prod_rs_files, &patterns, &mut errors);

    // Check 4: Verify #![deny(unsafe_code)] on all crate roots and 0 wildcard re-exports in src/lib.rs.
    let wildcard_reexport_count = check_crate_roots_and_facade(root, &patterns, &mut errors);

    // Check 5: Verify every production Unimplemented { deferred_id: "..." } exists in deferred.json.
    let unimplemented_citation_count =
        check_unimplemented_citations(root, &prod_rs_files, &deferred_ids, &patterns, &mut errors);

    // Check 6: Verify no unmerged ENTRY_CARD_*.json files remain in workspace root.
    let residual_entry_cards = check_residual_entry_cards(root, &mut errors);

    if !errors.is_empty() {
        let mut message = format!("check-ledger failed with {} violation(s):\n", errors.len());
        for err in &errors {
            message.push_str("  - ");
            message.push_str(err);
            message.push('\n');
        }
        return Err(message);
    }

    Ok(CheckReport {
        counts,
        dd_marker_count,
        public_doc_marker_leaks,
        forbidden_pattern_count,
        unsafe_keyword_count,
        wildcard_reexport_count,
        unimplemented_citation_count,
        residual_entry_cards,
    })
}

fn validate_ledger_files(
    decisions_dir: &Path,
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> (LedgerCounts, BTreeSet<String>, BTreeSet<String>) {
    let mut counts = LedgerCounts::default();
    let mut all_ids = BTreeSet::new();
    let mut deferred_ids = BTreeSet::new();

    // DD:DQ-5 — Deserialize decision ledger registers with serde and serde_json.
    if let Some(reg) = load_register::<InvariantEntry>(&decisions_dir.join(INVARIANTS_FILE), errors)
    {
        counts.invariants = reg.entries.len();
        for entry in reg.entries {
            check_id_and_phase(
                INVARIANTS_FILE,
                &entry.id,
                &patterns.invariant_id,
                "introduced_in",
                &entry.introduced_in,
                &patterns.phase,
                &mut all_ids,
                errors,
            );
        }
    }

    if let Some(reg) = load_register::<DecisionEntry>(&decisions_dir.join(DECISIONS_FILE), errors) {
        counts.decisions = reg.entries.len();
        for entry in reg.entries {
            check_id_and_phase(
                DECISIONS_FILE,
                &entry.id,
                &patterns.decision_id,
                "phase",
                &entry.phase,
                &patterns.phase,
                &mut all_ids,
                errors,
            );
            if entry.status != "active" && entry.status != "superseded" {
                errors.push(format!(
                    "{DECISIONS_FILE} ({}): invalid status `{}` (expected `active` or `superseded`)",
                    entry.id, entry.status
                ));
            }
        }
    }

    if let Some(reg) = load_register::<DeferredEntry>(&decisions_dir.join(DEFERRED_FILE), errors) {
        counts.deferred = reg.entries.len();
        for entry in reg.entries {
            check_id_and_phase(
                DEFERRED_FILE,
                &entry.id,
                &patterns.deferred_id,
                "introduced_in",
                &entry.introduced_in,
                &patterns.phase,
                &mut all_ids,
                errors,
            );
            deferred_ids.insert(entry.id.clone());
            match entry.status.as_str() {
                "살아 있음" | "발화" => {
                    if entry.close_reason.is_some() {
                        errors.push(format!(
                            "{DEFERRED_FILE} ({}): status `{}` requires close_reason to be null",
                            entry.id, entry.status
                        ));
                    }
                }
                "닫힘" => match entry.close_reason.as_deref() {
                    Some("소비" | "해소" | "철회" | "기각") => {}
                    Some(other) => {
                        errors.push(format!(
                            "{DEFERRED_FILE} ({}): invalid close_reason `{other}`",
                            entry.id
                        ));
                    }
                    None => {
                        errors.push(format!(
                            "{DEFERRED_FILE} ({}): status `닫힘` requires non-null close_reason",
                            entry.id
                        ));
                    }
                },
                other => {
                    errors.push(format!(
                        "{DEFERRED_FILE} ({}): invalid deferred status `{other}`",
                        entry.id
                    ));
                }
            }
        }
    }

    if let Some(reg) = load_register::<RejectedEntry>(&decisions_dir.join(REJECTED_FILE), errors) {
        counts.rejected = reg.entries.len();
        for entry in reg.entries {
            check_id_and_phase(
                REJECTED_FILE,
                &entry.id,
                &patterns.rejected_id,
                "introduced_in",
                &entry.introduced_in,
                &patterns.phase,
                &mut all_ids,
                errors,
            );
        }
    }

    if let Some(reg) = load_register::<GlossaryEntry>(&decisions_dir.join(GLOSSARY_FILE), errors) {
        counts.glossary = reg.entries.len();
        for entry in reg.entries {
            check_id_and_phase(
                GLOSSARY_FILE,
                &entry.id,
                &patterns.glossary_id,
                "introduced_in",
                &entry.introduced_in,
                &patterns.phase,
                &mut all_ids,
                errors,
            );
        }
    }

    (counts, all_ids, deferred_ids)
}

fn load_register<T: for<'de> Deserialize<'de>>(
    path: &Path,
    errors: &mut Vec<String>,
) -> Option<RegisterFile<T>> {
    let raw = match fs::read_to_string(path) {
        Ok(content) => content,
        Err(err) => {
            errors.push(format!("failed to read `{}`: {err}", path.display()));
            return None;
        }
    };
    let parsed: RegisterFile<T> = match serde_json::from_str(&raw) {
        Ok(val) => val,
        Err(err) => {
            errors.push(format!(
                "failed to deserialize `{}` against SPEC schema: {err}",
                path.display()
            ));
            return None;
        }
    };
    if parsed.schema_version != EXPECTED_SCHEMA_VERSION {
        errors.push(format!(
            "`{}` has schema_version {} (expected {EXPECTED_SCHEMA_VERSION})",
            path.display(),
            parsed.schema_version
        ));
    }
    Some(parsed)
}

#[allow(clippy::too_many_arguments)]
fn check_id_and_phase(
    file_name: &str,
    id: &str,
    id_regex: &Regex,
    phase_field: &str,
    phase_value: &str,
    phase_regex: &Regex,
    all_ids: &mut BTreeSet<String>,
    errors: &mut Vec<String>,
) {
    if !id_regex.is_match(id) {
        errors.push(format!(
            "{file_name}: id `{id}` does not match required pattern `{}`",
            id_regex.as_str()
        ));
    }
    if !all_ids.insert(id.to_string()) {
        errors.push(format!("{file_name}: duplicate global id `{id}`"));
    }
    if !phase_regex.is_match(phase_value) {
        errors.push(format!(
            "{file_name} ({id}): field `{phase_field}` value `{phase_value}` does not match absolute phase pattern"
        ));
    }
}

fn collect_workspace_rust_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_rs_recursive(&root.join("src"), &mut files);
    collect_rs_recursive(&root.join("tests"), &mut files);
    collect_rs_recursive(&root.join("xtask/src"), &mut files);

    let crates_dir = root.join("crates");
    if let Ok(entries) = fs::read_dir(&crates_dir) {
        let mut crate_dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        crate_dirs.sort();
        for crate_dir in crate_dirs {
            collect_rs_recursive(&crate_dir.join("src"), &mut files);
            collect_rs_recursive(&crate_dir.join("tests"), &mut files);
        }
    }

    files.sort();
    files
}

fn collect_production_rust_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_rs_recursive(&root.join("src"), &mut files);

    let crates_dir = root.join("crates");
    if let Ok(entries) = fs::read_dir(&crates_dir) {
        let mut crate_dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        crate_dirs.sort();
        for crate_dir in crate_dirs {
            collect_rs_recursive(&crate_dir.join("src"), &mut files);
        }
    }

    files.sort();
    files
}

fn collect_rs_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_rs_recursive(&path, out);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn check_dd_markers_and_display(
    root: &Path,
    files: &[PathBuf],
    all_ids: &BTreeSet<String>,
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> usize {
    let mut dd_count = 0usize;

    for path in files {
        let rel = display_rel(root, path);
        let content = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) => {
                errors.push(format!("failed to read `{rel}`: {err}"));
                continue;
            }
        };

        let sanitized = sanitize_rust_lines(&content);
        let test_mask = compute_cfg_test_mask(&sanitized);

        // Extract // DD:<ID> comments from comment portions of lines (skipping string literals).
        for (idx, line) in content.lines().enumerate() {
            if let Some(comment) = extract_line_comment(line) {
                for cap in patterns.dd_marker.captures_iter(comment) {
                    if let Some(id_match) = cap.get(1) {
                        let id = id_match.as_str();
                        dd_count += 1;
                        if !all_ids.contains(id) {
                            errors.push(format!(
                                "{rel}:{}: unknown DD marker `{id}` not present in decision ledger",
                                idx + 1
                            ));
                        }
                    }
                }
            }
        }

        // Forbid DD: inside Display implementations and #[error(...)] strings (outside #[cfg(test)]).
        check_display_and_error_strings(&rel, &content, &sanitized, &test_mask, patterns, errors);
    }

    dd_count
}

fn check_display_and_error_strings(
    rel: &str,
    content: &str,
    sanitized: &[String],
    test_mask: &[bool],
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) {
    let raw_lines: Vec<&str> = content.lines().collect();
    let mut in_display_impl = false;
    let mut pending_display_impl = false;
    let mut brace_depth: usize = 0;

    for (idx, san_line) in sanitized.iter().enumerate() {
        if test_mask.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let raw_line = raw_lines.get(idx).copied().unwrap_or("");

        // Check #[error("...")] attribute strings.
        for cap in patterns.error_attr.captures_iter(raw_line) {
            if let Some(inner) = cap.get(1)
                && inner.as_str().contains("DD:")
            {
                errors.push(format!(
                    "{rel}:{}: #[error(...)] string must not contain `DD:` marker",
                    idx + 1
                ));
            }
        }

        if !in_display_impl && is_display_impl_header(san_line) {
            pending_display_impl = true;
        }

        if pending_display_impl || in_display_impl {
            let opens = san_line.chars().filter(|&c| c == '{').count();
            let closes = san_line.chars().filter(|&c| c == '}').count();
            if pending_display_impl && opens > 0 {
                in_display_impl = true;
                pending_display_impl = false;
            }
            if in_display_impl {
                for literal in extract_string_literals(raw_line) {
                    if literal.contains("DD:") {
                        errors.push(format!(
                            "{rel}:{}: Display implementation string must not contain `DD:` marker",
                            idx + 1
                        ));
                    }
                }
                brace_depth = brace_depth.saturating_add(opens).saturating_sub(closes);
                if brace_depth == 0 {
                    in_display_impl = false;
                }
            }
        }
    }
}

fn is_display_impl_header(san_line: &str) -> bool {
    let trimmed = san_line.trim();
    if !trimmed.starts_with("impl") {
        return false;
    }
    trimmed.contains("Display for ") || trimmed.contains("Display for\t")
}

// DD:DQ-160 — Reject internal ledger markers (DD:, DQ-<n>, O-<n>) in public Rustdoc and public Markdown.
fn check_public_doc_internal_markers(
    root: &Path,
    prod_files: &[PathBuf],
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> usize {
    let mut leaks = 0usize;

    for path in prod_files {
        let rel = display_rel(root, path);
        let content = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) => {
                errors.push(format!("failed to read `{rel}`: {err}"));
                continue;
            }
        };
        leaks += scan_rust_public_doc_markers(&rel, &content, patterns, errors);
    }

    for path in collect_public_markdown_files(root) {
        let rel = display_rel(root, &path);
        let content = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) => {
                errors.push(format!("failed to read `{rel}`: {err}"));
                continue;
            }
        };
        leaks += scan_markdown_internal_markers(&rel, &content, patterns, errors);
    }

    leaks
}

fn collect_public_markdown_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for top in ["README.md", "CHANGELOG.md", "CONTRIBUTING.md"] {
        let p = root.join(top);
        if p.is_file() {
            files.push(p);
        }
    }

    let crates_dir = root.join("crates");
    if let Ok(entries) = fs::read_dir(&crates_dir) {
        let mut crate_dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        crate_dirs.sort();
        for crate_dir in crate_dirs {
            let readme = crate_dir.join("README.md");
            if readme.is_file() {
                files.push(readme);
            }
        }
    }

    collect_md_recursive(&root.join("docs/guides"), &mut files);
    collect_md_recursive(&root.join("docs/reference"), &mut files);

    files.sort();
    files
}

fn collect_md_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_md_recursive(&path, out);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("md") {
            out.push(path);
        }
    }
}

fn scan_rust_public_doc_markers(
    rel: &str,
    content: &str,
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> usize {
    let sanitized = sanitize_rust_lines(content);
    let test_mask = compute_cfg_test_mask(&sanitized);
    let mut leaks = 0usize;

    for (idx, line) in content.lines().enumerate() {
        if test_mask.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let trimmed = line.trim_start();
        let doc_body = if let Some(rest) = trimmed.strip_prefix("//!") {
            rest
        } else if trimmed.starts_with("///") && !trimmed.starts_with("////") {
            &trimmed[3..]
        } else {
            continue;
        };

        leaks += scan_line_for_internal_markers(
            rel,
            idx + 1,
            "public doc comment",
            doc_body,
            patterns,
            errors,
        );
    }

    leaks
}

fn scan_markdown_internal_markers(
    rel: &str,
    content: &str,
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> usize {
    let mut leaks = 0usize;
    for (idx, line) in content.lines().enumerate() {
        leaks += scan_line_for_internal_markers(
            rel,
            idx + 1,
            "public markdown document",
            line,
            patterns,
            errors,
        );
    }
    leaks
}

fn scan_line_for_internal_markers(
    rel: &str,
    line_no: usize,
    kind: &str,
    text: &str,
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> usize {
    let mut count = 0usize;
    for m in patterns.public_doc_dd.find_iter(text) {
        count += 1;
        errors.push(format!(
            "{rel}:{line_no}: {kind} must not contain internal marker `{}`",
            m.as_str().trim()
        ));
    }
    for m in patterns.public_doc_dq.find_iter(text) {
        count += 1;
        errors.push(format!(
            "{rel}:{line_no}: {kind} must not contain internal marker `{}`",
            m.as_str()
        ));
    }
    for m in patterns.public_doc_deferred.find_iter(text) {
        count += 1;
        errors.push(format!(
            "{rel}:{line_no}: {kind} must not contain internal marker `{}`",
            m.as_str()
        ));
    }
    count
}

// DD:F-3 — Enforce zero forbidden panic/unwrap/unsafe patterns in production code.
fn check_production_patterns(
    root: &Path,
    prod_files: &[PathBuf],
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> (usize, usize) {
    let mut forbidden_count = 0usize;
    let mut unsafe_count = 0usize;

    for path in prod_files {
        let rel = display_rel(root, path);
        let content = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) => {
                errors.push(format!("failed to read `{rel}`: {err}"));
                continue;
            }
        };

        let (f_count, u_count) = scan_production_source(&rel, &content, patterns, errors);
        forbidden_count += f_count;
        unsafe_count += u_count;
    }

    (forbidden_count, unsafe_count)
}

fn scan_production_source(
    rel: &str,
    content: &str,
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> (usize, usize) {
    let raw_lines: Vec<&str> = content.lines().collect();
    let sanitized = sanitize_rust_lines(content);
    let test_mask = compute_cfg_test_mask(&sanitized);

    let mut forbidden_count = 0usize;
    let mut unsafe_count = 0usize;

    for (idx, san_line) in sanitized.iter().enumerate() {
        if test_mask.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let line_no = idx + 1;

        if patterns.unwrap_call.is_match(san_line) {
            forbidden_count += 1;
            errors.push(format!(
                "{rel}:{line_no}: forbidden `.unwrap()` in production code"
            ));
        }

        if patterns.expect_call.is_match(san_line)
            && !preceding_non_blank_has_invariant(&raw_lines, idx)
        {
            forbidden_count += 1;
            errors.push(format!(
                "{rel}:{line_no}: `.expect(` in production code requires `// INVARIANT:` on immediately preceding non-blank line"
            ));
        }

        if patterns.panic_macro.is_match(san_line) {
            forbidden_count += 1;
            errors.push(format!(
                "{rel}:{line_no}: forbidden `panic!` in production code"
            ));
        }

        if patterns.todo_macro.is_match(san_line) {
            forbidden_count += 1;
            errors.push(format!(
                "{rel}:{line_no}: forbidden `todo!` in production code"
            ));
        }

        if patterns.unimplemented_macro.is_match(san_line) {
            forbidden_count += 1;
            errors.push(format!(
                "{rel}:{line_no}: forbidden `unimplemented!` in production code"
            ));
        }

        if patterns.unsafe_kw.is_match(san_line) {
            unsafe_count += 1;
            forbidden_count += 1;
            errors.push(format!(
                "{rel}:{line_no}: forbidden `unsafe` keyword in production code"
            ));
        }
    }

    (forbidden_count, unsafe_count)
}

fn preceding_non_blank_has_invariant(raw_lines: &[&str], idx: usize) -> bool {
    let mut cursor = idx;
    while cursor > 0 {
        cursor -= 1;
        let trimmed = raw_lines[cursor].trim();
        if trimmed.is_empty() {
            continue;
        }
        return trimmed.contains("// INVARIANT:");
    }
    false
}

// DD:F-1 — Enforce explicit facade re-exports with zero wildcard re-exports.
// DD:rej:wildcard-reexport — Reject pub use ...::*; in the top-level nltk facade.
fn check_crate_roots_and_facade(
    root: &Path,
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> usize {
    let mut crate_roots = vec![root.join("src/lib.rs"), root.join("xtask/src/main.rs")];

    let crates_dir = root.join("crates");
    if let Ok(entries) = fs::read_dir(&crates_dir) {
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        for dir in dirs {
            let lib_rs = dir.join("src/lib.rs");
            if lib_rs.exists() {
                crate_roots.push(lib_rs);
            }
            // DD:DQ-152 — Enforce #![deny(unsafe_code)] on binary crate roots under crates/*/src/main.rs.
            let main_rs = dir.join("src/main.rs");
            if main_rs.exists() {
                crate_roots.push(main_rs);
            }
        }
    }

    for crate_root in crate_roots {
        let rel = display_rel(root, &crate_root);
        let content = match fs::read_to_string(&crate_root) {
            Ok(text) => text,
            Err(err) => {
                errors.push(format!("missing crate root `{rel}`: {err}"));
                continue;
            }
        };
        let sanitized = sanitize_rust_lines(&content);
        let has_deny_unsafe = sanitized
            .iter()
            .any(|line| line.replace(' ', "").contains("#![deny(unsafe_code)]"));
        if !has_deny_unsafe {
            errors.push(format!(
                "{rel}: crate root must declare `#![deny(unsafe_code)]`"
            ));
        }
    }

    // Check top-level facade src/lib.rs for wildcard re-exports.
    let facade_path = root.join("src/lib.rs");
    let Ok(facade_content) = fs::read_to_string(&facade_path) else {
        return 0;
    };
    scan_facade_wildcards("src/lib.rs", &facade_content, patterns, errors)
}

fn scan_facade_wildcards(
    rel: &str,
    content: &str,
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> usize {
    let sanitized = sanitize_rust_lines(content);
    let test_mask = compute_cfg_test_mask(&sanitized);
    let prod_code: String = sanitized
        .iter()
        .enumerate()
        .filter(|(idx, _)| !test_mask.get(*idx).copied().unwrap_or(false))
        .map(|(_, line)| line.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    let mut wildcard_count = 0usize;
    for m in patterns.wildcard_reexport.find_iter(&prod_code) {
        wildcard_count += 1;
        errors.push(format!(
            "{rel}: forbidden wildcard re-export `{}` in top-level facade",
            m.as_str().trim()
        ));
    }
    wildcard_count
}

fn check_unimplemented_citations(
    root: &Path,
    prod_files: &[PathBuf],
    deferred_ids: &BTreeSet<String>,
    patterns: &CompiledPatterns,
    errors: &mut Vec<String>,
) -> usize {
    let mut citation_count = 0usize;

    for path in prod_files {
        let rel = display_rel(root, path);
        let Ok(content) = fs::read_to_string(path) else {
            continue;
        };
        let sanitized = sanitize_rust_lines(&content);
        let test_mask = compute_cfg_test_mask(&sanitized);
        let raw_prod: String = content
            .lines()
            .enumerate()
            .filter(|(idx, _)| !test_mask.get(*idx).copied().unwrap_or(false))
            .map(|(_, line)| line)
            .collect::<Vec<_>>()
            .join("\n");

        for cap in patterns.unimplemented_variant.captures_iter(&raw_prod) {
            if let Some(id_match) = cap.get(1) {
                let id = id_match.as_str();
                citation_count += 1;
                if !deferred_ids.contains(id) {
                    errors.push(format!(
                        "{rel}: Unimplemented deferred_id `{id}` is not present in docs/decisions/deferred.json"
                    ));
                }
            }
        }
    }

    citation_count
}

fn check_residual_entry_cards(root: &Path, errors: &mut Vec<String>) -> usize {
    let Ok(entries) = fs::read_dir(root) else {
        return 0;
    };
    let mut count = 0usize;
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();

    for name in names {
        if name.starts_with("ENTRY_CARD_") && name.ends_with(".json") {
            count += 1;
            errors.push(format!(
                "unmerged entry card `{name}` remains in workspace root"
            ));
        }
    }
    count
}

fn display_rel(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string()
        .replace('\\', "/")
}

/// Strip comments and string/char literals from Rust source, preserving line boundaries.
fn sanitize_rust_lines(source: &str) -> Vec<String> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    let mut block_comment_depth = 0usize;

    while i < len {
        if block_comment_depth > 0 {
            if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_comment_depth += 1;
                out.push_str("  ");
                i += 2;
            } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_comment_depth -= 1;
                out.push_str("  ");
                i += 2;
            } else if bytes[i] == b'\n' {
                out.push('\n');
                i += 1;
            } else {
                out.push(' ');
                i += 1;
            }
            continue;
        }

        // Line comment.
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                out.push(' ');
                i += 1;
            }
            continue;
        }

        // Block comment start.
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_comment_depth = 1;
            out.push_str("  ");
            i += 2;
            continue;
        }

        // Raw string literal: r"...", r#"..."#, br"...", br#"..."#, cr"...", cr#"..."#.
        if let Some((prefix_len, hashes)) = detect_raw_string_start(bytes, i) {
            for _ in 0..prefix_len {
                out.push(' ');
            }
            i += prefix_len;
            while i < len {
                if bytes[i] == b'"' && has_n_hashes(bytes, i + 1, hashes) {
                    out.push(' ');
                    for _ in 0..hashes {
                        out.push(' ');
                    }
                    i += 1 + hashes;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i += 1;
            }
            continue;
        }

        // Standard string literal (or byte/c-string).
        if bytes[i] == b'"' {
            out.push(' ');
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    if bytes[i + 1] == b'\n' {
                        out.push(' ');
                        out.push('\n');
                    } else {
                        out.push_str("  ");
                    }
                    i += 2;
                } else if bytes[i] == b'"' {
                    out.push(' ');
                    i += 1;
                    break;
                } else if bytes[i] == b'\n' {
                    out.push('\n');
                    i += 1;
                } else {
                    out.push(' ');
                    i += 1;
                }
            }
            continue;
        }

        // Character literal vs lifetime.
        if bytes[i] == b'\''
            && let Some(char_lit_len) = detect_char_literal_len(bytes, i)
        {
            for _ in 0..char_lit_len {
                out.push(' ');
            }
            i += char_lit_len;
            continue;
        }

        // Copy UTF-8 character verbatim.
        if let Some(ch) = source[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    out.lines().map(ToString::to_string).collect()
}

fn detect_raw_string_start(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    let len = bytes.len();
    let r_pos = if bytes[i] == b'r' {
        i
    } else if (bytes[i] == b'b' || bytes[i] == b'c') && i + 1 < len && bytes[i + 1] == b'r' {
        i + 1
    } else {
        return None;
    };
    // Ensure preceding byte is not part of an identifier (e.g., `for` or `str`).
    if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
        return None;
    }
    let mut j = r_pos + 1;
    let mut hashes = 0usize;
    while j < len && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j < len && bytes[j] == b'"' {
        Some(((j + 1) - i, hashes))
    } else {
        None
    }
}

fn has_n_hashes(bytes: &[u8], start: usize, count: usize) -> bool {
    if start + count > bytes.len() {
        return false;
    }
    bytes[start..start + count].iter().all(|&b| b == b'#')
}

fn detect_char_literal_len(bytes: &[u8], start: usize) -> Option<usize> {
    let len = bytes.len();
    if start + 2 >= len {
        return None;
    }
    if bytes[start + 1] == b'\\' {
        // Escaped character literal like '\n', '\'', '\x7f', '\u{1234}'.
        let mut j = start + 2;
        while j < len && bytes[j] != b'\n' {
            if bytes[j] == b'\'' {
                return Some(j + 1 - start);
            }
            j += 1;
        }
        return None;
    }
    // Single non-escape character followed immediately by closing quote.
    let rest = std::str::from_utf8(&bytes[start + 1..]).ok()?;
    let ch = rest.chars().next()?;
    let after = start + 1 + ch.len_utf8();
    if after < len && bytes[after] == b'\'' {
        Some(after + 1 - start)
    } else {
        None
    }
}

/// Mark lines belonging to `#[cfg(test)]` blocks so production-only audits skip them.
fn compute_cfg_test_mask(sanitized: &[String]) -> Vec<bool> {
    let mut mask = vec![false; sanitized.len()];
    let mut pending_test = false;
    let mut in_test = false;
    let mut brace_depth = 0usize;

    for (idx, line) in sanitized.iter().enumerate() {
        let compact: String = line.chars().filter(|c| !c.is_whitespace()).collect();
        if !in_test && compact.contains("#[cfg(test)]") {
            pending_test = true;
            mask[idx] = true;
            // Check if the opening brace is on the same line.
            let opens = line.chars().filter(|&c| c == '{').count();
            let closes = line.chars().filter(|&c| c == '}').count();
            if opens > 0 {
                in_test = true;
                pending_test = false;
                brace_depth = opens.saturating_sub(closes);
                if brace_depth == 0 {
                    in_test = false;
                }
            } else if compact.ends_with(';') {
                pending_test = false;
            }
            continue;
        }

        if pending_test {
            mask[idx] = true;
            let opens = line.chars().filter(|&c| c == '{').count();
            let closes = line.chars().filter(|&c| c == '}').count();
            if opens > 0 {
                in_test = true;
                pending_test = false;
                brace_depth = opens.saturating_sub(closes);
                if brace_depth == 0 {
                    in_test = false;
                }
            } else if compact.ends_with(';') {
                pending_test = false;
            }
            continue;
        }

        if in_test {
            mask[idx] = true;
            let opens = line.chars().filter(|&c| c == '{').count();
            let closes = line.chars().filter(|&c| c == '}').count();
            brace_depth = brace_depth.saturating_add(opens).saturating_sub(closes);
            if brace_depth == 0 {
                in_test = false;
            }
        }
    }

    mask
}

/// Extract the `// ...` comment suffix of a single line, ignoring `//` inside string literals.
fn extract_line_comment(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut in_string = false;

    while i < len {
        if in_string {
            if bytes[i] == b'\\' && i + 1 < len {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            return Some(&line[i..]);
        }
        i += 1;
    }
    None
}

/// Extract plain string literals from a single line of Rust code (excluding comments).
fn extract_string_literals(line: &str) -> Vec<String> {
    let code_part = match extract_line_comment(line) {
        Some(comment) => &line[..line.len() - comment.len()],
        None => line,
    };
    let bytes = code_part.as_bytes();
    let len = bytes.len();
    let mut literals = Vec::new();
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b'"' {
            i += 1;
            let start = i;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    literals.push(code_part[start..i].to_string());
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        i += 1;
    }

    literals
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_production_forbidden_patterns_and_invariant_exception() {
        let patterns = CompiledPatterns::new().unwrap();
        let source = r#"
pub fn good() -> Option<i32> {
    // INVARIANT: literal 1 is always Some.
    let x = Some(1).expect("always present");
    let text = "not a real .unwrap() or panic!()";
    let _ = text;
    Some(x)
}

#[cfg(test)]
mod tests {
    #[test]
    fn allowed_in_tests() {
        let _ = Some(1).unwrap();
        panic!("allowed in tests");
    }
}
"#;
        let mut errors = Vec::new();
        let (forbidden, unsafe_cnt) =
            scan_production_source("sample.rs", source, &patterns, &mut errors);
        assert_eq!(forbidden, 0, "unexpected errors: {errors:?}");
        assert_eq!(unsafe_cnt, 0);
        assert!(errors.is_empty());
    }

    #[test]
    fn catches_unwrap_expect_without_invariant_and_unsafe() {
        let patterns = CompiledPatterns::new().unwrap();
        let source = r#"
pub fn bad() {
    let _ = Some(1).unwrap();
    let _ = Some(2).expect("missing invariant comment");
    unsafe { let _ = 1; }
    todo!();
}
"#;
        let mut errors = Vec::new();
        let (forbidden, unsafe_cnt) =
            scan_production_source("bad.rs", source, &patterns, &mut errors);
        assert_eq!(unsafe_cnt, 1);
        assert_eq!(forbidden, 4);
        assert_eq!(errors.len(), 4);
    }

    #[test]
    fn catches_wildcard_reexport_in_facade() {
        let patterns = CompiledPatterns::new().unwrap();
        let source = r#"
#![deny(unsafe_code)]
pub use nltk_resf_infra::util::*;
"#;
        let mut errors = Vec::new();
        let count = scan_facade_wildcards("src/lib.rs", source, &patterns, &mut errors);
        assert_eq!(count, 1);
        assert_eq!(errors.len(), 1);
    }

    #[test]
    fn catches_dd_marker_leak_in_display_impl() {
        let patterns = CompiledPatterns::new().unwrap();
        let source = r#"
impl std::fmt::Display for SampleErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "failed per DD:DQ-8")
    }
}
"#;
        let sanitized = sanitize_rust_lines(source);
        let test_mask = compute_cfg_test_mask(&sanitized);
        let mut errors = Vec::new();
        check_display_and_error_strings(
            "err.rs",
            source,
            &sanitized,
            &test_mask,
            &patterns,
            &mut errors,
        );
        assert_eq!(errors.len(), 1);
    }

    #[test]
    fn validates_valid_ledger_schema_passes() {
        let patterns = CompiledPatterns::new().unwrap();
        let tmp = env::temp_dir().join(format!("xtask_valid_ledger_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        fs::write(
            tmp.join(INVARIANTS_FILE),
            r#"{"schema_version":1,"entries":[{"id":"F-1","title":"t","statement":"s","rationale":"r","introduced_in":"infra-1","enforcement":"e"}]}"#,
        )
        .unwrap();
        fs::write(
            tmp.join(DECISIONS_FILE),
            r#"{"schema_version":1,"entries":[{"id":"DQ-1","title":"t","status":"active","phase":"infra-1","decision":"d","rationale":"r","affects":[],"supersedes":[]}]}"#,
        )
        .unwrap();
        fs::write(
            tmp.join(DEFERRED_FILE),
            r#"{"schema_version":1,"entries":[{"id":"O-1","title":"t","status":"살아 있음","close_reason":null,"introduced_in":"infra-1","reopen_condition":"c","description":"d","resolution_note":""}]}"#,
        )
        .unwrap();
        fs::write(
            tmp.join(REJECTED_FILE),
            r#"{"schema_version":1,"entries":[{"id":"rej:sample","title":"t","introduced_in":"infra-1","proposal":"p","rationale":"r","alternative":"a"}]}"#,
        )
        .unwrap();
        fs::write(
            tmp.join(GLOSSARY_FILE),
            r#"{"schema_version":1,"entries":[{"id":"term:token","term":"token","introduced_in":"infra-1","definition":"d","notes":""}]}"#,
        )
        .unwrap();

        let mut errors = Vec::new();
        let (counts, all_ids, deferred_ids) = validate_ledger_files(&tmp, &patterns, &mut errors);
        let _ = fs::remove_dir_all(&tmp);

        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        assert_eq!(counts.total(), 5);
        assert_eq!(all_ids.len(), 5);
        assert!(deferred_ids.contains("O-1"));
    }

    #[test]
    fn rejects_invalid_deferred_close_reason_consistency() {
        let patterns = CompiledPatterns::new().unwrap();
        let tmp = env::temp_dir().join(format!("xtask_ledger_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        fs::write(
            tmp.join(INVARIANTS_FILE),
            r#"{"schema_version":1,"entries":[]}"#,
        )
        .unwrap();
        fs::write(
            tmp.join(DECISIONS_FILE),
            r#"{"schema_version":1,"entries":[]}"#,
        )
        .unwrap();
        fs::write(
            tmp.join(DEFERRED_FILE),
            r#"{"schema_version":1,"entries":[{
                "id":"O-1",
                "title":"t",
                "status":"닫힘",
                "close_reason":null,
                "introduced_in":"infra-1",
                "reopen_condition":"c",
                "description":"d",
                "resolution_note":""
            }]}"#,
        )
        .unwrap();
        fs::write(
            tmp.join(REJECTED_FILE),
            r#"{"schema_version":1,"entries":[]}"#,
        )
        .unwrap();
        fs::write(
            tmp.join(GLOSSARY_FILE),
            r#"{"schema_version":1,"entries":[]}"#,
        )
        .unwrap();

        let mut errors = Vec::new();
        let _ = validate_ledger_files(&tmp, &patterns, &mut errors);
        let _ = fs::remove_dir_all(&tmp);

        assert_eq!(errors.len(), 1);
        assert!(errors[0].contains("close_reason"));
    }

    #[test]
    fn enforces_deny_unsafe_code_on_crate_main_rs_roots() {
        let patterns = CompiledPatterns::new().unwrap();
        let tmp = env::temp_dir().join(format!("xtask_crate_main_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::create_dir_all(tmp.join("xtask/src")).unwrap();
        fs::create_dir_all(tmp.join("crates/demo-cli/src")).unwrap();

        fs::write(tmp.join("src/lib.rs"), "#![deny(unsafe_code)]\n").unwrap();
        fs::write(tmp.join("xtask/src/main.rs"), "#![deny(unsafe_code)]\n").unwrap();
        fs::write(
            tmp.join("crates/demo-cli/src/lib.rs"),
            "#![deny(unsafe_code)]\n",
        )
        .unwrap();
        fs::write(tmp.join("crates/demo-cli/src/main.rs"), "fn main() {}\n").unwrap();

        let mut errors = Vec::new();
        let _ = check_crate_roots_and_facade(&tmp, &patterns, &mut errors);
        assert_eq!(errors.len(), 1, "expected missing deny error: {errors:?}");
        assert!(errors[0].contains("crates/demo-cli/src/main.rs"));

        fs::write(
            tmp.join("crates/demo-cli/src/main.rs"),
            "#![deny(unsafe_code)]\nfn main() {}\n",
        )
        .unwrap();
        let mut errors_after = Vec::new();
        let _ = check_crate_roots_and_facade(&tmp, &patterns, &mut errors_after);
        let _ = fs::remove_dir_all(&tmp);
        assert!(
            errors_after.is_empty(),
            "unexpected errors: {errors_after:?}"
        );
    }

    #[test]
    fn catches_internal_markers_in_public_rust_docs_and_allows_iso_8859() {
        let patterns = CompiledPatterns::new().unwrap();
        let source = r#"
//! Public module summary citing O-1.
// DD:DQ-160 — Normal non-doc comment marker is allowed.
/// ISO-8859-1, ISO-8859-2, ISO-8859-15, and date format YYYY-MM-DD: must pass.
pub fn ok_doc() {}

/// Leaks DQ-158 and DD:DQ-160 into public rustdoc.
pub fn bad_doc() {}

#[cfg(test)]
mod tests {
    /// Test-only doc mentioning DQ-1 and O-2 is skipped.
    fn helper() {}
}
"#;
        let mut errors = Vec::new();
        let leaks = scan_rust_public_doc_markers("sample.rs", source, &patterns, &mut errors);
        // Expected leaks: O-1 (1), DQ-158 (1), DD: (1), DQ-160 (1) = 4.
        assert_eq!(leaks, 4, "unexpected errors: {errors:?}");
        assert_eq!(errors.len(), 4);
    }

    #[test]
    fn catches_internal_markers_in_public_markdown_files() {
        let patterns = CompiledPatterns::new().unwrap();
        let tmp = env::temp_dir().join(format!("xtask_pub_md_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("crates/nltk-infra")).unwrap();
        fs::create_dir_all(tmp.join("docs/guides")).unwrap();
        fs::create_dir_all(tmp.join("docs/reference")).unwrap();

        fs::write(
            tmp.join("README.md"),
            "# Clean Title\nISO-8859-1 and YYYY-MM-DD: are fine.\nSee DQ-158.\n",
        )
        .unwrap();
        fs::write(
            tmp.join("crates/nltk-infra/README.md"),
            "Deferred item O-1 leaked.\n",
        )
        .unwrap();
        fs::write(
            tmp.join("docs/guides/getting-started.md"),
            "Raw marker DD:F-1 leaked.\n",
        )
        .unwrap();
        fs::write(
            tmp.join("docs/reference/clean.md"),
            "All clean public reference prose.\n",
        )
        .unwrap();

        let mut errors = Vec::new();
        let leaks = check_public_doc_internal_markers(&tmp, &[], &patterns, &mut errors);
        let _ = fs::remove_dir_all(&tmp);

        assert_eq!(leaks, 3, "unexpected errors: {errors:?}");
        assert_eq!(errors.len(), 3);
    }

    #[test]
    fn verifies_default_cargo_tree_excludes_ureq_and_rustls() {
        let patterns = CompiledPatterns::new().unwrap();
        let clean_tree = "\
nltk-resf-infra v0.1.0 (/workspace/crates/nltk-infra)
├── regex v1.13.2
├── serde v1.0.230
├── serde_json v1.0.157
└── zip v9.9.0
";
        assert!(verify_tree_excludes_http_deps("nltk-resf-infra", clean_tree, &patterns).is_ok());

        let polluted_tree = "\
nltk-resf-infra v0.1.0 (/workspace/crates/nltk-infra)
├── ureq v3.6.0
│   └── rustls v0.23.49
└── zip v9.9.0
";
        let err = verify_tree_excludes_http_deps("nltk-resf-infra", polluted_tree, &patterns)
            .unwrap_err();
        assert!(err.contains("ureq"));
        assert!(err.contains("rustls"));
    }
}
