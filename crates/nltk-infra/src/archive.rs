//! Private ZIP archive adapter isolating the `zip` crate behind workspace-owned limits and errors.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Cursor, Read};
use std::path::{Component, Path, PathBuf};

use zip::ZipArchive;

use crate::error::{NltkError, Result, SecurityErrorKind};
use crate::pathsec::{
    SafePath, SafeRoot, validate_archive_member_path, validate_archive_member_path_readonly,
};

// DD:DQ-21 — Define explicit default archive resource ceilings to prevent zip bombs.
/// Default maximum number of entries permitted in a single ZIP archive.
pub const DEFAULT_MAX_ARCHIVE_ENTRIES: usize = 10_000;

/// Default maximum uncompressed byte size permitted for a single archive entry (64 MiB).
pub const DEFAULT_MAX_ARCHIVE_ENTRY_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum total uncompressed byte size permitted across an archive extraction (256 MiB).
pub const DEFAULT_MAX_ARCHIVE_TOTAL_BYTES: u64 = 256 * 1024 * 1024;

/// Default maximum allowed ratio of uncompressed bytes to compressed bytes.
pub const DEFAULT_MAX_COMPRESSION_RATIO: u64 = 100;

// DD:DQ-16 — Provide Default and builder-style setters on public configuration types.
// DD:DQ-21 — Enforce archive entry, size, and compression ratio ceilings via ArchiveLimits.
/// Resource limits enforced when inspecting, reading, or extracting ZIP archives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchiveLimits {
    /// Maximum number of entries allowed in an archive.
    pub max_entries: usize,
    /// Maximum uncompressed size in bytes for any single entry.
    pub max_entry_bytes: u64,
    /// Maximum total uncompressed size in bytes across all extracted entries.
    pub max_total_bytes: u64,
    /// Maximum allowed uncompressed-to-compressed ratio.
    pub max_compression_ratio: u64,
}

impl Default for ArchiveLimits {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_MAX_ARCHIVE_ENTRIES,
            max_entry_bytes: DEFAULT_MAX_ARCHIVE_ENTRY_BYTES,
            max_total_bytes: DEFAULT_MAX_ARCHIVE_TOTAL_BYTES,
            max_compression_ratio: DEFAULT_MAX_COMPRESSION_RATIO,
        }
    }
}

impl ArchiveLimits {
    /// Create archive limits with default safety bounds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum permitted entry count.
    pub fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries;
        self
    }

    /// Set the maximum permitted uncompressed byte size for a single entry.
    pub fn with_max_entry_bytes(mut self, max_entry_bytes: u64) -> Self {
        self.max_entry_bytes = max_entry_bytes;
        self
    }

    /// Set the maximum permitted total uncompressed byte size across extraction.
    pub fn with_max_total_bytes(mut self, max_total_bytes: u64) -> Self {
        self.max_total_bytes = max_total_bytes;
        self
    }

    /// Set the maximum permitted compression ratio.
    pub fn with_max_compression_ratio(mut self, max_compression_ratio: u64) -> Self {
        self.max_compression_ratio = max_compression_ratio;
        self
    }
}

fn check_entry_count(count: usize, limits: &ArchiveLimits) -> Result<()> {
    if count > limits.max_entries {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            format!(
                "archive declares {count} entries, exceeding limit of {}",
                limits.max_entries
            ),
        ));
    }
    Ok(())
}

fn check_entry_bounds(
    name: &str,
    uncompressed: u64,
    compressed: u64,
    limits: &ArchiveLimits,
) -> Result<()> {
    if uncompressed > limits.max_entry_bytes {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            format!(
                "archive entry `{name}` uncompressed size {uncompressed} exceeds limit {}",
                limits.max_entry_bytes
            ),
        ));
    }
    if uncompressed > 0 && compressed == 0 {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            format!("archive entry `{name}` has zero compressed size for non-empty payload"),
        ));
    }
    if compressed > 0 {
        let max_allowed = compressed.saturating_mul(limits.max_compression_ratio);
        if uncompressed > max_allowed {
            return Err(NltkError::security_violation(
                SecurityErrorKind::InvalidArchiveEntry,
                format!(
                    "archive entry `{name}` compression ratio ({uncompressed}/{compressed}) exceeds limit {}",
                    limits.max_compression_ratio
                ),
            ));
        }
    }
    Ok(())
}

fn check_expected_top_dir(validated: &Path, expected_top_dir: &str) -> Result<()> {
    let first = validated.components().next().and_then(|c| match c {
        Component::Normal(os) => os.to_str(),
        _ => None,
    });
    if first != Some(expected_top_dir) {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            format!(
                "archive entry `{}` is outside owning package directory `{expected_top_dir}`",
                validated.display()
            ),
        ));
    }
    Ok(())
}

fn entry_name<R: Read>(entry: &zip::read::ZipFile<'_, R>, idx: usize) -> Result<String> {
    entry.name().map(|cow| cow.into_owned()).map_err(|err| {
        NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            format!("zip entry {idx} has invalid name encoding: {err}"),
        )
    })
}

fn open_zip_file(zip_path: &Path) -> Result<ZipArchive<File>> {
    let file = File::open(zip_path).map_err(|err| {
        NltkError::io(format!("opening zip archive `{}`", zip_path.display()), err)
    })?;
    ZipArchive::new(file).map_err(|err| {
        NltkError::serialization(
            "zip",
            format!("invalid zip archive `{}`: {err}", zip_path.display()),
        )
    })
}

fn open_zip_bytes(zip_bytes: &[u8]) -> Result<ZipArchive<Cursor<&[u8]>>> {
    ZipArchive::new(Cursor::new(zip_bytes))
        .map_err(|err| NltkError::serialization("zip", format!("invalid zip archive: {err}")))
}

// DD:DQ-21 — Validate every archive member path and return entries in deterministic order.
/// List all validated member paths in a ZIP archive in deterministic sorted order.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn list_entries(zip_path: &Path, limits: &ArchiveLimits) -> Result<Vec<PathBuf>> {
    let mut archive = open_zip_file(zip_path)?;
    check_entry_count(archive.len(), limits)?;

    let mut entries = BTreeSet::new();
    for idx in 0..archive.len() {
        let entry = archive.by_index(idx).map_err(|err| {
            NltkError::serialization("zip", format!("reading zip entry {idx}: {err}"))
        })?;
        let raw_name = entry_name(&entry, idx)?;
        let validated = validate_archive_member_path(&raw_name)?;
        entries.insert(validated);
    }

    Ok(entries.into_iter().collect())
}

// DD:DQ-21 — Inspect validated regular file entries and declared sizes for install verification.
/// Return a deterministic map of validated non-directory archive member paths to declared sizes.
pub(crate) fn list_file_entries_with_sizes(
    zip_path: &Path,
    limits: &ArchiveLimits,
) -> Result<BTreeMap<PathBuf, u64>> {
    let mut archive = open_zip_file(zip_path)?;
    check_entry_count(archive.len(), limits)?;

    let mut files = BTreeMap::new();
    for idx in 0..archive.len() {
        let entry = archive.by_index(idx).map_err(|err| {
            NltkError::serialization("zip", format!("reading zip entry {idx}: {err}"))
        })?;
        let raw_name = entry_name(&entry, idx)?;
        let validated = validate_archive_member_path(&raw_name)?;
        if !entry.is_dir() {
            files.insert(validated, entry.size());
        }
    }

    Ok(files)
}

// DD:DQ-72 — List validated relative regular-file paths under a ZIP prefix deterministically.
/// List all validated non-directory member paths under `prefix` inside `zip_path` using `/`
/// separators in deterministic sorted order, bounded by `limits` and `max_files`.
pub(crate) fn list_files_under_prefix(
    zip_path: &Path,
    prefix: &str,
    limits: &ArchiveLimits,
    max_files: usize,
) -> Result<Vec<String>> {
    let trimmed_prefix = prefix.trim_matches('/');
    let prefix_path = if trimmed_prefix.is_empty() {
        None
    } else {
        Some(validate_archive_member_path_readonly(trimmed_prefix)?)
    };

    let mut archive = open_zip_file(zip_path)?;
    check_entry_count(archive.len(), limits)?;

    let mut rel_files = BTreeSet::new();
    for idx in 0..archive.len() {
        let entry = archive.by_index(idx).map_err(|err| {
            NltkError::serialization("zip", format!("reading zip entry {idx}: {err}"))
        })?;
        let raw_name = entry_name(&entry, idx)?;
        let validated = validate_archive_member_path_readonly(&raw_name)?;
        if entry.is_symlink() {
            return Err(NltkError::security_violation(
                SecurityErrorKind::InvalidArchiveEntry,
                format!("symbolic link entry `{raw_name}` is forbidden in zip archive"),
            ));
        }
        if entry.is_dir() {
            continue;
        }

        let rel_path = match &prefix_path {
            Some(base) => match validated.strip_prefix(base) {
                Ok(stripped) if !stripped.as_os_str().is_empty() => stripped.to_path_buf(),
                _ => continue,
            },
            None => validated,
        };

        let mut parts = Vec::new();
        for comp in rel_path.components() {
            if let Component::Normal(os) = comp {
                let s = os.to_str().ok_or_else(|| {
                    NltkError::security_violation(
                        SecurityErrorKind::InvalidArchiveEntry,
                        format!("non-UTF-8 archive member `{raw_name}`"),
                    )
                })?;
                parts.push(s);
            }
        }
        if parts.is_empty() {
            continue;
        }
        rel_files.insert(parts.join("/"));
        if rel_files.len() > max_files {
            return Err(NltkError::invalid_argument(
                "max_files",
                format!(
                    "archive `{}` file count exceeds maximum allowed ({max_files})",
                    zip_path.display()
                ),
            ));
        }
    }

    Ok(rel_files.into_iter().collect())
}

// DD:DQ-21 — Check whether a validated file or directory prefix exists inside a ZIP archive.
/// Check whether `member` (file or directory prefix) exists inside `zip_path`.
pub(crate) fn contains_entry_or_dir(
    zip_path: &Path,
    member: &str,
    limits: &ArchiveLimits,
) -> Result<bool> {
    let want_dir = member.ends_with('/');
    let trimmed = member.trim_end_matches('/');
    if trimmed.is_empty() {
        return Ok(true);
    }
    let target = validate_archive_member_path_readonly(trimmed)?;

    let mut archive = open_zip_file(zip_path)?;
    check_entry_count(archive.len(), limits)?;

    for idx in 0..archive.len() {
        let entry = archive.by_index(idx).map_err(|err| {
            NltkError::serialization("zip", format!("reading zip entry {idx}: {err}"))
        })?;
        let raw_name = entry_name(&entry, idx)?;
        let validated = validate_archive_member_path_readonly(&raw_name)?;
        if want_dir {
            if validated == target || validated.starts_with(&target) {
                return Ok(true);
            }
        } else if validated == target && !entry.is_dir() {
            return Ok(true);
        }
    }

    Ok(false)
}

// DD:DQ-21 — Read a single archive member with bounded streaming decompression and ratio checks.
/// Read raw bytes of a single validated member from a ZIP archive under [`ArchiveLimits`].
pub(crate) fn read_entry_bytes(
    zip_path: &Path,
    member: &str,
    limits: &ArchiveLimits,
) -> Result<Vec<u8>> {
    let target = validate_archive_member_path_readonly(member)?;
    let mut archive = open_zip_file(zip_path)?;
    check_entry_count(archive.len(), limits)?;

    for idx in 0..archive.len() {
        let entry = archive.by_index(idx).map_err(|err| {
            NltkError::serialization("zip", format!("reading zip entry {idx}: {err}"))
        })?;
        let raw_name = entry_name(&entry, idx)?;
        let validated = validate_archive_member_path_readonly(&raw_name)?;
        if validated != target {
            continue;
        }
        if entry.is_dir() {
            return Err(NltkError::invalid_argument(
                "member",
                format!("archive entry `{member}` is a directory, not a file"),
            ));
        }
        if entry.is_symlink() {
            return Err(NltkError::security_violation(
                SecurityErrorKind::InvalidArchiveEntry,
                format!("symbolic link entry `{raw_name}` is forbidden in zip archive"),
            ));
        }

        let declared_size = entry.size();
        let compressed_size = entry.compressed_size();
        check_entry_bounds(&raw_name, declared_size, compressed_size, limits)?;

        let cap = limits.max_entry_bytes.saturating_add(1);
        let mut buf = Vec::new();
        entry.take(cap).read_to_end(&mut buf).map_err(|err| {
            NltkError::io(
                format!(
                    "reading zip entry `{raw_name}` from `{}`",
                    zip_path.display()
                ),
                err,
            )
        })?;

        let actual_len = buf.len() as u64;
        check_entry_bounds(&raw_name, actual_len, compressed_size, limits)?;
        return Ok(buf);
    }

    Err(NltkError::lookup(
        member,
        vec![zip_path.to_path_buf()],
        "entry not found in zip archive",
    ))
}

// DD:DQ-21 — Enforce validate-then-extract with SafeRoot containment and ArchiveLimits defense.
// DD:DQ-24 — Optionally enforce owning package top-level directory to prevent cross-package overwrite.
/// Validate all entries of an in-memory ZIP archive and extract them safely into `root`.
///
/// If `expected_top_dir` is `Some(pkg_id)`, every member's top-level path segment must match
/// `pkg_id` or the entire extraction is aborted before writing to disk.
pub(crate) fn extract_to_safe_root(
    zip_bytes: &[u8],
    root: &SafeRoot,
    expected_top_dir: Option<&str>,
    limits: &ArchiveLimits,
) -> Result<Vec<SafePath>> {
    let mut archive = open_zip_bytes(zip_bytes)?;
    check_entry_count(archive.len(), limits)?;

    // Phase 1: Validate every member before touching the filesystem.
    let mut declared_total: u64 = 0;
    let mut seen_casefolded: BTreeSet<String> = BTreeSet::new();
    let mut planned: Vec<(usize, PathBuf, bool, u64)> = Vec::with_capacity(archive.len());

    for idx in 0..archive.len() {
        let entry = archive.by_index(idx).map_err(|err| {
            NltkError::serialization("zip", format!("reading zip entry {idx}: {err}"))
        })?;
        let raw_name = entry_name(&entry, idx)?;
        let validated = validate_archive_member_path(&raw_name)?;

        if let Some(owner) = expected_top_dir {
            check_expected_top_dir(&validated, owner)?;
        }

        if entry.is_symlink() {
            return Err(NltkError::security_violation(
                SecurityErrorKind::InvalidArchiveEntry,
                format!("symbolic link entry `{raw_name}` is forbidden in zip archive"),
            ));
        }

        let folded = validated.to_string_lossy().to_ascii_lowercase();
        if !seen_casefolded.insert(folded) {
            return Err(NltkError::security_violation(
                SecurityErrorKind::InvalidArchiveEntry,
                format!("duplicate or case-colliding archive entry `{raw_name}`"),
            ));
        }

        // Verify lexical and symlink containment against SafeRoot prior to extraction.
        let _ = root.resolve(&validated)?;

        let is_dir = entry.is_dir();
        let compressed_size = entry.compressed_size();
        if !is_dir {
            let declared_size = entry.size();
            check_entry_bounds(&raw_name, declared_size, compressed_size, limits)?;
            declared_total = declared_total.saturating_add(declared_size);
            if declared_total > limits.max_total_bytes {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::InvalidArchiveEntry,
                    format!(
                        "archive declared total size {declared_total} exceeds limit {}",
                        limits.max_total_bytes
                    ),
                ));
            }
        }

        planned.push((idx, validated, is_dir, compressed_size));
    }

    // Phase 2: Extract validated entries under streaming byte caps.
    let mut extracted_files: Vec<SafePath> = Vec::new();
    let mut actual_total: u64 = 0;

    for (idx, validated, is_dir, compressed_size) in planned {
        let safe_target = root.resolve(&validated)?;

        if is_dir {
            fs::create_dir_all(safe_target.as_path()).map_err(|err| {
                NltkError::io(
                    format!(
                        "creating extracted directory `{}`",
                        safe_target.as_path().display()
                    ),
                    err,
                )
            })?;
            continue;
        }

        if let Some(parent) = safe_target.as_path().parent() {
            // Re-verify parent remains inside SafeRoot before creating directories.
            if !parent.starts_with(root.as_path()) {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::PathTraversal,
                    format!(
                        "extracted parent directory `{}` escapes safe root",
                        parent.display()
                    ),
                ));
            }
            fs::create_dir_all(parent).map_err(|err| {
                NltkError::io(
                    format!("creating parent directory `{}`", parent.display()),
                    err,
                )
            })?;
        }

        // Re-resolve after parent creation to catch any pre-existing symlink escape.
        let safe_target = root.resolve(&validated)?;

        let entry = archive.by_index(idx).map_err(|err| {
            NltkError::serialization("zip", format!("reading zip entry {idx}: {err}"))
        })?;
        let raw_name = entry_name(&entry, idx)?;

        let remaining_total = limits.max_total_bytes.saturating_sub(actual_total);
        let read_limit = limits.max_entry_bytes.min(remaining_total);
        let cap = read_limit.saturating_add(1);

        let mut buf = Vec::new();
        entry
            .take(cap)
            .read_to_end(&mut buf)
            .map_err(|err| NltkError::io(format!("decompressing zip entry `{raw_name}`"), err))?;

        let actual_len = buf.len() as u64;
        check_entry_bounds(&raw_name, actual_len, compressed_size, limits)?;

        actual_total = actual_total.saturating_add(actual_len);
        if actual_total > limits.max_total_bytes {
            return Err(NltkError::security_violation(
                SecurityErrorKind::InvalidArchiveEntry,
                format!(
                    "archive extracted total size {actual_total} exceeds limit {}",
                    limits.max_total_bytes
                ),
            ));
        }

        fs::write(safe_target.as_path(), &buf).map_err(|err| {
            NltkError::io(
                format!(
                    "writing extracted file `{}`",
                    safe_target.as_path().display()
                ),
                err,
            )
        })?;
        extracted_files.push(safe_target);
    }

    extracted_files.sort();
    Ok(extracted_files)
}

#[cfg(test)]
pub(crate) fn build_test_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    use std::io::Write;
    use zip::CompressionMethod;
    use zip::write::SimpleFileOptions;

    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = zip::ZipWriter::new(&mut cursor);
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, data) in entries {
            writer.start_file(*name, options).unwrap();
            writer.write_all(data).unwrap();
        }
        writer.finish().unwrap();
    }
    cursor.into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nltk_infra_archive_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn list_read_and_extract_valid_zip_deterministically() {
        let base = temp_dir("valid");
        let zip_bytes = build_test_zip(&[("demo/b.txt", b"second"), ("demo/a.txt", b"first")]);
        let zip_path = base.join("demo.zip");
        fs::write(&zip_path, &zip_bytes).unwrap();

        let limits = ArchiveLimits::default();
        let entries = list_entries(&zip_path, &limits).unwrap();
        assert_eq!(
            entries,
            vec![PathBuf::from("demo/a.txt"), PathBuf::from("demo/b.txt")]
        );

        let content = read_entry_bytes(&zip_path, "demo/a.txt", &limits).unwrap();
        assert_eq!(content, b"first");

        let extract_dir = base.join("out");
        fs::create_dir_all(&extract_dir).unwrap();
        let root = SafeRoot::new(&extract_dir).unwrap();
        let extracted = extract_to_safe_root(&zip_bytes, &root, Some("demo"), &limits).unwrap();
        assert_eq!(extracted.len(), 2);
        assert_eq!(fs::read(extracted[0].as_path()).unwrap(), b"first");
        assert_eq!(fs::read(extracted[1].as_path()).unwrap(), b"second");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn zip_slip_cross_package_and_bomb_are_blocked() {
        let base = temp_dir("attacks");
        let root = SafeRoot::new(&base).unwrap();
        let limits = ArchiveLimits::default();

        // Zip Slip traversal entry is rejected before any file is written.
        let slip_zip = build_test_zip(&[("demo/ok.txt", b"ok"), ("../evil.txt", b"bad")]);
        let slip_err = extract_to_safe_root(&slip_zip, &root, None, &limits).unwrap_err();
        assert!(matches!(
            slip_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::InvalidArchiveEntry,
                ..
            }
        ));
        assert!(!base.join("demo/ok.txt").exists());

        // Cross-package overwrite attempt is rejected when expected_top_dir is set.
        let cross_zip = build_test_zip(&[("other_pkg/hijack.json", b"{}")]);
        let cross_err =
            extract_to_safe_root(&cross_zip, &root, Some("expected_pkg"), &limits).unwrap_err();
        assert!(matches!(
            cross_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::InvalidArchiveEntry,
                ..
            }
        ));

        // High-compression zero payload triggers compression ratio bomb defense.
        let zeros = vec![0u8; 256 * 1024];
        let bomb_zip = build_test_zip(&[("bomb/zeros.bin", &zeros)]);
        let bomb_err = extract_to_safe_root(
            &bomb_zip,
            &root,
            Some("bomb"),
            &ArchiveLimits::default().with_max_compression_ratio(50),
        )
        .unwrap_err();
        assert!(matches!(
            bomb_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::InvalidArchiveEntry,
                ..
            }
        ));

        // Entry count limit is enforced.
        let many_zip = build_test_zip(&[("p/1.txt", b"1"), ("p/2.txt", b"2")]);
        let count_err = extract_to_safe_root(
            &many_zip,
            &root,
            Some("p"),
            &ArchiveLimits::default().with_max_entries(1),
        )
        .unwrap_err();
        assert!(matches!(
            count_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::InvalidArchiveEntry,
                ..
            }
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn readonly_zip_allows_lexical_con_filename_while_extraction_still_blocks_it() {
        let base = temp_dir("readonly_con");
        let zip_path = base.join("propbank.zip");
        let zip_bytes = build_test_zip(&[("propbank/frames/con.xml", b"<frameset/>")]);
        fs::write(&zip_path, &zip_bytes).unwrap();

        let limits = ArchiveLimits::default();
        let files = list_files_under_prefix(&zip_path, "propbank", &limits, 100).unwrap();
        assert_eq!(files, vec!["frames/con.xml"]);
        let bytes = read_entry_bytes(&zip_path, "propbank/frames/con.xml", &limits).unwrap();
        assert_eq!(bytes, b"<frameset/>");

        // Disk extraction still rejects Windows reserved device names.
        let extract_dir = base.join("out");
        fs::create_dir_all(&extract_dir).unwrap();
        let root = SafeRoot::new(&extract_dir).unwrap();
        let err = extract_to_safe_root(&zip_bytes, &root, Some("propbank"), &limits).unwrap_err();
        assert!(matches!(
            err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::InvalidArchiveEntry,
                ..
            }
        ));

        let _ = fs::remove_dir_all(&base);
    }
}
