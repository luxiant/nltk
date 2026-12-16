//! Filesystem sandbox containment and archive member path validation.
//!
//! Replaces Python string-based path checks with typed containment handles ([`SafeRoot`] and
//! [`SafePath`]) and portable member path validation ([`validate_archive_member_path`]) that
//! rejects path traversal, symbolic-link escapes, NUL bytes, and Windows reserved device names.
//!
//! # Examples
//!
//! ```rust
//! use std::path::Path;
//!
//! use nltk_resf_infra::pathsec::validate_archive_member_path;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let safe = validate_archive_member_path("corpora/sample/readme.txt")?;
//! assert_eq!(safe, Path::new("corpora/sample/readme.txt"));
//! assert!(validate_archive_member_path("../escape.txt").is_err());
//! # Ok(())
//! # }
//! ```

use std::ffi::OsStr;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use crate::error::{NltkError, Result, SecurityErrorKind};

// DD:DQ-12 — Reject Windows reserved device names across all platforms for portable archive safety.
const WINDOWS_RESERVED_DEVICES: [&str; 24] = [
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "COM1", "COM2", "COM3", "COM4", "COM5",
    "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8",
    "LPT9",
];

// DD:F-3 — Encode filesystem containment in Rust types via SafeRoot and SafePath.
// DD:DQ-12 — Store a canonicalized root directory handle for sandboxed path resolution.
/// Canonicalized directory handle representing an allowed filesystem sandbox root.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SafeRoot {
    root: PathBuf,
}

/// Filesystem path verified to remain strictly inside a [`SafeRoot`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SafePath {
    path: PathBuf,
}

impl SafePath {
    /// Borrow the verified filesystem path.
    pub fn as_path(&self) -> &Path {
        &self.path
    }

    /// Consume this wrapper and return the owned `PathBuf`.
    pub fn into_path_buf(self) -> PathBuf {
        self.path
    }
}

impl SafeRoot {
    /// Validate that `root` is an existing directory and canonicalize it.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Io`] if `root` cannot be inspected or
    /// canonicalized, or [`NltkError::InvalidArgument`] if
    /// `root` is not a directory.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let raw = root.as_ref();
        let meta = fs::metadata(raw).map_err(|err| {
            NltkError::io(
                format!("inspecting safe root directory `{}`", raw.display()),
                err,
            )
        })?;
        if !meta.is_dir() {
            return Err(NltkError::invalid_argument(
                "root",
                format!("safe root `{}` is not a directory", raw.display()),
            ));
        }
        let canonical = fs::canonicalize(raw).map_err(|err| {
            NltkError::io(
                format!("canonicalizing safe root directory `{}`", raw.display()),
                err,
            )
        })?;
        Ok(Self { root: canonical })
    }

    /// Borrow the canonicalized root directory path.
    pub fn as_path(&self) -> &Path {
        &self.root
    }

    // DD:DQ-12 — Reject traversal components and symlink escapes when resolving within SafeRoot.
    /// Resolve `relative` inside this sandbox root, rejecting traversal and symlink escapes.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::PathTraversal`] for NUL bytes, absolute/prefix paths, or `..`
    /// components, [`SecurityErrorKind::SymlinkEscape`] if a symbolic link escapes this root,
    /// or [`NltkError::Io`] if filesystem metadata cannot be inspected.
    pub fn resolve(&self, relative: impl AsRef<Path>) -> Result<SafePath> {
        let rel = relative.as_ref();
        if rel.as_os_str().as_encoded_bytes().contains(&0) {
            return Err(NltkError::security_violation(
                SecurityErrorKind::PathTraversal,
                "path contains a NUL byte",
            ));
        }

        let mut normal_parts: Vec<&OsStr> = Vec::new();
        for component in rel.components() {
            match component {
                Component::Normal(part) => normal_parts.push(part),
                Component::CurDir => {}
                Component::RootDir => {
                    return Err(NltkError::security_violation(
                        SecurityErrorKind::PathTraversal,
                        format!(
                            "absolute path `{}` is not allowed inside safe root",
                            rel.display()
                        ),
                    ));
                }
                Component::Prefix(_) => {
                    return Err(NltkError::security_violation(
                        SecurityErrorKind::PathTraversal,
                        format!(
                            "prefixed path `{}` is not allowed inside safe root",
                            rel.display()
                        ),
                    ));
                }
                Component::ParentDir => {
                    return Err(NltkError::security_violation(
                        SecurityErrorKind::PathTraversal,
                        format!(
                            "parent traversal (`..`) in `{}` is not allowed inside safe root",
                            rel.display()
                        ),
                    ));
                }
            }
        }

        // Walk component-by-component so existing ancestors (including symlinks) are canonicalized
        // and verified against self.root before appending non-existent tail components.
        let mut current = self.root.clone();
        let mut iter = normal_parts.into_iter();

        while let Some(part) = iter.next() {
            let next = current.join(part);
            match fs::symlink_metadata(&next) {
                Ok(meta) => match fs::canonicalize(&next) {
                    Ok(resolved) => {
                        if !resolved.starts_with(&self.root) {
                            return Err(NltkError::security_violation(
                                SecurityErrorKind::SymlinkEscape,
                                format!(
                                    "resolved path `{}` escapes safe root `{}`",
                                    resolved.display(),
                                    self.root.display()
                                ),
                            ));
                        }
                        current = resolved;
                    }
                    Err(err)
                        if err.kind() == ErrorKind::NotFound && meta.file_type().is_symlink() =>
                    {
                        return Err(NltkError::security_violation(
                            SecurityErrorKind::SymlinkEscape,
                            format!(
                                "dangling symbolic link `{}` cannot be verified inside safe root",
                                next.display()
                            ),
                        ));
                    }
                    Err(err) => {
                        return Err(NltkError::io(
                            format!("canonicalizing path `{}`", next.display()),
                            err,
                        ));
                    }
                },
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    current = next;
                    for remaining in iter {
                        current.push(remaining);
                    }
                    break;
                }
                Err(err) => {
                    return Err(NltkError::io(
                        format!("inspecting path metadata for `{}`", next.display()),
                        err,
                    ));
                }
            }
        }

        if !current.starts_with(&self.root) {
            return Err(NltkError::security_violation(
                SecurityErrorKind::SymlinkEscape,
                format!(
                    "resolved path `{}` escapes safe root `{}`",
                    current.display(),
                    self.root.display()
                ),
            ));
        }

        Ok(SafePath { path: current })
    }
}

fn is_windows_reserved_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name);
    WINDOWS_RESERVED_DEVICES
        .iter()
        .any(|reserved| name.eq_ignore_ascii_case(reserved) || stem.eq_ignore_ascii_case(reserved))
}

fn has_drive_prefix(segment: &str) -> bool {
    let bytes = segment.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

// DD:DQ-12 — Validate archive member paths against traversal, control chars, and Windows hazards.
/// Validate and normalize an archive member path into a safe relative [`PathBuf`].
///
/// # Errors
///
/// Returns [`NltkError::SecurityViolation`] with
/// [`SecurityErrorKind::InvalidArchiveEntry`] if `member` is empty or whitespace-only, contains
/// NUL or ASCII control characters (`< 0x20` or `0x7F`), uses backslashes, drive prefixes,
/// leading slashes, or `..` components, ends a segment with `.` or space, or uses a Windows
/// reserved device name.
pub fn validate_archive_member_path(member: &str) -> Result<PathBuf> {
    validate_archive_member_path_impl(member, true)
}

// DD:DQ-72 — Allow English lexical filenames (e.g. `propbank/frames/con.xml`) during in-memory read-only ZIP reads without relaxing disk extraction guards.
/// Validate an archive member path for read-only in-memory ZIP inspection/reads.
///
/// Enforces every traversal, control-character, separator, drive-prefix, and trailing-dot/space
/// rule, omitting only the Windows filesystem device-name block since no file is written to disk.
pub(crate) fn validate_archive_member_path_readonly(member: &str) -> Result<PathBuf> {
    validate_archive_member_path_impl(member, false)
}

fn validate_archive_member_path_impl(
    member: &str,
    reject_windows_reserved_devices: bool,
) -> Result<PathBuf> {
    if member.is_empty() || member.trim().is_empty() {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            "archive member path must not be empty or whitespace-only",
        ));
    }

    if member.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            "archive member path contains a NUL or ASCII control character",
        ));
    }

    if member.contains('\\') {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            format!("archive member `{member}` contains a backslash separator"),
        ));
    }

    if member.starts_with('/') {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            format!("archive member `{member}` must not start with `/`"),
        ));
    }

    if has_drive_prefix(member)
        || Path::new(member)
            .components()
            .any(|c| matches!(c, Component::Prefix(_)))
    {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            format!("archive member `{member}` must not contain a drive prefix"),
        ));
    }

    let mut normalized = PathBuf::new();
    for segment in member.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            return Err(NltkError::security_violation(
                SecurityErrorKind::InvalidArchiveEntry,
                format!("archive member `{member}` contains parent traversal `..`"),
            ));
        }
        if has_drive_prefix(segment) {
            return Err(NltkError::security_violation(
                SecurityErrorKind::InvalidArchiveEntry,
                format!("archive member `{member}` contains drive prefix in segment `{segment}`"),
            ));
        }
        if segment.ends_with('.') || segment.ends_with(' ') {
            return Err(NltkError::security_violation(
                SecurityErrorKind::InvalidArchiveEntry,
                format!(
                    "archive member `{member}` has segment `{segment}` ending with `.` or space"
                ),
            ));
        }
        if reject_windows_reserved_devices && is_windows_reserved_device_name(segment) {
            return Err(NltkError::security_violation(
                SecurityErrorKind::InvalidArchiveEntry,
                format!("archive member `{member}` uses reserved Windows device name `{segment}`"),
            ));
        }
        normalized.push(segment);
    }

    if normalized.as_os_str().is_empty() {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            format!("archive member `{member}` normalizes to an empty path"),
        ));
    }

    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nltk_infra_pathsec_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn safe_root_resolves_contained_existing_and_nonexistent_paths() {
        let base = temp_test_dir("contained");
        let sub = base.join("corpora/sample");
        fs::create_dir_all(&sub).unwrap();
        let file = sub.join("readme.txt");
        fs::write(&file, "hello").unwrap();

        let root = SafeRoot::new(&base).unwrap();
        let existing = root.resolve("corpora/sample/readme.txt").unwrap();
        assert_eq!(existing.as_path(), fs::canonicalize(&file).unwrap());

        let future = root.resolve("corpora/sample/new_dir/out.txt").unwrap();
        assert!(future.as_path().starts_with(root.as_path()));
        assert!(future.into_path_buf().ends_with("new_dir/out.txt"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn safe_root_rejects_traversal_absolute_and_nul() {
        let base = temp_test_dir("traversal");
        let root = SafeRoot::new(&base).unwrap();

        for bad in ["../escape", "a/../../escape", "/etc/passwd", "bad\0path"] {
            let err = root.resolve(bad).unwrap_err();
            assert!(
                matches!(
                    err,
                    NltkError::SecurityViolation {
                        kind: SecurityErrorKind::PathTraversal,
                        ..
                    }
                ),
                "expected PathTraversal for `{bad}`, got {err:?}"
            );
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn safe_root_blocks_symlink_escape() {
        use std::os::unix::fs::symlink;

        let base = temp_test_dir("symlink_root");
        let outside = temp_test_dir("symlink_outside");
        let outside_file = outside.join("secret.txt");
        fs::write(&outside_file, "secret").unwrap();

        symlink(&outside, base.join("link_dir")).unwrap();
        symlink(outside.join("missing_target"), base.join("dangling_link")).unwrap();

        let root = SafeRoot::new(&base).unwrap();

        let err_existing = root.resolve("link_dir/secret.txt").unwrap_err();
        assert!(matches!(
            err_existing,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::SymlinkEscape,
                ..
            }
        ));

        let err_future = root.resolve("link_dir/new_file.txt").unwrap_err();
        assert!(matches!(
            err_future,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::SymlinkEscape,
                ..
            }
        ));

        let err_dangling = root.resolve("dangling_link").unwrap_err();
        assert!(matches!(
            err_dangling,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::SymlinkEscape,
                ..
            }
        ));

        let _ = fs::remove_dir_all(&base);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn archive_member_validation_enforces_all_security_rules() {
        assert_eq!(
            validate_archive_member_path("corpora/brown/ca01").unwrap(),
            PathBuf::from("corpora/brown/ca01")
        );
        assert_eq!(
            validate_archive_member_path("./corpora/brown/ca01").unwrap(),
            PathBuf::from("corpora/brown/ca01")
        );

        let rejected = [
            "",
            "   ",
            ".",
            "./",
            "a\0b",
            "a\nb",
            "a\tb",
            "a\x7fb",
            r"a\b",
            "/etc/passwd",
            "C:foo",
            "C:/windows/win.ini",
            "a/C:evil",
            "../evil",
            "a/../evil",
            "dir/file.",
            "dir/file ",
            "dir./file",
            "CON",
            "con.txt",
            "sub/NUL.tar.gz",
            "sub/com1",
            "sub/LPT9.bin",
            "sub/conin$",
            "sub/CONOUT$.txt",
            "sub/PRN",
            "sub/aux.json",
        ];

        for bad in rejected {
            let err = validate_archive_member_path(bad).unwrap_err();
            assert!(
                matches!(
                    err,
                    NltkError::SecurityViolation {
                        kind: SecurityErrorKind::InvalidArchiveEntry,
                        ..
                    }
                ),
                "expected InvalidArchiveEntry for `{bad:?}`, got {err:?}"
            );
        }
    }
}
