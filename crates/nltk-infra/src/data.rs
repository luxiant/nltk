//! Thread-safe NLTK resource locator, path pointers, and format decoder inversion boundary.
//!
//! Replaces Python `nltk.data`'s global search list and implicit pickle loading with an
//! injected, `Send + Sync` [`DataFinder`], sandboxed [`PathPointer`] handles
//! ([`FileSystemPathPointer`] and [`ZipFilePathPointer`]), and caller-supplied
//! [`ResourceDecoder`] implementations. Requests for `.pickle` and `.pkl` formats are
//! rejected before disk I/O with [`SecurityErrorKind::UnsafeDeserialization`].
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_infra::data::{DataFinder, ResourceFormat};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! assert_eq!(ResourceFormat::from_resource_name("taggers/model.json")?, ResourceFormat::Json);
//! assert!(ResourceFormat::from_resource_name("taggers/old.pickle").is_err());
//!
//! let finder = DataFinder::new(Vec::new());
//! assert!(finder.find("corpora/missing/file.txt").is_err());
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::archive;
use crate::error::{NltkError, Result, SecurityErrorKind};
use crate::pathsec::{SafePath, SafeRoot, validate_archive_member_path_readonly};

// DD:DQ-21 — Re-export ArchiveLimits and default bounds without exposing external zip crate types.
pub use crate::archive::{
    ArchiveLimits, DEFAULT_MAX_ARCHIVE_ENTRIES, DEFAULT_MAX_ARCHIVE_ENTRY_BYTES,
    DEFAULT_MAX_ARCHIVE_TOTAL_BYTES, DEFAULT_MAX_COMPRESSION_RATIO,
};

// DD:DQ-20 — Bound automatic `.zip` fallback search depth to match upstream NLTK CWE-407 guard.
/// Maximum number of leading path components attempted during automatic `.zip` fallback lookup.
pub const MAX_ZIP_FALLBACK_DEPTH: usize = 8;

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-19 — Restrict layer-0 built-in formats to 5 safe variants and reject pickle at type level.
// DD:rej:pickle-deserialization — Reject `.pickle` and `.pkl` requests with UnsafeDeserialization.
/// Built-in layer-0 resource formats recognized by [`DataFinder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ResourceFormat {
    /// Uninterpreted raw byte stream.
    Raw,
    /// UTF-8 text document.
    Text,
    /// Plain JSON document.
    Json,
    /// Whitelist-tagged JSON document (`jsontags`).
    JsonTags,
    /// Tab-separated table data (`tabdata`).
    TabData,
}

impl ResourceFormat {
    /// Infer the layer-0 resource format from a resource name's file extension.
    ///
    /// Performs ASCII case-insensitive extension matching and inspects the preceding extension
    /// when the name ends with `.gz`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::UnsafeDeserialization`] if `name` uses a `.pickle` or `.pkl`
    /// extension (including `.gz`-wrapped forms).
    pub fn from_resource_name(name: &str) -> Result<Self> {
        let leaf = name
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(name)
            .trim_end_matches('/');
        let lower = leaf.to_ascii_lowercase();
        let effective = lower.strip_suffix(".gz").unwrap_or(&lower);
        let ext = effective.rsplit_once('.').map(|(_, ext)| ext);

        match ext {
            Some("pickle" | "pkl") => Err(NltkError::security_violation(
                SecurityErrorKind::UnsafeDeserialization,
                format!("refusing unsafe pickle resource `{name}`"),
            )),
            Some("txt" | "text") => Ok(Self::Text),
            Some("json") => Ok(Self::Json),
            Some("jsontags") => Ok(Self::JsonTags),
            Some("tab" | "tsv") => Ok(Self::TabData),
            _ => Ok(Self::Raw),
        }
    }
}

// DD:DQ-19 — Invert dependency direction so higher-layer crates plug domain decoders into DataFinder.
/// Format decoder trait implemented by higher-layer crates to parse loaded resource bytes.
pub trait ResourceDecoder: Send + Sync {
    /// Decoded domain output type.
    type Output;

    /// Decode raw resource `bytes` associated with `resource_name`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] variant describing why `bytes` could not be
    /// decoded according to this format decoder's grammar or schema.
    fn decode(&self, bytes: &[u8], resource_name: &str) -> Result<Self::Output>;
}

// DD:DQ-20 — Represent verified filesystem resource pointers backed by SafePath.
/// Pointer to a sandbox-verified file or directory on the local filesystem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileSystemPathPointer {
    path: SafePath,
}

impl FileSystemPathPointer {
    // DD:DQ-72 — Construct a FileSystemPathPointer from a verified SafePath.
    /// Construct a pointer wrapping an already-validated [`SafePath`].
    pub fn from_safe_path(path: SafePath) -> Self {
        Self { path }
    }

    /// Borrow the verified filesystem path.
    pub fn path(&self) -> &Path {
        self.path.as_path()
    }

    /// Borrow the underlying [`SafePath`].
    pub fn safe_path(&self) -> &SafePath {
        &self.path
    }

    /// Read all bytes from this filesystem resource.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Io`] if the file cannot be read.
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        fs::read(self.path.as_path()).map_err(|err| {
            NltkError::io(
                format!("reading resource `{}`", self.path.as_path().display()),
                err,
            )
        })
    }

    /// Read this filesystem resource as a UTF-8 string.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Io`] if the file cannot be read, or
    /// [`NltkError::Serialization`] if the bytes are not valid UTF-8.
    pub fn read_text(&self) -> Result<String> {
        let bytes = self.read_bytes()?;
        String::from_utf8(bytes).map_err(|err| {
            NltkError::serialization(
                "utf-8",
                format!(
                    "resource `{}` is not valid UTF-8: {err}",
                    self.path.as_path().display()
                ),
            )
        })
    }

    // DD:DQ-72 — Enumerate validated relative files under a filesystem corpus directory.
    /// Enumerate regular files under this directory in deterministic `/`-normalized sorted order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Io`],
    /// [`NltkError::InvalidArgument`], or
    /// [`NltkError::SecurityViolation`] if the directory
    /// cannot be opened, is not a directory, or exceeds `max_files`.
    pub fn list_files(&self, max_files: usize) -> Result<Vec<String>> {
        let root = SafeRoot::new(self.path.as_path())?;
        list_dir_files(&root, max_files)
    }
}

// DD:DQ-20 — Represent verified ZIP archive member pointers backed by SafePath.
/// Pointer to a validated entry inside a sandbox-verified ZIP archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipFilePathPointer {
    archive_path: SafePath,
    entry: String,
}

impl ZipFilePathPointer {
    // DD:DQ-72 — Construct a ZipFilePathPointer from a verified archive SafePath and optional prefix.
    /// Construct a validated ZIP pointer for `archive_path` and optional internal `entry` prefix.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::InvalidArchiveEntry`] if `entry` fails read-only archive member
    /// path validation or contains non-UTF-8 components.
    pub fn new(archive_path: SafePath, entry: impl Into<String>) -> Result<Self> {
        let raw_entry = entry.into();
        let trimmed = raw_entry.trim_matches('/');
        let normalized = if trimmed.is_empty() {
            String::new()
        } else {
            let validated = validate_archive_member_path_readonly(trimmed)?;
            let mut parts = Vec::new();
            for comp in validated.components() {
                if let Component::Normal(os) = comp {
                    let seg = os.to_str().ok_or_else(|| {
                        NltkError::security_violation(
                            SecurityErrorKind::InvalidArchiveEntry,
                            format!("non-UTF-8 archive member `{raw_entry}`"),
                        )
                    })?;
                    parts.push(seg);
                }
            }
            parts.join("/")
        };
        Ok(Self {
            archive_path,
            entry: normalized,
        })
    }

    /// Borrow the verified filesystem path of the enclosing `.zip` archive.
    pub fn archive_path(&self) -> &Path {
        self.archive_path.as_path()
    }

    /// Return the normalized member path inside the `.zip` archive.
    pub fn entry(&self) -> &str {
        &self.entry
    }

    /// Read all bytes of this archive entry under `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Io`],
    /// [`NltkError::Lookup`],
    /// [`NltkError::SecurityViolation`], or
    /// [`NltkError::Serialization`] if the archive cannot be
    /// opened, the entry is missing, or `limits` are exceeded.
    pub fn read_bytes(&self, limits: &ArchiveLimits) -> Result<Vec<u8>> {
        archive::read_entry_bytes(self.archive_path.as_path(), &self.entry, limits)
    }

    /// Read this archive entry as a UTF-8 string under `limits`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`ZipFilePathPointer::read_bytes`] and returns
    /// [`NltkError::Serialization`] if the entry bytes are not
    /// valid UTF-8.
    pub fn read_text(&self, limits: &ArchiveLimits) -> Result<String> {
        let bytes = self.read_bytes(limits)?;
        String::from_utf8(bytes).map_err(|err| {
            NltkError::serialization(
                "utf-8",
                format!(
                    "archive resource `{}/{}` is not valid UTF-8: {err}",
                    self.archive_path.as_path().display(),
                    self.entry
                ),
            )
        })
    }

    // DD:DQ-72 — Join a validated relative member path under this ZIP directory pointer.
    /// Join a validated relative member path onto this ZIP pointer.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::InvalidArchiveEntry`] if `relative` violates archive member path
    /// rules or contains non-UTF-8 segments.
    pub fn join(&self, relative: &str) -> Result<Self> {
        let validated = validate_archive_member_path_readonly(relative)?;
        let mut parts = Vec::new();
        for comp in validated.components() {
            if let Component::Normal(os) = comp {
                let seg = os.to_str().ok_or_else(|| {
                    NltkError::security_violation(
                        SecurityErrorKind::InvalidArchiveEntry,
                        format!("non-UTF-8 archive member `{relative}`"),
                    )
                })?;
                parts.push(seg);
            }
        }
        let rel_norm = parts.join("/");
        let base = self.entry.trim_matches('/');
        let joined = if base.is_empty() {
            rel_norm
        } else if rel_norm.is_empty() {
            base.to_owned()
        } else {
            format!("{base}/{rel_norm}")
        };
        Ok(Self {
            archive_path: self.archive_path.clone(),
            entry: joined,
        })
    }

    // DD:DQ-72 — Enumerate validated relative files under this ZIP entry prefix deterministically.
    /// Enumerate regular files under this ZIP prefix in deterministic `/`-normalized sorted order.
    ///
    /// # Errors
    ///
    /// Propagates archive opening, limit, and `max_files` errors from [`list_zip_files`].
    pub fn list_files(&self, limits: &ArchiveLimits, max_files: usize) -> Result<Vec<String>> {
        list_zip_files(self.archive_path.as_path(), &self.entry, limits, max_files)
    }
}

// DD:DQ-16 — Mark PathPointer as #[non_exhaustive] to support future storage backends.
// DD:DQ-20 — Unify filesystem and ZIP resource pointers behind PathPointer.
/// Handle to a located NLTK resource on disk or inside a ZIP archive.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PathPointer {
    /// Resource located directly on the local filesystem.
    FileSystem(FileSystemPathPointer),
    /// Resource located inside a ZIP archive.
    Zip(ZipFilePathPointer),
}

impl PathPointer {
    /// Read raw bytes from this resource using `limits` for ZIP entries.
    ///
    /// # Errors
    ///
    /// Propagates filesystem or archive reading errors from [`FileSystemPathPointer::read_bytes`]
    /// or [`ZipFilePathPointer::read_bytes`].
    pub fn read_bytes(&self, limits: &ArchiveLimits) -> Result<Vec<u8>> {
        match self {
            Self::FileSystem(ptr) => ptr.read_bytes(),
            Self::Zip(ptr) => ptr.read_bytes(limits),
        }
    }

    /// Read UTF-8 text from this resource using `limits` for ZIP entries.
    ///
    /// # Errors
    ///
    /// Propagates reading and UTF-8 decoding errors from [`FileSystemPathPointer::read_text`]
    /// or [`ZipFilePathPointer::read_text`].
    pub fn read_text(&self, limits: &ArchiveLimits) -> Result<String> {
        match self {
            Self::FileSystem(ptr) => ptr.read_text(),
            Self::Zip(ptr) => ptr.read_text(limits),
        }
    }

    /// Return a human-readable display string describing this pointer's location.
    pub fn display_path(&self) -> String {
        match self {
            Self::FileSystem(ptr) => ptr.path().display().to_string(),
            Self::Zip(ptr) => {
                if ptr.entry().is_empty() {
                    ptr.archive_path().display().to_string()
                } else {
                    format!("{}/{}", ptr.archive_path().display(), ptr.entry())
                }
            }
        }
    }
}

// DD:F-3 — Eliminate mutable global nltk.data.path in favor of an immutable Send + Sync DataFinder.
// DD:DQ-20 — Hold immutable search roots and archive limits inside DataFinder.
/// Thread-safe, immutable locator and loader for NLTK data resources.
#[derive(Debug, Clone)]
pub struct DataFinder {
    search_paths: Vec<PathBuf>,
    archive_limits: ArchiveLimits,
}

impl Default for DataFinder {
    fn default() -> Self {
        Self::from_env()
    }
}

impl DataFinder {
    /// Create a [`DataFinder`] searching the provided directories or `.zip` archives in order.
    pub fn new(search_paths: Vec<PathBuf>) -> Self {
        Self {
            search_paths,
            archive_limits: ArchiveLimits::default(),
        }
    }

    // DD:DQ-20 — Collect NLTK_DATA and standard platform candidate directories deterministically.
    /// Construct a [`DataFinder`] from the `NLTK_DATA` environment variable and standard OS paths.
    pub fn from_env() -> Self {
        let mut candidates: Vec<PathBuf> = Vec::new();

        if let Some(env_paths) = env::var_os("NLTK_DATA") {
            for entry in env::split_paths(&env_paths) {
                if !entry.as_os_str().is_empty() {
                    push_unique_path(&mut candidates, entry);
                }
            }
        }

        if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
            let home_path = PathBuf::from(home);
            if !home_path.as_os_str().is_empty() {
                push_unique_path(&mut candidates, home_path.join("nltk_data"));
            }
        }

        #[cfg(windows)]
        {
            if let Some(appdata) = env::var_os("APPDATA") {
                push_unique_path(&mut candidates, PathBuf::from(appdata).join("nltk_data"));
            }
            for fixed in [r"C:\nltk_data", r"D:\nltk_data", r"E:\nltk_data"] {
                push_unique_path(&mut candidates, PathBuf::from(fixed));
            }
        }

        #[cfg(not(windows))]
        {
            for fixed in [
                "/usr/share/nltk_data",
                "/usr/local/share/nltk_data",
                "/usr/lib/nltk_data",
                "/usr/local/lib/nltk_data",
            ] {
                push_unique_path(&mut candidates, PathBuf::from(fixed));
            }
        }

        Self::new(candidates)
    }

    // DD:DQ-16 — Provide builder-style archive limit configuration on DataFinder.
    /// Override the [`ArchiveLimits`] applied when reading resources inside `.zip` archives.
    pub fn with_archive_limits(mut self, limits: ArchiveLimits) -> Self {
        self.archive_limits = limits;
        self
    }

    /// Borrow the active [`ArchiveLimits`].
    pub fn archive_limits(&self) -> &ArchiveLimits {
        &self.archive_limits
    }

    /// Borrow the ordered search paths configured on this finder.
    pub fn search_paths(&self) -> &[PathBuf] {
        &self.search_paths
    }

    // DD:DQ-20 — Resolve nltk: and sandboxed file: resources with automatic `.zip` fallback.
    /// Locate a resource across configured search paths and return its [`PathPointer`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] if
    /// `resource_name` is empty or uses an unsupported scheme,
    /// [`NltkError::SecurityViolation`] if path traversal
    /// or symlink escape is attempted, or [`NltkError::Lookup`] if
    /// no configured search path contains the resource.
    pub fn find(&self, resource_name: &str) -> Result<PathPointer> {
        if resource_name.is_empty() || resource_name.trim().is_empty() {
            return Err(NltkError::invalid_argument(
                "resource_name",
                "resource name must not be empty",
            ));
        }

        match parse_scheme(resource_name)? {
            ResourceScheme::Nltk(rel) => self.find_nltk_resource(rel, resource_name),
            ResourceScheme::File(raw_path) => self.find_file_resource(raw_path, resource_name),
        }
    }

    // DD:DQ-19 — Reject pickle resources before disk I/O when loading raw bytes.
    /// Locate and read raw bytes for `resource_name`, rejecting `.pickle`/`.pkl` requests first.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::UnsafeDeserialization`] for pickle extensions, or propagates errors
    /// from [`DataFinder::find`] and [`PathPointer::read_bytes`].
    pub fn load_bytes(&self, resource_name: &str) -> Result<Vec<u8>> {
        let _ = ResourceFormat::from_resource_name(resource_name)?;
        let pointer = self.find(resource_name)?;
        pointer.read_bytes(&self.archive_limits)
    }

    // DD:DQ-19 — Reject pickle resources before disk I/O when loading UTF-8 text.
    /// Locate and read UTF-8 text for `resource_name`, rejecting `.pickle`/`.pkl` requests first.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::UnsafeDeserialization`] for pickle extensions, or propagates errors
    /// from [`DataFinder::find`] and [`PathPointer::read_text`].
    pub fn load_text(&self, resource_name: &str) -> Result<String> {
        let _ = ResourceFormat::from_resource_name(resource_name)?;
        let pointer = self.find(resource_name)?;
        pointer.read_text(&self.archive_limits)
    }

    // DD:DQ-19 — Load resource bytes and invoke a caller-supplied ResourceDecoder.
    /// Locate `resource_name`, read its bytes, and decode them with `decoder`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`DataFinder::load_bytes`] and [`ResourceDecoder::decode`].
    pub fn load_with<D: ResourceDecoder>(
        &self,
        resource_name: &str,
        decoder: &D,
    ) -> Result<D::Output> {
        let bytes = self.load_bytes(resource_name)?;
        decoder.decode(&bytes, resource_name)
    }

    fn find_file_resource(&self, raw_path: &str, original: &str) -> Result<PathPointer> {
        if has_forbidden_control_or_fragment(raw_path) {
            return Err(NltkError::security_violation(
                SecurityErrorKind::PathTraversal,
                format!("unsafe control or URL fragment character in `{original}`"),
            ));
        }

        let decoded = percent_decode_once(raw_path)?;
        if has_forbidden_control_or_fragment(&decoded) || decoded.contains('\\') {
            return Err(NltkError::security_violation(
                SecurityErrorKind::PathTraversal,
                format!("unsafe path characters in `{original}`"),
            ));
        }

        let stripped = normalize_file_scheme_path(&decoded);
        let candidate = PathBuf::from(&stripped);
        if candidate
            .components()
            .any(|c| matches!(c, Component::ParentDir))
        {
            return Err(NltkError::security_violation(
                SecurityErrorKind::PathTraversal,
                format!("parent traversal (`..`) is forbidden in `{original}`"),
            ));
        }

        let mut saw_symlink_escape = false;
        let mut inside_root_but_missing = false;

        for search_dir in &self.search_paths {
            let Ok(safe_root) = SafeRoot::new(search_dir) else {
                continue;
            };

            let rel_within_root = if let Ok(rel) = candidate.strip_prefix(search_dir) {
                Some(rel.to_path_buf())
            } else if let Ok(rel) = candidate.strip_prefix(safe_root.as_path()) {
                Some(rel.to_path_buf())
            } else if candidate.exists() {
                match fs::canonicalize(&candidate) {
                    Ok(canon) => canon
                        .strip_prefix(safe_root.as_path())
                        .ok()
                        .map(Path::to_path_buf),
                    Err(_) => None,
                }
            } else {
                None
            };

            if let Some(rel) = rel_within_root {
                match safe_root.resolve(&rel) {
                    Ok(safe_path) => {
                        if safe_path.as_path().exists() {
                            return Ok(PathPointer::FileSystem(FileSystemPathPointer {
                                path: safe_path,
                            }));
                        }
                        inside_root_but_missing = true;
                    }
                    Err(NltkError::SecurityViolation {
                        kind: SecurityErrorKind::SymlinkEscape,
                        ..
                    }) => {
                        saw_symlink_escape = true;
                    }
                    Err(err) => return Err(err),
                }
            }
        }

        if saw_symlink_escape {
            return Err(NltkError::security_violation(
                SecurityErrorKind::SymlinkEscape,
                format!("file resource `{original}` escapes allowed data root via symbolic link"),
            ));
        }

        if inside_root_but_missing {
            return Err(NltkError::lookup(
                original,
                self.search_paths.clone(),
                "file resource does not exist inside configured data roots",
            ));
        }

        Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!("file resource `{original}` is outside all configured data roots"),
        ))
    }

    fn find_nltk_resource(&self, raw_rel: &str, original: &str) -> Result<PathPointer> {
        let normalized = validate_nltk_resource_path(raw_rel, original)?;

        if let Some(pointer) = self.search_once(&normalized)? {
            return Ok(pointer);
        }

        // Automatic `.zip` fallback when the resource name does not already specify a `.zip`.
        if split_zip_resource(&normalized).is_none() {
            let trailing_slash = normalized.ends_with('/');
            let trimmed = normalized.trim_end_matches('/');
            let pieces: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
            let depth = pieces.len().min(MAX_ZIP_FALLBACK_DEPTH);

            for i in 0..depth {
                let mut modified_parts: Vec<String> = Vec::with_capacity(pieces.len() + 1);
                for part in &pieces[..i] {
                    modified_parts.push((*part).to_owned());
                }
                modified_parts.push(format!("{}.zip", pieces[i]));
                for part in &pieces[i..] {
                    modified_parts.push((*part).to_owned());
                }
                let mut modified = modified_parts.join("/");
                if trailing_slash {
                    modified.push('/');
                }
                if let Some(pointer) = self.search_once(&modified)? {
                    return Ok(pointer);
                }
            }
        }

        Err(NltkError::lookup(
            original,
            self.search_paths.clone(),
            "resource not found in configured search paths",
        ))
    }

    fn search_once(&self, normalized_name: &str) -> Result<Option<PathPointer>> {
        let zip_split = split_zip_resource(normalized_name);

        for search_path in &self.search_paths {
            if is_existing_zip_file(search_path) {
                let Some(parent) = search_path.parent() else {
                    continue;
                };
                let Some(file_name) = search_path.file_name() else {
                    continue;
                };
                let Ok(root) = SafeRoot::new(parent) else {
                    continue;
                };
                let safe_zip = root.resolve(file_name)?;
                if archive::contains_entry_or_dir(
                    safe_zip.as_path(),
                    normalized_name,
                    &self.archive_limits,
                )? {
                    return Ok(Some(PathPointer::Zip(ZipFilePathPointer {
                        archive_path: safe_zip,
                        entry: normalized_name.to_owned(),
                    })));
                }
                continue;
            }

            let Ok(safe_root) = SafeRoot::new(search_path) else {
                continue;
            };

            if let Some((zip_rel, entry_rel)) = &zip_split {
                let safe_zip = safe_root.resolve(zip_rel)?;
                if safe_zip.as_path().is_file()
                    && archive::contains_entry_or_dir(
                        safe_zip.as_path(),
                        entry_rel,
                        &self.archive_limits,
                    )?
                {
                    return Ok(Some(PathPointer::Zip(ZipFilePathPointer {
                        archive_path: safe_zip,
                        entry: entry_rel.clone(),
                    })));
                }
            } else {
                let rel_for_fs = normalized_name.trim_end_matches('/');
                let safe_path = safe_root.resolve(rel_for_fs)?;
                if safe_path.as_path().exists() {
                    return Ok(Some(PathPointer::FileSystem(FileSystemPathPointer {
                        path: safe_path,
                    })));
                }
            }
        }

        Ok(None)
    }
}

enum ResourceScheme<'a> {
    Nltk(&'a str),
    File(&'a str),
}

fn parse_scheme(resource_name: &str) -> Result<ResourceScheme<'_>> {
    if let Some((scheme, rest)) = resource_name.split_once(':') {
        let lower = scheme.to_ascii_lowercase();
        if scheme.len() == 1 && scheme.bytes().all(|b| b.is_ascii_alphabetic()) {
            // Bare Windows drive path like `C:/foo` is rejected as PathTraversal.
            return Err(NltkError::security_violation(
                SecurityErrorKind::PathTraversal,
                format!("drive-prefixed resource path `{resource_name}` is forbidden"),
            ));
        }
        match lower.as_str() {
            "nltk" => Ok(ResourceScheme::Nltk(rest)),
            "file" => Ok(ResourceScheme::File(rest)),
            "http" | "https" | "ftp" => Err(NltkError::invalid_argument(
                "resource_name",
                format!("network URL scheme `{scheme}:` is not supported by DataFinder::find"),
            )),
            _ => Err(NltkError::security_violation(
                SecurityErrorKind::PathTraversal,
                format!("unsupported or unsafe colon-prefixed resource `{resource_name}`"),
            )),
        }
    } else {
        Ok(ResourceScheme::Nltk(resource_name))
    }
}

fn has_forbidden_control_or_fragment(s: &str) -> bool {
    s.chars().any(|ch| {
        let cp = ch as u32;
        cp <= 0x1F
            || cp == 0x7F
            || cp == 0x85
            || cp == 0x2028
            || cp == 0x2029
            || ch == '#'
            || ch == '?'
    })
}

fn has_unsafe_nltk_chars(s: &str) -> bool {
    has_forbidden_control_or_fragment(s)
        || s.starts_with('/')
        || s.contains('\\')
        || s.contains(':')
        || s.contains('|')
}

fn has_unsafe_nltk_segments(s: &str) -> bool {
    let trimmed = s.trim_end_matches('/');
    for seg in trimmed.split('/') {
        if seg.is_empty() {
            continue;
        }
        if seg == ".." || seg.chars().all(|c| c == '.' || c == ' ') {
            return true;
        }
    }
    false
}

fn percent_decode_once(input: &str) -> Result<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::PathTraversal,
                    format!("malformed percent-encoding in `{input}`"),
                ));
            }
            let hi = hex_nibble(bytes[i + 1]);
            let lo = hex_nibble(bytes[i + 2]);
            match (hi, lo) {
                (Some(h), Some(l)) => {
                    out.push((h << 4) | l);
                    i += 3;
                }
                _ => {
                    return Err(NltkError::security_violation(
                        SecurityErrorKind::PathTraversal,
                        format!("invalid hex escape in `{input}`"),
                    ));
                }
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }

    String::from_utf8(out).map_err(|_| {
        NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!("percent-decoded resource path `{input}` is not valid UTF-8"),
        )
    })
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn validate_nltk_resource_path(raw_rel: &str, original: &str) -> Result<String> {
    if raw_rel.is_empty() || raw_rel.trim().is_empty() {
        return Err(NltkError::invalid_argument(
            "resource_name",
            format!("resource path `{original}` must not be empty"),
        ));
    }

    if has_unsafe_nltk_chars(raw_rel) || has_unsafe_nltk_segments(raw_rel) {
        return Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!("unsafe resource path `{original}`"),
        ));
    }

    let decoded = percent_decode_once(raw_rel)?;
    if has_unsafe_nltk_chars(&decoded) || has_unsafe_nltk_segments(&decoded) {
        return Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!("encoded traversal or unsafe character in `{original}`"),
        ));
    }

    let trailing_slash = decoded.ends_with('/');
    let parts: Vec<&str> = decoded
        .trim_end_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        return Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!("resource path `{original}` normalizes to empty"),
        ));
    }

    let mut normalized = parts.join("/");
    if trailing_slash {
        normalized.push('/');
    }
    Ok(normalized)
}

fn normalize_file_scheme_path(raw: &str) -> String {
    if let Some(after_slashes) = raw.strip_prefix("//") {
        // `file:///abs/path` -> `/abs/path`; `file:///C:/path` -> `C:/path` on Windows.
        if cfg!(windows) {
            let bytes = after_slashes.as_bytes();
            if bytes.len() >= 3
                && bytes[0] == b'/'
                && bytes[1].is_ascii_alphabetic()
                && bytes[2] == b':'
            {
                return after_slashes[1..].to_owned();
            }
        }
        after_slashes.to_owned()
    } else {
        raw.to_owned()
    }
}

fn split_zip_resource(normalized: &str) -> Option<(String, String)> {
    let trailing_slash = normalized.ends_with('/');
    let trimmed = normalized.trim_end_matches('/');
    let parts: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    for (idx, part) in parts.iter().enumerate() {
        if part.to_ascii_lowercase().ends_with(".zip") {
            let zip_rel = parts[..=idx].join("/");
            let mut entry = parts[idx + 1..].join("/");
            if trailing_slash && !entry.is_empty() {
                entry.push('/');
            }
            return Some((zip_rel, entry));
        }
    }
    None
}

fn is_existing_zip_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
}

fn push_unique_path(list: &mut Vec<PathBuf>, path: PathBuf) {
    if !list.iter().any(|existing| existing == &path) {
        list.push(path);
    }
}

// DD:DQ-72 — Enumerate regular files inside SafeRoot deterministically while skipping escaping symlinks.
/// Recursively enumerate regular files inside `root` in deterministic `/`-normalized sorted order.
///
/// Symbolic links that resolve outside `root` (or broken symlinks) are skipped during enumeration
/// while direct access through [`SafeRoot::resolve`] still rejects them with
/// [`SecurityErrorKind::SymlinkEscape`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] if `max_files == 0`
/// or the enumerated file count exceeds `max_files`, [`NltkError::Io`] if
/// directory entries cannot be read, or
/// [`NltkError::SecurityViolation`] if a path fails sandbox
/// validation.
pub fn list_dir_files(root: &SafeRoot, max_files: usize) -> Result<Vec<String>> {
    let mut files = BTreeSet::new();
    let mut visited_dirs = BTreeSet::new();
    visited_dirs.insert(root.as_path().to_path_buf());
    let mut stack: Vec<(PathBuf, String)> = vec![(root.as_path().to_path_buf(), String::new())];

    while let Some((dir_path, rel_prefix)) = stack.pop() {
        let entries = fs::read_dir(&dir_path).map_err(|err| {
            NltkError::io(format!("listing directory `{}`", dir_path.display()), err)
        })?;

        let mut dir_items: Vec<(String, PathBuf)> = Vec::new();
        for item in entries {
            let entry = item.map_err(|err| {
                NltkError::io(
                    format!("reading directory entry in `{}`", dir_path.display()),
                    err,
                )
            })?;
            let Some(name) = entry.file_name().to_str().map(ToOwned::to_owned) else {
                continue;
            };
            dir_items.push((name, entry.path()));
        }
        dir_items.sort_by(|a, b| a.0.cmp(&b.0));

        for (name, _full_path) in dir_items {
            if name == ".svn" {
                continue;
            }
            let rel_str = if rel_prefix.is_empty() {
                name
            } else {
                format!("{rel_prefix}/{name}")
            };

            let resolved = match root.resolve(&rel_str) {
                Ok(safe) => safe,
                Err(NltkError::SecurityViolation {
                    kind: SecurityErrorKind::SymlinkEscape,
                    ..
                }) => {
                    continue;
                }
                Err(err) => return Err(err),
            };

            let meta = match fs::metadata(resolved.as_path()) {
                Ok(m) => m,
                Err(_) => continue,
            };

            if meta.is_dir() {
                if let Ok(canon) = fs::canonicalize(resolved.as_path())
                    && canon.starts_with(root.as_path())
                    && visited_dirs.insert(canon.clone())
                {
                    stack.push((canon, rel_str));
                }
            } else if meta.is_file() {
                files.insert(rel_str);
                if files.len() > max_files {
                    return Err(NltkError::invalid_argument(
                        "max_files",
                        format!(
                            "directory `{}` file count exceeds maximum allowed ({max_files})",
                            root.as_path().display()
                        ),
                    ));
                }
            }
        }
    }

    Ok(files.into_iter().collect())
}

// DD:DQ-72 — Enumerate validated regular files inside a ZIP archive under `prefix` deterministically.
/// Enumerate regular files under `prefix` inside `zip_path` in deterministic `/`-normalized sorted
/// order, enforcing `limits` and `max_files`.
///
/// # Errors
///
/// Returns [`NltkError::Io`] if `zip_path` cannot be opened,
/// [`NltkError::InvalidArgument`] if `max_files` is exceeded,
/// or [`NltkError::SecurityViolation`] /
/// [`NltkError::Serialization`] if archive entries violate
/// `limits` or archive path safety checks.
pub fn list_zip_files(
    zip_path: &Path,
    prefix: &str,
    limits: &ArchiveLimits,
    max_files: usize,
) -> Result<Vec<String>> {
    archive::list_files_under_prefix(zip_path, prefix, limits, max_files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::build_test_zip;
    use crate::tabdata;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nltk_infra_data_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn path_to_file_url(path: &Path) -> String {
        let raw = path.to_string_lossy();
        let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
        let forward = stripped.replace('\\', "/");
        if forward.starts_with('/') {
            format!("file://{forward}")
        } else {
            format!("file:///{forward}")
        }
    }

    #[test]
    fn data_finder_and_pointers_are_send_sync() {
        assert_send_sync::<DataFinder>();
        assert_send_sync::<PathPointer>();
        assert_send_sync::<FileSystemPathPointer>();
        assert_send_sync::<ZipFilePathPointer>();
    }

    #[test]
    fn resource_format_infers_extensions_and_rejects_pickles() {
        assert_eq!(
            ResourceFormat::from_resource_name("corpora/sample/readme.txt").unwrap(),
            ResourceFormat::Text
        );
        assert_eq!(
            ResourceFormat::from_resource_name("corpora/sample/doc.TEXT.gz").unwrap(),
            ResourceFormat::Text
        );
        assert_eq!(
            ResourceFormat::from_resource_name("taggers/model.json").unwrap(),
            ResourceFormat::Json
        );
        assert_eq!(
            ResourceFormat::from_resource_name("taggers/model.jsontags").unwrap(),
            ResourceFormat::JsonTags
        );
        assert_eq!(
            ResourceFormat::from_resource_name("tokenizers/punkt_tab/collocations.tab").unwrap(),
            ResourceFormat::TabData
        );
        assert_eq!(
            ResourceFormat::from_resource_name("data/table.tsv").unwrap(),
            ResourceFormat::TabData
        );
        assert_eq!(
            ResourceFormat::from_resource_name("corpora/brown/ca01").unwrap(),
            ResourceFormat::Raw
        );

        for bad in [
            "tokenizers/punkt/english.pickle",
            "models/legacy.pkl",
            "models/legacy.PICKLE.gz",
            "models/legacy.pkl.gz",
        ] {
            let err = ResourceFormat::from_resource_name(bad).unwrap_err();
            assert!(
                matches!(
                    err,
                    NltkError::SecurityViolation {
                        kind: SecurityErrorKind::UnsafeDeserialization,
                        ..
                    }
                ),
                "expected UnsafeDeserialization for `{bad}`, got {err:?}"
            );
        }
    }

    #[test]
    fn finder_loads_filesystem_zip_fallback_and_custom_decoder() {
        let base = temp_dir("lookup");
        let text_dir = base.join("corpora/sample");
        fs::create_dir_all(&text_dir).unwrap();
        fs::write(text_dir.join("hello.txt"), "hello world").unwrap();

        let zip_dir = base.join("tokenizers");
        fs::create_dir_all(&zip_dir).unwrap();
        let zip_bytes = build_test_zip(&[("punkt_tab/english/abbrevs.tab", b"dr\t1\nmr\t2")]);
        fs::write(zip_dir.join("punkt_tab.zip"), &zip_bytes).unwrap();

        let finder = DataFinder::new(vec![base.clone()]);

        // Direct filesystem lookup via implicit and explicit `nltk:` schemes.
        let fs_ptr = finder.find("corpora/sample/hello.txt").unwrap();
        assert!(matches!(fs_ptr, PathPointer::FileSystem(_)));
        assert_eq!(
            finder.load_text("nltk:corpora/sample/hello.txt").unwrap(),
            "hello world"
        );

        // Automatic `.zip` fallback: `tokenizers/punkt_tab/english/abbrevs.tab`
        // resolves to `tokenizers/punkt_tab.zip` -> `punkt_tab/english/abbrevs.tab`.
        let zip_ptr = finder
            .find("tokenizers/punkt_tab/english/abbrevs.tab")
            .unwrap();
        assert!(matches!(zip_ptr, PathPointer::Zip(_)));
        assert!(zip_ptr.display_path().contains("punkt_tab.zip"));

        struct IntMapDecoder;
        impl ResourceDecoder for IntMapDecoder {
            type Output = std::collections::BTreeMap<String, i64>;

            fn decode(&self, bytes: &[u8], _resource_name: &str) -> Result<Self::Output> {
                let text = std::str::from_utf8(bytes)
                    .map_err(|err| NltkError::serialization("utf-8", err.to_string()))?;
                tabdata::decode_int_map(text)
            }
        }

        let decoded = finder
            .load_with("tokenizers/punkt_tab/english/abbrevs.tab", &IntMapDecoder)
            .unwrap();
        assert_eq!(decoded.get("dr"), Some(&1));
        assert_eq!(decoded.get("mr"), Some(&2));

        // Sandboxed `file://` inside configured search root succeeds.
        let abs_hello = fs::canonicalize(text_dir.join("hello.txt")).unwrap();
        let file_url = path_to_file_url(&abs_hello);
        assert_eq!(finder.load_text(&file_url).unwrap(), "hello world");

        // Missing resource returns Lookup with searched_paths preserved.
        let missing = finder.find("corpora/does_not_exist/file.txt").unwrap_err();
        match missing {
            NltkError::Lookup { searched_paths, .. } => {
                assert_eq!(searched_paths, vec![base.clone()]);
            }
            other => panic!("expected Lookup error, got {other:?}"),
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn finder_blocks_pickle_traversal_encoded_escape_external_file_and_network_schemes() {
        let base = temp_dir("security");
        let outside = temp_dir("outside");
        let secret = outside.join("secret.txt");
        fs::write(&secret, "top-secret").unwrap();

        let finder = DataFinder::new(vec![base.clone()]);

        // Pickle load is rejected before filesystem lookup.
        let pickle_err = finder
            .load_bytes("tokenizers/punkt/english.pickle")
            .unwrap_err();
        assert!(matches!(
            pickle_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeDeserialization,
                ..
            }
        ));

        // Traversal, backslash, control chars, fragment/query, and percent-encoded escapes fail.
        for bad in [
            "../outside/secret.txt",
            "nltk:../outside/secret.txt",
            "/etc/passwd",
            "nltk:/etc/passwd",
            r"corpora\evil.txt",
            "nltk:%2fetc%2fpasswd",
            "corpora/%2e%2e/secret.txt",
            "corpora/foo#bar",
            "corpora/foo?bar",
            "corpora/.. /secret.txt",
            "corpora/\nfoo.txt",
            "C:/windows/win.ini",
        ] {
            let err = finder.find(bad).unwrap_err();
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

        // `file:` outside registered data roots is rejected as PathTraversal.
        let external_url = path_to_file_url(&fs::canonicalize(&secret).unwrap());
        let ext_err = finder.find(&external_url).unwrap_err();
        assert!(matches!(
            ext_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::PathTraversal,
                ..
            }
        ));

        // Network URL schemes are rejected as InvalidArgument.
        for net in [
            "https://example.com/model.json",
            "http://example.com/model.json",
            "ftp://example.com/model.json",
        ] {
            let err = finder.find(net).unwrap_err();
            assert!(matches!(err, NltkError::InvalidArgument { .. }));
        }

        let _ = fs::remove_dir_all(&base);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn finder_enforces_zip_bomb_limits_on_read() {
        let base = temp_dir("zipbomb");
        let zip_dir = base.join("corpora");
        fs::create_dir_all(&zip_dir).unwrap();
        let zeros = vec![0u8; 256 * 1024];
        let bomb_zip = build_test_zip(&[("bomb/payload.txt", &zeros)]);
        fs::write(zip_dir.join("bomb.zip"), &bomb_zip).unwrap();

        let finder = DataFinder::new(vec![base.clone()])
            .with_archive_limits(ArchiveLimits::default().with_max_compression_ratio(50));
        let err = finder.load_bytes("corpora/bomb/payload.txt").unwrap_err();
        assert!(matches!(
            err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::InvalidArchiveEntry,
                ..
            }
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn list_dir_and_zip_files_enforce_order_limits_and_symlink_safety() {
        let base = temp_dir("list_files");
        let corpus_dir = base.join("corpus");
        fs::create_dir_all(corpus_dir.join("sub")).unwrap();
        fs::write(corpus_dir.join("b.txt"), b"b").unwrap();
        fs::write(corpus_dir.join("sub/a.txt"), b"a").unwrap();

        let outside = temp_dir("list_outside");
        fs::write(outside.join("secret.txt"), b"secret").unwrap();

        #[cfg(unix)]
        {
            let _ = std::os::unix::fs::symlink(&outside, corpus_dir.join("escape_link"));
        }

        let safe_root = SafeRoot::new(&corpus_dir).unwrap();
        let listed = list_dir_files(&safe_root, 100).unwrap();
        assert_eq!(listed, vec!["b.txt", "sub/a.txt"]);

        let limit_err = list_dir_files(&safe_root, 1).unwrap_err();
        assert!(matches!(limit_err, NltkError::InvalidArgument { .. }));

        let zip_bytes = build_test_zip(&[
            ("pkg/sub/z.txt", b"z"),
            ("pkg/a.txt", b"a"),
            ("other/x.txt", b"x"),
        ]);
        let zip_path = base.join("pkg.zip");
        fs::write(&zip_path, &zip_bytes).unwrap();
        let zip_listed = list_zip_files(&zip_path, "pkg", &ArchiveLimits::default(), 100).unwrap();
        assert_eq!(zip_listed, vec!["a.txt", "sub/z.txt"]);

        let _ = fs::remove_dir_all(&base);
        let _ = fs::remove_dir_all(&outside);
    }
}
