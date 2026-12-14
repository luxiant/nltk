//! Unified safe corpus roots, `CorpusReader` trait, and `CategoryMap` / `CategorizedCorpusReader`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;

use nltk_resf_infra::data::{DataFinder, PathPointer, ZipFilePathPointer, list_dir_files};
use nltk_resf_infra::pathsec::SafeRoot;
use nltk_resf_infra::redos::BoundedRegex;
use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-74 — Unify sandboxed filesystem directories and ZIP archive prefixes under CorpusRoot.
/// Unified safe handle to a corpus stored in a local directory or inside a ZIP archive.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CorpusRoot {
    /// Corpus stored directly inside a sandbox-verified filesystem directory.
    Directory(SafeRoot),
    /// Corpus stored under an optional entry prefix inside a verified ZIP archive.
    Zip(ZipFilePathPointer),
}

impl CorpusRoot {
    /// Open a filesystem directory as a sandboxed [`CorpusRoot`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::SecurityViolation`] when invalid or
    /// out-of-range arguments or security or resource-bound policies occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn from_dir(path: impl AsRef<Path>) -> Result<Self> {
        let root = SafeRoot::new(path.as_ref())?;
        Ok(Self::Directory(root))
    }

    /// Open a `.zip` archive (and optional internal prefix) as a [`CorpusRoot`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Lookup`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn from_zip(zip_path: impl AsRef<Path>, entry_prefix: impl Into<String>) -> Result<Self> {
        let zip_path = zip_path.as_ref();
        let parent = zip_path.parent().ok_or_else(|| {
            NltkError::invalid_argument(
                "zip_path",
                format!(
                    "zip archive path `{}` has no parent directory",
                    zip_path.display()
                ),
            )
        })?;
        let file_name = zip_path.file_name().ok_or_else(|| {
            NltkError::invalid_argument(
                "zip_path",
                format!("zip archive path `{}` has no file name", zip_path.display()),
            )
        })?;
        let parent_dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let parent_root = SafeRoot::new(parent_dir)?;
        let safe_zip = parent_root.resolve(file_name)?;
        if !safe_zip.as_path().is_file() {
            return Err(NltkError::lookup(
                zip_path.display().to_string(),
                vec![parent_root.as_path().to_path_buf()],
                "zip archive file does not exist",
            ));
        }
        let ptr = ZipFilePathPointer::new(safe_zip, entry_prefix)?;
        Ok(Self::Zip(ptr))
    }

    // DD:DQ-76 — Transparently locate directory or `.zip` corpus roots via DataFinder.
    /// Locate a corpus root via `finder` (for example, `"corpora/brown"`), transparently falling
    /// back to `.zip` archives using default [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], or [`NltkError::Domain`] if input validation, security/resource
    /// limits, or processing constraints fail.
    pub fn open(finder: &DataFinder, resource_name: &str) -> Result<Self> {
        Self::open_with_limits(finder, resource_name, &CorpusLimits::default())
    }

    /// Locate a corpus root via `finder` using custom [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], or [`NltkError::Domain`] if input validation, security/resource
    /// limits, or processing constraints fail.
    pub fn open_with_limits(
        finder: &DataFinder,
        resource_name: &str,
        limits: &CorpusLimits,
    ) -> Result<Self> {
        let effective_finder = DataFinder::new(finder.search_paths().to_vec())
            .with_archive_limits(limits.archive_limits);

        let pointer = match effective_finder.find(resource_name) {
            Ok(ptr) => ptr,
            Err(NltkError::Lookup { .. }) if !resource_name.ends_with('/') => {
                let with_slash = format!("{resource_name}/");
                effective_finder.find(&with_slash)?
            }
            Err(err) => return Err(err),
        };

        match pointer {
            PathPointer::FileSystem(fs_ptr) => {
                if fs_ptr.path().is_dir() {
                    let safe_root = SafeRoot::new(fs_ptr.path())?;
                    Ok(Self::Directory(safe_root))
                } else {
                    Err(NltkError::invalid_argument(
                        "resource_name",
                        format!(
                            "corpus root `{}` resolved to a file, not a directory",
                            fs_ptr.path().display()
                        ),
                    ))
                }
            }
            PathPointer::Zip(zip_ptr) => Ok(Self::Zip(zip_ptr)),
            _ => Err(NltkError::domain(
                "corpus",
                format!("unsupported path pointer variant for corpus `{resource_name}`"),
            )),
        }
    }

    /// Return a human-readable display string for this corpus root.
    pub fn display_path(&self) -> String {
        match self {
            Self::Directory(root) => root.as_path().display().to_string(),
            Self::Zip(ptr) => {
                if ptr.entry().is_empty() {
                    ptr.archive_path().display().to_string()
                } else {
                    format!("{}/{}", ptr.archive_path().display(), ptr.entry())
                }
            }
        }
    }

    /// Enumerate all regular files under this root in deterministic `/`-normalized sorted order.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn list_files(&self, limits: &CorpusLimits) -> Result<Vec<String>> {
        match self {
            Self::Directory(root) => list_dir_files(root, limits.max_files),
            Self::Zip(ptr) => ptr.list_files(&limits.archive_limits, limits.max_files),
        }
    }

    /// Return `Ok(true)` if a relative regular file `fileid` exists under this root,
    /// `Ok(false)` if absent, or an error on security violations (such as traversal or symlink escape).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], [`NltkError::Io`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn exists(&self, fileid: &str, limits: &CorpusLimits) -> Result<bool> {
        validate_relative_fileid(fileid)?;
        match self {
            Self::Directory(root) => {
                let safe_path = root.resolve(fileid)?;
                Ok(safe_path.as_path().is_file())
            }
            Self::Zip(ptr) => {
                let joined = ptr.join(fileid)?;
                match joined.read_bytes(&limits.archive_limits) {
                    Ok(_) => Ok(true),
                    Err(NltkError::Lookup { .. }) => Ok(false),
                    Err(err) => Err(err),
                }
            }
        }
    }

    /// Read raw bytes of a relative `fileid` under this root, returning `Ok(None)` when absent
    /// while strictly propagating security violations and limit errors.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], [`NltkError::Io`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn read_bytes_optional(
        &self,
        fileid: &str,
        limits: &CorpusLimits,
    ) -> Result<Option<Vec<u8>>> {
        match self.read_bytes(fileid, limits) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(NltkError::Lookup { .. }) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Read raw bytes of a relative `fileid` under this root while enforcing path containment and
    /// `limits.max_file_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], [`NltkError::Io`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn read_bytes(&self, fileid: &str, limits: &CorpusLimits) -> Result<Vec<u8>> {
        validate_relative_fileid(fileid)?;
        match self {
            Self::Directory(root) => {
                let safe_path = root.resolve(fileid)?;
                if !safe_path.as_path().exists() {
                    return Err(NltkError::lookup(
                        fileid,
                        vec![root.as_path().to_path_buf()],
                        "corpus file not found",
                    ));
                }
                if !safe_path.as_path().is_file() {
                    return Err(NltkError::invalid_argument(
                        "fileid",
                        format!("corpus entry `{fileid}` is not a regular file"),
                    ));
                }
                let meta = std::fs::metadata(safe_path.as_path()).map_err(|err| {
                    NltkError::io(
                        format!("inspecting corpus file `{}`", safe_path.as_path().display()),
                        err,
                    )
                })?;
                if meta.len() > limits.max_file_bytes as u64 {
                    return Err(NltkError::invalid_argument(
                        "max_file_bytes",
                        format!(
                            "corpus file `{fileid}` size {} bytes exceeds maximum allowed ({})",
                            meta.len(),
                            limits.max_file_bytes
                        ),
                    ));
                }

                let file = File::open(safe_path.as_path()).map_err(|err| {
                    NltkError::io(
                        format!("opening corpus file `{}`", safe_path.as_path().display()),
                        err,
                    )
                })?;
                let cap = (limits.max_file_bytes as u64).saturating_add(1);
                let mut buf = Vec::new();
                file.take(cap).read_to_end(&mut buf).map_err(|err| {
                    NltkError::io(
                        format!("reading corpus file `{}`", safe_path.as_path().display()),
                        err,
                    )
                })?;
                if buf.len() > limits.max_file_bytes {
                    return Err(NltkError::invalid_argument(
                        "max_file_bytes",
                        format!(
                            "corpus file `{fileid}` exceeds maximum allowed ({} bytes)",
                            limits.max_file_bytes
                        ),
                    ));
                }
                Ok(buf)
            }
            Self::Zip(ptr) => {
                let joined = ptr.join(fileid)?;
                let mut effective = limits.archive_limits;
                effective.max_entry_bytes =
                    effective.max_entry_bytes.min(limits.max_file_bytes as u64);
                let bytes = joined.read_bytes(&effective)?;
                if bytes.len() > limits.max_file_bytes {
                    return Err(NltkError::invalid_argument(
                        "max_file_bytes",
                        format!(
                            "corpus file `{fileid}` exceeds maximum allowed ({} bytes)",
                            limits.max_file_bytes
                        ),
                    ));
                }
                Ok(bytes)
            }
        }
    }
}

/// Validate a caller-supplied relative `fileid` against lexical traversal attacks before lookup.
pub(crate) fn validate_relative_fileid(fileid: &str) -> Result<()> {
    if fileid.is_empty() {
        return Err(NltkError::invalid_argument(
            "fileid",
            "corpus fileid must not be empty",
        ));
    }
    if fileid.bytes().any(|b| b == 0)
        || fileid.starts_with('/')
        || fileid.contains('\\')
        || (fileid.len() >= 2
            && fileid.as_bytes()[0].is_ascii_alphabetic()
            && fileid.as_bytes()[1] == b':')
    {
        return Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!("unsafe corpus fileid `{fileid}`"),
        ));
    }
    for seg in fileid.split('/') {
        if seg == ".." {
            return Err(NltkError::security_violation(
                SecurityErrorKind::PathTraversal,
                format!("parent directory traversal (`..`) is forbidden in fileid `{fileid}`"),
            ));
        }
    }
    Ok(())
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-74 — Provide linear-time regex and explicit file ID selection without lookahead patterns.
/// Specification selecting which files under a [`CorpusRoot`] belong to a corpus.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FileIdSpec {
    /// Include all enumerated files under the root.
    All,
    /// Include an explicit list of relative file IDs (validated and deduplicated in sorted order).
    List(Vec<String>),
    /// Include files whose normalized relative ID fully matches a linear-time regular expression.
    Pattern(String),
    /// Include files matching an optional linear-time regex while optionally excluding dotfiles
    /// and README files (replacing lookahead patterns such as `(?!README|\.)`).
    Filtered {
        /// Optional linear-time regex matched against the entire file ID.
        pattern: Option<String>,
        /// When `true`, skip files whose path contains a dot-prefixed segment (e.g. `.DS_Store`).
        exclude_dotfiles: bool,
        /// When `true`, skip files whose basename starts with `README` (case-insensitive).
        exclude_readme: bool,
    },
}

impl FileIdSpec {
    /// Select all regular files under the corpus root.
    pub fn all() -> Self {
        Self::All
    }

    /// Select an explicit list of relative file IDs.
    pub fn list<I, S>(ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::List(ids.into_iter().map(Into::into).collect())
    }

    /// Select files whose relative path matches `pattern` (anchored full match).
    pub fn pattern(pattern: impl Into<String>) -> Self {
        Self::Pattern(pattern.into())
    }

    /// Select files with optional regex and dotfile / README exclusions.
    pub fn filtered(
        pattern: Option<impl Into<String>>,
        exclude_dotfiles: bool,
        exclude_readme: bool,
    ) -> Self {
        Self::Filtered {
            pattern: pattern.map(Into::into),
            exclude_dotfiles,
            exclude_readme,
        }
    }

    /// Resolve this specification against `root` under `limits`, returning sorted `/`-normalized IDs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::SecurityViolation`] when invalid or
    /// out-of-range arguments or security or resource-bound policies occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn resolve(&self, root: &CorpusRoot, limits: &CorpusLimits) -> Result<Vec<String>> {
        match self {
            Self::All => root.list_files(limits),
            Self::List(ids) => {
                if ids.len() > limits.max_files {
                    return Err(NltkError::invalid_argument(
                        "fileids",
                        format!(
                            "explicit fileid count {} exceeds max_files ({})",
                            ids.len(),
                            limits.max_files
                        ),
                    ));
                }
                let mut set = BTreeSet::new();
                for id in ids {
                    validate_relative_fileid(id)?;
                    set.insert(id.clone());
                }
                Ok(set.into_iter().collect())
            }
            Self::Pattern(pat) => {
                let anchored = format!("^(?:{pat})$");
                let rx = BoundedRegex::new(&anchored, limits.redos_limits)?;
                let all = root.list_files(limits)?;
                let mut matched = Vec::new();
                for fid in all {
                    if rx.is_match(&fid)? {
                        matched.push(fid);
                    }
                }
                Ok(matched)
            }
            Self::Filtered {
                pattern,
                exclude_dotfiles,
                exclude_readme,
            } => {
                let compiled = match pattern {
                    Some(pat) => Some(BoundedRegex::new(
                        &format!("^(?:{pat})$"),
                        limits.redos_limits,
                    )?),
                    None => None,
                };
                let all = root.list_files(limits)?;
                let mut matched = Vec::new();
                for fid in all {
                    if *exclude_dotfiles && has_dot_segment(&fid) {
                        continue;
                    }
                    if *exclude_readme && is_readme_file(&fid) {
                        continue;
                    }
                    if let Some(ref rx) = compiled
                        && !rx.is_match(&fid)?
                    {
                        continue;
                    }
                    matched.push(fid);
                }
                Ok(matched)
            }
        }
    }
}

fn has_dot_segment(path: &str) -> bool {
    path.split('/').any(|seg| seg.starts_with('.'))
}

fn is_readme_file(path: &str) -> bool {
    let base = path.rsplit('/').next().unwrap_or(path);
    base.len() >= 6 && base[..6].eq_ignore_ascii_case("readme")
}

// DD:DQ-74 — Provide a shared immutable CorpusBase backing every concrete corpus reader.
/// Shared immutable storage for root handle, sorted file IDs, encoding map, and resource limits.
#[derive(Debug, Clone)]
pub struct CorpusBase {
    root: CorpusRoot,
    fileids: Vec<String>,
    fileid_set: BTreeSet<String>,
    encoding: EncodingSpec,
    limits: CorpusLimits,
    readme_file: String,
}

impl CorpusBase {
    /// Construct a new [`CorpusBase`] by enumerating and validating file IDs under `root`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::SecurityViolation`] when invalid or
    /// out-of-range arguments or security or resource-bound policies occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn new(
        root: CorpusRoot,
        spec: FileIdSpec,
        encoding: EncodingSpec,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let fileids = spec.resolve(&root, &limits)?;
        let fileid_set: BTreeSet<String> = fileids.iter().cloned().collect();
        Ok(Self {
            root,
            fileids,
            fileid_set,
            encoding,
            limits,
            readme_file: "README".to_owned(),
        })
    }

    /// Override the relative README file name (default `"README"`).
    pub fn with_readme_file(mut self, name: impl Into<String>) -> Self {
        self.readme_file = name.into();
        self
    }

    /// Borrow the underlying [`CorpusRoot`].
    pub fn root(&self) -> &CorpusRoot {
        &self.root
    }

    /// Borrow the active [`CorpusLimits`].
    pub fn limits(&self) -> &CorpusLimits {
        &self.limits
    }

    /// Borrow the deterministically sorted list of corpus file IDs.
    pub fn fileids(&self) -> &[String] {
        &self.fileids
    }

    /// Resolve the encoding for `fileid`.
    pub fn encoding(&self, fileid: &str) -> CorpusEncoding {
        self.encoding.resolve(fileid)
    }

    /// Resolve optional caller-supplied file IDs against the registered file set.
    ///
    /// Rejects lexical traversal attempts with [`SecurityErrorKind::PathTraversal`] and
    /// unknown file IDs with [`NltkError::Lookup`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Lookup`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn resolve_fileids(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        match fileids {
            None => Ok(self.fileids.clone()),
            Some(requested) => {
                let mut resolved = Vec::with_capacity(requested.len());
                for &fid in requested {
                    validate_relative_fileid(fid)?;
                    if !self.fileid_set.contains(fid) {
                        return Err(NltkError::lookup(
                            fid,
                            vec![self.root.display_path().into()],
                            "fileid is not registered in this corpus",
                        ));
                    }
                    resolved.push(fid.to_owned());
                }
                Ok(resolved)
            }
        }
    }

    /// Read raw bytes of a single registered `fileid`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], [`NltkError::Io`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn read_file_bytes(&self, fileid: &str) -> Result<Vec<u8>> {
        validate_relative_fileid(fileid)?;
        if !self.fileid_set.contains(fileid) {
            return Err(NltkError::lookup(
                fileid,
                vec![self.root.display_path().into()],
                "fileid is not registered in this corpus",
            ));
        }
        self.root.read_bytes(fileid, &self.limits)
    }

    /// Read and decode a single registered `fileid` as text.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], [`NltkError::Io`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn read_file_text(&self, fileid: &str) -> Result<String> {
        let bytes = self.read_file_bytes(fileid)?;
        self.encoding(fileid).decode_bytes(&bytes)
    }

    /// Concatenate raw bytes for the requested (or all) corpus files.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], [`NltkError::Io`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn raw_bytes(&self, fileids: Option<&[&str]>) -> Result<Vec<u8>> {
        let ids = self.resolve_fileids(fileids)?;
        let mut out = Vec::new();
        for fid in &ids {
            let chunk = self.root.read_bytes(fid, &self.limits)?;
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }

    /// Concatenate decoded text for the requested (or all) corpus files.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], [`NltkError::Io`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn raw(&self, fileids: Option<&[&str]>) -> Result<String> {
        let ids = self.resolve_fileids(fileids)?;
        let mut out = String::new();
        for fid in &ids {
            let chunk = self.read_file_text(fid)?;
            out.push_str(&chunk);
        }
        Ok(out)
    }

    /// Read and decode the corpus README file (`README`, falling back to `README.txt` if missing).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], [`NltkError::Io`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn readme(&self) -> Result<String> {
        let bytes = match self.root.read_bytes(&self.readme_file, &self.limits) {
            Ok(b) => b,
            Err(NltkError::Lookup { .. }) if self.readme_file == "README" => {
                self.root.read_bytes("README.txt", &self.limits)?
            }
            Err(err) => return Err(err),
        };
        let enc = self.encoding(&self.readme_file);
        match enc.decode_bytes(&bytes) {
            Ok(text) => Ok(text),
            Err(_) => CorpusEncoding::Latin1.decode_bytes(&bytes),
        }
    }
}

// DD:F-3 — Require thread-safe Send + Sync on all CorpusReader implementations.
// DD:DQ-74 — Define the core CorpusReader trait shared across all corpus readers.
/// Core thread-safe interface implemented by all NLTK corpus readers.
pub trait CorpusReader: Send + Sync {
    /// Borrow the underlying [`CorpusRoot`].
    fn root(&self) -> &CorpusRoot;

    /// Borrow the active [`CorpusLimits`].
    fn limits(&self) -> &CorpusLimits;

    /// Return the deterministically sorted list of file IDs belonging to this corpus.
    fn fileids(&self) -> &[String];

    /// Resolve the [`CorpusEncoding`] used for `fileid`.
    fn encoding(&self, fileid: &str) -> CorpusEncoding;

    /// Validate and resolve optional caller-supplied `fileids`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn resolve_fileids(&self, fileids: Option<&[&str]>) -> Result<Vec<String>>;

    /// Read concatenated raw bytes for `fileids` (or the entire corpus when `None`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn raw_bytes(&self, fileids: Option<&[&str]>) -> Result<Vec<u8>>;

    /// Read concatenated decoded text for `fileids` (or the entire corpus when `None`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn raw(&self, fileids: Option<&[&str]>) -> Result<String>;

    /// Read the corpus README document.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn readme(&self) -> Result<String>;
}

impl CorpusReader for CorpusBase {
    fn root(&self) -> &CorpusRoot {
        self.root()
    }

    fn limits(&self) -> &CorpusLimits {
        self.limits()
    }

    fn fileids(&self) -> &[String] {
        self.fileids()
    }

    fn encoding(&self, fileid: &str) -> CorpusEncoding {
        self.encoding(fileid)
    }

    fn resolve_fileids(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        self.resolve_fileids(fileids)
    }

    fn raw_bytes(&self, fileids: Option<&[&str]>) -> Result<Vec<u8>> {
        self.raw_bytes(fileids)
    }

    fn raw(&self, fileids: Option<&[&str]>) -> Result<String> {
        self.raw(fileids)
    }

    fn readme(&self) -> Result<String> {
        self.readme()
    }
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-76 — Support Pattern, Map, and File category sources for CategorizedCorpusReader.
/// Source defining the bidirectional mapping between corpus file IDs and category labels.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CategorySource {
    /// Extract category from the first capture group of a bounded regex matched against each file ID.
    Pattern(String),
    /// Explicit mapping from file ID to one or more category labels.
    Map(BTreeMap<String, Vec<String>>),
    /// Read mappings from a file inside the corpus root (each line: `<fileid><delim><cat1>...`).
    File {
        /// Relative file ID of the category mapping file (for example, `"cats.txt"`).
        fileid: String,
        /// Optional single-character delimiter; `None` splits on ASCII whitespace.
        delimiter: Option<char>,
    },
}

// DD:F-3 — Use deterministic BTreeMap/BTreeSet indexes for CategoryMap.
// DD:DQ-76 — Replace Python multiple inheritance with immutable CategoryMap composition.
/// Immutable bidirectional deterministic index between corpus file IDs and category labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CategoryMap {
    f2c: BTreeMap<String, BTreeSet<String>>,
    c2f: BTreeMap<String, BTreeSet<String>>,
}

impl CategoryMap {
    /// Build a [`CategoryMap`] from `source` validated against `base`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Lookup`], [`NltkError::Io`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn build(base: &CorpusBase, source: &CategorySource) -> Result<Self> {
        let mut f2c: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut c2f: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

        let registered: BTreeSet<&str> = base.fileids().iter().map(String::as_str).collect();

        match source {
            CategorySource::Pattern(pat) => {
                let anchored = format!("^(?:{pat})");
                let rx = BoundedRegex::new(&anchored, base.limits().redos_limits)?;
                for fid in base.fileids() {
                    let Some(cat) = rx.capture_group(fid, 1)? else {
                        return Err(NltkError::domain(
                            "corpus",
                            format!("category pattern `{pat}` did not match fileid `{fid}`"),
                        ));
                    };
                    let cat = cat.to_owned();
                    f2c.entry(fid.clone()).or_default().insert(cat.clone());
                    c2f.entry(cat).or_default().insert(fid.clone());
                }
            }
            CategorySource::Map(map) => {
                for (fid, cats) in map {
                    validate_relative_fileid(fid)?;
                    if !registered.contains(fid.as_str()) {
                        return Err(NltkError::lookup(
                            fid,
                            vec![base.root().display_path().into()],
                            "fileid in category map is not registered in corpus",
                        ));
                    }
                    for cat in cats {
                        f2c.entry(fid.clone()).or_default().insert(cat.clone());
                        c2f.entry(cat.clone()).or_default().insert(fid.clone());
                    }
                }
            }
            CategorySource::File { fileid, delimiter } => {
                let raw_bytes = base.root().read_bytes(fileid, base.limits())?;
                let text = base.encoding(fileid).decode_bytes(&raw_bytes)?;
                for (line_idx, raw_line) in text.lines().enumerate() {
                    let line = raw_line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    let (fid, rest) = match delimiter {
                        Some(d) => line.split_once(*d).ok_or_else(|| {
                            NltkError::domain(
                                "corpus",
                                format!(
                                    "malformed category line {} in `{fileid}`: missing delimiter `{d}`",
                                    line_idx + 1
                                ),
                            )
                        })?,
                        None => split_once_whitespace(line).ok_or_else(|| {
                            NltkError::domain(
                                "corpus",
                                format!(
                                    "malformed category line {} in `{fileid}`: expected `<fileid> <categories>`",
                                    line_idx + 1
                                ),
                            )
                        })?,
                    };
                    let fid = fid.trim();
                    if !registered.contains(fid) {
                        return Err(NltkError::lookup(
                            fid,
                            vec![base.root().display_path().into()],
                            format!(
                                "fileid `{fid}` in category file `{fileid}` not found in corpus"
                            ),
                        ));
                    }
                    let cats: Vec<&str> = match delimiter {
                        Some(d) => rest
                            .split(*d)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .collect(),
                        None => rest.split_whitespace().collect(),
                    };
                    for cat in cats {
                        f2c.entry(fid.to_owned())
                            .or_default()
                            .insert(cat.to_owned());
                        c2f.entry(cat.to_owned())
                            .or_default()
                            .insert(fid.to_owned());
                    }
                }
            }
        }

        Ok(Self { f2c, c2f })
    }

    /// Return sorted categories for the entire corpus (`None`) or the union of categories for `fileids`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Lookup`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn categories(&self, base: &CorpusBase, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        match fileids {
            None => Ok(self.c2f.keys().cloned().collect()),
            Some(ids) => {
                let resolved = base.resolve_fileids(Some(ids))?;
                let mut union = BTreeSet::new();
                for fid in resolved {
                    if let Some(cats) = self.f2c.get(&fid) {
                        for cat in cats {
                            union.insert(cat.clone());
                        }
                    }
                }
                Ok(union.into_iter().collect())
            }
        }
    }

    /// Return sorted deduplicated file IDs belonging to any of `categories`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Lookup`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn fileids_by_categories(&self, categories: &[&str]) -> Result<Vec<String>> {
        let mut union = BTreeSet::new();
        for &cat in categories {
            let Some(fids) = self.c2f.get(cat) else {
                return Err(NltkError::lookup(
                    cat,
                    Vec::new(),
                    format!("category `{cat}` not found in corpus"),
                ));
            };
            for fid in fids {
                union.insert(fid.clone());
            }
        }
        Ok(union.into_iter().collect())
    }

    /// Resolve a [`CorpusFilter`] into a deterministic list of file IDs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Lookup`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn resolve_filter(
        &self,
        base: &CorpusBase,
        filter: CorpusFilter<'_>,
    ) -> Result<Vec<String>> {
        match filter {
            CorpusFilter::All => Ok(base.fileids().to_vec()),
            CorpusFilter::FileIds(ids) => base.resolve_fileids(Some(ids)),
            CorpusFilter::Categories(cats) => self.fileids_by_categories(cats),
        }
    }
}

fn split_once_whitespace(s: &str) -> Option<(&str, &str)> {
    let mut chars = s.char_indices();
    let split_idx = chars.find(|(_, ch)| ch.is_whitespace()).map(|(i, _)| i)?;
    let (left, right) = s.split_at(split_idx);
    Some((left, right.trim_start()))
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-76 — Enforce mutually exclusive fileids vs categories selection via CorpusFilter.
/// Selection filter for categorized corpus readers (mutually exclusive at the type level).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CorpusFilter<'a> {
    /// Select all files in the corpus.
    #[default]
    All,
    /// Select an explicit slice of file IDs.
    FileIds(&'a [&'a str]),
    /// Select all files belonging to any of the specified categories.
    Categories(&'a [&'a str]),
}

// DD:DQ-76 — Extension trait for categorized corpus readers using CategoryMap composition.
/// Extension trait implemented by corpus readers whose documents are grouped into categories.
pub trait CategorizedCorpusReader: CorpusReader {
    /// Return sorted categories for the entire corpus (`None`) or for the specified `fileids`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn categories(&self, fileids: Option<&[&str]>) -> Result<Vec<String>>;

    /// Return sorted file IDs belonging to any of `categories`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn fileids_by_categories(&self, categories: &[&str]) -> Result<Vec<String>>;

    /// Resolve a [`CorpusFilter`] into a sorted list of corpus file IDs.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn resolve_filter(&self, filter: CorpusFilter<'_>) -> Result<Vec<String>>;
}
