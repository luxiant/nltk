//! Deterministic offline-safe NLTK data package downloader and index parser.
//!
//! Parses `index.xml` with the crate's bounded XML parser ([`parse_index_xml`]), verifies
//! SHA-256 and MD5 checksums in constant time, and installs archives into a [`SafeRoot`] via
//! an injected [`HttpTransport`] ([`MemoryTransport`], [`OfflineTransport`], or
//! `HttpClientTransport` when the `http` feature is enabled).
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_infra::downloader::{
//!     DEFAULT_INDEX_URL, DownloadConfig, Downloader, MemoryTransport, parse_index_xml,
//! };
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let xml = r#"
//! <nltk_data>
//!   <packages>
//!     <package id="demo" name="Demo" subdir="corpora" size="10" unzipped_size="10"
//!              url="https://example.org/demo.txt" unzip="0"/>
//!   </packages>
//!   <collections>
//!     <collection id="all" name="All"><item ref="demo"/></collection>
//!   </collections>
//! </nltk_data>
//! "#;
//! let index = parse_index_xml(xml)?;
//! assert_eq!(index.resolve_collection_packages("all")?, vec!["demo"]);
//!
//! let mut transport = MemoryTransport::new();
//! transport.insert(DEFAULT_INDEX_URL, xml.as_bytes().to_vec());
//! let downloader = Downloader::new(transport, DownloadConfig::default());
//! assert!(downloader.fetch_index()?.packages.contains_key("demo"));
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::archive::{self, ArchiveLimits};
use crate::checksum::{self, constant_time_hex_eq, is_valid_hex_digest};
use crate::error::{NltkError, Result, SecurityErrorKind};
use crate::pathsec::{SafePath, SafeRoot, validate_archive_member_path};
use crate::xml::{self, DEFAULT_MAX_XML_BYTES, DEFAULT_MAX_XML_DEPTH, XmlElement};

// DD:DQ-150 — Re-export owned synchronous HTTP client transport types when the optional `http` feature is enabled.
#[cfg(feature = "http")]
pub use crate::http::{
    DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_REDIRECTS, DEFAULT_READ_TIMEOUT, DEFAULT_USER_AGENT,
    HttpClientTransport, HttpTransportConfig,
};

// DD:DQ-23 — Match upstream NLTK data server index URL as the default configuration value.
/// Default NLTK data server XML index URL.
pub const DEFAULT_INDEX_URL: &str =
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/index.xml";

// DD:DQ-24 — Enforce an explicit default response byte cap on downloaded payloads (128 MiB).
/// Default maximum single-download payload size in bytes (128 MiB).
pub const DEFAULT_MAX_DOWNLOAD_BYTES: usize = 128 * 1024 * 1024;

// DD:DQ-23 — Represent package metadata deterministically with dual SHA-256 and MD5 checksums.
/// Metadata describing a single downloadable NLTK data package from `index.xml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Package {
    /// Unique package identifier (for example, `"punkt_tab"`).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Relative installation subdirectory (for example, `"corpora"` or `"tokenizers"`).
    pub subdir: String,
    /// Declared archive byte size.
    pub size: u64,
    /// Declared total unzipped byte size.
    pub unzipped_size: u64,
    /// Legacy MD5 hexadecimal digest (`checksum` attribute), if present.
    pub checksum: Option<String>,
    /// Preferred SHA-256 hexadecimal digest (`sha256_checksum` attribute), if present.
    pub sha256_checksum: Option<String>,
    /// Package download URL.
    pub url: String,
    /// Whether the archive should be extracted after downloading.
    pub unzip: bool,
    /// Optional package author metadata.
    pub author: Option<String>,
    /// Optional license metadata.
    pub license: Option<String>,
    /// Optional project webpage URL.
    pub webpage: Option<String>,
    /// Additional XML attributes preserved in deterministic key order.
    pub extra: BTreeMap<String, String>,
}

impl Package {
    /// Return the validated relative installation file path (`<subdir>/<id><ext>`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::InvalidArchiveEntry`] if the constructed path fails archive member
    /// path validation.
    pub fn archive_rel_path(&self) -> Result<PathBuf> {
        let ext = url_file_extension(&self.url);
        let filename = format!("{}{ext}", self.id);
        let rel = if self.subdir.is_empty() {
            filename
        } else {
            format!("{}/{}", self.subdir, filename)
        };
        validate_archive_member_path(&rel)
    }

    /// Return the validated relative extraction directory (`<subdir>/<id>`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::InvalidArchiveEntry`] if the constructed directory path fails
    /// archive member path validation.
    pub fn extracted_dir_rel_path(&self) -> Result<PathBuf> {
        let rel = if self.subdir.is_empty() {
            self.id.clone()
        } else {
            format!("{}/{}", self.subdir, self.id)
        };
        validate_archive_member_path(&rel)
    }

    fn is_zip_archive(&self) -> bool {
        url_file_extension(&self.url).eq_ignore_ascii_case(".zip")
    }
}

// DD:DQ-23 — Represent package collections referencing packages or nested collections.
/// Metadata describing a named collection of NLTK packages or nested collections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Collection {
    /// Unique collection identifier (for example, `"popular"`).
    pub id: String,
    /// Human-readable collection name.
    pub name: String,
    /// Direct member identifiers (`<item ref="..."/>`) in declaration order.
    pub packages: Vec<String>,
}

// DD:F-3 — Store parsed packages and collections in BTreeMaps for deterministic iteration.
// DD:DQ-23 — Define the deterministic DownloadIndex model parsed from index.xml.
/// Parsed NLTK package and collection catalog.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DownloadIndex {
    /// Packages indexed by package identifier.
    pub packages: BTreeMap<String, Package>,
    /// Collections indexed by collection identifier.
    pub collections: BTreeMap<String, Collection>,
}

impl DownloadIndex {
    /// Recursively expand a collection into a cycle-safe, deduplicated list of package IDs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Lookup`] if `collection_id` or a
    /// referenced member is missing from this index.
    pub fn resolve_collection_packages(&self, collection_id: &str) -> Result<Vec<String>> {
        if !self.collections.contains_key(collection_id) {
            return Err(NltkError::lookup(
                collection_id,
                Vec::new(),
                "collection not found in download index",
            ));
        }

        let mut ordered = Vec::new();
        let mut visited_cols = BTreeSet::new();
        let mut seen_pkgs = BTreeSet::new();
        self.collect_packages_dfs(
            collection_id,
            &mut visited_cols,
            &mut seen_pkgs,
            &mut ordered,
        );
        Ok(ordered)
    }

    fn collect_packages_dfs(
        &self,
        collection_id: &str,
        visited_cols: &mut BTreeSet<String>,
        seen_pkgs: &mut BTreeSet<String>,
        out: &mut Vec<String>,
    ) {
        if !visited_cols.insert(collection_id.to_owned()) {
            return;
        }
        let Some(collection) = self.collections.get(collection_id) else {
            return;
        };
        for member_id in &collection.packages {
            if self.collections.contains_key(member_id) {
                self.collect_packages_dfs(member_id, visited_cols, seen_pkgs, out);
            } else if self.packages.contains_key(member_id) && seen_pkgs.insert(member_id.clone()) {
                out.push(member_id.clone());
            }
        }
    }
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-23 — Distinguish Installed, NotInstalled, OutOfDate, and Stale package states.
/// Local installation verification status of a package against a [`DownloadIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InstallStatus {
    /// Archive and extracted files (when `unzip == true`) match the index metadata.
    Installed,
    /// Archive is missing, or `unzip == true` and the extracted directory does not exist.
    NotInstalled,
    /// Archive exists on disk, but its byte size or checksum does not match the index.
    OutOfDate,
    /// Archive matches the index, but its extracted tree is damaged, incomplete, or mismatched.
    Stale,
}

// DD:DQ-22 — Parse NLTK index.xml using the internal safe pure-Rust XML parser.
// DD:DQ-23 — Validate package identifiers, subdirs, sizes, and hex digest formats deterministically.
/// Parse an NLTK `index.xml` document into a deterministic [`DownloadIndex`].
///
/// # Errors
///
/// Returns [`NltkError::SecurityViolation`] if the XML
/// violates safety limits, or [`NltkError::Serialization`] if
/// the root element, package attributes, sizes, or checksum digests are malformed.
pub fn parse_index_xml(xml_input: &str) -> Result<DownloadIndex> {
    let root = xml::parse_xml(xml_input, DEFAULT_MAX_XML_BYTES, DEFAULT_MAX_XML_DEPTH)?;
    if root.name != "nltk_data" {
        return Err(NltkError::serialization(
            "xml",
            format!(
                "expected root element `<nltk_data>`, found `<{}>`",
                root.name
            ),
        ));
    }

    let mut index = DownloadIndex::default();

    for section in root.children_elements() {
        match section.name.as_str() {
            "packages" => {
                for pkg_el in section.children_elements() {
                    if pkg_el.name != "package" {
                        continue;
                    }
                    let pkg = parse_package_element(pkg_el)?;
                    if index.packages.contains_key(&pkg.id) {
                        return Err(NltkError::serialization(
                            "xml",
                            format!("duplicate package id `{}` in index.xml", pkg.id),
                        ));
                    }
                    index.packages.insert(pkg.id.clone(), pkg);
                }
            }
            "collections" => {
                for col_el in section.children_elements() {
                    if col_el.name != "collection" {
                        continue;
                    }
                    let col = parse_collection_element(col_el)?;
                    if index.collections.contains_key(&col.id) {
                        return Err(NltkError::serialization(
                            "xml",
                            format!("duplicate collection id `{}` in index.xml", col.id),
                        ));
                    }
                    index.collections.insert(col.id.clone(), col);
                }
            }
            _ => {}
        }
    }

    Ok(index)
}

fn parse_package_element(el: &XmlElement) -> Result<Package> {
    let mut attrs = el.attributes.clone();

    let id = take_required_attr(&mut attrs, "id", "package")?;
    validate_package_id(&id)?;

    let url = take_required_attr(&mut attrs, "url", &id)?;
    let subdir = attrs.remove("subdir").unwrap_or_default();
    if !subdir.is_empty() {
        let _ = validate_archive_member_path(&subdir)?;
    }

    let name = attrs.remove("name").unwrap_or_else(|| id.clone());
    let size = parse_u64_attr(&mut attrs, "size", &id)?;
    let unzipped_size = parse_u64_attr(&mut attrs, "unzipped_size", &id)?;

    let checksum = attrs.remove("checksum").filter(|s| !s.is_empty());
    if let Some(ref md5) = checksum
        && !is_valid_hex_digest(md5, 32)
    {
        return Err(NltkError::serialization(
            "xml",
            format!("invalid MD5 checksum format for package `{id}`"),
        ));
    }

    let sha256_checksum = attrs.remove("sha256_checksum").filter(|s| !s.is_empty());
    if let Some(ref sha) = sha256_checksum
        && !is_valid_hex_digest(sha, 64)
    {
        return Err(NltkError::serialization(
            "xml",
            format!("invalid SHA-256 checksum format for package `{id}`"),
        ));
    }

    let unzip = match attrs.remove("unzip").as_deref() {
        None | Some("1") | Some("true") | Some("True") => true,
        Some("0") | Some("false") | Some("False") => false,
        Some(other) => {
            return Err(NltkError::serialization(
                "xml",
                format!("invalid `unzip` flag `{other}` for package `{id}`"),
            ));
        }
    };

    let author = attrs.remove("author");
    let license = attrs.remove("license");
    let webpage = attrs.remove("webpage");

    let pkg = Package {
        id,
        name,
        subdir,
        size,
        unzipped_size,
        checksum,
        sha256_checksum,
        url,
        unzip,
        author,
        license,
        webpage,
        extra: attrs,
    };

    // Ensure derived relative archive path passes archive path validation.
    let _ = pkg.archive_rel_path()?;
    Ok(pkg)
}

fn parse_collection_element(el: &XmlElement) -> Result<Collection> {
    let mut attrs = el.attributes.clone();
    let id = take_required_attr(&mut attrs, "id", "collection")?;
    validate_package_id(&id)?;
    let name = attrs.remove("name").unwrap_or_else(|| id.clone());

    let mut packages = Vec::new();
    for child in el.children_elements() {
        if child.name == "item"
            && let Some(reference) = child.attributes.get("ref")
            && !reference.is_empty()
        {
            packages.push(reference.clone());
        }
    }

    Ok(Collection { id, name, packages })
}

fn take_required_attr(
    attrs: &mut BTreeMap<String, String>,
    key: &str,
    context: &str,
) -> Result<String> {
    match attrs.remove(key) {
        Some(val) if !val.is_empty() => Ok(val),
        _ => Err(NltkError::serialization(
            "xml",
            format!("missing required attribute `{key}` on `{context}`"),
        )),
    }
}

fn parse_u64_attr(attrs: &mut BTreeMap<String, String>, key: &str, pkg_id: &str) -> Result<u64> {
    let raw = take_required_attr(attrs, key, pkg_id)?;
    raw.parse::<u64>().map_err(|err| {
        NltkError::serialization(
            "xml",
            format!("invalid integer attribute `{key}`=`{raw}` for package `{pkg_id}`: {err}"),
        )
    })
}

fn validate_package_id(id: &str) -> Result<()> {
    if id.contains('/') || id.contains('\\') || id.contains("..") {
        return Err(NltkError::security_violation(
            SecurityErrorKind::InvalidArchiveEntry,
            format!("invalid package or collection identifier `{id}`"),
        ));
    }
    let _ = validate_archive_member_path(id)?;
    Ok(())
}

fn url_file_extension(url: &str) -> String {
    let without_query = url.split(['?', '#']).next().unwrap_or(url);
    let leaf = without_query.rsplit('/').next().unwrap_or("");
    match leaf.rsplit_once('.') {
        Some((_, ext)) if !ext.is_empty() && !ext.contains('\\') => format!(".{ext}"),
        _ => String::new(),
    }
}

// DD:DQ-16 — Isolate volatile HTTP/TLS transport behind an owned synchronous trait.
// DD:DQ-24 — Define HttpTransport for dependency-injected downloader execution.
/// Synchronous transport abstraction used by [`Downloader`] to fetch remote bytes.
pub trait HttpTransport: Send + Sync {
    /// Fetch bytes from `url`, refusing payloads larger than `max_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] for invalid or
    /// disallowed URLs, [`NltkError::Lookup`] if a mock/offline
    /// transport has no entry for `url`, or [`NltkError::Domain`] on
    /// transport failures, redirect violations, or payloads exceeding `max_bytes`.
    fn get_bytes(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>>;
}

// DD:DQ-24 — Provide a deterministic in-memory transport for offline E2E downloader testing.
/// Deterministic in-memory [`HttpTransport`] backed by a `BTreeMap`.
#[derive(Debug, Clone, Default)]
pub struct MemoryTransport {
    entries: BTreeMap<String, Vec<u8>>,
}

impl MemoryTransport {
    /// Create an empty [`MemoryTransport`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace a URL-to-bytes response entry.
    pub fn insert(&mut self, url: impl Into<String>, body: impl Into<Vec<u8>>) {
        self.entries.insert(url.into(), body.into());
    }

    /// Builder-style helper inserting a URL-to-bytes response entry.
    pub fn with_entry(mut self, url: impl Into<String>, body: impl Into<Vec<u8>>) -> Self {
        self.insert(url, body);
        self
    }
}

impl HttpTransport for MemoryTransport {
    fn get_bytes(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>> {
        let Some(body) = self.entries.get(url) else {
            return Err(NltkError::lookup(
                url,
                Vec::new(),
                "URL not registered in MemoryTransport",
            ));
        };
        if body.len() > max_bytes {
            return Err(NltkError::domain(
                "downloader",
                format!(
                    "response for `{url}` is {} bytes, exceeding maximum allowed ({max_bytes} bytes)",
                    body.len()
                ),
            ));
        }
        Ok(body.clone())
    }
}

// DD:DQ-151 — Return an explicit offline domain error after O-3 consumption (zero production Unimplemented stubs).
/// Deterministic offline [`HttpTransport`] that explicitly refuses network requests.
#[derive(Debug, Clone, Copy, Default)]
pub struct OfflineTransport;

impl HttpTransport for OfflineTransport {
    fn get_bytes(&self, url: &str, _max_bytes: usize) -> Result<Vec<u8>> {
        Err(NltkError::domain(
            "downloader",
            format!(
                "offline transport cannot fetch `{url}`; enable the `http` feature and use HttpClientTransport"
            ),
        ))
    }
}

/// Resolve the default NLTK data download directory (`NLTK_DATA` first entry or `~/nltk_data`).
///
/// # Errors
///
/// Returns [`NltkError::Domain`] if neither `NLTK_DATA` nor a home
/// directory environment variable (`HOME` or `USERPROFILE`) is set.
pub fn default_download_dir() -> Result<PathBuf> {
    if let Some(env_paths) = env::var_os("NLTK_DATA") {
        for entry in env::split_paths(&env_paths) {
            if !entry.as_os_str().is_empty() {
                return Ok(entry);
            }
        }
    }

    if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
        let home_path = PathBuf::from(home);
        if !home_path.as_os_str().is_empty() {
            return Ok(home_path.join("nltk_data"));
        }
    }

    Err(NltkError::domain(
        "downloader",
        "could not determine default NLTK download directory (neither NLTK_DATA nor HOME/USERPROFILE is set)",
    ))
}

// DD:DQ-16 — Provide Default and builder-style methods on DownloadConfig.
// DD:DQ-24 — Default to HTTPS-only transport with explicit size and archive limits.
/// Configuration governing [`Downloader`] URL policy, size ceilings, and archive limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadConfig {
    /// Server XML index URL.
    pub index_url: String,
    /// Whether plaintext `http://` URLs are permitted (defaults to `false`).
    pub allow_insecure_http: bool,
    /// Maximum response payload size in bytes accepted per download.
    pub max_download_bytes: usize,
    /// Archive safety limits enforced when validating and extracting `.zip` packages.
    pub archive_limits: ArchiveLimits,
}

impl Default for DownloadConfig {
    fn default() -> Self {
        Self {
            index_url: DEFAULT_INDEX_URL.to_owned(),
            allow_insecure_http: false,
            max_download_bytes: DEFAULT_MAX_DOWNLOAD_BYTES,
            archive_limits: ArchiveLimits::default(),
        }
    }
}

impl DownloadConfig {
    /// Create a [`DownloadConfig`] with default HTTPS-only safety settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the index XML URL.
    pub fn with_index_url(mut self, index_url: impl Into<String>) -> Self {
        self.index_url = index_url.into();
        self
    }

    /// Allow or disallow plaintext `http://` URLs.
    pub fn with_allow_insecure_http(mut self, allow: bool) -> Self {
        self.allow_insecure_http = allow;
        self
    }

    /// Override the maximum download response size in bytes.
    pub fn with_max_download_bytes(mut self, max_download_bytes: usize) -> Self {
        self.max_download_bytes = max_download_bytes;
        self
    }

    /// Override the [`ArchiveLimits`] used during package verification and extraction.
    pub fn with_archive_limits(mut self, archive_limits: ArchiveLimits) -> Self {
        self.archive_limits = archive_limits;
        self
    }
}

// DD:DQ-24 — Parameterize Downloader over a synchronous HttpTransport with full security gates.
/// Offline-testable, transport-agnostic NLTK package downloader.
#[derive(Debug, Clone)]
pub struct Downloader<T: HttpTransport> {
    transport: T,
    config: DownloadConfig,
}

impl<T: HttpTransport> Downloader<T> {
    /// Create a [`Downloader`] using `transport` and `config`.
    pub fn new(transport: T, config: DownloadConfig) -> Self {
        Self { transport, config }
    }

    /// Borrow the active [`DownloadConfig`].
    pub fn config(&self) -> &DownloadConfig {
        &self.config
    }

    /// Borrow the underlying transport.
    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Fetch and safely parse the server XML index configured in [`DownloadConfig::index_url`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] if the index URL scheme is
    /// disallowed or transport fetching fails, or
    /// [`NltkError::Serialization`] /
    /// [`NltkError::SecurityViolation`] if the fetched
    /// bytes are not valid UTF-8 or fail [`parse_index_xml`].
    pub fn fetch_index(&self) -> Result<DownloadIndex> {
        self.validate_url(&self.config.index_url)?;
        let cap = self.config.max_download_bytes.min(DEFAULT_MAX_XML_BYTES);
        let bytes = self.transport.get_bytes(&self.config.index_url, cap)?;
        if bytes.len() > cap {
            return Err(NltkError::domain(
                "downloader",
                format!(
                    "index response size {} bytes exceeds limit ({cap} bytes)",
                    bytes.len()
                ),
            ));
        }
        let xml_text = String::from_utf8(bytes).map_err(|err| {
            NltkError::serialization("xml", format!("index XML is not valid UTF-8: {err}"))
        })?;
        parse_index_xml(&xml_text)
    }

    // DD:DQ-23 — Evaluate local package state into Installed, NotInstalled, OutOfDate, or Stale.
    /// Determine the local [`InstallStatus`] of `package_id` inside `download_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Lookup`] if `package_id` is absent from
    /// `index`, [`NltkError::SecurityViolation`] if package
    /// paths escape `download_dir`, [`NltkError::Io`] if installed files
    /// cannot be inspected, or [`NltkError::Domain`] if checksum
    /// verification cannot proceed.
    pub fn status(
        &self,
        index: &DownloadIndex,
        package_id: &str,
        download_dir: &SafeRoot,
    ) -> Result<InstallStatus> {
        let Some(pkg) = index.packages.get(package_id) else {
            return Err(NltkError::lookup(
                package_id,
                Vec::new(),
                "package not found in download index",
            ));
        };

        let archive_rel = pkg.archive_rel_path()?;
        let archive_safe = download_dir.resolve(&archive_rel)?;
        let archive_path = archive_safe.as_path();

        let Ok(meta) = fs::symlink_metadata(archive_path) else {
            return Ok(InstallStatus::NotInstalled);
        };
        if !meta.file_type().is_file() || meta.len() != pkg.size {
            return Ok(InstallStatus::OutOfDate);
        }

        let archive_bytes = fs::read(archive_path).map_err(|err| {
            NltkError::io(
                format!("reading installed archive `{}`", archive_path.display()),
                err,
            )
        })?;
        match verify_package_checksum(pkg, &archive_bytes) {
            Ok(()) => {}
            Err(NltkError::Domain { .. }) => return Ok(InstallStatus::OutOfDate),
            Err(err) => return Err(err),
        }

        if pkg.unzip && pkg.is_zip_archive() {
            let extracted_rel = pkg.extracted_dir_rel_path()?;
            let extracted_safe = download_dir.resolve(&extracted_rel)?;
            let extracted_path = extracted_safe.as_path();

            let Ok(dir_meta) = fs::symlink_metadata(extracted_path) else {
                return Ok(InstallStatus::NotInstalled);
            };
            if !dir_meta.file_type().is_dir() {
                return Ok(InstallStatus::Stale);
            }

            let Some(total_bytes) = sum_regular_tree_bytes(extracted_path) else {
                return Ok(InstallStatus::Stale);
            };
            if total_bytes != pkg.unzipped_size {
                return Ok(InstallStatus::Stale);
            }

            let subdir_safe = if pkg.subdir.is_empty() {
                download_dir.as_path().to_path_buf()
            } else {
                download_dir.resolve(&pkg.subdir)?.into_path_buf()
            };
            let Ok(subdir_root) = SafeRoot::new(&subdir_safe) else {
                return Ok(InstallStatus::Stale);
            };

            let Ok(expected_files) =
                archive::list_file_entries_with_sizes(archive_path, &self.config.archive_limits)
            else {
                return Ok(InstallStatus::Stale);
            };

            for (member_rel, expected_size) in expected_files {
                let Ok(member_safe) = subdir_root.resolve(&member_rel) else {
                    return Ok(InstallStatus::Stale);
                };
                let Ok(member_meta) = fs::symlink_metadata(member_safe.as_path()) else {
                    return Ok(InstallStatus::Stale);
                };
                if !member_meta.file_type().is_file() || member_meta.len() != expected_size {
                    return Ok(InstallStatus::Stale);
                }
            }
        }

        Ok(InstallStatus::Installed)
    }

    // DD:DQ-24 — Validate URL scheme, payload size, checksum, and safe extraction before committing.
    /// Download, verify, and safely install `package_id` into `download_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Lookup`] if `package_id` is not in `index`,
    /// [`NltkError::Domain`] if the URL scheme is rejected, transport
    /// fails, or checksum verification mismatches,
    /// [`NltkError::SecurityViolation`] if archive paths or
    /// extraction limits are violated, or [`NltkError::Io`] on disk write
    /// failures.
    pub fn download_package(
        &self,
        index: &DownloadIndex,
        package_id: &str,
        download_dir: &SafeRoot,
    ) -> Result<Vec<SafePath>> {
        let Some(pkg) = index.packages.get(package_id) else {
            return Err(NltkError::lookup(
                package_id,
                Vec::new(),
                "package not found in download index",
            ));
        };

        self.validate_url(&pkg.url)?;

        if pkg.size > self.config.max_download_bytes as u64 {
            return Err(NltkError::domain(
                "downloader",
                format!(
                    "declared size {} bytes for package `{}` exceeds maximum allowed ({} bytes)",
                    pkg.size, pkg.id, self.config.max_download_bytes
                ),
            ));
        }

        let bytes = self
            .transport
            .get_bytes(&pkg.url, self.config.max_download_bytes)?;
        if bytes.len() > self.config.max_download_bytes {
            return Err(NltkError::domain(
                "downloader",
                format!(
                    "downloaded payload for package `{}` exceeds maximum allowed ({} bytes)",
                    pkg.id, self.config.max_download_bytes
                ),
            ));
        }
        if bytes.len() as u64 != pkg.size {
            return Err(NltkError::domain(
                "downloader",
                format!(
                    "size mismatch for package `{}`: expected {} bytes, got {} bytes",
                    pkg.id,
                    pkg.size,
                    bytes.len()
                ),
            ));
        }

        verify_package_checksum(pkg, &bytes)?;

        let archive_rel = pkg.archive_rel_path()?;
        let archive_safe = download_dir.resolve(&archive_rel)?;
        if let Some(parent) = archive_safe.as_path().parent() {
            if !parent.starts_with(download_dir.as_path()) {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::PathTraversal,
                    format!(
                        "install directory `{}` escapes download root",
                        parent.display()
                    ),
                ));
            }
            fs::create_dir_all(parent).map_err(|err| {
                NltkError::io(
                    format!("creating package subdirectory `{}`", parent.display()),
                    err,
                )
            })?;
        }

        // Re-resolve after directory creation to guard against symlink swaps.
        let archive_safe = download_dir.resolve(&archive_rel)?;
        fs::write(archive_safe.as_path(), &bytes).map_err(|err| {
            NltkError::io(
                format!(
                    "writing package archive `{}`",
                    archive_safe.as_path().display()
                ),
                err,
            )
        })?;

        if pkg.unzip && pkg.is_zip_archive() {
            let subdir_path = if pkg.subdir.is_empty() {
                download_dir.as_path().to_path_buf()
            } else {
                let resolved = download_dir.resolve(&pkg.subdir)?;
                fs::create_dir_all(resolved.as_path()).map_err(|err| {
                    NltkError::io(
                        format!(
                            "creating extraction subdirectory `{}`",
                            resolved.as_path().display()
                        ),
                        err,
                    )
                })?;
                download_dir.resolve(&pkg.subdir)?.into_path_buf()
            };
            let subdir_root = SafeRoot::new(&subdir_path)?;
            let extracted = archive::extract_to_safe_root(
                &bytes,
                &subdir_root,
                Some(&pkg.id),
                &self.config.archive_limits,
            )?;
            return Ok(extracted);
        }

        Ok(vec![archive_safe])
    }

    // DD:DQ-24 — Expand recursive collections safely against cycles and install deterministically.
    /// Download all packages belonging to `collection_id` in cycle-safe deterministic order.
    ///
    /// # Errors
    ///
    /// Propagates lookup, transport, verification, extraction, and I/O errors from
    /// [`DownloadIndex::resolve_collection_packages`] and [`Downloader::download_package`].
    pub fn download_collection(
        &self,
        index: &DownloadIndex,
        collection_id: &str,
        download_dir: &SafeRoot,
    ) -> Result<Vec<String>> {
        let package_ids = index.resolve_collection_packages(collection_id)?;
        let mut installed = Vec::with_capacity(package_ids.len());
        for pkg_id in package_ids {
            let _ = self.download_package(index, &pkg_id, download_dir)?;
            installed.push(pkg_id);
        }
        Ok(installed)
    }

    // DD:DQ-151 — Share a single package/collection install path honoring force and InstallStatus checks.
    /// Download a package or collection identified by `id` into `download_dir`.
    ///
    /// When `force` is `false`, packages already reporting [`InstallStatus::Installed`] are
    /// skipped without re-fetching. Returns the deterministic list of target package IDs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Lookup`] if `id` is neither a known
    /// collection nor a package in `index`, or propagates errors from [`Downloader::status`] and
    /// [`Downloader::download_package`].
    pub fn download(
        &self,
        index: &DownloadIndex,
        id: &str,
        download_dir: &SafeRoot,
        force: bool,
    ) -> Result<Vec<String>> {
        let package_ids = if index.collections.contains_key(id) {
            index.resolve_collection_packages(id)?
        } else if index.packages.contains_key(id) {
            vec![id.to_owned()]
        } else {
            return Err(NltkError::lookup(
                id,
                Vec::new(),
                "package or collection not found in download index",
            ));
        };

        let mut handled = Vec::with_capacity(package_ids.len());
        for pkg_id in package_ids {
            if !force && self.status(index, &pkg_id, download_dir)? == InstallStatus::Installed {
                handled.push(pkg_id);
                continue;
            }
            let _ = self.download_package(index, &pkg_id, download_dir)?;
            handled.push(pkg_id);
        }
        Ok(handled)
    }

    fn validate_url(&self, url: &str) -> Result<()> {
        if let Some(rest) = url.strip_prefix("https://") {
            if rest.is_empty() || rest.starts_with('/') {
                return Err(NltkError::invalid_argument(
                    "url",
                    format!("HTTPS URL `{url}` is missing a host"),
                ));
            }
            return Ok(());
        }
        if let Some(rest) = url.strip_prefix("http://") {
            if !self.config.allow_insecure_http {
                return Err(NltkError::invalid_argument(
                    "url",
                    format!("insecure HTTP URL `{url}` is disallowed by DownloadConfig"),
                ));
            }
            if rest.is_empty() || rest.starts_with('/') {
                return Err(NltkError::invalid_argument(
                    "url",
                    format!("HTTP URL `{url}` is missing a host"),
                ));
            }
            return Ok(());
        }
        Err(NltkError::invalid_argument(
            "url",
            format!("unsupported or non-network URL scheme in `{url}`"),
        ))
    }
}

fn verify_package_checksum(pkg: &Package, bytes: &[u8]) -> Result<()> {
    if let Some(ref expected_sha) = pkg.sha256_checksum {
        if !is_valid_hex_digest(expected_sha, 64) {
            return Err(NltkError::serialization(
                "checksum",
                format!("malformed SHA-256 digest for package `{}`", pkg.id),
            ));
        }
        let actual = checksum::sha256_hex(bytes);
        if !constant_time_hex_eq(&actual, expected_sha) {
            return Err(NltkError::domain(
                "downloader",
                format!("SHA-256 checksum mismatch for package `{}`", pkg.id),
            ));
        }
        return Ok(());
    }

    if let Some(ref expected_md5) = pkg.checksum {
        if !is_valid_hex_digest(expected_md5, 32) {
            return Err(NltkError::serialization(
                "checksum",
                format!("malformed MD5 digest for package `{}`", pkg.id),
            ));
        }
        let actual = checksum::md5_hex(bytes);
        if !constant_time_hex_eq(&actual, expected_md5) {
            return Err(NltkError::domain(
                "downloader",
                format!("MD5 checksum mismatch for package `{}`", pkg.id),
            ));
        }
        return Ok(());
    }

    Err(NltkError::domain(
        "downloader",
        format!(
            "package `{}` has neither SHA-256 nor MD5 checksum metadata",
            pkg.id
        ),
    ))
}

fn sum_regular_tree_bytes(dir: &Path) -> Option<u64> {
    let mut total: u64 = 0;
    let mut stack = vec![dir.to_path_buf()];

    while let Some(current) = stack.pop() {
        let entries = fs::read_dir(&current).ok()?;
        for entry_res in entries {
            let entry = entry_res.ok()?;
            let path = entry.path();
            let meta = fs::symlink_metadata(&path).ok()?;
            if meta.file_type().is_symlink() {
                return None;
            }
            if meta.file_type().is_dir() {
                stack.push(path);
            } else if meta.file_type().is_file() {
                total = total.checked_add(meta.len())?;
            } else {
                return None;
            }
        }
    }

    Some(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::build_test_zip;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("nltk_infra_dl_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_index_xml(
        pkg_id: &str,
        subdir: &str,
        url: &str,
        zip_bytes: &[u8],
        unzipped_size: u64,
        unzip: &str,
        include_sha256: bool,
    ) -> String {
        let md5 = checksum::md5_hex(zip_bytes);
        let sha_attr = if include_sha256 {
            format!(r#" sha256_checksum="{}""#, checksum::sha256_hex(zip_bytes))
        } else {
            String::new()
        };
        format!(
            r#"<?xml version="1.0"?>
<?xml-stylesheet href="index.xsl" type="text/xsl"?>
<nltk_data>
  <packages>
    <package id="{pkg_id}" name="Sample &#237; Corpus" author="Test Author" license="Apache-2.0" webpage="https://nltk.org/" languages="English" subdir="{subdir}" size="{}" unzipped_size="{unzipped_size}" checksum="{md5}"{sha_attr} unzip="{unzip}" url="{url}" />
  </packages>
  <collections>
    <collection id="all" name="All packages">
      <item ref="subcol" />
      <item ref="{pkg_id}" />
    </collection>
    <collection id="subcol" name="Cyclic subcollection">
      <item ref="all" />
      <item ref="{pkg_id}" />
    </collection>
  </collections>
</nltk_data>"#,
            zip_bytes.len()
        )
    }

    #[test]
    fn parses_real_nltk_index_schema_with_stylesheet_entities_and_dual_checksums() {
        let zip_bytes = build_test_zip(&[("demo/hello.txt", b"hello")]);
        let xml = make_index_xml(
            "demo",
            "corpora",
            "https://example.org/packages/corpora/demo.zip",
            &zip_bytes,
            5,
            "1",
            true,
        );

        let index = parse_index_xml(&xml).unwrap();
        assert_eq!(index.packages.len(), 1);
        assert_eq!(index.collections.len(), 2);

        let pkg = &index.packages["demo"];
        assert_eq!(pkg.name, "Sample \u{00ed} Corpus");
        assert_eq!(pkg.subdir, "corpora");
        assert!(pkg.unzip);
        assert!(pkg.sha256_checksum.is_some());
        assert!(pkg.checksum.is_some());
        assert_eq!(
            pkg.extra.get("languages").map(String::as_str),
            Some("English")
        );

        // Cycle-safe collection expansion deduplicates packages without infinite recursion.
        assert_eq!(
            index.resolve_collection_packages("all").unwrap(),
            vec!["demo".to_owned()]
        );
    }

    #[test]
    fn offline_transport_reports_domain_error() {
        let dl = Downloader::new(OfflineTransport, DownloadConfig::default());
        let err = dl.fetch_index().unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "downloader",
                ..
            }
        ));
    }

    #[test]
    fn e2e_download_status_transitions_and_md5_fallback() {
        let base = temp_dir("e2e");
        let root = SafeRoot::new(&base).unwrap();

        let payload = b"hello rust nltk";
        let zip_bytes = build_test_zip(&[("demo/readme.txt", payload)]);
        let pkg_url = "https://example.org/packages/corpora/demo.zip";
        let idx_url = "https://example.org/index.xml";
        let xml = make_index_xml(
            "demo",
            "corpora",
            pkg_url,
            &zip_bytes,
            payload.len() as u64,
            "1",
            true,
        );

        let transport = MemoryTransport::new()
            .with_entry(idx_url, xml.as_bytes().to_vec())
            .with_entry(pkg_url, zip_bytes.clone());
        let dl = Downloader::new(transport, DownloadConfig::new().with_index_url(idx_url));

        let index = dl.fetch_index().unwrap();
        assert_eq!(
            dl.status(&index, "demo", &root).unwrap(),
            InstallStatus::NotInstalled
        );

        let installed = dl.download_collection(&index, "all", &root).unwrap();
        assert_eq!(installed, vec!["demo".to_owned()]);
        assert_eq!(
            dl.status(&index, "demo", &root).unwrap(),
            InstallStatus::Installed
        );

        // Shared download() skips already-installed package when force == false,
        // and re-installs cleanly when force == true.
        assert_eq!(
            dl.download(&index, "demo", &root, false).unwrap(),
            vec!["demo".to_owned()]
        );
        assert_eq!(
            dl.download(&index, "all", &root, true).unwrap(),
            vec!["demo".to_owned()]
        );

        // Tampering with extracted file transitions status to Stale.
        fs::write(base.join("corpora/demo/readme.txt"), b"short").unwrap();
        assert_eq!(
            dl.status(&index, "demo", &root).unwrap(),
            InstallStatus::Stale
        );

        // Removing extracted directory transitions unzip=true package to NotInstalled.
        fs::remove_dir_all(base.join("corpora/demo")).unwrap();
        assert_eq!(
            dl.status(&index, "demo", &root).unwrap(),
            InstallStatus::NotInstalled
        );

        // Tampering with the archive itself transitions status to OutOfDate.
        fs::write(base.join("corpora/demo.zip"), b"corrupted").unwrap();
        assert_eq!(
            dl.status(&index, "demo", &root).unwrap(),
            InstallStatus::OutOfDate
        );

        // Legacy MD5-only index entry still validates and installs when sha256_checksum is absent.
        let md5_xml = make_index_xml(
            "demo",
            "corpora",
            pkg_url,
            &zip_bytes,
            payload.len() as u64,
            "0",
            false,
        );
        let md5_index = parse_index_xml(&md5_xml).unwrap();
        let md5_base = temp_dir("md5_only");
        let md5_root = SafeRoot::new(&md5_base).unwrap();
        let out = dl.download_package(&md5_index, "demo", &md5_root).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(
            dl.status(&md5_index, "demo", &md5_root).unwrap(),
            InstallStatus::Installed
        );

        let _ = fs::remove_dir_all(&base);
        let _ = fs::remove_dir_all(&md5_base);
    }

    #[test]
    fn blocks_checksum_mismatch_url_schemes_xxe_zip_slip_and_cross_package_overwrite() {
        let base = temp_dir("sec");
        let root = SafeRoot::new(&base).unwrap();

        // XXE / DOCTYPE in index XML rejected as UnsafeXml.
        let xxe_xml = r#"<!DOCTYPE foo [<!ENTITY x "boom">]><nltk_data><packages/><collections/></nltk_data>"#;
        let xxe_err = parse_index_xml(xxe_xml).unwrap_err();
        assert!(matches!(
            xxe_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeXml,
                ..
            }
        ));

        // Malformed hex digest rejected as Serialization.
        let bad_hex_xml = r#"<nltk_data><packages><package id="p" subdir="corpora" size="1" unzipped_size="1" sha256_checksum="zzz" unzip="0" url="https://example.org/p.zip"/></packages><collections/></nltk_data>"#;
        assert!(matches!(
            parse_index_xml(bad_hex_xml),
            Err(NltkError::Serialization { .. })
        ));

        // Plaintext HTTP rejected by default, file:// always rejected.
        let http_dl = Downloader::new(
            MemoryTransport::new(),
            DownloadConfig::new().with_index_url("http://example.org/index.xml"),
        );
        assert!(matches!(
            http_dl.fetch_index(),
            Err(NltkError::InvalidArgument { .. })
        ));

        let file_dl = Downloader::new(
            MemoryTransport::new(),
            DownloadConfig::new().with_index_url("file:///etc/passwd"),
        );
        assert!(matches!(
            file_dl.fetch_index(),
            Err(NltkError::InvalidArgument { .. })
        ));

        // Checksum mismatch rejected as Domain error.
        let good_zip = build_test_zip(&[("demo/a.txt", b"hello")]);
        let bad_zip = build_test_zip(&[("demo/a.txt", b"HELLO")]);
        assert_eq!(good_zip.len(), bad_zip.len());
        let url = "https://example.org/packages/corpora/demo.zip";
        let xml = make_index_xml("demo", "corpora", url, &good_zip, 5, "1", true);
        let index = parse_index_xml(&xml).unwrap();
        let mismatch_dl = Downloader::new(
            MemoryTransport::new().with_entry(url, bad_zip),
            DownloadConfig::default(),
        );
        assert!(matches!(
            mismatch_dl.download_package(&index, "demo", &root),
            Err(NltkError::Domain {
                module: "downloader",
                ..
            })
        ));

        // Cross-package overwrite archive rejected with InvalidArchiveEntry.
        let cross_zip = build_test_zip(&[("other_pkg/poison.txt", b"evil")]);
        let cross_xml = make_index_xml("demo", "corpora", url, &cross_zip, 4, "1", true);
        let cross_index = parse_index_xml(&cross_xml).unwrap();
        let cross_dl = Downloader::new(
            MemoryTransport::new().with_entry(url, cross_zip),
            DownloadConfig::default(),
        );
        let cross_err = cross_dl
            .download_package(&cross_index, "demo", &root)
            .unwrap_err();
        assert!(matches!(
            cross_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::InvalidArchiveEntry,
                ..
            }
        ));

        // Zip Slip archive rejected with InvalidArchiveEntry.
        let slip_zip = build_test_zip(&[("demo/../../escape.txt", b"evil")]);
        let slip_xml = make_index_xml("demo", "corpora", url, &slip_zip, 4, "1", true);
        let slip_index = parse_index_xml(&slip_xml).unwrap();
        let slip_dl = Downloader::new(
            MemoryTransport::new().with_entry(url, slip_zip),
            DownloadConfig::default(),
        );
        let slip_err = slip_dl
            .download_package(&slip_index, "demo", &root)
            .unwrap_err();
        assert!(matches!(
            slip_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::InvalidArchiveEntry,
                ..
            }
        ));

        let _ = fs::remove_dir_all(&base);
    }
}
