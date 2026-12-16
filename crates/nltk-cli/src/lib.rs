//! Command-line interface library for the `nltk-resf` binary.
//!
//! Parses arguments and executes `download` and `tokenize` workflows without hidden global state
//! or external argument-parsing dependencies. Callers supply input streams, output buffers, and
//! an [`nltk_resf::downloader::HttpTransport`] implementation, enabling deterministic offline
//! testing with [`nltk_resf::downloader::MemoryTransport`] or
//! [`nltk_resf::downloader::OfflineTransport`].
//!
//! # Commands
//!
//! | Command / Flag | Effect |
//! | --- | --- |
//! | `download [OPTIONS] [ID...]` | Downloads, lists (`--list`), or inspects (`--status`) NLTK data packages and collections. |
//! | `tokenize [OPTIONS] [FILE]` | Tokenizes UTF-8 text from a file or standard input line by line. |
//! | `-h`, `--help` | Writes usage instructions to standard output. |
//! | `-V`, `--version` | Writes `nltk-resf <version>` to standard output. |
//!
//! # Exit Codes
//!
//! [`run_cli`] returns [`CliExitCode::Success`] (`0`), [`CliExitCode::RuntimeError`] (`1`), or
//! [`CliExitCode::UsageError`] (`2`).
//!
//! # Quick Start
//!
//! ```rust
//! use std::io::Cursor;
//!
//! use nltk_resf::downloader::OfflineTransport;
//! use nltk_resf_cli::{CliExitCode, run_cli};
//!
//! let mut stdout = Vec::new();
//! let mut stderr = Vec::new();
//! let code = run_cli(
//!     ["tokenize", "-t", "treebank", "-d", "|"],
//!     Cursor::new("don't stop\n"),
//!     &mut stdout,
//!     &mut stderr,
//!     &OfflineTransport,
//! );
//!
//! assert_eq!(code, CliExitCode::Success);
//! assert_eq!(String::from_utf8_lossy(&stdout), "do|n't|stop\n");
//! assert!(stderr.is_empty());
//! ```

// DD:F-3 — Deny unsafe code across the CLI library root.
// DD:DQ-152 — Declare #![deny(unsafe_code)] in crates/nltk-cli/src/lib.rs.
// DD:DQ-158 — Unify CLI binary name, help output, and error messages under nltk-resf.
#![deny(unsafe_code)]
// DD:DQ-164 — Enforce missing_docs across the CLI library crate.
#![warn(missing_docs)]

use std::env;
use std::fs;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use nltk_resf::data::DataFinder;
use nltk_resf::downloader::{
    DEFAULT_INDEX_URL, DownloadConfig, DownloadIndex, Downloader, HttpTransport, InstallStatus,
    default_download_dir,
};
use nltk_resf::pathsec::SafeRoot;
use nltk_resf::tokenize::{
    DEFAULT_MAX_TOKENIZE_INPUT_BYTES, TokenizerI, TreebankWordTokenizer, WhitespaceTokenizer,
    WordPunctTokenizer, sent_tokenize_with_finder, word_tokenize_with_finder,
};
use nltk_resf::{NltkError, Result};

const CLI_VERSION: &str = env!("CARGO_PKG_VERSION");

const TOP_LEVEL_HELP: &str = "\
Usage: nltk-resf <COMMAND> [OPTIONS]

Commands:
  download   Download, list, or inspect NLTK data packages and collections
  tokenize   Tokenize text from a file or stdin line by line

Options:
  -h, --help     Print help information
  -V, --version  Print version information
";

const DOWNLOAD_HELP: &str = "\
Usage: nltk-resf download [OPTIONS] [ID...]

Options:
  -d, --dir <DIR>                   Target download directory
  -u, --url <URL>                   Server index.xml URL (default: NLTK_DOWNLOAD_URL or official index)
  -q, --quiet                       Suppress progress output
  -f, --force                       Re-download even if already installed
  -e, --exit-on-error, --halt-on-error
                                    Stop immediately on the first error
      --list                        List available packages and collections with install status
      --status                      Print install status for specified IDs (or all packages)
      --allow-http                  Allow plaintext http:// URLs (for local mirrors/tests)
  -h, --help                        Print help information
";

const TOKENIZE_HELP: &str = "\
Usage: nltk-resf tokenize [OPTIONS] [FILE]

Options:
  -l, --language <LANG>             Punkt language name (default: english; `en` normalized to `english`)
  -t, --tokenizer <NAME>            Tokenizer: word (default), sent, whitespace, wordpunct, treebank
  -p, --preserve-line               Treat each input line as a single sentence (default: true)
      --no-preserve-line            Enable sentence splitting before word tokenization
  -d, --delimiter <STR>             Output token delimiter (default: \" \")
      --data-dir <DIR>              Override NLTK data directory for Punkt resources
  -h, --help                        Print help information
";

// DD:DQ-153 — Define explicit deterministic exit codes for CLI invocations.
/// Exit status codes returned by [`run_cli`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CliExitCode {
    /// Command completed successfully (`0`).
    Success,
    /// Runtime, I/O, lookup, network, or security error (`1`).
    RuntimeError,
    /// Invalid CLI arguments or missing required flags/operands (`2`).
    UsageError,
}

impl CliExitCode {
    /// Returns the numeric POSIX exit status code (`0`, `1`, or `2`).
    pub fn code(self) -> u8 {
        match self {
            Self::Success => 0,
            Self::RuntimeError => 1,
            Self::UsageError => 2,
        }
    }
}

impl From<CliExitCode> for ExitCode {
    fn from(value: CliExitCode) -> Self {
        ExitCode::from(value.code())
    }
}

/// Supported tokenizer modes for `nltk-resf tokenize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TokenizeMode {
    /// `word_tokenize` (Treebank/NLTKWord with optional Punkt sentence splitting).
    Word,
    /// `sent_tokenize` (Punkt sentence boundary detection).
    Sent,
    /// `WhitespaceTokenizer`.
    Whitespace,
    /// `WordPunctTokenizer`.
    WordPunct,
    /// `TreebankWordTokenizer`.
    Treebank,
}

/// Parsed options for `nltk-resf download`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DownloadArgs {
    /// Optional explicit destination directory (`-d` / `--dir`).
    pub dir: Option<PathBuf>,
    /// Optional explicit index XML URL (`-u` / `--url`).
    pub url: Option<String>,
    /// Suppress progress output (`-q` / `--quiet`).
    pub quiet: bool,
    /// Force re-download even if already installed (`-f` / `--force`).
    pub force: bool,
    /// Halt on the first error (`-e` / `--exit-on-error` / `--halt-on-error`).
    pub halt_on_error: bool,
    /// List packages and collections (`--list`).
    pub list: bool,
    /// Print status summary (`--status`).
    pub status: bool,
    /// Permit plaintext `http://` URLs (`--allow-http`).
    pub allow_http: bool,
    /// Positional package or collection identifiers.
    pub ids: Vec<String>,
    /// Show subcommand help (`-h` / `--help`).
    pub help: bool,
}

/// Parsed options for `nltk-resf tokenize`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizeArgs {
    /// Punkt language name (`-l` / `--language`, default `"english"`).
    pub language: String,
    /// Tokenizer strategy (`-t` / `--tokenizer`, default [`TokenizeMode::Word`]).
    pub tokenizer: TokenizeMode,
    /// Whether to skip sentence splitting in word mode (`-p`/`--preserve-line`, default `true`).
    pub preserve_line: bool,
    /// Delimiter used to join output tokens (`-d` / `--delimiter`, default `" "`).
    pub delimiter: String,
    /// Optional explicit NLTK data directory (`--data-dir`).
    pub data_dir: Option<PathBuf>,
    /// Optional input file path (reads from `stdin` when `None`).
    pub file: Option<PathBuf>,
    /// Show subcommand help (`-h` / `--help`).
    pub help: bool,
}

impl Default for TokenizeArgs {
    fn default() -> Self {
        Self {
            language: "english".to_owned(),
            tokenizer: TokenizeMode::Word,
            preserve_line: true,
            delimiter: " ".to_owned(),
            data_dir: None,
            file: None,
            help: false,
        }
    }
}

/// Top-level parsed CLI command.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CliCommand {
    /// Print top-level usage help.
    Help,
    /// Print CLI version.
    Version,
    /// Execute `nltk-resf download`.
    Download(DownloadArgs),
    /// Execute `nltk-resf tokenize`.
    Tokenize(TokenizeArgs),
}

// DD:DQ-152 — Parse CLI arguments using pure safe Rust without external parser dependencies.
/// Parses command-line arguments (excluding `argv[0]`) into a [`CliCommand`].
///
/// # Arguments
///
/// - `args`: Sequence of CLI tokens after the executable name.
///
/// # Returns
///
/// Returns the parsed [`CliCommand`] variant with normalized language names (`"en"` maps to
/// `"english"`).
///
/// # Errors
///
/// Returns an explanatory error message (`Err(String)`) when:
/// - `args` is empty or starts with an unknown subcommand or top-level flag.
/// - A flag requiring a value (`-d`/`--dir`, `-u`/`--url`, `-l`/`--language`, `-t`/`--tokenizer`,
///   `-d`/`--delimiter`, `--data-dir`) is missing its operand or given an empty path.
/// - An unknown flag or unsupported tokenizer name is supplied.
/// - `download` is invoked without `--help`, `--list`, `--status`, or any package/collection ID.
/// - `tokenize` receives more than one positional `FILE` operand.
///
/// # Examples
///
/// ```rust
/// use nltk_resf_cli::{CliCommand, TokenizeMode, parse_args};
///
/// let cmd = parse_args(["tokenize", "-l", "en", "-t", "wordpunct"]).unwrap();
/// match cmd {
///     CliCommand::Tokenize(args) => {
///         assert_eq!(args.language, "english");
///         assert_eq!(args.tokenizer, TokenizeMode::WordPunct);
///     }
///     _ => panic!("expected tokenize command"),
/// }
///
/// assert!(parse_args(["download"]).is_err());
/// ```
pub fn parse_args<I, S>(args: I) -> std::result::Result<CliCommand, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let items: Vec<String> = args.into_iter().map(|s| s.as_ref().to_owned()).collect();
    let Some(first) = items.first().map(String::as_str) else {
        return Err("missing subcommand (expected `download` or `tokenize`)".to_owned());
    };

    match first {
        "-h" | "--help" => Ok(CliCommand::Help),
        "-V" | "--version" => Ok(CliCommand::Version),
        "download" => parse_download_args(&items[1..]).map(CliCommand::Download),
        "tokenize" => parse_tokenize_args(&items[1..]).map(CliCommand::Tokenize),
        other => Err(format!(
            "unknown subcommand or option `{other}` (expected `download`, `tokenize`, `--help`, or `--version`)"
        )),
    }
}

/// Returns `true` when `args` selects `download` with `--allow-http`.
pub fn requests_allow_http<I, S>(args: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    matches!(
        parse_args(args),
        Ok(CliCommand::Download(dl)) if dl.allow_http
    )
}

fn parse_download_args(args: &[String]) -> std::result::Result<DownloadArgs, String> {
    let mut parsed = DownloadArgs::default();
    let mut i = 0usize;
    let mut positional_only = false;

    while i < args.len() {
        let arg = args[i].as_str();
        if positional_only {
            parsed.ids.push(arg.to_owned());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                positional_only = true;
            }
            "-h" | "--help" => {
                parsed.help = true;
            }
            "-q" | "--quiet" => {
                parsed.quiet = true;
            }
            "-f" | "--force" => {
                parsed.force = true;
            }
            "-e" | "--exit-on-error" | "--halt-on-error" => {
                parsed.halt_on_error = true;
            }
            "--list" => {
                parsed.list = true;
            }
            "--status" => {
                parsed.status = true;
            }
            "--allow-http" => {
                parsed.allow_http = true;
            }
            "-d" | "--dir" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| format!("option `{arg}` requires a directory path"))?;
                parsed.dir = Some(PathBuf::from(value));
            }
            "-u" | "--url" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| format!("option `{arg}` requires an index URL"))?;
                parsed.url = Some(value.clone());
            }
            other if other.starts_with("--dir=") => {
                let value = &other["--dir=".len()..];
                if value.is_empty() {
                    return Err("option `--dir` requires a non-empty directory path".to_owned());
                }
                parsed.dir = Some(PathBuf::from(value));
            }
            other if other.starts_with("--url=") => {
                let value = &other["--url=".len()..];
                if value.is_empty() {
                    return Err("option `--url` requires a non-empty index URL".to_owned());
                }
                parsed.url = Some(value.to_owned());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option `{other}` for `nltk-resf download`"));
            }
            id => {
                parsed.ids.push(id.to_owned());
            }
        }
        i += 1;
    }

    if !parsed.help && !parsed.list && !parsed.status && parsed.ids.is_empty() {
        return Err(
            "`nltk-resf download` requires at least one package/collection ID, `--list`, or `--status`"
                .to_owned(),
        );
    }

    Ok(parsed)
}

fn parse_tokenize_args(args: &[String]) -> std::result::Result<TokenizeArgs, String> {
    let mut parsed = TokenizeArgs::default();
    let mut i = 0usize;
    let mut positional_only = false;

    while i < args.len() {
        let arg = args[i].as_str();
        if positional_only {
            set_tokenize_file(&mut parsed, arg)?;
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                positional_only = true;
            }
            "-h" | "--help" => {
                parsed.help = true;
            }
            "-p" | "--preserve-line" => {
                parsed.preserve_line = true;
            }
            "--no-preserve-line" => {
                parsed.preserve_line = false;
            }
            "-l" | "--language" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| format!("option `{arg}` requires a language value"))?;
                parsed.language = normalize_language(value);
            }
            "-t" | "--tokenizer" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| format!("option `{arg}` requires a tokenizer name"))?;
                parsed.tokenizer = parse_tokenizer_mode(value)?;
            }
            "-d" | "--delimiter" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| format!("option `{arg}` requires a delimiter string"))?;
                parsed.delimiter = value.clone();
            }
            "--data-dir" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| "option `--data-dir` requires a directory path".to_owned())?;
                parsed.data_dir = Some(PathBuf::from(value));
            }
            other if other.starts_with("--language=") => {
                parsed.language = normalize_language(&other["--language=".len()..]);
            }
            other if other.starts_with("--tokenizer=") => {
                parsed.tokenizer = parse_tokenizer_mode(&other["--tokenizer=".len()..])?;
            }
            other if other.starts_with("--delimiter=") => {
                parsed.delimiter = other["--delimiter=".len()..].to_owned();
            }
            other if other.starts_with("--data-dir=") => {
                let value = &other["--data-dir=".len()..];
                if value.is_empty() {
                    return Err(
                        "option `--data-dir` requires a non-empty directory path".to_owned()
                    );
                }
                parsed.data_dir = Some(PathBuf::from(value));
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option `{other}` for `nltk-resf tokenize`"));
            }
            file => {
                set_tokenize_file(&mut parsed, file)?;
            }
        }
        i += 1;
    }

    Ok(parsed)
}

fn set_tokenize_file(parsed: &mut TokenizeArgs, file: &str) -> std::result::Result<(), String> {
    if parsed.file.is_some() {
        return Err(format!(
            "unexpected extra input file `{file}` (at most one FILE argument is accepted)"
        ));
    }
    parsed.file = Some(PathBuf::from(file));
    Ok(())
}

fn normalize_language(raw: &str) -> String {
    if raw.eq_ignore_ascii_case("en") {
        "english".to_owned()
    } else {
        raw.to_owned()
    }
}

fn parse_tokenizer_mode(raw: &str) -> std::result::Result<TokenizeMode, String> {
    match raw.to_ascii_lowercase().as_str() {
        "word" => Ok(TokenizeMode::Word),
        "sent" => Ok(TokenizeMode::Sent),
        "whitespace" => Ok(TokenizeMode::Whitespace),
        "wordpunct" => Ok(TokenizeMode::WordPunct),
        "treebank" => Ok(TokenizeMode::Treebank),
        other => Err(format!(
            "unknown tokenizer `{other}` (expected one of: word, sent, whitespace, wordpunct, treebank)"
        )),
    }
}

struct BorrowedTransport<'a, T: HttpTransport>(&'a T);

impl<T: HttpTransport> HttpTransport for BorrowedTransport<'_, T> {
    fn get_bytes(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>> {
        self.0.get_bytes(url, max_bytes)
    }
}

// DD:DQ-153 — Provide a pure dependency-injected CLI runner testable offline with MemoryTransport.
/// Executes the `nltk-resf` CLI with caller-supplied arguments, I/O streams, and [`HttpTransport`].
///
/// # Arguments
///
/// - `args`: Sequence of CLI arguments excluding `argv[0]`.
/// - `stdin`: Buffered input reader consumed by `tokenize` when no input file is given.
/// - `stdout`: Destination writer for help text, version output, download progress, and tokens.
/// - `stderr`: Destination writer for usage diagnostics and runtime error messages.
/// - `transport`: Network or in-memory [`HttpTransport`] used by `download`.
///
/// # Returns
///
/// Returns [`CliExitCode::Success`] on completion, [`CliExitCode::UsageError`] on invalid
/// arguments, or [`CliExitCode::RuntimeError`] on I/O, lookup, network, or security failures.
///
/// # Examples
///
/// ```rust
/// use std::io::Cursor;
///
/// use nltk_resf::downloader::OfflineTransport;
/// use nltk_resf_cli::{CliExitCode, run_cli};
///
/// let mut stdout = Vec::new();
/// let mut stderr = Vec::new();
/// let code = run_cli(["--version"], Cursor::new(""), &mut stdout, &mut stderr, &OfflineTransport);
///
/// assert_eq!(code, CliExitCode::Success);
/// assert!(String::from_utf8_lossy(&stdout).starts_with("nltk-resf "));
/// assert!(stderr.is_empty());
/// ```
pub fn run_cli<I, S, R, WOut, WErr, T>(
    args: I,
    stdin: R,
    stdout: &mut WOut,
    stderr: &mut WErr,
    transport: &T,
) -> CliExitCode
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
    R: BufRead,
    WOut: Write,
    WErr: Write,
    T: HttpTransport,
{
    let command = match parse_args(args) {
        Ok(cmd) => cmd,
        Err(msg) => {
            let _ = writeln!(stderr, "error: {msg}");
            let _ = write!(stderr, "{TOP_LEVEL_HELP}");
            return CliExitCode::UsageError;
        }
    };

    match command {
        CliCommand::Help => {
            if write!(stdout, "{TOP_LEVEL_HELP}").is_err() {
                return CliExitCode::RuntimeError;
            }
            CliExitCode::Success
        }
        CliCommand::Version => {
            if writeln!(stdout, "nltk-resf {CLI_VERSION}").is_err() {
                return CliExitCode::RuntimeError;
            }
            CliExitCode::Success
        }
        CliCommand::Download(dl_args) => {
            if dl_args.help {
                if write!(stdout, "{DOWNLOAD_HELP}").is_err() {
                    return CliExitCode::RuntimeError;
                }
                return CliExitCode::Success;
            }
            run_download(&dl_args, stdout, stderr, transport)
        }
        CliCommand::Tokenize(tok_args) => {
            if tok_args.help {
                if write!(stdout, "{TOKENIZE_HELP}").is_err() {
                    return CliExitCode::RuntimeError;
                }
                return CliExitCode::Success;
            }
            run_tokenize(&tok_args, stdin, stdout, stderr)
        }
    }
}

fn run_download<WOut, WErr, T>(
    args: &DownloadArgs,
    stdout: &mut WOut,
    stderr: &mut WErr,
    transport: &T,
) -> CliExitCode
where
    WOut: Write,
    WErr: Write,
    T: HttpTransport,
{
    let download_dir = match &args.dir {
        Some(dir) => dir.clone(),
        None => match default_download_dir() {
            Ok(dir) => dir,
            Err(err) => {
                let _ = writeln!(stderr, "error: {err}");
                return CliExitCode::RuntimeError;
            }
        },
    };

    if let Err(err) = fs::create_dir_all(&download_dir) {
        let _ = writeln!(
            stderr,
            "error: failed to create download directory `{}`: {err}",
            download_dir.display()
        );
        return CliExitCode::RuntimeError;
    }

    let root = match SafeRoot::new(&download_dir) {
        Ok(r) => r,
        Err(err) => {
            let _ = writeln!(stderr, "error: {err}");
            return CliExitCode::RuntimeError;
        }
    };

    let index_url = args
        .url
        .clone()
        .or_else(|| env::var("NLTK_DOWNLOAD_URL").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| DEFAULT_INDEX_URL.to_owned());

    let config = DownloadConfig::new()
        .with_index_url(index_url.clone())
        .with_allow_insecure_http(args.allow_http);
    let downloader = Downloader::new(BorrowedTransport(transport), config);

    let index = match downloader.fetch_index() {
        Ok(idx) => idx,
        Err(err) => {
            let _ = writeln!(stderr, "error: {err}");
            return CliExitCode::RuntimeError;
        }
    };

    if args.list {
        if let Err(err) = print_index_list(&downloader, &index, &index_url, &root, stdout) {
            let _ = writeln!(stderr, "error: {err}");
            return CliExitCode::RuntimeError;
        }
        return CliExitCode::Success;
    }

    if args.status {
        return print_status_summary(&downloader, &index, &args.ids, &root, stdout, stderr);
    }

    let mut had_error = false;
    for target_id in &args.ids {
        let pkg_ids = if index.collections.contains_key(target_id) {
            match index.resolve_collection_packages(target_id) {
                Ok(ids) => ids,
                Err(err) => {
                    let _ = writeln!(stderr, "error: {err}");
                    had_error = true;
                    if args.halt_on_error {
                        return CliExitCode::RuntimeError;
                    }
                    continue;
                }
            }
        } else if index.packages.contains_key(target_id) {
            vec![target_id.clone()]
        } else {
            let _ = writeln!(
                stderr,
                "error: package or collection `{target_id}` not found in download index"
            );
            had_error = true;
            if args.halt_on_error {
                return CliExitCode::RuntimeError;
            }
            continue;
        };

        for pkg_id in pkg_ids {
            match downloader.status(&index, &pkg_id, &root) {
                Ok(InstallStatus::Installed) if !args.force => {
                    if !args.quiet {
                        let _ = writeln!(
                            stdout,
                            "[nltk_data] Package {pkg_id} is already up-to-date!"
                        );
                    }
                    continue;
                }
                Ok(_) => {}
                Err(err) => {
                    let _ = writeln!(stderr, "error: {err}");
                    had_error = true;
                    if args.halt_on_error {
                        return CliExitCode::RuntimeError;
                    }
                    continue;
                }
            }

            if !args.quiet {
                let _ = writeln!(
                    stdout,
                    "[nltk_data] Downloading package {pkg_id} to {}...",
                    root.as_path().display()
                );
            }
            if let Err(err) = downloader.download(&index, &pkg_id, &root, true) {
                let _ = writeln!(stderr, "error: {err}");
                had_error = true;
                if args.halt_on_error {
                    return CliExitCode::RuntimeError;
                }
            }
        }
    }

    if had_error {
        CliExitCode::RuntimeError
    } else {
        CliExitCode::Success
    }
}

fn print_index_list<T: HttpTransport, WOut: Write>(
    downloader: &Downloader<T>,
    index: &DownloadIndex,
    index_url: &str,
    root: &SafeRoot,
    stdout: &mut WOut,
) -> Result<()> {
    let banner = "=".repeat(26 + index_url.len());
    writeln_io(stdout, &banner)?;
    writeln_io(stdout, &format!(" Data server index for <{index_url}>"))?;
    writeln_io(stdout, &banner)?;

    let mut saw_stale = false;
    let mut saw_partial = false;

    writeln_io(stdout, "Packages:")?;
    for pkg in index.packages.values() {
        let status = downloader.status(index, &pkg.id, root)?;
        let mark = match status {
            InstallStatus::Installed => '*',
            InstallStatus::OutOfDate | InstallStatus::Stale => {
                saw_stale = true;
                '-'
            }
            InstallStatus::NotInstalled => ' ',
            _ => ' ',
        };
        let padded_id = pad_dots(&pkg.id, 20);
        writeln_io(stdout, &format!("  [{mark}] {padded_id} {}", pkg.name))?;
    }
    writeln_io(stdout, "")?;

    writeln_io(stdout, "Collections:")?;
    for col in index.collections.values() {
        let mark = collection_status_mark(downloader, index, &col.id, root)?;
        if mark == '-' {
            saw_stale = true;
        } else if mark == 'P' {
            saw_partial = true;
        }
        let padded_id = pad_dots(&col.id, 20);
        writeln_io(stdout, &format!("  [{mark}] {padded_id} {}", col.name))?;
    }
    writeln_io(stdout, "")?;

    let mut legend = "([*] marks installed packages".to_owned();
    if saw_stale {
        legend.push_str("; [-] marks out-of-date or corrupt packages");
    }
    if saw_partial {
        legend.push_str("; [P] marks partially installed collections");
    }
    legend.push(')');
    writeln_io(stdout, &legend)?;
    Ok(())
}

fn print_status_summary<T: HttpTransport, WOut: Write, WErr: Write>(
    downloader: &Downloader<T>,
    index: &DownloadIndex,
    ids: &[String],
    root: &SafeRoot,
    stdout: &mut WOut,
    stderr: &mut WErr,
) -> CliExitCode {
    let targets: Vec<String> = if ids.is_empty() {
        index.packages.keys().cloned().collect()
    } else {
        ids.to_vec()
    };

    let mut had_error = false;
    for id in targets {
        if index.packages.contains_key(&id) {
            match downloader.status(index, &id, root) {
                Ok(status) => {
                    if writeln!(stdout, "{id}\t{}", status_label(status)).is_err() {
                        return CliExitCode::RuntimeError;
                    }
                }
                Err(err) => {
                    let _ = writeln!(stderr, "error: {err}");
                    had_error = true;
                }
            }
        } else if index.collections.contains_key(&id) {
            match collection_status_label(downloader, index, &id, root) {
                Ok(label) => {
                    if writeln!(stdout, "{id}\t{label}").is_err() {
                        return CliExitCode::RuntimeError;
                    }
                }
                Err(err) => {
                    let _ = writeln!(stderr, "error: {err}");
                    had_error = true;
                }
            }
        } else {
            let _ = writeln!(
                stderr,
                "error: package or collection `{id}` not found in download index"
            );
            had_error = true;
        }
    }

    if had_error {
        CliExitCode::RuntimeError
    } else {
        CliExitCode::Success
    }
}

fn collection_status_mark<T: HttpTransport>(
    downloader: &Downloader<T>,
    index: &DownloadIndex,
    collection_id: &str,
    root: &SafeRoot,
) -> Result<char> {
    let pkg_ids = index.resolve_collection_packages(collection_id)?;
    let mut has_installed = false;
    let mut has_not_installed = false;
    let mut has_stale = false;

    for pkg_id in pkg_ids {
        match downloader.status(index, &pkg_id, root)? {
            InstallStatus::Installed => has_installed = true,
            InstallStatus::NotInstalled => has_not_installed = true,
            InstallStatus::OutOfDate | InstallStatus::Stale => has_stale = true,
            _ => has_not_installed = true,
        }
    }

    if has_stale {
        Ok('-')
    } else if has_installed && has_not_installed {
        Ok('P')
    } else if has_installed {
        Ok('*')
    } else {
        Ok(' ')
    }
}

fn collection_status_label<T: HttpTransport>(
    downloader: &Downloader<T>,
    index: &DownloadIndex,
    collection_id: &str,
    root: &SafeRoot,
) -> Result<&'static str> {
    match collection_status_mark(downloader, index, collection_id, root)? {
        '*' => Ok("installed"),
        '-' => Ok("stale"),
        'P' => Ok("partial"),
        _ => Ok("not installed"),
    }
}

fn status_label(status: InstallStatus) -> &'static str {
    match status {
        InstallStatus::Installed => "installed",
        InstallStatus::NotInstalled => "not installed",
        InstallStatus::OutOfDate => "out of date",
        InstallStatus::Stale => "stale",
        _ => "unknown",
    }
}

fn pad_dots(id: &str, width: usize) -> String {
    let char_len = id.chars().count();
    if char_len >= width {
        id.to_owned()
    } else {
        let mut out = String::with_capacity(id.len() + (width - char_len));
        out.push_str(id);
        for _ in 0..(width - char_len) {
            out.push('.');
        }
        out
    }
}

fn writeln_io<W: Write>(out: &mut W, line: &str) -> Result<()> {
    writeln!(out, "{line}").map_err(|err| NltkError::io("writing CLI stdout", err))
}

fn run_tokenize<R, WOut, WErr>(
    args: &TokenizeArgs,
    mut stdin: R,
    stdout: &mut WOut,
    stderr: &mut WErr,
) -> CliExitCode
where
    R: BufRead,
    WOut: Write,
    WErr: Write,
{
    let finder = match &args.data_dir {
        Some(dir) => DataFinder::new(vec![dir.clone()]),
        None => DataFinder::from_env(),
    };

    if let Some(path) = &args.file {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(err) => {
                let _ = writeln!(
                    stderr,
                    "error: failed to read input file `{}`: {err}",
                    path.display()
                );
                return CliExitCode::RuntimeError;
            }
        };
        if bytes.len() > DEFAULT_MAX_TOKENIZE_INPUT_BYTES {
            let _ = writeln!(
                stderr,
                "error: input file `{}` ({} bytes) exceeds maximum tokenization limit ({DEFAULT_MAX_TOKENIZE_INPUT_BYTES} bytes)",
                path.display(),
                bytes.len()
            );
            return CliExitCode::RuntimeError;
        }
        let text = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(err) => {
                let _ = writeln!(
                    stderr,
                    "error: input file `{}` is not valid UTF-8: {err}",
                    path.display()
                );
                return CliExitCode::RuntimeError;
            }
        };
        for line in text.lines() {
            if let Err(err) = tokenize_and_write_line(line, args, &finder, stdout) {
                let _ = writeln!(stderr, "error: {err}");
                return CliExitCode::RuntimeError;
            }
        }
        return CliExitCode::Success;
    }

    let mut line = String::new();
    loop {
        line.clear();
        match stdin.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let trimmed = line.trim_end_matches(['\r', '\n']);
                if let Err(err) = tokenize_and_write_line(trimmed, args, &finder, stdout) {
                    let _ = writeln!(stderr, "error: {err}");
                    return CliExitCode::RuntimeError;
                }
            }
            Err(err) => {
                let _ = writeln!(stderr, "error: failed reading UTF-8 line from stdin: {err}");
                return CliExitCode::RuntimeError;
            }
        }
    }

    CliExitCode::Success
}

fn tokenize_and_write_line<WOut: Write>(
    line: &str,
    args: &TokenizeArgs,
    finder: &DataFinder,
    stdout: &mut WOut,
) -> Result<()> {
    let tokens = match args.tokenizer {
        TokenizeMode::Word => {
            word_tokenize_with_finder(line, &args.language, args.preserve_line, finder)?
        }
        TokenizeMode::Sent => sent_tokenize_with_finder(line, &args.language, finder)?,
        TokenizeMode::Whitespace => WhitespaceTokenizer::new().tokenize(line)?,
        TokenizeMode::WordPunct => WordPunctTokenizer::new().tokenize(line)?,
        TokenizeMode::Treebank => TreebankWordTokenizer::new().tokenize(line)?,
    };
    let joined = tokens.join(&args.delimiter);
    writeln_io(stdout, &joined)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use nltk_resf::downloader::{MemoryTransport, OfflineTransport};

    use super::*;

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xffff_ffff;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central_dir = Vec::new();

        for (name, data) in entries {
            let name_bytes = name.as_bytes();
            let crc = crc32_ieee(data);
            let size = data.len() as u32;
            let offset = out.len() as u32;

            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(data);

            central_dir.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            central_dir.extend_from_slice(&20u16.to_le_bytes());
            central_dir.extend_from_slice(&20u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&crc.to_le_bytes());
            central_dir.extend_from_slice(&size.to_le_bytes());
            central_dir.extend_from_slice(&size.to_le_bytes());
            central_dir.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u32.to_le_bytes());
            central_dir.extend_from_slice(&offset.to_le_bytes());
            central_dir.extend_from_slice(name_bytes);
        }

        let cd_offset = out.len() as u32;
        let cd_size = central_dir.len() as u32;
        out.extend_from_slice(&central_dir);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    fn sha256_hex(data: &[u8]) -> String {
        const INIT: [u32; 8] = [
            0x6a09_e667,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];
        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];
        let mut state = INIT;
        let bit_len = (data.len() as u64).wrapping_mul(8);
        let mut padded = data.to_vec();
        padded.push(0x80);
        while padded.len() % 64 != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());
        for block in padded.as_chunks::<64>().0 {
            let mut w = [0u32; 64];
            for (i, slot) in w.iter_mut().take(16).enumerate() {
                let off = i * 4;
                *slot = u32::from_be_bytes([
                    block[off],
                    block[off + 1],
                    block[off + 2],
                    block[off + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = h
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            state[0] = state[0].wrapping_add(a);
            state[1] = state[1].wrapping_add(b);
            state[2] = state[2].wrapping_add(c);
            state[3] = state[3].wrapping_add(d);
            state[4] = state[4].wrapping_add(e);
            state[5] = state[5].wrapping_add(f);
            state[6] = state[6].wrapping_add(g);
            state[7] = state[7].wrapping_add(h);
        }
        state.iter().map(|w| format!("{w:08x}")).collect()
    }

    #[test]
    fn parses_help_version_download_and_tokenize_flags() {
        assert_eq!(parse_args(["--help"]).unwrap(), CliCommand::Help);
        assert_eq!(parse_args(["-V"]).unwrap(), CliCommand::Version);
        assert!(parse_args(["download"]).is_err());

        let dl = parse_args([
            "download",
            "-d",
            "/tmp/data",
            "-u",
            "https://example.org/index.xml",
            "-q",
            "-f",
            "--halt-on-error",
            "--allow-http",
            "punkt_tab",
        ])
        .unwrap();
        assert_eq!(
            dl,
            CliCommand::Download(DownloadArgs {
                dir: Some(PathBuf::from("/tmp/data")),
                url: Some("https://example.org/index.xml".to_owned()),
                quiet: true,
                force: true,
                halt_on_error: true,
                list: false,
                status: false,
                allow_http: true,
                ids: vec!["punkt_tab".to_owned()],
                help: false,
            })
        );

        let tok = parse_args([
            "tokenize",
            "-l",
            "en",
            "-t",
            "wordpunct",
            "--no-preserve-line",
            "-d",
            "|",
        ])
        .unwrap();
        assert_eq!(
            tok,
            CliCommand::Tokenize(TokenizeArgs {
                language: "english".to_owned(),
                tokenizer: TokenizeMode::WordPunct,
                preserve_line: false,
                delimiter: "|".to_owned(),
                data_dir: None,
                file: None,
                help: false,
            })
        );
    }

    #[test]
    fn help_version_and_usage_errors_return_expected_exit_codes() {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            ["--help"],
            Cursor::new(""),
            &mut out,
            &mut err,
            &OfflineTransport,
        );
        assert_eq!(code, CliExitCode::Success);
        assert!(String::from_utf8(out).unwrap().contains("Usage: nltk-resf"));
        assert!(err.is_empty());

        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            ["--version"],
            Cursor::new(""),
            &mut out,
            &mut err,
            &OfflineTransport,
        );
        assert_eq!(code, CliExitCode::Success);
        assert_eq!(
            String::from_utf8(out).unwrap().trim(),
            format!("nltk-resf {CLI_VERSION}")
        );

        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            ["download"],
            Cursor::new(""),
            &mut out,
            &mut err,
            &OfflineTransport,
        );
        assert_eq!(code, CliExitCode::UsageError);
        assert!(
            String::from_utf8(err)
                .unwrap()
                .contains("requires at least one")
        );
    }

    #[test]
    fn download_list_install_status_and_halt_on_error_work_offline_with_memory_transport() {
        let dir = env::temp_dir().join(format!("nltk_cli_dl_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let payload = b"sample corpus text";
        let zip_bytes = build_stored_zip(&[("demo/doc.txt", payload)]);
        let sha256 = sha256_hex(&zip_bytes);
        let index_url = "https://example.org/nltk_data/index.xml";
        let pkg_url = "https://example.org/nltk_data/packages/corpora/demo.zip";
        let index_xml = format!(
            r#"<?xml version="1.0"?>
<nltk_data>
  <packages>
    <package id="demo" name="Demo Corpus" subdir="corpora" size="{}" unzipped_size="{}" sha256_checksum="{sha256}" unzip="1" url="{pkg_url}" />
  </packages>
  <collections>
    <collection id="core" name="Core Bundle">
      <item ref="demo" />
    </collection>
  </collections>
</nltk_data>"#,
            zip_bytes.len(),
            payload.len()
        );

        let transport = MemoryTransport::new()
            .with_entry(index_url, index_xml.into_bytes())
            .with_entry(pkg_url, zip_bytes);
        let dir_str = dir.to_string_lossy().to_string();

        // --list before install shows [ ].
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            ["download", "-d", &dir_str, "-u", index_url, "--list"],
            Cursor::new(""),
            &mut out,
            &mut err,
            &transport,
        );
        assert_eq!(code, CliExitCode::Success);
        let list_before = String::from_utf8(out).unwrap();
        assert!(list_before.contains("[ ] demo................ Demo Corpus"));
        assert!(list_before.contains("[ ] core................ Core Bundle"));

        // Install collection `core`.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            ["download", "-d", &dir_str, "-u", index_url, "core"],
            Cursor::new(""),
            &mut out,
            &mut err,
            &transport,
        );
        assert_eq!(code, CliExitCode::Success);
        assert!(
            String::from_utf8(out)
                .unwrap()
                .contains("Downloading package demo")
        );
        assert!(err.is_empty());

        // Re-running without --force reports already up-to-date.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            ["download", "-d", &dir_str, "-u", index_url, "demo"],
            Cursor::new(""),
            &mut out,
            &mut err,
            &transport,
        );
        assert_eq!(code, CliExitCode::Success);
        assert!(
            String::from_utf8(out)
                .unwrap()
                .contains("already up-to-date")
        );

        // --status reports installed for both package and collection.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            [
                "download", "-d", &dir_str, "-u", index_url, "--status", "demo", "core",
            ],
            Cursor::new(""),
            &mut out,
            &mut err,
            &transport,
        );
        assert_eq!(code, CliExitCode::Success);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "demo\tinstalled\ncore\tinstalled\n"
        );

        // Missing ID with -e halts immediately with RuntimeError.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            [
                "download",
                "-d",
                &dir_str,
                "-u",
                index_url,
                "-e",
                "missing_pkg",
                "demo",
            ],
            Cursor::new(""),
            &mut out,
            &mut err,
            &transport,
        );
        assert_eq!(code, CliExitCode::RuntimeError);
        assert!(String::from_utf8(err).unwrap().contains("missing_pkg"));
        assert!(out.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tokenize_supports_stdin_and_file_modes_deterministically() {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            ["tokenize", "-d", "|"],
            Cursor::new("Hello, world!\nRust NLTK."),
            &mut out,
            &mut err,
            &OfflineTransport,
        );
        assert_eq!(code, CliExitCode::Success);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "Hello|,|world|!\nRust|NLTK|.\n"
        );
        assert!(err.is_empty());

        let file = env::temp_dir().join(format!("nltk_cli_tok_{}.txt", std::process::id()));
        fs::write(&file, "don't stop\n").unwrap();
        let file_str = file.to_string_lossy().to_string();
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            ["tokenize", "-t", "treebank", &file_str],
            Cursor::new(""),
            &mut out,
            &mut err,
            &OfflineTransport,
        );
        let _ = fs::remove_file(&file);
        assert_eq!(code, CliExitCode::Success);
        assert_eq!(String::from_utf8(out).unwrap(), "do n't stop\n");
    }
}
