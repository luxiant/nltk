//! Private synchronous HTTP/TLS transport adapter isolating `ureq` behind [`HttpTransport`].

use std::fmt;
use std::io::Read;
use std::time::Duration;

use crate::downloader::HttpTransport;
use crate::error::{NltkError, Result};

// DD:DQ-151 — Define explicit default timeout, redirect, and User-Agent constants.
/// Default TCP/TLS connection timeout for [`HttpClientTransport`] (30 seconds).
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Default socket read and response header timeout for [`HttpClientTransport`] (120 seconds).
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(120);

/// Default maximum number of HTTP redirects followed per request.
pub const DEFAULT_MAX_REDIRECTS: u32 = 5;

// DD:DQ-158 — Unify the default HTTP User-Agent under the nltk-resf crate namespace.
/// Default `User-Agent` header value sent by [`HttpClientTransport`].
pub const DEFAULT_USER_AGENT: &str = concat!("nltk-resf/", env!("CARGO_PKG_VERSION"));

// DD:DQ-16 — Provide Default and builder methods without leaking external HTTP crate types.
// DD:DQ-150 — Expose owned HttpTransportConfig for synchronous HttpClientTransport construction.
// DD:DQ-151 — Enforce HTTPS-only by default with explicit timeouts and redirect cap.
/// Configuration for [`HttpClientTransport`].
///
/// # Examples
///
/// ```rust
/// use std::time::Duration;
/// use nltk_resf_infra::downloader::{DEFAULT_USER_AGENT, HttpTransportConfig};
///
/// let config = HttpTransportConfig::new()
///     .with_connect_timeout(Duration::from_secs(10))
///     .with_max_redirects(3);
/// assert!(!config.allow_http);
/// assert_eq!(config.max_redirects, 3);
/// assert!(config.user_agent.starts_with("nltk-resf/"));
/// assert_eq!(config.user_agent, DEFAULT_USER_AGENT);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpTransportConfig {
    /// Maximum time allowed to establish a TCP connection and TLS handshake.
    pub connect_timeout: Duration,
    /// Maximum time allowed per transport read and while receiving response headers.
    pub read_timeout: Duration,
    /// Maximum number of HTTP redirects followed per request (defaults to `5`).
    pub max_redirects: u32,
    /// Whether plaintext `http://` URLs are allowed (defaults to `false`).
    pub allow_http: bool,
    /// Value sent in the HTTP `User-Agent` request header.
    pub user_agent: String,
}

impl Default for HttpTransportConfig {
    fn default() -> Self {
        Self {
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            read_timeout: DEFAULT_READ_TIMEOUT,
            max_redirects: DEFAULT_MAX_REDIRECTS,
            allow_http: false,
            user_agent: DEFAULT_USER_AGENT.to_owned(),
        }
    }
}

impl HttpTransportConfig {
    /// Create an [`HttpTransportConfig`] with default HTTPS-only safety settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the connection timeout.
    pub fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Override the read and response-header timeout.
    pub fn with_read_timeout(mut self, timeout: Duration) -> Self {
        self.read_timeout = timeout;
        self
    }

    /// Override the maximum number of HTTP redirects followed per request.
    pub fn with_max_redirects(mut self, max_redirects: u32) -> Self {
        self.max_redirects = max_redirects;
        self
    }

    /// Allow or disallow plaintext `http://` URLs.
    pub fn with_allow_http(mut self, allow_http: bool) -> Self {
        self.allow_http = allow_http;
        self
    }

    /// Override the `User-Agent` request header value.
    pub fn with_user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = user_agent.into();
        self
    }
}

// DD:DQ-150 — Implement thread-safe synchronous HttpTransport backed privately by ureq.
/// Synchronous HTTP/TLS [`HttpTransport`] implementation backed by pure-Rust TLS.
///
/// Enforces HTTPS-only requests by default, audits every redirect hop locally to prevent
/// HTTPS-to-HTTP downgrades and non-network schemes, and bounds streamed response bytes.
///
/// # Examples
///
/// ```rust,no_run
/// use nltk_resf_infra::downloader::{
///     DEFAULT_INDEX_URL, DEFAULT_MAX_DOWNLOAD_BYTES, HttpClientTransport, HttpTransport,
///     HttpTransportConfig,
/// };
///
/// # fn main() -> nltk_resf_infra::Result<()> {
/// let transport = HttpClientTransport::new(HttpTransportConfig::default());
/// let xml_bytes = transport.get_bytes(DEFAULT_INDEX_URL, DEFAULT_MAX_DOWNLOAD_BYTES)?;
/// assert!(!xml_bytes.is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct HttpClientTransport {
    config: HttpTransportConfig,
    agent: ureq::Agent,
}

impl fmt::Debug for HttpClientTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpClientTransport")
            .field("config", &self.config)
            .finish()
    }
}

impl Default for HttpClientTransport {
    fn default() -> Self {
        Self::new(HttpTransportConfig::default())
    }
}

impl HttpClientTransport {
    /// Construct a new [`HttpClientTransport`] using `config`.
    pub fn new(config: HttpTransportConfig) -> Self {
        // DD:DQ-151 — Disable ureq automatic redirects and status errors so every hop is audited locally.
        let agent_config = ureq::Agent::config_builder()
            .https_only(!config.allow_http)
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_connect(Some(config.connect_timeout))
            .timeout_per_read(Some(config.read_timeout))
            .timeout_recv_response(Some(config.read_timeout))
            .user_agent(config.user_agent.as_str())
            .build();
        let agent = ureq::Agent::new_with_config(agent_config);
        Self { config, agent }
    }

    /// Borrow the active [`HttpTransportConfig`].
    pub fn config(&self) -> &HttpTransportConfig {
        &self.config
    }
}

impl HttpTransport for HttpClientTransport {
    // DD:DQ-151 — Enforce scheme/downgrade/redirect/streaming-size boundaries without leaking external errors.
    fn get_bytes(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>> {
        let started_https = validate_initial_url(url, self.config.allow_http)?;
        let mut current_url = url.to_owned();

        for hop in 0..=self.config.max_redirects {
            let response = self
                .agent
                .get(&current_url)
                .call()
                .map_err(|err| map_transport_error(&current_url, err))?;

            let status = response.status().as_u16();
            if is_redirect_status(status) {
                if hop == self.config.max_redirects {
                    return Err(NltkError::domain(
                        "downloader",
                        format!(
                            "exceeded maximum redirect limit ({}) while fetching `{url}`",
                            self.config.max_redirects
                        ),
                    ));
                }
                let raw_location = response
                    .headers()
                    .get("location")
                    .ok_or_else(|| {
                        NltkError::domain(
                            "downloader",
                            format!("HTTP {status} redirect from `{current_url}` missing Location header"),
                        )
                    })?
                    .to_str()
                    .map_err(|_| {
                        NltkError::domain(
                            "downloader",
                            format!(
                                "HTTP {status} redirect from `{current_url}` contains non-UTF-8 Location header"
                            ),
                        )
                    })?;

                let next_url = resolve_redirect_url(&current_url, raw_location)?;
                validate_redirect_target(
                    &current_url,
                    &next_url,
                    started_https,
                    self.config.allow_http,
                )?;
                current_url = next_url;
                continue;
            }

            if !(200..300).contains(&status) {
                return Err(NltkError::domain(
                    "downloader",
                    format!("HTTP status {status} while fetching `{current_url}`"),
                ));
            }

            if let Some(len_header) = response.headers().get("content-length")
                && let Ok(len_str) = len_header.to_str()
                && let Ok(declared_len) = len_str.trim().parse::<u64>()
                && declared_len > max_bytes as u64
            {
                return Err(NltkError::domain(
                    "downloader",
                    format!(
                        "response Content-Length ({declared_len} bytes) for `{current_url}` exceeds limit ({max_bytes} bytes)"
                    ),
                ));
            }

            let limit_plus_one = (max_bytes as u64).saturating_add(1);
            let mut reader = response.into_body().into_reader().take(limit_plus_one);
            let mut body = Vec::new();
            reader.read_to_end(&mut body).map_err(|err| {
                NltkError::domain(
                    "downloader",
                    format!("failed reading HTTP response body from `{current_url}`: {err}"),
                )
            })?;

            if body.len() > max_bytes {
                return Err(NltkError::domain(
                    "downloader",
                    format!(
                        "response body for `{current_url}` exceeded maximum allowed size ({max_bytes} bytes)"
                    ),
                ));
            }

            return Ok(body);
        }

        Err(NltkError::domain(
            "downloader",
            format!(
                "exceeded maximum redirect limit ({}) while fetching `{url}`",
                self.config.max_redirects
            ),
        ))
    }
}

fn is_redirect_status(status: u16) -> bool {
    matches!(status, 301 | 302 | 303 | 307 | 308)
}

fn has_control_chars(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn validate_initial_url(url: &str, allow_http: bool) -> Result<bool> {
    if url.is_empty() || has_control_chars(url) {
        return Err(NltkError::invalid_argument(
            "url",
            "URL must be non-empty and must not contain ASCII control characters",
        ));
    }
    if let Some(rest) = strip_scheme_ascii(url, "https://") {
        if rest.is_empty() || rest.starts_with('/') {
            return Err(NltkError::invalid_argument(
                "url",
                format!("HTTPS URL `{url}` is missing a host"),
            ));
        }
        return Ok(true);
    }
    if let Some(rest) = strip_scheme_ascii(url, "http://") {
        if !allow_http {
            return Err(NltkError::invalid_argument(
                "url",
                format!("plaintext HTTP URL `{url}` is disallowed by HttpTransportConfig"),
            ));
        }
        if rest.is_empty() || rest.starts_with('/') {
            return Err(NltkError::invalid_argument(
                "url",
                format!("HTTP URL `{url}` is missing a host"),
            ));
        }
        return Ok(false);
    }
    Err(NltkError::invalid_argument(
        "url",
        format!("unsupported or non-network URL scheme in `{url}`"),
    ))
}

fn validate_redirect_target(
    from_url: &str,
    next_url: &str,
    started_https: bool,
    allow_http: bool,
) -> Result<()> {
    if next_url.is_empty() || has_control_chars(next_url) {
        return Err(NltkError::domain(
            "downloader",
            format!("refusing malformed redirect Location from `{from_url}`"),
        ));
    }
    if let Some(rest) = strip_scheme_ascii(next_url, "https://") {
        if rest.is_empty() || rest.starts_with('/') {
            return Err(NltkError::domain(
                "downloader",
                format!("refusing redirect to HTTPS URL missing host: `{next_url}`"),
            ));
        }
        return Ok(());
    }
    if let Some(rest) = strip_scheme_ascii(next_url, "http://") {
        if started_https {
            return Err(NltkError::domain(
                "downloader",
                format!(
                    "refusing HTTPS-to-HTTP redirect downgrade from `{from_url}` to `{next_url}`"
                ),
            ));
        }
        if !allow_http {
            return Err(NltkError::domain(
                "downloader",
                format!("refusing redirect to plaintext HTTP URL `{next_url}`"),
            ));
        }
        if rest.is_empty() || rest.starts_with('/') {
            return Err(NltkError::domain(
                "downloader",
                format!("refusing redirect to HTTP URL missing host: `{next_url}`"),
            ));
        }
        return Ok(());
    }
    Err(NltkError::domain(
        "downloader",
        format!("refusing redirect to disallowed URL scheme `{next_url}`"),
    ))
}

fn strip_scheme_ascii<'a>(url: &'a str, expected_lower_scheme: &str) -> Option<&'a str> {
    let prefix = url.get(..expected_lower_scheme.len())?;
    if prefix.eq_ignore_ascii_case(expected_lower_scheme) {
        url.get(expected_lower_scheme.len()..)
    } else {
        None
    }
}

fn resolve_redirect_url(base_url: &str, location: &str) -> Result<String> {
    let trimmed = location.trim();
    if trimmed.is_empty() || has_control_chars(trimmed) {
        return Err(NltkError::domain(
            "downloader",
            format!("redirect from `{base_url}` has an empty or unsafe Location header"),
        ));
    }

    // Absolute URL with explicit scheme (e.g., https://, http://, file://, ftp://).
    if has_explicit_scheme(trimmed) {
        return Ok(trimmed.to_owned());
    }

    let (scheme, rest) = split_scheme(base_url).ok_or_else(|| {
        NltkError::domain(
            "downloader",
            format!("cannot resolve relative redirect against base URL `{base_url}`"),
        )
    })?;

    // Scheme-relative URL (`//host/path`).
    if let Some(after_slashes) = trimmed.strip_prefix("//") {
        return Ok(format!("{scheme}://{after_slashes}"));
    }

    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };

    if trimmed.starts_with('/') {
        return Ok(format!("{scheme}://{authority}{trimmed}"));
    }

    // Relative path against the directory of the current URL path.
    let base_path = path_and_query.split(['?', '#']).next().unwrap_or("/");
    let dir = match base_path.rfind('/') {
        Some(idx) => &base_path[..=idx],
        None => "/",
    };
    Ok(format!("{scheme}://{authority}{dir}{trimmed}"))
}

fn has_explicit_scheme(s: &str) -> bool {
    let Some((candidate, _)) = s.split_once(':') else {
        return false;
    };
    let mut chars = candidate.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
}

fn split_scheme(url: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = url.split_once("://")?;
    Some((scheme, rest))
}

fn map_transport_error(url: &str, err: ureq::Error) -> NltkError {
    match err {
        ureq::Error::RequireHttpsOnly(_) => NltkError::invalid_argument(
            "url",
            format!("plaintext HTTP URL `{url}` is disallowed by HttpTransportConfig"),
        ),
        ureq::Error::BadUri(detail) => {
            NltkError::invalid_argument("url", format!("invalid URL `{url}`: {detail}"))
        }
        other => NltkError::domain(
            "downloader",
            format!("HTTP request failed for `{url}`: {other}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    use super::*;

    fn spawn_loopback_server<F>(max_requests: usize, handler: F) -> (String, thread::JoinHandle<()>)
    where
        F: Fn(&str, &[String]) -> Vec<u8> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let handle = thread::spawn(move || {
            for _ in 0..max_requests {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).is_err() {
                    break;
                }
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_owned();
                let mut headers = Vec::new();
                loop {
                    let mut line = String::new();
                    match reader.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let trimmed = line.trim_end_matches(['\r', '\n']);
                            if trimmed.is_empty() {
                                break;
                            }
                            headers.push(trimmed.to_owned());
                        }
                    }
                }
                let raw_response = handler(&path, &headers);
                let _ = stream.write_all(&raw_response);
                let _ = stream.flush();
            }
        });
        (base_url, handle)
    }

    #[test]
    fn fetches_200_ok_and_sends_configured_user_agent() {
        let (base_url, handle) = spawn_loopback_server(1, |path, headers| {
            let has_ua = headers.iter().any(|h| {
                h.to_ascii_lowercase()
                    .starts_with("user-agent: nltk-test/1")
            });
            assert_eq!(path, "/hello.txt");
            assert!(has_ua, "missing expected User-Agent in {headers:?}");
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello".to_vec()
        });

        let transport = HttpClientTransport::new(
            HttpTransportConfig::new()
                .with_allow_http(true)
                .with_user_agent("nltk-test/1"),
        );
        let body = transport
            .get_bytes(&format!("{base_url}/hello.txt"), 1024)
            .unwrap();
        assert_eq!(body, b"hello");
        handle.join().unwrap();
    }

    #[test]
    fn follows_redirects_within_cap_and_rejects_excessive_redirects() {
        let (base_url, handle) = spawn_loopback_server(2, |path, _headers| {
            match path {
            "/start" => b"HTTP/1.1 302 Found\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
            "/final" => b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".to_vec(),
            _ => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
        }
        });

        let transport = HttpClientTransport::new(
            HttpTransportConfig::new()
                .with_allow_http(true)
                .with_max_redirects(2),
        );
        let body = transport
            .get_bytes(&format!("{base_url}/start"), 64)
            .unwrap();
        assert_eq!(body, b"ok");
        handle.join().unwrap();

        let (loop_url, loop_handle) = spawn_loopback_server(2, |_path, _headers| {
            b"HTTP/1.1 302 Found\r\nLocation: /loop\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_vec()
        });
        let tight = HttpClientTransport::new(
            HttpTransportConfig::new()
                .with_allow_http(true)
                .with_max_redirects(1),
        );
        let err = tight
            .get_bytes(&format!("{loop_url}/loop"), 64)
            .unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "downloader",
                ..
            }
        ));
        loop_handle.join().unwrap();
    }

    #[test]
    fn enforces_https_default_blocks_downgrade_and_non_network_redirect() {
        let default_transport = HttpClientTransport::default();
        assert!(matches!(
            default_transport.get_bytes("http://127.0.0.1:9/index.xml", 1024),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            default_transport.get_bytes("file:///etc/passwd", 1024),
            Err(NltkError::InvalidArgument { .. })
        ));

        // HTTPS -> HTTP downgrade must be refused even when allow_http == true.
        let downgrade = validate_redirect_target(
            "https://example.org/index.xml",
            "http://example.org/index.xml",
            true,
            true,
        );
        assert!(matches!(
            downgrade,
            Err(NltkError::Domain {
                module: "downloader",
                ..
            })
        ));

        // Server redirecting to file:// must be blocked before any follow-up request.
        let (base_url, handle) = spawn_loopback_server(1, |_path, _headers| {
            b"HTTP/1.1 302 Found\r\nLocation: file:///etc/passwd\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
        });
        let transport = HttpClientTransport::new(HttpTransportConfig::new().with_allow_http(true));
        let err = transport
            .get_bytes(&format!("{base_url}/evil"), 1024)
            .unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "downloader",
                ..
            }
        ));
        handle.join().unwrap();
    }

    #[test]
    fn enforces_max_bytes_streaming_cap_and_maps_non_2xx_status() {
        // Response without Content-Length exceeding max_bytes must be cut off during streaming read.
        let (base_url, handle) = spawn_loopback_server(2, |path, _headers| {
            match path {
            "/big" => b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n0123456789ABCDEF".to_vec(),
            "/missing" => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
            _ => b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
        }
        });

        let transport = HttpClientTransport::new(HttpTransportConfig::new().with_allow_http(true));
        let too_big = transport
            .get_bytes(&format!("{base_url}/big"), 8)
            .unwrap_err();
        assert!(matches!(
            too_big,
            NltkError::Domain {
                module: "downloader",
                ..
            }
        ));

        let not_found = transport
            .get_bytes(&format!("{base_url}/missing"), 1024)
            .unwrap_err();
        assert!(matches!(
            not_found,
            NltkError::Domain {
                module: "downloader",
                ..
            }
        ));
        handle.join().unwrap();
    }
}
