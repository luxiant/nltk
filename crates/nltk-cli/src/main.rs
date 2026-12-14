//! Thin binary entry point for the pure safe Rust `nltk-resf` CLI.

// DD:F-3 — Deny unsafe code across the CLI binary root.
// DD:DQ-152 — Declare #![deny(unsafe_code)] in crates/nltk-cli/src/main.rs.
// DD:DQ-158 — Expose the CLI binary under the nltk-resf namespace.
#![deny(unsafe_code)]

use std::env;
use std::io;
use std::process::ExitCode;

use nltk_resf::downloader::{HttpClientTransport, HttpTransportConfig};
use nltk_resf_cli::{requests_allow_http, run_cli};

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let allow_http = requests_allow_http(&raw_args);
    let transport =
        HttpClientTransport::new(HttpTransportConfig::default().with_allow_http(allow_http));

    let stdin = io::stdin();
    let stdout = io::stdout();
    let stderr = io::stderr();

    run_cli(
        &raw_args,
        stdin.lock(),
        &mut stdout.lock(),
        &mut stderr.lock(),
        &transport,
    )
    .into()
}
