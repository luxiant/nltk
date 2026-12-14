# nltk-resf

[![Crates.io](https://img.shields.io/crates/v/nltk-resf.svg?style=flat)](https://crates.io/crates/nltk-resf)
[![docs.rs](https://img.shields.io/docsrs/nltk-resf?style=flat)](https://docs.rs/nltk-resf)
[![MSRV](https://img.shields.io/badge/MSRV-1.95-blue?style=flat)](#installation-and-feature-flags)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat)](LICENSE)
[![Unsafe](https://img.shields.io/badge/unsafe-deny-brightgreen?style=flat)](#design-guarantees-and-key-capabilities)

`nltk-resf` is a pure-Rust implementation of the Natural Language Toolkit (NLTK), aligned with Python NLTK `v3.10.4` across tokenization, stemming, evaluation metrics, corpus readers, WordNet, statistical NLP, syntactic parsing, formal semantics, and first-order theorem proving. The workspace organizes these subsystems into a unidirectional crate graph with safe Rust, deterministic execution, stateless resource loading, and explicit input limits.

## Design Guarantees and Key Capabilities

- **Safe Rust boundary**: Production crates enforce `#![deny(unsafe_code)]` with zero production `unwrap()` or panic paths.
- **Deterministic execution**: Ordered collections (`BTreeMap`, `BTreeSet`), canonical tie-breaking, and explicit `SplitMix64` PRNG seeds produce reproducible outputs.
- **Stateless context injection**: Readers, taggers, parsers, and loaders accept explicit `DataFinder` and `SafeRoot` handles instead of hidden global registries, and loaded models implement `Send + Sync`.
- **Bounded inputs and non-pickle codecs**: Filesystem sandboxing, archive decompression caps, XML entity rejection, linear-time `BoundedRegex`, and search-depth ceilings protect untrusted inputs. Models load from `punkt_tab` TSV, Maxent TSV, averaged-perceptron JSON, and whitelist-based `jsontags` instead of Python `pickle`.
- **Acyclic namespace layout**: Cyclic module clusters are separated across layers, and translation alignment evaluation (`nltk_resf::translate::metrics`) is isolated from top-level `nltk_resf::metrics`.

## Installation and Feature Flags

Requires Rust 1.95 or later (`edition = "2024"`).

```bash
cargo add nltk-resf
```

Or add the dependency in `Cargo.toml`:

```toml
[dependencies]
nltk-resf = "1.0"
```

To enable synchronous HTTPS package downloads (`nltk_resf::download` and `nltk_resf::download_to`), opt into the `http` feature:

```toml
[dependencies]
nltk-resf = { version = "1.0", features = ["http"] }
```

The default build provides offline pure-Rust execution and excludes HTTP/TLS clients (`ureq`, `rustls`) and CLI binaries.

| Feature | Default | Enabled Capabilities | Dependency Impact |
| --- | --- | --- | --- |
| `default` | Yes | Offline pure-Rust NLP library across layers 0 through 6 | Core dependencies only (`regex`, `serde`, `serde_json`, `zip`); excludes `ureq`, `rustls`, and CLI binaries |
| `http` | No | `download`, `download_to`, `downloader::HttpClientTransport`, `downloader::HttpTransportConfig` | Adds synchronous `ureq` with pure-Rust `rustls` TLS (no async runtime) |

## Quick Start

The following self-contained example runs offline from in-memory inputs:

```rust
use nltk_resf::{
    CFG, EarleyChartParser, FreqDist, NLTKWordTokenizer, ParserI, PorterStemmer, StemmerI,
    TokenizerI,
};

fn main() -> nltk_resf::Result<()> {
    let tokens = NLTKWordTokenizer::new().tokenize("Cats are running quickly.")?;
    let stemmer = PorterStemmer::new();
    let stems: Vec<String> = tokens
        .iter()
        .map(|tok| stemmer.stem(tok))
        .collect::<nltk_resf::Result<_>>()?;

    let freq = FreqDist::from_iter_checked(stems.iter().map(String::as_str))?;
    assert_eq!(freq.count(&"run"), 1);

    let grammar = CFG::from_string("S -> NP VP\nNP -> 'cats'\nVP -> 'sleep'")?;
    let trees = EarleyChartParser::new(grammar).parse(&["cats", "sleep"])?;
    assert_eq!(trees.len(), 1);
    assert_eq!(trees[0].label(), "S");
    Ok(())
}
```

With the `http` feature enabled, fetch NLTK data packages into the default data directory:

```rust
let installed = nltk_resf::download("punkt_tab")?;
```

## CLI Usage

Install the standalone `nltk-resf` binary from the `nltk-resf-cli` crate:

```bash
cargo install nltk-resf-cli
nltk-resf download punkt_tab
echo "Hello, world!" | nltk-resf tokenize -t treebank -d "|"
```

| Subcommand / Flag | Purpose |
| --- | --- |
| `download [OPTIONS] [ID...]` | Download, list (`--list`), or inspect (`--status`) NLTK data packages and collections |
| `tokenize [OPTIONS] [FILE]` | Tokenize UTF-8 input from a file or `stdin` (`word`, `sent`, `whitespace`, `wordpunct`, `treebank`) |
| `-h`, `--help` | Print top-level or subcommand usage help |
| `-V`, `--version` | Print CLI version information |

## Migration from Python NLTK

| Aspect | Python NLTK (`v3.10.4`) | `nltk-resf` |
| --- | --- | --- |
| Error handling | Runtime exceptions | Typed `nltk_resf::Result<T>` (`Result<T, NltkError>`) |
| State management | Global `nltk.data.path` and `LazyCorpusLoader` singletons | Explicit `DataFinder` / `SafeRoot` and 3-tier stateless helpers (`*_with`, `*_with_finder`, default) |
| Thread safety | GIL-bound mutable objects | Immutable `Send + Sync` readers, taggers, and parsers |
| Serialization | `pickle` and `jsontags` | Non-pickle `punkt_tab` TSV, Maxent TSV, perceptron JSON, and `jsontags` |
| Determinism | Hash iteration and process-global RNG | Ordered `BTreeMap`/`BTreeSet` and explicit PRNG seeds |
| Namespace layout | Wildcard re-exports (`translate.metrics` shadows `metrics`) | Explicit re-exports only; `translate::metrics` isolated from `metrics` |
| GUI and external tools | Tkinter GUIs, Matplotlib plots, JVM/C wrappers | Intentionally omitted from the pure-Rust core |

## Architecture and Workspace Layout

The workspace enforces a unidirectional acyclic dependency graph across 10 crates. See [docs/architecture.md](docs/architecture.md) (internal architecture specification, written in Korean) for layer invariants, data structures, and dependency isolation contracts.

```text
nltk-resf-cli (CLI binary + testable CLI library)
  └── nltk-resf (top-level public facade, explicit re-exports only)
        └── nltk-resf-semantics (Layer 6: sem, inference)
              └── nltk-resf-parse (Layer 5: chunk, parse, ccg, tgrep)
                    └── nltk-resf-nlp (Layer 4: classify, cluster, lm, tbl, tag, sentiment, wsd, translate, text, tokenize)
                          └── nltk-resf-corpus (Layer 3: encoding, reader, WordNet, WordNetLemmatizer, loaders)
                                └── nltk-resf-text (Layer 2: tokenize, stem, metrics, collocations)
                                      └── nltk-resf-core (Layer 1: probability, tree, dependency, featstruct, grammar, logic)
                                            └── nltk-resf-infra (Layer 0: error, collections, util, pathsec, redos, xml, jsontags, tabdata, data, downloader)
xtask (workspace CI, ledger, and dependency-isolation automation; unbundled)
```

| Crate | Directory | Layer / Role | Publishable |
| --- | --- | --- | --- |
| `nltk-resf` | `.` | Top-level public facade and explicit re-exports | Yes |
| `nltk-resf-infra` | `crates/nltk-infra` | Layer 0: errors, collections, pathsec, ReDoS, XML, codecs, data, downloader | Yes |
| `nltk-resf-core` | `crates/nltk-core` | Layer 1: probability, trees, dependency graphs, feature structures, grammars, logic | Yes |
| `nltk-resf-text` | `crates/nltk-text` | Layer 2: tokenizers, Punkt, stemmers, metrics, collocations | Yes |
| `nltk-resf-corpus` | `crates/nltk-corpus` | Layer 3: encodings, corpus readers, WordNet, lemmatizer, stateless loaders | Yes |
| `nltk-resf-nlp` | `crates/nltk-nlp` | Layer 4: classify, cluster, lm, tbl, tag, sentiment, wsd, translate, text | Yes |
| `nltk-resf-parse` | `crates/nltk-parse` | Layer 5: chunk, CFG/PCFG/feature/dependency parsers, CCG, TGrep2 | Yes |
| `nltk-resf-semantics` | `crates/nltk-semantics` | Layer 6: model evaluation, Cooper storage, DRT, Glue, relextract, provers | Yes |
| `nltk-resf-cli` | `crates/nltk-cli` | CLI binary (`nltk-resf`) and dependency-injected CLI engine | Yes |
| `xtask` | `xtask` | Workspace formatting, clippy, test, doc, and policy verification | No |

## Scope, Limitations, and Local Verification

| Category | Items |
| --- | --- |
| Supported | Pure-Rust layers 0 through 6 (32 public facade modules), offline corpus and model loaders, optional synchronous HTTPS downloader (`http` feature), and `nltk-resf` CLI (`download`, `tokenize`) |
| Deferred | External binary or JVM wrappers (`Stanford`, `CoreNLP`, `Malt`, `Bllip`, `Prover9`, `Mace4`, `Boxer`, `Weka`, `CRF`), external ML and scientific bridges (`numpy`, `scipy`, `scikit-learn`), and peripheral utility modules outside the core NLP pipeline |
| Not Supported | Python `pickle` deserialization, GUI applications and Matplotlib plotting, live Twitter/social-network API clients, and wildcard facade re-exports |

### Verification Matrix and Community Contributions

All workspace gates pass in the primary local Linux development environment, and GitHub Actions workflows cover Linux, Windows, macOS, MSRV, and live `nltk_data` parity. Verification reports and fixes for environments outside this baseline are welcome:

| Environment / Workload | Verification Status | What Contributors Can Verify |
| --- | --- | --- |
| Fedora Linux 42 on WSL2 (`x86_64-unknown-linux-gnu`, Intel Core Ultra 5 225H, 7.4 GiB RAM, `rustc 1.95.0`) | Verified locally | Full 6-stage `cargo xtask ci`, default and `--features http` builds, `--release` test suite, `x86_64-pc-windows-gnu` cross-compilation check, and offline `cargo bench --bench pipeline_bench` suite |
| GitHub Actions CI (`ubuntu-latest`, `windows-latest`, `macos-latest`) | Configured in `.github/workflows/` | Offline 3-axis CI (`ci.yml`: Linux CI, Windows/macOS tests and doc-tests, MSRV `1.95.0`) and 43-package `nltk_data` parity workflow (`nltk-data-parity.yml`) |
| Rust `1.89`–`1.94` toolchains | Community verification requested | Earliest compatible stable compilers below the declared MSRV `1.95` |
| Non-`x86_64`, 32-bit, and big-endian targets | Community verification requested | Pointer-width arithmetic, UTF-8 span indexing, numeric determinism |
| High-memory workloads, >64 MiB corpora, Fat LTO release builds | Community verification requested | Large corpus streaming under custom `CorpusLimits` and release link-time optimization |
| Bare-metal profiling (`perf`, `valgrind`) | Community verification requested | Hardware counter profiling and cache behavior on native Linux/macOS |
| Enterprise proxies and custom root CAs | Community verification requested | Live-network `nltk-resf download` with `http` feature and custom TLS trust stores |
| Large `framenet_v17` archive extraction | Community verification requested | Extracting `framenet_v17` (>256 MiB uncompressed, >10,000 entries) under raised `ArchiveLimits` |

Run the canonical workspace verification pipeline locally:

```bash
CARGO_BUILD_JOBS=4 cargo xtask ci
cargo test --workspace
cargo test --workspace --all-features
cargo bench --bench pipeline_bench
```

## License and Attribution

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). See [CHANGELOG.md](CHANGELOG.md) for release notes.

`nltk-resf` is an independent pure-Rust implementation informed by the Python [Natural Language Toolkit (NLTK)](https://github.com/nltk/nltk) (`v3.10.4`, Apache-2.0; Copyright (C) 2001-2026 NLTK Project; original authors Steven Bird, Edward Loper, and Ewan Klein).
