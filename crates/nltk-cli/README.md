# nltk-resf-cli

Command-line interface binary (`nltk-resf`) and dependency-injected CLI library for downloading NLTK data packages and tokenizing UTF-8 text streams.

This crate is the CLI frontend of [`nltk-resf`](https://github.com/luxiant/nltk). Install it for the `nltk-resf` executable, or depend on `nltk-resf` directly when embedding NLP functionality in a Rust library or application.

## Usage

```bash
cargo install nltk-resf-cli
nltk-resf download punkt_tab
echo "don't stop" | nltk-resf tokenize -t treebank -d "|"
```

```rust
use std::io::Cursor;
use nltk_resf::downloader::OfflineTransport;
use nltk_resf_cli::{CliExitCode, run_cli};

let (mut out, mut err) = (Vec::new(), Vec::new());
let code = run_cli(["tokenize", "-d", "|"], Cursor::new("Hello, world!\n"), &mut out, &mut err, &OfflineTransport);
assert_eq!(code, CliExitCode::Success);
assert_eq!(String::from_utf8_lossy(&out), "Hello|,|world|!\n");
```

## License

Licensed under the Apache License, Version 2.0. See the root [LICENSE](https://github.com/luxiant/nltk/blob/main/LICENSE) for details.
