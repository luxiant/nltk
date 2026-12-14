# nltk-resf-infra

Layer-0 infrastructure crate for the `nltk-resf` workspace providing unified errors, deterministic collections, path sandboxing, resource-bounded regular expressions, safe XML parsing, non-pickle codecs, stateless data lookup, and an offline-testable downloader.

This crate is a Layer 0 component of [`nltk-resf`](https://github.com/luxiant/nltk). Most users should depend on `nltk-resf` directly unless they require only the infrastructure and security primitives.

## Usage

```toml
[dependencies]
nltk-resf-infra = "0.1"
```

```rust
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
use nltk_resf_infra::util::ngrams;

fn main() -> nltk_resf_infra::Result<()> {
    let matcher = BoundedRegex::new(r"[A-Za-z]+", RedosLimits::default())?;
    assert_eq!(matcher.find_all("Rust NLP")?, vec![(0, 4), (5, 8)]);
    let bigrams: Vec<Vec<&str>> = ngrams(["natural", "language", "toolkit"], 2)?.collect();
    assert_eq!(bigrams.len(), 2);
    Ok(())
}
```

## License

Licensed under the Apache License, Version 2.0. See the root [LICENSE](https://github.com/luxiant/nltk/blob/main/LICENSE) for details.
