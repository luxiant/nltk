# nltk-resf-corpus

Layer-3 corpus crate for the `nltk-resf` workspace providing pure-Rust character encodings, lazy corpus views, format readers, WordNet 3.0/3.1, stateless `WordNetLemmatizer`, and 2-tier corpus loaders.

This crate is a Layer 3 component of [`nltk-resf`](https://github.com/luxiant/nltk). Most users should depend on `nltk-resf` directly unless they require only corpus readers and lexical resource loaders.

## Usage

```toml
[dependencies]
nltk-resf-corpus = "1.0"
```

```rust
use nltk_resf_corpus::encoding::CorpusEncoding;
use nltk_resf_corpus::reader::tagged::{str2tuple, tuple2str};

fn main() -> nltk_resf_infra::Result<()> {
    let decoded = CorpusEncoding::Latin1.decode_bytes(b"caf\xe9")?;
    assert_eq!(decoded, "café");
    let (word, tag) = str2tuple("flies/VBZ", "/");
    assert_eq!(tuple2str(&word, tag.as_deref(), "/")?, "flies/VBZ");
    Ok(())
}
```

## License

Licensed under the Apache License, Version 2.0. See the root [LICENSE](https://github.com/luxiant/nltk/blob/main/LICENSE) for details.
