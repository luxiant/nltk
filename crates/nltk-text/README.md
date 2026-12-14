# nltk-resf-text

Layer-2 text processing crate for the `nltk-resf` workspace providing thread-safe tokenizers, Punkt sentence boundary detection, pure-Rust stemmers, evaluation metrics, and collocation finders.

This crate is a Layer 2 component of [`nltk-resf`](https://github.com/luxiant/nltk). Most users should depend on `nltk-resf` directly unless they require only tokenization, stemming, metrics, and collocations.

## Usage

```toml
[dependencies]
nltk-resf-text = "1.0"
```

```rust
use nltk_resf_text::metrics::edit_distance;
use nltk_resf_text::stem::{PorterStemmer, StemmerI};
use nltk_resf_text::tokenize::{NLTKWordTokenizer, TokenizerI};

fn main() -> nltk_resf_infra::Result<()> {
    let tokens = NLTKWordTokenizer::new().tokenize("Cats are running.")?;
    assert_eq!(tokens, vec!["Cats", "are", "running", "."]);
    assert_eq!(PorterStemmer::new().stem("running")?, "run");
    assert_eq!(edit_distance("kitten", "sitting")?, 3);
    Ok(())
}
```

## License

Licensed under the Apache License, Version 2.0. See the root [LICENSE](https://github.com/luxiant/nltk/blob/main/LICENSE) for details.
