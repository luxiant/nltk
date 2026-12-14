# nltk-resf-nlp

Layer-4 NLP algorithms crate for the `nltk-resf` workspace covering classification, vector-space clustering, n-gram language modeling, transformation-based learning, POS tagging, sentiment analysis, word sense disambiguation, statistical machine translation, text exploration, and corpus-dependent tokenizers.

This crate is a Layer 4 component of [`nltk-resf`](https://github.com/luxiant/nltk). Most users should depend on `nltk-resf` directly unless they require only the Layer-4 statistical NLP algorithms.

## Usage

```toml
[dependencies]
nltk-resf-nlp = "0.1"
```

```rust
use nltk_resf_nlp::tag::{DefaultTagger, TaggerI};
use nltk_resf_nlp::translate::bleu_score::sentence_bleu;

fn main() -> nltk_resf_infra::Result<()> {
    let tagged = DefaultTagger::new("NN").tag(&["cats", "sleep"])?;
    assert_eq!(tagged[0], ("cats".to_owned(), Some("NN".to_owned())));
    let sent: Vec<String> = ["the", "cat", "sat", "on", "mat"].iter().map(|s| (*s).to_owned()).collect();
    let score = sentence_bleu(&[sent.clone()], &sent, &[0.25; 4], None, false)?;
    assert!((score - 1.0).abs() < 1e-12);
    Ok(())
}
```

## License

Licensed under the Apache License, Version 2.0. See the root [LICENSE](https://github.com/luxiant/nltk/blob/main/LICENSE) for details.
