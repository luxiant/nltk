# nltk-resf-parse

Layer-5 syntactic parsing crate for the `nltk-resf` workspace providing shallow chunking, named-entity chunking, CFG/PCFG/feature-CFG chart parsing, projective/non-projective/transition dependency parsing, Combinatory Categorial Grammar (CCG), and TGrep2 tree-pattern search.

This crate is a Layer 5 component of [`nltk-resf`](https://github.com/luxiant/nltk). Most users should depend on `nltk-resf` directly unless they require only chunking and syntactic parsing.

## Usage

```toml
[dependencies]
nltk-resf-parse = "1.0"
```

```rust
use nltk_resf_core::grammar::CFG;
use nltk_resf_parse::parse::{EarleyChartParser, ParserI};

fn main() -> nltk_resf_infra::Result<()> {
    let cfg = CFG::from_string("S -> NP VP\nNP -> 'cats'\nVP -> 'sleep'")?;
    let trees = EarleyChartParser::new(cfg).parse(&["cats", "sleep"])?;
    assert_eq!(trees.len(), 1);
    assert_eq!(trees[0].label(), "S");
    Ok(())
}
```

## License

Licensed under the Apache License, Version 2.0. See the root [LICENSE](https://github.com/luxiant/nltk/blob/main/LICENSE) for details.
