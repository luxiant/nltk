# nltk-resf-core

Layer-1 core domain data structures for the `nltk-resf` workspace covering frequency and probability distributions, syntax trees, dependency graphs, reentrant feature structures, formal grammars, and first-order predicate logic.

This crate is a Layer 1 component of [`nltk-resf`](https://github.com/luxiant/nltk). Most users should depend on `nltk-resf` directly unless they require only core NLP data structures and grammar types.

## Usage

```toml
[dependencies]
nltk-resf-core = "1.0"
```

```rust
use nltk_resf_core::grammar::CFG;
use nltk_resf_core::probability::FreqDist;
use nltk_resf_core::tree::Tree;

fn main() -> nltk_resf_infra::Result<()> {
    let freq = FreqDist::from_iter_checked(["the", "cat", "the"])?;
    assert_eq!(freq.count(&"the"), 2);
    let tree = Tree::from_string("(S (NP cats) (VP sleep))")?;
    let cfg = CFG::from_string("S -> NP VP\nNP -> 'cats'\nVP -> 'sleep'")?;
    assert_eq!((tree.leaves().len(), cfg.productions().len()), (2, 3));
    Ok(())
}
```

## License

Licensed under the Apache License, Version 2.0. See the root [LICENSE](https://github.com/luxiant/nltk/blob/main/LICENSE) for details.
