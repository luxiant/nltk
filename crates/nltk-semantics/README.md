# nltk-resf-semantics

Layer-6 formal semantics and first-order automated reasoning crate for the `nltk-resf` workspace covering model-theoretic evaluation, Cooper storage, Discourse Representation Theory (DRT), linear logic, Glue Semantics, relation extraction, Hole Semantics, LFG, Tableau and Resolution theorem provers, discourse testing, and nonmonotonic reasoning.

This crate is a Layer 6 component of [`nltk-resf`](https://github.com/luxiant/nltk). Most users should depend on `nltk-resf` directly unless they require only formal semantics and automated theorem proving.

## Usage

```toml
[dependencies]
nltk-resf-semantics = "0.1"
```

```rust
use nltk_resf_core::logic::Expression;
use nltk_resf_semantics::inference::{Prover, ResolutionProver};
use nltk_resf_semantics::sem::{Assignment, EvalValue, Model, read_valuation};

fn main() -> nltk_resf_infra::Result<()> {
    let val = read_valuation("john => j\nwalk => {j}")?;
    let dom = val.domain();
    let model = Model::new(dom.clone(), val)?;
    assert_eq!(model.evaluate("walk(john)", &Assignment::empty(dom))?, EvalValue::Bool(true));
    assert!(ResolutionProver::default().prove(Some(&Expression::from_string("P(a)")?), &[Expression::from_string("all x.P(x)")?])?);
    Ok(())
}
```

## License

Licensed under the Apache License, Version 2.0. See the root [LICENSE](https://github.com/luxiant/nltk/blob/main/LICENSE) for details.
