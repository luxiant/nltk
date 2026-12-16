# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.1] - 2026-12-16

### Fixed
- Replace constant-size `chunks_exact` calls with `as_chunks`, slice fill loops with `slice::fill`, and indexed range loops with iterators to satisfy Rust `1.100` Clippy lints while preserving MSRV `1.95`.
- Format canonicalized Windows paths as RFC 8089 `file:///...` URIs (stripping `\\?\` prefixes and converting backslashes) in `nltk-resf-infra` `DataFinder` tests, and compare `validate_archive_member_path` doc-test outputs via `Path` equality for cross-platform separator compatibility.
- Remove the unused direct `serde` dependency from `nltk-resf-infra` and redundant `package.homepage` entries matching `package.repository` across published workspace manifests to eliminate Cargo `1.100` manifest warnings.

## [1.0.0] - 2026-12-14

### Added
- Publish the initial pure-Rust `nltk-resf` workspace aligned with Python NLTK `v3.10.4` across nine publishable crates (`nltk-resf`, `nltk-resf-infra`, `nltk-resf-core`, `nltk-resf-text`, `nltk-resf-corpus`, `nltk-resf-nlp`, `nltk-resf-parse`, `nltk-resf-semantics`, and `nltk-resf-cli`) requiring Rust `1.95` (`edition = "2024"`).
- Provide Layer-0 infrastructure (`nltk-resf-infra`): unified `NltkError`, deterministic `OrderedMap` and `LazySequence` combinators, `SafeRoot`/`SafePath` sandboxing, `BoundedRegex`, safe XML parsing, non-pickle `jsontags` and `tabdata` codecs, stateless `DataFinder`, offline-testable `Downloader<T>`, and optional synchronous HTTPS transport behind the `http` feature (`ureq` with `rustls`).
- Provide Layer-1 core data structures (`nltk-resf-core`): `FreqDist`, `ConditionalFreqDist`, nine probability estimators, owned `Tree`/`ImmutableTree`/`ProbabilisticTree`/`ParentedView`, `DependencyGraph`, first-order predicate logic and lambda calculus AST, arena-backed reentrant `FeatStruct`, and `CFG`/`PCFG`/`FeatureGrammar`/`DependencyGrammar` with `ResourceDecoder` implementations.
- Provide Layer-2 text processing (`nltk-resf-text`): 17 standard tokenizers, `Punkt` sentence segmentation with non-pickle `punkt_tab` decoding, nine pure-Rust stemmers, evaluation metrics (`distance`, `scores`, sparse `ConfusionMatrix`, `AnnotationTask`, `segmentation`, `spearman`, `paice`, `association` with pure-Rust `fisher`), and bigram/trigram/quadgram collocation finders.
- Provide Layer-3 corpus and lexical resources (`nltk-resf-corpus`): nine pure-Rust character encodings (including JIS X 0208 EUC-JP), lazy `CorpusView`, 16 corpus reader families, WordNet 3.0/3.1 with `omw-1.4` and six similarity metrics, stateless `WordNetLemmatizer`, structured readers (`SentiWordNet`, `PropBank`, `NomBank`, `VerbNet`, `FrameNet`, `SemCor`), and 32 two-tier stateless loaders.
- Provide Layer-4 statistical NLP (`nltk-resf-nlp`): `NaiveBayes`, `DecisionTree`, `Maxent` (GIS/IIS and non-pickle TSV codecs), `PositiveNaiveBayes`, and `TextCat` classifiers; `KMeans`, `GAAC`, and `EM` vector-space clusterers; seven interpolated and backoff n-gram language models; TBL and POS taggers (`Default`, `Regexp`, `Affix`, `Ngram`, `ClassifierBased`, `Brill`, `HMM`, `TnT`, `PerceptronTagger`, `pos_tag`); VADER sentiment analysis; Lesk WSD; IBM Models 1 through 5, `StackDecoder`, and machine-translation metrics (`bleu`, `nist`, `chrf`, `meteor`, `gleu`, `ribes`, `gale_church`); `Text`/`TextCollection`; and `TextTilingTokenizer`/`NISTTokenizer`.
- Provide Layer-5 syntactic parsing (`nltk-resf-parse`): `RegexpParser` and `NEChunkParser` chunkers; `RecursiveDescent`, `ShiftReduce`, `Stepping`, `Chart`, `Earley`, `Viterbi`, `pchart`, and `FeatureChart` parsers; projective, non-projective, and transition dependency parsers; Combinatory Categorial Grammar (`CCGChartParser`); and `TGrep2` tree search.
- Provide Layer-6 formal semantics and theorem proving (`nltk-resf-semantics`): three-valued model evaluation, Cooper storage, Discourse Representation Theory (`DRT`), linear logic and Glue Semantics, relation extraction, Skolemization, Hole Semantics, LFG `FStructure`, non-recursive `TableauProver`, `ResolutionProver`, `DiscourseTester`, and nonmonotonic provers.
- Provide the top-level `nltk-resf` facade with explicit `pub use` re-exports across 32 modules (isolating `translate::metrics` from top-level `metrics`), the standalone `nltk-resf` CLI (`download`, `tokenize`, `--help`, `--version`), GitHub Actions CI and 43-package `nltk_data` parity workflows, and an offline eight-pipeline benchmark suite.

### Security
- Enforce `#![deny(unsafe_code)]`, deterministic collections (`BTreeMap`, `BTreeSet`), explicit `SplitMix64` PRNG seeds, and zero production `unwrap()` or panic paths across all publishable crates.
- Reject Python `.pickle`/`.pkl` deserialization before disk access and replace pickle models with bounded TSV and JSON codecs.
- Enforce `SafeRoot` path traversal and symlink-escape protection, two-phase validate-then-extract ZIP decompression limits (`ArchiveLimits`), linear-time `BoundedRegex` complexity and input caps, XXE/entity-expansion blocking in XML parsing, HTTPS-default redirect validation without downgrade in `HttpClientTransport`, and explicit depth, step, node, and cardinality limits across layers 1 through 6.

### Scope Notes
- The default build of `nltk-resf` is offline and excludes HTTP/TLS clients (`ureq`, `rustls`) and CLI binaries; enable the `http` feature for live downloads.
- External binary and JVM wrappers (`Stanford`, `CoreNLP`, `Malt`, `Bllip`, `Prover9`, `Mace4`, `Boxer`, `Weka`, `CRF`), external ML and scientific bridges (`numpy`, `scipy`, `scikit-learn`), Python `pickle` deserialization, GUI tools, Matplotlib plotting, and live social-network API clients are excluded from this pure-Rust core release.

[Unreleased]: https://github.com/luxiant/nltk/compare/v1.0.1...HEAD
[1.0.1]: https://github.com/luxiant/nltk/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/luxiant/nltk/releases/tag/v1.0.0
