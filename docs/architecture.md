# NLTK Rust (`nltk-resf`) 아키텍처 문서

이 문서는 Rust 기반 NLTK 워크스페이스(`nltk-resf` 네임스페이스, 프로젝트의 `Internal`(한국어) 상주 아키텍처 정본 — `DQ-159`)의 설계 목표, 10개 멤버 완전 단방향 크레이트 계층 구조 및 `crates/nltk-*` 디렉토리 매핑, 0계층 `nltk-resf-infra`(선택적 `http` 피처 `ureq` 내부 어댑터·`O-3` 소비 완료)·1계층 `nltk-resf-core`·2계층 `nltk-resf-text`·3계층 `nltk-resf-corpus`·4계층 `nltk-resf-nlp`·5계층 `nltk-resf-parse`·6계층 `nltk-resf-semantics`·7계층 순수 안전 Rust CLI `nltk-resf-cli`(바이너리 `nltk-resf`) 모듈 경계, 보안 및 비피클 직렬화 모델, 공개 문서 레이아웃(루트 `README.md`·하위 8개 경량 `README.md`·단일 루트 `LICENSE`)과 전 공개 9개 크레이트 `#![warn(missing_docs)]`·양방향 Doc-test 완결, 그리고 6단계 양방향 `xtask` CI·GitHub Actions 오프라인 3축 외부 CI(`.github/workflows/ci.yml`)·실물 `nltk_data` 분리 패리티(`.github/workflows/nltk-data-parity.yml`)·순수 안전 Rust 8종 벤치마크 하네스(`benches/pipeline_bench.rs`)·외부 의존성 격리 현황을 규정합니다. 활성 아크 진행 상태와 원장 계수, 결정 동결 목록의 정본은 루트 `GEMINI.md`와 `docs/decisions/` 레지스터를 따릅니다.

---

## 1. 프로젝트 목표, 불변식(`F-1`~`F-3`), 시점 중립성 집행 세칙(`DQ-16`)

### 1.1 프로젝트 두 가지 핵심 목표

1. **사용자 경험과 API 표면 연속성**: 기존 Python NLTK 사용자가 Rust 크레이트로 전환할 때 핵심 타입 이름, 인터페이스 트레이트(`TokenizerI`, `StemmerI`, `TaggerI`, `ChunkParserI`, `ParserI`, `ClassifierI`, `FreqDist`, `ConditionalFreqDist`, `Tree`, `FeatStruct`, `CFG`, `PCFG`, `DependencyGraph`, `Text`), 모듈 계층, 최상위 편의 함수(`bigrams`, `trigrams`, `ngrams`, `everygrams`, `skipgrams`, `pad_sequence`, `pairwise` 등)를 익숙한 흐름으로 사용할 수 있도록 유지합니다.
2. **레거시 코드베이스 리팩토링과 파이프라인 정렬**: Python NLTK에 누적된 순환 의존성, 암묵적 전역 가변 상태(`nltk.data.path`, `nltk.jsontags.json_tags`, `_resource_cache`), 와일드카드 임포트 네임스페이스 가림 결함을 단방향 다계층 크레이트 DAG와 명시적 리소스 주입 계약으로 재정렬합니다.

### 1.2 프로젝트 3대 불변식 (`F-1`~`F-3`)

| 식별자 | 불변식 요약 | 집행 수단 |
|---|---|---|
| `F-1` | **외부 API 연속성과 내부 단방향 파이프라인 정렬** | 최상위 `nltk-resf` 파사드의 명시적 `pub use` 재노출(`rej:wildcard-reexport`) 및 크레이트 간 단방향 DAG 유지 |
| `F-2` | **시점 중립적 코드 작성 및 외부 의존성 격리** | `edition = "2024"`, `stable` 도구 체인 고정, 외부 크레이트 타입·에러의 공개 API 미노출, 루트 `[workspace.dependencies]` 일원화 |
| `F-3` | **결정론, 메모리 안전성, 패닉 없는 에러 전파** | 전 크레이트 루트 `#![deny(unsafe_code)]`, 프로덕션 금지 패턴 0건, `BTreeMap`·`BTreeSet`·`OrderedMap` 기반 결정론, `Result<T, NltkError>` 전파 |

### 1.3 시점 중립성 및 폐기·구식화 내성 강화 5대 집행 세칙 (`DQ-16`)

1. **표준 라이브러리 우선과 최소 의존성·최소 피처**: 표준 라이브러리와 순수 Rust 구현을 우선하며, 외부 크레이트는 반드시 루트 `[workspace.dependencies]` 한 곳에서 최소 피처로 선언하고 불필요한 패치 고정이나 상한 핀을 배제합니다.
2. **고변동 영역의 내부 비공개 어댑터 격리**: 압축(`archive.rs`), XML 파싱(`xml.rs`), 체크섬 해시(`checksum.rs`), HTTP 전송(`HttpTransport`)처럼 생태계 변동성이 높은 영역은 교체 가능한 내부 비공개 모듈이나 자체 트레이트 뒤로 완전히 격리합니다.
3. **고변동 I/O 스택의 선택적 피처 분리**: HTTP·TLS 클라이언트 스택(`ureq`)은 핵심 라이브러리 기본 빌드(`default = []`)의 필수 의존성에서 분리하고, 추상 전송 트레이트(`HttpTransport`)와 선택적 `http` Cargo 피처 경계(`DQ-150`, `DQ-151`, `O-3` 닫힘/소비 완료)로 관리합니다.
4. **전방 호환 타입 계약과 시점 비종속 주석**: 확장 가능한 공개 열거형에는 `#[non_exhaustive]`를 부여하고, 설정 구조체에는 `Default`와 빌더 메서드를 일관되게 제공하며, 코드와 주석에 특정 시점이나 임시 버전에 종속된 표현을 남기지 않습니다.
5. **워크스페이스 폐기·문서 린트 강제 (`DQ-16`, `DQ-159`, `DQ-164`)**: 루트 `Cargo.toml`의 `[workspace.lints.rust]`에 `deprecated = "deny"`를, `[workspace.lints.rustdoc]`에 `broken_intra_doc_links = "deny"`를 선언하고 모든 멤버 크레이트가 `[lints] workspace = true`를 상속받습니다. 더불어 배포 대상 공개 라이브러리 크레이트 9종 전원(`src/lib.rs` 및 `crates/nltk-{infra,core,text,corpus,nlp,parse,semantics,cli}/src/lib.rs`) 최상단에 `#![warn(missing_docs)]`를 선언하여 폐기 API, 깨진 인트라독 링크, 누락 문서를 CI에서 자동 차단합니다.

---

## 2. 원본 순환 의존성 해체 및 단방향 크레이트 DAG

### 2.1 원본 Python NLTK의 3대 순환 군집 및 Issue #4044 와일드카드 가림 전량 해체 실증 총괄표 (`F-1`, `DQ-156`)

| 원본 레거시 결함 | 발생 양상 | Rust 아키텍처 해소 전략 및 실증 결과 |
|---|---|---|
| 순환 군집 1: `data ↔ grammar ↔ sem ↔ parse` | `nltk.data.load()`가 문법·논리식 파서를 직접 임포트하고, 문법·파서 모듈이 다시 `nltk.data`를 호출하며, `sem`과 `parse`가 상호 참조함 | **전량 해체 실증 완료**: 0계층 `nltk_resf_infra::data`는 바이트·텍스트 스트림 적재와 `ResourceDecoder` 트레이트만 정의하고, 1계층 `nltk-resf-core`(문법·논리 5종 디코더), 5계층 `nltk-resf-parse`(`load_parser*` `LoadedParser::{Cfg, Pcfg, Fcfg}`·`featurechart`·`ccg` 의미 합성), 그리고 6계층 `nltk-resf-semantics`(`ValuationDecoder`·`sem` 10개 모듈군·`inference` 5개 모듈군이 5계층 파서와 0계층 `DataFinder`를 단방향 소비)로 계층을 분리하여 `tests/full_pipeline_e2e.rs`에서 0~6계층 단일 파이프라인으로 실증함 |
| 순환 군집 2: `corpus ↔ tokenize/parse/tree/stem` | 코퍼스 리더가 토큰화·구문 트리 자료구조에 결합되고, 어간·표제어 추출기(`WordNetLemmatizer`)가 코퍼스(`wordnet`)를 참조하며 학습·평가 모델이 코퍼스 뷰를 전역 참조함 | **전량 해체 실증 완료**: `nltk_resf_infra::collections::LazySequence` 조합자와 `nltk-resf-core` 기본 자료구조(`Tree`, `DependencyGraph`)를 하위 계층에 고정하고, `WordNetLemmatizer`를 `nltk-resf-corpus` 내부에 구현한 뒤 최상위 `nltk_resf::stem::WordNetLemmatizer`·`nltk_resf::WordNetLemmatizer`로 명시적 재노출하며, 코퍼스 의존 토크나이저 2종(`TextTilingTokenizer`, `NISTTokenizer`)을 4계층 `nltk-resf-nlp`에서 구현·회수하여 단방향 DAG를 실증함 |
| 순환 군집 3: `chunk → tag → classify → probability` | 전역 태그 레지스트리와 피클 모델 로더가 분류기·태거·청커 사이에 암묵적 결합을 형성함 | **전량 해체 실증 완료**: 전역 가변 상태와 `.pickle` 역직렬화를 제거하고 `JsonTagRegistry`와 `tabdata`·JSON 테이블 코덱을 명시적으로 주입하여 1계층(`probability`) → 4계층(`classify` → `tbl`/`tag` → `sentiment`/`wsd`/`translate`/`text`/`tokenize`) → 5계층(`chunk`/`parse`/`ccg`/`tgrep`) 단방향 파이프라인으로 완전히 정렬·실증함 |
| Issue #4044: `nltk/__init__.py` 와일드카드 가림 | `from nltk.<subpkg> import *` 연쇄가 최상위 모듈(`nltk.metrics` 등)을 덮어써 네임스페이스 충돌을 유발함 | **전량 해체 실증 완료**: `rej:wildcard-reexport`에 따라 `src/lib.rs`에서 모든 재노출 기호(기본 빌드 145종 / `http` 활성 시 147종)를 명시적 `pub use`로만 관리하고 `nltk_resf::translate::metrics`를 하위 모듈에 격리하여 최상위 `nltk_resf::metrics` 가림 결함을 원천 차단함(`tests/nlp_facade.rs`, `tests/full_pipeline_e2e.rs`, `cargo xtask check-ledger` 와일드카드 0건 기계 검증) |

### 2.2 전체 10개 멤버 완전 단방향 크레이트 계층 DAG 및 `nltk-resf` ↔ `crates/nltk-*` 매핑 (`DQ-152`, `DQ-156`, `DQ-158`, `DQ-159`)

```mermaid
flowchart TD
    xtask["xtask (독립 거버넌스·6단계 양방향 CI 도구, publish = false)"]
    cli["nltk-resf-cli (7계층 순수 Rust CLI · 바이너리 nltk-resf · crates/nltk-cli)"]
    facade["nltk-resf (최상위 파사드 크레이트 · 기본 145종 / http 147종 명시적 pub use 전용)"]
    sem["nltk-resf-semantics (6계층 sem 10·inference 5 모듈군 · crates/nltk-semantics)"]
    parse["nltk-resf-parse (5계층 4개 모듈군 완성 · crates/nltk-parse)"]
    nlp["nltk-resf-nlp (4계층 10개 모듈군 완성 · crates/nltk-nlp)"]
    corpus["nltk-resf-corpus (3계층 코퍼스·어휘 자원 · crates/nltk-corpus)"]
    text["nltk-resf-text (2계층 텍스트 처리 · crates/nltk-text)"]
    core["nltk-resf-core (1계층 핵심 도메인 · crates/nltk-core)"]
    infra["nltk-resf-infra (0계층 기반 인프라 · 선택적 http 피처 ureq 어댑터 · crates/nltk-infra)"]

    cli --> facade
    facade --> sem
    facade --> parse
    facade --> nlp
    facade --> corpus
    facade --> text
    facade --> core
    facade --> infra
    sem --> parse
    sem --> corpus
    sem --> text
    sem --> core
    sem --> infra
    parse --> nlp
    parse --> corpus
    parse --> text
    parse --> core
    parse --> infra
    nlp --> corpus
    nlp --> text
    nlp --> core
    corpus --> text
    corpus --> core
    corpus --> infra
    text --> core
    text --> infra
    core --> infra
```

#### 공개 크레이트명(`nltk-resf`) ↔ 디렉토리 경로(`crates/nltk-*`) 매핑 표 (`DQ-158`, `DQ-159`)

Git 파일 이력 보존을 위해 기존 `crates/nltk-*` 디렉토리 경로 8종과 비배포 도구 `xtask`(`publish = false`)를 그대로 유지하면서, 9개 배포 대상 크레이트를 `nltk-resf` 네임스페이스로 일괄 통일했습니다.

| 계층 | 패키지명 (`Cargo.toml`) | 라이브러리/바이너리명 | 디렉토리 경로 | 문서 린트 (`missing_docs`) | 배포 여부 |
|---|---|---|---|---|---|
| 0계층 | `nltk-resf-infra` | `nltk_resf_infra` | `crates/nltk-infra` | `#![warn(missing_docs)]` 활성 | 공개 |
| 1계층 | `nltk-resf-core` | `nltk_resf_core` | `crates/nltk-core` | `#![warn(missing_docs)]` 활성 | 공개 |
| 2계층 | `nltk-resf-text` | `nltk_resf_text` | `crates/nltk-text` | `#![warn(missing_docs)]` 활성 | 공개 |
| 3계층 | `nltk-resf-corpus` | `nltk_resf_corpus` | `crates/nltk-corpus` | `#![warn(missing_docs)]` 활성 | 공개 |
| 4계층 | `nltk-resf-nlp` | `nltk_resf_nlp` | `crates/nltk-nlp` | `#![warn(missing_docs)]` 활성 | 공개 |
| 5계층 | `nltk-resf-parse` | `nltk_resf_parse` | `crates/nltk-parse` | `#![warn(missing_docs)]` 활성 | 공개 |
| 6계층 | `nltk-resf-semantics` | `nltk_resf_semantics` | `crates/nltk-semantics` | `#![warn(missing_docs)]` 활성 | 공개 |
| 7계층 | `nltk-resf-cli` | lib `nltk_resf_cli` / bin `nltk-resf` (`doc = false`) | `crates/nltk-cli` | `#![warn(missing_docs)]` 활성 | 공개 |
| 파사드 | `nltk-resf` | `nltk_resf` | `.` (루트) | `#![warn(missing_docs)]` 활성 | 공개 |
| 독립 도구 | `xtask` | bin `xtask` | `xtask` | 내부 도구 | `publish = false` |

| 계층 | 크레이트 | 역할 및 현재 상태 |
|---|---|---|
| 0계층 | `crates/nltk-infra` (`nltk-resf-infra`) | 통합 에러, 지연 시퀀스, 순수 유틸리티, 경로 보안(메모리 내 읽기 전용 ZIP 검증 분리 포함), ReDoS 방어(`capture_group` 포함), 비피클 직렬화(`parse_json_str` 포함), 리소스 로더·안전 하위 파일 열거, 공용 안전 XML 파서(`xml`, 외부 DTD opt-in 포함), 오프라인·선택적 `http` 피처(`ureq` 비공개 `http.rs` 어댑터·`HttpClientTransport`·`HttpTransportConfig`·기본 `User-Agent` `nltk-resf/<version>`·공용 `Downloader::download`·`default_download_dir`·`OfflineTransport` `Domain` 오류 전환) 패키지 다운로더 (**구현·영문 Rustdoc·양방향 Doc-test [기본 11 / `http` 13] 완료**) |
| 1계층 | `crates/nltk-core` (`nltk-resf-core`) | `probability`(`FreqDist`, `ConditionalFreqDist`, 핵심 9종 추정기), `tree`(`Tree`, `ImmutableTree`, `ProbabilisticTree`, `ParentedView`, 비재귀 파서, `treetransforms`, `Tree::productions`), `dependency`(`DependencyGraph`, CoNLL, 순환 방어), `logic`(1차 술어 논리·람다 계산 AST, 알파 동치, 베타 축약 상한 방어, 단순 타입 검사, `LogicDecoder`), `featstruct`(아레나 그래프 `FeatStruct`/`FeatDict`/`FeatList`, 재진입·순환 탐지, `Bindings`, 단일화·포섭·FVM), `grammar`(`CFG`, CNF, `PCFG`, `induce_pcfg`, `FeatureGrammar`, `DependencyGrammar`, `ProbabilisticDependencyGrammar`, 문법 `ResourceDecoder` 4종) (**`core` 아크 6개 모듈·영문 Rustdoc·Doc-test 7건 완료**) |
| 2계층 | `crates/nltk-text` (`nltk-resf-text`) | `tokenize`(표준 토크나이저군 17종, `Punkt`·`punkt_tab` `PunktDecoder`·3계층 `sent_tokenize`/`word_tokenize`), `stem`(`StemmerI`, `Porter` 3종 모드, `Snowball` 16개 언어, `Lancaster`, `Regexp`, `ISRI`, `RSLP`, `Cistem`, `ARLSTem`, `ARLSTem2`), `metrics`(`distance`, `scores`, 스파스 `ConfusionMatrix`, `AnnotationTask`, `segmentation`, `spearman`, `paice`, `association` 3종 척도군 및 순수 Rust `fisher`), `collocations`(`Bigram`/`Trigram`/`Quadgram` 탐색기 3종) (**`text` 아크 4개 모듈·영문 Rustdoc·Doc-test 5건 완료**) |
| 3계층 | `crates/nltk-corpus` (`nltk-resf-corpus`) | 순수 Rust 9종 문자 인코딩(JIS X 0208 `EucJp` 포함), `CorpusLimits`·`WordNetLimits`, `CorpusRoot`·`CorpusReader`·`CategorizedCorpusReader`·`CorpusBlockIter`/`CorpusView`, 표준 핵심 10개 계열 + 보조 6종 순수 코퍼스 리더, WordNet 3.0/3.1·`omw-1.4`·`morphy`·유사도 6종·`WordNetICCorpusReader`·`WordNetLemmatizer`, 구조화 어휘·의미역 자원 6종(`SentiWordNet`, `PropBank`, `NomBank`, `VerbNet`, `FrameNet`, `SemCor`), 무전역 2계층 로더 32종·64개 함수 (**`corpus` 아크·영문 Rustdoc·Doc-test 6건 완료**) |
| 4계층 | `crates/nltk-nlp` (`nltk-resf-nlp`) | `limits`·`rng`(`NlpLimits` 21종 상수·`SplitMix64`), `classify`(`FiniteF64`·`FeatureValue`/`FeatureSet`·`ClassifierI`/`MultiClassifierI`·`NaiveBayes`·`DecisionTree`·`Maxent` [GIS/IIS·`MaxentEncoder`/`MaxentDecoder` 회수]·`ConditionalExponential`·`PositiveNaiveBayes`·`TextCat` 3계층 무전역 로더·`classify::util`), `cluster`(`ClusterI`·순수 Rust Jacobi SVD `VectorSpaceConfig`·`euclidean`/`cosine`·`Dendrogram`·`KMeans`·`GAAC`·`EM`), `lm`(`Vocabulary`·`NgramCounter`·`preprocessing`·`LanguageModel`·`smoothing` 3종·7종 언어 모델), `tbl`(`Feature`·`FeatureKind`·`Template`·`TagRule`·`RuleFormat`·`error_list`), `tag`(`TaggerI`·`util`·무전역 `TagsetMapping`/`map_tag*`·`BackoffTagger`·순차 태거 7종·`ClassifierBased*`·`Brill` 4종 프리셋/`BrillTaggerTrainer`·`HMM` 및 `MutableProbDist` 회수·Brants `TnT`·`PerceptronTagger` 비피클 JSON 로더·무전역 3계층 `pos_tag*`), `sentiment`(`VADER` 3계층 무전역 로더·`util`·`SentimentAnalyzer`), `wsd`(3계층 무전역 `lesk*`), `translate`(`AlignedSent`/`Alignment`·`phrase_based`·`IBMModel1`~`5`·`StackDecoder`·격리 `translate::metrics`·`bleu`/`nist`/`chrf`/`meteor` 및 보조 3종 `gleu`/`ribes`/`gale_church`), `text`(`Concordance*`·`ContextIndex`·`TokenSearcher`·`Text`·`TextCollection`), `tokenize` 이관 2종(`TextTilingTokenizer`, `NISTTokenizer`) (**4계층 10개 모듈군·이전 아크 이관 5건 회수·영문 Rustdoc·Doc-test 12건 완료**) |
| 5계층 | `crates/nltk-parse` (`nltk-resf-parse`) | `limits`·`rng`(`ParseLimits` 12종 상한 + `DEFAULT_MAX_CCG_CAT_LEN`/`DEFAULT_PROJECTIVE_MAX_TOKENS`·`SplitMix64`), `chunk`(`ChunkTree`·`ChunkParserI`, `ChunkString`·8종 구조화+`Custom` 선형 세그먼트 `BoundedRegex` `RegexpChunkRule`·`RegexpParser`, `ChunkScore`·`chunk::util`, `NEChunkParserTagger`·`NEChunkParser`/`MaxentNeChunker`·무전역 3계층 `ne_chunk*`), `parse`(`ParserI`·`ProbabilisticParserI`, `RecursiveDescent`·`ShiftReduce`·순수 상태 기계 `Stepping*` 3종, `Chart`·4전략·`LeftCornerTable`, `Earley`·`Incremental*`, `Viterbi`·`pchart` 5종, `parse::util` `LoadedParser::{Cfg, Pcfg, Fcfg}`·`extract_test_sentences`·CoNLL, `featurechart` 6+4 파서·`InstantiateVarsChart`, 투영·비투영·`TransitionParser` 의존 파서군), `ccg`(9종 결합 규칙·5종 프리셋·선형 ReDoS 안전 `CCGLexicon`·`CCGChartParser`·`barendregt_normalize` 의미 합성·무부작용 포맷터), `tgrep`(`ParentedView`·`BoundedRegex` 31종+ 연산자·매크로·노드 라벨) (**5계층 4개 모듈군·영문 Rustdoc·Doc-test 6건 완료**) |
| 6계층 | `crates/nltk-semantics` (`nltk-resf-semantics`) | `limits`(`SemanticsLimits` 8종 기본 상수 + 보안 패치 패리티 상수 3종), `sem` 10개 모듈군(`evaluate` [`EvalValue` 3변형·`Valuation`·`Assignment`·`Model`·`ValuationDecoder`], `cooper_storage` [`CooperStore`·`parse_with_bindops*`], `util` [`parse_sents*`·`interpret_sents*`·`evaluate_sents*`·3계층 `read_sents_*`], `drt` [`DrtExpression`·`DRS`·`DrtParser`·`resolve_anaphora*`], `linearlogic`, `glue` [`Glue`·`DrtGlue`], `relextract` [`RelDoc`·`RelCorpus`·`extract_rels`], `skolemize`, `hole` [`HoleSemantics`], `lfg` [`FStructure`]), `inference` 5개 모듈군(`api` [`Prover`·`ModelBuilder`], `tableau` [비재귀 힙 스택 `TableauProver`], `resolution` [`ResolutionProver`·Issue #2699 가드], `discourse` [`DiscourseTester`·`CfgReadingCommand`·`DrtGlueReadingCommand`·`load_fol`], `nonmonotonic` [`ClosedDomainProver`·`UniqueNamesProver`·`ClosedWorldProver`]) (**6계층 의미론·추론·영문 Rustdoc·Doc-test 4건 완료**; 순수 `logic` 계층은 1계층 `nltk-resf-core` 유지) |
| 7계층 | `crates/nltk-cli` (`nltk-resf-cli`, 바이너리 `nltk-resf`) | 순수 안전 Rust `std::env::args` 인자 파서(신규 외부 크레이트 0건, `lib.rs`·`main.rs` 양쪽 `#![deny(unsafe_code)]`, `lib.rs` `#![warn(missing_docs)]`, `[[bin]] doc = false`), `CliExitCode`(`0`/`1`/`2`), `nltk-resf download` (`-d`/`-u`/`-q`/`-f`/`-e`/`--halt-on-error`/`--list`/`--status`/`--allow-http`), `nltk-resf tokenize` (`-l`/`-t` 5종/`-p`/`--no-preserve-line`/`-d`/`--data-dir`/파일·stdin UTF-8), `--help`/`--version`, 무전역 주입형 `run_cli` 오프라인 결정론 테스트 (**워크스페이스 10번째 멤버 · 영문 Rustdoc·Doc-test 3건·경량 `README.md` 완료**) |
| 파사드 | `.` (`nltk-resf`) | 최상위 공개 API 표면 통합 및 명시적 `pub use` 재노출, `[features] default = [], http = ["nltk-resf-infra/http"]` (**Arc 1~7 전 모듈 32개 통합 완료, `#![warn(missing_docs)]`·5단 크레이트 루트·32개 모듈·직접 정의 `download`/`download_to` 4단 계약·양방향 Doc-test [기본 8 / `http` 10]·루트 `README.md`·단일 루트 `LICENSE` 완료, 기본 빌드 루트 145종 / `http` 활성 시 147종, 이름 충돌 0건·와일드카드 0건·Issue #4044 차단 실증 완료**) |
| 독립 도구 | `xtask` (`xtask`, `publish = false`) | 원장 6종 무결성 감사(`check-ledger`, 공개 문서 주석·공개 마크다운 9개 내부 표지 격리 검사 및 `crates/*/src/main.rs` `#![deny(unsafe_code)]` 검사 포함) 및 기본 무의존성(`-p nltk-resf-infra -p nltk-resf`) + 전체 워크스페이스(`--workspace`) 양방향 6단계 CI 파이프라인(`ci`, 양방향 `test --doc` 및 기본 무의존성 `cargo tree` `ureq`/`rustls` 0건 격리 검사 포함) 실행 (**6단계 CI 및 공개 마크다운 자동 검증 완료**) |

---

## 3. `infra` 아크 모듈 구조와 의존성 역전 경계

`crates/nltk-infra`는 외부 공개 모듈 10개와 내부 비공개 어댑터 3개(`archive.rs`, `checksum.rs`, 선택적 `http` 피처 전용 `http.rs`)로 구성되며, 모든 모듈은 `#![deny(unsafe_code)]` 아래에서 `Send + Sync` 불변식과 결정론을 만족합니다.

### 3.1 공개 모듈 10개

| 모듈 | 주요 공개 기호 | 책임 |
|---|---|---|
| `error` | `NltkError`, `Result<T>`, `SecurityErrorKind` | 표준 라이브러리 수동 구현 통합 에러 타입 및 `#[non_exhaustive]` 보안 위반 분류 |
| `collections` | `LazySequence`, `LazySubsequence`, `LazyConcatenation`, `LazyMap`, `LazyZip`, `LazyEnumerate`, `OrderedMap` | 반복 재순회 지연 시퀀스 조합자 및 삽입 순서 보존 결정론적 맵 |
| `util` | `PadOptions`, `pad_sequence`, `ngrams`, `bigrams`, `trigrams`, `everygrams`, `skipgrams`, `pairwise`, `choose`, `breadth_first`, `transitive_closure`, `invert_dict`, `invert_graph`, `flatten`, `unique_list` | 순수 시퀀스·N-gram 생성군(CWE-770 상한 포함) 및 `BTreeMap`/`BTreeSet` 기반 결정론적 그래프·조합 유틸리티 |
| `pathsec` | `SafeRoot`, `SafePath`, `validate_archive_member_path` | 정규화된 데이터 루트 기반 경로 샌드박스 및 아카이브 멤버 경로 검증(내부 `pub(crate) validate_archive_member_path_readonly`로 메모리 내 읽기 전용 ZIP 조회와 디스크 추출 검증을 분리함) |
| `redos` | `RedosLimits`, `BoundedRegex` (`capture_group` 포함) | 선형 시간 정규식 엔진과 패턴·컴파일·DFA·입력 길이 상한 래퍼 |
| `jsontags` | `JsonValue`, `JsonTagCodec`, `JsonTagRegistry`, `parse_json_str`, `DEFAULT_MAX_JSON_DEPTH`, `TAG_PREFIX` | `serde_json`을 내부로 격리한 결정론적 중간 값 타입, 평면 JSON 파싱 및 화이트리스트 `"!"` 태그 직렬화 |
| `tabdata` | `encode_row`, `decode_row`, `encode_table`, `decode_table`, `encode_lines`/`decode_lines`, `encode_string_set`/`decode_string_set`, `encode_string_map`/`decode_string_map`, `encode_int_map`/`decode_int_map` | 외부 크레이트 0건의 순수 표준 라이브러리 TSV 코덱 |
| `data` | `DataFinder`, `PathPointer`, `FileSystemPathPointer`, `ZipFilePathPointer`, `ResourceFormat`, `ResourceDecoder`, `ArchiveLimits`, `MAX_ZIP_FALLBACK_DEPTH`, `list_dir_files`, `list_zip_files` | 불변·스레드 안전 리소스 탐색기, `.zip` 자동 폴백, 안전 디렉토리·아카이브 하위 파일 열거, 비피클 차단 및 도메인 디코더 주입 경계 |
| `downloader` | `Package`, `Collection`, `DownloadIndex`, `InstallStatus`, `parse_index_xml`, `HttpTransport`, `MemoryTransport`, `OfflineTransport`, `DownloadConfig`, `Downloader<T>`(`download` 포함), `default_download_dir`, 및 `#[cfg(feature = "http")]` `HttpClientTransport`·`HttpTransportConfig`·`DEFAULT_*` | 안전한 `index.xml` 해석, 이중 체크섬 검증, 오프라인 E2E 테스트 가능한 패키지 다운로더 엔진 및 선택적 `http` 피처 동기 전송 어댑터 |
| `xml` | `XmlParseConfig`(`allow_external_doctype` opt-in, 기본 `false`), `XmlNode`, `XmlElement`, `parse_xml`, `parse_xml_with_config`, `DEFAULT_MAX_XML_BYTES`, `DEFAULT_MAX_XML_DEPTH` | `corpus-1`(`DQ-72`)에서 공개 모듈로 승격(최상위 `nltk-resf` 파사드 미노출)한 순수 안전 Rust XML 파서. 혼합 콘텐츠·CDATA·처리 명령·슬래시 경로/`*` 질의를 지원하고, 기본값에서는 모든 `<!DOCTYPE`를 포함해 `<!ENTITY`·`<!ELEMENT`·`<!ATTLIST`·비표준 엔티티·크기·깊이 초과를 `SecurityErrorKind::UnsafeXml`로 차단하며, `allow_external_doctype = true` opt-in 시에도 내부 서브셋 `[...]`·엔티티·DTD 선언은 무조건 차단한 채 외부 I/O 없는 순수 프로로그 외부 DTD 이름 선언만 건너뜀(`PropBank`·`VerbNet`·`NomBank` 전용) |

### 3.2 내부 비공개 어댑터 3개 (`DQ-16`, `DQ-21`, `DQ-23`, `DQ-150`, `DQ-151`)

| 비공개 모듈 | 격리 대상 | 역할 |
|---|---|---|
| `archive.rs` | `zip` 크레이트 (`deflate-flate2-zlib-rs`) | ZIP 엔트리 목록·접두사 하위 파일 열거, 스트리밍 상한 읽기(메모리 내 읽기 전용 경로는 `validate_archive_member_path_readonly` 적용), 2단계 validate-then-extract(`validate_archive_member_path` 엄격 적용) 및 `ArchiveLimits` 압축 폭탄 방어를 담당하며 외부 `zip` 타입을 모듈 바깥으로 노출하지 않음 |
| `checksum.rs` | 순수 안전 Rust 해시 (외부 크레이트 0건) | NIST FIPS 180-4 SHA-256과 RFC 1321 MD5 다이제스트 계산 및 상수 시간 16진수 비교를 제공함 |
| `http.rs` (`#[cfg(feature = "http")]`) | `ureq` 크레이트 (`version = "3"`, `default-features = false`, `features = ["rustls"]`) | 선택적 `http` 피처 활성 시에만 컴파일되는 동기 HTTP·TLS 어댑터. 수동 리다이렉트 루프(기본 5회 상한)로 HTTPS→HTTP 다운그레이드 및 비네트워크 스킴 우회를 차단하고 `max_bytes + 1` 스트리밍 판독 상한과 외부 에러 비노출 변환을 강제함 |

### 3.3 의존성 역전 경계 (`ResourceDecoder`, `HttpTransport`)

```mermaid
flowchart LR
    upper["상위 도메인 크레이트 (nltk-resf-core, nltk-resf-text, nltk-resf-cli 등)"]
    decoder["ResourceDecoder 트레이트 (nltk_resf_infra::data)"]
    transport["HttpTransport 트레이트 (nltk_resf_infra::downloader)"]
    finder["DataFinder"]
    dl["Downloader<T>"]

    upper -- "구현 및 주입" --> decoder
    upper -- "구현 및 주입 (`O-3` 소비 완료)" --> transport
    finder -- "디코딩 위임" --> decoder
    dl -- "바이트 조회 위임" --> transport
```

- **`ResourceDecoder` 경계 (`DQ-19`)**: `nltk-resf-infra`는 문법(`cfg`, `pcfg`, `fcfg`)이나 논리식(`fol`, `val`) 파서를 알지 못합니다. 상위 크레이트가 `ResourceDecoder`를 구현하여 `DataFinder::load_with`에 전달함으로써 원본 `data ↔ grammar ↔ sem` 순환을 완전히 끊습니다.
- **`HttpTransport` 경계 (`DQ-24`, `DQ-150`, `DQ-151`, `O-3` 닫힘/소비)**: `Downloader<T: HttpTransport>`는 구체적인 HTTP·TLS 클라이언트에 의존하지 않습니다. 기본 빌드(`default = []`)에서는 `ureq` 의존성 없이 `MemoryTransport`로 결정론적 오프라인 E2E 검증을 수행하고, 의도적 오프라인 차단기 `OfflineTransport`는 `NltkError::Domain { module: "downloader", .. }`를 반환하여 프로덕션 `Unimplemented` 인용을 **0건**으로 해소했습니다. 선택적 `http` 피처를 활성화하면 비공개 어댑터 `crates/nltk-infra/src/http.rs`가 `ureq`(`rustls` + `webpki-roots`) 기반의 `HttpClientTransport`와 `HttpTransportConfig`를 제공합니다.

### 3.4 1계층 `nltk-resf-core` 6개 모듈 경계, 내부 단방향 DAG 및 파사드 경로 연속성 (`DQ-27`~`DQ-49`)

`crates/nltk-core`는 루트 워크스페이스의 4번째 멤버로 편성되어 `nltk-resf -> nltk-resf-core -> nltk-resf-infra` 단방향 DAG를 유지하며, `core-1`과 `core-2` 전 구간에서 신규 외부 크레이트 0건(`DQ-28`, `DQ-41`)으로 순수 Rust 표준 라이브러리와 `nltk-resf-infra`에만 의존합니다. 내부 6개 모듈(`probability`, `tree`, `dependency`, `logic`, `featstruct`, `grammar`) 또한 아래 단방향 DAG와 `ResourceDecoder` 5종 어댑터 경계를 준수합니다.

```mermaid
flowchart LR
    infra["nltk_resf_infra::data::ResourceDecoder"]
    logic["nltk_resf_core::logic (LogicDecoder)"]
    featstruct["nltk_resf_core::featstruct"]
    prob["nltk_resf_core::probability"]
    tree["nltk_resf_core::tree (Tree::productions)"]
    dep["nltk_resf_core::dependency"]
    grammar["nltk_resf_core::grammar (Cfg/Pcfg/Feature/Dep Decoders)"]

    logic --> featstruct
    featstruct --> grammar
    prob --> grammar
    tree --> grammar
    logic -- "구현" --> infra
    grammar -- "구현" --> infra
    dep --> infra
```

| 모듈 | 주요 공개 기호 | 책임 및 안전 경계 |
|---|---|---|
| `probability` | `FreqDist`, `ConditionalFreqDist`, `ProbDistI`, `ConditionalProbDistI`, `ConditionalProbDist`, `DictionaryConditionalProbDist`, 핵심 9종 추정기(`DictionaryProbDist`, `UniformProbDist`, `MLEProbDist`, `LidstoneProbDist`, `LaplaceProbDist`, `ELEProbDist`, `WittenBellProbDist`, `SimpleGoodTuringProbDist`, `KneserNeyProbDist`), `add_logs`, `sum_logs`, `entropy`, `log_likelihood`, `NINF` | `BTreeMap`/`BTreeSet` 기반 완전 결정론, 밑 2($\log_2$) 로그 연산, 비유한·범위 이탈 및 오버플로 `NltkError::InvalidArgument` 거부, 결정론적 분위 샘플링 `sample_at(&self, u: f64) -> Result<Option<&T>>` |
| `tree` | `TreeNode`, `Tree`, `ImmutableTree`, `ProbabilisticTree`, `TreePosition`, `TreePositionOrder`, `ParentedView`, `TreeParseConfig`, `PformatOptions`, `PrettyPrintOptions`, `CnfFactor`, `CnfOptions`, `UnCnfOptions`, `CollapseUnaryOptions`, `chomsky_normal_form`, `un_chomsky_normal_form`, `collapse_unary`, `Tree::productions` | 순환 포인터 없는 순수 값 소유 `Send + Sync` 트리 모델, 명시적 스택 비재귀 괄호 파서(깊이 상한 256, 노드 상한 1,000,000, 이스케이프 보존), 변환 전 폭→깊이 가드, 선형 스윕 `un_chomsky_normal_form`, 전위 순회 `productions()` 생성 규칙 추출 |
| `dependency` | `DependencyGraph`, `DependencyNode`, `DependencyTriple`, `ConllParseConfig`, `ConllStyle`, `DEFAULT_MAX_DEPGRAPH_NODES`, `DEFAULT_MAX_DEPGRAPH_DEPTH` | 원본 `nltk/parse/dependencygraph.py`의 순수 자료구조를 1계층으로 하향 배치해 `corpus ↔ parse` 순환을 해체함. CoNLL 3·4·7·10컬럼 입출력, $O(V + E)$ 반복 3색 DFS `contains_cycle`, 방문 집합·깊이 상한 기반 `to_tree`·`triples`, CWE-93 `to_conll` 및 CWE-116 `to_dot -> Result<String>` 방어 |
| `logic` | `Variable`, `Type`, `Expression`, `LogicParseConfig`, `ReduceConfig`, `unique_variable`, `read_logic`, `LogicDecoder`, `DEFAULT_MAX_LOGIC_DEPTH`, `DEFAULT_MAX_LOGIC_NODES`, `DEFAULT_MAX_BETA_STEPS`, `DEFAULT_MAX_EXPR_NODES` | 원본 `nltk/sem/logic.py`의 순수 1차 술어 논리·람다 계산 계층을 1계층으로 하향 배치함. 알파 동치 정규화(`Eq`/`Ord`/`Hash` 일관), 전역 카운터 없는 결정론적 `unique_variable`·포획 회피 `replace`, 비종료 람다식 차단 상한 `simplify`, `'e'`/`'t'`/`'v'`/`'?'`/`<a,b>` 단순 `typecheck`, UTF-8 엄격 검증 `LogicDecoder` |
| `featstruct` | `NodeId`, `FeatKey`, `FeatValue`, `FeatNode`, `FeatStruct`, `FeatDict`, `FeatList`, `Bindings`, `FeatStructParseConfig`, `UnifyConfig`, `unify`, `unify_with_config`, `subsumes`, `substitute_bindings`, `rename_variables`, `find_variables`, `remove_variables` | `#![deny(unsafe_code)]` 아래 `Send + Sync` 아레나 그래프 소유 모델로 재진입·순환 피처 구조를 표현함. `*type*`/`*slash*`(기본 `Bool(false)`) 특수 키, `logic::Expression`(`SEM`) 바인딩 치환·베타 축약 결합, 깊이·노드·스텝 상한 및 `allow_cycles` 토글, 한 줄 `Display`와 다중 행 FVM `pformat` 제공 |
| `grammar` | `Nonterminal`, `nonterminals`, `Symbol`, `Production`, `ProbabilisticProduction`, `FeatureSymbol`, `FeatureProduction`, `DependencyProduction`, `GrammarParseConfig`, `CFG`, `PCFG`, `induce_pcfg`, `FeatureGrammar`, `DependencyGrammar`, `ProbabilisticDependencyGrammar`, `CfgDecoder`, `PcfgDecoder`, `FeatureGrammarDecoder`, `DependencyGrammarDecoder` | 일반 문법(`Nonterminal`/`Symbol`)과 피처 문법(`FeatStruct`/`FeatureSymbol`) 타입을 분리함. `BTreeMap` 결정론적 인덱스, 순환 안전 `CFG::chomsky_normal_form`(CWE-835), `PCFG::EPSILON` 확률 합 검증 및 `FreqDist` 기반 `induce_pcfg`, `DependencyGrammar` 토큰 길이 512B 제한(CWE-407), UTF-8 엄격 검증 문법 `ResourceDecoder` 4종 |

- **`ResourceDecoder` 5종 어댑터를 통한 `data ↔ grammar ↔ sem` 순환 해체 실증 (`DQ-19`, `DQ-47`)**: `nltk_resf_core::grammar`의 `CfgDecoder`, `PcfgDecoder`, `FeatureGrammarDecoder`, `DependencyGrammarDecoder` 4종과 `nltk_resf_core::logic`의 `LogicDecoder` 1종이 모두 0계층 `nltk_resf_infra::data::ResourceDecoder`를 구현합니다. 호출자는 `DataFinder::load_with`에 도메인 디코더를 주입하여 `.cfg`, `.pcfg`, `.fcfg`, 의존 문법, `.fol` 리소스를 적재하며, `.pickle` 차단은 0계층 `DataFinder`에서 선제 집행되고 UTF-8 검증 실패는 `NltkError::Serialization`으로 엄격히 거부됩니다.
- **최상위 `nltk-resf` 파사드의 2개 선행 경로 매핑 및 명시적 `pub use` 통합 (`F-1`, `DQ-39`, `DQ-48`, `rej:wildcard-reexport`)**:
  - 내부 구현은 모두 1계층 `nltk-resf-core`에 단방향으로 배치하되, 최상위 파사드 `src/lib.rs`는 두 개의 선행 경로 매핑 **`nltk_resf::parse::DependencyGraph`**(`pub mod parse` 및 `pub mod dependencygraph`)과 **`nltk_resf::sem::logic`**(`pub mod sem` 및 내부 `pub mod logic`)을 개설하여 Python NLTK의 공개 경로 연속성을 유지합니다.
  - 더불어 `pub mod probability`, `pub mod tree`, `pub mod featstruct`, `pub mod grammar`를 명시적 `pub use`로 통합하고, 루트(`nltk_resf::*`)에는 핵심 편의 기호 17종(`FreqDist`, `ConditionalFreqDist`, `Tree`, `ImmutableTree`, `ProbabilisticTree`, `DependencyGraph`, `FeatStruct`, `FeatDict`, `FeatList`, `Nonterminal`, `Production`, `ProbabilisticProduction`, `CFG`, `PCFG`, `FeatureGrammar`, `DependencyGrammar`, `induce_pcfg`)을 와일드카드 없이 재노출합니다.

### 3.5 2계층 `nltk-resf-text` 4개 모듈 경계 및 최상위 파사드 통합 (`DQ-50`~`DQ-69`)

`crates/nltk-text`는 루트 워크스페이스의 5번째 멤버(`nltk-resf`, `nltk-resf-text`, `nltk-resf-core`, `nltk-resf-infra`, `xtask`)로 편성되어 `nltk-resf -> nltk-resf-text -> nltk-resf-core -> nltk-resf-infra` 단방향 의존성을 고정합니다. `text-1`과 `text-2` 전 구간에서 신규 외부 크레이트를 0건 도입(`DQ-51`, `DQ-60`)하며, `#![deny(unsafe_code)]`와 `[lints] workspace = true` 아래에서 모든 공개 토크나이저·어간 추출기·평가 지표·연어 탐색기가 `Send + Sync` 및 결정론을 만족합니다.

| 모듈 | 주요 공개 기호 | 책임 및 안전 경계 |
|---|---|---|
| `tokenize` (`regexp`, `simple`, `sexpr`, `treebank`, `toktok`, `casual`, `mwe`, `sonority`, `legality`, `punkt`) | `TokenizeLimits`(1 MiB / 깊이 256), `TokenizerI`, UTF-8 바이트·문자 스팬 변환(`byte_spans_to_char_spans`, `align_tokens`), 표준 토크나이저군 17종(`Regexp`, `Whitespace`, `Blankline`, `WordPunct`, `Space`, `Tab`, `Char`, `Line`, `SExpr`, `TreebankWord`·`Detokenizer`, `NLTKWord`, `Toktok`, `Tweet`, `MWE`, `Syllable`, `LegalitySyllable`), `PunktParameters`·`PunktTrainer`·`PunktSentenceTokenizer`·`punkt_tab` `PunktDecoder`·3계층 `sent_tokenize*`/`word_tokenize*`·`punkt_model_available*` | `BoundedRegex` + 순수 Rust 선형 문맥 스캐너(lookaround 제거, CWE-407 방어), `tabdata` 기반 비피클 `punkt_tab` 4파일 디코더(0바이트 수용, 언어명 64B 사전 보안 검증), 전역 가변 캐시 없는 3계층 문장·단어 토큰화 진입점 |
| `stem` (`porter`, `snowball`, `lancaster`, `regexp`, `isri`, `rslp`, `cistem`, `arlstem`, `arlstem2`) | `StemmerI`, `DEFAULT_MAX_STEM_TOKEN_LEN`(4096), `PorterStemmer`·`PorterMode`(3종)·`stem_with_case`, `SnowballStemmer`·`SnowballLanguage`(16개 언어 및 `with_stopwords`), `LancasterStemmer`(`DEFAULT_LANCASTER_MAX_WORD_LEN = 1000`, `DEFAULT_LANCASTER_MAX_ITERATIONS = 256`), `RegexpStemmer`, `ISRIStemmer`, `RSLPStemmer`(`from_rules`, `load(&DataFinder)`), `Cistem`(`stem`, `segment`), `ARLSTem`, `ARLSTem2` | 모든 순수 어간 추출기를 `Send + Sync` 불변 참조 계약으로 통합, `Porter` O(n) 자음 판정(CWE-674/407), `Lancaster` 커스텀 규칙 순환 방어, `Cistem` 선형 말미 스캐너(CVE-2026-12868), `RegexpStemmer` `BoundedRegex`·`RedosLimits` 집행, `RSLP` 규칙 하드코딩 없이 `DataFinder` UTF-8 엄격 적재 |
| `metrics` (`distance`, `scores`, `confusionmatrix`, `agreement`, `segmentation`, `spearman`, `paice`, `association`) | `EditDistanceConfig`·`DEFAULT_MAX_EDIT_DISTANCE_LEN`(2000)·`edit_distance*`·`edit_distance_align*`·`binary`/`jaccard`/`masi`/`interval`/`presence`/`fractional_presence`·`CustomDistance`·`jaro*`, `accuracy`·`precision`·`recall`·`f_measure`·`log_likelihood`·`approxrand`(SplitMix64, `MAX_APPROXRAND_SHUFFLES = 1_000_000`), 스파스 `ConfusionMatrix`·`PrettyFormatOptions`·`EvaluateOptions`, `AnnotationTask`(`MAX_AGREEMENT_LABELS = 10_000`, `missing_values`, `weighted_kappa*`, `Do_Kw*`), `windowdiff*`·`pk*`·`ghd*`(`MAX_GHD_INPUT_LEN = 10_000`), `spearman_correlation`·`ranks_from_*`, `Paice`·`get_words_from_dictionary`, `SMALL`(1e-20)·`Bigram`/`Trigram`/`Quadgram` 분할표 및 척도군(순수 Rust Lanczos `ln_gamma` 좌측 단측 `fisher` 포함) | CVE-2026-12926 편집 거리 2000자 상한, `CustomDistance::load`의 `DataFinder` `SafeRoot` 격리(CWE-22), CVE-2026-12839 스파스 O(n) 혼동 행렬 및 캐시 합계, `AnnotationTask` CWE-407 레이블 상한, `pk` 무경계 CWE-369 방어, `Paice` O(n) 역색인, 전 결합도 척도의 모순 주변 빈도·음수 셀·0 분모·비유한 입력 거부 |
| `collocations` | `BigramCollocationFinder`, `TrigramCollocationFinder`(`bigram_finder()` 포함), `QuadgramCollocationFinder`, `MAX_COLLOCATION_WINDOW_SIZE`(1024) | `nltk_resf_core::probability::FreqDist`와 `metrics::association` 결합, `from_words*`/`from_documents*` 창 하한(`2`/`3`/`4`)·상한(`1024`) 검증, 필터링 후에도 최초 총 단어 수 `N` 유지, 결정론적 `(score desc, ngram asc)` 정렬 및 비유한 점수 거부 |

- **3계층 무전역 상태 `sent_tokenize`/`word_tokenize` (`DQ-57`)**: (1) 사전 로드된 `PunktSentenceTokenizer`를 재사용하는 `sent_tokenize_with`/`word_tokenize_with`, (2) 명시적 `DataFinder`를 주입하는 `sent_tokenize_with_finder`/`word_tokenize_with_finder`, (3) `DataFinder::from_env()` 기반 Python NLTK 연속성 편의 진입점 `sent_tokenize`/`word_tokenize`를 병행 제공합니다. `word_tokenize`의 `preserve_line == true` 분기는 `punkt_tab` 적재 없이 `NLTKWordTokenizer`만 즉시 실행합니다.
- **`WordNetLemmatizer` 분리 및 최상위 파사드 재노출 완료 (`DQ-62`, `DQ-87`, `DQ-90`)**: `WordNetLemmatizer`는 `nltk.corpus.wordnet` 어휘 사전에 의존하므로 단방향 크레이트 DAG(`nltk-resf-corpus -> nltk-resf-text`)를 지키기 위해 2계층 `nltk-resf-text::stem`에서 제외하고 `corpus-2`에서 3계층 `crates/nltk-corpus/src/lemmatizer.rs`에 무전역 3계층 API(`new`, `load`, `from_env`)로 구현했습니다. 최상위 `nltk-resf` 파사드의 `nltk_resf::stem::WordNetLemmatizer`와 루트 `nltk_resf::WordNetLemmatizer`에 명시적 `pub use`로 재노출하여 순환 군집 2(`corpus ↔ stem`)를 완전히 해체하고 Python NLTK 표면 연속성을 회복했습니다.
- **`O-2` 이연 경계 및 `scipy`/`numpy` 미의존 순수 Rust 수치 구현 (`DQ-60`, `DQ-65`, `DQ-66`)**: `text-2`는 외부 과학 계산 스택(`scipy`, `numpy`)에 의존하지 않고 `BigramAssocMeasures::fisher`(Lanczos `ln_gamma` 기반 좌측 단측 누적 초기하 확률), `segmentation::ghd`(2차원 `Vec<f64>` 동적 계획법), `scores::approxrand`(결정론적 SplitMix64 시드 셔플)를 순수 Rust 표준 라이브러리로 구현했습니다. `numpy` 배열 연산에 직접 결합되고 타 모듈 참조가 없는 `metrics::aline`은 `text-2` 범위에서 제외하고 `O-2` 이연 경계에 정렬했습니다. 코퍼스 의존 토크나이저 2종(`TextTilingTokenizer`, `NISTTokenizer`)과 `Text` 래퍼는 4계층 `crates/nltk-nlp`로 이관해 `nlp-3`에서 구현 및 최상위 `nltk-resf` 파사드 재노출을 완료했으며, 외부 바이너리·JVM 래퍼는 `O-1` 조건부 이연으로 유지합니다.
- **최상위 `nltk-resf` 파사드 2차 통합 재노출 및 Issue #4044 해소 (`DQ-58`, `DQ-68`, `rej:wildcard-reexport`)**: `src/lib.rs`에 `pub mod tokenize`, `pub mod stem`, `pub mod metrics`(하위 8개 모듈 `distance`, `scores`, `confusionmatrix`, `agreement`, `segmentation`, `association`, `spearman`, `paice` 및 평탄 편의 기호 명시적 `pub use`), `pub mod collocations`를 와일드카드 없이 개설했습니다. 루트(`nltk_resf::*`)에는 `text-1` 편의 기호 10종과 `text-2` 편의 기호 22종(`StemmerI`, `PorterStemmer`, `SnowballStemmer`, `LancasterStemmer`, `RegexpStemmer`, `ConfusionMatrix`, `AnnotationTask`, `BigramAssocMeasures`, `TrigramAssocMeasures`, `QuadgramAssocMeasures`, `BigramCollocationFinder`, `TrigramCollocationFinder`, `QuadgramCollocationFinder`, `edit_distance`, `jaccard_distance`, `masi_distance`, `accuracy`, `precision`, `recall`, `f_measure`, `windowdiff`, `pk`)을 명시적으로 추가하여 원본 `nltk/__init__.py`의 `metrics` 모듈 가림 결함(Issue #4044)과 `nltk_resf::metrics::scores::log_likelihood`·`nltk_resf::probability::log_likelihood` 간 이름 충돌을 원천 차단했습니다.

### 3.6 3계층 `nltk-resf-corpus` 완성 구조 (`corpus` 아크 공식 종결, `DQ-70`~`DQ-91`)

`crates/nltk-corpus`는 루트 워크스페이스의 6번째 멤버(`nltk-resf`, `nltk-resf-corpus`, `nltk-resf-text`, `nltk-resf-core`, `nltk-resf-infra`, `xtask`)로 편성되어 `nltk-resf -> nltk-resf-corpus -> nltk-resf-text -> nltk-resf-core -> nltk-resf-infra` 단방향 DAG를 고정합니다. `corpus-1`과 `corpus-2` 전 구간에서 신규 외부 크레이트를 0건 도입(`DQ-71`, `DQ-83`)하며, `#![deny(unsafe_code)]`와 `[lints] workspace = true` 아래 모든 코퍼스 리더·어휘 엔진·표제어 추출기·뷰가 `Send + Sync` 및 결정론을 만족합니다.

| 모듈 | 주요 공개 기호 | 책임 및 안전 경계 |
|---|---|---|
| `encoding` (`jis0208`) | `CorpusEncoding`(9종: `Utf8`, `Ascii`, `Latin1`, `Windows1252`, `Iso8859_2`, `Iso8859_15`, `Utf16Le`, `Utf16Be`, `EucJp`), `EncodingSpec` | 외부 크레이트 0건의 순수 안전 Rust 문자 디코더. `Iso8859_2`/`Iso8859_15`/`Windows1252` 128항목 정적 테이블과 JIS X 0208 94×94 정적 `u16` 테이블 + `SS2(0x8E)` 수식으로 `knbc.zip` 4,186개 EUC-JP 파일까지 100% 표준 호환 디코딩 |
| `limits` | `CorpusLimits`, `WordNetLimits`, `DEFAULT_CORPUS_MAX_FILE_BYTES`(64 MiB), `DEFAULT_CORPUS_MAX_FILES`(20,000), `DEFAULT_CORPUS_MAX_LINE_BYTES`(1 MiB), `DEFAULT_CORPUS_MAX_XML_BYTES`(8 MiB), `DEFAULT_CORPUS_MAX_XML_DEPTH`(32), `DEFAULT_MAX_WORDNET_CLOSURE_DEPTH`(256), `DEFAULT_MAX_WORDNET_PATHS`(10,000), `DEFAULT_MAX_MORPHY_WORD_LEN`(256) | 파일·라인·XML(기본 차단 및 외부 DTD opt-in 헬퍼)·아카이브(`max_entries = 20_000`으로 `reuters.zip` 10,794 엔트리 수용)·ReDoS·트리·의존 그래프·WordNet 탐색 상한 통합 관리 |
| `reader::api` · `reader::util` | `CorpusRoot`, `FileIdSpec`, `CorpusBase`, `CorpusReader`, `CategorySource`, `CategoryMap`, `CorpusFilter`, `CategorizedCorpusReader`, 블록 판독 7종, `CorpusBlockIter`, `CorpusView` | `SafeRoot`·`.zip` 투명 통합 및 말미 `'/'` 자동 폴백, `BTreeMap`/`BTreeSet` 기반 불변 양방향 카테고리 컴포지션, 선형 `FileIdSpec::Filtered`(부정 전방 탐색 대체), `LazySequence` 조합 가능 `CorpusView` |
| `reader` 표준 핵심 10개 계열 (`corpus-1`) | `Plaintext*`, `WordList`, `CMUDict`, `Tagged*`(`str2tuple`, `tuple2str`, 주입형 `*_mapped`), `Chunked`(`tagstr2tree`, 선형 `TreebankTagged`), `Conll`·`ConllChunk`(`ConllColumn`), `BracketParse*`(`DetectBlocks`), `Dependency`, `KNBC`(`parsed_sents` + `dependency_graphs`), `XML` | `Plaintext` 오프라인 무전역 `sents_with`/`sents_with_finder` 및 미설치 시 `Lookup`, `CMUDict` 빈 줄 방어, `Conll` `-DOCSTART-`·IOB·parse·SRL 보안 검증, `BracketParse` 엄격 `Domain` 오류 전파, `XML` `nltk_resf_infra::xml` `UnsafeXml` XXE 차단 |
| `reader` 보조 순수 6종 (`corpus-1`) | `StopwordsCorpusReader`(`english-extended` + `curly_variants`), `SwadeshCorpusReader`, `OpinionLexiconCorpusReader`, `CategorizedSentencesCorpusReader`, `StringCategoryCorpusReader`, `TwitterCorpusReader`(로컬 JSONL 전용) | 외부 의존성 0건·오프라인 안전 보조 리더군(`rej:twitter-client` 준수 및 HuggingFace 네트워크 경로 배제) |
| `reader::wordnet` (`store`, `morphy`, `similarity`, `ic`, `corpus-2`) | `WordNetPos`(`NOUN`, `VERB`, `ADJ`, `ADJ_SAT`, `ADV`, `POS_LIST`, `universal_tag_to_pos`), `SynsetId`, `LemmaKey`, `WORDNET_INF`(1e300), `VERB_FRAME_STRINGS`, `Synset`, `Lemma`, `WordNetCorpusReader`, `WordNetIc`, `WordNetICCorpusReader`, `parse_wordnet_ic_str` | 참조 순환 0건 불변 `Arc<WordNetStore>`(`Send + Sync`, `BTreeMap`/`BTreeSet`, OMW-1.4·품사 최대 깊이 `OnceLock` 지연 초기화), WordNet 3.0/3.1 및 `omw-1.4` 31개 언어, 방문 집합·깊이·경로 상한 관계 탐색, 순수 Rust `morphy`, 경로·IC 유사도 6종(`path`, `lch`, `wup`, `res`, `jcn`, `lin`), `WordNetCorpusReader::ic` 스무딩 |
| `lemmatizer` (`corpus-2`) | `WordNetLemmatizer`(`new`, `load`, `from_env`, `morphy`, `lemmatize`, `lemmatize_default`) | 전역 가변 상태 없는 3계층 API로 `nltk-resf-corpus` 내부에서 `WordNetCorpusReader`를 직접 소비하며, 최상위 `nltk_resf::stem::WordNetLemmatizer` 및 루트 `nltk_resf::WordNetLemmatizer` 재노출로 `corpus ↔ stem` 순환을 해체함 |
| `reader` 구조화 어휘·의미역 자원 6종 (`corpus-2`) | `SentiWordNetCorpusReader`·`SentiSynset`, `PropBankCorpusReader`·`PropbankInstance`·`PropbankPointer`·`PropbankRoleset`·`strip_wsj_prefix`, `NomBankCorpusReader`·`NombankInstance`, `VerbNetCorpusReader`·`VerbNetClass`·`SUPPORTED_VERBNET_VERSIONS`, `FrameNetCorpusReader`·`Frame`·`LexicalUnit`·`FulltextDoc`, `SemcorCorpusReader`·`SemcorTagMode` | `SentiWordNet` `[0.0, 1.0]`·유한성 엄격 검증, `PropBank` 주입형 `BracketParseCorpusReader` 연동 및 외부 DTD opt-in, `NomBank` `perc-sign`↔`%`·`oneslashonezero`↔`1-slash-10` 매핑 및 CWE-248 검증, `VerbNet` 대시 형식 `longid`/`shortid`·`pprint` 및 외부 DTD opt-in, `FrameNet` 5개 인덱스 선적재 + CWE-22/59 온디맨드 엄격 XML(DOCTYPE 전면 차단), `SemCor` 주입형 `Option<WordNetCorpusReader>` 의미 태그 해석(DOCTYPE 전면 차단) |
| `loaders` | 총 32종 2계층 무전역 로더 64개 함수(`<name>_with_finder(&DataFinder)` / `<name>()`) | `corpus-1` 22종(`stopwords`, `words`, `names`, `cmudict`, `brown`, `gutenberg`, `reuters`, `movie_reviews`, `treebank`, `treebank_chunk`, `treebank_raw`, `conll2000`, `conll2002`, `dependency_treebank`, `shakespeare`, `knbc`, `swadesh`, `opinion_lexicon`, `sentence_polarity`, `subjectivity`, `qc`, `twitter_samples`) + `corpus-2` 10종(`wordnet`, `wordnet31`, `wordnet_ic`, `sentiwordnet`, `propbank`, `verbnet`, `verbnet3`, `framenet`, `nombank`, `semcor`) |

- **순환 군집 2(`corpus ↔ tokenize / parse / tree / stem`) 완전 해체 실증 (`F-1`, `DQ-70`, `DQ-87`, `DQ-90`)**: 1계층 `nltk-resf-core`로 하향 배치한 `Tree`와 `DependencyGraph`를 3계층 `nltk-resf-corpus`가 단방향으로 소비(`BracketParse`, `Chunked`, `Conll`, `Dependency`, `KNBC`, `PropBank`, `SemCor`)하고, `WordNetLemmatizer`를 2계층 `nltk-resf-text::stem`이 아니라 3계층 `crates/nltk-corpus/src/lemmatizer.rs`에 구현한 뒤 최상위 파사드 `src/lib.rs`에서 `nltk_resf::stem::WordNetLemmatizer`와 루트 `nltk_resf::WordNetLemmatizer`로 명시적 재노출함으로써 원본 Python NLTK의 `corpus ↔ tokenize / parse / tree / stem` 순환 결합을 단방향 DAG(`nltk-resf -> nltk-resf-corpus -> nltk-resf-text -> nltk-resf-core -> nltk-resf-infra`)로 완전히 해체했습니다.
- **최상위 `nltk-resf` 파사드 2차 통합 (`DQ-81`, `DQ-90`, `rej:wildcard-reexport`)**: `src/lib.rs`에 `pub mod corpus`(직하 무전역 2계층 로더 32종·64개 함수, `pub mod wordnet`, `pub mod reader` 전 기호 명시적 `pub use`), `pub mod stem::WordNetLemmatizer`, 그리고 루트(`nltk_resf::WordNetLemmatizer` 1종 추가, `corpus` 종결 시점 누계 60종)를 와일드카드 0건·이름 충돌 0건으로 통합했습니다. 개별 코퍼스 리더는 원본 `nltk/__init__.py`와 동일하게 루트(`nltk_resf::*`)에 중복 노출하지 않습니다.
- **이관 및 범위 밖 경계 (`DQ-80`, `DQ-89`, `DQ-118`)**: 코퍼스 의존 토크나이저 2종(`TextTilingTokenizer`, `NISTTokenizer`)은 `nltk-resf-corpus`에 혼재시키지 않고 4계층 `crates/nltk-nlp`로 일괄 이관하여 `nlp-3`에서 구현과 최상위 `nltk_resf::tokenize` 재노출을 완료했습니다. 외부 데이터베이스·특수 포맷 의존 리더(`PanLex`, `Aligned`, `Udhr`, `Markdown`, `Timit`, `Toolbox` 등)는 `corpus` 아크 범위 밖으로 유지합니다.

### 3.7 4계층 `nltk-resf-nlp` 전체 10개 모듈군 완성 구조 (`nlp` 아크 공식 종결, `DQ-92`~`DQ-120`)

`crates/nltk-nlp`는 루트 워크스페이스의 7번째 멤버(`nltk-resf`, `nltk-resf-nlp`, `nltk-resf-corpus`, `nltk-resf-text`, `nltk-resf-core`, `nltk-resf-infra`, `xtask`)로 편성되어 `nltk-resf -> nltk-resf-nlp -> nltk-resf-corpus -> nltk-resf-text -> nltk-resf-core -> nltk-resf-infra` 단방향 DAG를 고정합니다. `nlp-1`, `nlp-2`, `nlp-3` 전 구간에서 신규 외부 크레이트를 0건 도입(`DQ-93`, `DQ-102`, `DQ-112`)하며, `#![deny(unsafe_code)]`와 `[lints] workspace = true` 아래 모든 분류기·클러스터러·언어 모델·TBL·품사 태거·감성 분석기·WSD·기계 번역 정렬/평가·텍스트 분석기·이관 토크나이저가 `Send + Sync` 및 완전 결정론(`BTreeMap`/`BTreeSet`·명시적 시드 `SplitMix64`)을 만족합니다.

| 모듈 | 주요 공개 기호 | 책임 및 안전 경계 |
|---|---|---|
| `limits` · `rng` | `NlpLimits`(21종 기본 상수: `nlp-1` 10종 + `nlp-2` 6종 + `nlp-3` 5종 [`max_alignment_sent_len = 2_000`, `max_phrase_len = 256`, `max_decoder_stack_size = 10_000`, `max_concordance_tokens = 1_000_000`, `max_translate_ngrams = 1_000_000`]), 내부 `SplitMix64` | 프로세스 전역 난수 상태를 배제하고 모든 반복 최적화·트리·벡터·N-gram·TBL·태깅·정렬·구문 추출·디코더·용례·번역 지표 상한을 명시적 빌더 설정으로 통제함 |
| `classify` (`api`, `util`, `naivebayes`, `decisiontree`, `maxent`, `positivenaivebayes`, `textcat`) | `FiniteF64`, `FeatureValue`, `FeatureSet`, `ClassifierI`, `MultiClassifierI`, `NaiveBayesClassifier`, `DecisionTreeClassifier`·`DecisionTreeConfig`, `MaxentClassifier`·`ConditionalExponentialClassifier`·`MaxentFeatureEncoding`·`BinaryMaxentFeatureEncoding`·`TypedMaxentFeatureEncoding`·`MaxentAlgorithm::{Gis, Iis}`·`MaxentTrainConfig`·`MaxentTabFiles`·`MaxentEncoder`·`MaxentDecoder`·`load_maxent_params`·`save_maxent_params`, `PositiveNaiveBayesClassifier`, `TextCat`, `accuracy`·`log_likelihood`·`apply_features*` | `FiniteF64`로 `NaN`/`±Inf` 정렬 패닉 원천 차단, `DQ-26` 이관 `MaxentEncoder`/`MaxentDecoder` 4파일 비피클 코덱 회수(CWE-93 11종 구분자 사전 거부·`SafeRoot`/`DataFinder` 격리·실물 POS/NE Maxent 아카이브 호환), `TextCat` 문자 3-gram(`BoundedRegex` `[^\P{P}']+`·오프라인 `NLTKWordTokenizer`·3계층 무전역 로더·`crubadan` 중복 ISO 첫 행 우선 437개 프로파일·GHSA-j5pw 차단) |
| `cluster` (`api`, `util`, `kmeans`, `gaac`, `em`) | `ClusterI`, `VectorSpaceConfig`, `euclidean_distance`, `cosine_distance`, `DistanceMetric`, `Dendrogram`(`groups`, `group_indices`, `format_ascii`), `KMeansClusterer`·`KMeansConfig`, `GAAClusterer`·`GaacConfig`, `EMClusterer`·`EmConfig` | 순수 Rust L2 정규화 및 결정론적 순환 Jacobi SVD(최대 절댓값 성분 양수 부호 정규화), `SplitMix64` 시드 `KMeans`(`trial > 0` 다중 시행·최소 인덱스 동률 처리·빈 클러스터 `Domain` 반환), 사전순 `(i, j)` 동률 처리 및 완전 이진 덴드로그램 `GAAC`(변환 공간 `update_clusters`), 부분 피벗팅 순수 Rust LU `EM`(특이·비양정치·미수렴 `Domain` 차단, 출력 부작용 0건) |
| `lm` (`vocabulary`, `counter`, `preprocessing`, `api`, `smoothing`, `models`) | `Vocabulary`·`VocabularyConfig`, `NgramCounter`, `NgramSentences`·`pad_both_ends`·`padded_everygrams`·`padded_everygram_pipeline`, `LanguageModel`·`NEG_INF`·`POS_INF`·`log_base2`, `Smoothing`·`WittenBell`·`AbsoluteDiscounting`·`KneserNey`, `InterpolatedLanguageModel<S>`, 7종 모델(`MLE`, `Lidstone`, `Laplace`, `StupidBackoff`, `AbsoluteDiscountingInterpolated`, `WittenBellInterpolated`, `KneserNeyInterpolated`) | `nltk_resf_core::probability` `FreqDist`/`ConditionalFreqDist` 및 `nltk_resf_infra::util` 단방향 재사용, `NgramCounter` 삽입 전 `max_distinct_ngrams` 차단(CVE-2026-12928), `KneserNey` 스레드 안전 버전 캐싱, 명시적 `random_seed: u64` 기반 `SplitMix64` `generate`/`generate_one` |
| `tbl` (`feature`, `template`, `rule`, `erroranalysis`) | `FeatureKind::{Word, Pos}`, `Feature`, `Template`, `RuleFormat::{Str, Repr, Verbose}`, `TagRule`, `error_list` | 전역 `Template.ALLTEMPLATES`를 제거한 불변 값 타입 모델, 범위 밖 오프셋 패닉 없는 조건 불일치 처리, 비상호작용 2단계 일괄 `apply`, `max_templates`/`max_rules` 상한 및 UTF-8 안전 `error_list` |
| `tag` (`api`, `util`, `mapping`, `sequential`, `brill`, `brill_trainer`, `hmm`, `tnt`, `perceptron`, `mod`) | `TaggerI`·`TaggedToken`·`TagMetrics`, `str2tuple`·`tuple2str`·`untag`, `TagsetMapping`·`map_tag*`, `BackoffTagger`·`Default`·`Regexp`·`Affix`·`Ngram`/`Unigram`/`Bigram`/`Trigram`·`ClassifierBased*`, `BrillTagger`·`BrillTaggerTrainer`·`BrillTrainConfig`·4종 프리셋(`nltkdemo18`/`nltkdemo18plus`/`fntbl37`/`brill24`), `MutableProbDist`·`HiddenMarkovModelTagger`·`HiddenMarkovModelTrainer`·`HmmBaumWelchConfig`, `TnT`·`TnTConfig`·`basic_sent_chop`, `AveragedPerceptron`·`PerceptronTagger`·`PerceptronModelFiles`·`PerceptronTrainConfig`, 3계층 무전역 `pos_tag*`·`pos_tag_sents*` | `nltk_resf_text::metrics::ConfusionMatrix`·`nltk_resf_corpus::reader::tagged`·`nltk_resf_nlp::classify::ClassifierI` 단방향 소비, `DQ-40` 이관 `MutableProbDist` 회수 및 원본 `max()` 버그 교정, `BoundedRegex` 시작 앵커 `RegexpTagger`, `max_backoff_depth`·`max_hmm_states`·`max_tnt_beam`·`max_tag_sentence_len` 방어, 비피클 `averaged_perceptron_tagger_<lang>` JSON 코덱(`lang` 단일 세그먼트 경로 탈출 차단·`SafeRoot` 저장·실물 `eng`/`rus`·`universal_tagset.zip` 골든 패리티) |
| `sentiment` (`vader`, `util`, `sentiment_analyzer`) | `VaderConstants`·`SentiText`·`PolarityScores`·`SentimentIntensityAnalyzer`(3계층 무전역 `from_lexicon_str`/`load`/`default_lexicon`), `mark_negation`·`extract_unigram_feats`·`extract_bigram_feats`·`split_train_test*`, `SentimentAnalyzer`·`SentimentEvalResult` | CWE-407 `first_index` 선형 색인, `_never_check` 원본 연산자 우선순위, 3·4자리 반올림, 실물 `vader_lexicon.zip`(7,517행·고유 키 7,502건·CRLF/말미 개행 없음) 17문장 골든 패리티, `SplitMix64` 결정론 분할, 콘솔 출력·피클 `save_file` 제거 |
| `wsd` | `lesk_with`, `lesk_with_finder`, `lesk` | 전역 `wordnet` 싱글턴 없는 3계층 무전역 Lesk WSD, 동률 시 첫 `Synset` 우선(Python `max()` 정합) 및 `ss.pos() == pos` 엄격 필터링, 실물 `wordnet.zip` 골든 패리티(`depository_financial_institution.n.01`) |
| `translate` (`api`, `phrase_based`, `ibm_model`, `ibm1`~`5`, `stack_decoder`, `metrics`, `bleu_score`, `nist_score`, `chrf_score`, `meteor_score`, `gleu_score`, `ribes_score`, `gale_church`) | `Alignment`·`AlignedSent`·`PhraseTable`·`PhraseTableEntry`, `phrase_extraction*`, `IBMModel`·`IBMModel1`~`IBMModel5`·`Counts`, `PhraseLanguageModel`·`MapLanguageModel`·`NgramPhraseLanguageModel`·`StackDecoder`·`StackDecoderConfig`, `translate::metrics::alignment_error_rate`, `SmoothingMethod`(8종)·`sentence_bleu*`·`corpus_bleu*`, `sentence_nist*`·`corpus_nist*`, `ChrfOptions`·`sentence_chrf*`·`corpus_chrf*`, `MeteorOptions`·`exact_match`·`stem_match`·`wordnetsyn_match`·`align_words`·`single_meteor_score`·`meteor_score`, 보조 3종 `sentence_gleu*`/`corpus_gleu*`, `sentence_ribes*`/`corpus_ribes*`/`word_rank_alignment`/`kendall_tau`/`spearman_rho`, `LanguageIndependent`/`align_log_prob`/`align_blocks`/`align_texts`/`trace` | `AlignedSent::to_dot` CWE-116 이스케이프·NUL 거부(외부 `dot` `_repr_svg_` 제외), CVE-2026-12870 기본 상한 `max_phrase_len = 256`, `IBMModel1`~`5` 및 보조 3종 `max_alignment_sent_len` 일관 집행, `bleu_score::method0` 경고 출력 제거·`f64::MIN_POSITIVE` 유지, CVE-2026-12929 `meteor_score` 선형 역색인 및 선택적 `WordNetCorpusReader` 주입(실물 `wordnet.zip` `0.6944` 패리티), 순수 Rust `erfcc` 내장 `gale_church`, `translate::metrics` 격리 |
| `text` | `ConcordanceLine`, `ConcordanceIndex`, `ContextIndex`, `TokenSearcher`, `Text`, `TextCollection` | `max_concordance_tokens` 상한, `BoundedRegex` 기반 `TokenSearcher`, `SplitMix64` 시드 `Text::generate`, 표준 출력 부작용 제거(구조화 결과·포맷 문자열 반환), `TextCollection::tf` 빈 문서 `InvalidArgument` 거부, GUI `dispersion_plot`/`plot` 제외 |
| `tokenize` (코퍼스 의존 이관 2종: `texttiling`, `nist`) | `TextTilingConfig`·`SmoothingWindow`·`TextTilingDemoOutput`·`TextTilingTokenizer`, `NISTTokenizer` | `DQ-59`/`DQ-80` 이관 토크나이저 2종 회수, `TextTilingTokenizer` 순수 Rust 평활화·`SmoothingWindow` 정적 화이트리스트·`TokenizerI::tokenize`/`tokenize_demo` 분리·무전역 3계층 불용어(실물 `stopwords.zip` 패리티), `NISTTokenizer` 정본 경로 `misc/perluniprops` 로더 및 `([^\p{N}\s])(\p{P})`·`(\p{P})([^\p{N}\s])` 오프라인 정합(실물 `misc/perluniprops.zip` 4종 독테스트 패리티) |

- **이전 아크 이관 5건 100% 회수 완료 (`F-1`, `DQ-92`~`DQ-120`)**:
  1. `DQ-10`/`DQ-15` 이관: `nltk_resf_nlp::text` (`ConcordanceLine`, `ConcordanceIndex`, `ContextIndex`, `TokenSearcher`, `Text`, `TextCollection`) 구현 완료.
  2. `DQ-26` 이관: `nltk_resf_nlp::classify::maxent` (`MaxentEncoder`, `MaxentDecoder`, `MaxentTabFiles`, `load_maxent_params`, `save_maxent_params`) 구현 및 실물 Maxent 아카이브 호환 검증 완료.
  3. `DQ-40` 이관: `nltk_resf_nlp::tag::hmm` (`MutableProbDist`, 원본 `max()` 버그 교정) 구현 완료.
  4. `DQ-59`/`DQ-80` 이관: `nltk_resf_nlp::tokenize` 코퍼스 의존 토크나이저 2종(`TextTilingTokenizer`, `NISTTokenizer`) 구현 및 최상위 `nltk_resf::tokenize` 재노출 완료.
  5. `DQ-65` 이관: `nltk_resf_nlp::translate` 번역 평가 지표 4종(`bleu_score`, `nist_score`, `chrf_score`, `meteor_score`)과 승인 보조 3종(`gleu_score`, `ribes_score`, `gale_church`) 구현 완료.
- **최상위 `nltk-resf` 파사드 3차 통합 및 Issue #4044 차단 실증 (`DQ-100`, `DQ-110`, `DQ-119`, `rej:wildcard-reexport`)**: `src/lib.rs`에 `pub mod classify`, `pub mod cluster`, `pub mod lm`, `pub mod tbl`, `pub mod tag`, `pub mod sentiment`, `pub mod wsd`, `pub mod translate`(하위 `pub mod metrics` 격리), `pub mod text`를 개설하고 `pub mod tokenize`에 `TextTilingTokenizer`·`TextTilingConfig`·`SmoothingWindow`·`TextTilingDemoOutput`·`NISTTokenizer`를 통합했습니다. 루트(`nltk_resf::*`)에는 기존 94종에 `nlp-3` 대표 기호 17종(`Text`, `TextCollection`, `ConcordanceIndex`, `ContextIndex`, `TokenSearcher`, `SentimentIntensityAnalyzer`, `SentimentAnalyzer`, `lesk`, `AlignedSent`, `Alignment`, `PhraseTable`, `IBMModel1`, `IBMModel2`, `IBMModel3`, `IBMModel4`, `IBMModel5`, `StackDecoder`)을 명시적 `pub use`로 추가하여 총 **111종**(이름 충돌 0건, 와일드카드 0건)을 완성했으며, `nltk_resf::metrics`와 `nltk_resf::translate::metrics`가 서로 가리지 않음을 `tests/nlp_facade.rs`에서 기계 검증했습니다.
- **이연 및 범위 밖 경계 (`O-1`, `O-2`, `O-3`, `DQ-95`, `DQ-108`, `DQ-116`, `DQ-117`)**: 외부 바이너리·C++ 바인딩·JVM 래퍼(`Weka`, `Megam`, `Tadm`, `Senna`, `CRFTagger`, `StanfordPOSTagger`, `HunposTagger`, `SennaTagger`, `AlignedSent::_repr_svg_`)는 `O-1`, `SklearnClassifier`·`scipy`/`numpy` 최적화 백엔드는 `O-2`, 실제 HTTP 스택은 `O-3`로 유지합니다. 미구현 RTE 코퍼스 전용 `rte_classify.py`, 원본 폐기 스텁 `svm.py`, `gdfa.py`, `lepor.py`, `SentimentAnalyzer::save_file`(`rej:pickle-deserialization`), `tbl/demo.py` 및 `Text::dispersion_plot`/`Text::plot`(`rej:gui-and-plotting`)은 범위 밖으로 유지합니다.

### 3.8 5계층 `nltk-resf-parse` 4개 모듈군 완성 구조 (`parse` 아크 공식 종결·동결 완료, `DQ-121`~`DQ-137`)

`crates/nltk-parse`는 루트 워크스페이스의 8번째 멤버(`nltk-resf`, `nltk-resf-parse`, `nltk-resf-nlp`, `nltk-resf-corpus`, `nltk-resf-text`, `nltk-resf-core`, `nltk-resf-infra`, `xtask`)로 편성되어 `nltk-resf -> nltk-resf-parse -> nltk-resf-nlp -> nltk-resf-corpus -> nltk-resf-text -> nltk-resf-core -> nltk-resf-infra` 단방향 DAG를 고정합니다. `parse-1`과 `parse-2` 전 구간에서 신규 외부 크레이트를 0건 도입(`DQ-122`, `DQ-130`, 승인 외부 크레이트 4종 유지)하고 `crates/nltk-core`를 수정하지 않으며, `#![deny(unsafe_code)]`와 `[lints] workspace = true` 아래 모든 청커·파서·상태 기계·의존 파서·CCG 파서·TGrep 엔진이 `Send + Sync` 및 완전 결정론(`BTreeMap`/`BTreeSet`·명시적 시드 `SplitMix64`)을 만족합니다.

| 모듈 | 주요 공개 기호 | 책임 및 안전 경계 |
|---|---|---|
| `limits` · `rng` | `ParseLimits`(12종 기본 상수: `parse-1` 8종 [`DEFAULT_MAX_TOKENS = 1_000`, `DEFAULT_MAX_EDGES = 100_000`, `DEFAULT_MAX_PARSES = 10_000`, `DEFAULT_MAX_PARSE_DEPTH = 256`, `DEFAULT_MAX_STEPS = 1_000_000`, `DEFAULT_MAX_CHUNK_LOOPS = 64`, `DEFAULT_MAX_BEAM_SIZE = 100_000`, CVE-2026-12886 방어 `DEFAULT_MAX_PARSE_TREE_NODES = 1_000_000`] + `parse-2` 4종 [`DEFAULT_MAX_UNIFY_STEPS = 100_000`, `DEFAULT_MAX_CCG_CAT_DEPTH = 256`, `DEFAULT_MAX_TGREP_PATTERN_LEN = 100_000`, `DEFAULT_MAX_TGREP_DEPTH = 50`]), `DEFAULT_MAX_CCG_CAT_LEN = 100_000`, `DEFAULT_PROJECTIVE_MAX_TOKENS = 500`, 내부 `SplitMix64` | 전역 난수 상태·무제한 탐색을 배제하고 청킹 루프·차트 에지·파스 수·탐색 깊이·스텝·빔 폭·트리 추출 노드 수·피처 단일화 스텝·CCG 범주 깊이/길이·TGrep 패턴 길이/깊이·투영 의존 파서 토큰 수를 명시적 빌더와 `validate() >= 1` 검증으로 통제함 |
| `chunk` (`api`, `regexp`, `util`, `named_entity`) | `ChunkTree = Tree<String, (String, String)>`, `ChunkNode`, `ChunkParserI: Send + Sync`, `ChunkString`, `RegexpChunkRule`(구조화 8종 `Chunk`/`Strip`/`UnChunk`/`Merge`/`Split`/`ExpandLeft`/`ExpandRight`/`ChunkWithContext` + `Custom`), `tag_pattern2re_pattern*`, `RegexpChunkParser`, `RegexpParser`, `ChunkScore`, `accuracy`, `tree2conlltags`, `conlltags2tree`/`conlltags2tree_opt`, `conllstr2tree`, `tree2conllstr`, `tagstr2tree`, `from_corpus_chunk_tree`/`to_corpus_chunk_tree`, `IeerDocument`, `IeerResult`, `ieerstr2tree`, `NEChunkParserTagger`, `NEChunkParser`, `MaxentNeChunker`, `ne_chunk*`, `ne_chunk_sents*`, `shape`, `simplify_pos` | 구조화 8종 규칙의 lookaround 없는 선형 청크/스트립 세그먼트 분절 + `BoundedRegex` ReDoS 방어 및 콘솔 부작용 제거, `conlltags2tree` `chunk_types: Option<&[&str]>` 일관 필터링·`strict` 분기, `ieerstr2tree` CWE-407 선형 스캔, 4계층 `MaxentDecoder` 회수 기반 비피클 `maxent_ne_chunker_tab`(binary/multiclass) 로더, `corpora/words` `en-basic` 850단어 선택적 로드·빈 `BTreeSet` 폴백 및 `with_english_wordlist` 주입, `tag_pos` 주력 + `"word/POS"` `TaggerI` 브리지, `SafeRoot` 격리 `save_params`, 무전역 3계층 `ne_chunk*` |
| `parse` (`api`, `recursivedescent`, `shiftreduce`, `chart`, `earleychart`, `viterbi`, `pchart`, `util`, `featurechart`, `projectivedependencyparser`, `nonprojectivedependencyparser`, `transitionparser`) | `ParserI`, `ProbabilisticParserI`, `RecursiveDescentParser`, `ShiftReduceParser`, `Stepping*` 3종, `TreeEdge`·`LeafEdge`·`Edge`·`LeftCornerTable`·`Chart`·`ChartParser` 4전략, `Incremental*` 4종·`EarleyChartParser`, `ViterbiParser`, `pchart` 5종(`Inside`/`Random`/`Unsorted`/`Longest`/`BeamSearch`), `LoadedParser::{Cfg, Pcfg, Fcfg}`·`load_parser*`·`extract_test_sentences`·`taggedsent*_to_conll`, `FeatureTree`·`feature_tree_to_string_tree`·`FeatureParserI`·`FeatureTreeEdge`·`FeatureEdge`·`FeatureLeftCornerTable`·`FeatureChart`·`InstantiateVarsChart`·6종 피처 파서(`FeatureChart`/`TopDown`/`BottomUp`/`BottomUpLeftCorner`/`LeftCorner`/`Earley`) + 4종 증분 파서(`FeatureIncremental*`), `ProjectiveDependencyParser`·`ProbabilisticProjectiveDependencyParser`, `DependencyScorerI`·`NaiveBayesDependencyScorer`·`ProbabilisticNonprojectiveDependencyParser`(`ProbabilisticNonprojectiveParser`)·`NonprojectiveDependencyParser`, `Configuration`·`TransitionMode::{ArcStandard, ArcEager}`·`TransitionOp`·`OracleExample`·`TransitionScorer`·`AveragedPerceptronTransitionScorer`·`TransitionParser` | 비재귀 RD·결정론 SR·무부작용 `Stepping*` 3종, `nltk-resf-parse` 내부 캐시 `LeftCornerTable`/`FeatureLeftCornerTable`(`!is_nonempty()` 거부), `Chart`/`FeatureChart` 순환 단항·노드 예산·DOT CWE-116 방어, `InstantiateVarsChart` 차트 로컬 `BTreeSet<Variable>` 기반 `@`-변수 결정론 인스턴스화, `ViterbiParser` `log2` 누적·언더플로 `0.0` 포화, `pchart` 5종 결정론 정렬, `.pickle` 차단 무전역 `load_parser*`(실물 `.fcfg` 4종 조건부 패리티), Eisner Model C 내부 맵 투영 의존 파서, 원본 `deps` 버그 교정 `NaiveBayesDependencyScorer`·Chu-Liu/Edmonds MST·다중 루트/순환 방어 비투영 파서, Table 3.2 14종 특징·첫 `:` 분리(`nmod:poss` 보존)·루트 `0` `left_arc` 차단·`SplitMix64` 평균화 퍼셉트론 및 비피클 `save_to_root`/`load_from_finder` 전이 파서 |
| `ccg` (`api`, `combinator`, `lexicon`, `logic`, `chart`) | `Direction`, `CcgSubst`, `CcgCategory::{Primitive, Functional, Var}`, `CcgRuleKind`(9종), `ApplicationRuleSet`·`CompositionRuleSet`·`SubstitutionRuleSet`·`TypeRaiseRuleSet`·`DefaultRuleSet`, `Token`, `CCGLexicon`, `barendregt_normalize`·의미 합성 4함수, `CcgTreeLabel`, `CcgTree = Tree<CcgTreeLabel, String>`, `ccg_tree_to_string_tree`, `CCGEdge`, `CCGLeafEdge`, `CcgChartEdge`, `CCGChart`, `CCGChartParser`, `format_ccg_derivation` | 전역 `CCGVar._maxID` 카운터 제거, `max_ccg_cat_depth`/`DEFAULT_MAX_CCG_CAT_LEN` 및 선형 시간 ReDoS 안전 렉시콘 파서(이중 `_`·개행 거부), `CCGChart` CVE-2026-12886 `max_parse_tree_nodes` 예산 집행, `nltk_resf_core::logic::Expression::simplify_with_config` + 순수 Rust `barendregt_normalize` 의미 합성, 무부작용 `format_ccg_derivation` |
| `tgrep` | `TgrepMatch`, `TgrepPattern`, `TgrepNode`, `tgrep_tokenize`·`tgrep_tokenize_with_limits`, `tgrep_compile`·`tgrep_compile_with_limits`, `tgrep_positions`·`tgrep_positions_with_limits`, `tgrep_nodes`·`tgrep_nodes_with_limits` | 1계층 `ParentedView`·`TreePosition` 단방향 소비, 전 연산자 31종+·`%` 자매 별칭·부정 `!`·`[...]`/`(...)`·`&`/`|`·매크로 `@ NAME expr;`·노드 라벨 `=label`·세그먼트 `: =label`·`N(...)`·`i@"..."`/`i@/.../`, 리프 부모/선행/자매 탐색 빈 결과 패리티(A안), `/regex/` `BoundedRegex` 크기·복잡도 초과 `SecurityViolation` vs 문법/매크로/라벨 오류 `Domain { module: "tgrep" }` |

- **원본 순환 군집 1 구문 분석 축 및 순환 군집 3 완전 해체 실증 (`F-1`, `DQ-121`~`DQ-137`)**: 0계층 `DataFinder`/`ResourceDecoder` 경계에 1계층 문법·논리 디코더와 5계층 `LoadedParser::{Cfg, Pcfg, Fcfg}`를 단방향으로 결합해 원본 `data ↔ grammar ↔ sem ↔ parse` 순환 군집 1의 구문 분석 축을 해체했으며, 1계층 `probability`/`tree`/`dependency`/`featstruct`/`grammar`/`logic` → 4계층 `classify`/`tag` → 5계층 `chunk`/`parse`/`ccg`/`tgrep` 단방향 파이프라인으로 원본 `chunk → tag → classify → probability` 순환 군집 3의 완전 해체를 실증했습니다.
- **최상위 `nltk-resf` 파사드 2차 통합 및 `DependencyGraph` 경로 보존 (`F-1`, `DQ-128`, `DQ-136`, `rej:wildcard-reexport`)**: `src/lib.rs`에 와일드카드 0건으로 `pub mod chunk`, 확장 `pub mod parse`(기존 `dependencygraph`·`DependencyGraph` 보존 + `parse-1` 8종 + `parse-2` 4종 [`featurechart`, `projectivedependencyparser`, `nonprojectivedependencyparser`, `transitionparser`] 통합), 신규 `pub mod ccg` 및 `pub mod tgrep`을 명시적 `pub use`로 통합했습니다. 루트(`nltk_resf::*`)에는 기존 123종과 이름 충돌 0건인 `parse-2` 대표 편의 기호 8종(`FeatureParserI`, `FeatureChartParser`, `FeatureEarleyChartParser`, `ProjectiveDependencyParser`, `NonprojectiveDependencyParser`, `TransitionParser`, `CCGChartParser`, `CCGLexicon`)을 추가하여 누계 **131종**(이름 충돌 0건, 와일드카드 0건)을 완성했습니다.
- **범위 밖 및 이연 경계 (`DQ-126`, `DQ-131`~`DQ-135`, `O-1`, `O-2`, `rej:pickle-deserialization`, `rej:gui-and-plotting`)**: 외부 바이너리·JVM 파서 래퍼(`Stanford`, `Malt`, `Bllip`, `CoreNLP`)는 `O-1`, 외부 ML·과학 계산 브리지(`libsvm` 등)는 `O-2`, `sql0.fcfg`/`storage.fcfg`의 `FeatureValueConcat` 의존 문법은 동결된 `core-2` 범위 밖, 피클 역직렬화 및 GUI/플롯은 영구 기각으로 유지합니다.

### 3.9 6계층 `nltk-resf-semantics` 구조 (`semantics-1` 공식 종결·동결 완료, `DQ-138`~`DQ-149`)

`crates/nltk-semantics`는 루트 워크스페이스의 9번째 멤버(`nltk-resf`, `nltk-resf-semantics`, `nltk-resf-parse`, `nltk-resf-nlp`, `nltk-resf-corpus`, `nltk-resf-text`, `nltk-resf-core`, `nltk-resf-infra`, `xtask`)로 편성되어 `nltk-resf -> nltk-resf-semantics -> {nltk-resf-parse, nltk-resf-corpus, nltk-resf-text, nltk-resf-core, nltk-resf-infra}` 단방향 DAG를 고정합니다. `semantics-1` 전 구간에서 신규 외부 크레이트를 0건 도입(`DQ-139`, 승인 외부 크레이트 4종 유지)하고 1계층 `crates/nltk-core`를 수정하지 않으며, `#![deny(unsafe_code)]`와 `[lints] workspace = true` 아래 모든 모델 평가기·DRT·글루·관계 추출기·정리 증명기·담화 검사기가 `Send + Sync` 및 완전 결정론(`BTreeMap`/`BTreeSet`)을 만족합니다.

| 모듈 | 주요 공개 기호 | 책임 및 안전 경계 |
|---|---|---|
| `limits` | `SemanticsLimits`(8종 기본 상수 [`DEFAULT_MAX_EVAL_DOMAIN_SIZE = 1_000`, `DEFAULT_MAX_DRS_DEPTH = 200`, `DEFAULT_MAX_COOPER_READINGS = 10_000`, `DEFAULT_MAX_GLUE_PREMISES = 64`, `DEFAULT_MAX_PROVER_DEPTH = 200`, `DEFAULT_MAX_PROVER_STEPS = 100_000`, `DEFAULT_MAX_CLAUSES = 10_000`, `DEFAULT_MAX_AGENDA_SIZE = 10_000`] + 보안 패치 패리티 상수 3종 [`DEFAULT_MAX_SATISFY_OPERATIONS = 1_000_000`, `DEFAULT_MAX_VALUATION_TUPLE_LEN = 1_024`, `DEFAULT_MAX_ANAPHORA_OPERATIONS = 1_000_000`]) | `validate() >= 1` 및 빌더 메서드로 도메인 크기·DRT 중첩 깊이·Cooper/Glue 탐색 폭·증명기 깊이/스텝/절/어젠다·만족도 평가 연산·밸류에이션 튜플 길이·대용어 해소 연산을 명시적으로 통제함 |
| `sem::evaluate` (`DQ-140`) | `EvalValue::{Bool, Undefined, Func}`, `ValuationValue`, `Valuation`, `Assignment`, `Model`, `ValuationDecoder`, `read_valuation*`, `arity`, `is_rel`, `set2rel`, `max_binder_depth` | 3치 1차 술어 논리 평가와 `Undefined` 단락 평가 규약, 0계층 `ResourceDecoder` 구현 `ValuationDecoder`(엄격 UTF-8), CVE-2026-12840(`max_satisfy_operations`) 및 CVE-2026-12890(`max_valuation_tuple_len`) 방어 |
| `sem::cooper_storage` · `sem::util` (`DQ-141`) | `CooperStore`(`from_featstruct`, `new`, `s_retrieve`), `parse_with_bindops*`, `root_semrep`, `parse_sents*`, `interpret_sents*`, `evaluate_sents*`, 3계층 `read_sents_str`/`read_sents_from_root`/`read_sents_with_finder` | `FeatureParserI` + `InstantiateVarsChart` 기반 양화사 영역 모호성 해소(`max_cooper_readings` 상한), 배치 구문 분석·의미 해석·모델 평가, GHSA-8mgp-746c-j5xp 방어 3계층 무전역 문장 로더 |
| `sem::drt` (`DQ-142`) | `DrtExpression`, `DRS`, `DrtParser`, `resolve_anaphora`, `resolve_anaphora_with_limits` | 중첩 깊이 상한 파싱(`max_drs_depth`), 포획 회피 치환·알파 변환·`simplify`·`fol` 변환·`eliminate_equality`, CVE-2026-12873 `max_anaphora_operations` 상한 대용어 해소, 결정론 ASCII 상자 출력 |
| `sem::linearlogic` · `sem::glue` (`DQ-143`) | `DEFAULT_MAX_LINEAR_LOGIC_DEPTH`, `BindingDict`, `CompiledAssumption`, `CompiledLinearLogic`, `LinearLogicExpression`, `LinearLogicParser`, `GlueFormula`, `GlueDict`, `Glue`, `DrtGlueFormula`, `DrtGlue` | 선형 논리 통합 및 Iddo Lev 컴파일(`max_glue_premises`·`max_agenda_size` 상한), 의존 구문 트리 기반 Glue/DRT-Glue 의미 합성, 선택적 `Option<Arc<dyn Prover>>`(기본 `TableauProver`) 기반 동치 중복 제거 |
| `sem::relextract` (`DQ-144`) | `RelToken`, `SemiRel`, `RelDict`, `RelDoc<'a>::{Chunk, Tree, Ieer}`, `RelCorpus::{Ace, Conll2002, Ieer}`, `tree2semi_rel*`, `semi_rel2reldict`, `extract_rels`, `rtuple`, `clause`, `class_abbrev`, `expand_ne_class`, `list2sym` | `ChunkTree`·`Tree`·`IeerDocument` 통합 관계 추출, 오프셋 0 고정 선형 `BoundedRegex` 매칭(CWE-1333 방어), `rtuple`/`clause` 단일 인용부호 제어 문자 이스케이프 |
| `sem::skolemize` · `sem::hole` · `sem::lfg` | `skolem_function`, `skolemize`, `skolemize_with_max_nodes`, `to_cnf`, `Constraint`, `HoleSemantics`, `hole_readings*`, `FStructValue`, `FStructure` | 순수 1차 술어 스콜렘화 및 CNF 변환, Hole Semantics 제약 기반 미명세 영역 플러깅(`max_cooper_readings` 상한), 의존 구문 그래프 기반 LFG `FStructure` 변환 |
| `inference` (`api`, `tableau`, `resolution`, `discourse`, `nonmonotonic`, `DQ-145`~`DQ-147`) | `Prover`, `ModelBuilder`, `TableauProver`, `Clause`, `clausify`, `most_general_unification`, `ResolutionProver`, `Reading`, `ReadingCommand`, `CfgReadingCommand`, `DrtGlueReadingCommand`, `DiscourseTester`, `load_fol`, `get_domain`, `ClosedDomainProver`, `UniqueNamesProver`, `ClosedWorldProver` | 명시적 힙 스택 비재귀 `TableauProver`(스택 오버플로 원천 제거 및 깊이·스텝 상한), Issue #2699 건전성 가드·절 수 상한 `ResolutionProver`, `DiscourseTester`(A안: `model_builder: None` 시 주입 `Arc<dyn Prover>` 모순 증명 폴백, `Some(mb)` 시 모델 구축 우선), 비단조 공리 확장 래퍼 3종(`Prover9` 미의존 `Arc<dyn Prover>` 위임) |

- **원본 순환 군집 1(`data ↔ grammar ↔ sem ↔ parse`)의 마지막 축(`sem ↔ parse`) 완전 해체 실증 (`F-1`, `DQ-138`~`DQ-149`)**: 0계층 `nltk-resf-infra`의 `DataFinder`/`ResourceDecoder`, 1계층 `nltk-resf-core`의 순수 `logic`/`featstruct`/`grammar`/`tree`/`dependency`, 5계층 `nltk-resf-parse`의 `FeatureParserI`/`InstantiateVarsChart`/`ChunkTree`/`IeerDocument`, 그리고 6계층 `nltk-resf-semantics`의 의미 평가·DRT·글루·관계 추출·추론 엔진이 단방향 DAG(`nltk-resf -> nltk-resf-semantics -> {nltk-resf-parse, nltk-resf-corpus, nltk-resf-text, nltk-resf-core, nltk-resf-infra}`)로 정렬됨으로써 원본 Python NLTK 3대 순환 군집 전체의 해체가 완료·실증되었습니다.
- **최상위 `nltk-resf` 파사드 확장 및 `nltk_resf::sem::logic` 연속성 보존 (`F-1`, `DQ-148`, `rej:wildcard-reexport`)**: `src/lib.rs`에 기존 `nltk_resf::sem::logic` 하위 경로와 재노출을 그대로 보존하면서 `nltk_resf::sem`에 10개 하위 모듈군(`evaluate`, `cooper_storage`, `util`, `drt`, `linearlogic`, `glue`, `relextract`, `skolemize`, `hole`, `lfg`)과 평탄 기호(`HoleSemantics`, `FStructure` 포함)를 명시적 `pub use`로 확장하고, 신규 `nltk_resf::inference`(`api`, `tableau`, `resolution`, `discourse`, `nonmonotonic`)를 개설했습니다. 루트(`nltk_resf::*`)에는 기존 131종과 이름 충돌 0건인 `semantics-1` 대표 편의 기호 14종(`Assignment`, `CooperStore`, `DRS`, `DiscourseTester`, `DrtExpression`, `DrtGlue`, `Glue`, `Model`, `ModelBuilder`, `Prover`, `ResolutionProver`, `TableauProver`, `Valuation`, `read_valuation`)을 추가하여 누계 **145종**(이름 충돌 0건, 와일드카드 0건)을 구성했습니다.
- **범위 밖 및 이연 경계 (`DQ-141`~`DQ-147`, `O-1`, `rej:pickle-deserialization`, `rej:gui-and-plotting`)**: 외부 정리 증명기·모델 생성기 바이너리 래퍼(`Prover9`, `Mace4`, `Boxer`)는 `O-1`, `chat80.py`·`storage.fcfg`/`bindop.fcfg`(`FeatureValueConcat` 의존)는 동결된 `core-2` 범위 밖, 피클 역직렬화 및 GUI/플롯은 영구 기각으로 유지합니다.

### 3.10 7계층 `nltk-resf-cli` 순수 안전 Rust CLI 및 최종 최상위 파사드 통합 (`semantics-2` 완료 · `docs-1` 개명 · `docs-2` 문서화 완성, `DQ-150`~`DQ-158`, `DQ-164`)

`crates/nltk-cli`는 루트 워크스페이스의 10번째 멤버(`nltk-resf-cli`)로 편성되어 `nltk-resf-cli -> nltk-resf (features = ["http"]) -> ... -> nltk-resf-infra` 단방향 DAG를 완성합니다. CLI 인자 파싱용 외부 크레이트를 0건 도입(`DQ-152`)하고 `lib.rs`와 `main.rs` 양쪽에 `#![deny(unsafe_code)]`와 `[lints] workspace = true`를 적용합니다.

| 구성 요소 | 주요 공개 기호·기능 | 책임 및 안전 경계 |
|---|---|---|
| `nltk_resf_infra::http` (`#[cfg(feature = "http")]`, 비공개) | `HttpClientTransport`, `HttpTransportConfig`, `DEFAULT_CONNECT_TIMEOUT`(30s), `DEFAULT_READ_TIMEOUT`(120s), `DEFAULT_MAX_REDIRECTS`(5), `DEFAULT_USER_AGENT`(`nltk-resf/<version>`) | `ureq = { version = "3", default-features = false, features = ["rustls"] }` 완전 격리, 기본 `allow_http = false`, 수동 리다이렉트 루프(HTTPS→HTTP 다운그레이드 및 `file://` 등 비네트워크 스킴 우회 차단), `max_bytes + 1` 스트리밍 판독 상한, 외부 에러 비노출 변환, 로컬 루프백(`127.0.0.1:0`) 단위 검증 |
| `nltk-resf-cli` (`lib.rs` + 얇은 `main.rs`, 바이너리 `nltk-resf`) | `CliExitCode`(`Success = 0`, `RuntimeError = 1`, `UsageError = 2`), `CliCommand`, `DownloadArgs`, `TokenizeMode`(5종), `TokenizeArgs`, `parse_args`, `requests_allow_http`, `run_cli` | 순수 `std::env::args` 파서, `nltk-resf download` (`-d`/`--dir`, `-u`/`--url`, `-q`/`--quiet`, `-f`/`--force`, `-e`/`--exit-on-error`/`--halt-on-error`, `--list`, `--status`, `--allow-http`), `nltk-resf tokenize` (`-l`/`--language` [`en`→`english`], `-t`/`--tokenizer`, `-p`/`--preserve-line`/`--no-preserve-line`, `-d`/`--delimiter`, `--data-dir`, 파일/stdin UTF-8 엄격 검증), `--help`/`--version`, `MemoryTransport`·메모리 버퍼 기반 오프라인 결정론 테스트 |
| 최상위 `nltk-resf` 파사드 최종 통합 (`src/lib.rs`, `tests/full_pipeline_e2e.rs`) | `[features] default = [], http = ["nltk-resf-infra/http"]`, `#[cfg(feature = "http")]` `nltk_resf::downloader::{HttpClientTransport, HttpTransportConfig, DEFAULT_*}`, 루트 `nltk_resf::download`·`nltk_resf::download_to` | 기본 빌드 루트 편의 기호 **145종**(`http` 활성 시 `download`·`download_to` 포함 **147종**), 최상위 모듈 32개, 이름 충돌 0건·와일드카드 0건·Issue #4044 가림 0건, 0~6계층 전 파이프라인 관통 E2E 및 로컬 루프백 `nltk_resf::download_to` E2E 검증 완료 |

---

## 4. 보안 경계 및 비피클 직렬화 모델

### 4.1 방어 계층 구성

- **파일시스템 샌드박스 (`SafeRoot` / `SafePath`)**: 정규화된 데이터 루트 바깥으로 탈출하는 절대 경로, 드라이브 접두사, `..`, NUL 바이트를 `PathTraversal`로 차단하고, 심볼릭 링크와 끊어진 심볼릭 링크를 통한 루트 이탈을 `SymlinkEscape`로 차단합니다.
- **아카이브 추출 및 읽기 전용 조회 보안 (`ArchiveLimits` + `validate_archive_member_path` / `validate_archive_member_path_readonly`)**: 공백 전용 이름, ASCII 제어 문자, 역슬래시, 선행 `/`, `..`, 후행 `.`/공백, Windows 예약 장치명, 심볼릭 링크 엔트리, 대소문자 충돌, 소유 패키지 최상위 디렉토리 불일치(교차 패키지 덮어쓰기), 그리고 엔트리 수·단일 크기·누적 크기·압축비 초과를 디스크 기록 전 단계(Phase 1)에서 일괄 거부합니다. 메모리 내 읽기 전용 ZIP 조회·열거 경로에만 분리 적용된 `validate_archive_member_path_readonly`는 실물 `propbank/frames/con.xml` 같은 어휘 파일명의 메모리 읽기를 허용하되, 디스크 압축 해제(`extract_to_safe_root`)와 공개 `validate_archive_member_path`의 Windows 예약 장치명 차단은 그대로 유지합니다.
- **정규식 자원 제한 (`BoundedRegex`)**: 선형 시간 오토마타 기반 엔진 위에 패턴 길이(100,000B), 입력 길이(1 MiB), 컴파일 크기(10 MiB), DFA 캐시 크기(2 MiB) 상한을 강제하여 ReDoS와 메모리 폭증을 차단합니다.
- **비피클 안전 직렬화 (`JsonTagRegistry` + `tabdata`)**: 임의 코드 실행 위험이 있는 Python `pickle` 역직렬화를 `rej:pickle-deserialization`에 따라 영구 배제하고, `.pickle`/`.pkl` 확장자 요청을 디스크 접근 이전에 차단합니다. 모델 직렬화는 화이트리스트 기반 `"!<tag>"` JSON(`JsonTagRegistry`, 중첩 깊이 상한 128, 비유한 부동소수점 거부)과 순수 표준 라이브러리 TSV(`tabdata`)로 대체합니다.
- **안전 XML 및 무결성 검증 (`nltk_resf_infra::xml` + `checksum.rs` + `Downloader`)**: `index.xml`, `XMLCorpusReader`, `FrameNetCorpusReader`, `SemcorCorpusReader` 등 기본 XML 해석 시 모든 `<!DOCTYPE`·`<!ENTITY`·`<!ELEMENT`·`<!ATTLIST`·비표준 엔티티 참조·크기(8 MiB)·깊이(32) 초과를 `SecurityErrorKind::UnsafeXml`로 차단합니다. `PropBank`·`VerbNet`·`NomBank` 3종에만 적용되는 `XmlParseConfig::allow_external_doctype = true` opt-in에서도 내부 서브셋 `[...]`·`<!ENTITY`·`<!ELEMENT`·`<!ATTLIST`·커스텀 엔티티는 무조건 차단하고 외부 I/O 없이 순수 프로로그 외부 DTD 이름 선언만 건너뜁니다. 패키지 설치는 HTTPS 기본 정책, 응답 크기 상한(128 MiB), SHA-256 우선(미존재 시 MD5 폴백) 무결성 검증을 모두 통과해야 진행됩니다.
- **2계층 텍스트 처리 자원·복잡도 상한 (`nltk-resf-text`)**: 토큰화(1 MiB, S-표현식 깊이 256, 음절화 4096자, Punkt 언어명 64B), 어간 추출(`DEFAULT_MAX_STEM_TOKEN_LEN = 4096`, `Lancaster` 1000자·256회 순환 방어, `Cistem` 선형 스캐너), 평가 지표(`DEFAULT_MAX_EDIT_DISTANCE_LEN = 2000`, `CustomDistance::load` `SafeRoot` 격리, 스파스 O(n) `ConfusionMatrix`, `MAX_AGREEMENT_LABELS = 10_000`, `MAX_GHD_INPUT_LEN = 10_000`, `MAX_APPROXRAND_SHUFFLES = 1_000_000`), 연어 탐색(`MAX_COLLOCATION_WINDOW_SIZE = 1024`) 전 구간에서 CWE-22/369/407/674/770 방어 상한을 명시적 상수로 집행합니다.
- **3계층 코퍼스·어휘 자원·샌드박스 상한 (`nltk-resf-corpus`)**: `CorpusLimits`(단일 파일 64 MiB, 파일 수 20,000, 단일 라인 1 MiB, XML 8 MiB/깊이 32, ZIP 엔트리 20,000)와 `WordNetLimits`(닫힘 깊이 256, 경로 10,000, `morphy` 입력 256자), WordNet 관계 그래프 방문 집합 순환 방어, `list_dir_files` 탈출 심볼릭 링크 격리 및 직접 접근 시 `SymlinkEscape` 차단, `validate_relative_fileid` 및 `FrameNet` 온디맨드 CWE-22/59 경로 탈출 차단, `BoundedRegex` 기반 `FileIdSpec`/`CategorySource`/조회 필터, 선형 `TreebankTagged` 문장 분할, CoNLL·CMUDict·`SentiWordNet`(`[0.0, 1.0]`·유한성)·`NomBank`(CWE-248) 손상 행 `Domain` 오류 전파를 일관되게 집행합니다.
- **4계층 NLP 자원·수치·직렬화 상한 (`nltk-resf-nlp`)**: `NlpLimits` 21종 상한(`max_iterations = 10_000`, `max_features = 1_000_000`, `max_labels = 10_000`, `max_tree_depth = 256`, `max_clusters = 10_000`, `max_vectors = 100_000`, `max_vector_dim = 4_096`, `max_ngram_order = 16`, `max_generate_tokens = 10_000`, `max_distinct_ngrams = 10_000_000`, `max_rules = 10_000`, `max_templates = 10_000`, `max_tag_sentence_len = 10_000`, `max_backoff_depth = 64`, `max_hmm_states = 4_096`, `max_tnt_beam = 100_000`, `max_alignment_sent_len = 2_000`, `max_phrase_len = 256`, `max_decoder_stack_size = 10_000`, `max_concordance_tokens = 1_000_000`, `max_translate_ngrams = 1_000_000`), `FiniteF64` 비유한 실수 생성 시점 차단, `MaxentEncoder`/`MaxentDecoder` 및 `save_maxent_params`/`load_maxent_params`의 CWE-93 11종 구분자 사전 거부·`SafeRoot` 경로/심볼릭 링크 차단·엄격 UTF-8 및 유한 가중치 검증, `TextCat`의 `crubadan_code` GHSA-j5pw 경로 탈출 사전 차단 및 CWE-407 선형 순위 계산, `EMClusterer` 부분 피벗팅 LU 특이/비양정치 공분산 차단, `NgramCounter` CVE-2026-12928 고유 N-gram 상한 삽입 전 검증, `RegexpTagger` 시작 앵커 `BoundedRegex` ReDoS 방어, `TagsetMapping` 및 `PerceptronTagger` 단일 세그먼트 경로 탈출 사전 차단(CWE-22)·`SafeRoot` 저장 격리(CWE-59)·비피클 JSON 깊이·유한 가중치 검증, VADER CWE-407 `first_index` 선형 색인, `AlignedSent::to_dot` CWE-116 이스케이프·NUL 거부, `phrase_extraction` CVE-2026-12870 기본 상한 256, `meteor_score` CVE-2026-12929 선형 역색인, `TokenSearcher`/`TextTilingTokenizer`/`NISTTokenizer` `BoundedRegex` ReDoS 방어 및 `DataFinder` 격리, `TextCollection::tf` 빈 문서 `InvalidArgument` 차단을 일관되게 집행합니다.
- **5계층 청킹·구문 분석 자원·보안 상한 (`nltk-resf-parse`)**: `ParseLimits` 12종 상한(`max_tokens = 1_000`, `max_edges = 100_000`, `max_parses = 10_000`, `max_parse_depth = 256`, `max_steps = 1_000_000`, `max_chunk_loops = 64`, `max_beam_size = 100_000`, CVE-2026-12886 방어 `max_parse_tree_nodes = 1_000_000`, `max_unify_steps = 100_000`, `max_ccg_cat_depth = 256`, `max_tgrep_pattern_len = 100_000`, `max_tgrep_depth = 50`)과 `DEFAULT_MAX_CCG_CAT_LEN = 100_000`·`DEFAULT_PROJECTIVE_MAX_TOKENS = 500`, `RegexpParser`·`ChunkString` lookaround 제거 선형 세그먼트 + `BoundedRegex`(CWE-1333 ReDoS 차단), `ieerstr2tree` 선형 스캔(CWE-407), `NEChunkParser` 비피클 `maxent_ne_chunker_tab` 전용 로딩 및 `SafeRoot` 격리 `save_params`, 비재귀 `RecursiveDescentParser`(좌재귀 차단) 및 `ShiftReduceParser`(단항 순환 차단), `Chart`/`FeatureChart`/`CCGChart` 순환 단항 방문 차단·노드 예산 집행 및 `Chart::dot_digraph` CWE-116 이스케이프·NUL 거부, `FeatureChart` 단일화 스텝·에지 상한 및 `InstantiateVarsChart` 결정론 변수 인스턴스화, `ViterbiParser` `log2` 확률 누적·`strict >` 단항 순환 종료·언더플로 `0.0` 포화, `pchart` 5종 `beam_size`/`max_beam_size` 검증 및 결정론 정렬, `NonprojectiveDependencyParser` 다중 루트 빈 결과·순환 필터링·스텝/파스 상한, `TransitionParser` 첫 `:` 분리·루트 `0` `left_arc` 차단·비피클 `save_to_root`/`load_from_finder`(`.pickle`/`.pkl` 거부), `CCGLexicon` 선형 시간 ReDoS 방어 및 `Expression::simplify_with_config` 상한, `tgrep` 패턴 길이·깊이 상한 및 `/regex/` `BoundedRegex` 크기·복잡도 초과 `SecurityViolation` 차단, `load_parser*` `.pickle` 사전 차단, `taggedsent*_to_conll` CWE-93 제어·구분 문자 차단을 일관되게 집행합니다.
- **6계층 의미론·추론 자원·보안 상한 (`nltk-resf-semantics`)**: `SemanticsLimits` 8종 기본 상한(`max_eval_domain_size = 1_000`, `max_drs_depth = 200`, `max_cooper_readings = 10_000`, `max_glue_premises = 64`, `max_prover_depth = 200`, `max_prover_steps = 100_000`, `max_clauses = 10_000`, `max_agenda_size = 10_000`) 및 보안 패치 패리티 상한 3종(CVE-2026-12840 방어 `max_satisfy_operations = 1_000_000`, CVE-2026-12890 방어 `max_valuation_tuple_len = 1_024`, CVE-2026-12873 방어 `max_anaphora_operations = 1_000_000`), GHSA-8mgp-746c-j5xp 방어 3계층 `read_sents_str`/`read_sents_from_root(&SafeRoot, ...)`/`read_sents_with_finder(&DataFinder, ...)`, `ValuationDecoder` 엄격 UTF-8 및 `.pickle` 사전 차단, `relextract` 오프셋 0 고정 선형 `BoundedRegex`(CWE-1333) 및 제어 문자 이스케이프, 명시적 힙 스택 비재귀 `TableauProver`(스택 오버플로 원천 차단), `ResolutionProver` Issue #2699 건전성 가드·절 수 상한, `DiscourseTester` 비재귀·경계 증명 폴백을 일관되게 집행합니다.

### 4.2 `SecurityErrorKind` 7종 방어 계약

| `SecurityErrorKind` 변형 | 도입 근거 | 차단 대상 위협 |
|---|---|---|
| `PathTraversal` | `DQ-8`, `DQ-12`, `DQ-20` | 절대 경로, `..`, NUL, 역슬래시, 퍼센트 인코딩 탈출(`%2f`, `%2e%2e`), 등록 루트 외부 `file:` 접근 |
| `SymlinkEscape` | `DQ-8`, `DQ-12` | 심볼릭 링크 및 끊어진 심볼릭 링크를 이용한 `SafeRoot` 이탈 |
| `InvalidArchiveEntry` | `DQ-8`, `DQ-12`, `DQ-21`, `DQ-24` | Zip Slip, Windows 예약 장치명, 제어 문자, 압축 폭탄, 엔트리 수 초과, 교차 패키지 덮어쓰기 |
| `RegexComplexityExceeded` | `DQ-8`, `DQ-13` | 정규식 패턴 길이 초과, 컴파일·DFA 크기 한도 초과 |
| `RegexInputTooLarge` | `DQ-8`, `DQ-13` | `BoundedRegex` 대상 입력 바이트 상한 초과 |
| `UnsafeDeserialization` | `DQ-19`, `rej:pickle-deserialization` | `.pickle`, `.pkl` 및 `.gz` 래핑 피클 리소스 적재 시도 |
| `UnsafeXml` | `DQ-22` | XXE, `<!DOCTYPE`, `<!ENTITY`, `<!ELEMENT`, `<!ATTLIST`, 외부·사용자 엔티티 참조, XML 크기·깊이 초과 |

---

## 5. 거버넌스, 품질 게이트, 외부 의존성 격리 현황

### 5.1 결정 원장 5종 레지스터, 공개 문서 레이아웃 및 자동 검증 (`DQ-4`, `DQ-6`, `DQ-152`, `DQ-156`~`DQ-172`)

설계 결정의 정본은 `docs/decisions/` 아래 5종 JSON 레지스터(`invariants.json`, `decisions.json`, `deferred.json`, `rejected.json`, `glossary.json`)와 규약 문서 `docs/decisions/SPEC.md`가 보관하며, 현재 총 **182건**(`F-1`~`F-3`, `DQ-1`~`DQ-172`, `O-1`~`O-2` 살아 있음 및 `O-3` 닫힘/소비, 기각 4종, `glossary` 0건 — `release-1` 결정 범위 `DQ-169`~`DQ-172`, `release-1` 공식 종결·동결 완료 및 `release-2` 진입 대기, **`미전사분: 0`**)이 등재되어 있습니다. 모든 프로덕션 구현은 대응하는 `// DD:<ID> — <one-line English summary>` 주석(현재 `xtask` 스캔 범위 **1,247건** 검증 및 `benches/pipeline_bench.rs` `// DD:DQ-171` 1건, 공개 문서 내부 표지 누출 **0건**, 프로덕션 `Unimplemented` 인용 **0건**, 기본 무의존성 단위·통합 **88건** + Doc-test **19건** = **107건**, 전체 워크스페이스 단위·통합 **308건** + Doc-test **66건** = 총 **374건** 통과, 릴리스 테스트 **374건** 통과)으로 원장과 연결되며, 사용자 노출 에러 문자열(`Display`) 및 공개 문서(`//!`, `///`, 공개 마크다운 9개, GitHub Actions 워크플로 2종)에는 내부 원장 표지를 혼입하지 않습니다.

- **공개 문서 vs 내부 거버넌스 문서 레이아웃 (`DQ-159`, `DQ-164`~`DQ-168`)**:
  - **공개 영문 문서**: 루트 `README.md`(고정 9절 176줄, 단일 `flat` 배지 5개, `Verification Matrix and Community Contributions` 포함), 배포 대상 하위 8개 크레이트 4단 경량 `crates/nltk-{infra,core,text,corpus,nlp,parse,semantics,cli}/README.md`(`xtask` 제외), 단일 루트 Apache License Version 2.0 `LICENSE`(하위 사본 0건), 그리고 전 공개 9개 라이브러리 크레이트 `#![warn(missing_docs)]` 영문 Rustdoc 및 실행 가능 Doc-test 66건(실행 60건 + `no_run` 6건, `ignore` 0건). 별도 `docs/guides/`·`docs/reference/`·`CHANGELOG.md`는 두지 않습니다.
  - **내부 한국어 거버넌스 정본**: `docs/architecture.md`(본 문서), `docs/decisions/`, `GEMINI.md`, `.agents/rules/`.

### 5.2 `cargo xtask ci` 6단계 양방향 피처 품질 게이트 (`DQ-6`, `DQ-152`, `DQ-155`, `DQ-158`~`DQ-172`)

로컬 검증 환경(RAM 7.4 GiB)에서는 대량 Doc-test 병렬 컴파일 시 메모리 초과를 방지하기 위해 `CARGO_BUILD_JOBS=4 cargo xtask ci` 실행을 기본 권장합니다.

| 단계 | 실행 명령 | 검증 항목 |
|---|---|---|
| 1/6 | `cargo fmt --all -- --check` | 워크스페이스 전역 코드 포매팅 일관성(`benches/pipeline_bench.rs` 포함) |
| 2/6a · 2/6b | `cargo clippy -p nltk-resf-infra -p nltk-resf --all-targets -- -D warnings` → `cargo clippy --workspace --all-targets -- -D warnings` | 기본 무의존성(`http` 꺼짐)과 전체 워크스페이스(`nltk-resf-cli`·`http` 켜짐) 양방향 정적 분석 경고 0건(`benches/pipeline_bench.rs` 포함), `[workspace.lints.rust] deprecated = "deny"` 및 배포 대상 9개 공개 크레이트 전원 `#![warn(missing_docs)]` 집행 |
| 3/6a · 3/6b | `cargo test -p nltk-resf-infra -p nltk-resf` → `cargo test --workspace` | 기본 무의존성 단위·통합 테스트(88건)와 전체 워크스페이스 단위·통합·로컬 루프백 테스트(308건) 전원 통과 |
| 4/6a · 4/6b | `cargo test --doc -p nltk-resf-infra -p nltk-resf` → `cargo test --doc --workspace` | 기본 무의존성 Doc-test(19건: `nltk_resf` 8 + `nltk_resf_infra` 11)와 전체 워크스페이스 Doc-test(66건: 배포 대상 9개 라이브러리 타깃 전원 `0 tests` 해소, 실행 60 + `no_run` 6, `ignore` 0) 전원 통과 |
| 5/6a · 5/6b | `RUSTDOCFLAGS="-D warnings" cargo doc -p nltk-resf-infra -p nltk-resf --no-deps` → `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` | 기본 및 전체 워크스페이스 공개 API 문서화, `[workspace.lints.rustdoc] broken_intra_doc_links = "deny"`, 누락 문서 경고 0건 검증 |
| 6/6a · 6/6b | `cargo xtask check-ledger` → `cargo tree -p nltk-resf-infra -e normal` & `cargo tree -p nltk-resf -e normal` | 원장 5종 스키마(182건), `DD:` 표지 실존(1,247건) 및 `Display` 미혼입, 공개 문서 주석(`//!`, `///`)·공개 마크다운 9개 내부 표지 누출 0건, 프로덕션 금지 패턴·`unsafe` 0건, 모든 크레이트 루트 `#![deny(unsafe_code)]`, 파사드 와일드카드·`Unimplemented` 인용·잔여 `ENTRY_CARD_*.json` 0건, 그리고 기본 무의존성 빌드 의존성 트리의 `ureq`·`rustls` 0건 격리 검증 |

### 5.3 외부 CI 워크플로, 실물 `nltk_data` 분리 패리티 및 순수 안전 Rust 벤치마크 하네스 (`DQ-169`~`DQ-172`)

- **오프라인 3축 외부 CI (`.github/workflows/ci.yml`, `DQ-169`)**: 외부 네트워크에 의존하지 않는 결정론적 CI 게이트로 `push(main)`·`pull_request(main)`·`workflow_dispatch` 트리거, `permissions: contents: read`, `concurrency` 그룹(`main` 푸시 외 진행 중 실행 취소)을 강제합니다.
  - `linux-ci` (`ubuntu-latest`, `stable` + `rustfmt`/`clippy`): `cargo xtask ci` 6단계 전체와 `cargo test --workspace --release`를 실행합니다.
  - `cross-os` (`windows-latest`, `macos-latest`, `stable`): 기본 무의존성(`-p nltk-resf-infra -p nltk-resf`)과 전체 워크스페이스(`--workspace`)의 단위·통합 테스트 및 Doc-test를 양방향 실행합니다.
  - `msrv` (`ubuntu-latest`, `dtolnay/rust-toolchain@1.89.0` 고정): `Cargo.lock` 전이 의존성 실측 최대 MSRV(`zip 9.9.0` 요구 `1.89`, 기본 빌드·전체 워크스페이스 공통)에서 `cargo check --workspace --all-targets`와 `cargo test -p nltk-resf-infra -p nltk-resf`를 검증합니다.
- **실물 `nltk_data` 분리 재현 전략 (`.github/workflows/nltk-data-parity.yml` 및 조건부 테스트 보강, `DQ-170`)**:
  - 업스트림 네트워크 장애가 기본 PR·푸시 CI를 깨뜨리지 않도록 `workflow_dispatch` 및 주 1회 `schedule` (`0 3 * * 0`, `permissions: contents: read`) 별도 워크플로로 분리했습니다.
  - Python NLTK 없이 워크스페이스 자체 `nltk-resf-cli`(`cargo run --release -p nltk-resf-cli -- download --halt-on-error <43종> -d "$RUNNER_TEMP/nltk_data"`)로 기본 `ArchiveLimits`(256 MiB / 10,000 엔트리)와 호환되는 실물 패키지 **43종(압축 152.73 MiB)**을 내려받아 `actions/cache`(워크플로 파일 해시 키)에 캐싱한 뒤 `NLTK_DATA="$RUNNER_TEMP/nltk_data" cargo test --workspace`를 실행합니다. `framenet_v17`(815.42 MiB 비압축·10,000 엔트리 초과, `unzip=1`)은 프로덕션 기본 보안 상한을 유지하기 위해 외부 CI 다운로드에서 제외합니다(합성 FrameNet 테스트는 항상 실행).
  - 프로덕션 비테스트 코드를 0바이트 무변경으로 유지하면서 실물 `nltk_data` 조건부 테스트 **15개 파일·22개 함수** 전량의 테스트 헬퍼를 `std::env::var_os("NLTK_DATA")` + `std::env::split_paths` 우선 탐색 → 기존 형제 경로(`../nltk-original/nltk_data/packages`) 폴백으로 보강하고, 다중 코퍼스 테스트의 개별 패키지 블록에 `finder.find(...)` 존재 가드를 적용했습니다.
- **순수 안전 Rust 8종 파이프라인 벤치마크 하네스 (`benches/pipeline_bench.rs`, `DQ-171`)**:
  - 루트 `Cargo.toml`에 `[[bench]] name = "pipeline_bench", harness = false`만 추가하여 신규 외부 크레이트 0건과 `Cargo.lock` 동결을 유지했습니다. 최상단에 `#![deny(unsafe_code)]`를 선언하고 `std::time::Instant`·`std::hint::black_box`·Linux `/proc/self/status` `VmHWM`(비-Linux `N/A`)만으로 0~6계층 대표 8종 파이프라인(`core`, `text` 토큰화, `text` Punkt 학습·분절, `text` 어간·편집거리, `corpus` ZIP·WordNet, `nlp`, `parse`, `semantics`)을 오프라인 합성 입력으로 결정론적 측정합니다.
  - 로컬 WSL2(Fedora 42 x86_64, RAM 7.4 GiB) `CARGO_BUILD_JOBS=4 cargo bench --bench pipeline_bench` 참고 기준선 실측 결과, 피크 메모리 **`VmHWM` 86.42 MiB (88,492 KiB)**(임계 2,048 MiB), 최대 단위 평균 지연 **0.0786 ms**(`7_parse_all_engines`, 임계 100 ms), 릴리스 오류·패닉 **0건**으로 3대 최적화 분기 기준을 모두 통과해 별도 최적화 페이즈 분기가 미발화되었습니다. 후속 `release-2`의 루트 `Cargo.toml` `exclude` 목록에 `"/.github"`과 `"/benches"`를 포함해 `crates.io` 타르볼에서 격리합니다.

### 5.4 최종 승인 외부 의존성 격리 현황 (`F-2`, `DQ-5`, `DQ-13`, `DQ-16`, `DQ-21`, `DQ-28`, `DQ-41`, `DQ-51`, `DQ-60`, `DQ-71`, `DQ-83`, `DQ-93`, `DQ-102`, `DQ-112`, `DQ-122`, `DQ-130`, `DQ-139`, `DQ-150`, `DQ-152`, `DQ-158`, `DQ-166`, `DQ-168`, `DQ-171`, `DQ-172`)

`core`~`semantics-1` 전 구간에서 외부 크레이트 4종을 유지한 뒤, `semantics-2`에서 조건부 이연 `O-3` 소비를 위해 비동기 런타임 없는 순수 동기 HTTP·TLS 클라이언트 `ureq` 1종만 선택적 `http` 피처 전용으로 추가 승인했습니다(`crates/nltk-cli`는 순수 `std::env::args` 파서로 신규 외부 크레이트 0건, `docs-1`·`docs-2`·`release-1` 역시 신규 외부 크레이트 0건이며 `release-1`의 벤치마크 하네스에서도 외부 벤치마크 크레이트를 도입하지 않고 `Cargo.lock`을 0바이트 무수정으로 유지했습니다). 핵심 라이브러리 기본 빌드(`default = []`)는 기존 4종만으로 무의존성 빌드를 유지하며, 워크스페이스 전체 승인 외부 크레이트는 아래 **5종**으로 완결됩니다.

| 외부 크레이트 | 선언 위치 및 설정 | 소비 모듈 | 공개 API 격리 방식 |
|---|---|---|---|
| `regex` | `regex = "1"` | `nltk_resf_infra::redos`, `xtask` | `BoundedRegex` 및 `NltkError::Regex`·`SecurityViolation` 뒤로 완전 격리 |
| `serde` | `serde = { version = "1", features = ["derive"] }` | `nltk-resf-infra` 내부, `xtask` | 공개 API 미노출 |
| `serde_json` | `serde_json = "1"` | `nltk_resf_infra::jsontags` 내부, `xtask` | 자체 결정론적 `JsonValue`와 `NltkError::Serialization` 뒤로 완전 격리 |
| `zip` | `zip = { version = "9", default-features = false, features = ["deflate-flate2-zlib-rs"] }` | `nltk_resf_infra::archive` (비공개 단일 모듈) | `ArchiveLimits`와 `NltkError` 뒤로 완전 격리(`zopfli` 등 고압축 인코더 및 불필요 포맷 배제) |
| `ureq` (선택적 `http` 피처 전용) | `ureq = { version = "3", default-features = false, features = ["rustls"] }` | `nltk_resf_infra::http` (비공개 단일 모듈, `#[cfg(feature = "http")]`) | 기본 빌드(`default = []`) 미포함(`cargo tree` 0건 기계 검증). `HttpTransport` 트레이트·`HttpClientTransport`·`HttpTransportConfig`·`NltkError` 뒤로 완전 격리(`tokio` 등 비동기 런타임 0건) |

### 5.5 조건부 이연 경계 처분 현황 및 향후 확장 경로 (`O-1`~`O-3`, `DQ-150`, `DQ-156`, `DQ-158`)

- **`O-3` (`닫힘 / 소비` — `semantics-2` 완료)**: 순수 동기 HTTP·TLS 클라이언트 `ureq`를 5번째 승인 외부 크레이트로 선정하고 `nltk-resf-infra`의 선택적 `http` 피처와 비공개 `http.rs` 어댑터에 연결해 `HttpClientTransport`, `nltk_resf::download`/`nltk_resf::download_to`, `crates/nltk-cli`의 `nltk-resf download`까지 소비 완료했습니다. `OfflineTransport`의 `O-3` 미구현 스텁을 `NltkError::Domain`으로 전환해 프로덕션 `Unimplemented` 인용 **0건**을 달성했습니다.
- **`O-1` (`살아 있음` — 향후 선택적 어댑터 확장 경로)**: 외부 바이너리 및 JVM 서브프로세스 래퍼(Stanford NLP, MaltParser, Weka, MEGAM, TADM, Prover9/Mace4, Boxer, Senna, Hunpos, Graphviz 등)는 Arc 1~7 순수 Rust 코어 워크스페이스 바깥에 별도 선택적 어댑터 크레이트(`nltk-external-*`)로 분리하여 1계층~6계층의 트레이트(`ParserI`, `TaggerI`, `ClassifierI`, `Prover`, `ModelBuilder`)를 단방향 구현하는 경로로 확장할 수 있습니다.
- **`O-2` (`살아 있음` — 향후 선택적 생태계 브리지 확장 경로)**: 주변 유틸리티(`nltk.toolbox`, `nltk.chat`, `nltk.misc`)와 외부 ML·과학 계산 브리지(원본 `scikit-learn`, `scipy`, `gensim`, `numpy` `metrics::aline` 대응)는 필요 시 핵심 0~6계층의 무의존성 계약을 훼손하지 않는 별도 opt-in 크레이트나 피처로 분리해 기존 트레이트 경계 위에 결합할 수 있습니다.
