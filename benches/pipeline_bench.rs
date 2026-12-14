//! Pure safe Rust release benchmark harness across layers 0 through 6.
//!
//! Measures eight deterministic offline pipelines using only the Rust standard library
//! (`std::time::Instant` and `std::hint::black_box`) with zero external benchmark crates.

#![deny(unsafe_code)]

// DD:DQ-171 — Pure safe Rust 8-pipeline benchmark harness with Instant, black_box, and Linux VmHWM.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use nltk_resf::ccg::{CCGChartParser, CCGLexicon, DefaultRuleSet};
use nltk_resf::chunk::{ChunkParserI, RegexpParser};
use nltk_resf::classify::{ClassifierI, FeatureValue, NaiveBayesClassifier};
use nltk_resf::corpus::reader::{CorpusRoot, FileIdSpec, PlaintextCorpusReader};
use nltk_resf::corpus::wordnet::WordNetCorpusReader;
use nltk_resf::grammar::{CFG, PCFG};
use nltk_resf::inference::{Prover, ResolutionProver, TableauProver};
use nltk_resf::lm::{KneserNeyInterpolated, LanguageModel, padded_everygram_pipeline};
use nltk_resf::metrics::edit_distance;
use nltk_resf::parse::{
    DependencyGraph, EarleyChartParser, ParserI, ProbabilisticParserI, ViterbiParser,
};
use nltk_resf::probability::{FreqDist, ProbDistI, SimpleGoodTuringProbDist};
use nltk_resf::sem::drt::DrtExpression;
use nltk_resf::sem::evaluate::{Assignment, EvalValue, Model, read_valuation};
use nltk_resf::sem::logic::Expression;
use nltk_resf::sentiment::SentimentIntensityAnalyzer;
use nltk_resf::stem::{PorterStemmer, SnowballLanguage, SnowballStemmer, StemmerI};
use nltk_resf::tag::{PerceptronTagger, PerceptronTrainConfig, TaggedToken};
use nltk_resf::tgrep::tgrep_nodes;
use nltk_resf::tokenize::{
    NLTKWordTokenizer, PunktSentenceTokenizer, TokenizerI, TreebankWordTokenizer, TweetTokenizer,
};
use nltk_resf::tree::Tree;

type BenchResult<T> = std::result::Result<T, Box<dyn Error>>;

struct BenchStats {
    name: &'static str,
    units_per_iter: usize,
    unit_label: &'static str,
    iters: usize,
    min: Duration,
    median: Duration,
    mean: Duration,
    p95: Duration,
    vm_hwm_kib: Option<u64>,
}

impl BenchStats {
    fn ops_per_sec(&self) -> f64 {
        let secs = self.mean.as_secs_f64();
        if secs > 0.0 { 1.0 / secs } else { 0.0 }
    }

    fn units_per_sec(&self) -> f64 {
        let secs = self.mean.as_secs_f64();
        if secs > 0.0 {
            (self.units_per_iter as f64) / secs
        } else {
            0.0
        }
    }

    fn mean_per_unit_ms(&self) -> f64 {
        if self.units_per_iter == 0 {
            return 0.0;
        }
        (self.mean.as_secs_f64() * 1000.0) / (self.units_per_iter as f64)
    }
}

fn measure<F>(
    name: &'static str,
    units_per_iter: usize,
    unit_label: &'static str,
    warmup: usize,
    iters: usize,
    mut body: F,
) -> BenchResult<BenchStats>
where
    F: FnMut() -> BenchResult<usize>,
{
    for _ in 0..warmup {
        let sink = body()?;
        black_box(sink);
    }

    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        let sink = body()?;
        let elapsed = start.elapsed();
        black_box(sink);
        samples.push(elapsed);
    }

    samples.sort_unstable();
    let total_nanos: u128 = samples.iter().map(Duration::as_nanos).sum();
    let mean_nanos = total_nanos / (samples.len().max(1) as u128);
    let min = samples.first().copied().unwrap_or(Duration::ZERO);
    let median = samples
        .get(samples.len() / 2)
        .copied()
        .unwrap_or(Duration::ZERO);
    let p95_idx = ((samples.len() * 95) / 100).min(samples.len().saturating_sub(1));
    let p95 = samples.get(p95_idx).copied().unwrap_or(Duration::ZERO);

    Ok(BenchStats {
        name,
        units_per_iter,
        unit_label,
        iters,
        min,
        median,
        mean: Duration::from_nanos(u64::try_from(mean_nanos).unwrap_or(u64::MAX)),
        p95,
        vm_hwm_kib: read_vm_hwm_kib(),
    })
}

fn format_duration(d: Duration) -> String {
    let us = d.as_secs_f64() * 1_000_000.0;
    if us >= 1_000.0 {
        format!("{:.3} ms", us / 1_000.0)
    } else {
        format!("{us:.1} us")
    }
}

#[cfg(target_os = "linux")]
fn read_vm_hwm_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let token = rest.split_whitespace().next()?;
            return token.parse::<u64>().ok();
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn read_vm_hwm_kib() -> Option<u64> {
    None
}

fn format_vm_hwm(kib: Option<u64>) -> String {
    match kib {
        Some(k) => format!("{:.2} MiB ({k} KiB)", (k as f64) / 1024.0),
        None => "N/A".to_owned(),
    }
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn build_stored_zip(entries: &[(&str, &[u8])]) -> BenchResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut central_dir = Vec::new();

    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())?;
        let size = u32::try_from(data.len())?;
        let offset = u32::try_from(out.len())?;
        let crc = crc32_ieee(data);

        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        central_dir.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&crc.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&name_len.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u32.to_le_bytes());
        central_dir.extend_from_slice(&offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }

    let entry_count = u16::try_from(entries.len())?;
    let cd_offset = u32::try_from(out.len())?;
    let cd_size = u32::try_from(central_dir.len())?;
    out.extend_from_slice(&central_dir);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    Ok(out)
}

/// Guard ensuring temporary synthetic ZIP files are removed even on early return.
struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

// Pipeline 1 (Layer 1 - core): FreqDist, SimpleGoodTuringProbDist, Tree::from_string, DependencyGraph::from_conll.
fn bench_1_core() -> BenchResult<BenchStats> {
    let mut tokens = Vec::with_capacity(2_000);
    // Zipf-like synthetic token distribution across 120 distinct types.
    for i in 0..2_000usize {
        let rank = match i % 20 {
            0..=5 => i % 6,
            6..=11 => 6 + (i % 18),
            12..=15 => 24 + (i % 36),
            _ => 60 + (i % 60),
        };
        tokens.push(format!("tok_{rank:03}"));
    }

    let tree_str = "(S (NP (DT The) (JJ quick) (JJ brown) (NN fox)) (VP (VBZ jumps) (PP (IN over) (NP (DT the) (JJ lazy) (NN dog)))) (. .))";
    let conll_str = concat!(
        "1\tThe\tthe\tDT\tDT\t_\t4\tdet\t_\t_\n",
        "2\tquick\tquick\tJJ\tJJ\t_\t4\tamod\t_\t_\n",
        "3\tbrown\tbrown\tJJ\tJJ\t_\t4\tamod\t_\t_\n",
        "4\tfox\tfox\tNN\tNN\t_\t5\tnsubj\t_\t_\n",
        "5\tjumps\tjump\tVBZ\tVBZ\t_\t0\tROOT\t_\t_\n",
        "6\tover\tover\tIN\tIN\t_\t5\tprep\t_\t_\n",
        "7\tthe\tthe\tDT\tDT\t_\t9\tdet\t_\t_\n",
        "8\tlazy\tlazy\tJJ\tJJ\t_\t9\tamod\t_\t_\n",
        "9\tdog\tdog\tNN\tNN\t_\t6\tpobj\t_\t_\n",
    );

    measure("1_core_prob_tree_dep", 100, "ops", 5, 25, || {
        let fd = FreqDist::from_iter_checked(tokens.iter().cloned())?;
        let sgt = SimpleGoodTuringProbDist::new(fd, None)?;
        let mut acc = 0usize;
        for q in ["tok_000", "tok_010", "tok_050", "tok_119", "unseen_tok"] {
            if sgt.prob(&q.to_owned()) >= 0.0 {
                acc += 1;
            }
        }
        for _ in 0..50 {
            let tree = Tree::from_string(tree_str)?;
            acc += tree.leaves().len();
        }
        for _ in 0..50 {
            let dep = DependencyGraph::from_conll(conll_str)?;
            let dep_tree = dep.to_tree()?;
            acc += dep_tree.leaves().len();
        }
        Ok(acc)
    })
}

// Pipeline 2 (Layer 2 - text tokenize): TreebankWordTokenizer, NLTKWordTokenizer, TweetTokenizer.
fn bench_2_text_tokenize() -> BenchResult<BenchStats> {
    let base_sentences = [
        "Dr. Smith's team didn't finish the U.S. benchmark until 4:30 p.m., however they can't delay it!",
        "On Monday, Mr. Jones purchased 12.5 kg of apples ($24.95) at the downtown market.",
        "Wait... why wouldn't they use https://example.org/docs? @researcher #NLP :D <3",
        "Natural language processing pipelines require deterministic, bounded-memory tokenizers.",
        "She said, \"We'll validate the UTF-8 offsets (café, naïve, 東京) before release.\"",
    ];
    let mut text = String::with_capacity(16_384);
    for _ in 0..20 {
        for s in &base_sentences {
            text.push_str(s);
            text.push('\n');
        }
    }

    let tb = TreebankWordTokenizer::new();
    let nltk_tok = NLTKWordTokenizer::new();
    let tweet = TweetTokenizer::new();

    measure("2_text_tokenize", 300, "sents", 5, 25, || {
        let t1 = tb.tokenize(&text)?;
        let t2 = nltk_tok.tokenize(&text)?;
        let t3 = tweet.tokenize(&text)?;
        Ok(t1.len() + t2.len() + t3.len())
    })
}

// Pipeline 3 (Layer 2 - text Punkt): PunktTrainer unsupervised training + PunktSentenceTokenizer.
fn bench_3_text_punkt() -> BenchResult<BenchStats> {
    let paragraph = concat!(
        "Dr. Alice Johnson met Mr. Robert Chen in the U.S. capital on Tuesday. ",
        "They reviewed Fig. 2 and compared several statistical sentence splitters, e.g. unsupervised models. ",
        "Prof. Maria Garcia noted that abbreviations such as St. and Gov. often confuse naive rules. ",
        "However, the Punkt algorithm learns orthographic and collocation evidence automatically. ",
        "When tested on clean prose, boundary precision remains high across domains. ",
        "Mrs. Taylor confirmed that the corpus contained 120 paragraphs without markup errors. ",
        "Finally, the engineering team archived the parameters in deterministic tab-separated files. ",
    );
    let mut train_text = String::with_capacity(24_000);
    for _ in 0..20 {
        train_text.push_str(paragraph);
        train_text.push('\n');
    }
    let eval_text = paragraph.repeat(7);

    measure("3_text_punkt_train_seg", 50, "sents", 3, 15, || {
        let tokenizer = PunktSentenceTokenizer::train(&train_text)?;
        let sents = tokenizer.tokenize(&eval_text)?;
        Ok(sents.len())
    })
}

// Pipeline 4 (Layer 2 - text stem & edit distance): PorterStemmer, SnowballStemmer(English), edit_distance.
fn bench_4_text_stem_edit() -> BenchResult<BenchStats> {
    let base_words = [
        "caresses",
        "ponies",
        "ties",
        "caress",
        "cats",
        "feed",
        "agreed",
        "plastered",
        "bled",
        "motoring",
        "sing",
        "conflated",
        "troubled",
        "sized",
        "hopping",
        "tanned",
        "falling",
        "hissing",
        "fizzed",
        "failing",
        "filing",
        "relational",
        "conditional",
        "rational",
        "valenci",
        "hesitanci",
        "digitizer",
        "conformabli",
        "radicalli",
        "differentli",
        "vileli",
        "analogousli",
        "vietnamization",
        "predication",
        "operator",
        "feudalism",
        "decisiveness",
        "hopefulness",
        "callousness",
        "formaliti",
        "sensitiviti",
        "sensibiliti",
        "triplicate",
        "formative",
        "formalize",
        "electriciti",
        "electrical",
        "hopeful",
        "goodness",
        "revival",
    ];
    let words: Vec<&str> = (0..500).map(|i| base_words[i % base_words.len()]).collect();
    let pairs: Vec<(&str, &str)> = (0..200)
        .map(|i| {
            (
                base_words[i % base_words.len()],
                base_words[(i * 7 + 3) % base_words.len()],
            )
        })
        .collect();

    let porter = PorterStemmer::new();
    let snowball = SnowballStemmer::new(SnowballLanguage::English);

    measure("4_text_stem_edit_dist", 1_200, "ops", 5, 25, || {
        let mut acc = 0usize;
        for &w in &words {
            acc += porter.stem(w)?.len();
            acc += snowball.stem(w)?.len();
        }
        for &(a, b) in &pairs {
            acc += edit_distance(a, b)?;
        }
        Ok(acc)
    })
}

fn build_synthetic_wordnet_files() -> (String, String, String, String) {
    // 32-synset binary tree hierarchy in WordNet 3.0 data.noun / index.noun format.
    let mut data_noun = String::from("  WordNet 3.0 Synthetic Benchmark\n");
    let mut index_noun = String::from("  WordNet 3.0 Synthetic Benchmark\n");
    let mut offsets = Vec::with_capacity(32);

    // Precompute deterministic 8-digit byte offsets using fixed-width lines.
    // Build lines in a two-pass loop so exact byte offsets match standard WordNet format.
    let mut entries: Vec<(usize, String, Option<usize>, Vec<usize>)> = Vec::with_capacity(31);
    for idx in 1..=31usize {
        let parent = if idx == 1 { None } else { Some(idx / 2) };
        let mut children = Vec::new();
        if idx * 2 <= 31 {
            children.push(idx * 2);
        }
        if idx * 2 < 31 {
            children.push(idx * 2 + 1);
        }
        let lemma = format!("concept_{idx:02}");
        entries.push((idx, lemma, parent, children));
    }

    // Reserve exact byte offsets by computing line lengths with 8-char placeholder offsets.
    let header_len = data_noun.len();
    let mut cursor = header_len;
    offsets.push(0usize); // 1-based indexing
    let mut line_lengths = Vec::with_capacity(31);
    for (idx, lemma, parent, children) in &entries {
        let ptr_count = usize::from(parent.is_some()) + children.len();
        let mut line = format!("{idx:08} 01 n 01 {lemma} 0 {ptr_count:03} ");
        if parent.is_some() {
            line.push_str("@ 00000000 n 0000 ");
        }
        for _ in children {
            line.push_str("~ 00000000 n 0000 ");
        }
        line.push_str(&format!("| synthetic gloss for {lemma}\n"));
        offsets.push(cursor);
        cursor += line.len();
        line_lengths.push(line.len());
    }

    for ((idx, lemma, parent, children), expected_len) in entries.iter().zip(line_lengths.iter()) {
        let my_off = offsets[*idx];
        let ptr_count = usize::from(parent.is_some()) + children.len();
        let mut line = format!("{my_off:08} 01 n 01 {lemma} 0 {ptr_count:03} ");
        if let Some(p) = parent {
            line.push_str(&format!("@ {:08} n 0000 ", offsets[*p]));
        }
        for &c in children {
            line.push_str(&format!("~ {:08} n 0000 ", offsets[c]));
        }
        line.push_str(&format!("| synthetic gloss for {lemma}\n"));
        debug_assert_eq!(line.len(), *expected_len);
        data_noun.push_str(&line);

        let ptr_syms = match (parent.is_some(), !children.is_empty()) {
            (true, true) => "2 @ ~",
            (true, false) => "1 @",
            (false, true) => "1 ~",
            (false, false) => "0",
        };
        index_noun.push_str(&format!("{lemma} n 1 {ptr_syms} 1 0 {my_off:08}\n"));
    }

    let lexnames = String::from("00 noun.Tops 1\n01 noun.artifact 1\n");
    let noun_exc = String::from("concept_31s concept_31\n");
    (lexnames, data_noun, index_noun, noun_exc)
}

// Pipeline 5 (Layer 3 - corpus): ZIP CorpusRoot loading, PlaintextCorpusReader, synthetic WordNet closure & path_similarity.
fn bench_5_corpus_zip_wordnet() -> BenchResult<BenchStats> {
    let doc_body = concat!(
        "The quick brown fox jumps over the lazy dog. ",
        "Deterministic corpus readers decode archived documents without external dependencies. ",
        "Structured lexical hierarchies support closure traversal and path similarity scoring.\n"
    )
    .repeat(12);

    let (lexnames, data_noun, index_noun, noun_exc) = build_synthetic_wordnet_files();
    let mut owned_entries: Vec<(String, Vec<u8>)> = Vec::with_capacity(14);
    for i in 0..10 {
        owned_entries.push((
            format!("plain/doc_{i:02}.txt"),
            doc_body.as_bytes().to_vec(),
        ));
    }
    owned_entries.push(("wn/lexnames".to_owned(), lexnames.into_bytes()));
    owned_entries.push(("wn/data.noun".to_owned(), data_noun.into_bytes()));
    owned_entries.push(("wn/index.noun".to_owned(), index_noun.into_bytes()));
    owned_entries.push(("wn/noun.exc".to_owned(), noun_exc.into_bytes()));

    let entry_refs: Vec<(&str, &[u8])> = owned_entries
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    let zip_bytes = build_stored_zip(&entry_refs)?;

    let zip_path =
        std::env::temp_dir().join(format!("nltk_resf_bench_corpus_{}.zip", std::process::id()));
    fs::write(&zip_path, &zip_bytes)?;
    let _guard = TempFileGuard {
        path: zip_path.clone(),
    };

    measure("5_corpus_zip_wordnet", 20, "ops", 3, 20, || {
        let plain_root = CorpusRoot::from_zip(&zip_path, "plain")?;
        let plain = PlaintextCorpusReader::new(plain_root, FileIdSpec::pattern(r".*\.txt"))?;
        let words = plain.words(None)?;

        let wn_root = CorpusRoot::from_zip(&zip_path, "wn")?;
        let wn = WordNetCorpusReader::new(wn_root)?;
        let leaf_a = wn.synset("concept_20.n.01")?;
        let leaf_b = wn.synset("concept_31.n.01")?;
        let leaf_c = wn.synset("concept_18.n.01")?;
        let anc_a = leaf_a.closure(|s| s.hypernyms(), None)?;
        let anc_b = leaf_b.closure(|s| s.hypernyms(), None)?;
        let sim_ab = leaf_a.path_similarity(&leaf_b, true)?.unwrap_or(0.0);
        let sim_ac = leaf_a.path_similarity(&leaf_c, true)?.unwrap_or(0.0);
        let valid_sims = usize::from(sim_ab > 0.0 && sim_ac > 0.0);
        Ok(words.len() + anc_a.len() + anc_b.len() + valid_sims)
    })
}

// Pipeline 6 (Layer 4 - nlp): NaiveBayesClassifier, PerceptronTagger, KneserNeyInterpolated, VADER.
fn bench_6_nlp() -> BenchResult<BenchStats> {
    // 1. NaiveBayes training + eval set (120 labeled docs).
    let mut nb_train: Vec<(BTreeMap<String, FeatureValue>, String)> = Vec::with_capacity(120);
    let pos_words = ["great", "excellent", "clean", "reliable", "fast", "clear"];
    let neg_words = ["broken", "slow", "noisy", "ambiguous", "buggy", "unclear"];
    for i in 0..120usize {
        let is_pos = i % 2 == 0;
        let mut fs = BTreeMap::new();
        let vocab = if is_pos { &pos_words } else { &neg_words };
        fs.insert(
            format!("w0={}", vocab[i % vocab.len()]),
            FeatureValue::Bool(true),
        );
        fs.insert(
            format!("w1={}", vocab[(i + 2) % vocab.len()]),
            FeatureValue::Bool(true),
        );
        fs.insert(
            "len_bucket".to_owned(),
            FeatureValue::Int((i % 4) as i64 + 1),
        );
        nb_train.push((
            fs,
            if is_pos {
                "pos".to_owned()
            } else {
                "neg".to_owned()
            },
        ));
    }

    // 2. PerceptronTagger training sentences (40 sentences).
    let base_tagged: Vec<Vec<(&str, &str)>> = vec![
        vec![
            ("The", "DT"),
            ("quick", "JJ"),
            ("fox", "NN"),
            ("jumps", "VBZ"),
            (".", "."),
        ],
        vec![
            ("A", "DT"),
            ("lazy", "JJ"),
            ("dog", "NN"),
            ("sleeps", "VBZ"),
            (".", "."),
        ],
        vec![
            ("Alice", "NNP"),
            ("reads", "VBZ"),
            ("the", "DT"),
            ("book", "NN"),
            (".", "."),
        ],
        vec![
            ("Bob", "NNP"),
            ("writes", "VBZ"),
            ("clean", "JJ"),
            ("code", "NN"),
            (".", "."),
        ],
    ];
    let tagged_sents: Vec<Vec<TaggedToken>> = (0..40)
        .map(|i| {
            base_tagged[i % base_tagged.len()]
                .iter()
                .map(|&(w, t)| (w.to_owned(), Some(t.to_owned())))
                .collect()
        })
        .collect();
    let eval_sent = ["The", "quick", "fox", "reads", "clean", "code", "."];
    let perc_cfg = PerceptronTrainConfig::new().with_nr_iter(3).with_seed(42);

    // 3. KneserNeyInterpolated trigram corpus (60 sentences).
    let lm_sents: Vec<Vec<&str>> = (0..60)
        .map(|i| match i % 3 {
            0 => vec!["the", "quick", "fox", "jumps", "over", "the", "dog"],
            1 => vec!["a", "brown", "fox", "runs", "near", "the", "river"],
            _ => vec!["the", "lazy", "dog", "sleeps", "under", "the", "tree"],
        })
        .collect();
    let (lm_train, lm_vocab) = padded_everygram_pipeline(3, &lm_sents)?;

    // 4. VADER synthetic lexicon + 40 evaluation sentences.
    let vader_lexicon = concat!(
        "great\t3.1\t0.5\t[3, 3, 4, 3, 3, 3, 3, 3, 3, 3]\n",
        "excellent\t3.2\t0.4\t[3, 3, 4, 3, 3, 3, 3, 3, 4, 3]\n",
        "happy\t2.7\t0.6\t[3, 2, 3, 3, 3, 2, 3, 3, 2, 3]\n",
        "reliable\t1.9\t0.5\t[2, 2, 2, 2, 2, 2, 1, 2, 2, 2]\n",
        "terrible\t-2.1\t0.7\t[-2, -2, -3, -2, -2, -2, -2, -2, -2, -2]\n",
        "broken\t-1.8\t0.6\t[-2, -2, -2, -1, -2, -2, -2, -2, -1, -2]\n",
        "bad\t-2.5\t0.5\t[-3, -2, -3, -2, -3, -2, -3, -2, -3, -2]\n",
    );
    let vader_sents = [
        "This release is REALLY great and reliable!",
        "The parser was not bad at all, actually quite excellent.",
        "A broken pipeline produces terrible results.",
        "We are happy with the deterministic output.",
    ];

    measure("6_nlp_nb_perc_lm_vader", 120, "ops", 3, 15, || {
        let nb = NaiveBayesClassifier::train(&nb_train)?;
        let mut acc = 0usize;
        for (fs, _) in nb_train.iter().take(20) {
            acc += nb.classify(fs)?.len();
        }

        let perc = PerceptronTagger::train(&tagged_sents, &perc_cfg)?;
        for _ in 0..20 {
            acc += perc.tag_tokens(&eval_sent)?.len();
        }

        let mut kn = KneserNeyInterpolated::new(3)?;
        kn.fit(&lm_train, Some(&lm_vocab))?;
        for w in ["fox", "jumps", "dog", "tree", "river"] {
            if kn.score(w, Some(&["the", "quick"]))? >= 0.0 {
                acc += 1;
            }
        }

        let sid = SentimentIntensityAnalyzer::from_lexicon_str(vader_lexicon)?;
        for i in 0..40 {
            let scores = sid.polarity_scores(vader_sents[i % vader_sents.len()]);
            if scores.compound.is_finite() {
                acc += 1;
            }
        }
        Ok(acc)
    })
}

// Pipeline 7 (Layer 5 - parse): RegexpParser, EarleyChartParser, ViterbiParser, CCGChartParser, tgrep_nodes.
fn bench_7_parse() -> BenchResult<BenchStats> {
    let chunker = RegexpParser::new("NP: {<DT>?<JJ>*<NN>}")?;
    let tagged_sent: Vec<(String, String)> = [
        ("the", "DT"),
        ("little", "JJ"),
        ("yellow", "JJ"),
        ("dog", "NN"),
        ("barked", "VBD"),
        ("at", "IN"),
        ("the", "DT"),
        ("cat", "NN"),
    ]
    .into_iter()
    .map(|(w, t)| (w.to_owned(), t.to_owned()))
    .collect();

    let cfg = CFG::from_string(concat!(
        "S -> NP VP\n",
        "PP -> P NP\n",
        "NP -> Det N | Det N PP | 'I'\n",
        "VP -> V NP | VP PP\n",
        "Det -> 'an' | 'my' | 'the'\n",
        "N -> 'elephant' | 'pajamas' | 'dog'\n",
        "V -> 'shot' | 'saw'\n",
        "P -> 'in' | 'with'\n",
    ))?;
    let earley = EarleyChartParser::new(cfg);

    let pcfg = PCFG::from_string(concat!(
        "S -> NP VP [1.0]\n",
        "NP -> Det N [0.6] | Det N PP [0.3] | 'I' [0.1]\n",
        "VP -> V NP [0.7] | VP PP [0.3]\n",
        "PP -> P NP [1.0]\n",
        "Det -> 'an' [0.3] | 'my' [0.4] | 'the' [0.3]\n",
        "N -> 'elephant' [0.4] | 'pajamas' [0.3] | 'dog' [0.3]\n",
        "V -> 'shot' [0.5] | 'saw' [0.5]\n",
        "P -> 'in' [0.6] | 'with' [0.4]\n",
    ))?;
    let viterbi = ViterbiParser::new(pcfg);
    let parse_tokens = ["I", "shot", "an", "elephant", "in", "my", "pajamas"];

    let ccg_lex = CCGLexicon::from_string(
        r#"
        :- S, NP, N
        She => NP {she}
        has => (S\NP)/NP {\x y.have(y, x)}
        a => NP/N {\P.exists z.P(z)}
        book => N {book}
        "#,
        true,
    )?;
    let ccg_parser = CCGChartParser::new(ccg_lex, DefaultRuleSet);
    let ccg_tokens = ["She", "has", "a", "book"];

    let sample_tree = Tree::from_string(
        "(S (NP (DT the) (JJ quick) (NN fox)) (VP (VBZ chases) (NP (DT a) (NN rabbit))))",
    )?;
    let trees: Vec<Tree<String, String>> = vec![sample_tree; 50];

    measure("7_parse_all_engines", 135, "ops", 5, 25, || {
        let mut acc = 0usize;
        for _ in 0..30 {
            let chunked = chunker.parse(&tagged_sent)?;
            acc += chunked.leaves().len();
        }
        for _ in 0..20 {
            let parses = earley.parse(&parse_tokens)?;
            acc += parses.len();
        }
        for _ in 0..20 {
            let best = viterbi.parse(&parse_tokens)?;
            acc += best.len();
        }
        for _ in 0..15 {
            let ccg_parses = ccg_parser.parse(&ccg_tokens)?;
            acc += ccg_parses.len();
        }
        let matches = tgrep_nodes("NP < DT << NN", &trees, true)?;
        acc += matches.iter().map(Vec::len).sum::<usize>();
        Ok(acc)
    })
}

// Pipeline 8 (Layer 6 - semantics): Expression::from_string, Model::evaluate, DrtExpression::fol, TableauProver, ResolutionProver.
fn bench_8_semantics() -> BenchResult<BenchStats> {
    let expr_strs = [
        "all x.(dog(x) -> animal(x))",
        "exists x.(girl(x) & exists y.(dog(y) & chase(x, y)))",
        r"\P Q.all x.(P(x) -> Q(x))",
        "all x.(man(x) -> mortal(x)) & man(socrates)",
    ];
    let val = read_valuation(concat!(
        "girl => {g1, g2, g3}\n",
        "boy => {b1, b2, b3}\n",
        "dog => {d1, d2, d3, d4}\n",
        "walk => {g1, b1, d1}\n",
        "chase => {(g1, d1), (g2, d2), (g3, d3), (b1, d4)}\n",
    ))?;
    let dom = val.domain();
    let model = Model::new(dom.clone(), val)?;
    let assign = Assignment::empty(dom);
    let eval_formulas = [
        "exists x.(girl(x) & walk(x))",
        "all x.(girl(x) -> exists y.(dog(y) & chase(x, y)))",
        "exists x.(boy(x) & exists y.(dog(y) & chase(x, y)))",
        "all x.(walk(x) -> (girl(x) | boy(x) | dog(x)))",
    ];
    let drt_strs = [
        "([x, y], [girl(x), dog(y), chase(x, y)])",
        "([x], [man(x), (([y], [donkey(y), own(x, y)]) -> ([], [beat(x, y)]))])",
    ];

    let goal = Expression::from_string("mortal(socrates)")?;
    let assumptions = vec![
        Expression::from_string("man(socrates)")?,
        Expression::from_string("all x.(man(x) -> mortal(x))")?,
    ];
    let tableau = TableauProver::new();
    let resolution = ResolutionProver::new();

    measure("8_semantics_fol_drt_prove", 100, "ops", 5, 25, || {
        let mut acc = 0usize;
        for i in 0..40 {
            let e = Expression::from_string(expr_strs[i % expr_strs.len()])?;
            acc += e.free().len() + 1;
        }
        for i in 0..20 {
            let v = model.evaluate(eval_formulas[i % eval_formulas.len()], &assign)?;
            acc += usize::from(matches!(v, EvalValue::Bool(true)));
        }
        for i in 0..20 {
            let d = DrtExpression::from_string(drt_strs[i % drt_strs.len()])?;
            let fol = d.fol()?;
            acc += fol.free().len() + 1;
        }
        for _ in 0..10 {
            let t_res = tableau.prove(Some(&goal), &assumptions)?;
            let r_res = resolution.prove(Some(&goal), &assumptions)?;
            acc += usize::from(t_res && r_res);
        }
        Ok(acc)
    })
}

fn run_benchmarks() -> BenchResult<()> {
    let profile = if cfg!(debug_assertions) {
        "debug (unoptimized)"
    } else {
        "release (optimized)"
    };
    println!(
        "=== nltk-resf Pipeline Benchmark Harness (Pure Safe Rust, 0 External Bench Crates) ==="
    );
    println!(
        "Environment: os={}, arch={}, profile={}, note=reference baseline",
        std::env::consts::OS,
        std::env::consts::ARCH,
        profile
    );
    println!();

    let results = vec![
        bench_1_core()?,
        bench_2_text_tokenize()?,
        bench_3_text_punkt()?,
        bench_4_text_stem_edit()?,
        bench_5_corpus_zip_wordnet()?,
        bench_6_nlp()?,
        bench_7_parse()?,
        bench_8_semantics()?,
    ];

    println!(
        "{:<26} {:>5} {:>11} {:>11} {:>11} {:>11} {:>14} {:>15}",
        "Benchmark", "Iters", "Min", "Median", "Mean", "P95", "Iter/s", "Units/s"
    );
    println!("{}", "-".repeat(110));

    let mut max_unit_ms = 0.0f64;
    let mut max_unit_bench = "";
    for r in &results {
        let unit_ms = r.mean_per_unit_ms();
        if unit_ms > max_unit_ms {
            max_unit_ms = unit_ms;
            max_unit_bench = r.name;
        }
        println!(
            "{:<26} {:>5} {:>11} {:>11} {:>11} {:>11} {:>12.1}/s {:>10.1} {}/s",
            r.name,
            r.iters,
            format_duration(r.min),
            format_duration(r.median),
            format_duration(r.mean),
            format_duration(r.p95),
            r.ops_per_sec(),
            r.units_per_sec(),
            r.unit_label
        );
    }

    let final_hwm = read_vm_hwm_kib();
    let max_seen_hwm = results
        .iter()
        .filter_map(|r| r.vm_hwm_kib)
        .chain(final_hwm)
        .max();

    println!();
    println!("Peak RSS (VmHWM): {}", format_vm_hwm(max_seen_hwm));
    println!(
        "Max mean latency per unit: {:.4} ms ({})",
        max_unit_ms, max_unit_bench
    );

    let mem_ok = max_seen_hwm.is_none_or(|kib| kib <= 2 * 1024 * 1024);
    let latency_ok = max_unit_ms <= 100.0;
    println!(
        "Optimization branch criteria: VmHWM<=2048MiB={} | max_unit_ms<=100ms={} | release_errors=0",
        if mem_ok { "PASS" } else { "TRIGGER" },
        if latency_ok { "PASS" } else { "TRIGGER" }
    );

    Ok(())
}

fn main() -> ExitCode {
    match run_benchmarks() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("benchmark error: {err}");
            ExitCode::FAILURE
        }
    }
}
