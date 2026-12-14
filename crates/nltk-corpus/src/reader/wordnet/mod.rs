//! WordNet 3.0/3.1 lexical database, OMW-1.4 multilingual lookups, `morphy`, and similarity metrics.

mod ic;
mod morphy;
mod similarity;
mod store;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::{CorpusLimits, WordNetLimits};
use crate::reader::api::CorpusRoot;

pub use self::ic::{WordNetICCorpusReader, WordNetIc, parse_wordnet_ic_str};
pub use self::similarity::information_content;
use self::store::WordNetStore;

// DD:DQ-86 — Define explicit public positive-infinity sentinel matching NLTK WordNet similarity conventions.
/// Positive infinity sentinel used by WordNet similarity functions (`1e300`).
pub const WORDNET_INF: f64 = 1.0e300;

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-85 — Provide strongly typed WordNet part-of-speech enum and module constants.
/// Part-of-speech tag in WordNet (`n`, `v`, `a`, `s`, `r`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum WordNetPos {
    /// Noun (`"n"`).
    Noun,
    /// Verb (`"v"`).
    Verb,
    /// Head adjective (`"a"`).
    Adjective,
    /// Adjective satellite (`"s"`).
    AdjectiveSatellite,
    /// Adverb (`"r"`).
    Adverb,
}

/// Constant alias for [`WordNetPos::Noun`] (`"n"`).
pub const NOUN: WordNetPos = WordNetPos::Noun;
/// Constant alias for [`WordNetPos::Verb`] (`"v"`).
pub const VERB: WordNetPos = WordNetPos::Verb;
/// Constant alias for [`WordNetPos::Adjective`] (`"a"`).
pub const ADJ: WordNetPos = WordNetPos::Adjective;
/// Constant alias for [`WordNetPos::AdjectiveSatellite`] (`"s"`).
pub const ADJ_SAT: WordNetPos = WordNetPos::AdjectiveSatellite;
/// Constant alias for [`WordNetPos::Adverb`] (`"r"`).
pub const ADV: WordNetPos = WordNetPos::Adverb;

/// Primary four WordNet parts of speech queried when no explicit POS is specified.
pub const POS_LIST: [WordNetPos; 4] = [NOUN, VERB, ADJ, ADV];

/// Verb subcategorization frame format strings indexed by 1-based WordNet frame number (1..=39).
pub const VERB_FRAME_STRINGS: [Option<&str>; 40] = [
    None,
    Some("Something %s"),
    Some("Somebody %s"),
    Some("It is %sing"),
    Some("Something is %sing PP"),
    Some("Something %s something Adjective/Noun"),
    Some("Something %s Adjective/Noun"),
    Some("Somebody %s Adjective"),
    Some("Somebody %s something"),
    Some("Somebody %s somebody"),
    Some("Something %s somebody"),
    Some("Something %s something"),
    Some("Something %s to somebody"),
    Some("Somebody %s on something"),
    Some("Somebody %s somebody something"),
    Some("Somebody %s something to somebody"),
    Some("Somebody %s something from somebody"),
    Some("Somebody %s somebody with something"),
    Some("Somebody %s somebody of something"),
    Some("Somebody %s something on somebody"),
    Some("Somebody %s somebody PP"),
    Some("Somebody %s something PP"),
    Some("Somebody %s PP"),
    Some("Somebody's (body part) %s"),
    Some("Somebody %s somebody to INFINITIVE"),
    Some("Somebody %s somebody INFINITIVE"),
    Some("Somebody %s that CLAUSE"),
    Some("Somebody %s to somebody"),
    Some("Somebody %s to INFINITIVE"),
    Some("Somebody %s whether INFINITIVE"),
    Some("Somebody %s somebody into V-ing something"),
    Some("Somebody %s something with something"),
    Some("Somebody %s INFINITIVE"),
    Some("Somebody %s VERB-ing"),
    Some("It %s that CLAUSE"),
    Some("Something %s INFINITIVE"),
    Some("Somebody %s at something"),
    Some("Somebody %s for something"),
    Some("Somebody %s on somebody"),
    Some("Somebody %s out of somebody"),
];

impl WordNetPos {
    /// Return the single-letter WordNet POS code (`"n"`, `"v"`, `"a"`, `"s"`, or `"r"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Noun => "n",
            Self::Verb => "v",
            Self::Adjective => "a",
            Self::AdjectiveSatellite => "s",
            Self::Adverb => "r",
        }
    }

    /// Parse a single-letter WordNet POS code (`"n"`, `"v"`, `"a"`, `"s"`, `"r"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_code(code: &str) -> Result<Self> {
        match code {
            "n" | "N" => Ok(Self::Noun),
            "v" | "V" => Ok(Self::Verb),
            "a" | "A" => Ok(Self::Adjective),
            "s" | "S" => Ok(Self::AdjectiveSatellite),
            "r" | "R" => Ok(Self::Adverb),
            other => Err(NltkError::invalid_argument(
                "pos",
                format!("unknown WordNet part-of-speech code `{other}`"),
            )),
        }
    }

    /// Return the numeric WordNet sense-key POS code (`1..=5`).
    pub fn pos_number(&self) -> u8 {
        match self {
            Self::Noun => 1,
            Self::Verb => 2,
            Self::Adjective => 3,
            Self::Adverb => 4,
            Self::AdjectiveSatellite => 5,
        }
    }

    /// Parse a numeric WordNet sense-key POS code (`1..=5`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_pos_number(num: u8) -> Result<Self> {
        match num {
            1 => Ok(Self::Noun),
            2 => Ok(Self::Verb),
            3 => Ok(Self::Adjective),
            4 => Ok(Self::Adverb),
            5 => Ok(Self::AdjectiveSatellite),
            other => Err(NltkError::invalid_argument(
                "pos_number",
                format!("unknown WordNet sense-key POS number `{other}`"),
            )),
        }
    }

    /// Convert a Universal POS tag (`"NOUN"`, `"VERB"`, `"ADJ"`, `"ADV"`) to a [`WordNetPos`].
    pub fn universal_tag_to_pos(tag: &str) -> Option<Self> {
        match tag {
            "NOUN" => Some(Self::Noun),
            "VERB" => Some(Self::Verb),
            "ADJ" => Some(Self::Adjective),
            "ADV" => Some(Self::Adverb),
            _ => None,
        }
    }
}

impl fmt::Display for WordNetPos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// DD:DQ-84 — Identify synsets with a lightweight primitive (pos, offset) handle.
/// Unique identifier for a WordNet synset (`pos` + 8-digit byte `offset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SynsetId {
    /// Part of speech of the synset.
    pub pos: WordNetPos,
    /// Byte offset inside the Princeton WordNet `data.<pos>` file.
    pub offset: u32,
}

impl fmt::Display for SynsetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:08}-{}", self.offset, self.pos.as_str())
    }
}

// DD:DQ-84 — Identify lemmas deterministically via (synset_id, name, lang).
/// Compact deterministic key identifying a [`Lemma`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LemmaKey {
    /// Owning synset identifier.
    pub synset_id: SynsetId,
    /// Lemma surface name.
    pub name: String,
    /// ISO 639-3 language code (for example `"eng"`, `"jpn"`, `"fra"`).
    pub lang: String,
}

// DD:DQ-84 — Implement Synset as a cheap Clone + Send + Sync handle over Arc<WordNetStore>.
/// Handle to a WordNet synset backed by a shared immutable `Arc<WordNetStore>`.
#[derive(Clone)]
pub struct Synset {
    id: SynsetId,
    store: Arc<WordNetStore>,
}

impl Synset {
    pub(crate) fn from_parts(id: SynsetId, store: Arc<WordNetStore>) -> Self {
        Self { id, store }
    }

    pub(crate) fn store_ref(&self) -> &WordNetStore {
        &self.store
    }

    pub(crate) fn store_arc(&self) -> Arc<WordNetStore> {
        Arc::clone(&self.store)
    }

    /// Return the [`SynsetId`] handle for this synset.
    pub fn id(&self) -> SynsetId {
        self.id
    }

    /// Return the synset's part of speech.
    pub fn pos(&self) -> WordNetPos {
        self.id.pos
    }

    /// Return the synset's WordNet data-file offset.
    pub fn offset(&self) -> u32 {
        self.id.offset
    }

    /// Return the canonical synset name (for example `"dog.n.01"`).
    pub fn name(&self) -> &str {
        self.store
            .get_synset(self.id)
            .map(|r| r.name.as_str())
            .unwrap_or("")
    }

    /// Return the English gloss definition for this synset.
    pub fn definition(&self) -> &str {
        self.store
            .get_synset(self.id)
            .map(|r| r.definition.as_str())
            .unwrap_or("")
    }

    /// Return definitions in a specific language (`"eng"` or an attached OMW-1.4 language).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn definitions_in_lang(&self, lang: &str) -> Result<Vec<String>> {
        if lang == "eng" {
            return Ok(vec![self.definition().to_owned()]);
        }
        let data = self.store.get_or_load_omw_lang(lang)?;
        Ok(match data.synset_to_defs.get(&self.id) {
            Some(v) => v.clone(),
            None => Vec::new(),
        })
    }

    /// Return English example sentences for this synset.
    pub fn examples(&self) -> &[String] {
        self.store
            .get_synset(self.id)
            .map(|r| r.examples.as_slice())
            .unwrap_or(&[])
    }

    /// Return example sentences in a specific language (`"eng"` or an attached OMW-1.4 language).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn examples_in_lang(&self, lang: &str) -> Result<Vec<String>> {
        if lang == "eng" {
            return Ok(self.examples().to_vec());
        }
        let data = self.store.get_or_load_omw_lang(lang)?;
        Ok(match data.synset_to_exes.get(&self.id) {
            Some(v) => v.clone(),
            None => Vec::new(),
        })
    }

    /// Return the lexicographer file name (for example `"noun.animal"`).
    pub fn lexname(&self) -> &str {
        self.store
            .get_synset(self.id)
            .map(|r| r.lexname.as_str())
            .unwrap_or("")
    }

    /// Return verb frame IDs shared across all lemmas in this synset.
    pub fn frame_ids(&self) -> &[usize] {
        self.store
            .get_synset(self.id)
            .map(|r| r.frame_ids.as_slice())
            .unwrap_or(&[])
    }

    /// Return English lemma names belonging to this synset in WordNet order.
    pub fn lemma_names(&self) -> Vec<String> {
        match self.store.get_synset(self.id) {
            Some(r) => r.lemmas.iter().map(|l| l.name.clone()).collect(),
            None => Vec::new(),
        }
    }

    /// Return lemma names belonging to this synset in `lang` (`"eng"` or an OMW-1.4 language).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn lemma_names_in_lang(&self, lang: &str) -> Result<Vec<String>> {
        if lang == "eng" {
            return Ok(self.lemma_names());
        }
        let data = self.store.get_or_load_omw_lang(lang)?;
        Ok(match data.synset_to_lemmas.get(&self.id) {
            Some(v) => v.clone(),
            None => Vec::new(),
        })
    }

    /// Return English [`Lemma`] handles belonging to this synset.
    pub fn lemmas(&self) -> Vec<Lemma> {
        let Some(rec) = self.store.get_synset(self.id) else {
            return Vec::new();
        };
        rec.lemmas
            .iter()
            .enumerate()
            .map(|(idx, lem)| Lemma {
                key: LemmaKey {
                    synset_id: self.id,
                    name: lem.name.clone(),
                    lang: "eng".to_owned(),
                },
                lemma_index: Some(idx),
                store: Arc::clone(&self.store),
            })
            .collect()
    }

    /// Return [`Lemma`] handles belonging to this synset in `lang`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn lemmas_in_lang(&self, lang: &str) -> Result<Vec<Lemma>> {
        if lang == "eng" {
            return Ok(self.lemmas());
        }
        let names = self.lemma_names_in_lang(lang)?;
        Ok(names
            .into_iter()
            .map(|name| Lemma {
                key: LemmaKey {
                    synset_id: self.id,
                    name,
                    lang: lang.to_owned(),
                },
                lemma_index: None,
                store: Arc::clone(&self.store),
            })
            .collect())
    }

    fn related(&self, symbol: &str) -> Vec<Synset> {
        let Some(rec) = self.store.get_synset(self.id) else {
            return Vec::new();
        };
        let Some(targets) = rec.pointers.get(symbol) else {
            return Vec::new();
        };
        let mut out: Vec<Synset> = targets
            .iter()
            .filter_map(|p| self.store.resolve_id(p.pos, p.offset))
            .map(|id| Synset::from_parts(id, Arc::clone(&self.store)))
            .collect();
        out.sort();
        out.dedup();
        out
    }

    // DD:DQ-85 — Expose full set of WordNet synset relation accessors deterministically.
    /// Direct hypernyms (`@`).
    pub fn hypernyms(&self) -> Vec<Synset> {
        self.related("@")
    }
    /// Instance hypernyms (`@i`).
    pub fn instance_hypernyms(&self) -> Vec<Synset> {
        self.related("@i")
    }
    /// Direct hyponyms (`~`).
    pub fn hyponyms(&self) -> Vec<Synset> {
        self.related("~")
    }
    /// Instance hyponyms (`~i`).
    pub fn instance_hyponyms(&self) -> Vec<Synset> {
        self.related("~i")
    }
    /// Member holonyms (`#m`).
    pub fn member_holonyms(&self) -> Vec<Synset> {
        self.related("#m")
    }
    /// Substance holonyms (`#s`).
    pub fn substance_holonyms(&self) -> Vec<Synset> {
        self.related("#s")
    }
    /// Part holonyms (`#p`).
    pub fn part_holonyms(&self) -> Vec<Synset> {
        self.related("#p")
    }
    /// Member meronyms (`%m`).
    pub fn member_meronyms(&self) -> Vec<Synset> {
        self.related("%m")
    }
    /// Substance meronyms (`%s`).
    pub fn substance_meronyms(&self) -> Vec<Synset> {
        self.related("%s")
    }
    /// Part meronyms (`%p`).
    pub fn part_meronyms(&self) -> Vec<Synset> {
        self.related("%p")
    }
    /// Topic domains (`;c`).
    pub fn topic_domains(&self) -> Vec<Synset> {
        self.related(";c")
    }
    /// Synsets in this topic domain (`-c`).
    pub fn in_topic_domains(&self) -> Vec<Synset> {
        self.related("-c")
    }
    /// Region domains (`;r`).
    pub fn region_domains(&self) -> Vec<Synset> {
        self.related(";r")
    }
    /// Synsets in this region domain (`-r`).
    pub fn in_region_domains(&self) -> Vec<Synset> {
        self.related("-r")
    }
    /// Usage domains (`;u`).
    pub fn usage_domains(&self) -> Vec<Synset> {
        self.related(";u")
    }
    /// Synsets in this usage domain (`-u`).
    pub fn in_usage_domains(&self) -> Vec<Synset> {
        self.related("-u")
    }
    /// Attributes (`=`).
    pub fn attributes(&self) -> Vec<Synset> {
        self.related("=")
    }
    /// Entailments (`*`).
    pub fn entailments(&self) -> Vec<Synset> {
        self.related("*")
    }
    /// Causes (`>`).
    pub fn causes(&self) -> Vec<Synset> {
        self.related(">")
    }
    /// Also-see relations (`^`).
    pub fn also_sees(&self) -> Vec<Synset> {
        self.related("^")
    }
    /// Verb groups (`$`).
    pub fn verb_groups(&self) -> Vec<Synset> {
        self.related("$")
    }
    /// Similar-to adjectives (`&`).
    pub fn similar_tos(&self) -> Vec<Synset> {
        self.related("&")
    }

    // DD:DQ-83 — Guard graph traversals against cycles and depth/path explosion using WordNetLimits.
    // DD:DQ-85 — Provide deterministic BFS closure, root hypernyms, depths, paths, and LCS queries.
    /// Breadth-first transitive closure under `rel`, excluding `self` and discarding cycles.
    ///
    /// When `max_depth` is `None`, traversal is still bounded by `WordNetLimits::max_closure_depth`
    /// and returns `Err(NltkError::Domain { module: "wordnet", .. })` if exceeded.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn closure<F>(&self, rel: F, max_depth: Option<usize>) -> Result<Vec<Synset>>
    where
        F: Fn(&Synset) -> Vec<Synset>,
    {
        let ceiling = self.store.limits.max_closure_depth;
        if let Some(d) = max_depth
            && d > ceiling
        {
            return Err(NltkError::domain(
                "wordnet",
                format!("requested closure depth ({d}) exceeds max_closure_depth ({ceiling})"),
            ));
        }

        let mut visited: BTreeSet<SynsetId> = BTreeSet::new();
        visited.insert(self.id);
        let mut queue: VecDeque<(Synset, usize)> = VecDeque::new();
        queue.push_back((self.clone(), 0));
        let mut out = Vec::new();

        while let Some((curr, depth)) = queue.pop_front() {
            if let Some(limit) = max_depth
                && depth >= limit
            {
                continue;
            }
            let next_depth = depth.saturating_add(1);
            let neighbors = rel(&curr);
            if !neighbors.is_empty() && next_depth > ceiling {
                return Err(NltkError::domain(
                    "wordnet",
                    format!("relation closure exceeded max_closure_depth ({ceiling})"),
                ));
            }
            for neighbor in neighbors {
                if visited.insert(neighbor.id) {
                    out.push(neighbor.clone());
                    queue.push_back((neighbor, next_depth));
                }
            }
        }
        Ok(out)
    }

    /// Return all topmost hypernym roots reachable from this synset (cycle-safe).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn root_hypernyms(&self) -> Result<Vec<Synset>> {
        let mut seen: BTreeSet<SynsetId> = BTreeSet::new();
        let mut queue: VecDeque<(SynsetId, usize)> = VecDeque::new();
        let mut roots: Vec<Synset> = Vec::new();
        seen.insert(self.id);
        queue.push_back((self.id, 0));

        while let Some((curr, depth)) = queue.pop_front() {
            if depth > self.store.limits.max_closure_depth {
                return Err(NltkError::domain(
                    "wordnet",
                    format!(
                        "root_hypernyms exceeded max_closure_depth ({})",
                        self.store.limits.max_closure_depth
                    ),
                ));
            }
            let broader = self.store.broader_ids(curr);
            if broader.is_empty() {
                roots.push(Synset::from_parts(curr, Arc::clone(&self.store)));
            } else {
                for parent in broader {
                    if seen.insert(parent) {
                        queue.push_back((parent, depth + 1));
                    }
                }
            }
        }
        roots.sort();
        roots.dedup();
        Ok(roots)
    }

    /// Return the length (in edges) of the longest hypernym path to a root.
    ///
    /// Rejects cycles or depths exceeding `WordNetLimits::max_closure_depth` with `NltkError::Domain`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn max_depth(&self) -> Result<usize> {
        let mut on_path = BTreeSet::new();
        let mut memo = BTreeMap::new();
        self.depth_dfs(self.id, true, &mut on_path, &mut memo)
    }

    /// Return the length (in edges) of the shortest hypernym path to a root.
    ///
    /// Rejects cycles or depths exceeding `WordNetLimits::max_closure_depth` with `NltkError::Domain`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn min_depth(&self) -> Result<usize> {
        let mut on_path = BTreeSet::new();
        let mut memo = BTreeMap::new();
        self.depth_dfs(self.id, false, &mut on_path, &mut memo)
    }

    fn depth_dfs(
        &self,
        node: SynsetId,
        take_max: bool,
        on_path: &mut BTreeSet<SynsetId>,
        memo: &mut BTreeMap<SynsetId, usize>,
    ) -> Result<usize> {
        if let Some(&cached) = memo.get(&node) {
            return Ok(cached);
        }
        if !on_path.insert(node) {
            return Err(NltkError::domain(
                "wordnet",
                format!("hypernym graph has a cycle at `{node}`"),
            ));
        }
        if on_path.len() > self.store.limits.max_closure_depth + 1 {
            return Err(NltkError::domain(
                "wordnet",
                format!(
                    "hypernym chain exceeds max_closure_depth ({})",
                    self.store.limits.max_closure_depth
                ),
            ));
        }
        let broader = self.store.broader_ids(node);
        let depth = if broader.is_empty() {
            0
        } else {
            let mut acc: Option<usize> = None;
            for parent in broader {
                let d = self
                    .depth_dfs(parent, take_max, on_path, memo)?
                    .saturating_add(1);
                acc = Some(match acc {
                    None => d,
                    Some(prev) if take_max => prev.max(d),
                    Some(prev) => prev.min(d),
                });
            }
            acc.unwrap_or(0)
        };
        on_path.remove(&node);
        memo.insert(node, depth);
        Ok(depth)
    }

    /// Return all paths from a root synset down to `self`, bounded by `WordNetLimits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn hypernym_paths(&self) -> Result<Vec<Vec<Synset>>> {
        let mut on_path = BTreeSet::new();
        let mut raw_paths: Vec<Vec<SynsetId>> = Vec::new();
        let mut current = Vec::new();
        self.collect_hypernym_paths(self.id, &mut on_path, &mut current, &mut raw_paths)?;

        let mut out = Vec::with_capacity(raw_paths.len());
        for mut path in raw_paths {
            path.reverse();
            out.push(
                path.into_iter()
                    .map(|id| Synset::from_parts(id, Arc::clone(&self.store)))
                    .collect(),
            );
        }
        Ok(out)
    }

    fn collect_hypernym_paths(
        &self,
        node: SynsetId,
        on_path: &mut BTreeSet<SynsetId>,
        current: &mut Vec<SynsetId>,
        out: &mut Vec<Vec<SynsetId>>,
    ) -> Result<()> {
        if !on_path.insert(node) {
            return Err(NltkError::domain(
                "wordnet",
                format!("hypernym graph has a cycle at `{node}`"),
            ));
        }
        if current.len() > self.store.limits.max_closure_depth {
            return Err(NltkError::domain(
                "wordnet",
                format!(
                    "hypernym path exceeds max_closure_depth ({})",
                    self.store.limits.max_closure_depth
                ),
            ));
        }
        current.push(node);

        let broader = self.store.broader_ids(node);
        if broader.is_empty() {
            if out.len() >= self.store.limits.max_paths {
                return Err(NltkError::domain(
                    "wordnet",
                    format!(
                        "hypernym_paths count exceeds max_paths ({})",
                        self.store.limits.max_paths
                    ),
                ));
            }
            out.push(current.clone());
        } else {
            for parent in broader {
                self.collect_hypernym_paths(parent, on_path, current, out)?;
            }
        }

        current.pop();
        on_path.remove(&node);
        Ok(())
    }

    /// Return all synsets that are hypernyms (or equal to) both `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn common_hypernyms(&self, other: &Synset) -> Result<Vec<Synset>> {
        let a_anc = self.all_broader_set()?;
        let b_anc = other.all_broader_set()?;
        let mut common: Vec<Synset> = a_anc
            .intersection(&b_anc)
            .map(|&id| Synset::from_parts(id, Arc::clone(&self.store)))
            .collect();
        common.sort();
        Ok(common)
    }

    fn all_broader_set(&self) -> Result<BTreeSet<SynsetId>> {
        let mut seen = BTreeSet::new();
        let mut queue = VecDeque::new();
        seen.insert(self.id);
        queue.push_back((self.id, 0usize));

        while let Some((curr, depth)) = queue.pop_front() {
            if depth > self.store.limits.max_closure_depth {
                return Err(NltkError::domain(
                    "wordnet",
                    format!(
                        "hypernym BFS exceeded max_closure_depth ({})",
                        self.store.limits.max_closure_depth
                    ),
                ));
            }
            for parent in self.store.broader_ids(curr) {
                if seen.insert(parent) {
                    queue.push_back((parent, depth + 1));
                }
            }
        }
        Ok(seen)
    }

    /// Return the lowest common hypernym(s) of `self` and `other`.
    ///
    /// Mirrors NLTK's `lowest_common_hypernyms(other, use_min_depth=...)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn lowest_common_hypernyms(
        &self,
        other: &Synset,
        use_min_depth: bool,
    ) -> Result<Vec<Synset>> {
        let common = self.common_hypernyms(other)?;
        if common.is_empty() {
            return Ok(Vec::new());
        }
        let mut best_depth = 0usize;
        let mut scored = Vec::with_capacity(common.len());
        for ss in common {
            let d = if use_min_depth {
                ss.min_depth()?
            } else {
                ss.max_depth()?
            };
            if d > best_depth {
                best_depth = d;
            }
            scored.push((ss, d));
        }
        let mut out: Vec<Synset> = scored
            .into_iter()
            .filter_map(|(ss, d)| if d == best_depth { Some(ss) } else { None })
            .collect();
        out.sort();
        Ok(out)
    }

    /// Shortest path distance (number of edges) linking `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn shortest_path_distance(
        &self,
        other: &Synset,
        simulate_root: bool,
    ) -> Result<Option<usize>> {
        similarity::shortest_path_distance(self, other, simulate_root)
    }

    /// Path distance similarity in `(0.0, 1.0]`, or `None` when disconnected.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn path_similarity(&self, other: &Synset, simulate_root: bool) -> Result<Option<f64>> {
        similarity::path_similarity(self, other, simulate_root)
    }

    /// Leacock-Chodorow similarity `-ln((d + 1) / (2 * max_depth))`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn lch_similarity(&self, other: &Synset, simulate_root: bool) -> Result<Option<f64>> {
        similarity::lch_similarity(self, other, simulate_root)
    }

    /// Wu-Palmer similarity based on LCS depth and shortest distances.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn wup_similarity(&self, other: &Synset, simulate_root: bool) -> Result<Option<f64>> {
        similarity::wup_similarity(self, other, simulate_root)
    }

    /// Resnik similarity (`IC(lcs)`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn res_similarity(&self, other: &Synset, ic: &WordNetIc) -> Result<f64> {
        similarity::res_similarity(self, other, ic)
    }

    /// Jiang-Conrath similarity (`1 / (IC(s1) + IC(s2) - 2 * IC(lcs))`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn jcn_similarity(&self, other: &Synset, ic: &WordNetIc) -> Result<f64> {
        similarity::jcn_similarity(self, other, ic)
    }

    /// Lin similarity (`2 * IC(lcs) / (IC(s1) + IC(s2))`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn lin_similarity(&self, other: &Synset, ic: &WordNetIc) -> Result<f64> {
        similarity::lin_similarity(self, other, ic)
    }
}

impl PartialEq for Synset {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.name() == other.name()
    }
}

impl Eq for Synset {}

impl PartialOrd for Synset {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Synset {
    fn cmp(&self, other: &Self) -> Ordering {
        self.name()
            .cmp(other.name())
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl Hash for Synset {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name().hash(state);
        self.id.hash(state);
    }
}

impl fmt::Debug for Synset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Synset('{}')", self.name())
    }
}

impl fmt::Display for Synset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Synset('{}')", self.name())
    }
}

// DD:DQ-84 — Implement Lemma as a cheap Clone + Send + Sync handle over Arc<WordNetStore>.
/// Handle to a single WordNet lemma backed by `Arc<WordNetStore>`.
#[derive(Clone)]
pub struct Lemma {
    key: LemmaKey,
    lemma_index: Option<usize>,
    store: Arc<WordNetStore>,
}

impl Lemma {
    /// Return the [`LemmaKey`] identifying this lemma.
    pub fn lemma_key(&self) -> &LemmaKey {
        &self.key
    }

    /// Return the lemma surface name.
    pub fn name(&self) -> &str {
        &self.key.name
    }

    /// Return the ISO 639-3 language code of this lemma (`"eng"` for Princeton WordNet).
    pub fn lang(&self) -> &str {
        &self.key.lang
    }

    /// Return the owning [`Synset`] handle.
    pub fn synset(&self) -> Synset {
        Synset::from_parts(self.key.synset_id, Arc::clone(&self.store))
    }

    /// Return the WordNet sense key (for example `"eat%2:34:02::"`), if English.
    pub fn key(&self) -> Option<&str> {
        let idx = self.lemma_index?;
        self.store
            .get_synset(self.key.synset_id)
            .and_then(|r| r.lemmas.get(idx))
            .map(|l| l.key.as_str())
    }

    /// Return the optional syntactic marker for adjectives (for example `"(p)"`).
    pub fn syntactic_marker(&self) -> Option<&str> {
        let idx = self.lemma_index?;
        self.store
            .get_synset(self.key.synset_id)
            .and_then(|r| r.lemmas.get(idx))
            .and_then(|l| l.syntactic_marker.as_deref())
    }

    /// Return the verb frame IDs applicable to this lemma.
    pub fn frame_ids(&self) -> &[usize] {
        let Some(idx) = self.lemma_index else {
            return &[];
        };
        self.store
            .get_synset(self.key.synset_id)
            .and_then(|r| r.lemmas.get(idx))
            .map(|l| l.frame_ids.as_slice())
            .unwrap_or(&[])
    }

    /// Return formatted verb frame strings applicable to this lemma.
    pub fn frame_strings(&self) -> &[String] {
        let Some(idx) = self.lemma_index else {
            return &[];
        };
        self.store
            .get_synset(self.key.synset_id)
            .and_then(|r| r.lemmas.get(idx))
            .map(|l| l.frame_strings.as_slice())
            .unwrap_or(&[])
    }

    /// Return the WordNet frequency count from `cntlist.rev` (`0` for non-English or absent keys).
    pub fn count(&self) -> u64 {
        let Some(idx) = self.lemma_index else {
            return 0;
        };
        self.store
            .get_synset(self.key.synset_id)
            .and_then(|r| r.lemmas.get(idx))
            .map(|l| l.count)
            .unwrap_or(0)
    }

    fn related(&self, symbol: &str) -> Vec<Lemma> {
        let Some(idx) = self.lemma_index else {
            return Vec::new();
        };
        let Some(rec) = self.store.get_synset(self.key.synset_id) else {
            return Vec::new();
        };
        let Some(targets) = rec.lemma_pointers.get(&(idx, symbol.to_owned())) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for ptr in targets {
            if let Some(target_id) = self.store.resolve_id(ptr.pos, ptr.offset)
                && let Some(target_ss) = self.store.get_synset(target_id)
                && let Some(target_lem) = target_ss.lemmas.get(ptr.target_lemma_index)
            {
                out.push(Lemma {
                    key: LemmaKey {
                        synset_id: target_id,
                        name: target_lem.name.clone(),
                        lang: "eng".to_owned(),
                    },
                    lemma_index: Some(ptr.target_lemma_index),
                    store: Arc::clone(&self.store),
                });
            }
        }
        out
    }

    /// Lexical antonyms (`!`).
    pub fn antonyms(&self) -> Vec<Lemma> {
        self.related("!")
    }

    /// Derivationally related forms (`+`).
    pub fn derivationally_related_forms(&self) -> Vec<Lemma> {
        self.related("+")
    }

    /// Pertainyms (`\`).
    pub fn pertainyms(&self) -> Vec<Lemma> {
        self.related("\\")
    }
}

impl PartialEq for Lemma {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl Eq for Lemma {}

impl PartialOrd for Lemma {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Lemma {
    fn cmp(&self, other: &Self) -> Ordering {
        let a_ss = self.synset();
        let b_ss = other.synset();
        a_ss.name()
            .cmp(b_ss.name())
            .then_with(|| self.key.name.cmp(&other.key.name))
            .then_with(|| self.key.lang.cmp(&other.key.lang))
    }
}

impl Hash for Lemma {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key.hash(state);
    }
}

impl fmt::Debug for Lemma {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Lemma('{}.{}')", self.synset().name(), self.key.name)
    }
}

impl fmt::Display for Lemma {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Lemma('{}.{}')", self.synset().name(), self.key.name)
    }
}

// DD:DQ-84 — Hold an immutable Arc<WordNetStore> inside WordNetCorpusReader for Send + Sync sharing.
// DD:DQ-85 — Support WordNet 3.0/3.1 loading, OMW-1.4 multilingual queries, morphy, and IC computation.
/// Thread-safe, stateless-global-free WordNet 3.0/3.1 lexical database reader.
#[derive(Debug, Clone)]
pub struct WordNetCorpusReader {
    root: CorpusRoot,
    store: Arc<WordNetStore>,
}

impl WordNetCorpusReader {
    /// Load a WordNet corpus from `root` with default [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(root: CorpusRoot) -> Result<Self> {
        Self::with_options(root, None, None, CorpusLimits::default())
    }

    /// Load a WordNet corpus from `root` with optional OMW-1.4 root, optional WordNet 3.0 sense
    /// mapping root (for WordNet 3.1 + OMW-1.4), and explicit [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        omw_root: Option<CorpusRoot>,
        wn30_sense_root: Option<&CorpusRoot>,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let store = WordNetStore::load(&root, omw_root, wn30_sense_root, &limits)?;
        Ok(Self {
            root,
            store: Arc::new(store),
        })
    }

    /// Return a new [`WordNetCorpusReader`] over the same WordNet root with an attached OMW-1.4 root.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_omw_root(
        &self,
        omw_root: CorpusRoot,
        wn30_sense_root: Option<&CorpusRoot>,
    ) -> Result<Self> {
        Self::with_options(
            self.root.clone(),
            Some(omw_root),
            wn30_sense_root,
            self.store.corpus_limits.clone(),
        )
    }

    pub(crate) fn store_arc(&self) -> Arc<WordNetStore> {
        Arc::clone(&self.store)
    }

    /// Return the WordNet limits active on this reader.
    pub fn wordnet_limits(&self) -> WordNetLimits {
        self.store.limits
    }

    /// Return the detected WordNet version string (for example `"3.0"` or `"3.1"`).
    pub fn version(&self) -> &str {
        &self.store.version
    }

    /// Return the lexicographer file names loaded from `lexnames`.
    pub fn lexnames(&self) -> &[String] {
        &self.store.lexnames
    }

    /// Return the sorted list of supported ISO 639-3 languages (`"eng"` plus attached OMW-1.4 languages).
    pub fn langs(&self) -> Vec<String> {
        let mut out: BTreeSet<String> = BTreeSet::new();
        out.insert("eng".to_owned());
        for lang in self.store.omw_langs.keys() {
            out.insert(lang.clone());
        }
        out.into_iter().collect()
    }

    /// Look up a synset by `<lemma>.<pos>.<nn>` name (for example `"dog.n.01"` or `"go.v.21"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn synset(&self, name: &str) -> Result<Synset> {
        let lower = name.to_lowercase();
        let parts: Vec<&str> = lower.rsplitn(3, '.').collect();
        if parts.len() != 3 {
            return Err(NltkError::domain(
                "wordnet",
                format!("invalid synset name `{name}`; expected `<lemma>.<pos>.<nn>`"),
            ));
        }
        let sense_str = parts[0];
        let pos_str = parts[1];
        let lemma = parts[2];

        let pos = WordNetPos::from_code(pos_str)?;
        let sense_num = sense_str.parse::<usize>().map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!("invalid sense number `{sense_str}` in synset name `{name}`"),
            )
        })?;
        if sense_num == 0 {
            return Err(NltkError::domain(
                "wordnet",
                format!("sense number in `{name}` must be >= 1"),
            ));
        }

        let offsets = self
            .store
            .lemma_pos_offset_map
            .get(lemma)
            .and_then(|m| m.get(&pos))
            .ok_or_else(|| {
                NltkError::domain(
                    "wordnet",
                    format!("no lemma `{lemma}` with part of speech `{pos}`"),
                )
            })?;
        let Some(&offset) = offsets.get(sense_num - 1) else {
            return Err(NltkError::domain(
                "wordnet",
                format!(
                    "lemma `{lemma}` with part of speech `{pos}` only has {} sense(s)",
                    offsets.len()
                ),
            ));
        };

        let Some(id) = self.store.resolve_id(pos, offset) else {
            return Err(NltkError::domain(
                "wordnet",
                format!("synset offset `{offset}` not found for `{name}`"),
            ));
        };
        if pos == WordNetPos::AdjectiveSatellite && id.pos == WordNetPos::Adjective {
            return Err(NltkError::domain(
                "wordnet",
                format!(
                    "adjective satellite requested but only plain adjective found for `{lemma}`"
                ),
            ));
        }
        Ok(Synset::from_parts(id, Arc::clone(&self.store)))
    }

    /// Look up a synset by part of speech and byte offset.
    pub fn synset_from_pos_and_offset(&self, pos: WordNetPos, offset: u32) -> Option<Synset> {
        self.store
            .resolve_id(pos, offset)
            .map(|id| Synset::from_parts(id, Arc::clone(&self.store)))
    }

    /// Look up a synset from a `"00001740-n"` offset-pos string (`of2ss`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn of2ss(&self, offset_pos: &str) -> Result<Option<Synset>> {
        let Some((off_str, pos_str)) = offset_pos.split_once('-') else {
            return Err(NltkError::invalid_argument(
                "offset_pos",
                format!("invalid offset-pos `{offset_pos}`; expected `<offset>-<pos>`"),
            ));
        };
        let offset = off_str.parse::<u32>().map_err(|_| {
            NltkError::invalid_argument(
                "offset_pos",
                format!("invalid offset `{off_str}` in `{offset_pos}`"),
            )
        })?;
        let pos = WordNetPos::from_code(pos_str)?;
        Ok(self.synset_from_pos_and_offset(pos, offset))
    }

    /// Format a synset as an 8-digit `"00001740-n"` offset-pos string (`ss2of`).
    pub fn ss2of(&self, synset: &Synset) -> String {
        synset.id().to_string()
    }

    /// Look up a [`Lemma`] by `<synset_name>.<lemma_name>` in English (for example `"eat.v.03.eat"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn lemma(&self, name: &str) -> Result<Lemma> {
        self.lemma_in_lang(name, "eng")
    }

    /// Look up a [`Lemma`] by `<synset_name>.<lemma_name>` in `lang`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn lemma_in_lang(&self, name: &str, lang: &str) -> Result<Lemma> {
        let (synset_name, lemma_name) = split_lemma_spec(name).ok_or_else(|| {
            NltkError::domain(
                "wordnet",
                format!(
                    "invalid lemma specification `{name}`; expected `<word>.<pos>.<nn>.<lemma>`"
                ),
            )
        })?;
        let ss = self.synset(synset_name)?;
        let lemmas = ss.lemmas_in_lang(lang)?;
        for lem in lemmas {
            if lem.name() == lemma_name {
                return Ok(lem);
            }
        }
        Err(NltkError::domain(
            "wordnet",
            format!("no lemma `{lemma_name}` in `{synset_name}` (lang `{lang}`)"),
        ))
    }

    /// Look up an English [`Lemma`] from its WordNet sense key (case-insensitive, for example `"eat%2:34:02::"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn lemma_from_key(&self, sense_key: &str) -> Result<Lemma> {
        let lower = sense_key.to_lowercase();
        let Some(&(synset_id, lemma_idx)) = self.store.sense_key_map.get(&lower) else {
            return Err(NltkError::domain(
                "wordnet",
                format!("no lemma found for sense key `{sense_key}`"),
            ));
        };
        let Some(rec) = self.store.get_synset(synset_id) else {
            return Err(NltkError::domain(
                "wordnet",
                format!("synset `{synset_id}` missing for sense key `{sense_key}`"),
            ));
        };
        let Some(lem) = rec.lemmas.get(lemma_idx) else {
            return Err(NltkError::domain(
                "wordnet",
                format!("lemma index `{lemma_idx}` missing for sense key `{sense_key}`"),
            ));
        };
        Ok(Lemma {
            key: LemmaKey {
                synset_id,
                name: lem.name.clone(),
                lang: "eng".to_owned(),
            },
            lemma_index: Some(lemma_idx),
            store: Arc::clone(&self.store),
        })
    }

    /// Look up a [`Synset`] from a WordNet sense key (for example `"driving%1:04:03::"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn synset_from_sense_key(&self, sense_key: &str) -> Result<Synset> {
        Ok(self.lemma_from_key(sense_key)?.synset())
    }

    /// Return all English synsets matching `word` and optional `pos` (using `morphy` with exceptions).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn synsets(&self, word: &str, pos: Option<WordNetPos>) -> Result<Vec<Synset>> {
        self.synsets_with_options(word, pos, "eng", true)
    }

    /// Return all synsets matching `word` and optional `pos` in `lang` (`"eng"` or OMW-1.4).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn synsets_in_lang(
        &self,
        word: &str,
        pos: Option<WordNetPos>,
        lang: &str,
    ) -> Result<Vec<Synset>> {
        self.synsets_with_options(word, pos, lang, true)
    }

    /// Return all synsets matching `word`, optional `pos`, `lang`, and `check_exceptions`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn synsets_with_options(
        &self,
        word: &str,
        pos: Option<WordNetPos>,
        lang: &str,
        check_exceptions: bool,
    ) -> Result<Vec<Synset>> {
        let lower = word.to_lowercase();
        if lang == "eng" {
            let pos_targets: Vec<WordNetPos> = match pos {
                Some(p) => vec![p],
                None => POS_LIST.to_vec(),
            };
            let mut out = Vec::new();
            for p in pos_targets {
                let forms = morphy::morphy_candidates(&self.store, &lower, p, check_exceptions)?;
                for form in forms {
                    if let Some(offsets) = self
                        .store
                        .lemma_pos_offset_map
                        .get(&form)
                        .and_then(|m| m.get(&p))
                    {
                        for &offset in offsets {
                            if let Some(id) = self.store.resolve_id(p, offset) {
                                out.push(Synset::from_parts(id, Arc::clone(&self.store)));
                            }
                        }
                    }
                }
            }
            return Ok(out);
        }

        let data = self.store.get_or_load_omw_lang(lang)?;
        let Some(ids) = data.lemma_to_synsets.get(&lower) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for &id in ids {
            if let Some(filter_pos) = pos {
                let matches_pos = id.pos == filter_pos
                    || (filter_pos == WordNetPos::Adjective
                        && id.pos == WordNetPos::AdjectiveSatellite);
                if !matches_pos {
                    continue;
                }
            }
            out.push(Synset::from_parts(id, Arc::clone(&self.store)));
        }
        Ok(out)
    }

    /// Return all English [`Lemma`] handles matching `word` and optional `pos`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn lemmas(&self, word: &str, pos: Option<WordNetPos>) -> Result<Vec<Lemma>> {
        self.lemmas_in_lang(word, pos, "eng")
    }

    /// Return all [`Lemma`] handles matching `word` and optional `pos` in `lang`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn lemmas_in_lang(
        &self,
        word: &str,
        pos: Option<WordNetPos>,
        lang: &str,
    ) -> Result<Vec<Lemma>> {
        let lower = word.to_lowercase();
        let synsets = self.synsets_in_lang(&lower, pos, lang)?;
        let mut out = Vec::new();
        for ss in synsets {
            for lem in ss.lemmas_in_lang(lang)? {
                if lem.name().to_lowercase() == lower {
                    out.push(lem);
                }
            }
        }
        Ok(out)
    }

    /// Return all English synsets (optionally filtered by `pos`) in deterministic data-file order.
    pub fn all_synsets(&self, pos: Option<WordNetPos>) -> Vec<Synset> {
        let pos_list: Vec<WordNetPos> = match pos {
            Some(p) => vec![p],
            None => POS_LIST.to_vec(),
        };
        let mut out = Vec::new();
        for p in pos_list {
            if let Some(ids) = self.store.synset_order.get(&p) {
                for &id in ids {
                    out.push(Synset::from_parts(id, Arc::clone(&self.store)));
                }
            }
        }
        out
    }

    /// Return all synsets present in `lang` (optionally filtered by `pos`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn all_synsets_in_lang(&self, pos: Option<WordNetPos>, lang: &str) -> Result<Vec<Synset>> {
        if lang == "eng" {
            return Ok(self.all_synsets(pos));
        }
        let data = self.store.get_or_load_omw_lang(lang)?;
        let mut out = Vec::new();
        for &id in data.synset_to_lemmas.keys() {
            if let Some(filter_pos) = pos {
                let matches_pos = id.pos == filter_pos
                    || (filter_pos == WordNetPos::Adjective
                        && id.pos == WordNetPos::AdjectiveSatellite);
                if !matches_pos {
                    continue;
                }
            }
            out.push(Synset::from_parts(id, Arc::clone(&self.store)));
        }
        Ok(out)
    }

    /// Return all English lemma names (optionally filtered by `pos`) in deterministic sorted order.
    pub fn all_lemma_names(&self, pos: Option<WordNetPos>) -> Vec<String> {
        self.store
            .lemma_pos_offset_map
            .iter()
            .filter_map(|(lemma, pos_map)| match pos {
                None => Some(lemma.clone()),
                Some(p) => {
                    if pos_map.get(&p).is_some_and(|v| !v.is_empty()) {
                        Some(lemma.clone())
                    } else {
                        None
                    }
                }
            })
            .collect()
    }

    /// Return all unique lemma names in `lang` (optionally filtered by `pos`), sorted deterministically.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn all_lemma_names_in_lang(
        &self,
        pos: Option<WordNetPos>,
        lang: &str,
    ) -> Result<Vec<String>> {
        if lang == "eng" {
            return Ok(self.all_lemma_names(pos));
        }
        let data = self.store.get_or_load_omw_lang(lang)?;
        let mut names = BTreeSet::new();
        for (&id, lemmas) in &data.synset_to_lemmas {
            if let Some(filter_pos) = pos {
                let matches_pos = id.pos == filter_pos
                    || (filter_pos == WordNetPos::Adjective
                        && id.pos == WordNetPos::AdjectiveSatellite);
                if !matches_pos {
                    continue;
                }
            }
            for lem in lemmas {
                names.insert(lem.clone());
            }
        }
        Ok(names.into_iter().collect())
    }

    /// Return nested sorted synonym lists per sense of `word` in `lang` (excluding `word` itself).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn synonyms(&self, word: &str, lang: &str) -> Result<Vec<Vec<String>>> {
        let synsets = self.synsets_in_lang(word, None, lang)?;
        let mut out = Vec::with_capacity(synsets.len());
        for ss in synsets {
            let mut set: BTreeSet<String> = ss.lemma_names_in_lang(lang)?.into_iter().collect();
            set.remove(word);
            out.push(set.into_iter().collect());
        }
        Ok(out)
    }

    /// Morphological base-form lookup returning the first matching WordNet lemma, if any.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn morphy(
        &self,
        form: &str,
        pos: Option<WordNetPos>,
        check_exceptions: bool,
    ) -> Result<Option<String>> {
        morphy::morphy(&self.store, form, pos, check_exceptions)
    }

    /// Return all candidate base forms found in WordNet for `form` and `pos` (`_morphy`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn morphy_candidates(
        &self,
        form: &str,
        pos: WordNetPos,
        check_exceptions: bool,
    ) -> Result<Vec<String>> {
        morphy::morphy_candidates(&self.store, form, pos, check_exceptions)
    }

    /// Compute a [`WordNetIc`] table from a corpus token stream with optional equal sense weighting and smoothing.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn ic<I, S>(
        &self,
        tokens: I,
        weight_senses_equally: bool,
        smoothing: f64,
    ) -> Result<WordNetIc>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        ic::compute_ic_from_tokens(self, tokens, weight_senses_equally, smoothing)
    }
}

/// Split `<word>.<pos>.<digits>.<lemma>` using the `.<digits>.` sense number separator.
fn split_lemma_spec(spec: &str) -> Option<(&str, &str)> {
    let bytes = spec.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'.' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && j < bytes.len() && bytes[j] == b'.' {
                let synset_name = &spec[..j];
                let lemma_name = &spec[j + 1..];
                if !synset_name.is_empty() && !lemma_name.is_empty() {
                    return Some((synset_name, lemma_name));
                }
            }
        }
        i += 1;
    }
    None
}
