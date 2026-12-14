//! Immutable `Send + Sync` internal storage for WordNet 3.0/3.1 and OMW-1.4 indexes.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use nltk_resf_infra::{NltkError, Result};

use crate::encoding::CorpusEncoding;
use crate::limits::{CorpusLimits, WordNetLimits};
use crate::reader::api::CorpusRoot;

use super::{POS_LIST, SynsetId, VERB_FRAME_STRINGS, WordNetPos};

/// Pointer target stored inside a synset record (semantic relation, `0000` source/target).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RawSynsetPointer {
    pub(crate) pos: WordNetPos,
    pub(crate) offset: u32,
}

/// Pointer target stored for a specific lexical lemma (`sstt != 0000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RawLemmaPointer {
    pub(crate) pos: WordNetPos,
    pub(crate) offset: u32,
    pub(crate) target_lemma_index: usize,
}

/// Pure value record representing one English lemma in a synset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LemmaRecord {
    pub(crate) name: String,
    pub(crate) lexname_index: usize,
    pub(crate) lex_id: u32,
    pub(crate) syntactic_marker: Option<String>,
    pub(crate) frame_ids: Vec<usize>,
    pub(crate) frame_strings: Vec<String>,
    pub(crate) key: String,
    pub(crate) count: u64,
}

/// Pure value record representing one WordNet synset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SynsetRecord {
    pub(crate) id: SynsetId,
    pub(crate) name: String,
    pub(crate) lexname: String,
    pub(crate) definition: String,
    pub(crate) examples: Vec<String>,
    pub(crate) frame_ids: Vec<usize>,
    pub(crate) lemmas: Vec<LemmaRecord>,
    pub(crate) pointers: BTreeMap<String, BTreeSet<RawSynsetPointer>>,
    pub(crate) lemma_pointers: BTreeMap<(usize, String), Vec<RawLemmaPointer>>,
}

/// Parsed OMW-1.4 language data for a single language code.
#[derive(Debug, Clone, Default)]
pub(crate) struct OmwLangData {
    /// Map from synset ID (`SynsetId`) to ordered list of lemma names in this language.
    pub(crate) synset_to_lemmas: BTreeMap<SynsetId, Vec<String>>,
    /// Map from lowercased lemma name to ordered list of synset IDs in this language.
    pub(crate) lemma_to_synsets: BTreeMap<String, Vec<SynsetId>>,
    /// Map from synset ID to definitions in this language.
    pub(crate) synset_to_defs: BTreeMap<SynsetId, Vec<String>>,
    /// Map from synset ID to examples in this language.
    pub(crate) synset_to_exes: BTreeMap<SynsetId, Vec<String>>,
}

/// Lazy thread-safe slot for a single OMW-1.4 language tab file.
#[derive(Debug)]
pub(crate) struct OmwLangSlot {
    pub(crate) fileid: String,
    pub(crate) base_lang: String,
    pub(crate) loaded: OnceLock<OmwLangData>,
}

// DD:DQ-84 — Keep pure value records and primitive IDs inside immutable Arc<WordNetStore> with zero reference cycles.
// DD:F-3 — Use BTreeMap/BTreeSet throughout WordNetStore for complete determinism and Send + Sync safety.
/// Immutable indexed storage backing [`super::WordNetCorpusReader`], [`super::Synset`], and [`super::Lemma`].
#[derive(Debug)]
pub(crate) struct WordNetStore {
    pub(crate) version: String,
    pub(crate) lexnames: Vec<String>,
    pub(crate) synsets: BTreeMap<SynsetId, SynsetRecord>,
    /// Ordered synset IDs per POS (`data.<pos>` order; `Adjective` includes both `a` and `s`).
    pub(crate) synset_order: BTreeMap<WordNetPos, Vec<SynsetId>>,
    /// Map `lowercase_lemma -> pos -> Vec<offset>` (mirrors WordNet `index.<pos>`).
    pub(crate) lemma_pos_offset_map: BTreeMap<String, BTreeMap<WordNetPos, Vec<u32>>>,
    /// Map `pos -> inflected_form -> Vec<base_forms>` (from `<pos>.exc`).
    pub(crate) exception_map: BTreeMap<WordNetPos, BTreeMap<String, Vec<String>>>,
    /// Map `lowercase_sense_key -> (SynsetId, lemma_index)`.
    pub(crate) sense_key_map: BTreeMap<String, (SynsetId, usize)>,
    /// Cached taxonomy max depth per `(WordNetPos, simulate_root)` for `lch_similarity`.
    pub(crate) max_depth_cache: BTreeMap<(WordNetPos, bool), OnceLock<usize>>,
    /// Optional OMW-1.4 corpus root.
    pub(crate) omw_root: Option<CorpusRoot>,
    /// Available OMW language slots (`lang -> OmwLangSlot`).
    pub(crate) omw_langs: BTreeMap<String, OmwLangSlot>,
    /// Optional mapping from WordNet 3.0 `"00001740-n"` keys to current-version `SynsetId`s (for WordNet 3.1 + OMW-1.4).
    pub(crate) wn30_to_current: Option<BTreeMap<String, SynsetId>>,
    pub(crate) corpus_limits: CorpusLimits,
    pub(crate) limits: WordNetLimits,
}

impl WordNetStore {
    /// Load and index a WordNet 3.0/3.1 corpus root with optional OMW-1.4 and 3.0 sense mapping roots.
    pub(crate) fn load(
        root: &CorpusRoot,
        omw_root: Option<CorpusRoot>,
        wn30_sense_root: Option<&CorpusRoot>,
        limits: &CorpusLimits,
    ) -> Result<Self> {
        let lexnames = load_lexnames(root, limits)?;
        let counts = load_cntlist_optional(root, limits)?;
        let exception_map = load_exceptions(root, limits)?;

        // Pass 1: parse data.<pos> files into raw records and track satellite offsets.
        let mut raw_synsets: BTreeMap<SynsetId, RawSynsetParsed> = BTreeMap::new();
        let mut satellite_offsets: BTreeSet<u32> = BTreeSet::new();
        let mut synset_order: BTreeMap<WordNetPos, Vec<SynsetId>> = BTreeMap::new();
        for pos in [
            WordNetPos::Noun,
            WordNetPos::Verb,
            WordNetPos::Adjective,
            WordNetPos::AdjectiveSatellite,
            WordNetPos::Adverb,
        ] {
            synset_order.insert(pos, Vec::new());
        }

        let mut detected_version = String::from("3.0");
        for pos in POS_LIST {
            let fileid = format!("data.{}", pos_file_suffix(pos));
            let Some(raw_bytes) = root.read_bytes_optional(&fileid, limits)? else {
                continue;
            };
            let text = CorpusEncoding::Utf8.decode_bytes(&raw_bytes)?;
            if pos == WordNetPos::Adjective
                && let Some(ver) = extract_wordnet_version(&text)
            {
                detected_version = ver;
            }

            for (line_idx, line) in text.lines().enumerate() {
                if line.is_empty() || line.starts_with(' ') {
                    continue;
                }
                let parsed = parse_data_line(line, &lexnames, &fileid, line_idx + 1)?;
                let id = parsed.id;
                if id.pos == WordNetPos::AdjectiveSatellite {
                    satellite_offsets.insert(id.offset);
                    if let Some(list) = synset_order.get_mut(&WordNetPos::Adjective) {
                        list.push(id);
                    }
                    if let Some(list) = synset_order.get_mut(&WordNetPos::AdjectiveSatellite) {
                        list.push(id);
                    }
                } else if let Some(list) = synset_order.get_mut(&id.pos) {
                    list.push(id);
                }
                raw_synsets.insert(id, parsed);
            }
        }

        // Pass 2: parse index.<pos> files to populate lemma -> pos -> offsets.
        let mut lemma_pos_offset_map: BTreeMap<String, BTreeMap<WordNetPos, Vec<u32>>> =
            BTreeMap::new();
        for pos in POS_LIST {
            let fileid = format!("index.{}", pos_file_suffix(pos));
            let Some(raw_bytes) = root.read_bytes_optional(&fileid, limits)? else {
                continue;
            };
            let text = CorpusEncoding::Utf8.decode_bytes(&raw_bytes)?;
            for (line_idx, line) in text.lines().enumerate() {
                if line.is_empty() || line.starts_with(' ') {
                    continue;
                }
                let (lemma, entry_pos, offsets) = parse_index_line(line, &fileid, line_idx + 1)?;
                let pos_map = lemma_pos_offset_map.entry(lemma).or_default();
                if entry_pos == WordNetPos::Adjective {
                    let sat_offsets: Vec<u32> = offsets
                        .iter()
                        .copied()
                        .filter(|off| satellite_offsets.contains(off))
                        .collect();
                    pos_map.insert(WordNetPos::AdjectiveSatellite, sat_offsets);
                }
                pos_map.insert(entry_pos, offsets);
            }
        }

        // Pass 3: finalize sense keys, lemma counts, and canonical synset names.
        let mut synsets: BTreeMap<SynsetId, SynsetRecord> = BTreeMap::new();
        let mut sense_key_map: BTreeMap<String, (SynsetId, usize)> = BTreeMap::new();

        for (id, raw) in &raw_synsets {
            let mut head_name = String::new();
            let mut head_id = String::new();
            if id.pos == WordNetPos::AdjectiveSatellite
                && let Some(sim_targets) = raw.pointers.get("&")
                && let Some(first_target) = sim_targets.iter().next()
                && let Some(head_ss) =
                    resolve_raw_synset(&raw_synsets, first_target.pos, first_target.offset)
                && let Some(first_head_lemma) = head_ss.lemmas.first()
            {
                head_name = first_head_lemma.name.clone();
                head_id = format!("{:02}", first_head_lemma.lex_id);
            }

            let mut finalized_lemmas = Vec::with_capacity(raw.lemmas.len());
            for (lemma_idx, lem) in raw.lemmas.iter().enumerate() {
                let key = format!(
                    "{}%{}:{:02}:{:02}:{}:{}",
                    lem.name,
                    id.pos.pos_number(),
                    lem.lexname_index,
                    lem.lex_id,
                    head_name,
                    head_id
                )
                .to_lowercase();
                let count = counts.get(&key).copied().unwrap_or(0);
                sense_key_map.insert(key.clone(), (*id, lemma_idx));
                finalized_lemmas.push(LemmaRecord {
                    name: lem.name.clone(),
                    lexname_index: lem.lexname_index,
                    lex_id: lem.lex_id,
                    syntactic_marker: lem.syntactic_marker.clone(),
                    frame_ids: lem.frame_ids.clone(),
                    frame_strings: lem.frame_strings.clone(),
                    key,
                    count,
                });
            }

            let first_lemma_lower = finalized_lemmas
                .first()
                .map(|l| l.name.to_lowercase())
                .unwrap_or_else(|| format!("synset_{:08}", id.offset));
            let sense_num = lemma_pos_offset_map
                .get(&first_lemma_lower)
                .and_then(|m| m.get(&id.pos))
                .and_then(|offs| offs.iter().position(|o| *o == id.offset))
                .map(|idx| idx + 1)
                .unwrap_or(1);
            let canonical_name =
                format!("{first_lemma_lower}.{}.{:02}", id.pos.as_str(), sense_num);

            synsets.insert(
                *id,
                SynsetRecord {
                    id: *id,
                    name: canonical_name,
                    lexname: raw.lexname.clone(),
                    definition: raw.definition.clone(),
                    examples: raw.examples.clone(),
                    frame_ids: raw.frame_ids.clone(),
                    lemmas: finalized_lemmas,
                    pointers: raw.pointers.clone(),
                    lemma_pointers: raw.lemma_pointers.clone(),
                },
            );
        }

        // Optional index.sense supplementation (ensures sense_key lookups work even when head_id differs).
        if let Some(raw_bytes) = root.read_bytes_optional("index.sense", limits)? {
            let text = CorpusEncoding::Utf8.decode_bytes(&raw_bytes)?;
            for line in text.lines() {
                let mut parts = line.split_whitespace();
                let Some(raw_key) = parts.next() else {
                    continue;
                };
                let Some(offset_str) = parts.next() else {
                    continue;
                };
                let Ok(offset) = offset_str.parse::<u32>() else {
                    continue;
                };
                let key = raw_key.to_lowercase();
                if sense_key_map.contains_key(&key) {
                    continue;
                }
                if let Some((lemma_part, rest)) = key.split_once('%')
                    && let Some(pos_num_str) = rest.split(':').next()
                    && let Ok(pos_num) = pos_num_str.parse::<u8>()
                    && let Ok(pos) = WordNetPos::from_pos_number(pos_num)
                {
                    let target_id = resolve_synset_id(&synsets, pos, offset);
                    if let Some(tid) = target_id
                        && let Some(rec) = synsets.get(&tid)
                        && let Some(lidx) = rec
                            .lemmas
                            .iter()
                            .position(|l| l.name.to_lowercase() == lemma_part)
                    {
                        sense_key_map.insert(key, (tid, lidx));
                    }
                }
            }
        }

        // Optional 3.0 -> current version mapping (for WordNet 3.1 + OMW-1.4).
        let wn30_to_current = if let Some(wn30_root) = wn30_sense_root {
            Some(build_wn30_offset_map(wn30_root, &sense_key_map, limits)?)
        } else {
            None
        };

        // Optional OMW-1.4 language provenance discovery.
        let mut omw_langs: BTreeMap<String, OmwLangSlot> = BTreeMap::new();
        if let Some(ref omw) = omw_root {
            let files = omw.list_files(limits)?;
            let mut seen_langs: BTreeSet<String> = BTreeSet::new();
            seen_langs.insert("eng".to_owned());
            for fileid in files {
                if !fileid.ends_with(".tab") {
                    continue;
                }
                let Some((prov, filename)) = fileid.rsplit_once('/') else {
                    continue;
                };
                let stem = filename.trim_end_matches(".tab");
                let Some(base_lang) = stem.rsplit('-').next() else {
                    continue;
                };
                if base_lang.len() != 3 {
                    continue;
                }
                let lang_key = if seen_langs.contains(base_lang) || prov == "cldr" || prov == "wikt"
                {
                    format!("{base_lang}_{prov}")
                } else {
                    base_lang.to_owned()
                };
                let base_lang_owned = base_lang.to_owned();
                seen_langs.insert(lang_key.clone());
                omw_langs.insert(
                    lang_key,
                    OmwLangSlot {
                        fileid,
                        base_lang: base_lang_owned,
                        loaded: OnceLock::new(),
                    },
                );
            }
        }

        let mut max_depth_cache = BTreeMap::new();
        for pos in [
            WordNetPos::Noun,
            WordNetPos::Verb,
            WordNetPos::Adjective,
            WordNetPos::AdjectiveSatellite,
            WordNetPos::Adverb,
        ] {
            max_depth_cache.insert((pos, false), OnceLock::new());
            max_depth_cache.insert((pos, true), OnceLock::new());
        }

        Ok(Self {
            version: detected_version,
            lexnames,
            synsets,
            synset_order,
            lemma_pos_offset_map,
            exception_map,
            sense_key_map,
            max_depth_cache,
            omw_root,
            omw_langs,
            wn30_to_current,
            corpus_limits: limits.clone(),
            limits: limits.wordnet_limits,
        })
    }

    /// Resolve `(pos, offset)` to a stored [`SynsetId`], normalizing `Adjective` lookups that hit a satellite synset.
    pub(crate) fn resolve_id(&self, pos: WordNetPos, offset: u32) -> Option<SynsetId> {
        resolve_synset_id(&self.synsets, pos, offset)
    }

    /// Borrow a [`SynsetRecord`] by exact [`SynsetId`].
    pub(crate) fn get_synset(&self, id: SynsetId) -> Option<&SynsetRecord> {
        self.synsets.get(&id)
    }

    /// Return all broader (hypernym + noun instance-hypernym) synset IDs for `id`.
    pub(crate) fn broader_ids(&self, id: SynsetId) -> Vec<SynsetId> {
        let Some(rec) = self.synsets.get(&id) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        if let Some(targets) = rec.pointers.get("@") {
            for t in targets {
                if let Some(resolved) = self.resolve_id(t.pos, t.offset) {
                    out.push(resolved);
                }
            }
        }
        if id.pos == WordNetPos::Noun
            && let Some(targets) = rec.pointers.get("@i")
        {
            for t in targets {
                if let Some(resolved) = self.resolve_id(t.pos, t.offset) {
                    out.push(resolved);
                }
            }
        }
        out
    }

    /// Whether synsets of `pos` need a simulated root in taxonomy metrics (false for WordNet 3.0+ nouns).
    pub(crate) fn needs_root(&self, pos: WordNetPos) -> bool {
        !(pos == WordNetPos::Noun && self.version != "1.6")
    }

    /// Load or borrow parsed OMW-1.4 data for `lang`.
    pub(crate) fn get_or_load_omw_lang(&self, lang: &str) -> Result<&OmwLangData> {
        let Some(omw_root) = &self.omw_root else {
            return Err(NltkError::domain(
                "wordnet",
                format!("OMW data is not attached; language `{lang}` is not available"),
            ));
        };
        let Some(slot) = self.omw_langs.get(lang) else {
            return Err(NltkError::domain(
                "wordnet",
                format!("language `{lang}` is not supported by attached OMW data"),
            ));
        };
        if let Some(existing) = slot.loaded.get() {
            return Ok(existing);
        }

        let parsed = self.parse_omw_tab_file(omw_root, &slot.fileid, &slot.base_lang)?;
        // Benign race: if another thread initialized concurrently, OnceLock keeps the first value.
        if slot.loaded.set(parsed).is_err() {
            // Another thread won the initialization race; fall through to read its value.
        }
        slot.loaded.get().ok_or_else(|| {
            NltkError::domain(
                "wordnet",
                format!("failed to initialize OMW cache for `{lang}`"),
            )
        })
    }

    fn parse_omw_tab_file(
        &self,
        omw_root: &CorpusRoot,
        fileid: &str,
        base_lang: &str,
    ) -> Result<OmwLangData> {
        let bytes = omw_root.read_bytes(fileid, &self.corpus_limits)?;
        let text = CorpusEncoding::Utf8.decode_bytes(&bytes)?;
        let mut data = OmwLangData::default();

        for line in text.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() < 3 {
                continue;
            }
            let offset_pos = fields[0].trim();
            let label = fields[1].trim();
            let raw_val = match fields.last() {
                Some(v) => *v,
                None => continue,
            };

            let target_id = if let Some(ref map30) = self.wn30_to_current {
                match map30.get(offset_pos) {
                    Some(id) => *id,
                    None => continue,
                }
            } else {
                match parse_offset_pos(offset_pos) {
                    Some((pos, offset)) => match self.resolve_id(pos, offset) {
                        Some(id) => id,
                        None => continue,
                    },
                    None => continue,
                }
            };

            let (prefix_lang, attr) = match label.split_once(':') {
                Some((l, a)) => (Some(l), a),
                None => (None, label),
            };
            if let Some(pl) = prefix_lang
                && pl != base_lang
            {
                continue;
            }

            match attr {
                "lemma" => {
                    let lemma = raw_val.trim().replace(' ', "_");
                    if lemma.is_empty() {
                        continue;
                    }
                    let lower = lemma.to_lowercase();
                    let by_lemma = data.lemma_to_synsets.entry(lower).or_default();
                    if !by_lemma.contains(&target_id) {
                        by_lemma.push(target_id);
                    }
                    let by_ss = data.synset_to_lemmas.entry(target_id).or_default();
                    if !by_ss.contains(&lemma) {
                        by_ss.push(lemma);
                    }
                }
                "def" => {
                    let val = raw_val.trim().to_owned();
                    let defs = data.synset_to_defs.entry(target_id).or_default();
                    if !defs.contains(&val) {
                        defs.push(val);
                    }
                }
                "exe" => {
                    let val = raw_val.trim().to_owned();
                    let exes = data.synset_to_exes.entry(target_id).or_default();
                    if !exes.contains(&val) {
                        exes.push(val);
                    }
                }
                _ => {}
            }
        }

        Ok(data)
    }

    /// Compute and cache the taxonomy maximum depth for `(pos, simulate_root)`.
    pub(crate) fn taxonomy_max_depth(&self, pos: WordNetPos, simulate_root: bool) -> Result<usize> {
        let Some(cell) = self.max_depth_cache.get(&(pos, simulate_root)) else {
            return Err(NltkError::domain(
                "wordnet",
                format!("unsupported WordNet POS `{pos}` for taxonomy depth"),
            ));
        };
        if let Some(depth) = cell.get() {
            return Ok(*depth);
        }

        let mut max_d = 0usize;
        if let Some(ids) = self.synset_order.get(&pos) {
            let mut memo: BTreeMap<SynsetId, usize> = BTreeMap::new();
            for &id in ids {
                let d = self.compute_synset_max_depth_memo(id, &mut memo)?;
                if d > max_d {
                    max_d = d;
                }
            }
        }
        if simulate_root {
            max_d = max_d.saturating_add(1);
        }
        if cell.set(max_d).is_err() {
            // Another thread cached the same deterministic depth concurrently.
        }
        Ok(max_d)
    }

    fn compute_synset_max_depth_memo(
        &self,
        start: SynsetId,
        memo: &mut BTreeMap<SynsetId, usize>,
    ) -> Result<usize> {
        let mut on_path = BTreeSet::new();
        self.max_depth_dfs(start, &mut on_path, memo)
    }

    fn max_depth_dfs(
        &self,
        node: SynsetId,
        on_path: &mut BTreeSet<SynsetId>,
        memo: &mut BTreeMap<SynsetId, usize>,
    ) -> Result<usize> {
        if let Some(&cached) = memo.get(&node) {
            return Ok(cached);
        }
        if !on_path.insert(node) {
            return Err(NltkError::domain(
                "wordnet",
                format!("hypernym graph cycle detected at `{node}`"),
            ));
        }
        if on_path.len() > self.limits.max_closure_depth + 1 {
            return Err(NltkError::domain(
                "wordnet",
                format!(
                    "hypernym chain depth exceeds max_closure_depth ({})",
                    self.limits.max_closure_depth
                ),
            ));
        }
        let broader = self.broader_ids(node);
        let depth = if broader.is_empty() {
            0
        } else {
            let mut best = 0usize;
            for parent in broader {
                let pd = self.max_depth_dfs(parent, on_path, memo)?;
                let cand = pd.saturating_add(1);
                if cand > best {
                    best = cand;
                }
            }
            best
        };
        on_path.remove(&node);
        memo.insert(node, depth);
        Ok(depth)
    }
}

struct RawLemmaParsed {
    name: String,
    lexname_index: usize,
    lex_id: u32,
    syntactic_marker: Option<String>,
    frame_ids: Vec<usize>,
    frame_strings: Vec<String>,
}

struct RawSynsetParsed {
    id: SynsetId,
    lexname: String,
    definition: String,
    examples: Vec<String>,
    frame_ids: Vec<usize>,
    lemmas: Vec<RawLemmaParsed>,
    pointers: BTreeMap<String, BTreeSet<RawSynsetPointer>>,
    lemma_pointers: BTreeMap<(usize, String), Vec<RawLemmaPointer>>,
}

fn pos_file_suffix(pos: WordNetPos) -> &'static str {
    match pos {
        WordNetPos::Noun => "noun",
        WordNetPos::Verb => "verb",
        WordNetPos::Adjective | WordNetPos::AdjectiveSatellite => "adj",
        WordNetPos::Adverb => "adv",
    }
}

fn resolve_raw_synset(
    map: &BTreeMap<SynsetId, RawSynsetParsed>,
    pos: WordNetPos,
    offset: u32,
) -> Option<&RawSynsetParsed> {
    if let Some(rec) = map.get(&SynsetId { pos, offset }) {
        return Some(rec);
    }
    if pos == WordNetPos::Adjective {
        return map.get(&SynsetId {
            pos: WordNetPos::AdjectiveSatellite,
            offset,
        });
    }
    None
}

fn resolve_synset_id(
    map: &BTreeMap<SynsetId, SynsetRecord>,
    pos: WordNetPos,
    offset: u32,
) -> Option<SynsetId> {
    let direct = SynsetId { pos, offset };
    if map.contains_key(&direct) {
        return Some(direct);
    }
    if pos == WordNetPos::Adjective {
        let sat = SynsetId {
            pos: WordNetPos::AdjectiveSatellite,
            offset,
        };
        if map.contains_key(&sat) {
            return Some(sat);
        }
    }
    None
}

fn parse_offset_pos(raw: &str) -> Option<(WordNetPos, u32)> {
    let (off_str, pos_str) = raw.split_once('-')?;
    let offset = off_str.parse::<u32>().ok()?;
    let pos = WordNetPos::from_code(pos_str).ok()?;
    Some((pos, offset))
}

fn extract_wordnet_version(text: &str) -> Option<String> {
    for line in text.lines().take(64) {
        if !line.starts_with(' ') {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(idx) = lower.find("wordnet ") {
            let after = &line[idx + "wordnet ".len()..];
            let mut tokens = after.split_whitespace();
            if let (Some(ver), Some(next_tok)) = (tokens.next(), tokens.next())
                && next_tok.eq_ignore_ascii_case("copyright")
            {
                return Some(ver.to_owned());
            }
        }
    }
    None
}

fn load_lexnames(root: &CorpusRoot, limits: &CorpusLimits) -> Result<Vec<String>> {
    let Some(bytes) = root.read_bytes_optional("lexnames", limits)? else {
        return Ok(Vec::new());
    };
    let text = CorpusEncoding::Utf8.decode_bytes(&bytes)?;
    let mut lexnames = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 2 {
            return Err(NltkError::domain(
                "wordnet",
                format!("malformed lexnames line {}", idx + 1),
            ));
        }
        let parsed_idx = parts[0].parse::<usize>().map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!("invalid lexnames index at line {}", idx + 1),
            )
        })?;
        if parsed_idx != lexnames.len() {
            return Err(NltkError::domain(
                "wordnet",
                format!(
                    "non-sequential lexnames index {} at line {}",
                    parsed_idx,
                    idx + 1
                ),
            ));
        }
        lexnames.push(parts[1].to_owned());
    }
    Ok(lexnames)
}

fn load_cntlist_optional(
    root: &CorpusRoot,
    limits: &CorpusLimits,
) -> Result<BTreeMap<String, u64>> {
    let mut counts = BTreeMap::new();
    let Some(bytes) = root.read_bytes_optional("cntlist.rev", limits)? else {
        return Ok(counts);
    };
    let text = CorpusEncoding::Utf8.decode_bytes(&bytes)?;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 3 {
            continue;
        }
        if let Ok(cnt) = parts[parts.len() - 1].parse::<u64>() {
            counts.insert(parts[0].to_lowercase(), cnt);
        }
    }
    Ok(counts)
}

fn load_exceptions(
    root: &CorpusRoot,
    limits: &CorpusLimits,
) -> Result<BTreeMap<WordNetPos, BTreeMap<String, Vec<String>>>> {
    let mut map: BTreeMap<WordNetPos, BTreeMap<String, Vec<String>>> = BTreeMap::new();
    for pos in POS_LIST {
        let mut pos_exc = BTreeMap::new();
        let fileid = format!("{}.exc", pos_file_suffix(pos));
        if let Some(bytes) = root.read_bytes_optional(&fileid, limits)? {
            let text = CorpusEncoding::Utf8.decode_bytes(&bytes)?;
            for line in text.lines() {
                let terms: Vec<&str> = line.split_whitespace().collect();
                if terms.len() >= 2 {
                    let key = terms[0].to_owned();
                    let vals = terms[1..].iter().map(|s| (*s).to_owned()).collect();
                    pos_exc.insert(key, vals);
                }
            }
        }
        if pos == WordNetPos::Adjective {
            map.insert(WordNetPos::AdjectiveSatellite, pos_exc.clone());
        }
        map.insert(pos, pos_exc);
    }
    Ok(map)
}

fn next_token<'a>(
    it: &mut std::str::SplitWhitespace<'a>,
    fileid: &str,
    line_num: usize,
    field: &str,
) -> Result<&'a str> {
    it.next().ok_or_else(|| {
        NltkError::domain(
            "wordnet",
            format!("file `{fileid}`, line {line_num}: missing `{field}`"),
        )
    })
}

fn parse_index_line(
    line: &str,
    fileid: &str,
    line_num: usize,
) -> Result<(String, WordNetPos, Vec<u32>)> {
    let mut tokens = line.split_whitespace();

    let lemma = next_token(&mut tokens, fileid, line_num, "lemma")?.to_owned();
    let pos_code = next_token(&mut tokens, fileid, line_num, "pos")?;
    let pos = WordNetPos::from_code(pos_code)?;
    let n_synsets = next_token(&mut tokens, fileid, line_num, "n_synsets")?
        .parse::<usize>()
        .map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!("file `{fileid}`, line {line_num}: invalid synset count"),
            )
        })?;
    if n_synsets == 0 {
        return Err(NltkError::domain(
            "wordnet",
            format!("file `{fileid}`, line {line_num}: synset count must be positive"),
        ));
    }

    let n_pointers = next_token(&mut tokens, fileid, line_num, "n_pointers")?
        .parse::<usize>()
        .map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!("file `{fileid}`, line {line_num}: invalid pointer count"),
            )
        })?;
    for _ in 0..n_pointers {
        next_token(&mut tokens, fileid, line_num, "pointer_symbol")?;
    }

    let n_senses = next_token(&mut tokens, fileid, line_num, "n_senses")?
        .parse::<usize>()
        .map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!("file `{fileid}`, line {line_num}: invalid sense count"),
            )
        })?;
    if n_senses != n_synsets {
        return Err(NltkError::domain(
            "wordnet",
            format!(
                "file `{fileid}`, line {line_num}: n_synsets ({n_synsets}) != n_senses ({n_senses})"
            ),
        ));
    }

    // Ignore tag sense count.
    next_token(&mut tokens, fileid, line_num, "tagsense_cnt")?;

    let mut offsets = Vec::with_capacity(n_synsets);
    for _ in 0..n_synsets {
        let off = next_token(&mut tokens, fileid, line_num, "synset_offset")?
            .parse::<u32>()
            .map_err(|_| {
                NltkError::domain(
                    "wordnet",
                    format!("file `{fileid}`, line {line_num}: invalid synset offset"),
                )
            })?;
        offsets.push(off);
    }

    Ok((lemma, pos, offsets))
}

fn parse_data_line(
    line: &str,
    lexnames: &[String],
    fileid: &str,
    line_num: usize,
) -> Result<RawSynsetParsed> {
    let (columns_str, gloss) = line.split_once('|').ok_or_else(|| {
        NltkError::domain(
            "wordnet",
            format!("file `{fileid}`, line {line_num}: missing `|` gloss separator"),
        )
    })?;

    let (definition, examples) = split_gloss(gloss);

    let mut tokens = columns_str.split_whitespace();

    let offset = next_token(&mut tokens, fileid, line_num, "offset")?
        .parse::<u32>()
        .map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!("file `{fileid}`, line {line_num}: invalid offset"),
            )
        })?;
    let lexname_index = next_token(&mut tokens, fileid, line_num, "lex_filenum")?
        .parse::<usize>()
        .map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!("file `{fileid}`, line {line_num}: invalid lex_filenum"),
            )
        })?;
    let lexname = lexnames
        .get(lexname_index)
        .cloned()
        .unwrap_or_else(|| format!("lex.{lexname_index:02}"));

    let pos = WordNetPos::from_code(next_token(&mut tokens, fileid, line_num, "ss_type")?)?;
    let n_lemmas = usize::from_str_radix(next_token(&mut tokens, fileid, line_num, "w_cnt")?, 16)
        .map_err(|_| {
        NltkError::domain(
            "wordnet",
            format!("file `{fileid}`, line {line_num}: invalid hex lemma count"),
        )
    })?;

    let mut lemmas = Vec::with_capacity(n_lemmas);
    for _ in 0..n_lemmas {
        let raw_name = next_token(&mut tokens, fileid, line_num, "word")?;
        let lex_id = u32::from_str_radix(next_token(&mut tokens, fileid, line_num, "lex_id")?, 16)
            .map_err(|_| {
                NltkError::domain(
                    "wordnet",
                    format!("file `{fileid}`, line {line_num}: invalid hex lex_id"),
                )
            })?;
        let (name, syntactic_marker) = split_syntactic_marker(raw_name);
        lemmas.push(RawLemmaParsed {
            name,
            lexname_index,
            lex_id,
            syntactic_marker,
            frame_ids: Vec::new(),
            frame_strings: Vec::new(),
        });
    }

    let n_pointers = next_token(&mut tokens, fileid, line_num, "p_cnt")?
        .parse::<usize>()
        .map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!("file `{fileid}`, line {line_num}: invalid pointer count"),
            )
        })?;

    let mut pointers: BTreeMap<String, BTreeSet<RawSynsetPointer>> = BTreeMap::new();
    let mut lemma_pointers: BTreeMap<(usize, String), Vec<RawLemmaPointer>> = BTreeMap::new();

    for _ in 0..n_pointers {
        let symbol = next_token(&mut tokens, fileid, line_num, "pointer_symbol")?.to_owned();
        let target_offset = next_token(&mut tokens, fileid, line_num, "target_offset")?
            .parse::<u32>()
            .map_err(|_| {
                NltkError::domain(
                    "wordnet",
                    format!("file `{fileid}`, line {line_num}: invalid pointer target offset"),
                )
            })?;
        let target_pos =
            WordNetPos::from_code(next_token(&mut tokens, fileid, line_num, "target_pos")?)?;
        let src_tgt = next_token(&mut tokens, fileid, line_num, "source_target")?;
        if src_tgt == "0000" {
            pointers
                .entry(symbol)
                .or_default()
                .insert(RawSynsetPointer {
                    pos: target_pos,
                    offset: target_offset,
                });
        } else if src_tgt.len() == 4 {
            let src_hex = &src_tgt[..2];
            let tgt_hex = &src_tgt[2..];
            let src_idx = usize::from_str_radix(src_hex, 16)
                .ok()
                .and_then(|v| v.checked_sub(1))
                .ok_or_else(|| {
                    NltkError::domain(
                        "wordnet",
                        format!("file `{fileid}`, line {line_num}: invalid source lemma index"),
                    )
                })?;
            let tgt_idx = usize::from_str_radix(tgt_hex, 16)
                .ok()
                .and_then(|v| v.checked_sub(1))
                .ok_or_else(|| {
                    NltkError::domain(
                        "wordnet",
                        format!("file `{fileid}`, line {line_num}: invalid target lemma index"),
                    )
                })?;
            if src_idx < lemmas.len() {
                lemma_pointers
                    .entry((src_idx, symbol))
                    .or_default()
                    .push(RawLemmaPointer {
                        pos: target_pos,
                        offset: target_offset,
                        target_lemma_index: tgt_idx,
                    });
            }
        } else {
            return Err(NltkError::domain(
                "wordnet",
                format!(
                    "file `{fileid}`, line {line_num}: malformed pointer source/target `{src_tgt}`"
                ),
            ));
        }
    }

    let mut frame_ids = Vec::new();
    if let Some(frame_cnt_str) = tokens.next() {
        let frame_count = frame_cnt_str.parse::<usize>().map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!("file `{fileid}`, line {line_num}: invalid verb frame count"),
            )
        })?;
        for _ in 0..frame_count {
            let plus = next_token(&mut tokens, fileid, line_num, "frame_plus")?;
            if plus != "+" {
                return Err(NltkError::domain(
                    "wordnet",
                    format!("file `{fileid}`, line {line_num}: expected `+` before verb frame"),
                ));
            }
            let frame_num = next_token(&mut tokens, fileid, line_num, "frame_num")?
                .parse::<usize>()
                .map_err(|_| {
                    NltkError::domain(
                        "wordnet",
                        format!("file `{fileid}`, line {line_num}: invalid verb frame number"),
                    )
                })?;
            let lemma_num =
                usize::from_str_radix(next_token(&mut tokens, fileid, line_num, "lemma_num")?, 16)
                    .map_err(|_| {
                        NltkError::domain(
                            "wordnet",
                            format!(
                                "file `{fileid}`, line {line_num}: invalid hex frame lemma number"
                            ),
                        )
                    })?;
            let fmt_opt = VERB_FRAME_STRINGS.get(frame_num).copied().flatten();
            if lemma_num == 0 {
                frame_ids.push(frame_num);
                for lem in &mut lemmas {
                    lem.frame_ids.push(frame_num);
                    if let Some(fmt) = fmt_opt {
                        lem.frame_strings.push(fmt.replace("%s", &lem.name));
                    }
                }
            } else if let Some(lem) = lemmas.get_mut(lemma_num - 1) {
                lem.frame_ids.push(frame_num);
                if let Some(fmt) = fmt_opt {
                    lem.frame_strings.push(fmt.replace("%s", &lem.name));
                }
            }
        }
    }

    Ok(RawSynsetParsed {
        id: SynsetId { pos, offset },
        lexname,
        definition,
        examples,
        frame_ids,
        lemmas,
        pointers,
        lemma_pointers,
    })
}

/// Linear scan splitting WordNet gloss into `(definition, examples)` without quadratic regexes.
fn split_gloss(gloss: &str) -> (String, Vec<String>) {
    let mut def_buf = String::with_capacity(gloss.len());
    let mut examples = Vec::new();
    let bytes = gloss.as_bytes();
    let mut cursor = 0;

    while let Some(rel_start) = gloss[cursor..].find('"') {
        let start = cursor + rel_start;
        def_buf.push_str(&gloss[cursor..start]);
        let after_open = start + 1;
        if let Some(rel_end) = gloss[after_open..].find('"') {
            let end = after_open + rel_end;
            examples.push(gloss[after_open..end].to_owned());
            cursor = end + 1;
        } else {
            // Unclosed quote: treat remainder as definition text.
            def_buf.push_str(&gloss[start..]);
            cursor = bytes.len();
            break;
        }
    }
    if cursor < gloss.len() {
        def_buf.push_str(&gloss[cursor..]);
    }

    let definition = def_buf
        .trim()
        .trim_matches(|c| c == ';' || c == ' ')
        .to_owned();
    (definition, examples)
}

/// Extract optional trailing syntactic marker such as `"(p)"`, `"(a)"`, `"(ip)"` linearly.
fn split_syntactic_marker(raw: &str) -> (String, Option<String>) {
    if raw.ends_with(')')
        && let Some(open_idx) = raw.rfind('(')
    {
        let marker = &raw[open_idx..];
        if !marker[1..marker.len() - 1].contains('(') {
            return (raw[..open_idx].to_owned(), Some(marker.to_owned()));
        }
    }
    (raw.to_owned(), None)
}

/// Build a deterministic 3.0 `"00001740-n"` -> current `SynsetId` map via shared sense keys.
fn build_wn30_offset_map(
    wn30_root: &CorpusRoot,
    current_sense_keys: &BTreeMap<String, (SynsetId, usize)>,
    limits: &CorpusLimits,
) -> Result<BTreeMap<String, SynsetId>> {
    let Some(bytes) = wn30_root.read_bytes_optional("index.sense", limits)? else {
        return Err(NltkError::domain(
            "wordnet",
            "WordNet 3.0 sense mapping root is missing `index.sense`",
        ));
    };
    let text = CorpusEncoding::Utf8.decode_bytes(&bytes)?;

    let mut source_to_targets: BTreeMap<String, BTreeMap<SynsetId, usize>> = BTreeMap::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(raw_key) = parts.next() else {
            continue;
        };
        let Some(offset_str) = parts.next() else {
            continue;
        };
        let key = raw_key.to_lowercase();
        let Some(&(target_id, _)) = current_sense_keys.get(&key) else {
            continue;
        };
        let Some((_, rest)) = key.split_once('%') else {
            continue;
        };
        let Some(pos_num_str) = rest.split(':').next() else {
            continue;
        };
        let Ok(pos_num) = pos_num_str.parse::<u8>() else {
            continue;
        };
        let Ok(pos) = WordNetPos::from_pos_number(pos_num) else {
            continue;
        };
        let source_key = format!("{offset_str}-{}", pos.as_str());
        *source_to_targets
            .entry(source_key)
            .or_default()
            .entry(target_id)
            .or_insert(0) += 1;
    }

    let mut one_to_one = BTreeMap::new();
    for (source, counts) in source_to_targets {
        if let Some((&best_target, _)) = counts
            .iter()
            .max_by(|(id_a, cnt_a), (id_b, cnt_b)| cnt_a.cmp(cnt_b).then_with(|| id_b.cmp(id_a)))
        {
            if source.ends_with("-s") {
                let adj_alias = format!("{}a", &source[..source.len() - 1]);
                one_to_one.entry(adj_alias).or_insert(best_target);
            }
            one_to_one.insert(source, best_target);
        }
    }
    Ok(one_to_one)
}
