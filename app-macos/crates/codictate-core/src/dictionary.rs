//! Word-boundary-safe bilingual (Danish/English) dictionary and voice snippets engine.
//!
//! Designed specifically to eliminate the preceding-word-eating LCS bug found in
//! naive substring/fuzzy matchers (e.g. `"at GitHub"` -> `"GitHub"` or
//! `"our Kubernetes"` -> `"Kubernetes"`):
//!
//! - **Pass 1 (Exact word/phrase boundary replacements):** Case-insensitive,
//!   NFC-normalized, longest-match-first scan using strict Unicode word boundaries
//!   (never matching inside an alphanumeric/underscore identifier and preserving
//!   adjacent punctuation verbatim).
//! - **Pass 2 (Strictly token-bounded fuzzy matching):** Compares `k`-token fuzzy
//!   entries ONLY against windows of exact length `k`, requiring `len >= 7` chars,
//!   normalized Levenshtein similarity `>= 0.86`, no intervening punctuation, and
//!   explicitly refusing to absorb unrelated short prepositions/stopwords.
//! - **Pass 3 (Voice snippets):** Word-boundary-safe expansion of enabled voice
//!   command triggers.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

/// Embedded default seed of 127 vetted bilingual Danglish entries.
pub const DEFAULT_DANGLISH_DICTIONARY_JSON: &str =
    include_str!("../data/default_dictionary_danglish.json");

/// Minimum Unicode scalar length for fuzzy matching (both candidate and target).
pub const FUZZY_MIN_LEN: usize = 7;

/// Minimum normalized Levenshtein similarity (`1.0 - dist / max_len`) for fuzzy matching.
pub const FUZZY_MIN_SIMILARITY: f64 = 0.86;

/// Minimum per-token similarity for boundary tokens in multi-token fuzzy matches.
const FUZZY_MULTI_TOKEN_EDGE_MIN_SIM: f64 = 0.65;

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DictionaryEntryKind {
    Replacement,
    Fuzzy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DictionaryEntrySource {
    #[default]
    Manual,
    Auto,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DictionaryEntry {
    pub kind: DictionaryEntryKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    pub text: String,
    #[serde(default)]
    pub source: DictionaryEntrySource,
    #[serde(default)]
    pub hits: u64,
}

impl DictionaryEntry {
    pub fn replacement(from: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            kind: DictionaryEntryKind::Replacement,
            from: Some(from.into()),
            text: text.into(),
            source: DictionaryEntrySource::Manual,
            hits: 0,
        }
    }

    pub fn fuzzy(text: impl Into<String>) -> Self {
        Self {
            kind: DictionaryEntryKind::Fuzzy,
            from: None,
            text: text.into(),
            source: DictionaryEntrySource::Manual,
            hits: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnippetEntry {
    pub trigger: String,
    pub expansion: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl SnippetEntry {
    pub fn new(trigger: impl Into<String>, expansion: impl Into<String>) -> Self {
        Self {
            trigger: trigger.into(),
            expansion: expansion.into(),
            enabled: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyResult {
    pub text: String,
    pub exact_replacements: usize,
    pub fuzzy_replacements: usize,
    pub snippet_expansions: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dictionary {
    #[serde(default)]
    pub entries: Vec<DictionaryEntry>,
    #[serde(default)]
    pub snippets: Vec<SnippetEntry>,
    #[serde(default = "default_true", alias = "autoLearn")]
    pub auto_learn: bool,
}

impl Default for Dictionary {
    fn default() -> Self {
        Self::default_danglish()
    }
}

impl Dictionary {
    /// Creates an empty dictionary with no seed entries.
    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
            snippets: Vec::new(),
            auto_learn: true,
        }
    }

    /// Loads the embedded 127-entry vetted Danglish default dictionary.
    pub fn default_danglish() -> Self {
        serde_json::from_str(DEFAULT_DANGLISH_DICTIONARY_JSON).unwrap_or_else(|err| {
            tracing::error!(error = %err, "Failed to parse embedded default Danglish dictionary");
            Self::empty()
        })
    }

    /// Loads a dictionary from disk, falling back to the vetted Danglish default if absent.
    pub fn load_or_default(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default_danglish());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read dictionary at {}", path.display()))?;
        let dict: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse dictionary JSON at {}", path.display()))?;
        Ok(dict)
    }

    /// Atomically persists the dictionary as pretty JSON.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create dictionary directory {}", parent.display())
            })?;
        }
        let json =
            serde_json::to_string_pretty(self).context("failed to serialize dictionary to JSON")?;
        let tmp_path = path.with_extension("json.tmp");
        fs::write(&tmp_path, json)
            .with_context(|| format!("failed to write temp dictionary {}", tmp_path.display()))?;
        fs::rename(&tmp_path, path)
            .with_context(|| format!("failed to rename dictionary into {}", path.display()))?;
        Ok(())
    }

    /// Adds a manual replacement rule (updating existing case-insensitive `from` if present).
    pub fn add_replacement(&mut self, from: impl Into<String>, text: impl Into<String>) {
        let from_nfc: String = from.into().trim().nfc().collect();
        let text_nfc: String = text.into().trim().nfc().collect();
        if from_nfc.is_empty() || text_nfc.is_empty() {
            return;
        }
        let from_lower = from_nfc.to_lowercase();
        if let Some(existing) = self.entries.iter_mut().find(|e| {
            e.kind == DictionaryEntryKind::Replacement
                && e.from
                    .as_deref()
                    .map(|f| f.nfc().collect::<String>().to_lowercase() == from_lower)
                    .unwrap_or(false)
        }) {
            existing.text = text_nfc;
            existing.source = DictionaryEntrySource::Manual;
            return;
        }
        self.entries
            .push(DictionaryEntry::replacement(from_nfc, text_nfc));
    }

    /// Adds a manual fuzzy entry if not already present (case-insensitive).
    pub fn add_fuzzy(&mut self, text: impl Into<String>) {
        let text_nfc: String = text.into().trim().nfc().collect();
        if text_nfc.is_empty() {
            return;
        }
        let lower = text_nfc.to_lowercase();
        if self.entries.iter().any(|e| {
            e.kind == DictionaryEntryKind::Fuzzy
                && e.text.nfc().collect::<String>().to_lowercase() == lower
        }) {
            return;
        }
        self.entries.push(DictionaryEntry::fuzzy(text_nfc));
    }

    /// Adds or updates a voice snippet entry.
    pub fn add_snippet(&mut self, trigger: impl Into<String>, expansion: impl Into<String>) {
        let trigger_nfc: String = trigger.into().trim().nfc().collect();
        let expansion_nfc: String = expansion.into().nfc().collect();
        if trigger_nfc.is_empty() {
            return;
        }
        let lower = trigger_nfc.to_lowercase();
        if let Some(existing) = self
            .snippets
            .iter_mut()
            .find(|s| s.trigger.nfc().collect::<String>().to_lowercase() == lower)
        {
            existing.expansion = expansion_nfc;
            existing.enabled = true;
            return;
        }
        self.snippets
            .push(SnippetEntry::new(trigger_nfc, expansion_nfc));
    }

    /// Attempts to auto-learn a replacement correction, enforcing strict stopword/quality guards.
    /// Returns `true` if added, `false` if rejected or auto-learn is disabled.
    pub fn try_auto_learn(&mut self, from: &str, to: &str) -> bool {
        if !self.auto_learn || !is_safe_auto_learn_candidate(from, to) {
            return false;
        }
        let from_nfc: String = from.trim().nfc().collect();
        let to_nfc: String = to.trim().nfc().collect();
        let from_lower = from_nfc.to_lowercase();

        // Never overwrite an existing manual rule.
        if let Some(existing) = self.entries.iter_mut().find(|e| {
            e.kind == DictionaryEntryKind::Replacement
                && e.from
                    .as_deref()
                    .map(|f| f.nfc().collect::<String>().to_lowercase() == from_lower)
                    .unwrap_or(false)
        }) {
            if existing.source == DictionaryEntrySource::Manual {
                return false;
            }
            existing.text = to_nfc;
            return true;
        }

        self.entries.push(DictionaryEntry {
            kind: DictionaryEntryKind::Replacement,
            from: Some(from_nfc),
            text: to_nfc,
            source: DictionaryEntrySource::Auto,
            hits: 0,
        });
        true
    }

    /// Returns unique target terms prioritized by hit count (then definition order),
    /// useful for constructing Whisper `initial_prompt` hints.
    pub fn top_terms(&self, limit: usize) -> Vec<String> {
        let mut indexed: Vec<(u64, usize, &str)> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.text.trim().is_empty())
            .map(|(idx, e)| (e.hits, idx, e.text.trim()))
            .collect();

        indexed.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut seen = HashSet::new();
        let mut out = Vec::with_capacity(limit.min(indexed.len()));
        for (_, _, term) in indexed {
            let key = term.to_lowercase();
            if seen.insert(key) {
                out.push(term.to_string());
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    /// Applies exact replacements, token-bounded fuzzy matching, and voice snippets,
    /// mutating entry hit counters.
    pub fn apply(&mut self, input: &str) -> ApplyResult {
        if input.is_empty() {
            return ApplyResult {
                text: String::new(),
                exact_replacements: 0,
                fuzzy_replacements: 0,
                snippet_expansions: 0,
            };
        }

        let normalized: String = input.nfc().collect();

        // Pass 1: exact case-insensitive word/phrase boundary replacements (longest first).
        let (after_exact, exact_hits, protected_ranges) = self.apply_exact_pass(&normalized);
        let exact_replacements = exact_hits.len();
        for idx in exact_hits {
            if let Some(entry) = self.entries.get_mut(idx) {
                entry.hits = entry.hits.saturating_add(1);
            }
        }

        // Pass 2: strictly token-bounded fuzzy matching (never touching Pass-1 spans or stopwords).
        let (after_fuzzy, fuzzy_hits) = self.apply_fuzzy_pass(&after_exact, &protected_ranges);
        let fuzzy_replacements = fuzzy_hits.len();
        for idx in fuzzy_hits {
            if let Some(entry) = self.entries.get_mut(idx) {
                entry.hits = entry.hits.saturating_add(1);
            }
        }

        // Pass 3: enabled voice snippets (exact word/phrase boundary match, longest trigger first).
        let (final_text, snippet_expansions) = self.apply_snippets_pass(&after_fuzzy);

        ApplyResult {
            text: final_text,
            exact_replacements,
            fuzzy_replacements,
            snippet_expansions,
        }
    }

    /// Pure non-mutating variant of [`Dictionary::apply`] that does not update hit counts.
    pub fn apply_readonly(&self, input: &str) -> String {
        if input.is_empty() {
            return String::new();
        }
        let normalized: String = input.nfc().collect();
        let (after_exact, _, protected_ranges) = self.apply_exact_pass(&normalized);
        let (after_fuzzy, _) = self.apply_fuzzy_pass(&after_exact, &protected_ranges);
        let (final_text, _) = self.apply_snippets_pass(&after_fuzzy);
        final_text
    }

    /// Pass 1: exact word/phrase boundary replacement, longest `from` first.
    /// Returns `(output_text, matched_entry_indices, replaced_byte_ranges_in_output)`.
    fn apply_exact_pass(&self, text: &str) -> (String, Vec<usize>, Vec<(usize, usize)>) {
        struct CompiledRule<'a> {
            entry_idx: usize,
            from_chars: Vec<char>,
            replacement: &'a str,
        }

        let mut rules: Vec<CompiledRule<'_>> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.kind == DictionaryEntryKind::Replacement)
            .filter_map(|(idx, e)| {
                let from = e.from.as_deref()?.trim();
                if from.is_empty() {
                    return None;
                }
                let from_chars: Vec<char> = from.nfc().flat_map(|c| c.to_lowercase()).collect();
                if from_chars.is_empty() {
                    return None;
                }
                Some(CompiledRule {
                    entry_idx: idx,
                    from_chars,
                    replacement: e.text.as_str(),
                })
            })
            .collect();

        if rules.is_empty() {
            return (text.to_string(), Vec::new(), Vec::new());
        }

        // Longest match first so e.g. "chatgpt kodeks" beats "chatgpt" and "claude-code" beats "claude".
        rules.sort_by(|a, b| {
            b.from_chars
                .len()
                .cmp(&a.from_chars.len())
                .then_with(|| a.entry_idx.cmp(&b.entry_idx))
        });

        let lowered = build_lowered_index(text);
        let mut output = String::with_capacity(text.len());
        let mut matched_entries = Vec::new();
        let mut protected_ranges = Vec::new();

        let mut i = 0usize;
        let mut last_copied_byte = 0usize;

        while i < lowered.len() {
            // Only evaluate rules at the start of an original character boundary.
            let orig_start = lowered[i].orig_start;
            if i > 0 && lowered[i - 1].orig_start == orig_start {
                i += 1;
                continue;
            }

            let mut matched_rule: Option<(&CompiledRule<'_>, usize, usize)> = None;
            for rule in &rules {
                let rlen = rule.from_chars.len();
                if i + rlen > lowered.len() {
                    continue;
                }
                // Quick first-char filter
                if lowered[i].ch != rule.from_chars[0] {
                    continue;
                }
                let all_match = rule
                    .from_chars
                    .iter()
                    .enumerate()
                    .all(|(k, &rc)| lowered[i + k].ch == rc);
                if !all_match {
                    continue;
                }

                let orig_end = lowered[i + rlen - 1].orig_end;
                // Ensure we did not stop mid-expansion of a single original char.
                if i + rlen < lowered.len() && lowered[i + rlen].orig_start == lowered[i + rlen - 1].orig_start {
                    continue;
                }

                if is_word_boundary(text, orig_start, orig_end) {
                    matched_rule = Some((rule, orig_start, orig_end));
                    break;
                }
            }

            if let Some((rule, orig_start, orig_end)) = matched_rule {
                output.push_str(&text[last_copied_byte..orig_start]);
                let out_start = output.len();
                output.push_str(rule.replacement);
                let out_end = output.len();
                protected_ranges.push((out_start, out_end));
                matched_entries.push(rule.entry_idx);
                last_copied_byte = orig_end;
                i += rule.from_chars.len();
            } else {
                i += 1;
            }
        }

        output.push_str(&text[last_copied_byte..]);
        (output, matched_entries, protected_ranges)
    }

    /// Pass 2: strictly token-bounded fuzzy matching.
    /// Only compares `k`-token fuzzy entries against exact `k`-token windows.
    fn apply_fuzzy_pass(
        &self,
        text: &str,
        protected_ranges: &[(usize, usize)],
    ) -> (String, Vec<usize>) {
        struct FuzzyRule<'a> {
            entry_idx: usize,
            target: &'a str,
            target_lower: String,
            target_tokens: Vec<String>,
            char_len: usize,
        }

        let mut rules: Vec<FuzzyRule<'_>> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.kind == DictionaryEntryKind::Fuzzy)
            .filter_map(|(idx, e)| {
                let target = e.text.trim();
                let char_len = target.chars().count();
                if char_len < FUZZY_MIN_LEN {
                    return None;
                }
                let target_lower = target.to_lowercase();
                let target_tokens: Vec<String> = target_lower
                    .split_whitespace()
                    .map(|t| strip_outer_punct(t).to_string())
                    .filter(|t| !t.is_empty())
                    .collect();
                if target_tokens.is_empty() {
                    return None;
                }
                Some(FuzzyRule {
                    entry_idx: idx,
                    target,
                    target_lower,
                    target_tokens,
                    char_len,
                })
            })
            .collect();

        if rules.is_empty() {
            return (text.to_string(), Vec::new());
        }

        // Longest multi-token entries first, then longest char length.
        rules.sort_by(|a, b| {
            b.target_tokens
                .len()
                .cmp(&a.target_tokens.len())
                .then_with(|| b.char_len.cmp(&a.char_len))
        });

        let tokens = tokenize_with_spans(text);
        if tokens.is_empty() {
            return (text.to_string(), Vec::new());
        }

        // Collect non-overlapping token window replacements.
        let mut replacements: Vec<(usize, usize, &str, usize)> = Vec::new(); // (byte_start, byte_end, target, entry_idx)
        let mut used = vec![false; tokens.len()];

        for rule in &rules {
            let k = rule.target_tokens.len();
            if k > tokens.len() {
                continue;
            }

            for start in 0..=(tokens.len() - k) {
                if (start..start + k).any(|idx| used[idx]) {
                    continue;
                }

                let window = &tokens[start..start + k];

                // Never clobber anything already replaced by Pass 1.
                let span_start = window[0].core_start;
                let span_end = window[k - 1].core_end;
                if overlaps_any(span_start, span_end, protected_ranges) {
                    continue;
                }

                // For multi-token windows, ensure there is no newline or punctuation separating tokens.
                if k > 1 {
                    let mut clean_between = true;
                    for j in 0..(k - 1) {
                        if !window[j].trailing_punct.is_empty()
                            || !window[j + 1].leading_punct.is_empty()
                        {
                            clean_between = false;
                            break;
                        }
                        let between = &text[window[j].full_end..window[j + 1].full_start];
                        if between.contains('\n') || between.contains('\r') {
                            clean_between = false;
                            break;
                        }
                    }
                    if !clean_between {
                        continue;
                    }
                }

                // Build candidate core tokens (lowercased).
                let cand_tokens: Vec<String> = window
                    .iter()
                    .map(|tok| tok.core.to_lowercase())
                    .collect();

                if cand_tokens.iter().any(|t| t.is_empty()) {
                    continue;
                }

                // Guard: NEVER allow a stopword/preposition at the start or end of a window
                // to be absorbed into a fuzzy entry unless that exact stopword is in the target.
                if let Some(first_cand) = cand_tokens.first()
                    && is_stopword(first_cand) && first_cand != &rule.target_tokens[0] {
                        continue;
                    }
                if let Some(last_cand) = cand_tokens.last()
                    && is_stopword(last_cand)
                        && last_cand != &rule.target_tokens[rule.target_tokens.len() - 1]
                    {
                        continue;
                    }

                let candidate_joined = cand_tokens.join(" ");
                let cand_char_len = candidate_joined.chars().count();
                if cand_char_len < FUZZY_MIN_LEN {
                    continue;
                }

                // For multi-token windows, ensure edge tokens individually resemble target edge tokens
                // so unrelated leading/trailing words are NEVER swallowed!
                if k > 1 {
                    let first_sim = normalized_similarity(&cand_tokens[0], &rule.target_tokens[0]);
                    let last_sim = normalized_similarity(
                        &cand_tokens[k - 1],
                        &rule.target_tokens[k - 1],
                    );
                    if first_sim < FUZZY_MULTI_TOKEN_EDGE_MIN_SIM
                        || last_sim < FUZZY_MULTI_TOKEN_EDGE_MIN_SIM
                    {
                        continue;
                    }
                }

                // Overall similarity check.
                let sim = normalized_similarity(&candidate_joined, &rule.target_lower);
                if sim < FUZZY_MIN_SIMILARITY {
                    continue;
                }

                // Avoid no-op replacement if text is already identically cased.
                let original_slice = &text[span_start..span_end];
                if original_slice == rule.target {
                    for u in &mut used[start..start + k] {
                        *u = true;
                    }
                    continue;
                }

                for u in &mut used[start..start + k] {
                    *u = true;
                }
                replacements.push((span_start, span_end, rule.target, rule.entry_idx));
            }
        }

        if replacements.is_empty() {
            return (text.to_string(), Vec::new());
        }

        replacements.sort_by_key(|r| r.0);

        let mut output = String::with_capacity(text.len());
        let mut matched_entries = Vec::with_capacity(replacements.len());
        let mut cursor = 0usize;

        for (start, end, target, entry_idx) in replacements {
            if start < cursor {
                continue;
            }
            output.push_str(&text[cursor..start]);
            output.push_str(target);
            cursor = end;
            matched_entries.push(entry_idx);
        }
        output.push_str(&text[cursor..]);
        (output, matched_entries)
    }

    /// Pass 3: word-boundary-safe expansion of enabled voice snippets.
    fn apply_snippets_pass(&self, text: &str) -> (String, usize) {
        struct SnippetRule<'a> {
            trigger_chars: Vec<char>,
            expansion: &'a str,
            idx: usize,
        }

        let mut rules: Vec<SnippetRule<'_>> = self
            .snippets
            .iter()
            .enumerate()
            .filter(|(_, s)| s.enabled && !s.trigger.trim().is_empty())
            .filter_map(|(idx, s)| {
                let trigger_chars: Vec<char> =
                    s.trigger.trim().nfc().flat_map(|c| c.to_lowercase()).collect();
                if trigger_chars.is_empty() {
                    return None;
                }
                Some(SnippetRule {
                    trigger_chars,
                    expansion: s.expansion.as_str(),
                    idx,
                })
            })
            .collect();

        if rules.is_empty() {
            return (text.to_string(), 0);
        }

        rules.sort_by(|a, b| {
            b.trigger_chars
                .len()
                .cmp(&a.trigger_chars.len())
                .then_with(|| a.idx.cmp(&b.idx))
        });

        let lowered = build_lowered_index(text);
        let mut output = String::with_capacity(text.len());
        let mut count = 0usize;
        let mut i = 0usize;
        let mut last_copied_byte = 0usize;

        while i < lowered.len() {
            let orig_start = lowered[i].orig_start;
            if i > 0 && lowered[i - 1].orig_start == orig_start {
                i += 1;
                continue;
            }

            let mut matched: Option<(&SnippetRule<'_>, usize, usize)> = None;
            for rule in &rules {
                let rlen = rule.trigger_chars.len();
                if i + rlen > lowered.len() || lowered[i].ch != rule.trigger_chars[0] {
                    continue;
                }
                if !rule
                    .trigger_chars
                    .iter()
                    .enumerate()
                    .all(|(k, &rc)| lowered[i + k].ch == rc)
                {
                    continue;
                }
                let orig_end = lowered[i + rlen - 1].orig_end;
                if i + rlen < lowered.len()
                    && lowered[i + rlen].orig_start == lowered[i + rlen - 1].orig_start
                {
                    continue;
                }
                if is_word_boundary(text, orig_start, orig_end) {
                    matched = Some((rule, orig_start, orig_end));
                    break;
                }
            }

            if let Some((rule, orig_start, orig_end)) = matched {
                output.push_str(&text[last_copied_byte..orig_start]);
                output.push_str(rule.expansion);
                last_copied_byte = orig_end;
                count += 1;
                i += rule.trigger_chars.len();
            } else {
                i += 1;
            }
        }

        output.push_str(&text[last_copied_byte..]);
        (output, count)
    }
}

/// Validates whether a `(from, to)` correction is safe to auto-learn into the dictionary.
///
/// Rejects:
/// - Common Danish/English stopwords and generic short phrases (e.g. `"Start en"`, `"at det"`, `"in the"`).
/// - Plain sentence-start capitalization diffs (`"start"` -> `"Start"`).
/// - Dangling prepositions/articles in `from` that do not exist in `to` (e.g. `"at github"` -> `"GitHub"`).
/// - Overly short (`< 3` chars), overly long (`> 48` chars or `> 3` tokens), numeric, or wildly unrelated rewrites.
pub fn is_safe_auto_learn_candidate(from: &str, to: &str) -> bool {
    let from_nfc: String = from.trim().nfc().collect();
    let to_nfc: String = to.trim().nfc().collect();

    if from_nfc.is_empty() || to_nfc.is_empty() || from_nfc == to_nfc {
        return false;
    }

    let from_len = from_nfc.chars().count();
    let to_len = to_nfc.chars().count();
    if from_len < 3 || to_len < 2 || from_len > 48 || to_len > 48 {
        return false;
    }

    // Must contain at least one alphabetic character (reject pure numbers / punctuation).
    if !from_nfc.chars().any(|c| c.is_alphabetic()) || !to_nfc.chars().any(|c| c.is_alphabetic()) {
        return false;
    }

    let from_tokens: Vec<String> = from_nfc
        .split_whitespace()
        .map(|t| strip_outer_punct(t).to_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    let to_tokens: Vec<String> = to_nfc
        .split_whitespace()
        .map(|t| strip_outer_punct(t).to_lowercase())
        .filter(|t| !t.is_empty())
        .collect();

    if from_tokens.is_empty()
        || to_tokens.is_empty()
        || from_tokens.len() > 3
        || to_tokens.len() > 3
    {
        return false;
    }

    // Reject if EVERY token in `from` OR EVERY token in `to` is a common stopword/verb/article
    // (catches junk like `"Start en"`, `"Lav en"`, `"In the"`, `"Det er"`).
    if from_tokens.iter().all(|t| is_stopword(t) || is_common_generic_word(t))
        || to_tokens.iter().all(|t| is_stopword(t) || is_common_generic_word(t))
    {
        return false;
    }

    // Reject dangling leading/trailing stopword in `from` that doesn't appear in `to`
    // (prevents learning `"at github" -> "GitHub"` or `"på chatgpt" -> "ChatGPT"`!).
    if from_tokens.len() > 1 {
        if let (Some(first_from), Some(first_to)) = (from_tokens.first(), to_tokens.first())
            && is_stopword(first_from) && first_from != first_to {
                return false;
            }
        if let (Some(last_from), Some(last_to)) = (from_tokens.last(), to_tokens.last())
            && is_stopword(last_from) && last_from != last_to {
                return false;
            }
    }

    // Reject dangling stopword at end of `to` if not paired cleanly (e.g. `"starte en" -> "Start en"`).
    if to_tokens.len() > 1
        && let Some(last_to) = to_tokens.last()
            && is_stopword(last_to) {
                return false;
            }

    // If `from` and `to` differ ONLY in casing:
    // Allow ONLY distinctive technical casing (CamelCase like `GitHub`, `macOS`, `FastAPI`,
    // `OpenAI`, `PostgreSQL`, all-caps acronym like `GPU`/`API`, or dotted/hyphenated tech term).
    // Reject plain sentence-start Title Case (`"start"` -> `"Start"`, `"dansk"` -> `"Dansk"`).
    if from_nfc.to_lowercase() == to_nfc.to_lowercase()
        && !has_distinctive_casing(&to_nfc) {
            return false;
        }

    // Guard against unrelated full-phrase rewrites: length ratio should be reasonable.
    let max_l = from_len.max(to_len) as f64;
    let min_l = from_len.min(to_len) as f64;
    if max_l / min_l > 2.6 {
        return false;
    }

    // Require at least minimal character overlap (normalized Levenshtein >= 0.25 or shared prefix/letters)
    // so arbitrary sentence edits aren't learned as phonetic typos.
    let sim = normalized_similarity(&from_nfc.to_lowercase(), &to_nfc.to_lowercase());
    let shared_chars = count_shared_letters(&from_nfc.to_lowercase(), &to_nfc.to_lowercase());
    if sim < 0.25 && shared_chars < 2 {
        return false;
    }

    true
}

/// Returns true if the term has distinctive technical casing (internal uppercase, all-caps
/// acronym >= 2 chars, or tech punctuation like `.js`/`.cpp`).
fn has_distinctive_casing(term: &str) -> bool {
    let alpha_chars: Vec<char> = term.chars().filter(|c| c.is_alphabetic()).collect();
    if alpha_chars.len() >= 2 && alpha_chars.iter().all(|c| c.is_uppercase()) {
        return true; // Acronym like GPU, API, SQL, LLM
    }
    // Check each whitespace-separated word for internal uppercase (GitHub, macOS, FastAPI, OpenAI, vLLM).
    for word in term.split_whitespace() {
        let mut chars = word.chars();
        if let Some(_first) = chars.next()
            && chars.any(|c| c.is_uppercase()) {
                return true;
            }
    }
    term.contains('.') || term.contains('_')
}

fn count_shared_letters(a: &str, b: &str) -> usize {
    let set_a: HashSet<char> = a.chars().filter(|c| c.is_alphabetic()).collect();
    let set_b: HashSet<char> = b.chars().filter(|c| c.is_alphabetic()).collect();
    set_a.intersection(&set_b).count()
}

struct LoweredChar {
    ch: char,
    orig_start: usize,
    orig_end: usize,
}

fn build_lowered_index(text: &str) -> Vec<LoweredChar> {
    let mut out = Vec::with_capacity(text.len());
    for (byte_idx, ch) in text.char_indices() {
        let end_idx = byte_idx + ch.len_utf8();
        for lc in ch.to_lowercase() {
            out.push(LoweredChar {
                ch: lc,
                orig_start: byte_idx,
                orig_end: end_idx,
            });
        }
    }
    out
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_word_boundary(text: &str, start: usize, end: usize) -> bool {
    let left_ok = match text[..start].chars().next_back() {
        None => true,
        Some(prev) => !is_word_char(prev),
    };
    let right_ok = match text[end..].chars().next() {
        None => true,
        Some(next) => !is_word_char(next),
    };
    left_ok && right_ok
}

fn overlaps_any(start: usize, end: usize, ranges: &[(usize, usize)]) -> bool {
    ranges.iter().any(|&(rs, re)| start < re && end > rs)
}

#[derive(Debug)]
struct TokenSpan<'a> {
    full_start: usize,
    full_end: usize,
    core_start: usize,
    core_end: usize,
    leading_punct: &'a str,
    core: &'a str,
    trailing_punct: &'a str,
}

fn tokenize_with_spans(text: &str) -> Vec<TokenSpan<'_>> {
    let mut out = Vec::new();
    let mut iter = text.char_indices().peekable();

    while let Some(&(idx, ch)) = iter.peek() {
        if ch.is_whitespace() {
            iter.next();
            continue;
        }
        let full_start = idx;
        let mut full_end = idx + ch.len_utf8();
        iter.next();
        while let Some(&(next_idx, next_ch)) = iter.peek() {
            if next_ch.is_whitespace() {
                break;
            }
            full_end = next_idx + next_ch.len_utf8();
            iter.next();
        }

        let chunk = &text[full_start..full_end];
        let lead_len = chunk
            .find(|c: char| c.is_alphanumeric())
            .unwrap_or(chunk.len());
        let after_lead = &chunk[lead_len..];
        let core_len = after_lead
            .rfind(|c: char| c.is_alphanumeric())
            .map(|pos| pos + after_lead[pos..].chars().next().map_or(0, char::len_utf8))
            .unwrap_or(0);

        let core_start = full_start + lead_len;
        let core_end = core_start + core_len;

        out.push(TokenSpan {
            full_start,
            full_end,
            core_start,
            core_end,
            leading_punct: &chunk[..lead_len],
            core: &text[core_start..core_end],
            trailing_punct: &chunk[lead_len + core_len..],
        });
    }

    out
}

fn strip_outer_punct(s: &str) -> &str {
    s.trim_matches(|c: char| !c.is_alphanumeric())
}

/// Computes exact Levenshtein edit distance over Unicode scalar characters.
pub fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();

    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];

    for (i, &ac) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[n]
}

/// Computes normalized similarity in `[0.0, 1.0]` (`1.0 - dist / max(len_a, len_b)`).
pub fn normalized_similarity(a: &str, b: &str) -> f64 {
    let len_a = a.chars().count();
    let len_b = b.chars().count();
    let max_len = len_a.max(len_b);
    if max_len == 0 {
        return 1.0;
    }
    let dist = levenshtein_distance(a, b);
    1.0 - (dist as f64 / max_len as f64)
}

/// Common Danish & English function words / prepositions / articles that must NEVER be
/// absorbed into fuzzy matches or auto-learned as standalone phrases.
pub fn is_stopword(word_lower: &str) -> bool {
    matches!(
        word_lower,
        // Danish function words & prepositions (plus shared DA/EN homographs like "have", "her", "for", "in")
        "og" | "i" | "jeg" | "det" | "at" | "en" | "et" | "den" | "til" | "er"
            | "som" | "på" | "de" | "med" | "han" | "af" | "for" | "ikke" | "der"
            | "var" | "mig" | "sig" | "men" | "har" | "om" | "vi" | "min" | "havde"
            | "ham" | "hun" | "nu" | "over" | "da" | "fra" | "du" | "ud" | "sin"
            | "dem" | "os" | "op" | "man" | "hans" | "hvor" | "eller" | "hvad"
            | "skal" | "selv" | "her" | "alle" | "vil" | "blev" | "kunne" | "ind"
            | "når" | "være" | "dog" | "noget" | "ville" | "jo" | "deres" | "efter"
            | "ned" | "skulle" | "denne" | "end" | "dette" | "mit" | "også" | "under"
            | "have" | "dig" | "anden" | "hende" | "mine" | "alt" | "meget" | "sit"
            | "sine" | "vor" | "vores" | "mod" | "disse" | "hvis" | "din" | "dit"
            | "nogle" | "hos" | "blive" | "mange" | "ad" | "bliver" | "hendes"
            | "været" | "jer" | "jeres" | "så" | "kan" | "lige" | "bare" | "vel"
            | "ved" | "hen" | "før" | "igen" | "få" | "får" | "fik"
            // English function words & prepositions (excluding duplicates already above)
            | "the" | "be" | "to" | "of" | "and" | "a" | "in" | "that"
            | "it" | "not" | "on" | "with" | "he" | "as" | "you" | "do" | "this"
            | "but" | "his" | "by" | "from" | "they" | "we" | "she" | "or"
            | "an" | "will" | "my" | "one" | "all" | "would" | "there" | "their"
            | "what" | "so" | "up" | "out" | "if" | "about" | "who" | "get" | "which"
            | "go" | "me" | "when" | "make" | "can" | "like" | "no" | "just" | "him"
            | "into" | "your" | "some" | "could" | "them" | "other" | "than" | "then"
            | "now" | "only" | "its" | "also" | "back" | "after" | "our" | "how"
            | "is" | "are" | "was" | "were" | "been" | "has" | "had" | "does" | "did"
            | "am" | "being" | "very" | "here" | "any" | "these" | "those"
            | "us" | "yes" | "ok" | "okay"
    )
}

/// High-frequency everyday Danish/English verbs/nouns that should not combine with
/// stopwords to form auto-learn entries (e.g. `"Start en"`, `"Lav en"`, `"Send til"`).
fn is_common_generic_word(word_lower: &str) -> bool {
    matches!(
        word_lower,
        "start" | "starte" | "starter" | "stop" | "stoppe" | "lav" | "lave" | "laver"
            | "send" | "sende" | "sender" | "skriv" | "skrive" | "tjek" | "tjekke"
            | "brug" | "bruge" | "bruger" | "se" | "ser" | "gå" | "går" | "kom"
            | "komme" | "gør" | "gøre" | "tag" | "tage" | "giv" | "give" | "find"
            | "finde" | "åbn" | "åbne" | "luk" | "lukke" | "gem" | "gemme" | "vis"
            | "vise" | "hej" | "hallo" | "tak" | "undskyld" | "god" | "godt" | "ny"
            | "nyt" | "nye" | "open" | "close" | "save" | "check" | "use" | "run"
            | "test" | "hello" | "hey" | "hi" | "thanks" | "please" | "new" | "good"
            | "work" | "time" | "day" | "way" | "first" | "well" | "want" | "need"
            | "see" | "look" | "come" | "think" | "know" | "take" | "say"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_danglish_dictionary_loads_all_vetted_entries() {
        let dict = Dictionary::default_danglish();
        assert_eq!(dict.entries.len(), 127);
        assert!(dict.auto_learn);
    }

    #[test]
    fn zero_preceding_word_deletion_at_github_paa_chatgpt_our_kubernetes() {
        let mut dict = Dictionary::default_danglish();
        // Also add explicit fuzzy entries to stress-test Pass 2 against the classic LCS bug!
        dict.add_fuzzy("GitHub");
        dict.add_fuzzy("ChatGPT");
        dict.add_fuzzy("Kubernetes");

        let r1 = dict.apply("Vi pusher til at github i dag.");
        assert_eq!(r1.text, "Vi pusher til at GitHub i dag.");

        let r2 = dict.apply("Jeg spurgte på chat gpt om det.");
        assert_eq!(r2.text, "Jeg spurgte på ChatGPT om det.");

        let r3 = dict.apply("We deployed our kubernetes cluster.");
        assert_eq!(r3.text, "We deployed our Kubernetes cluster.");

        // Typo variants with preceding prepositions MUST keep the preposition!
        let r4 = dict.apply("Check our Kubernetis cluster og på ChatGP!");
        assert_eq!(r4.text, "Check our Kubernetes cluster og på ChatGPT!");

        // Multi-token fuzzy entry must NEVER eat a preceding preposition like `"på Silicon"` -> `"Apple Silicon"`!
        let r5 = dict.apply("Det kører på Silicon i dag.");
        assert_eq!(r5.text, "Det kører på Silicon i dag.");

        // Genuine 2-token typo for `"Apple Silicon"` DOES match while keeping preceding `"på "`!
        let r6 = dict.apply("Det kører på Aple Silicon i dag.");
        assert_eq!(r6.text, "Det kører på Apple Silicon i dag.");
    }

    #[test]
    fn exact_pass_preserves_punctuation_and_prefers_longest_match() {
        let mut dict = Dictionary::default_danglish();
        let res = dict.apply("Prøv (chatgpt kodeks), next.js, whisper.cpp og claude-code!");
        assert_eq!(
            res.text,
            "Prøv (ChatGPT Codex), Next.js, whisper.cpp og Claude Code!"
        );
        assert!(res.exact_replacements >= 4);
    }

    #[test]
    fn exact_pass_respects_identifier_boundaries() {
        let mut dict = Dictionary::default_danglish();
        // Must NOT corrupt snake_case identifiers containing a dictionary word.
        let res = dict.apply("Check github_token and my_openai_key, then open github.");
        assert_eq!(
            res.text,
            "Check github_token and my_openai_key, then open GitHub."
        );
    }

    #[test]
    fn fuzzy_pass_fixes_close_single_token_typos_and_preserves_punctuation() {
        let mut dict = Dictionary::default_danglish();
        let res = dict.apply("Vi elsker (Codiktate), og på Codictat!");
        assert_eq!(res.text, "Vi elsker (Codictate), og på Codictate!");
        assert_eq!(res.fuzzy_replacements, 2);
    }

    #[test]
    fn danish_unicode_nfc_and_nfd_handled_cleanly() {
        let mut dict = Dictionary::default_danglish();
        // Decomposed NFD string for "på røykastlogene"
        let nfd_input: String = "Tjek på røykastlogene nu.".nfd().collect();
        let res = dict.apply(&nfd_input);
        assert_eq!(res.text, "Tjek på Raycast-loggene nu.");
    }

    #[test]
    fn voice_snippets_expand_on_word_boundaries_only() {
        let mut dict = Dictionary::default_danglish();
        dict.add_snippet("min mail", "hej@example.com");
        dict.snippets.push(SnippetEntry {
            trigger: "disabled trigger".into(),
            expansion: "SHOULD NOT EXPAND".into(),
            enabled: false,
        });

        let res = dict.apply("Send det til min mail, tak! Ikke disabled trigger.");
        assert_eq!(
            res.text,
            "Send det til hej@example.com, tak! Ikke disabled trigger."
        );
        assert_eq!(res.snippet_expansions, 1);
    }

    #[test]
    fn auto_learn_guard_rejects_start_en_and_stopwords_accepts_real_fixes() {
        // Explicit regression checks
        assert!(!is_safe_auto_learn_candidate("start en", "Start en"));
        assert!(!is_safe_auto_learn_candidate("starte en", "Start en"));
        assert!(!is_safe_auto_learn_candidate("Start en", "start en"));
        assert!(!is_safe_auto_learn_candidate("at det", "at der"));
        assert!(!is_safe_auto_learn_candidate("in the", "on the"));
        assert!(!is_safe_auto_learn_candidate("start", "Start"));
        assert!(!is_safe_auto_learn_candidate("at github", "GitHub"));
        assert!(!is_safe_auto_learn_candidate("på chatgpt", "ChatGPT"));
        assert!(!is_safe_auto_learn_candidate("1234", "5678"));
        assert!(!is_safe_auto_learn_candidate("ab", "cd"));

        // Valid technical / bilingual corrections
        assert!(is_safe_auto_learn_candidate("kubernetis", "Kubernetes"));
        assert!(is_safe_auto_learn_candidate("github", "GitHub"));
        assert!(is_safe_auto_learn_candidate("co dictate", "Codictate"));
        assert!(is_safe_auto_learn_candidate("gepu", "GPU"));
        assert!(is_safe_auto_learn_candidate("fast api", "FastAPI"));

        let mut dict = Dictionary::empty();
        assert!(!dict.try_auto_learn("start en", "Start en"));
        assert!(dict.try_auto_learn("kubernetis", "Kubernetes"));
        assert_eq!(dict.entries.len(), 1);
        assert_eq!(dict.entries[0].source, DictionaryEntrySource::Auto);
    }

    #[test]
    fn save_and_load_roundtrip() {
        let path = std::env::temp_dir().join(format!(
            "codictate_dict_test_{}.json",
            uuid::Uuid::new_v4()
        ));
        let mut dict = Dictionary::default_danglish();
        dict.add_snippet("my calendar", "https://cal.com/example");
        dict.save(&path).expect("save dictionary");

        let loaded = Dictionary::load_or_default(&path).expect("load dictionary");
        assert_eq!(loaded.entries.len(), 127);
        assert_eq!(loaded.snippets.len(), 1);
        assert_eq!(loaded.snippets[0].trigger, "my calendar");

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn fuzzy_multi_token_and_hit_count_ranking() {
        let mut dict = Dictionary::default_danglish();
        dict.add_fuzzy("Kubernetes");
        dict.add_fuzzy("PostgreSQL");

        // Multi-token fuzzy matches 1-edit typo on "DGX Spark" while keeping preceding preposition
        let r1 = dict.apply("Vi kører på DGX Sprk med our Kubernetez og på Postgresql.");
        assert_eq!(
            r1.text,
            "Vi kører på DGX Spark med our Kubernetes og på PostgreSQL."
        );
        // Readonly produces identical text
        assert_eq!(
            dict.apply_readonly("Vi kører på DGX Sprk med our Kubernetez og på Postgresql."),
            r1.text
        );

        // Hit-count ranking puts recently matched terms at the top of `top_terms`
        let top = dict.top_terms(5);
        assert!(top.contains(&"DGX Spark".to_string()));
        assert!(top.contains(&"Kubernetes".to_string()));
    }

    #[test]
    fn t3_code_dictionary_rules_replace_cleanly_without_false_positives() {
        let mut dict = Dictionary::default_danglish();
        let r1 = dict.apply("Jeg bruger t3 code og t3code på min Mac");
        assert_eq!(r1.text, "Jeg bruger T3 Code og T3 Code på min Mac");

        let r2 = dict.apply("Vi bygger i t-3 code og te tre code fra t3 tools, visk det lige ud.");
        assert_eq!(
            r2.text,
            "Vi bygger i T3 Code og T3 Code fra T3 Tools, visk det lige ud."
        );
    }
}
