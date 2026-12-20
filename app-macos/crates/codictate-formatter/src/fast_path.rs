use crate::types::FormatMode;
use serde::{Deserialize, Serialize};

/// Output of the sub-millisecond deterministic pre-pass (`deterministic_clean`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanPassResult {
    /// Deterministically cleaned text ready for immediate fast-path paste or speculative LLM input.
    pub text: String,
    /// Number of spoken hesitation fillers stripped (`øh`, `øhm`, `um`, `uh`, etc.).
    pub fillers_removed: usize,
    /// Number of adjacent duplicate word stutters collapsed (`med med` -> `med`, `vi vi` -> `vi`).
    pub stutters_collapsed: usize,
    /// Number of unambiguous spoken punctuation commands converted (`spørgsmålstegn` -> `?`, etc.).
    pub punctuation_converted: usize,
    /// Word count of `text`.
    pub word_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum EmitToken {
    Word(String),
    Punct(char),
    Newline,
    Paragraph,
}

/// Runs a sub-1ms deterministic bilingual (Danish/English/Danglish) cleanup pass:
///
/// 1. Strips isolated spoken hesitation fillers (`øh`, `øhm`, `um`, `uh`, etc.).
/// 2. Collapses adjacent duplicate word stutters (`med med` -> `med`, `vi vi` -> `vi`).
/// 3. Converts unambiguous Danish & English spoken punctuation (`spørgsmålstegn` -> `?`,
///    `udråbstegn` -> `!`, `punktum` -> `.`, `komma` -> `,`, `semikolon` -> `;`, `kolon` -> `:`,
///    `ny linje` / `new line` -> `\n`, `nyt afsnit` / `new paragraph` -> `\n\n`,
///    `question mark` -> `?`, `exclamation mark` -> `!`).
/// 4. Applies clean punctuation spacing and UTF-8-aware post-sentence capitalization while
///    preserving `camelCase`, `snake_case`, CLI flags, paths, and URLs verbatim.
pub fn deterministic_clean(raw: &str) -> CleanPassResult {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return CleanPassResult {
            text: String::new(),
            fillers_removed: 0,
            stutters_collapsed: 0,
            punctuation_converted: 0,
            word_count: 0,
        };
    }

    let normalized = trimmed.replace("\r\n", "\n").replace('\r', "\n");
    let mut emitted: Vec<EmitToken> = Vec::with_capacity(normalized.len() / 5 + 4);
    let mut fillers_removed = 0usize;
    let mut stutters_collapsed = 0usize;
    let mut punctuation_converted = 0usize;

    let lines: Vec<&str> = normalized.split('\n').collect();
    for (line_idx, line) in lines.iter().enumerate() {
        if line_idx > 0 {
            if line.trim().is_empty() {
                if !matches!(emitted.last(), Some(EmitToken::Paragraph) | None) {
                    if matches!(emitted.last(), Some(EmitToken::Newline)) {
                        emitted.pop();
                    }
                    emitted.push(EmitToken::Paragraph);
                }
                continue;
            } else if !matches!(
                emitted.last(),
                Some(EmitToken::Newline | EmitToken::Paragraph) | None
            ) {
                emitted.push(EmitToken::Newline);
            }
        }

        let words: Vec<&str> = line.split_whitespace().collect();
        let mut i = 0;
        while i < words.len() {
            let tok = words[i];
            let (lead, core, trail) = split_edge_punct(tok);
            let core_lower = core.to_lowercase();

            // 1. Check 2-word unambiguous spoken punctuation commands.
            if lead.is_empty() && i + 1 < words.len() {
                let (next_lead, next_core, next_trail) = split_edge_punct(words[i + 1]);
                if next_lead.is_empty() && is_ignorable_command_trail(trail) && is_ignorable_command_trail(next_trail) {
                    let next_lower = next_core.to_lowercase();
                    if let Some(cmd) = match_two_word_punct(&core_lower, &next_lower) {
                        emitted.push(cmd);
                        punctuation_converted += 1;
                        i += 2;
                        continue;
                    }
                }
            }

            // 2. Check 1-word unambiguous spoken punctuation commands.
            if lead.is_empty()
                && is_ignorable_command_trail(trail)
                && let Some(cmd) = match_one_word_punct(&core_lower)
            {
                emitted.push(cmd);
                punctuation_converted += 1;
                i += 1;
                continue;
            }

            // 3. Check spoken hesitation fillers (`øh`, `øhm`, `um`, `uh`, etc.).
            if is_spoken_filler(&core_lower) && lead.is_empty() {
                fillers_removed += 1;
                // Preserve strong sentence-ending punctuation if ASR attached `.` / `?` / `!` to the filler.
                if let Some(ch) = trail.chars().find(|c| matches!(c, '.' | '?' | '!')) {
                    emitted.push(EmitToken::Punct(ch));
                }
                i += 1;
                continue;
            }

            // 4. Collapse adjacent duplicate bare word stutters (`med med` -> `med`, `vi vi` -> `vi`).
            if lead.is_empty()
                && !core.is_empty()
                && is_stutter_candidate(&core_lower)
                && let Some(EmitToken::Word(prev)) = emitted.last()
            {
                let (prev_lead, prev_core, prev_trail) = split_edge_punct(prev);
                if prev_lead.is_empty()
                    && prev_trail.is_empty()
                    && prev_core.to_lowercase() == core_lower
                {
                    stutters_collapsed += 1;
                    // If the duplicate carried trailing punctuation (e.g. "vi vi,"), preserve it on the kept word.
                    if !trail.is_empty()
                        && let Some(EmitToken::Word(prev_mut)) = emitted.last_mut()
                    {
                        prev_mut.push_str(trail);
                    }
                    i += 1;
                    continue;
                }
            }

            emitted.push(EmitToken::Word(tok.to_string()));
            i += 1;
        }
    }

    let text = render_tokens(&emitted);
    let word_count = text.split_whitespace().count();

    CleanPassResult {
        text,
        fillers_removed,
        stutters_collapsed,
        punctuation_converted,
        word_count,
    }
}

/// Returns `true` if `text` contains any sentence-ending punctuation (`.`, `?`, `!`)
/// followed by whitespace before the end of the text (e.g. `"use to. To have this"`).
///
/// Dots inside filenames/versions (`server.rs`, `v2.0`) have no following whitespace,
/// so they are not treated as sentence breaks.
pub fn has_internal_sentence_break(text: &str) -> bool {
    let trimmed = text.trim();
    let mut chars = trimmed.chars().peekable();
    while let Some(ch) = chars.next() {
        if matches!(ch, '.' | '?' | '!')
            && let Some(&next) = chars.peek()
            && next.is_whitespace()
        {
            return true;
        }
    }
    false
}

/// Smart Router deciding whether a request can safely bypass the warm LLM and paste
/// the deterministic output directly in `< 1 ms` (~100–135 ms total release-to-paste).
///
/// Always returns `false` (routes to warm `Qwen3-4B`) for:
/// - `FormatMode::Email` and `FormatMode::Command`
/// - Any utterance with `word_count > 3` (in ANY mode, including `Code`)
/// - Any utterance containing internal sentence-ending punctuation (`. `, `? `, `! `)
///   so Whisper false-pause breaks are always repaired contextually by `Qwen3-4B`
/// - Any utterance where fillers or stutters were removed
/// - Any utterance containing Danish/English self-correction markers
///   (`nej`, `undskyld`, `actually`, `wait`, `eller`, `vent`, `sorry`, `jeg mener`, etc.)
/// - Any utterance containing structural formatting cues (lists, email sign-offs)
///
/// Returns `true` ONLY for truly trivial `1–3` word single-fragment utterances with
/// zero internal sentence breaks, zero fillers/stutters, and zero correction/structural cues
/// (e.g. `"git status"`, `"Hej Anders"`, `"ok"`).
pub fn should_bypass_llm(
    mode: FormatMode,
    raw: &str,
    fast_cleaned: &CleanPassResult,
) -> bool {
    if matches!(mode, FormatMode::Email | FormatMode::Command) {
        return false;
    }

    if fast_cleaned.text.is_empty() {
        return true;
    }

    if fast_cleaned.word_count > 3 {
        return false;
    }

    if fast_cleaned.fillers_removed > 0 || fast_cleaned.stutters_collapsed > 0 {
        return false;
    }

    if has_internal_sentence_break(&fast_cleaned.text) || has_internal_sentence_break(raw) {
        return false;
    }

    if contains_self_correction_marker(raw) || contains_structural_cue(raw) {
        return false;
    }

    true
}

fn contains_self_correction_marker(raw: &str) -> bool {
    let lower = raw.to_lowercase();

    // Multi-word self-correction phrases (DA + EN).
    const PHRASES: &[&str] = &[
        "jeg mener",
        "rettere sagt",
        "glem det",
        "slet det",
        "skulle være",
        "i mean",
        "i meant",
        "scratch that",
        "never mind",
        "make that",
        "no wait",
        "wait no",
    ];
    if PHRASES.iter().any(|p| lower.contains(p)) {
        return true;
    }

    // Single-word self-correction cues matched strictly on word boundaries.
    for token in lower.split(|c: char| !c.is_alphabetic()) {
        if matches!(
            token,
            "nej"
                | "undskyld"
                | "actually"
                | "wait"
                | "eller"
                | "vent"
                | "sorry"
                | "hov"
                | "correction"
        ) {
            return true;
        }
    }

    false
}

fn contains_structural_cue(raw: &str) -> bool {
    let lower = raw.to_lowercase();
    const CUES: &[&str] = &[
        "for det første",
        "nummer et",
        "punkt et",
        "venlig hilsen",
        "bedste hilsner",
        "best regards",
        "kind regards",
        "emne:",
        "subject:",
        "number one",
        "bullet point",
    ];
    CUES.iter().any(|c| lower.contains(c))
}

fn split_edge_punct(token: &str) -> (&str, &str, &str) {
    let start = token
        .char_indices()
        .find(|&(_, c)| !matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '…'))
        .map(|(idx, _)| idx)
        .unwrap_or(token.len());

    let end = token
        .char_indices()
        .rev()
        .find(|&(_, c)| !matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '…'))
        .map(|(idx, c)| idx + c.len_utf8())
        .unwrap_or(start);

    if end < start {
        return (&token[..start], "", "");
    }

    (&token[..start], &token[start..end], &token[end..])
}

fn is_ignorable_command_trail(trail: &str) -> bool {
    trail.is_empty() || trail.chars().all(|c| matches!(c, ',' | '.' | ';' | ':'))
}

fn match_two_word_punct(first: &str, second: &str) -> Option<EmitToken> {
    match (first, second) {
        ("ny", "linje") | ("ny", "linie") | ("new", "line") => Some(EmitToken::Newline),
        ("nyt", "afsnit") | ("new", "paragraph") => Some(EmitToken::Paragraph),
        ("question", "mark") => Some(EmitToken::Punct('?')),
        ("exclamation", "mark") | ("exclamation", "point") => Some(EmitToken::Punct('!')),
        ("full", "stop") => Some(EmitToken::Punct('.')),
        _ => None,
    }
}

fn match_one_word_punct(word: &str) -> Option<EmitToken> {
    match word {
        "spørgsmålstegn" => Some(EmitToken::Punct('?')),
        "udråbstegn" => Some(EmitToken::Punct('!')),
        "punktum" => Some(EmitToken::Punct('.')),
        "komma" => Some(EmitToken::Punct(',')),
        "semikolon" => Some(EmitToken::Punct(';')),
        "kolon" => Some(EmitToken::Punct(':')),
        "newline" => Some(EmitToken::Newline),
        _ => None,
    }
}

fn is_spoken_filler(word: &str) -> bool {
    matches!(
        word,
        "øh" | "øhh" | "øhhh" | "øhm" | "øhmm" | "øhmh" | "ehm" | "ehmm" | "um" | "umm" | "uh" | "uhh" | "uhm"
    )
}

fn is_stutter_candidate(word: &str) -> bool {
    if word.is_empty() || matches!(word, "ha" | "ho" | "hi" | "ja" | "nej" | "bye") {
        return false;
    }
    word.chars().all(|c| c.is_alphabetic())
}

fn render_tokens(tokens: &[EmitToken]) -> String {
    let mut out = String::new();
    let mut capitalize_next = true;

    for tok in tokens {
        match tok {
            EmitToken::Newline => {
                trim_trailing_spaces(&mut out);
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                capitalize_next = true;
            }
            EmitToken::Paragraph => {
                trim_trailing_spaces(&mut out);
                while out.ends_with('\n') {
                    out.pop();
                }
                if !out.is_empty() {
                    out.push_str("\n\n");
                }
                capitalize_next = true;
            }
            EmitToken::Punct(ch) => {
                trim_trailing_spaces(&mut out);
                if out.is_empty() || out.ends_with('\n') {
                    continue;
                }
                // Replace weak trailing punctuation (e.g. ASR comma right before spoken "punktum"/"spørgsmålstegn").
                if let Some(last) = out.chars().last() {
                    if last == *ch {
                        // Already present; avoid duplicating `..` or `??`.
                    } else if (matches!(last, ',' | ';' | ':')
                        && matches!(ch, '.' | '?' | '!' | ',' | ';' | ':'))
                        || (matches!(last, '.' | '?' | '!') && matches!(ch, '.' | '?' | '!'))
                    {
                        out.pop();
                        out.push(*ch);
                    } else {
                        out.push(*ch);
                    }
                }
                if matches!(ch, '.' | '?' | '!') {
                    capitalize_next = true;
                }
            }
            EmitToken::Word(word) => {
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push(' ');
                }
                let formatted = if capitalize_next && should_auto_capitalize(word) {
                    capitalize_first_char(word)
                } else {
                    word.clone()
                };
                let ends_sentence = formatted
                    .chars()
                    .last()
                    .is_some_and(|c| matches!(c, '.' | '?' | '!'));
                out.push_str(&formatted);
                capitalize_next = ends_sentence;
            }
        }
    }

    out.trim().to_string()
}

fn trim_trailing_spaces(s: &mut String) {
    while s.ends_with(' ') || s.ends_with('\t') {
        s.pop();
    }
}

/// Preserves code identifiers (`camelCase`, `snake_case`, CLI flags, paths, URLs, `@mentions`, `#tags`)
/// when auto-capitalizing sentence starts.
fn should_auto_capitalize(word: &str) -> bool {
    let Some(first) = word.chars().next() else {
        return false;
    };
    if !first.is_lowercase() {
        return false;
    }
    if word.contains('_')
        || word.contains('/')
        || word.contains("::")
        || word.starts_with("http://")
        || word.starts_with("https://")
        || word.starts_with("www.")
    {
        return false;
    }
    // Preserve camelCase identifiers like `cachePrompt` or `iOS`.
    if word.chars().skip(1).any(|c| c.is_uppercase()) {
        return false;
    }
    true
}

fn capitalize_first_char(word: &str) -> String {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(word.len() + 2);
    for up in first.to_uppercase() {
        out.push(up);
    }
    out.push_str(chars.as_str());
    out
}
