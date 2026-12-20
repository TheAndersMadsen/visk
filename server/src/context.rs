//! Cursor-aware continuation formatting and compact Whisper `initial_prompt` builder
//! ported directly from `codictate-core/src/context.rs`.

use std::collections::{HashMap, HashSet};

use crate::dictionary::{is_stopword, Dictionary};

/// Maximum length (in chars) of the Whisper `initial_prompt` string.
pub const MAX_WHISPER_PROMPT_CHARS: usize = 180;

/// Extracts high-signal code identifiers (`camelCase`, `snake_case`, `PascalCase`,
/// `kebab-case`, filenames, acronyms, and proper nouns) from visible text.
pub fn extract_context_terms(raw_text: &str, max_terms: usize) -> Vec<String> {
    if raw_text.trim().is_empty() || max_terms == 0 {
        return Vec::new();
    }

    let mut scores: HashMap<String, (String, u32, u32)> = HashMap::new();

    for raw_piece in raw_text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';' | '"' | '\'' | '`'
                    | '|' | '=' | '+' | '*' | '?' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '~'
            )
    }) {
        let token = raw_piece.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        if token.len() < 2 || token.len() > 64 {
            continue;
        }
        if token.starts_with("http") || token.starts_with("www.") || is_hex_like(token) {
            continue;
        }

        let candidates: Vec<&str> = if token.contains('/') {
            token.split('/').filter(|seg| seg.len() >= 2).collect()
        } else {
            vec![token]
        };

        for cand in candidates {
            let clean = cand.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            let char_len = clean.chars().count();
            if !(2..=48).contains(&char_len) || !clean.chars().any(|c| c.is_alphabetic()) {
                continue;
            }

            let lower = clean.to_lowercase();
            if is_stopword(&lower) {
                continue;
            }

            let signal = classify_term_signal(clean);
            if signal == 0 {
                continue;
            }

            scores
                .entry(lower)
                .and_modify(|(best, best_sig, freq)| {
                    *freq = freq.saturating_add(1);
                    if signal > *best_sig
                        || (signal == *best_sig && count_uppercase(clean) > count_uppercase(best))
                    {
                        *best = clean.to_string();
                        *best_sig = signal;
                    }
                })
                .or_insert_with(|| (clean.to_string(), signal, 1));
        }
    }

    let mut ranked: Vec<(u32, String)> = scores
        .into_values()
        .filter_map(|(term, signal, freq)| {
            if signal <= 10 && term.chars().count() < 4 {
                return None;
            }
            let total = signal + freq.min(10) * 3;
            Some((total, term))
        })
        .collect();

    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.truncate(max_terms);
    ranked.into_iter().map(|(_, t)| t).collect()
}

fn classify_term_signal(token: &str) -> u32 {
    if let Some((stem, ext)) = token.rsplit_once('.')
        && !stem.is_empty()
        && is_code_extension(ext)
    {
        return 45;
    }
    if token.contains('_') {
        let parts: Vec<&str> = token.split('_').filter(|p| !p.is_empty()).collect();
        if parts.len() >= 2 && parts.iter().any(|p| p.chars().any(|c| c.is_alphabetic())) {
            return 40;
        }
    }
    let has_upper = token.chars().any(|c| c.is_uppercase());
    let has_lower = token.chars().any(|c| c.is_lowercase());
    let has_internal_upper = token.chars().skip(1).any(|c| c.is_uppercase());
    if has_upper && has_lower && has_internal_upper {
        return 38;
    }
    if token.contains("::") && token.chars().filter(|&c| c.is_alphabetic()).count() >= 3 {
        return 36;
    }
    if token.contains('-') {
        let parts: Vec<&str> = token.split('-').filter(|p| !p.is_empty()).collect();
        if parts.len() >= 2 && parts.iter().all(|p| p.len() >= 2) {
            return 28;
        }
    }
    let len = token.chars().count();
    if (2..=6).contains(&len)
        && token.chars().all(|c| c.is_uppercase() || c.is_ascii_digit())
        && token.chars().any(|c| c.is_uppercase())
    {
        return 25;
    }
    let mut chars = token.chars();
    if let Some(first) = chars.next()
        && first.is_uppercase()
        && chars.all(|c| c.is_lowercase() || c == '-')
        && len >= 4
    {
        return 10;
    }
    0
}

fn is_code_extension(ext: &str) -> bool {
    matches!(
        ext.to_lowercase().as_str(),
        "rs" | "ts" | "tsx" | "js" | "jsx" | "py" | "go" | "swift" | "m" | "mm"
            | "c" | "cc" | "cpp" | "h" | "hpp" | "metal" | "json" | "toml" | "yaml"
            | "yml" | "sql" | "md" | "sh" | "zsh" | "html" | "css" | "scss" | "xml"
            | "env" | "lock" | "gguf" | "bin" | "dylib" | "txt" | "csv" | "proto"
    )
}

fn is_hex_like(token: &str) -> bool {
    token.len() >= 8 && token.chars().all(|c| c.is_ascii_hexdigit())
}

fn count_uppercase(s: &str) -> usize {
    s.chars().filter(|c| c.is_uppercase()).count()
}

/// Applies Wispr-Flow-style smart leading spacing and mid-sentence lowercase continuation
/// based on the text immediately preceding the cursor (`context_before`).
pub fn format_for_cursor_insertion(text: &str, before_cursor: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if before_cursor.is_empty() {
        return trimmed.to_string();
    }

    let first_new_char = trimmed.chars().next();
    let last_before_char = before_cursor.chars().next_back();

    let starts_with_attached_punct = matches!(
        first_new_char,
        Some('.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '%')
    );
    let ends_with_no_space_char = match last_before_char {
        None => true,
        Some(c) if c.is_whitespace() => true,
        Some('(' | '[' | '{' | '"' | '\'' | '«' | '„' | '/' | '-') => true,
        _ => false,
    };
    let needs_leading_space = !starts_with_attached_punct && !ends_with_no_space_char;

    let continuing_sentence = is_mid_sentence(before_cursor);

    let adjusted = if continuing_sentence && should_lowercase_first_word(trimmed) {
        lowercase_first_char(trimmed)
    } else {
        trimmed.to_string()
    };

    if needs_leading_space {
        format!(" {adjusted}")
    } else {
        adjusted
    }
}

fn is_mid_sentence(before_cursor: &str) -> bool {
    if before_cursor.ends_with('\n') || before_cursor.ends_with('\r') {
        return false;
    }
    let trimmed_end = before_cursor.trim_end();
    if trimmed_end.is_empty() {
        return false;
    }
    match trimmed_end.chars().next_back() {
        Some('.' | '!' | '?' | '\n' | '\r' | '(' | '[' | '{' | '•') => false,
        Some(c) if c.is_alphanumeric() => true,
        Some(',' | ';' | ':' | '–' | '—' | ')') => true,
        _ => false,
    }
}

fn should_lowercase_first_word(text: &str) -> bool {
    let first_word = text
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '.' && c != '_');

    let mut chars = first_word.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_uppercase() {
        return false;
    }
    if first == 'I' {
        match chars.clone().next() {
            None | Some('\'') => return false,
            _ => {}
        }
    }
    if chars.clone().any(|c| c.is_uppercase()) {
        return false;
    }
    if first_word.contains('.') || first_word.contains('_') || first_word.contains('/') {
        return false;
    }
    true
}

fn lowercase_first_char(s: &str) -> String {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(s.len());
    for lc in first.to_lowercase() {
        out.push(lc);
    }
    out.push_str(chars.as_str());
    out
}

/// Builds a compact (`<= 180` chars) Whisper `initial_prompt` seeded from `context_before`
/// (recent preceding words + extracted technical terms) and our Danglish dictionary.
pub fn build_whisper_initial_prompt(
    context_before: Option<&str>,
    dict: &Dictionary,
    layout_lang: Option<&str>,
) -> Option<String> {
    let mut prompt = String::new();
    let mut seen: HashSet<String> = HashSet::new();

    // 1. If the user already has text before the cursor, take the last ~14 words as natural
    //    continuation context (great for code-switching & proper-noun continuity).
    //    Otherwise, only inject a language-specific sentence prompt if language is explicitly forced;
    //    when language is "auto", keep the prompt language-neutral (high-signal bilingual tech terms).
    let ctx_clean = context_before.map(str::trim).filter(|s| !s.is_empty());
    if let Some(ctx) = ctx_clean {
        let words: Vec<&str> = ctx.split_whitespace().collect();
        let tail = if words.len() > 14 {
            words[words.len() - 14..].join(" ")
        } else {
            ctx.to_string()
        };
        let truncated = truncate_chars_on_word_boundary(&tail, 100);
        for word in truncated.split(|c: char| !c.is_alphanumeric() && c != '.' && c != '-') {
            if !word.is_empty() {
                seen.insert(word.to_lowercase());
            }
        }
        prompt.push_str(&truncated);
    } else if let Some(lang) = layout_lang.map(str::trim).filter(|l| !l.is_empty() && *l != "auto") {
        let base = match lang.to_ascii_lowercase().as_str() {
            "da" => "GitHub, pull request, standup meeting, branch, Dotspeak, Kubernetes.",
            "en" => "GitHub, pull request, standup meeting, branch, Dotspeak, Kubernetes.",
            _ => "",
        };
        if !base.is_empty() {
            for word in base.split(|c: char| !c.is_alphanumeric() && c != '.' && c != '-') {
                if !word.is_empty() {
                    seen.insert(word.to_lowercase());
                }
            }
            prompt.push_str(base);
        }
    }

    // 2. Append high-signal terms extracted from `context_before` + top Danglish dictionary terms.
    //    Keep prompt compact (<= 96 chars when no context_before, <= 180 chars with context_before)
    //    so CPU decoder prompt-eval stays fast (< 30 ms) while preserving Danglish tech spellings.
    let prompt_char_budget = if ctx_clean.is_some() {
        MAX_WHISPER_PROMPT_CHARS
    } else {
        96
    };
    let mut candidate_terms: Vec<String> = Vec::new();
    if let Some(ctx) = ctx_clean {
        candidate_terms.extend(extract_context_terms(ctx, 12));
    }
    candidate_terms.extend(dict.top_terms(16));

    let mut added_any = false;
    for term in candidate_terms {
        let clean = term.trim();
        if clean.is_empty() {
            continue;
        }
        if !seen.insert(clean.to_lowercase()) {
            continue;
        }
        let sep = if prompt.is_empty() {
            ""
        } else if !added_any && !prompt.ends_with(',') {
            " "
        } else {
            ", "
        };
        let next_len = prompt.chars().count() + sep.chars().count() + clean.chars().count();
        if next_len > prompt_char_budget {
            continue;
        }
        prompt.push_str(sep);
        prompt.push_str(clean);
        added_any = true;
    }

    (!prompt.is_empty()).then_some(prompt)
}

fn truncate_chars_on_word_boundary(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let clipped: String = s.chars().take(max_chars).collect();
    if let Some(pos) = clipped.rfind(char::is_whitespace) {
        clipped[..pos].trim_end().to_string()
    } else {
        clipped
    }
}
