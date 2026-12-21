//! Cursor-aware continuation formatting and the Whisper `initial_prompt` builder.

use crate::dictionary::Dictionary;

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

/// Builds the Whisper `initial_prompt` from the text before the cursor: its last ~14 words
/// (at most 100 characters) as natural continuation context. Without context there is no prompt.
///
/// Earlier versions appended a fixed list of tech terms ("GitHub, pull request, standup meeting,
/// ...") plus dictionary words. On held-out Danish, Danglish and English sets that list did not
/// help and made English worse, so the dictionary is now only used to fix words after decoding.
pub fn build_whisper_initial_prompt(
    context_before: Option<&str>,
    _dict: &Dictionary,
    _layout_lang: Option<&str>,
) -> Option<String> {
    let ctx = context_before.map(str::trim).filter(|s| !s.is_empty())?;
    let words: Vec<&str> = ctx.split_whitespace().collect();
    let tail = if words.len() > 14 {
        words[words.len() - 14..].join(" ")
    } else {
        words.join(" ")
    };
    let prompt = truncate_chars_on_word_boundary(&tail, 100);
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
