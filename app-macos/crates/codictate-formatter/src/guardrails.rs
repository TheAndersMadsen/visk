use crate::types::FormatMode;

/// Strips `<think>...</think>` blocks (case-insensitive, multiline, repeated, or unclosed).
///
/// Uses ASCII-only lowercasing so UTF-8 byte offsets remain 1-to-1 with `input` even in
/// the presence of Danish diacritics (`æ`, `ø`, `å`) or multi-byte emoji.
pub fn strip_think_tags(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0;

    while cursor < input.len() {
        let Some(rel_start) = lower[cursor..].find("<think>") else {
            out.push_str(&input[cursor..]);
            break;
        };

        let start = cursor + rel_start;
        out.push_str(&input[cursor..start]);

        let after_open = start + "<think>".len();
        if let Some(rel_end) = lower[after_open..].find("</think>") {
            cursor = after_open + rel_end + "</think>".len();
        } else {
            // Unclosed <think> tag (e.g. model hit max_tokens while thinking): discard remainder.
            break;
        }
    }

    out.trim().to_string()
}

/// Strips optional surrounding markdown code fences (e.g. ```` ```json ... ``` ````)
/// while leaving plain JSON or text intact.
pub fn strip_markdown_fences(input: &str) -> String {
    let trimmed = input.trim();
    if !trimmed.starts_with("```") {
        return trimmed.to_string();
    }

    let without_open = match trimmed.find('\n') {
        Some(nl) => &trimmed[nl + 1..],
        None => return trimmed.to_string(),
    };

    let without_close = without_open
        .trim_end()
        .strip_suffix("```")
        .unwrap_or(without_open);

    without_close.trim().to_string()
}

/// Assembles structured email sections (`greeting`, `body`, `closing`) with clean spacing.
///
/// Empty or whitespace-only `greeting` / `closing` fields are omitted cleanly so there are
/// never stray leading or trailing blank lines.
pub fn assemble_email(greeting: Option<&str>, body: &str, closing: Option<&str>) -> String {
    let mut sections: Vec<String> = Vec::with_capacity(3);

    if let Some(g) = greeting.map(str::trim).filter(|s| !s.is_empty()) {
        sections.push(normalize_blank_lines(g));
    }

    let clean_body = normalize_blank_lines(body.trim());
    if !clean_body.is_empty() {
        sections.push(clean_body);
    }

    if let Some(c) = closing.map(str::trim).filter(|s| !s.is_empty()) {
        sections.push(normalize_blank_lines(c));
    }

    sections.join("\n\n")
}

/// Collapses runs of 3+ consecutive newlines to at most 2 newlines (`\n\n`) and trims
/// trailing spaces per line.
fn normalize_blank_lines(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(normalized.len());
    let mut consecutive_newlines = 0usize;

    for (idx, line) in normalized.split('\n').enumerate() {
        let trimmed_end = line.trim_end();
        if trimmed_end.is_empty() {
            consecutive_newlines += 1;
            if consecutive_newlines <= 1 && !out.is_empty() {
                out.push('\n');
            }
        } else {
            if idx > 0 && !out.is_empty() {
                out.push('\n');
            }
            consecutive_newlines = 0;
            out.push_str(trimmed_end);
        }
    }

    out.trim().to_string()
}

/// Produces clean, faithful fallback text from raw ASR output without dropping content.
pub fn basic_asr_fallback(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<String> = normalized
        .split('\n')
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    normalize_blank_lines(&lines.join("\n"))
}

/// Language marker statistics used by the anti-translation guardrail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LanguageProfile {
    pub da_markers: usize,
    pub da_diacritic_words: usize,
    pub en_markers: usize,
    pub total_words: usize,
}

/// Checks whether the LLM accidentally translated Danish/Danglish to English (or pure
/// English to pure Danish) when operating in a dictation mode (`mode != FormatMode::Command`).
///
/// Returns `Some(reason)` if accidental translation is detected, or `None` if output is safe.
pub fn detect_accidental_translation(
    input: &str,
    output: &str,
    mode: FormatMode,
) -> Option<String> {
    if mode.is_command() {
        // Command Mode explicitly allows voice-directed translation (e.g. "på engelsk").
        return None;
    }

    let in_profile = analyze_language(input, true);
    let out_profile = analyze_language(output, false);

    if in_profile.total_words == 0 || out_profile.total_words == 0 {
        return None;
    }

    // Primary guardrail: Input contained Danish (pure Danish or Danglish code-switching),
    // but output dropped ALL Danish markers and turned into English.
    let self_correction = contains_self_correction_cue(input);
    let input_clearly_has_danish = in_profile.da_markers >= 2
        || (in_profile.da_markers >= 1 && !self_correction && in_profile.total_words >= 2);

    if input_clearly_has_danish && out_profile.da_markers == 0 && out_profile.en_markers >= 2 {
        return Some(format!(
            "suspected DA/Danglish->EN translation (input da_markers={}, en_markers={}; output da_markers={}, en_markers={})",
            in_profile.da_markers,
            in_profile.en_markers,
            out_profile.da_markers,
            out_profile.en_markers
        ));
    }

    // Secondary symmetrical guardrail: Pure English input accidentally translated to pure Danish.
    if in_profile.da_markers == 0
        && in_profile.en_markers >= 3
        && out_profile.en_markers == 0
        && out_profile.da_markers >= 3
    {
        return Some(format!(
            "suspected EN->DA translation (input en_markers={}; output da_markers={}, en_markers=0)",
            in_profile.en_markers, out_profile.da_markers
        ));
    }

    None
}

/// Analyzes Danish and English language markers in `text`.
/// When `strip_spoken_meta` is true, Danish/English spoken fillers and spoken punctuation
/// keywords are ignored so removing `"øh"` or converting `"spørgsmålstegn"` does not
/// produce false-positive translation alerts.
pub fn analyze_language(text: &str, strip_spoken_meta: bool) -> LanguageProfile {
    let raw_tokens = tokenize_words(text);
    let mut da_markers = 0usize;
    let mut da_diacritic_words = 0usize;
    let mut en_markers = 0usize;
    let mut total_words = 0usize;

    let mut i = 0;
    while i < raw_tokens.len() {
        let tok = raw_tokens[i].as_str();

        if strip_spoken_meta {
            // Skip multi-word Danish spoken formatting commands: "ny linje", "nyt afsnit".
            if i + 1 < raw_tokens.len() {
                let next = raw_tokens[i + 1].as_str();
                if (tok == "ny" && next == "linje") || (tok == "nyt" && next == "afsnit") {
                    i += 2;
                    continue;
                }
            }
            if is_spoken_filler_or_punct(tok) {
                i += 1;
                continue;
            }
        }

        total_words += 1;
        let has_da_diacritic = tok.chars().any(|c| matches!(c, 'æ' | 'ø' | 'å'));
        if has_da_diacritic {
            da_diacritic_words += 1;
            da_markers += 1;
        } else if is_danish_marker(tok) {
            da_markers += 1;
        } else if is_english_marker(tok) {
            en_markers += 1;
        }

        i += 1;
    }

    LanguageProfile {
        da_markers,
        da_diacritic_words,
        en_markers,
        total_words,
    }
}

fn tokenize_words(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        if ch.is_alphabetic() || (ch == '\'' && !current.is_empty()) {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            let trimmed = current.trim_matches('\'');
            if !trimmed.is_empty() {
                tokens.push(trimmed.to_string());
            }
            current.clear();
        }
    }

    if !current.is_empty() {
        let trimmed = current.trim_matches('\'');
        if !trimmed.is_empty() {
            tokens.push(trimmed.to_string());
        }
    }

    tokens
}

fn contains_self_correction_cue(text: &str) -> bool {
    let lower = text.to_lowercase();
    const CUES: &[&str] = &[
        "actually",
        "wait ",
        "sorry",
        "i mean",
        "i meant",
        "eller nej",
        "vent ",
        "nej vent",
        "undskyld",
    ];
    CUES.iter().any(|cue| lower.contains(cue))
}

fn is_spoken_filler_or_punct(word: &str) -> bool {
    matches!(
        word,
        "øh" | "øhm"
            | "øhh"
            | "øhmm"
            | "øhmh"
            | "altså"
            | "um"
            | "uh"
            | "uhm"
            | "erm"
            | "komma"
            | "punktum"
            | "spørgsmålstegn"
            | "udråbstegn"
            | "kolon"
            | "semikolon"
    )
}

/// Unambiguous Danish function and everyday content words (deliberately excludes words
/// that collide with standard English or tech abbreviations such as `men`, `her`, `bare`,
/// `var`, `os`, `op`, `se`, `den`, `dig`, `mine`, `dine`, `sin`, `sit`).
fn is_danish_marker(word: &str) -> bool {
    matches!(
        word,
        "jeg"
            | "ikke"
            | "og"
            | "det"
            | "vi"
            | "du"
            | "han"
            | "hun"
            | "der"
            | "som"
            | "med"
            | "til"
            | "fra"
            | "har"
            | "kan"
            | "skal"
            | "vil"
            | "hvad"
            | "hvor"
            | "hvordan"
            | "hvorfor"
            | "hvem"
            | "hvilken"
            | "hvilket"
            | "hvilke"
            | "eller"
            | "lidt"
            | "meget"
            | "godt"
            | "hej"
            | "tak"
            | "venlig"
            | "hilsen"
            | "hilsner"
            | "lige"
            | "bliver"
            | "blev"
            | "efter"
            | "mellem"
            | "gennem"
            | "fordi"
            | "hvis"
            | "mens"
            | "selvom"
            | "stadig"
            | "allerede"
            | "igen"
            | "sammen"
            | "noget"
            | "nogen"
            | "ingen"
            | "alle"
            | "mange"
            | "flere"
            | "andre"
            | "anden"
            | "andet"
            | "denne"
            | "dette"
            | "disse"
            | "vores"
            | "deres"
            | "mig"
            | "jer"
            | "skulle"
            | "kunne"
            | "ville"
            | "burde"
            | "havde"
            | "fik"
            | "gik"
            | "kommer"
            | "kom"
            | "siger"
            | "sagde"
            | "tror"
            | "synes"
            | "bruger"
            | "laver"
            | "lavet"
            | "sende"
            | "sender"
            | "sendt"
            | "tjekke"
            | "tjekker"
            | "fikse"
            | "fikser"
            | "virker"
            | "fejl"
            | "besked"
            | "svar"
            | "morgen"
            | "uge"
            | "virkelig"
            | "egentlig"
            | "nemlig"
            | "faktisk"
            | "heldigvis"
            | "hurtigt"
            | "gerne"
            | "bedre"
            | "bedst"
            | "bedste"
            | "stort"
            | "lille"
            | "nyt"
            | "nye"
            | "gammel"
            | "gamle"
            | "om"
            | "ud"
            | "ind"
            | "ned"
            | "ved"
            | "nu"
    )
}

/// Unambiguous English function and everyday content words (excludes Danish cognates/homographs).
fn is_english_marker(word: &str) -> bool {
    matches!(
        word,
        "the"
            | "and"
            | "am"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "will"
            | "would"
            | "could"
            | "should"
            | "not"
            | "don't"
            | "doesn't"
            | "didn't"
            | "won't"
            | "can't"
            | "shouldn't"
            | "wouldn't"
            | "couldn't"
            | "isn't"
            | "aren't"
            | "wasn't"
            | "weren't"
            | "i'm"
            | "we're"
            | "you're"
            | "they're"
            | "it's"
            | "that's"
            | "let's"
            | "i'll"
            | "we'll"
            | "you'll"
            | "this"
            | "that"
            | "these"
            | "those"
            | "they"
            | "them"
            | "their"
            | "we"
            | "our"
            | "you"
            | "your"
            | "he"
            | "she"
            | "my"
            | "with"
            | "from"
            | "about"
            | "into"
            | "through"
            | "before"
            | "after"
            | "between"
            | "without"
            | "because"
            | "when"
            | "where"
            | "what"
            | "which"
            | "who"
            | "how"
            | "why"
            | "there"
            | "also"
            | "just"
            | "very"
            | "please"
            | "thanks"
            | "thank"
            | "hello"
            | "dear"
            | "regards"
            | "best"
            | "tomorrow"
            | "today"
            | "meeting"
            | "need"
            | "want"
            | "think"
            | "know"
            | "make"
            | "good"
            | "great"
            | "already"
            | "again"
            | "together"
            | "actually"
            | "really"
            | "maybe"
            | "sure"
            | "yes"
            | "but"
            | "then"
            | "now"
            | "only"
            | "going"
            | "doing"
            | "working"
            | "sending"
            | "fixing"
            | "checking"
            | "deploying"
            | "merging"
            | "tired"
            | "ready"
    )
}
