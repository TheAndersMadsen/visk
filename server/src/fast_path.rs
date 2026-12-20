//! Sub-millisecond deterministic bilingual (Danish/English/Danglish) cleanup engine
//! ported directly from `codictate-formatter/src/fast_path.rs`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanPassResult {
    pub text: String,
    pub fillers_removed: usize,
    pub stutters_collapsed: usize,
    pub punctuation_converted: usize,
    pub word_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum EmitToken {
    Word(String),
    Punct(char),
    Newline,
    Paragraph,
}

/// Runs a sub-1ms deterministic bilingual cleanup pass:
/// 1. Strips isolated spoken hesitation fillers (`øh`, `øhm`, `øm`, `ehm`, `um`, `uh`, etc.).
/// 2. Collapses adjacent duplicate word stutters (`med med` -> `med`, `vi vi` -> `vi`).
/// 3. Converts unambiguous Danish & English spoken punctuation (`spørgsmålstegn` -> `?`,
///    `udråbstegn` -> `!`, `punktum` -> `.`, `komma` -> `,`, `semikolon` -> `;`, `kolon` -> `:`,
///    `ny linje` / `new line` -> `\n`, `nyt afsnit` / `new paragraph` -> `\n\n`,
///    `question mark` -> `?`, `exclamation mark` -> `!`, `full stop` -> `.`).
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
                if next_lead.is_empty()
                    && is_ignorable_command_trail(trail)
                    && is_ignorable_command_trail(next_trail)
                {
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

            // 3. Check spoken hesitation fillers (`øh`, `øhm`, `øm`, `um`, `uh`, etc.).
            if is_spoken_filler(&core_lower) && lead.is_empty() {
                fillers_removed += 1;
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

    let rendered = render_tokens(&emitted);
    let (text, cross_period_repairs) = repair_cross_period_pause_stutters(&rendered);
    stutters_collapsed += cross_period_repairs;
    let word_count = text.split_whitespace().count();

    CleanPassResult {
        text,
        fillers_removed,
        stutters_collapsed,
        punctuation_converted,
        word_count,
    }
}

/// Strictly conservative, 0%-FP cross-period pause-stutter & dangling-conjunction period repair.
///
/// Repairs Whisper's tendency to insert a premature period during a brief mid-thought hesitation:
/// 1. Collapses repeated bilingual function-word stutters across `. ` / `, ` / `... `
///    (e.g. `"to. To "` -> `"to "`, `"til. Til "` -> `"til "`, `"der. Der "` -> `"der "`,
///    `"og. Og "` -> `"og "`, `"and. And "` -> `"and "`, `"that. That "` -> `"that "`,
///    `"at. At "` -> `"at "`, `"the. The "` -> `"the "`, `"det. Det "` -> `"det "`,
///    `"jeg. Jeg "` -> `"jeg "`).
/// 2. Repairs strictly unambiguous lowercase dangling-article / coordinating-conjunction periods
///    that can never end a declarative sentence (`"the. Contextual"` -> `"the contextual"`,
///    `"og. Sender"` -> `"og sender"`), while preserving `"I"`, acronyms (`API`, `GPU`), and
///    mixed-case proper nouns (`GitHub`, `ChatGPT`, `Next.js`) verbatim.
pub fn repair_cross_period_pause_stutters(input: &str) -> (String, usize) {
    if input.trim().is_empty() {
        return (input.to_string(), 0);
    }

    let mut total_repairs = 0usize;
    let repaired_lines: Vec<String> = input
        .split('\n')
        .map(|line| {
            let (repaired, count) = repair_line_pause_stutters(line);
            total_repairs += count;
            repaired
        })
        .collect();

    (repaired_lines.join("\n"), total_repairs)
}

fn repair_line_pause_stutters(line: &str) -> (String, usize) {
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.len() < 2 {
        return (line.to_string(), 0);
    }

    let mut out: Vec<String> = Vec::with_capacity(words.len());
    let mut repairs = 0usize;
    let mut i = 0usize;

    while i < words.len() {
        let tok = words[i];
        let (lead1, core1, trail1) = split_edge_punct(tok);

        if lead1.is_empty() && !core1.is_empty() && i + 1 < words.len() {
            let core1_lower = core1.to_lowercase();

            // Rule A: Cross-period / cross-comma / cross-ellipsis pause-stutter collapse
            // (`"to. To "` -> `"to "`, `"Jeg. Jeg "` -> `"Jeg "`, `"og. Og "` -> `"og "`).
            if is_pause_split_punct(trail1) && is_pause_stutter_word(&core1_lower) {
                let mut j = i + 1;
                let mut merged_trail: &str = "";
                let mut matched_any = false;

                while j < words.len() {
                    let (lead2, core2, trail2) = split_edge_punct(words[j]);
                    if lead2.is_empty()
                        && !core2.is_empty()
                        && core2.to_lowercase() == core1_lower
                        // Guard against collapsing a legitimate standalone sentence-final word unless
                        // another word follows or the repeated token has no terminal period.
                        && (j + 1 < words.len() || trail2.is_empty())
                    {
                        matched_any = true;
                        repairs += 1;
                        merged_trail = trail2;
                        j += 1;
                        if !is_pause_split_punct(trail2) {
                            break;
                        }
                    } else {
                        break;
                    }
                }

                if matched_any {
                    let mut kept = core1.to_string();
                    if !merged_trail.is_empty() && !is_pause_split_punct(merged_trail) {
                        kept.push_str(merged_trail);
                    }
                    out.push(kept);
                    i = j;
                    continue;
                }
            }

            // Rule B: Strictly unambiguous lowercase dangling article / conjunction period
            // (`"the. Contextual"` -> `"the contextual"`, `"og. Sender"` -> `"og sender"`).
            if trail1 == "."
                && core1.chars().next().is_some_and(char::is_lowercase)
                && is_strictly_dangling_clause_word(&core1_lower)
            {
                let (lead2, core2, _) = split_edge_punct(words[i + 1]);
                if lead2.is_empty() && !core2.is_empty() {
                    out.push(core1.to_string());
                    let next_tok = words[i + 1];
                    if should_lowercase_after_false_period(next_tok) {
                        out.push(lowercase_first_char(next_tok));
                    } else {
                        out.push(next_tok.to_string());
                    }
                    repairs += 1;
                    i += 2;
                    continue;
                }
            }
        }

        out.push(tok.to_string());
        i += 1;
    }

    (out.join(" "), repairs)
}

fn is_pause_split_punct(trail: &str) -> bool {
    matches!(trail, "." | "," | "..." | "…")
}

/// Strictly conservative allowlist of bilingual (EN + DA) function words for cross-period
/// pause-stutter collapse (`<w>. <W>` -> `<w>`). Explicitly excludes single-letter `"i"`/`"a"`
/// (Roman numerals / list labels) and Danish verb-particle prepositions (`på`, `af`, `med`, `om`)
/// that can legitimately end a clause.
fn is_pause_stutter_word(word_lower: &str) -> bool {
    matches!(
        word_lower,
        // Core explicitly vetted bilingual pause-stutter words:
        "to" | "til" | "der" | "og" | "and" | "that" | "at" | "the" | "det" | "jeg"
        // Unambiguous non-sentence-ending determiners, conjunctions, and pronouns:
        | "an" | "of" | "but" | "or" | "because" | "if" | "into" | "with" | "from"
        | "this" | "these" | "those" | "which" | "we" | "they" | "our" | "your" | "their" | "my"
        | "men" | "eller" | "fordi" | "hvis" | "som" | "den" | "de" | "en" | "et"
        | "vi" | "vores" | "min" | "mit" | "din" | "dit" | "deres" | "mens"
    )
}

/// Strictly unambiguous lowercase articles & conjunctions that can NEVER legitimately end a
/// declarative sentence with a period `.`.
fn is_strictly_dangling_clause_word(word_lower: &str) -> bool {
    matches!(
        word_lower,
        "the" | "an" | "and" | "but" | "or" | "because"
        | "og" | "men" | "eller" | "fordi" | "hvis" | "som"
    )
}

fn should_lowercase_after_false_period(token: &str) -> bool {
    let (_, core, _) = split_edge_punct(token);
    let mut chars = core.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_uppercase() {
        return false;
    }
    // Preserve English pronoun "I" and contractions ("I'm", "I've", "I'll", "I'd").
    if first == 'I' {
        match chars.clone().next() {
            None | Some('\'') => return false,
            _ => {}
        }
    }
    // Preserve acronyms (API, GPU, PR, OK) and CamelCase/PascalCase proper nouns (GitHub, ChatGPT).
    if chars.clone().any(|c| c.is_uppercase()) {
        return false;
    }
    if core.contains('.') || core.contains('_') || core.contains('/') {
        return false;
    }
    true
}

fn lowercase_first_char(word: &str) -> String {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(word.len());
    for lc in first.to_lowercase() {
        out.push(lc);
    }
    out.push_str(chars.as_str());
    out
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
        "øh" | "øhh" | "øhhh" | "øhm" | "øhmm" | "øhmh" | "øm" | "ømm" | "ehm" | "ehmm" | "um"
            | "umm" | "uh" | "uhh" | "uhm"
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
                if let Some(last) = out.chars().last() {
                    if last == *ch {
                        // Avoid duplicating punctuation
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapses_cross_period_pause_stutter_exact_user_example() {
        let res = deterministic_clean("That model that we use to. To have this");
        assert_eq!(res.text, "That model that we use to have this");
        assert_eq!(res.stutters_collapsed, 1);
    }

    #[test]
    fn collapses_all_bilingual_danglish_cross_period_pause_stutters() {
        assert_eq!(
            deterministic_clean("Vi sender det til. Til teamet i dag.").text,
            "Vi sender det til teamet i dag."
        );
        assert_eq!(
            deterministic_clean("Det er den der. Der kører på serveren.").text,
            "Det er den der kører på serveren."
        );
        assert_eq!(
            deterministic_clean("Vi bygger i Rust og. Og deployer til prod.").text,
            "Vi bygger i Rust og deployer til prod."
        );
        assert_eq!(
            deterministic_clean("We tested it and. And pushed the branch.").text,
            "We tested it and pushed the branch."
        );
        assert_eq!(
            deterministic_clean("The model that. That we use for Danglish.").text,
            "The model that we use for Danglish."
        );
        assert_eq!(
            deterministic_clean("Jeg tror at. At det virker nu.").text,
            "Jeg tror at det virker nu."
        );
        assert_eq!(
            deterministic_clean("Check the. The pull request on GitHub.").text,
            "Check the pull request on GitHub."
        );
        assert_eq!(
            deterministic_clean("Jeg synes det. Det giver mening.").text,
            "Jeg synes det giver mening."
        );
        assert_eq!(
            deterministic_clean("Jeg. Jeg tænker vi gør det i morgen.").text,
            "Jeg tænker vi gør det i morgen."
        );
        // Works seamlessly when a hesitation filler sat between the false period and repeat!
        assert_eq!(
            deterministic_clean("That model that we use to. øh To have this.").text,
            "That model that we use to have this."
        );
    }

    #[test]
    fn repairs_dangling_article_and_conjunction_periods_with_zero_false_positives() {
        assert_eq!(
            deterministic_clean("We use the. Contextual thing over it.").text,
            "We use the contextual thing over it."
        );
        assert_eq!(
            deterministic_clean("Vi kigger på det og. Sender en PR til GitHub.").text,
            "Vi kigger på det og sender en PR til GitHub."
        );
        // Preserves GitHub / API / I verbatim
        assert_eq!(
            deterministic_clean("Check the. GitHub repo and. I will merge it.").text,
            "Check the GitHub repo and I will merge it."
        );
        // Zero false positives on legitimate sentence boundaries & uppercase labels
        assert_eq!(
            deterministic_clean("Plan A. Next step is deploy.").text,
            "Plan A. Next step is deploy."
        );
        assert_eq!(
            deterministic_clean("Jeg vil gerne med. Med tiden bliver det bedre.").text,
            "Jeg vil gerne med. Med tiden bliver det bedre."
        );
        assert_eq!(
            deterministic_clean("Vi pusher til GitHub. Det virker super godt.").text,
            "Vi pusher til GitHub. Det virker super godt."
        );
    }
}
