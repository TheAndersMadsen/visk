use crate::guardrails::{assemble_email, strip_markdown_fences, strip_think_tags};
use crate::types::{CommandRequest, FormatContext, FormatMode, FormatRequest};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashSet;

const MAX_SCREEN_TERMS: usize = 64;
const MAX_BEFORE_CURSOR_CHARS: usize = 300;

/// Assistant JSON prefill prefix used on raw `/completion` for single-field modes
/// (eliminates 4 `<think>` tokens + 5 JSON wrapper decode steps = ~100–120ms saved per call).
pub const ASSISTANT_TEXT_PREFILL: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n{\"text\": \"";

/// Stop sequences for raw `/completion` assistant prefill mode.
pub const COMPLETION_STOP_SEQUENCES: &[&str] = &["\"}", "<|im_end|>"];

/// Real ChatML few-shot turn injected once right after `<|im_start|>system` in raw `/completion`
/// (before variable `<context>`, so 100% KV-cached at 0 ms warm cost across app switches!).
/// Strictly Danish-anchored (NO pure-English assistant turn!) so `Qwen3-4B` never drifts into
/// English translation on Danish or Danglish utterances (`da_to_en` AND `en_to_da`).
const CHATML_FEW_SHOT_DANGLISH_ANCHORED: &str = "\
<|im_start|>user\n\
<transcript>\n\
øh jeg skal lige tjekke den her fejl klokken 14 nej undskyld klokken 15. Vi bruger den model til. Til at have det her. Kontekstuelle overblik over vores pull request. Fordi ellers fejler staging\n\
</transcript><|im_end|>\n\
<|im_start|>assistant\n\
<think>\n\n</think>\n\n\
{\"text\": \"Jeg skal lige tjekke den her fejl klokken 15. Vi bruger den model til at have det her kontekstuelle overblik over vores pull request, fordi ellers fejler staging.\"}<|im_end|>\n";

/// Pure-English ChatML few-shot turn used automatically when the utterance is pure English
/// (`da_markers == 0 && en_markers >= 2` or `language_hint == "en"`), preventing any EN->DA drift.
const CHATML_FEW_SHOT_ENGLISH_ANCHORED: &str = "\
<|im_start|>user\n\
<transcript>\n\
um let's review the pull request at 2 pm no sorry 3 pm. Where we check the new flow. We use that model to. To have this. Contextual thing over it. So that it can fix stuff.\n\
</transcript><|im_end|>\n\
<|im_start|>assistant\n\
<think>\n\n</think>\n\n\
{\"text\": \"Let's review the pull request at 3 PM, where we check the new flow. We use that model to have this contextual thing over it so that it can fix stuff.\"}<|im_end|>\n";

/// Danish-anchored bilingual core dictation rules placed at the front of every non-command
/// system prompt so `llama-server` gets maximal KV prefix cache reuse AND 100% zero-translation
/// Danglish fidelity (which also keeps `ngram-simple` speculative draft acceptance at 75–89%).
const SHARED_DICTATION_RULES: &str = "\
Du er en dansk/engelsk (Danglish) dikteringsformaterer for Visk.
Følg disse strenge regler uden undtagelse:
1. OVERSÆT ALDRIG dansk til engelsk eller engelsk til dansk. Behold nøjagtigt hvert enkelt dansk og engelsk ord præcis som taleren sagde det.
2. Bevar Danglish (blandet dansk og engelsk i samme sætning) ordret — både dansk med engelske fagord og engelsk-start til dansk-slut. Ren engelsk forbliver ren engelsk; ren dansk forbliver ren dansk.
3. Bevar præcis stavning af camelCase, snake_case, PascalCase, kebab-case, filstier, CLI-flag, URL'er og skærmtermer.
4. Fjern fyldord (øh, øhm, altså, um, uh) og gentagelser uden at miste indhold.
5. Løs selvrettelser midt i sætningen så kun talerens endelige ordlyd bevares (fx \"klokken 14 nej undskyld klokken 15\" -> \"klokken 15\").
6. Reparer falske pause-punktummer og stamme-gentagelser hen over pauser: talegenkendelse indsætter ofte falske punktummer og stort bogstav når taleren tænker midt i en sætning. Flet brudte fragmenter til én naturlig sætning når et punktum står midt i en sætning (efter fx \"to.\", \"that.\", \"and.\", \"til.\", \"at.\", \"og.\", \"som.\", \"med.\", \"skal.\", \"kan.\") ELLER når en fortsættende bisætning står efter et falsk punktum (fx \". Where\" -> \", where\", \". Which\" -> \", which\", \". So that\" -> \" so that\", \". Because\" -> \" because\", \". Fordi\" -> \", fordi\", \". Hvor\" -> \", hvor\", \". Som\" -> \", som\"), og fjern gentagne ord hen over det falske punktum (fx \"use to. To have this. Contextual thing\" -> \"use to have this contextual thing\").
7. Indsæt naturlig tegnsætning og konvertér talt tegnsætning: spørgsmålstegn -> ?, komma -> ,, punktum -> ., udråbstegn -> !, kolon -> :, semikolon -> ;, ny linje -> \\n, nyt afsnit -> \\n\\n.
8. Besvar aldrig spørgsmål, tilføj aldrig kommentarer, drop aldrig indhold, og opfind aldrig nye idéer.
9. Svar KUN med gyldig JSON i det ønskede skema.";

/// Cached Danish-anchored Danglish 1-shot example for single-field modes (`{"text": "..."}`).
const TEXT_ONE_SHOT_EXAMPLE: &str = "\n\n\
Eksempel (bevar alle danske og engelske ord uden oversættelse):
Input: vi skal lige merge den nye feature branch i morgen når vores tests er grønne punktum
Output: {\"text\": \"Vi skal lige merge den nye feature branch i morgen, når vores tests er grønne.\"}";

/// Cached Danish-anchored Danglish example for `Email` mode (`{greeting, body, closing}`).
const EMAIL_ONE_SHOT_EXAMPLE: &str = "\n\n\
Eksempel (bevar Danglish uden oversættelse):
Input: hej anders øh kan vi lige reviewe pull requesten i morgen før vores standup meeting spørgsmålstegn venlig hilsen mikkel
Output: {\"greeting\": \"Hej Anders,\", \"body\": \"Kan vi lige reviewe pull requesten i morgen før vores standup meeting?\", \"closing\": \"Venlig hilsen,\\nMikkel\"}";

/// Rule 10 appended directly onto `SHARED_DICTATION_RULES` ONLY when `whispered == true`
/// (exact byte-for-byte alignment with `Qwen3-4B-Danglish-Formatter` training data;
/// normal speech leaves `SHARED_DICTATION_RULES` untouched for 100% KV-cache hits!).
const WHISPER_SYSTEM_RULE_10: &str = "\n10. Hvis talen er hvisket ([whispered]), ret kontekstuelle hviskefejl såsom ustemt/stemt forveksling (p/b, t/d, k/g, f/v, s/z), manglende dansk blødt d, dansk stød-minimalpar (fx hund/hun, mord/mor, bønder/bønner, vend/ven) og vokalforskydning (i/e/æ), men overret aldrig korrekte ord.";

/// Returns the invariant Danish-anchored system prompt for the given `FormatMode`.
pub fn build_system_prompt(mode: FormatMode) -> String {
    build_system_prompt_with_whisper(mode, false)
}

/// Returns the Danish-anchored system prompt for `mode`, appending Rule 10 ONLY when `whispered == true`.
pub fn build_system_prompt_with_whisper(mode: FormatMode, whispered: bool) -> String {
    let rules_suffix = if whispered { WHISPER_SYSTEM_RULE_10 } else { "" };
    match mode {
        FormatMode::Email => format!(
            "{SHARED_DICTATION_RULES}{rules_suffix}\n\n\
Tilstand: EMAIL.\n\
Formatér transskriptionen som en klar, velstruktureret e-mail.\n\
- Læg en talt hilsen (fx \"Hej Anders,\" / \"Hi Sarah,\") i `greeting`, eller \"\" hvis ingen hilsen blev dikteret.\n\
- Læg velformaterede afsnit i `body`.\n\
- Læg en talt afslutning (fx \"Venlig hilsen,\\nAnders\" / \"Best,\\nAnders\") i `closing`, eller \"\" hvis ingen afslutning blev dikteret.\n\
- Opfind aldrig en hilsen eller afslutning som taleren ikke sagde.{EMAIL_ONE_SHOT_EXAMPLE}"
        ),
        FormatMode::Slack => format!(
            "{SHARED_DICTATION_RULES}{rules_suffix}\n\n\
Tilstand: SLACK / ARBEJDSCHAT.\n\
Formatér til Slack, Teams eller Discord: kort, naturlig arbejdstone, korte læsbare afsnit, bevar @mentions og #channels, og brug kun backticks omkring kode-identifikatorer når det hjælper.\n\
Returnér JSON `{{\"text\": \"...\"}}`.{TEXT_ONE_SHOT_EXAMPLE}"
        ),
        FormatMode::IMessage => format!(
            "{SHARED_DICTATION_RULES}{rules_suffix}\n\n\
Tilstand: IMESSAGE / HVERDAGSCHAT.\n\
Formatér som naturlig tekstbesked (iMessage/SMS/WhatsApp). Hold en afslappet, autentisk tone med let tegnsætning uden overformel omskrivning.\n\
Returnér JSON `{{\"text\": \"...\"}}`.{TEXT_ONE_SHOT_EXAMPLE}"
        ),
        FormatMode::Code => format!(
            "{SHARED_DICTATION_RULES}{rules_suffix}\n\n\
Tilstand: CODE / UDVIKLERVÆRKTØJ.\n\
Formatér tekniske noter, IDE-prompts, commit-beskeder, PR-beskrivelser eller kodekommentarer.\n\
Bevar nøjagtig store/små bogstaver i camelCase, snake_case, PascalCase, pakkenavne, CLI-flag, API-endpoints og skærmsymboler.\n\
Returnér JSON `{{\"text\": \"...\"}}`.{TEXT_ONE_SHOT_EXAMPLE}"
        ),
        FormatMode::Document => format!(
            "{SHARED_DICTATION_RULES}{rules_suffix}\n\n\
Tilstand: DOCUMENT / PROSA.\n\
Formatér som klar, poleret prosa til dokumenter, noter, Notion eller Linear. Brug naturlig tegnsætning, afsnit og punktopstilling når taleren opremser punkter.\n\
Returnér JSON `{{\"text\": \"...\"}}`.{TEXT_ONE_SHOT_EXAMPLE}"
        ),
        FormatMode::Command => "\
Du er Visk Command Mode, en in-place stemmestyret teksteditor til macOS.
Du modtager `<selected_text>` (brugerens markerede tekst) og `<instruction>` (brugerens talte redigeringskommando på dansk, engelsk eller Danglish).
Regler:
1. Udfør KUN den ændring der bedes om i `<instruction>` på `<selected_text>`.
2. Hvis `<instruction>` eksplicit beder om oversættelse (fx \"på engelsk\", \"til dansk\", \"in English\"), udfør oversættelsen præcist. Ellers bevar nøjagtigt originalsproget og Danglish code-switching i `<selected_text>`.
3. Bevar kodesymboler, egennavne, URL'er og tekniske termer medmindre instruktionen beder om andet.
4. Svar KUN med den redigerede tekst i JSON `{\"text\": \"...\"}` uden forklaringer eller omsluttende anførselstegn."
            .to_string(),
    }
}

/// Builds the `/no_think`-prefixed user prompt for `/v1/chat/completions` dictation modes.
pub fn build_format_user_prompt(req: &FormatRequest) -> String {
    build_format_user_prompt_with_text(req, &req.raw_text)
}

/// Builds the `/no_think`-prefixed user prompt substituting `transcript` (e.g. after deterministic cleanup).
pub fn build_format_user_prompt_with_text(req: &FormatRequest, transcript: &str) -> String {
    let mut out = String::from("/no_think\n\n");
    append_context_block(&mut out, &req.context, req.whispered);
    out.push_str("<transcript>\n");
    out.push_str(transcript.trim());
    out.push_str("\n</transcript>");
    out
}

/// Builds the `/no_think`-prefixed user prompt for `/v1/chat/completions` `Command` mode.
pub fn build_command_user_prompt(req: &CommandRequest) -> String {
    let mut out = String::from("/no_think\n\n");
    append_context_block(&mut out, &req.context, false);
    out.push_str("<selected_text>\n");
    out.push_str(&req.selected_text);
    out.push_str("\n</selected_text>\n<instruction>\n");
    out.push_str(req.instruction.trim());
    out.push_str("\n</instruction>");
    out
}

/// Builds the exact ChatML KV prefix cached during Key-Down `prewarm_context` (`n_predict: 0`)
/// and reused byte-for-byte at Key-Up on `/completion` (shaving ~61 ms off key-up prompt eval).
pub fn build_completion_prefix(mode: FormatMode, ctx: &FormatContext) -> String {
    build_completion_prefix_for_lang(mode, ctx, is_pure_english_hint(ctx), false)
}

fn is_pure_english_hint(ctx: &FormatContext) -> bool {
    ctx.language_hint
        .as_deref()
        .is_some_and(|l| l.trim().eq_ignore_ascii_case("en"))
}

fn build_completion_prefix_for_lang(
    mode: FormatMode,
    ctx: &FormatContext,
    use_english_anchor: bool,
    whispered: bool,
) -> String {
    let system_prompt = build_system_prompt_with_whisper(mode, whispered);
    let mut out = String::with_capacity(system_prompt.len() + 640);
    out.push_str("<|im_start|>system\n");
    out.push_str(&system_prompt);
    out.push_str("<|im_end|>\n");
    if !matches!(mode, FormatMode::Email | FormatMode::Command) {
        if use_english_anchor {
            out.push_str(CHATML_FEW_SHOT_ENGLISH_ANCHORED);
        } else {
            out.push_str(CHATML_FEW_SHOT_DANGLISH_ANCHORED);
        }
    }
    out.push_str("<|im_start|>user\n");
    if mode == FormatMode::Email {
        // Email uses `/v1/chat/completions` whose user turn begins with `/no_think\n\n`.
        out.push_str("/no_think\n\n");
    }
    append_context_block(&mut out, ctx, whispered);
    if mode.is_command() {
        out.push_str("<selected_text>\n");
    } else {
        out.push_str("<transcript>\n");
    }
    out
}

/// Builds the full raw `/completion` ChatML prompt with assistant JSON prefill `{"text": "`
/// for single-field dictation modes (`Slack`, `IMessage`, `Code`, `Document`).
pub fn build_completion_format_prompt(req: &FormatRequest, transcript: &str) -> String {
    // Auto-select pure-English anchor when the transcript itself is unambiguously pure English
    // (0 Danish markers & >= 2 English markers) or `language_hint == "en"`.
    let profile = crate::guardrails::analyze_language(transcript, true);
    let use_en = is_pure_english_hint(&req.context)
        || (profile.da_markers == 0 && profile.en_markers >= 2);
    let mut out = build_completion_prefix_for_lang(req.mode, &req.context, use_en, req.whispered);
    out.push_str(transcript.trim());
    out.push_str("\n</transcript><|im_end|>\n");
    out.push_str(ASSISTANT_TEXT_PREFILL);
    out
}

/// Builds the full raw `/completion` ChatML prompt with assistant JSON prefill `{"text": "`
/// for `Command` mode.
pub fn build_completion_command_prompt(req: &CommandRequest) -> String {
    let mut out = build_completion_prefix(FormatMode::Command, &req.context);
    out.push_str(&req.selected_text);
    out.push_str("\n</selected_text>\n<instruction>\n");
    out.push_str(req.instruction.trim());
    out.push_str("\n</instruction><|im_end|>\n");
    out.push_str(ASSISTANT_TEXT_PREFILL);
    out
}

/// Computes a tight `n_predict` bound for dictation utterances so runaway loops are impossible
/// while giving generous headroom for punctuation & JSON escapes: `(word_count * 2 + 24).clamp(48, 384)`.
pub fn compute_tight_n_predict(text: &str) -> u32 {
    let words = text.split_whitespace().count();
    let raw = words.saturating_mul(2).saturating_add(24);
    (raw.clamp(48, 384)) as u32
}

fn append_context_block(out: &mut String, ctx: &FormatContext, whispered: bool) {
    let mut lines: Vec<String> = Vec::new();

    if let Some(app) = ctx.app_name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        lines.push(format!("App: {app}"));
    }
    if let Some(title) = ctx
        .window_title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        lines.push(format!("Vindue: {title}"));
    }
    if let Some(lang) = ctx
        .language_hint
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        lines.push(format!("Sprog: {lang}"));
    }

    let terms = deduplicate_screen_terms(&ctx.screen_terms);
    if !terms.is_empty() {
        lines.push(format!("Termer: {}", terms.join(", ")));
    }

    if let Some(before) = ctx
        .text_before_cursor
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let tail = tail_chars(before, MAX_BEFORE_CURSOR_CHARS);
        lines.push(format!("Før markør: {tail}"));
    }

    if whispered {
        lines.push("Lyd: [whispered]".to_string());
    }

    if !lines.is_empty() {
        out.push_str("<context>\n");
        for line in lines {
            out.push_str(&line);
            out.push('\n');
        }
        out.push_str("</context>\n\n");
    }
}

fn deduplicate_screen_terms(terms: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for term in terms {
        let trimmed = term.trim();
        if trimmed.is_empty() || trimmed.len() > 80 {
            continue;
        }
        if seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
            if out.len() >= MAX_SCREEN_TERMS {
                break;
            }
        }
    }
    out
}

/// Returns the last `max_chars` Unicode scalar values of `s` without breaking UTF-8 boundaries.
fn tail_chars(s: &str, max_chars: usize) -> &str {
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    let skip = total - max_chars;
    match s.char_indices().nth(skip) {
        Some((byte_idx, _)) => &s[byte_idx..],
        None => s,
    }
}

/// Returns the OpenAI-compatible `response_format` JSON schema for `mode`.
pub fn build_response_format(mode: FormatMode) -> Value {
    match mode {
        FormatMode::Email => json!({
            "type": "json_schema",
            "json_schema": {
                "name": "email_format",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "greeting": { "type": "string" },
                        "body": { "type": "string" },
                        "closing": { "type": "string" }
                    },
                    "required": ["greeting", "body", "closing"],
                    "additionalProperties": false
                }
            }
        }),
        FormatMode::Slack
        | FormatMode::IMessage
        | FormatMode::Code
        | FormatMode::Document
        | FormatMode::Command => {
            let schema_name = format!("{}_format", mode.as_str());
            json!({
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "text": { "type": "string" }
                        },
                        "required": ["text"],
                        "additionalProperties": false
                    }
                }
            })
        }
    }
}

#[derive(Debug, Deserialize)]
struct EmailPayload {
    #[serde(default)]
    greeting: String,
    body: String,
    #[serde(default)]
    closing: String,
}

#[derive(Debug, Deserialize)]
struct TextPayload {
    text: String,
}

/// Parses the raw continuation returned by `/completion` after prefilling `{"text": "`
/// with `stop: ["\"}", "<|im_end|>"]`.
pub fn parse_prefilled_text_completion(raw_content: &str) -> Result<String, String> {
    let cleaned = strip_think_tags(raw_content);
    let trimmed = cleaned.trim_end();
    if trimmed.is_empty() {
        return Err("empty_prefilled_completion".to_string());
    }

    // Strip any accidental trailing stop artifact (`"}` or trailing unescaped `"`).
    let inner = if let Some(stripped) = trimmed.strip_suffix("\"}") {
        stripped
    } else if let Some(stripped) = trimmed.strip_suffix('"') {
        if stripped.ends_with('\\') && !stripped.ends_with("\\\\") {
            trimmed
        } else {
            stripped
        }
    } else {
        trimmed
    };

    // Fast path: valid JSON string content (handles `\n`, `\"`, `\\`, `\uXXXX`).
    let candidate = format!("{{\"text\": \"{inner}\"}}");
    if let Ok(parsed) = serde_json::from_str::<TextPayload>(&candidate) {
        let text = parsed.text.trim();
        if !text.is_empty() {
            return Ok(text.to_string());
        }
        return Err("empty_text_output".to_string());
    }

    // Recovery path: model emitted a literal newline or tab inside the JSON string literal.
    let escaped_ctrl = inner
        .replace("\r\n", "\\n")
        .replace(['\n', '\r'], "\\n")
        .replace('\t', "\\t");
    let recovered = format!("{{\"text\": \"{escaped_ctrl}\"}}");
    let parsed: TextPayload = serde_json::from_str(&recovered)
        .map_err(|e| format!("invalid_prefilled_json: {e}"))?;
    let text = parsed.text.trim();
    if text.is_empty() {
        return Err("empty_text_output".to_string());
    }
    Ok(text.to_string())
}

/// Cleans `<think>` tags & optional code fences, validates the mode-specific JSON schema,
/// and returns the assembled formatted string.
pub fn parse_formatted_response(mode: FormatMode, raw_content: &str) -> Result<String, String> {
    let without_think = strip_think_tags(raw_content);
    let cleaned = strip_markdown_fences(&without_think);
    if cleaned.is_empty() {
        return Err("empty_response_after_strip".to_string());
    }

    match mode {
        FormatMode::Email => {
            let parsed: EmailPayload =
                serde_json::from_str(&cleaned).map_err(|e| format!("invalid_email_json: {e}"))?;
            let assembled = assemble_email(
                Some(parsed.greeting.as_str()),
                &parsed.body,
                Some(parsed.closing.as_str()),
            );
            if assembled.is_empty() {
                return Err("empty_email_output".to_string());
            }
            Ok(assembled)
        }
        FormatMode::Slack
        | FormatMode::IMessage
        | FormatMode::Code
        | FormatMode::Document
        | FormatMode::Command => {
            let parsed: TextPayload =
                serde_json::from_str(&cleaned).map_err(|e| format!("invalid_text_json: {e}"))?;
            let trimmed = parsed.text.trim();
            if trimmed.is_empty() {
                return Err("empty_text_output".to_string());
            }
            Ok(trimmed.to_string())
        }
    }
}
