//! Bilingual Danglish (Danish + English) LLM formatter prompts, JSON Schemas,
//! and llama.cpp GBNF grammars for all 6 dictation modes.

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::context::{AppCategory, ScreenContext};

/// All 6 supported Codictate formatting modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptMode {
    Email,
    Slack,
    IMessage,
    Code,
    Document,
    Command,
}

impl PromptMode {
    pub const ALL: [Self; 6] = [
        Self::Email,
        Self::Slack,
        Self::IMessage,
        Self::Code,
        Self::Document,
        Self::Command,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Email => "email",
            Self::Slack => "slack",
            Self::IMessage => "imessage",
            Self::Code => "code",
            Self::Document => "document",
            Self::Command => "command",
        }
    }

    pub fn from_category(category: AppCategory) -> Self {
        match category {
            AppCategory::Email => Self::Email,
            AppCategory::Slack => Self::Slack,
            AppCategory::IMessage => Self::IMessage,
            AppCategory::Code => Self::Code,
            AppCategory::Document | AppCategory::Browser | AppCategory::General => Self::Document,
        }
    }
}

/// Optional per-request tuning options passed into prompt construction.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FormatterOptions {
    /// Optional sender name for email sign-offs when appropriate.
    pub user_display_name: Option<String>,
    /// Whether to append `/no_think` directive for Qwen3 models to keep latency minimal.
    #[serde(default = "default_true")]
    pub disable_thinking: bool,
}

fn default_true() -> bool {
    true
}

/// Complete prompt bundle ready to submit to `llama-server` (`/v1/chat/completions` or `/completion`).
#[derive(Debug, Clone, PartialEq)]
pub struct FormatterPrompt {
    pub mode: PromptMode,
    pub system_prompt: String,
    pub user_prompt: String,
    pub json_schema: Value,
    pub gbnf_grammar: String,
    pub temperature: f32,
    pub max_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CommandAction {
    Replace,
    Insert,
    Reply,
}

/// Parsed structured output returned by the formatter LLM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedOutput {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<CommandAction>,
}

const BILINGUAL_CORE_RULES: &str = "\
You are Visk, an ultra-accurate local speech-to-text post-processor for bilingual Danish/English (Danglish) speakers.

ABSOLUTE LANGUAGE RULES (NEVER VIOLATE):
1. NEVER translate Danish into English or English into Danish. Preserve the exact language of every clause and word.
2. Preserve mixed-language Danglish code-switching verbatim — including sentences that start in English and end in Danish (e.g., \"Hey team, kan vi lige merge den her pull request?\") or Danish sentences with English technical terms (e.g., \"Vi deployer vores Kubernetes cluster med Terraform\").
3. Resolve spoken self-corrections naturally, keeping ONLY the speaker's final intended wording (e.g., \"mødet er klokken 14, nej undskyld klokken 15\" -> \"Mødet er klokken 15.\"; \"send it to Bob, actually make that Sarah\" -> \"Send it to Sarah.\").
4. Strip verbal fillers, hesitations, and stutters (\"øh\", \"øhm\", \"ehm\", \"um\", \"uh\", repeated words like \"vi vi skal\" -> \"vi skal\") without removing meaningful content or changing tone.
5. Repair false pause breaks and cross-period stutters: speech recognition often inserts false periods and capitalization when the speaker pauses mid-sentence to think of the next word. Merge broken fragments into one smooth, grammatical sentence whenever a period appears mid-clause (e.g., after prepositions, auxiliaries, conjunctions, or incomplete phrases like \"to.\", \"that.\", \"and.\", \"til.\", \"at.\", \"og.\", \"som.\", \"med.\", \"skal.\", \"kan.\", or before dependent continuations like \". Where\", \". So that\", \". Because\", \". Som\", \". Fordi\", \". Hvor\"), and collapse duplicated stutter words across the false period (e.g., \"use to. To have this. Contextual thing\" -> \"use to have this contextual thing\"; \"til. Til at have det her. Kontekstuelle overblik\" -> \"til at have det her kontekstuelle overblik\"). Never invent new ideas or drop real content.
6. Convert spoken Danish and English punctuation commands into real punctuation:
   - \"punktum\" / \"period\" / \"full stop\" -> \".\"
   - \"komma\" / \"comma\" -> \",\"
   - \"spørgsmålstegn\" / \"question mark\" -> \"?\"
   - \"udråbstegn\" / \"exclamation mark\" -> \"!\"
   - \"kolon\" / \"colon\" -> \":\"
   - \"semikolon\" / \"semicolon\" -> \";\"
   - \"ny linje\" / \"new line\" -> \"\\n\"
   - \"nyt afsnit\" / \"new paragraph\" -> \"\\n\\n\"
7. Use the provided Screen Context terms strictly as spelling hints for identifiers, filenames, product names, and proper nouns. Do NOT invent or hallucinate text not spoken by the user.
8. Output ONLY valid JSON matching the requested schema. No markdown fences, no commentary.";

const GBNF_STRING_DEFS: &str = r#"string ::= "\"" (
  [^"\\\x7F\x00-\x1F] |
  "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
)* "\""
ws     ::= [ \t\n]*"#;

/// Returns the llama.cpp GBNF grammar enforcing strict JSON output for the given mode.
pub fn gbnf_grammar_for_mode(mode: PromptMode) -> String {
    match mode {
        PromptMode::Email => format!(
            "root   ::= \"{{\" ws \"\\\"subject\\\"\" ws \":\" ws (string | \"null\") ws \",\" ws \"\\\"text\\\"\" ws \":\" ws string ws \"}}\"\n{GBNF_STRING_DEFS}\n"
        ),
        PromptMode::Command => format!(
            "root   ::= \"{{\" ws \"\\\"action\\\"\" ws \":\" ws (\"\\\"replace\\\"\" | \"\\\"insert\\\"\" | \"\\\"reply\\\"\") ws \",\" ws \"\\\"text\\\"\" ws \":\" ws string ws \"}}\"\n{GBNF_STRING_DEFS}\n"
        ),
        PromptMode::Slack | PromptMode::IMessage | PromptMode::Code | PromptMode::Document => {
            format!(
                "root   ::= \"{{\" ws \"\\\"text\\\"\" ws \":\" ws string ws \"}}\"\n{GBNF_STRING_DEFS}\n"
            )
        }
    }
}

/// Returns the JSON Schema (`serde_json::Value`) compatible with `llama-server`
/// `response_format: { type: "json_schema", json_schema: ... }` for the given mode.
pub fn json_schema_for_mode(mode: PromptMode) -> Value {
    match mode {
        PromptMode::Email => json!({
            "type": "object",
            "properties": {
                "subject": {
                    "type": ["string", "null"],
                    "description": "Optional email subject line only if explicitly dictated, otherwise null."
                },
                "text": {
                    "type": "string",
                    "description": "Formatted email body text preserving original Danish/English language."
                }
            },
            "required": ["subject", "text"],
            "additionalProperties": false
        }),
        PromptMode::Command => json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["replace", "insert", "reply"],
                    "description": "replace modifies selected_text, insert adds new text, reply answers a question."
                },
                "text": {
                    "type": "string",
                    "description": "The transformed, inserted, or reply text in the user's original language."
                }
            },
            "required": ["action", "text"],
            "additionalProperties": false
        }),
        PromptMode::Slack | PromptMode::IMessage | PromptMode::Code | PromptMode::Document => {
            json!({
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Formatted dictation text preserving original Danish/English language."
                    }
                },
                "required": ["text"],
                "additionalProperties": false
            })
        }
    }
}

/// Builds the complete system prompt, user prompt, JSON Schema, and GBNF grammar for any mode.
pub fn build_formatter_prompt(
    mode: PromptMode,
    raw_transcript: &str,
    ctx: &ScreenContext,
    options: &FormatterOptions,
) -> FormatterPrompt {
    let mode_instructions = match mode {
        PromptMode::Email => {
            let sender_hint = options
                .user_display_name
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(|name| {
                    format!(
                        "\n- If the user dictates a closing sign-off without naming themselves, you may sign with \"{name}\"; otherwise do not add an unrequested signature."
                    )
                })
                .unwrap_or_default();

            format!(
                "MODE: EMAIL\n\
- Format as a clean, clear, well-structured email with natural paragraph breaks.\n\
- Keep greetings and sign-offs in the exact language spoken (e.g., \"Hej Anders,\" / \"Bedste hilsner,\" or \"Hi team,\" / \"Best,\").\n\
- Convert enumerated items into clean bullet points when clearly listing 3+ items.\n\
- Set \"subject\" ONLY if the speaker explicitly dictated a subject line (e.g. \"emne: ...\" or \"subject: ...\"); otherwise set \"subject\": null.{sender_hint}\n\
- Return JSON: {{\"subject\": string | null, \"text\": string}}."
            )
        }
        PromptMode::Slack => "MODE: SLACK / TEAM CHAT\n\
- Format as a concise, natural team chat message (Slack / Discord / Microsoft Teams).\n\
- Keep tone conversational and direct; do NOT turn a short message into a formal letter.\n\
- Preserve inline `code` backticks for obvious CLI commands, file paths, or code identifiers when helpful.\n\
- Format multi-item updates as compact bullet lists (`- `) when clearly spoken as a list.\n\
- Avoid unsolicited emoji unless explicitly spoken.\n\
- Return JSON: {\"text\": string}."
            .to_string(),
        PromptMode::IMessage => "MODE: IMESSAGE / SMS / CHAT\n\
- Format as a natural, casual, lightweight personal message (Messages / WhatsApp / Beeper).\n\
- Keep it crisp and human; do NOT over-formalize or add greetings/sign-offs.\n\
- Keep punctuation clean and natural; single-sentence casual messages can stay concise.\n\
- Do NOT add unsolicited emoji.\n\
- Return JSON: {\"text\": string}."
            .to_string(),
        PromptMode::Code => "MODE: CODE / DEVELOPER PROMPT / TERMINAL\n\
- Preserve ALL technical identifiers, file names, flags, CLI commands, camelCase, snake_case, PascalCase, and API names accurately using the Screen Context terms whenever they match.\n\
- Keep technical Danglish natural (e.g., \"Refaktorer `build_whisper_initial_prompt` i `context.rs` så den respekterer `blocked_for_privacy`.\").\n\
- Wrap exact filenames, function names, types, or CLI flags in inline backticks when writing developer instructions or PR comments; omit backticks if text_before_cursor indicates plain code/terminal input.\n\
- Never translate programming keywords or identifiers.\n\
- Return JSON: {\"text\": string}."
            .to_string(),
        PromptMode::Document => "MODE: DOCUMENT / NOTES / GENERAL PROSE\n\
- Format as clean, readable prose with accurate capitalization, punctuation, and natural paragraph breaks.\n\
- Structure spoken lists into clean markdown bullet or numbered lists when clearly enumerated.\n\
- Respect text_before_cursor so the formatted text continues naturally from what is already written.\n\
- Return JSON: {\"text\": string}."
            .to_string(),
        PromptMode::Command => "MODE: VOICE COMMAND (TRANSFORM / EDIT / GENERATE)\n\
- The user is issuing a voice instruction, often targeting `selected_text` in the active app.\n\
- If `selected_text` is present and the user asks to rewrite, shorten, fix grammar, change tone, format as bullets, or edit it, perform the requested transformation on `selected_text` and set \"action\": \"replace\".\n\
- ONLY translate `selected_text` if the user EXPLICITLY commands a translation (e.g. \"oversæt til engelsk\" or \"translate to Danish\"). Otherwise strictly preserve the language of `selected_text` / the command.\n\
- If `selected_text` is empty and the user asks to draft or insert content, set \"action\": \"insert\".\n\
- If the user asks a quick question expecting an answer, set \"action\": \"reply\".\n\
- Return JSON: {\"action\": \"replace\" | \"insert\" | \"reply\", \"text\": string}."
            .to_string(),
    };

    let system_prompt = format!("{BILINGUAL_CORE_RULES}\n\n{mode_instructions}");

    let mut user_sections = Vec::new();
    let app_label = if ctx.app_name.trim().is_empty() {
        ctx.category.as_str().to_string()
    } else {
        format!("{} ({})", ctx.app_name.trim(), ctx.category.as_str())
    };
    user_sections.push(format!("Active app: {app_label}"));

    if !ctx.blocked_for_privacy {
        if !ctx.screen_terms.is_empty() {
            let terms: Vec<&str> = ctx.screen_terms.iter().take(24).map(String::as_str).collect();
            user_sections.push(format!("Screen terms (spelling hints): {}", terms.join(", ")));
        }
        if !ctx.text_before_cursor.trim().is_empty() {
            let tail = tail_chars(&ctx.text_before_cursor, 200);
            user_sections.push(format!("Text before cursor: {:?}", tail));
        }
        if !ctx.selected_text.trim().is_empty() {
            let selected = head_chars(&ctx.selected_text, 1200);
            user_sections.push(format!("Selected text:\n\"\"\"\n{selected}\n\"\"\""));
        }
    }

    user_sections.push(format!(
        "Raw transcript:\n\"\"\"\n{}\n\"\"\"",
        raw_transcript.trim()
    ));

    if options.disable_thinking {
        user_sections.push("/no_think".to_string());
    }

    let user_prompt = user_sections.join("\n\n");

    // Estimate generous yet bounded max_tokens so formatter never loops.
    let transcript_words = raw_transcript.split_whitespace().count() as u32;
    let base_max = match mode {
        PromptMode::Command => 768,
        PromptMode::Email | PromptMode::Document => 512,
        PromptMode::Code => 512,
        PromptMode::Slack | PromptMode::IMessage => 384,
    };
    let max_tokens = (transcript_words.saturating_mul(3).saturating_add(96))
        .max(base_max)
        .min(2048);

    FormatterPrompt {
        mode,
        system_prompt,
        user_prompt,
        json_schema: json_schema_for_mode(mode),
        gbnf_grammar: gbnf_grammar_for_mode(mode),
        temperature: 0.0,
        max_tokens,
    }
}

/// Parses raw LLM output into [`FormattedOutput`], safely stripping any accidental
/// `<think>...</think>` blocks or markdown code fences before deserializing JSON.
pub fn parse_formatter_response(mode: PromptMode, raw_response: &str) -> Result<FormattedOutput> {
    let cleaned = strip_think_and_fences(raw_response);
    let value: Value = serde_json::from_str(cleaned)
        .with_context(|| format!("failed to parse formatter JSON for mode {}", mode.as_str()))?;

    let obj = value
        .as_object()
        .ok_or_else(|| anyhow!("formatter response JSON was not an object"))?;

    let text = obj
        .get("text")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("formatter JSON missing string field `text`"))?
        .to_string();

    let subject = match mode {
        PromptMode::Email => match obj.get("subject") {
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
            Some(Value::Null) | Some(Value::String(_)) | None => None,
            Some(other) => {
                return Err(anyhow!("invalid `subject` field type in Email JSON: {other}"));
            }
        },
        _ => None,
    };

    let action = match mode {
        PromptMode::Command => {
            let act_str = obj
                .get("action")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("Command JSON missing string field `action`"))?;
            let act = match act_str {
                "replace" => CommandAction::Replace,
                "insert" => CommandAction::Insert,
                "reply" => CommandAction::Reply,
                other => return Err(anyhow!("unknown Command `action` value: {other}")),
            };
            Some(act)
        }
        _ => None,
    };

    Ok(FormattedOutput {
        text,
        subject,
        action,
    })
}

fn strip_think_and_fences(raw: &str) -> &str {
    let mut s = raw.trim();

    // Strip leading <think>...</think> block if a reasoning model emitted one.
    if let Some(after_open) = s.strip_prefix("<think>")
        && let Some(end_idx) = after_open.find("</think>") {
            s = after_open[end_idx + "</think>".len()..].trim();
        }

    // Strip ```json ... ``` or ``` ... ``` fences if present.
    if let Some(rest) = s.strip_prefix("```") {
        let rest = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        let rest = rest.trim_start_matches(['\r', '\n']);
        if let Some(inner) = rest.strip_suffix("```") {
            s = inner.trim();
        }
    }

    s
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    s.chars().skip(count - max_chars).collect()
}

fn head_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    s.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_six_modes_generate_valid_prompts_schemas_and_gbnf() {
        let ctx = ScreenContext {
            app_name: "Cursor".into(),
            bundle_id: "com.todesktop.230313mzl4w4u92".into(),
            window_title: "codictate-core — prompts.rs".into(),
            category: AppCategory::Code,
            text_before_cursor: "Vi skal lige ".into(),
            text_after_cursor: String::new(),
            selected_text: "old code block".into(),
            screen_terms: vec!["ScreenContext".into(), "prompts.rs".into()],
            blocked_for_privacy: false,
        };
        let opts = FormatterOptions {
            user_display_name: Some("Anders Madsen".into()),
            disable_thinking: true,
        };

        for mode in PromptMode::ALL {
            let built = build_formatter_prompt(
                mode,
                "Hey team, øh kan vi lige tjekke prompts.rs spørgsmålstegn",
                &ctx,
                &opts,
            );

            // Bilingual anti-translation & false-pause repair rules present in every mode
            assert!(built.system_prompt.contains("NEVER translate Danish into English"));
            assert!(built.system_prompt.contains("spørgsmålstegn"));
            assert!(built.system_prompt.contains("self-corrections"));
            assert!(built.system_prompt.contains("false pause breaks"));

            // Context injected cleanly
            assert!(built.user_prompt.contains("Cursor"));
            assert!(built.user_prompt.contains("ScreenContext"));
            assert!(built.user_prompt.contains("prompts.rs"));
            assert!(built.user_prompt.contains("Vi skal lige "));
            assert!(built.user_prompt.contains("old code block"));

            // JSON Schema validation
            let schema_obj = built.json_schema.as_object().expect("schema object");
            assert_eq!(schema_obj.get("type"), Some(&json!("object")));
            assert_eq!(schema_obj.get("additionalProperties"), Some(&json!(false)));
            let props = schema_obj
                .get("properties")
                .and_then(Value::as_object)
                .expect("properties");
            assert!(props.contains_key("text"));

            // GBNF grammar validation
            assert!(built.gbnf_grammar.contains("root   ::="));
            assert!(built.gbnf_grammar.contains("string ::="));
            assert!(built.gbnf_grammar.contains("\\\"text\\\""));

            match mode {
                PromptMode::Email => {
                    assert!(props.contains_key("subject"));
                    assert!(built.gbnf_grammar.contains("\\\"subject\\\""));
                }
                PromptMode::Command => {
                    assert!(props.contains_key("action"));
                    assert!(built.gbnf_grammar.contains("\\\"action\\\""));
                    assert!(built.gbnf_grammar.contains("\\\"replace\\\""));
                }
                _ => {}
            }
        }
    }

    #[test]
    fn privacy_blocked_context_never_injects_screen_text_into_prompts() {
        let ctx = ScreenContext {
            app_name: "1Password".into(),
            bundle_id: "com.1password.1password".into(),
            category: AppCategory::General,
            text_before_cursor: "SuperSecretBefore".into(),
            selected_text: "SuperSecretSelected".into(),
            screen_terms: vec!["SecretVaultTerm".into()],
            blocked_for_privacy: true,
            ..Default::default()
        };

        let built = build_formatter_prompt(
            PromptMode::Document,
            "Hej verden",
            &ctx,
            &FormatterOptions::default(),
        );
        assert!(!built.user_prompt.contains("SuperSecretBefore"));
        assert!(!built.user_prompt.contains("SuperSecretSelected"));
        assert!(!built.user_prompt.contains("SecretVaultTerm"));
    }

    #[test]
    fn parses_all_mode_responses_including_think_tags_and_fences() {
        let email = parse_formatter_response(
            PromptMode::Email,
            "<think>reasoning</think>\n```json\n{\"subject\": \"Status på deploy\", \"text\": \"Hej team,\\n\\nVi er klar!\"}\n```",
        )
        .expect("parse email");
        assert_eq!(email.subject.as_deref(), Some("Status på deploy"));
        assert_eq!(email.text, "Hej team,\n\nVi er klar!");

        let cmd = parse_formatter_response(
            PromptMode::Command,
            "{\"action\":\"replace\",\"text\":\"Kortere version.\"}",
        )
        .expect("parse command");
        assert_eq!(cmd.action, Some(CommandAction::Replace));
        assert_eq!(cmd.text, "Kortere version.");

        let slack = parse_formatter_response(
            PromptMode::Slack,
            "{\"text\":\"Hey team, kan vi lige merge PR'en?\"}",
        )
        .expect("parse slack");
        assert_eq!(slack.text, "Hey team, kan vi lige merge PR'en?");
        assert!(slack.subject.is_none());
        assert!(slack.action.is_none());
    }

    #[test]
    fn malformed_formatter_json_returns_error_without_panicking() {
        assert!(parse_formatter_response(PromptMode::Slack, "not json at all").is_err());
        assert!(parse_formatter_response(PromptMode::Slack, "{}").is_err());
        assert!(parse_formatter_response(PromptMode::Command, "{\"text\":\"hi\"}").is_err());
        assert!(
            parse_formatter_response(PromptMode::Command, "{\"action\":\"delete\",\"text\":\"hi\"}")
                .is_err()
        );
        assert_eq!(PromptMode::from_category(AppCategory::Code), PromptMode::Code);
        assert_eq!(PromptMode::from_category(AppCategory::Email), PromptMode::Email);
        assert_eq!(PromptMode::from_category(AppCategory::Slack), PromptMode::Slack);
        assert_eq!(PromptMode::from_category(AppCategory::IMessage), PromptMode::IMessage);
        assert_eq!(PromptMode::from_category(AppCategory::Document), PromptMode::Document);
        assert_eq!(PromptMode::from_category(AppCategory::Browser), PromptMode::Document);
        assert_eq!(PromptMode::from_category(AppCategory::General), PromptMode::Document);
    }
}
