//! Warm local Metal `llama-server` supervisor and ultra-fast Danglish-aware formatting client
//! for `codictate-rs`.

pub mod client;
pub mod fast_path;
pub mod guardrails;
pub mod prompts;
pub mod server;
pub mod types;

pub use client::{FormatterClient, FormatterClientConfig};
pub use fast_path::{
    CleanPassResult, deterministic_clean, has_internal_sentence_break, should_bypass_llm,
};
pub use guardrails::{
    LanguageProfile, analyze_language, assemble_email, basic_asr_fallback,
    detect_accidental_translation, strip_markdown_fences, strip_think_tags,
};
pub use prompts::{
    ASSISTANT_TEXT_PREFILL, COMPLETION_STOP_SEQUENCES, build_command_user_prompt,
    build_completion_command_prompt, build_completion_format_prompt, build_completion_prefix,
    build_format_user_prompt, build_format_user_prompt_with_text, build_response_format,
    build_system_prompt, build_system_prompt_with_whisper, compute_tight_n_predict,
    parse_formatted_response, parse_prefilled_text_completion,
};
pub use server::{
    FlagCapabilities, FlashAttnStyle, LlamaServerSupervisor, ServerConfig,
    adapt_capabilities_from_stderr, build_launch_args, compute_backoff, default_model_path,
    parse_capabilities_from_help, pick_ephemeral_port, probe_flag_capabilities,
    resolve_binary_path, resolve_model_path, terminate_child,
};
pub use types::{
    CommandRequest, FormatContext, FormatMode, FormatRequest, FormatResult, FormatterError,
    ServerStatus,
};

use std::path::PathBuf;

/// High-level facade combining [`LlamaServerSupervisor`] and [`FormatterClient`] for
/// zero-drop warm local Metal formatting in `codictate-app`.
pub struct WarmFormatter {
    supervisor: LlamaServerSupervisor,
    client: FormatterClient,
}

impl WarmFormatter {
    /// Creates a new `WarmFormatter` in the `Stopped` state.
    pub fn new(
        server_config: ServerConfig,
        client_config: FormatterClientConfig,
    ) -> Result<Self, FormatterError> {
        let client = FormatterClient::new(client_config)?;
        let supervisor = LlamaServerSupervisor::new(server_config);
        Ok(Self { supervisor, client })
    }

    /// Starts the warm Metal `llama-server` in the background (non-blocking app startup).
    pub fn start_background(&self) -> Result<(), FormatterError> {
        self.supervisor.start_background()
    }

    /// Starts the warm Metal `llama-server` and waits until `/health` reports `ok`.
    pub fn start(&self) -> Result<ServerStatus, FormatterError> {
        self.supervisor.start()
    }

    /// Returns the current [`ServerStatus`].
    pub fn status(&self) -> ServerStatus {
        self.supervisor.status()
    }

    /// Hot-swaps the active GGUF model cleanly without leaving orphan processes.
    pub fn hot_swap_model(&self, new_model_path: PathBuf) -> Result<ServerStatus, FormatterError> {
        self.supervisor.hot_swap_model(new_model_path)
    }

    /// Fires a non-blocking Key-Down KV cache pre-warm (`n_predict: 0`, `cache_prompt: true`)
    /// for the active mode & `FormatContext` while the user is speaking (~61 ms saved at key-up).
    pub fn prewarm_context(&self, mode: FormatMode, ctx: &FormatContext) {
        let status = self.supervisor.status();
        self.client.prewarm_context(&status, mode, ctx);
    }

    /// Blocking variant of [`Self::prewarm_context`] returning latency in milliseconds.
    pub fn prewarm_context_blocking(
        &self,
        mode: FormatMode,
        ctx: &FormatContext,
    ) -> Result<u64, String> {
        let status = self.supervisor.status();
        self.client.prewarm_context_blocking(&status, mode, ctx)
    }

    /// Formats a dictation transcript using the warm server, with guaranteed zero-drop fallback.
    pub fn format(&self, req: &FormatRequest) -> FormatResult {
        let status = self.supervisor.status();
        self.client.format(&status, req)
    }

    /// Runs the 10× smart pipeline: sub-1ms deterministic cleanup + smart bypass router +
    /// warm KV-cached speculative LLM formatting with zero-drop fallback.
    pub fn format_smart(&self, req: &FormatRequest) -> FormatResult {
        let status = self.supervisor.status();
        self.client.format_smart(&status, req)
    }

    /// Runs an in-place voice editing Command Mode request (`Option+Fn`), preserving
    /// `selected_text` unchanged on any fallback.
    pub fn run_command(&self, req: &CommandRequest) -> FormatResult {
        let status = self.supervisor.status();
        self.client.command(&status, req)
    }

    /// Enables or disables LLM formatting at runtime without tearing down the warm server.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.client.set_enabled(enabled);
    }

    /// Gracefully stops the supervised `llama-server` process.
    pub fn shutdown(&self) {
        self.supervisor.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::current_unix_secs;
    use serde_json::json;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};
    use tiny_http::{Header, Response, Server, StatusCode};

    fn spawn_mock_http_server_n<F>(max_requests: usize, handler: F) -> (String, thread::JoinHandle<()>)
    where
        F: Fn(&str, &str) -> (u16, String) + Send + 'static,
    {
        let server = Server::http("127.0.0.1:0").expect("bind mock tiny_http server");
        let port = server
            .server_addr()
            .to_ip()
            .expect("ip socket addr")
            .port();
        let base_url = format!("http://127.0.0.1:{port}");

        let handle = thread::spawn(move || {
            for _ in 0..max_requests {
                if let Ok(mut request) = server.recv() {
                    let path = request.url().to_string();
                    let mut body = String::new();
                    let _ = request.as_reader().read_to_string(&mut body);
                    let (status, resp_body) = handler(&path, &body);
                    let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..])
                        .expect("valid header");
                    let response = Response::from_string(resp_body)
                        .with_status_code(StatusCode(status))
                        .with_header(header);
                    let _ = request.respond(response);
                }
            }
        });

        (base_url, handle)
    }

    fn spawn_mock_http_server<F>(handler: F) -> (String, thread::JoinHandle<()>)
    where
        F: Fn(&str, &str) -> (u16, String) + Send + 'static,
    {
        spawn_mock_http_server_n(1, handler)
    }

    #[test]
    fn test_format_mode_serde_and_schema_for_all_modes() {
        let modes = [
            (FormatMode::Email, "email", "email_format"),
            (FormatMode::Slack, "slack", "slack_format"),
            (FormatMode::IMessage, "imessage", "imessage_format"),
            (FormatMode::Code, "code", "code_format"),
            (FormatMode::Document, "document", "document_format"),
            (FormatMode::Command, "command", "command_format"),
        ];

        for (mode, expected_str, expected_schema_name) in modes {
            assert_eq!(mode.as_str(), expected_str);
            let serialized = serde_json::to_string(&mode).expect("serialize mode");
            assert_eq!(serialized, format!("\"{expected_str}\""));

            let schema = build_response_format(mode);
            assert_eq!(schema["type"], "json_schema");
            assert_eq!(schema["json_schema"]["name"], expected_schema_name);
            assert_eq!(schema["json_schema"]["strict"], true);
            assert_eq!(
                schema["json_schema"]["schema"]["additionalProperties"],
                false
            );

            if mode == FormatMode::Email {
                let req = schema["json_schema"]["schema"]["required"]
                    .as_array()
                    .expect("required array");
                assert_eq!(req.len(), 3);
                assert!(req.contains(&json!("greeting")));
                assert!(req.contains(&json!("body")));
                assert!(req.contains(&json!("closing")));
            } else {
                let req = schema["json_schema"]["schema"]["required"]
                    .as_array()
                    .expect("required array");
                assert_eq!(req, &vec![json!("text")]);
            }
        }
    }

    #[test]
    fn test_strip_think_tags_variants() {
        let raw = "<think>reasoning about æøå...</think>\n{\"text\": \"Hej verden!\"}";
        assert_eq!(strip_think_tags(raw), "{\"text\": \"Hej verden!\"}");

        let multi = "<THINK>\nLine 1\nLine 2 æøå\n</THINK>Hej <think>hmm</think> Anders!";
        assert_eq!(strip_think_tags(multi), "Hej  Anders!");

        let unclosed = "<think>still thinking forever...";
        assert_eq!(strip_think_tags(unclosed), "");

        assert_eq!(strip_think_tags("{\"text\":\"ok\"}"), "{\"text\":\"ok\"}");
    }

    #[test]
    fn test_assemble_email_spacing() {
        let full = assemble_email(
            Some("  Hej Anders,  "),
            "Vi mødes kl. 10 i morgen.\n\n\n\nJeg har opdateret PR'en.",
            Some("Venlig hilsen,\nAnders  "),
        );
        assert_eq!(
            full,
            "Hej Anders,\n\nVi mødes kl. 10 i morgen.\n\nJeg har opdateret PR'en.\n\nVenlig hilsen,\nAnders"
        );

        let body_only = assemble_email(Some("   "), "Kun en kort besked.", Some(""));
        assert_eq!(body_only, "Kun en kort besked.");

        let no_closing = assemble_email(Some("Hi team,"), "Shipping v2 today.", None);
        assert_eq!(no_closing, "Hi team,\n\nShipping v2 today.");
    }

    #[test]
    fn test_anti_translation_guardrail() {
        let danglish_in = "Vi skal lige merge den her pull request før vi deployer til staging";
        let mistranslated = "We just need to merge this pull request before we deploy to staging.";
        assert!(
            detect_accidental_translation(danglish_in, mistranslated, FormatMode::Slack).is_some(),
            "Should catch accidental Danglish -> English translation"
        );

        let da_in = "Jeg sender mødeindkaldelsen til hele holdet i morgen";
        let da_mistranslated = "I will send the meeting invite to the whole team tomorrow.";
        assert!(
            detect_accidental_translation(da_in, da_mistranslated, FormatMode::Email).is_some(),
            "Should catch accidental Danish -> English translation"
        );

        let danglish_ok = "Vi skal lige merge den her pull request, før vi deployer til staging.";
        assert!(
            detect_accidental_translation(danglish_in, danglish_ok, FormatMode::Slack).is_none()
        );

        let en_to_da_in = "Let's ship the release i morgen når alle tests er grønne";
        let en_to_da_ok = "Let's ship the release i morgen, når alle tests er grønne.";
        assert!(
            detect_accidental_translation(en_to_da_in, en_to_da_ok, FormatMode::Slack).is_none()
        );

        let en_with_da_filler = "øh let's deploy the release komma and check metrics spørgsmålstegn";
        let en_clean = "Let's deploy the release, and check metrics?";
        assert!(
            detect_accidental_translation(en_with_da_filler, en_clean, FormatMode::Document)
                .is_none(),
            "Removing Danish spoken fillers/punctuation from English must not false-positive"
        );

        assert!(
            detect_accidental_translation(
                "Vi mødes i morgen kl 10 for at gennemgå planen",
                "We will meet tomorrow at 10 to review the plan.",
                FormatMode::Command
            )
            .is_none(),
            "Command Mode must allow intentional translation"
        );

        let en_in = "We should check the server metrics before the meeting tomorrow";
        let en_to_da_wrong = "Vi burde tjekke serveren før vores møde i morgen sammen";
        assert!(
            detect_accidental_translation(en_in, en_to_da_wrong, FormatMode::Slack).is_some(),
            "Should catch accidental English -> Danish translation"
        );
    }

    #[test]
    fn test_prompt_builder_includes_no_think_context_and_danish_one_shot() {
        let req = FormatRequest::new(
            "øh vi skal lige opdatere LlamaServerSupervisor i server.rs",
            FormatMode::Code,
        )
        .with_app("Cursor")
        .with_window_title("server.rs — codictate-rs")
        .with_screen_terms(["LlamaServerSupervisor", "cache_prompt", "LlamaServerSupervisor"])
        .with_text_before_cursor("fn start() { ");

        let user_prompt = build_format_user_prompt(&req);
        assert!(user_prompt.starts_with("/no_think\n\n"));
        assert!(user_prompt.contains("App: Cursor"));
        assert!(user_prompt.contains("Vindue: server.rs — codictate-rs"));
        assert!(user_prompt.contains("LlamaServerSupervisor, cache_prompt"));
        assert!(user_prompt.contains("Før markør: fn start() {"));
        assert!(user_prompt.contains("<transcript>"));

        let sys_prompt = build_system_prompt(FormatMode::Code);
        assert!(sys_prompt.contains("Visk"));
        assert!(!sys_prompt.contains("Codictate"));
        assert!(sys_prompt.contains("OVERSÆT ALDRIG"));
        assert!(sys_prompt.contains("camelCase"));
        assert!(sys_prompt.contains("spørgsmålstegn"));
        assert!(sys_prompt.contains("falske pause-punktummer"));
        assert!(sys_prompt.contains("Vi skal lige merge den nye feature branch"));
        assert!(build_system_prompt(FormatMode::Command).contains("Visk Command Mode"));

        // Verify Key-Down prewarm prefix is a strict byte-for-byte prefix of Key-Up completion prompt!
        let prefix = build_completion_prefix(req.mode, &req.context);
        let full = build_completion_format_prompt(&req, &req.raw_text);
        assert!(
            full.starts_with(&prefix),
            "Key-Up /completion prompt must share 100% identical byte prefix with Key-Down prewarm!"
        );
        assert!(full.ends_with(ASSISTANT_TEXT_PREFILL));
        assert!(
            !full.contains("Lyd: [whispered]"),
            "normal speech must NOT inject whisper prompt bytes so KV cache stays 100% hot"
        );
        assert!(!full.contains("10. Hvis talen er hvisket"));
        assert!(!user_prompt.contains("Lyd: [whispered]"));
    }

    #[test]
    fn test_whispered_flag_injects_minimal_pair_prompt_and_disables_fast_bypass() {
        let normal_req = FormatRequest::new("git status", FormatMode::Code);
        let whisper_req = FormatRequest::new("git status", FormatMode::Code).with_whispered(true);

        let normal_sys = build_system_prompt_with_whisper(FormatMode::Code, false);
        let whisper_sys = build_system_prompt_with_whisper(FormatMode::Code, true);
        assert!(!normal_sys.contains("10. Hvis talen er hvisket"));
        assert!(whisper_sys.contains(
            "\n10. Hvis talen er hvisket ([whispered]), ret kontekstuelle hviskefejl såsom ustemt/stemt forveksling (p/b, t/d, k/g, f/v, s/z), manglende dansk blødt d, dansk stød-minimalpar (fx hund/hun, mord/mor, bønder/bønner, vend/ven) og vokalforskydning (i/e/æ), men overret aldrig korrekte ord."
        ));

        let normal_user = build_format_user_prompt(&normal_req);
        let whisper_user = build_format_user_prompt(&whisper_req);
        assert!(!normal_user.contains("Lyd: [whispered]"));
        assert!(whisper_user.contains("<context>\nLyd: [whispered]\n</context>"));

        let whisper_comp = build_completion_format_prompt(&whisper_req, &whisper_req.raw_text);
        assert!(whisper_comp.contains("Lyd: [whispered]"));
        assert!(whisper_comp.contains("10. Hvis talen er hvisket ([whispered])"));
        let idx_ctx = whisper_comp.find("Lyd: [whispered]").expect("whisper context");
        let idx_tr = whisper_comp.rfind("<transcript>").expect("transcript block");
        assert!(idx_ctx < idx_tr, "whisper context tag must precede <transcript>");

        // Whispered 2-word utterance MUST route through warm LLM (never silently bypassed!)
        let (url, handle) = spawn_mock_http_server(|path, body| {
            assert_eq!(path, "/completion");
            let v: serde_json::Value = serde_json::from_str(body).expect("json");
            let p = v["prompt"].as_str().expect("prompt");
            assert!(p.contains("Lyd: [whispered]"));
            assert!(p.contains("10. Hvis talen er hvisket ([whispered])"));
            (200, json!({"content": "git status"}).to_string())
        });
        let client = FormatterClient::new(FormatterClientConfig::default()).expect("client");
        let res = client.format_smart_with_base_url(Some(&url), &whisper_req);
        handle.join().expect("server");
        assert!(res.used_llm, "whispered request must never bypass warm LLM");
        assert_eq!(res.text, "git status");
    }

    #[test]
    fn test_tight_n_predict_bounds() {
        assert_eq!(compute_tight_n_predict("hej"), 48); // min clamp 48
        assert_eq!(compute_tight_n_predict("a ".repeat(20).trim()), 64); // 20*2 + 24 = 64
        assert_eq!(compute_tight_n_predict("a ".repeat(500).trim()), 384); // max clamp 384
    }

    #[test]
    fn test_raw_completion_prefill_and_automatic_chat_fallback() {
        // 1. Direct /completion prefill path (single-field Slack mode)
        let (prefill_url, prefill_handle) = spawn_mock_http_server(|path, body| {
            assert_eq!(path, "/completion");
            let req_json: serde_json::Value = serde_json::from_str(body).expect("valid req json");
            assert_eq!(req_json["cache_prompt"], true);
            assert_eq!(req_json["stop"], json!(["\"}", "<|im_end|>"]));
            assert_eq!(req_json["n_predict"], 48); // 8w -> (8*2+24)=40 -> clamped 48
            assert!(
                req_json["prompt"]
                    .as_str()
                    .expect("prompt")
                    .ends_with(ASSISTANT_TEXT_PREFILL)
            );
            (
                200,
                json!({ "content": "Hey team, kan vi lige merge den PR?\\nVi deployer snart." })
                    .to_string(),
            )
        });

        let client = FormatterClient::new(FormatterClientConfig::default()).expect("client");
        let res = client.format_with_base_url(
            Some(&prefill_url),
            &FormatRequest::new("Hey team kan vi lige merge den PR", FormatMode::Slack),
        );
        prefill_handle.join().expect("prefill server");
        assert!(res.used_llm);
        assert_eq!(res.text, "Hey team, kan vi lige merge den PR?\nVi deployer snart.");

        // 2. Automatic fallback: /completion returns 404 -> retries /v1/chat/completions cleanly
        let (fb_url, fb_handle) = spawn_mock_http_server_n(2, |path, _body| {
            if path == "/completion" {
                (404, "{\"error\":\"not found\"}".to_string())
            } else {
                assert_eq!(path, "/v1/chat/completions");
                (
                    200,
                    json!({
                        "choices": [{
                            "message": { "content": "{\"text\":\"Fallback til chat virker!\"}" }
                        }]
                    })
                    .to_string(),
                )
            }
        });
        let res_fb = client.format_with_base_url(
            Some(&fb_url),
            &FormatRequest::new("fallback til chat virker", FormatMode::Slack),
        );
        fb_handle.join().expect("fallback server");
        assert!(res_fb.used_llm);
        assert_eq!(res_fb.text, "Fallback til chat virker!");
    }

    #[test]
    fn test_prewarm_context_sends_n_predict_zero_matching_keyup_prefix() {
        let captured_prompts = Arc::new(parking_lot::Mutex::new(Vec::<String>::new()));
        let sink = Arc::clone(&captured_prompts);

        let (base_url, handle) = spawn_mock_http_server_n(2, move |path, body| {
            assert_eq!(path, "/completion");
            let v: serde_json::Value = serde_json::from_str(body).expect("json");
            let prompt = v["prompt"].as_str().expect("prompt").to_string();
            sink.lock().push(prompt);
            assert_eq!(v["cache_prompt"], true);
            if v["n_predict"] == 0 {
                (200, json!({"content": ""}).to_string())
            } else {
                (
                    200,
                    json!({"content": "Vi pusher `server.rs` efter review."}).to_string(),
                )
            }
        });

        let client = FormatterClient::new(FormatterClientConfig::default()).expect("client");
        let ctx = FormatContext {
            app_name: Some("Cursor".into()),
            window_title: Some("server.rs — codictate-rs".into()),
            screen_terms: vec!["LlamaServerSupervisor".into(), "cache_prompt".into()],
            text_before_cursor: Some("fn start() {".into()),
            language_hint: Some("da-en".into()),
        };

        let prewarm_ms = client
            .prewarm_context_with_base_url(&base_url, FormatMode::Code, &ctx)
            .expect("prewarm succeeds");
        assert!(prewarm_ms < 2000);

        let req = FormatRequest::new("vi pusher server.rs efter review", FormatMode::Code)
            .with_context(ctx);
        let res = client.format_with_base_url(Some(&base_url), &req);
        handle.join().expect("server");
        assert!(res.used_llm);

        let prompts = captured_prompts.lock();
        assert_eq!(prompts.len(), 2);
        assert!(
            prompts[1].starts_with(&prompts[0]),
            "Key-Up prompt must start with exact Key-Down pre-warmed prefix"
        );
    }

    #[test]
    fn test_deterministic_clean_fillers_stutters_and_spoken_punct() {
        // Fillers + adjacent stutters + Danish spoken punctuation + post-sentence Danish capitalization
        let raw = "øh vi vi skal lige med med tjekke backend spørgsmålstegn øhm åben døren punktum ny linje nyt afsnit tak udråbstegn";
        let res = deterministic_clean(raw);
        assert_eq!(res.fillers_removed, 2);
        assert_eq!(res.stutters_collapsed, 2);
        assert_eq!(res.punctuation_converted, 5);
        assert_eq!(
            res.text,
            "Vi skal lige med tjekke backend? Åben døren.\n\nTak!"
        );

        // English fillers + spoken comma / new line + camelCase & snake_case preservation
        let code_raw = "um update cache_prompt komma and call prewarmContext new line uh done";
        let code_res = deterministic_clean(code_raw);
        assert_eq!(code_res.fillers_removed, 2);
        assert_eq!(code_res.punctuation_converted, 2);
        assert_eq!(
            code_res.text,
            "Update cache_prompt, and call prewarmContext\nDone"
        );

        // Leading code identifier stays lowercase
        let id_res = deterministic_clean("øh cache_prompt og prewarmContext");
        assert_eq!(id_res.text, "cache_prompt og prewarmContext");
    }

    #[test]
    fn test_smart_router_should_bypass_llm_and_format_smart() {
        // 1. Truly trivial 1–3 word single-fragment utterances with no fillers/stutters/breaks -> bypass!
        for trivial in ["git status", "Hej Anders", "ok", "cargo test", "server.rs"] {
            let cleaned = deterministic_clean(trivial);
            assert!(
                !has_internal_sentence_break(&cleaned.text),
                "`{trivial}` must not look like an internal sentence break"
            );
            assert!(
                should_bypass_llm(FormatMode::Slack, trivial, &cleaned),
                "Trivial `{trivial}` should bypass LLM in Slack mode"
            );
            assert!(
                should_bypass_llm(FormatMode::Code, trivial, &cleaned),
                "Trivial `{trivial}` should bypass LLM in Code mode"
            );
            assert!(
                should_bypass_llm(FormatMode::IMessage, trivial, &cleaned),
                "Trivial `{trivial}` should bypass LLM in iMessage mode"
            );
        }

        // 2. Any utterance with > 3 words routes to warm Qwen3-4B in ALL modes (including Code)!
        let four_words = "vi ses i morgen";
        assert!(!should_bypass_llm(
            FormatMode::Slack,
            four_words,
            &deterministic_clean(four_words)
        ));
        let code_raw = "run cargo test for codictate-formatter and check clippy warnings";
        assert!(!should_bypass_llm(
            FormatMode::Code,
            code_raw,
            &deterministic_clean(code_raw)
        ));

        // 3. Any utterance with an internal sentence break (`. `, `? `, `! `) NEVER bypasses LLM,
        //    even if <= 3 words!
        for paused in [
            "To. Have this.",
            "Wait. What?",
            "Use to. To have this. Contextual thing over it.",
        ] {
            let c = deterministic_clean(paused);
            assert!(has_internal_sentence_break(&c.text));
            assert!(
                !should_bypass_llm(FormatMode::Code, paused, &c),
                "Internal sentence break in `{paused}` must route to Qwen3-4B"
            );
            assert!(
                !should_bypass_llm(FormatMode::Slack, paused, &c),
                "Internal sentence break in `{paused}` must route to Qwen3-4B"
            );
        }

        // 4. Fillers or stutters on short utterances also route to warm LLM (never silently bypassed).
        let with_filler = deterministic_clean("øh vi ses");
        assert!(!should_bypass_llm(FormatMode::Slack, "øh vi ses", &with_filler));
        let with_stutter = deterministic_clean("vi vi ses");
        assert!(!should_bypass_llm(FormatMode::Slack, "vi vi ses", &with_stutter));

        // 5. Self-correction markers ALWAYS route to LLM (never bypass!)
        for sc in [
            "klokken 14 nej klokken 15",
            "send den undskyld vent",
            "merge now actually tomorrow",
            "wait deploy staging",
            "mandag eller tirsdag",
            "nej vent",
        ] {
            let c = deterministic_clean(sc);
            assert!(
                !should_bypass_llm(FormatMode::Slack, sc, &c),
                "Self-correction marker in `{sc}` must NOT bypass LLM"
            );
            assert!(
                !should_bypass_llm(FormatMode::Code, sc, &c),
                "Self-correction marker in `{sc}` must NOT bypass LLM even in Code mode"
            );
        }

        // 6. Email & Command modes NEVER bypass LLM!
        assert!(!should_bypass_llm(FormatMode::Email, "hej anders", &deterministic_clean("hej anders")));
        assert!(!should_bypass_llm(FormatMode::Command, "fix grammar", &deterministic_clean("fix grammar")));

        // 7. End-to-end format_smart: bypasses without touching HTTP on truly trivial 1–3 word input,
        //    and routes multi-word / paused / self-corrected input to warm LLM!
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);
        let (url, handle) = spawn_mock_http_server(move |path, body| {
            hits_clone.fetch_add(1, Ordering::SeqCst);
            assert_eq!(path, "/completion");
            // Verify pre-cleaned text was passed to LLM (filler `øh` already stripped from user turn!)
            let v: serde_json::Value = serde_json::from_str(body).expect("json");
            let p = v["prompt"].as_str().expect("prompt");
            let user_turn = p.rsplit("<|im_start|>user").next().expect("final user turn");
            assert!(!user_turn.contains("øh "));
            assert!(user_turn.contains("Mødet er klokken 14 nej undskyld klokken 15"));
            (
                200,
                json!({"content": "Mødet er klokken 15."}).to_string(),
            )
        });

        let client = FormatterClient::new(FormatterClientConfig::default()).expect("client");
        // Truly trivial 2-word clean input -> bypassed, 0 HTTP calls!
        let fast = client.format_smart_with_base_url(
            Some(&url),
            &FormatRequest::new("git status", FormatMode::Code),
        );
        assert!(!fast.used_llm);
        assert_eq!(fast.fallback_reason.as_deref(), Some("fast_path_bypass"));
        assert_eq!(fast.text, "Git status");
        assert_eq!(hits.load(Ordering::SeqCst), 0);

        // Self-correction -> routes to warm LLM!
        let llm = client.format_smart_with_base_url(
            Some(&url),
            &FormatRequest::new("øh mødet er klokken 14 nej undskyld klokken 15", FormatMode::Slack),
        );
        handle.join().expect("server");
        assert!(llm.used_llm);
        assert_eq!(llm.text, "Mødet er klokken 15.");
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_mock_http_roundtrip_email_and_think_stripping() {
        let (base_url, handle) = spawn_mock_http_server(|path, body| {
            assert_eq!(path, "/v1/chat/completions");
            let req_json: serde_json::Value = serde_json::from_str(body).expect("valid req json");
            assert_eq!(req_json["cache_prompt"], true);
            assert_eq!(req_json["max_tokens"], 512);
            assert_eq!(req_json["response_format"]["json_schema"]["name"], "email_format");
            assert!(
                req_json["messages"][1]["content"]
                    .as_str()
                    .expect("user content")
                    .starts_with("/no_think\n\n")
            );

            let llm_content = "<think>formatting email carefully</think>\n{\"greeting\":\"Hej Anders,\",\"body\":\"Vi har lige merget PR'en og deployer i morgen.\",\"closing\":\"Venlig hilsen,\\nTeamet\"}";
            let resp = json!({
                "choices": [{
                    "message": { "content": llm_content }
                }]
            });
            (200, resp.to_string())
        });

        let client = FormatterClient::new(FormatterClientConfig::default()).expect("client");
        let req = FormatRequest::new(
            "hej anders vi har lige merget pr'en og deployer i morgen venlig hilsen teamet",
            FormatMode::Email,
        );
        let result = client.format_with_base_url(Some(&base_url), &req);
        handle.join().expect("server thread");

        assert!(result.used_llm);
        assert!(result.fallback_reason.is_none());
        assert_eq!(
            result.text,
            "Hej Anders,\n\nVi har lige merget PR'en og deployer i morgen.\n\nVenlig hilsen,\nTeamet"
        );
    }

    #[test]
    fn test_mock_http_anti_translation_fallback_in_client() {
        let (base_url, handle) = spawn_mock_http_server(|path, _| {
            assert_eq!(path, "/completion");
            // Simulate LLM disobeying instructions and translating Danglish to pure English.
            let resp = json!({
                "content": "We need to merge this pull request before tomorrow."
            });
            (200, resp.to_string())
        });

        let client = FormatterClient::new(FormatterClientConfig::default()).expect("client");
        let raw = "Vi skal lige merge den her pull request før i morgen";
        let req = FormatRequest::new(raw, FormatMode::Slack);
        let result = client.format_with_base_url(Some(&base_url), &req);
        handle.join().expect("server thread");

        assert!(!result.used_llm);
        assert_eq!(result.text, raw);
        assert!(
            result
                .fallback_reason
                .as_deref()
                .unwrap_or("")
                .starts_with("anti_translation_guard:")
        );
    }

    #[test]
    fn test_mock_http_command_mode_allows_translation() {
        let (base_url, handle) = spawn_mock_http_server(|path, body| {
            assert_eq!(path, "/completion");
            let req_json: serde_json::Value = serde_json::from_str(body).expect("valid req json");
            assert_eq!(req_json["cache_prompt"], true);
            assert!(
                req_json["prompt"]
                    .as_str()
                    .expect("prompt")
                    .contains("<instruction>")
            );
            let resp = json!({ "content": "Meeting tomorrow at 10 AM." });
            (200, resp.to_string())
        });

        let client = FormatterClient::new(FormatterClientConfig::default()).expect("client");
        let cmd = CommandRequest::new(
            "Vi holder et langt møde i morgen formiddag klokken ti",
            "gør det her mere kortfattet på engelsk",
        );
        let result = client.command_with_base_url(Some(&base_url), &cmd);
        handle.join().expect("server thread");

        assert!(result.used_llm);
        assert_eq!(result.text, "Meeting tomorrow at 10 AM.");
        assert!(result.fallback_reason.is_none());
    }

    #[test]
    fn test_mock_http_timeout_and_invalid_json_fallbacks() {
        // 1. Timeout fallback
        let (slow_url, slow_handle) = spawn_mock_http_server(|_, _| {
            thread::sleep(Duration::from_millis(350));
            (200, json!({"content":"too late"}).to_string())
        });

        let client = FormatterClient::new(FormatterClientConfig::default()).expect("client");
        let req = FormatRequest::new("Hej verden fra testen", FormatMode::Slack).with_timeout_ms(80);
        let res = client.format_with_base_url(Some(&slow_url), &req);
        assert!(!res.used_llm);
        assert_eq!(res.text, "Hej verden fra testen");
        assert!(
            res.fallback_reason
                .as_deref()
                .unwrap_or("")
                .contains("timeout"),
            "expected timeout fallback reason, got {:?}",
            res.fallback_reason
        );
        let _ = slow_handle.join();

        // 2. Invalid JSON fallback on chat completions path
        let chat_only_cfg = FormatterClientConfig {
            use_raw_completion_prefill: false,
            ..Default::default()
        };
        let chat_client = FormatterClient::new(chat_only_cfg).expect("chat client");
        let (bad_url, bad_handle) = spawn_mock_http_server(|_, _| {
            (
                200,
                json!({"choices":[{"message":{"content":"not valid json at all"}}]}).to_string(),
            )
        });
        let res_bad = chat_client.format_with_base_url(
            Some(&bad_url),
            &FormatRequest::new("Hold fast i teksten", FormatMode::Document),
        );
        let _ = bad_handle.join();
        assert!(!res_bad.used_llm);
        assert_eq!(res_bad.text, "Hold fast i teksten");
        assert!(
            res_bad
                .fallback_reason
                .as_deref()
                .unwrap_or("")
                .contains("invalid_text_json")
        );

        // 3. Server warming up / disabled fallbacks never drop dictation
        let warming = client.format(
            &ServerStatus::Starting,
            &FormatRequest::new("Mens modellen varmer op", FormatMode::IMessage),
        );
        assert!(!warming.used_llm);
        assert_eq!(warming.text, "Mens modellen varmer op");
        assert_eq!(warming.fallback_reason.as_deref(), Some("server_starting"));

        let mut disabled_client =
            FormatterClient::new(FormatterClientConfig::default()).expect("client");
        disabled_client.set_enabled(false);
        let disabled = disabled_client.format(
            &ServerStatus::Ready {
                port: 12345,
                model_path: PathBuf::from("test.gguf"),
                warm_since: 0,
            },
            &FormatRequest::new("Rå diktering", FormatMode::Slack),
        );
        assert!(!disabled.used_llm);
        assert_eq!(disabled.text, "Rå diktering");
        assert_eq!(
            disabled.fallback_reason.as_deref(),
            Some("formatter_disabled")
        );

        // 4. Command mode preserves highlighted text on fallback
        let cmd_fallback = client.command(
            &ServerStatus::Stopped,
            &CommandRequest::new("Original selected text", "make it shorter"),
        );
        assert!(!cmd_fallback.used_llm);
        assert_eq!(cmd_fallback.text, "Original selected text");
        assert_eq!(
            cmd_fallback.fallback_reason.as_deref(),
            Some("server_stopped")
        );
    }

    #[test]
    fn test_flag_capability_parsing_and_stderr_adaptation() {
        let modern_help = "\
-fa,   --flash-attn [on|off|auto]       set Flash Attention use
--ui,  --webui, --no-ui, --no-webui     whether to enable Llama Chat
--cache-reuse N                         min chunk size
-rea,  --reasoning [on|off|auto]        Use reasoning/thinking in the chat
--spec-type none,ngram-simple           speculative decoding strategy
--spec-ngram-simple-size-n N            ngram lookup size
--spec-ngram-simple-size-m N            ngram draft length";
        let caps = parse_capabilities_from_help(modern_help);
        assert!(caps.supports_cache_reuse);
        assert!(caps.supports_no_webui);
        assert!(caps.supports_reasoning);
        assert!(caps.supports_spec_ngram_simple);
        assert_eq!(caps.flash_attn_style, FlashAttnStyle::ValueArg);

        let args = build_launch_args(
            &ServerConfig::default(),
            Path::new("/tmp/model.gguf"),
            54321,
            &caps,
        );
        assert!(args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
        assert!(args.windows(2).any(|w| w == ["--port", "54321"]));
        assert!(args.windows(2).any(|w| w == ["-ngl", "99"]));
        assert!(args.windows(2).any(|w| w == ["-c", "4096"]));
        assert!(args.windows(2).any(|w| w == ["--parallel", "1"]));
        assert!(args.windows(2).any(|w| w == ["--cache-reuse", "256"]));
        assert!(args.iter().any(|a| a == "--no-webui"));
        assert!(args.windows(2).any(|w| w == ["--flash-attn", "on"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning", "off"]));
        assert!(args.windows(2).any(|w| w == ["--spec-type", "ngram-simple"]));
        assert!(args.windows(2).any(|w| w == ["--spec-ngram-simple-size-n", "2"]));
        assert!(args.windows(2).any(|w| w == ["--spec-ngram-simple-size-m", "12"]));

        // Unknown flags degrade gracefully on older binaries
        let mut adapted = caps.clone();
        assert!(adapt_capabilities_from_stderr(
            &mut adapted,
            "error: invalid argument: --cache-reuse"
        ));
        assert!(!adapted.supports_cache_reuse);

        assert!(adapt_capabilities_from_stderr(
            &mut adapted,
            "error: unknown option --reasoning"
        ));
        assert!(!adapted.supports_reasoning);

        assert!(adapt_capabilities_from_stderr(
            &mut adapted,
            "error: invalid argument: --spec-type"
        ));
        assert!(!adapted.supports_spec_ngram_simple);

        assert!(adapt_capabilities_from_stderr(
            &mut adapted,
            "error: invalid argument: --flash-attn"
        ));
        assert_eq!(adapted.flash_attn_style, FlashAttnStyle::BooleanFlag);
        assert!(adapt_capabilities_from_stderr(
            &mut adapted,
            "error: unknown option --flash-attn"
        ));
        assert_eq!(adapted.flash_attn_style, FlashAttnStyle::Unsupported);
    }

    #[test]
    fn test_backoff_calculation_is_bounded() {
        let base = Duration::from_millis(500);
        let max = Duration::from_secs(15);
        assert_eq!(compute_backoff(1, base, max), Duration::from_millis(500));
        assert_eq!(compute_backoff(2, base, max), Duration::from_millis(1000));
        assert_eq!(compute_backoff(3, base, max), Duration::from_millis(2000));
        assert_eq!(compute_backoff(6, base, max), max);
        assert_eq!(compute_backoff(100, base, max), max);
    }

    #[test]
    fn test_supervisor_lifecycle_flag_retry_hot_swap_and_clean_drop() {
        use std::fs;
        use std::os::unix::fs::PermissionsExt;

        let tmp_dir = std::env::temp_dir().join(format!(
            "codictate_formatter_test_{}_{}",
            std::process::id(),
            current_unix_secs()
        ));
        fs::create_dir_all(&tmp_dir).expect("create temp test dir");

        let model_a = tmp_dir.join("model_a.gguf");
        let model_b = tmp_dir.join("model_b.gguf");
        fs::write(&model_a, b"dummy gguf a").expect("write model a");
        fs::write(&model_b, b"dummy gguf b").expect("write model b");

        // Tiny Python mock server that simulates:
        // 1. Rejecting `--cache-reuse` AND `--spec-type` to verify multi-flag adaptation retry
        // 2. Serving GET /health -> {"status":"ok"}, POST /completion, and POST /v1/chat/completions
        // 3. Clean SIGTERM exit
        let mock_script = tmp_dir.join("mock_llama_server.py");
        let script_body = r#"#!/usr/bin/env python3
import http.server, json, signal, sys

if "--help" in sys.argv:
    print("-fa, --flash-attn [on|off|auto]")
    print("--no-webui")
    print("--cache-reuse N")
    print("-rea, --reasoning [on|off|auto]")
    print("--spec-type ngram-simple")
    print("--spec-ngram-simple-size-n N")
    print("--spec-ngram-simple-size-m N")
    sys.exit(0)

if "--cache-reuse" in sys.argv:
    sys.stderr.write("error: invalid argument: --cache-reuse\n")
    sys.stderr.flush()
    sys.exit(2)

if "--spec-type" in sys.argv:
    sys.stderr.write("error: unknown option --spec-type\n")
    sys.stderr.flush()
    sys.exit(2)

port = 0
model = ""
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = int(args[i + 1])
    elif a == "-m" and i + 1 < len(args):
        model = args[i + 1]

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass
    def do_GET(self):
        if self.path == "/health":
            payload = json.dumps({"status": "ok", "model": model}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/completion":
            if body.get("n_predict") == 0:
                payload = json.dumps({"content": ""}).encode()
            else:
                payload = json.dumps({"content": f"Formatted via {model}"}).encode()
        else:
            payload = json.dumps({
                "choices": [{
                    "message": {"content": json.dumps({"text": f"Formatted via {model}"})}
                }]
            }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

httpd = http.server.HTTPServer(("127.0.0.1", port), Handler)

def handle_sigterm(signum, frame):
    sys.exit(0)

signal.signal(signal.SIGTERM, handle_sigterm)
httpd.serve_forever()
"#;
        fs::write(&mock_script, script_body).expect("write mock script");
        let mut perms = fs::metadata(&mock_script).expect("meta").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&mock_script, perms).expect("chmod +x");

        let cfg = ServerConfig {
            binary_path: Some(mock_script.clone()),
            model_path: Some(model_a.clone()),
            startup_timeout: Duration::from_secs(5),
            health_poll_interval: Duration::from_millis(50),
            health_check_interval: Duration::from_millis(200),
            max_restart_attempts: 2,
            base_backoff: Duration::from_millis(50),
            max_backoff: Duration::from_millis(200),
            ..ServerConfig::default()
        };

        let warm = WarmFormatter::new(cfg, FormatterClientConfig::default()).expect("warm");
        let status_a = warm.start().expect("start mock llama-server");
        let port_a = match &status_a {
            ServerStatus::Ready {
                port, model_path, ..
            } => {
                assert_eq!(model_path, &model_a);
                *port
            }
            other => panic!("expected Ready, got {other:?}"),
        };

        // Pre-warm KV context + round-trip format call via WarmFormatter
        let _ = warm.prewarm_context_blocking(FormatMode::Slack, &FormatContext::default());
        let res_a = warm.format(&FormatRequest::new("Hello test", FormatMode::Slack));
        assert!(res_a.used_llm);
        assert!(res_a.text.contains("model_a.gguf"));

        // Hot-swap to model_b
        let status_b = warm
            .hot_swap_model(model_b.clone())
            .expect("hot-swap model");
        let port_b = match &status_b {
            ServerStatus::Ready {
                port, model_path, ..
            } => {
                assert_eq!(model_path, &model_b);
                *port
            }
            other => panic!("expected Ready after hot-swap, got {other:?}"),
        };
        assert_ne!(port_a, port_b);

        let res_b = warm.format(&FormatRequest::new("Hello swapped", FormatMode::Slack));
        assert!(res_b.used_llm);
        assert!(res_b.text.contains("model_b.gguf"));

        drop(warm);
        let probe_client = reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(200))
            .build()
            .expect("probe client");
        assert!(
            probe_client
                .get(format!("http://127.0.0.1:{port_b}/health"))
                .send()
                .is_err(),
            "server should be terminated cleanly on Drop"
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_supervisor_auto_restarts_after_unexpected_crash() {
        use std::fs;
        use std::os::unix::fs::PermissionsExt;

        let tmp_dir = std::env::temp_dir().join(format!(
            "codictate_formatter_crash_test_{}_{}",
            std::process::id(),
            current_unix_secs()
        ));
        fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let model = tmp_dir.join("crash_model.gguf");
        fs::write(&model, b"dummy gguf").expect("write model");

        let mock_script = tmp_dir.join("mock_crash_server.py");
        let script_body = r#"#!/usr/bin/env python3
import http.server, json, os, signal, sys

if "--help" in sys.argv:
    print("-fa, --flash-attn [on|off|auto]")
    print("--no-webui")
    print("--cache-reuse N")
    sys.exit(0)

port = 0
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = int(args[i + 1])

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass
    def do_GET(self):
        if self.path == "/health":
            payload = json.dumps({"status": "ok"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        if self.path == "/crash":
            self.send_response(200)
            self.end_headers()
            os._exit(1)
        self.send_response(404)
        self.end_headers()

httpd = http.server.HTTPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda s, f: sys.exit(0))
httpd.serve_forever()
"#;
        fs::write(&mock_script, script_body).expect("write crash script");
        let mut perms = fs::metadata(&mock_script).expect("meta").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&mock_script, perms).expect("chmod +x");

        let cfg = ServerConfig {
            binary_path: Some(mock_script),
            model_path: Some(model),
            startup_timeout: Duration::from_secs(5),
            health_poll_interval: Duration::from_millis(40),
            health_check_interval: Duration::from_millis(80),
            max_restart_attempts: 3,
            base_backoff: Duration::from_millis(50),
            max_backoff: Duration::from_millis(200),
            ..ServerConfig::default()
        };

        let sup = LlamaServerSupervisor::new(cfg);
        let initial = sup.start().expect("start crash test server");
        let port_1 = match initial {
            ServerStatus::Ready { port, .. } => port,
            other => panic!("expected Ready, got {other:?}"),
        };

        let client = reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(500))
            .build()
            .expect("client");
        let _ = client.post(format!("http://127.0.0.1:{port_1}/crash")).send();

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut recovered_port = None;
        while Instant::now() < deadline {
            if let ServerStatus::Ready { port, .. } = sup.status()
                && port != port_1
            {
                recovered_port = Some(port);
                break;
            }
            thread::sleep(Duration::from_millis(40));
        }
        assert!(
            recovered_port.is_some(),
            "supervisor should auto-restart on a fresh port after unexpected crash (last status: {:?})",
            sup.status()
        );

        sup.shutdown();
        assert_eq!(sup.status(), ServerStatus::Stopped);
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_strip_markdown_fences_and_parse_formatted_response() {
        let fenced = "<think>checking</think>\n```json\n{\"text\": \"Vi pusher `main` efter review.\"}\n```";
        let parsed = parse_formatted_response(FormatMode::Code, fenced).expect("parse fenced json");
        assert_eq!(parsed, "Vi pusher `main` efter review.");

        let empty = parse_formatted_response(FormatMode::Slack, "{\"text\": \"   \"}");
        assert!(empty.is_err());

        let email = parse_formatted_response(
            FormatMode::Email,
            "{\"greeting\":\"\",\"body\":\"Tak for i dag!\",\"closing\":\"\"}",
        )
        .expect("parse body-only email");
        assert_eq!(email, "Tak for i dag!");

        // Prefilled completion parser handles JSON escapes, trailing stop fragments, and raw newlines
        assert_eq!(
            parse_prefilled_text_completion(r#"Hej \"Anders\"\nVi ses!"}"#).expect("prefill"),
            "Hej \"Anders\"\nVi ses!"
        );
        assert_eq!(
            parse_prefilled_text_completion("Linje 1\nLinje 2").expect("raw newline recovery"),
            "Linje 1\nLinje 2"
        );
    }

    #[test]
    fn test_resolve_missing_paths_return_typed_errors() {
        let missing_bin = PathBuf::from("/nonexistent/codictate/llama-server");
        assert!(matches!(
            resolve_binary_path(Some(&missing_bin)),
            Err(FormatterError::BinaryNotFound(_))
        ));

        let missing_model = PathBuf::from("/nonexistent/codictate/missing.gguf");
        assert!(matches!(
            resolve_model_path(Some(&missing_model)),
            Err(FormatterError::ModelNotFound(_))
        ));
    }

    #[test]
    fn test_probe_real_installed_llama_server_if_present() {
        let native_bin = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../native-libs/bin/llama-server");
        if native_bin.is_file() {
            let caps = probe_flag_capabilities(&native_bin);
            assert!(caps.supports_cache_reuse);
            assert!(caps.supports_no_webui);
            assert!(caps.supports_reasoning);
            assert!(caps.supports_spec_ngram_simple);
            assert_eq!(caps.flash_attn_style, FlashAttnStyle::ValueArg);
        }

        let homebrew_bin = Path::new("/opt/homebrew/bin/llama-server");
        if homebrew_bin.is_file() {
            let caps = probe_flag_capabilities(homebrew_bin);
            assert!(caps.supports_cache_reuse);
            assert!(caps.supports_no_webui);
            assert!(caps.supports_reasoning);
            assert_eq!(caps.flash_attn_style, FlashAttnStyle::ValueArg);
        }
    }

    #[test]
    fn test_pick_ephemeral_port_succeeds() {
        let p = pick_ephemeral_port().expect("ephemeral port");
        assert!(p > 0);
    }

    /// Live warm Metal 4 benchmark test (ignored by default so unit test runs stay <1s;
    /// run explicitly with `cargo test -p codictate-formatter live_warm_metal_benchmark -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn live_warm_metal_benchmark() {
        let native_bin = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../native-libs/bin/llama-server");
        let model = default_model_path().expect("default model path");
        assert!(native_bin.is_file(), "native llama-server missing at {native_bin:?}");
        assert!(model.is_file(), "Qwen3-4B model missing at {model:?}");

        let cfg = ServerConfig {
            binary_path: Some(native_bin),
            model_path: Some(model),
            startup_timeout: Duration::from_secs(20),
            ..ServerConfig::default()
        };

        let warm = WarmFormatter::new(cfg, FormatterClientConfig::default()).expect("warm");
        let t_boot = Instant::now();
        let status = warm.start().expect("start real Metal 4 llama-server");
        println!(
            "[LIVE] Warm Metal 4 llama-server ready in {}ms: {:?}",
            t_boot.elapsed().as_millis(),
            status
        );

        let ctx = FormatContext {
            app_name: Some("Slack".into()),
            window_title: Some("#engineering — Codictate".into()),
            screen_terms: vec![
                "Codictate".into(),
                "GitHub".into(),
                "Kubernetes".into(),
                "Terraform".into(),
                "Docker".into(),
            ],
            text_before_cursor: None,
            language_hint: Some("da-en".into()),
        };

        // 1. Key-Down KV Context Pre-Warm (2nd call shows steady-state warm prefill)
        let pw1 = warm
            .prewarm_context_blocking(FormatMode::Slack, &ctx)
            .expect("prewarm 1");
        let pw2 = warm
            .prewarm_context_blocking(FormatMode::Slack, &ctx)
            .expect("prewarm 2");
        println!("[LIVE] Key-Down KV Pre-Warm: cold={pw1}ms, warm={pw2}ms");

        // 2. Benchmark D1 (8w), D2 (20w Danglish), D3 (23w Self-Correction + Spoken Punct), D5 (19w Tech Danglish)
        let cases = [
            ("D1 (8w)", "Hey team, kan vi lige merge den PR"),
            (
                "D2 (20w Danglish)",
                "øh jeg skal lige pushe mit branch til github og lave en pull request før vores standup meeting klokken ti",
            ),
            (
                "D3 (23w Self-Corr)",
                "hej anders mødet er klokken 14 nej undskyld klokken 15 komma kan du lige tjekke vores kubernetes deploy på staging spørgsmålstegn",
            ),
            (
                "D4 (45w Heavy)",
                "jeg har installeret en ny app der hedder codictate komma øh men når jeg siger please deploy the latest feature branch to staging before our standup meeting så skal den bevare både dansk og engelsk uden at oversætte noget som helst ny linje vi bruger terraform og docker i vores ci pipeline punktum",
            ),
            (
                "D5 (19w Tech)",
                "kan du ikke lige tjekke den her bug i vores backend spørgsmålstegn deployment fejler på production serveren efter sidste release",
            ),
            (
                "EN->DA Danglish",
                "please deploy the latest feature branch før vores standup meeting i morgen",
            ),
            (
                "Pure English",
                "um let's ship the release tomorrow morning after all unit tests pass",
            ),
        ];

        for (label, raw) in cases {
            let cleaned = deterministic_clean(raw);
            let req = FormatRequest::new(cleaned.text.clone(), FormatMode::Slack)
                .with_context(ctx.clone());
            let res = warm.format(&req);
            println!(
                "[LIVE] {label:18} | {:4}ms | used_llm={:<5} | fallback={:?} | out={}",
                res.latency_ms, res.used_llm, res.fallback_reason, res.text
            );
            assert!(
                res.used_llm,
                "{label} unexpectedly fell back: {:?}",
                res.fallback_reason
            );
        }

        // Re-prewarm Danglish prefix (after Pure English switched anchor) and measure steady-state D1 & D2
        let _ = warm.prewarm_context_blocking(FormatMode::Slack, &ctx);
        let d1_steady = warm.format(
            &FormatRequest::new("Hey team, kan vi lige merge den PR", FormatMode::Slack)
                .with_context(ctx.clone()),
        );
        let d2_clean = deterministic_clean(
            "øh jeg skal lige pushe mit branch til github og lave en pull request før vores standup meeting klokken ti",
        );
        let d2_steady = warm.format(
            &FormatRequest::new(d2_clean.text, FormatMode::Slack).with_context(ctx.clone()),
        );
        println!(
            "[LIVE STEADY] D1 (8w) = {}ms -> {}",
            d1_steady.latency_ms, d1_steady.text
        );
        println!(
            "[LIVE STEADY] D2 (20w) = {}ms -> {}",
            d2_steady.latency_ms, d2_steady.text
        );
        assert!(d1_steady.used_llm);
        assert!(d2_steady.used_llm);

        // Clean shutdown verified!
        warm.shutdown();
        assert_eq!(warm.status(), ServerStatus::Stopped);
    }

    /// Live M5 Pro verification of false-pause-break stitching & cross-period stutter collapse.
    /// Connects to `VISK_LLAMA_PORT` (running `Visk.app`'s warm `llama-server`) if set, or starts
    /// an ephemeral `WarmFormatter`.
    #[test]
    #[ignore]
    fn live_pause_repair_verification() {
        let external_base = std::env::var("VISK_LLAMA_PORT")
            .ok()
            .and_then(|p| p.trim().parse::<u16>().ok())
            .map(|p| format!("http://127.0.0.1:{p}"));

        let managed_warm = if external_base.is_none() {
            let native_bin = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../native-libs/bin/llama-server");
            let model = default_model_path().expect("default model path");
            let cfg = ServerConfig {
                binary_path: Some(native_bin),
                model_path: Some(model),
                startup_timeout: Duration::from_secs(20),
                ..ServerConfig::default()
            };
            let warm = WarmFormatter::new(cfg, FormatterClientConfig::default()).expect("warm");
            warm.start().expect("start llama-server");
            Some(warm)
        } else {
            None
        };

        let base_url = external_base.unwrap_or_else(|| {
            managed_warm
                .as_ref()
                .expect("managed warm")
                .status()
                .base_url()
                .expect("base url")
        });

        let client = FormatterClient::new(FormatterClientConfig::default()).expect("client");
        let ctx_t3 = FormatContext {
            app_name: Some("T3 Code".into()),
            window_title: Some("codictate-rs — T3 Code".into()),
            screen_terms: vec!["T3 Code".into(), "Visk".into(), "Qwen3-4B".into()],
            text_before_cursor: None,
            language_hint: None,
        };

        let user_en = "When I speak, I sometimes pause, because I need to come up with the next word, but then it thinks it's an entirely new sentence. Where sometimes it doesn't make sense that it's a new sentence. Fix this by using that extra agent thingy. That model that we use to. To have this. Contextual thing over it. So that it can fix stuff.";
        let user_danglish = "Jeg tænker vi skal bruge den model til. Til at have det her. Kontekstuelle overblik på vores pull request. Fordi ellers giver det ikke rigtig mening i T3 Code.";
        let unseen_en = "Can you update the database migration script so that it. It doesn't drop the. Existing user sessions. Because last time everyone got logged out.";

        // Warm Danglish KV prefix first (matching Key-Down prewarm) and test Danglish
        let _ = client.prewarm_context_with_base_url(&base_url, FormatMode::Code, &ctx_t3);
        let req_da = FormatRequest::new(user_danglish, FormatMode::Code).with_context(ctx_t3.clone());
        let res_da = client.format_smart_with_base_url(Some(&base_url), &req_da);
        println!(
            "\n=== 1. User Danglish (Code, KV-warm) ===\n  used_llm={} latency_ms={}ms fallback={:?}\n  BEFORE: {user_danglish}\n  AFTER:  {}",
            res_da.used_llm, res_da.latency_ms, res_da.fallback_reason, res_da.text
        );
        assert!(res_da.used_llm, "Danglish fell back: {:?}", res_da.fallback_reason);
        assert!(!res_da.text.contains("til. Til"));
        assert!(!res_da.text.contains("her. Kontekstuelle"));

        // Warm English KV prefix and test both User Exact EN and Unseen EN
        let mut ctx_en = ctx_t3.clone();
        ctx_en.language_hint = Some("en".into());
        let _ = client.prewarm_context_with_base_url(&base_url, FormatMode::Code, &ctx_en);

        for (label, raw) in [
            ("2. User Exact EN (Code, KV-warm)", user_en),
            ("3. Unseen Pause EN (Code, KV-warm)", unseen_en),
        ] {
            let req = FormatRequest::new(raw, FormatMode::Code).with_context(ctx_en.clone());
            let res = client.format_smart_with_base_url(Some(&base_url), &req);
            println!(
                "\n=== {label} ===\n  used_llm={} latency_ms={}ms fallback={:?}\n  BEFORE: {raw}\n  AFTER:  {}",
                res.used_llm, res.latency_ms, res.fallback_reason, res.text
            );
            assert!(res.used_llm, "{label} fell back: {:?}", res.fallback_reason);
            assert!(!res.text.contains("to. To"));
            assert!(!res.text.contains("it. It"));
        }

        if let Some(warm) = managed_warm {
            warm.shutdown();
        }
    }
}
