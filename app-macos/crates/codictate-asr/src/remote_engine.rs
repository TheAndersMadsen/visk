//! Optional remote Tailscale `Hviske-v6` Audio-LLM (OpenAI Whisper-compatible) HTTP client.

use std::io::Cursor;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use codictate_audio::{WhisperMode, WhisperPreconditioner};
use reqwest::blocking::{multipart, Client};
use serde::{Deserialize, Serialize};

use crate::{AsrEngine, TranscriptSegment, TranscriptionRequest, TranscriptionResult};

/// Configuration for the remote OpenAI-compatible ASR endpoint (e.g. DGX Spark `Hviske-v6` over Tailscale).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteAsrConfig {
    /// Base URL (e.g. `https://spark.tailnet.ts.net:8000`) or full path ending in `/v1/audio/transcriptions`.
    pub endpoint: String,
    /// Optional Bearer API key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Remote model identifier (default `"hviske-v6"`).
    #[serde(default = "default_remote_model")]
    pub model: String,
    /// Request timeout in seconds (default `30`).
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

fn default_remote_model() -> String {
    "hviske-v6".to_string()
}

fn default_timeout_secs() -> u64 {
    30
}

impl RemoteAsrConfig {
    pub fn new(endpoint: impl Into<String>, api_key: Option<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            api_key,
            model: default_remote_model(),
            timeout_secs: default_timeout_secs(),
        }
    }

    /// Normalizes a base URL or full URL into the exact `/v1/audio/transcriptions` endpoint URL.
    pub fn transcriptions_url(&self) -> Result<String> {
        let trimmed = self.endpoint.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return Err(anyhow!("remote ASR endpoint URL is empty"));
        }
        if trimmed.ends_with("/v1/audio/transcriptions") || trimmed.ends_with("/audio/transcriptions")
        {
            Ok(trimmed.to_string())
        } else if trimmed.ends_with("/v1") {
            Ok(format!("{trimmed}/audio/transcriptions"))
        } else {
            Ok(format!("{trimmed}/v1/audio/transcriptions"))
        }
    }
}

/// Thread-safe blocking HTTP multipart client for remote Tailscale `Hviske-v6` / Whisper servers.
pub struct RemoteAsrEngine {
    config: RemoteAsrConfig,
    client: Client,
    url: String,
}

impl RemoteAsrEngine {
    pub fn new(config: RemoteAsrConfig) -> Result<Self> {
        let url = config.transcriptions_url()?;
        let timeout = Duration::from_secs(config.timeout_secs.max(1));
        let client = Client::builder()
            .timeout(timeout)
            .connect_timeout(Duration::from_secs(5))
            .build()
            .context("failed to build reqwest blocking HTTP client for remote ASR")?;
        Ok(Self {
            config,
            client,
            url,
        })
    }

    pub fn endpoint_url(&self) -> &str {
        &self.url
    }

    fn execute_request(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
        likely_whisper: bool,
        whisper_gain_db: f32,
    ) -> Result<TranscriptionResult> {
        if pcm_16k.is_empty() {
            return Ok(TranscriptionResult {
                text: String::new(),
                segments: Vec::new(),
                detected_lang: language.unwrap_or("auto").to_string(),
                lang_probs: None,
                asr_ms: 0,
                lid_ms: 0,
                model_id: self.config.model.clone(),
                likely_whisper,
                whisper_gain_db,
            });
        }

        let t0 = Instant::now();
        let wav_bytes = encode_pcm16_wav(pcm_16k, 16_000)?;

        let file_part = multipart::Part::bytes(wav_bytes)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .context("failed to attach audio/wav multipart field")?;

        let mut form = multipart::Form::new()
            .part("file", file_part)
            .text("model", self.config.model.clone())
            .text("response_format", "verbose_json");

        if let Some(lang) = language.map(str::trim).filter(|l| !l.is_empty() && *l != "auto") {
            form = form.text("language", lang.to_string());
        }
        if let Some(prompt) = initial_prompt.map(str::trim).filter(|p| !p.is_empty()) {
            form = form.text("prompt", prompt.to_string());
        }

        let mut req_builder = self.client.post(&self.url).multipart(form);
        if let Some(key) = self
            .config
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
        {
            req_builder = req_builder.bearer_auth(key);
        }

        let response = req_builder
            .send()
            .with_context(|| format!("remote ASR HTTP POST failed for {}", self.url))?;

        let status = response.status();
        let body = response
            .text()
            .context("failed to read remote ASR HTTP response body")?;
        if !status.is_success() {
            return Err(anyhow!(
                "remote ASR server returned HTTP {}: {}",
                status.as_u16(),
                body.chars().take(300).collect::<String>()
            ));
        }

        let asr_ms = t0.elapsed().as_millis() as u64;
        let mut res = parse_remote_response(&body, &self.config.model, language, asr_ms)?;
        res.likely_whisper = likely_whisper;
        res.whisper_gain_db = whisper_gain_db;
        Ok(res)
    }
}

impl AsrEngine for RemoteAsrEngine {
    fn transcribe(&self, req: &TranscriptionRequest) -> Result<TranscriptionResult> {
        let lang = req
            .language
            .as_deref()
            .filter(|l| !l.trim().is_empty() && *l != "auto")
            .or(req.known_language.as_deref());
        let (owned_pcm, stats) = if !req.already_preconditioned && req.whisper_mode != WhisperMode::Off {
            let (buf, st) =
                WhisperPreconditioner::precondition_utterance(req.whisper_mode, 16_000, &req.pcm_16k);
            (Some(buf), st)
        } else {
            (None, codictate_audio::PreconditionStats::default())
        };
        let pcm = owned_pcm.as_deref().unwrap_or(&req.pcm_16k);
        let likely_whisper =
            req.likely_whisper_hint || stats.likely_whisper || req.whisper_mode == WhisperMode::Boost;
        self.execute_request(
            pcm,
            lang,
            req.initial_prompt.as_deref(),
            likely_whisper,
            stats.applied_gain_db,
        )
    }

    fn transcribe_streaming_preview(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<TranscriptionResult> {
        // For remote streaming preview, cap to trailing 15s to keep upload & inference snappy.
        const MAX_REMOTE_PREVIEW_SAMPLES: usize = 15 * 16_000;
        let slice = if pcm_16k.len() > MAX_REMOTE_PREVIEW_SAMPLES {
            &pcm_16k[pcm_16k.len() - MAX_REMOTE_PREVIEW_SAMPLES..]
        } else {
            pcm_16k
        };
        self.execute_request(slice, language, initial_prompt, false, 0.0)
    }

    fn model_id(&self) -> &str {
        &self.config.model
    }
}

#[derive(Debug, Deserialize)]
struct RemoteSegmentJson {
    #[serde(default)]
    text: String,
    #[serde(default)]
    start: f64,
    #[serde(default)]
    end: f64,
    #[serde(default)]
    no_speech_prob: f32,
}

#[derive(Debug, Deserialize)]
struct RemoteResponseJson {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    segments: Vec<RemoteSegmentJson>,
}

fn parse_remote_response(
    body: &str,
    model_id: &str,
    requested_lang: Option<&str>,
    asr_ms: u64,
) -> Result<TranscriptionResult> {
    let trimmed = body.trim();
    if let Ok(parsed) = serde_json::from_str::<RemoteResponseJson>(trimmed) {
        let segments: Vec<TranscriptSegment> = parsed
            .segments
            .into_iter()
            .map(|s| TranscriptSegment {
                text: s.text.trim().to_string(),
                start_ms: (s.start * 1000.0).round() as i64,
                end_ms: (s.end * 1000.0).round() as i64,
                no_speech_prob: s.no_speech_prob,
            })
            .filter(|s| !s.text.is_empty())
            .collect();

        let detected_lang = parsed
            .language
            .filter(|l| !l.trim().is_empty())
            .or_else(|| requested_lang.map(str::to_string))
            .unwrap_or_else(|| "auto".to_string());

        return Ok(TranscriptionResult {
            text: parsed.text.trim().to_string(),
            segments,
            detected_lang,
            lang_probs: None,
            asr_ms,
            lid_ms: 0,
            model_id: model_id.to_string(),
            likely_whisper: false,
            whisper_gain_db: 0.0,
        });
    }

    // Fallback: plain-text response
    Ok(TranscriptionResult {
        text: trimmed.to_string(),
        segments: Vec::new(),
        detected_lang: requested_lang.unwrap_or("auto").to_string(),
        lang_probs: None,
        asr_ms,
        lid_ms: 0,
        model_id: model_id.to_string(),
        likely_whisper: false,
        whisper_gain_db: 0.0,
    })
}

/// Encodes mono `f32` PCM (`[-1.0, 1.0]`) into an in-memory 16-bit PCM WAV byte buffer.
pub fn encode_pcm16_wav(pcm: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(pcm.len() * 2 + 64));
    {
        let mut writer =
            hound::WavWriter::new(&mut cursor, spec).context("failed to initialize WAV writer")?;
        for &sample in pcm {
            let clamped = sample.clamp(-1.0, 1.0);
            let quantized = (clamped * i16::MAX as f32).round() as i16;
            writer
                .write_sample(quantized)
                .context("failed to write PCM16 sample")?;
        }
        writer.finalize().context("failed to finalize WAV buffer")?;
    }
    Ok(cursor.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn normalizes_remote_endpoint_urls() {
        assert_eq!(
            RemoteAsrConfig::new("https://spark.ts.net:8000", None)
                .transcriptions_url()
                .expect("url"),
            "https://spark.ts.net:8000/v1/audio/transcriptions"
        );
        assert_eq!(
            RemoteAsrConfig::new("https://spark.ts.net/v1/", None)
                .transcriptions_url()
                .expect("url"),
            "https://spark.ts.net/v1/audio/transcriptions"
        );
        assert_eq!(
            RemoteAsrConfig::new("https://spark.ts.net/v1/audio/transcriptions", None)
                .transcriptions_url()
                .expect("url"),
            "https://spark.ts.net/v1/audio/transcriptions"
        );
        assert!(RemoteAsrConfig::new("   ", None).transcriptions_url().is_err());
    }

    #[test]
    fn wav_pcm16_encoding_roundtrip_and_clamping() {
        let samples = vec![-1.5_f32, -0.5, 0.0, 0.5, 1.5];
        let wav = encode_pcm16_wav(&samples, 16_000).expect("encode wav");
        let mut reader = hound::WavReader::new(Cursor::new(wav)).expect("read wav");
        assert_eq!(reader.spec().sample_rate, 16_000);
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().bits_per_sample, 16);
        let decoded: Vec<i16> = reader
            .samples::<i16>()
            .map(|r| r.expect("sample"))
            .collect();
        assert_eq!(decoded.len(), 5);
        assert_eq!(decoded[0], -i16::MAX);
        assert_eq!(decoded[2], 0);
        assert_eq!(decoded[4], i16::MAX);
    }

    #[test]
    fn remote_engine_multipart_post_and_auth_against_mock_server() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = vec![0u8; 16_384];
            let n = stream.read(&mut buf).expect("read request");
            let req_str = String::from_utf8_lossy(&buf[..n]).into_owned();

            assert!(req_str.contains("POST /v1/audio/transcriptions HTTP/1.1"));
            assert!(
                req_str.to_lowercase().contains("authorization: bearer test-secret-key"),
                "missing bearer auth in request: {req_str}"
            );
            assert!(req_str.contains("hviske-v6"));
            assert!(req_str.contains("audio.wav"));

            let json = r#"{"text":"Hej team, vi deployer nu.","language":"da","segments":[{"text":"Hej team, vi deployer nu.","start":0.0,"end":1.42,"no_speech_prob":0.02}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                json.len(),
                json
            );
            stream.write_all(resp.as_bytes()).expect("write response");
        });

        let cfg = RemoteAsrConfig::new(
            format!("http://{addr}"),
            Some("test-secret-key".to_string()),
        );
        let engine = RemoteAsrEngine::new(cfg).expect("create remote engine");

        let req = TranscriptionRequest {
            pcm_16k: vec![0.01_f32; 1600],
            language: Some("da".to_string()),
            initial_prompt: Some("Danglish: Codictate".to_string()),
            ..TranscriptionRequest::default()
        };

        let result = engine.transcribe(&req).expect("remote transcribe");
        server.join().expect("server thread");

        assert_eq!(result.text, "Hej team, vi deployer nu.");
        assert_eq!(result.detected_lang, "da");
        assert_eq!(result.model_id, "hviske-v6");
        assert_eq!(result.segments.len(), 1);
        assert_eq!(result.segments[0].end_ms, 1420);
    }
}
