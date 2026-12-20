//! Drop-to-Transcribe recordings engine supporting `.wav` natively and `.mp3/.m4a/.mp4/.mov/
//! .ogg/.flac/.webm/.aac/.aiff` via macOS built-in `/usr/bin/afconvert` (with `ffmpeg` fallback),
//! exporting `.txt`, `.srt`, `.vtt`, `.json`, and OpenAI `verbose_json`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;

use anyhow::{anyhow, Context, Result};
use codictate_asr::{
    load_wav_mono_16k, AsrEngine, TranscriptSegment, TranscriptionRequest, WhisperMode, SAMPLE_RATE,
};
use codictate_core::Dictionary;
use codictate_formatter::{FormatMode, FormatRequest, WarmFormatter};
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

/// Output export format for file & API transcriptions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    #[default]
    Text,
    Json,
    VerboseJson,
    Srt,
    Vtt,
}

impl FromStr for ExportFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "text" | "txt" => Ok(Self::Text),
            "json" => Ok(Self::Json),
            "verbose_json" | "verbose-json" => Ok(Self::VerboseJson),
            "srt" => Ok(Self::Srt),
            "vtt" | "webvtt" => Ok(Self::Vtt),
            other => Err(anyhow!(
                "unsupported output format `{other}` (expected: text, json, verbose_json, srt, vtt)"
            )),
        }
    }
}

/// Options controlling file/recording transcription.
#[derive(Debug, Clone)]
pub struct FileTranscribeOptions {
    pub language: Option<String>,
    pub initial_prompt: Option<String>,
    pub beam_size: i32,
    pub vad_model_path: Option<PathBuf>,
    /// When `true` and a warm formatter is supplied, polishes the transcript via LLM.
    pub polish: bool,
    pub format_mode: FormatMode,
    /// Whisper Mode acoustic preconditioning & decoder sensitivity (`Off`, `Auto`, `Boost`).
    pub whisper_mode: WhisperMode,
}

impl Default for FileTranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            initial_prompt: None,
            beam_size: 1,
            vad_model_path: None,
            polish: false,
            format_mode: FormatMode::Document,
            whisper_mode: WhisperMode::Auto,
        }
    }
}

/// Structured result of transcribing an audio/video file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileTranscriptionOutput {
    pub text: String,
    pub raw_text: String,
    pub segments: Vec<TranscriptSegment>,
    pub language: String,
    pub duration_secs: f64,
    pub asr_ms: u64,
    pub format_ms: u64,
    pub model_id: String,
    pub polished: bool,
}

impl FileTranscriptionOutput {
    /// Renders this transcription output into the requested export format.
    pub fn render(&self, format: ExportFormat) -> String {
        match format {
            ExportFormat::Text => self.text.clone(),
            ExportFormat::Srt => format_srt(&self.segments, &self.text),
            ExportFormat::Vtt => format_vtt(&self.segments, &self.text),
            ExportFormat::Json => json!({ "text": self.text }).to_string(),
            ExportFormat::VerboseJson => {
                let segs: Vec<serde_json::Value> = self
                    .segments
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| {
                        json!({
                            "id": idx,
                            "start": (s.start_ms as f64) / 1000.0,
                            "end": (s.end_ms as f64) / 1000.0,
                            "text": s.text,
                            "no_speech_prob": s.no_speech_prob,
                        })
                    })
                    .collect();
                json!({
                    "task": "transcribe",
                    "language": self.language,
                    "duration": self.duration_secs,
                    "text": self.text,
                    "raw_text": self.raw_text,
                    "model": self.model_id,
                    "asr_ms": self.asr_ms,
                    "format_ms": self.format_ms,
                    "polished": self.polished,
                    "segments": segs,
                })
                .to_string()
            }
        }
    }
}

/// RAII cleanup guard for temporary decoded WAV files.
struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Decodes any supported audio/video file into mono 16 kHz `Vec<f32>` PCM.
///
/// - `.wav` is decoded directly in pure Rust (`hound`).
/// - Other formats (`.mp3`, `.m4a`, `.mp4`, `.mov`, `.aac`, `.aiff`, `.caf`, `.flac`, `.ogg`, `.webm`)
///   are transcoded via macOS built-in `/usr/bin/afconvert` (falling back to `ffmpeg` if needed)
///   into an automatically deleted temp 16 kHz mono WAV.
pub fn decode_audio_file_to_16k_mono(path: &Path) -> Result<Vec<f32>> {
    if !path.exists() {
        return Err(anyhow!("audio file does not exist: {}", path.display()));
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if ext == "wav" {
        return load_wav_mono_16k(path);
    }

    let tmp_wav = std::env::temp_dir().join(format!("codictate_rec_{}.wav", Uuid::new_v4()));
    let _guard = TempFileGuard(tmp_wav.clone());

    // 1. Try macOS native `/usr/bin/afconvert` (zero external dependencies for m4a/mp3/aac/caf/aiff/mp4/mov).
    let af_ok = Command::new("/usr/bin/afconvert")
        .arg("-f")
        .arg("WAVE")
        .arg("-d")
        .arg("LEI16@16000")
        .arg("-c")
        .arg("1")
        .arg(path)
        .arg(&tmp_wav)
        .output()
        .map(|out| out.status.success() && tmp_wav.exists())
        .unwrap_or(false);

    if af_ok {
        return load_wav_mono_16k(&tmp_wav);
    }

    // 2. Fallback to `ffmpeg` (handles `.webm`, `.ogg`, `.opus`, `.mkv`, `.flac` containers).
    let ff_out = Command::new("ffmpeg")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-y")
        .arg("-i")
        .arg(path)
        .arg("-ar")
        .arg("16000")
        .arg("-ac")
        .arg("1")
        .arg("-c:a")
        .arg("pcm_s16le")
        .arg(&tmp_wav)
        .output()
        .with_context(|| {
            format!(
                "afconvert could not decode `{}` and `ffmpeg` is not available on PATH",
                path.display()
            )
        })?;

    if !ff_out.status.success() || !tmp_wav.exists() {
        let stderr = String::from_utf8_lossy(&ff_out.stderr);
        return Err(anyhow!(
            "failed to transcode `{}` to 16 kHz mono WAV: {}",
            path.display(),
            stderr.trim()
        ));
    }

    load_wav_mono_16k(&tmp_wav)
}

/// Transcribes a local audio/video file using the warm Metal ASR engine, applies word-boundary
/// dictionary corrections, and optionally polishes via the warm formatter.
pub fn transcribe_audio_file(
    engine: &dyn AsrEngine,
    formatter: Option<&WarmFormatter>,
    dictionary: &Dictionary,
    path: &Path,
    options: &FileTranscribeOptions,
) -> Result<FileTranscriptionOutput> {
    let pcm_16k = decode_audio_file_to_16k_mono(path)?;
    let duration_secs = pcm_16k.len() as f64 / SAMPLE_RATE as f64;

    let req = TranscriptionRequest {
        pcm_16k,
        language: options.language.clone(),
        known_language: None,
        initial_prompt: options.initial_prompt.clone(),
        use_timestamps: true,
        beam_size: options.beam_size.max(1),
        vad_model_path: options.vad_model_path.clone(),
        detailed_lid: false,
        whisper_mode: options.whisper_mode,
        is_ptt: false,
        already_preconditioned: false,
        likely_whisper_hint: options.whisper_mode == WhisperMode::Boost,
    };

    let asr_res = engine.transcribe(&req)?;
    let raw_text = asr_res.text.clone();
    let is_whispered = asr_res.likely_whisper || options.whisper_mode == WhisperMode::Boost;

    // Apply word-boundary dictionary to both full text and individual subtitle segments.
    let dict_text = dictionary.apply_readonly(&raw_text);
    let segments: Vec<TranscriptSegment> = asr_res
        .segments
        .into_iter()
        .map(|mut s| {
            s.text = dictionary.apply_readonly(&s.text);
            s
        })
        .collect();

    let (final_text, format_ms, polished) = if options.polish {
        if let Some(fmt) = formatter {
            let fmt_req =
                FormatRequest::new(&dict_text, options.format_mode).with_whispered(is_whispered);
            let fmt_res = fmt.format_smart(&fmt_req);
            let re_dict = dictionary.apply_readonly(&fmt_res.text);
            (re_dict, fmt_res.latency_ms, fmt_res.used_llm)
        } else {
            let det = codictate_formatter::deterministic_clean(&dict_text);
            (dictionary.apply_readonly(&det.text), 0, false)
        }
    } else {
        (dict_text, 0, false)
    };

    Ok(FileTranscriptionOutput {
        text: final_text,
        raw_text,
        segments,
        language: asr_res.detected_lang,
        duration_secs,
        asr_ms: asr_res.asr_ms,
        format_ms,
        model_id: asr_res.model_id,
        polished,
    })
}

/// Formats timed segments into standard SubRip (`.srt`) format (`HH:MM:SS,mmm --> HH:MM:SS,mmm`).
pub fn format_srt(segments: &[TranscriptSegment], fallback_text: &str) -> String {
    if segments.is_empty() {
        let trimmed = fallback_text.trim();
        if trimmed.is_empty() {
            return String::new();
        }
        return format!("1\n00:00:00,000 --> 00:00:05,000\n{trimmed}\n");
    }

    let mut out = String::new();
    let mut index = 1usize;
    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        let start = format_timestamp_srt(seg.start_ms.max(0));
        let end = format_timestamp_srt(seg.end_ms.max(seg.start_ms.max(0) + 100));
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&format!("{index}\n{start} --> {end}\n{text}\n"));
        index += 1;
    }
    out
}

/// Formats timed segments into standard WebVTT (`.vtt`) format (`WEBVTT\n\nHH:MM:SS.mmm --> HH:MM:SS.mmm`).
pub fn format_vtt(segments: &[TranscriptSegment], fallback_text: &str) -> String {
    let mut out = String::from("WEBVTT\n\n");
    if segments.is_empty() {
        let trimmed = fallback_text.trim();
        if !trimmed.is_empty() {
            out.push_str(&format!("00:00:00.000 --> 00:00:05.000\n{trimmed}\n"));
        }
        return out;
    }

    let mut wrote_any = false;
    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        let start = format_timestamp_vtt(seg.start_ms.max(0));
        let end = format_timestamp_vtt(seg.end_ms.max(seg.start_ms.max(0) + 100));
        if wrote_any {
            out.push('\n');
        }
        out.push_str(&format!("{start} --> {end}\n{text}\n"));
        wrote_any = true;
    }
    out
}

fn format_timestamp_srt(ms: i64) -> String {
    let total_ms = ms.max(0);
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms % 3_600_000) / 60_000;
    let seconds = (total_ms % 60_000) / 1_000;
    let millis = total_ms % 1_000;
    format!("{hours:02}:{minutes:02}:{seconds:02},{millis:03}")
}

fn format_timestamp_vtt(ms: i64) -> String {
    let total_ms = ms.max(0);
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms % 3_600_000) / 60_000;
    let seconds = (total_ms % 60_000) / 1_000;
    let millis = total_ms % 1_000;
    format!("{hours:02}:{minutes:02}:{seconds:02}.{millis:03}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srt_and_vtt_formatters_emit_valid_timestamps() {
        let segs = vec![
            TranscriptSegment {
                text: "Hej team, vi deployer nu.".into(),
                start_ms: 0,
                end_ms: 2_345,
                no_speech_prob: 0.01,
            },
            TranscriptSegment {
                text: "Tjek Kubernetes på staging.".into(),
                start_ms: 3_661_050, // 1h 1m 1s 50ms
                end_ms: 3_664_900,
                no_speech_prob: 0.02,
            },
        ];

        let srt = format_srt(&segs, "");
        assert_eq!(
            srt,
            "1\n00:00:00,000 --> 00:00:02,345\nHej team, vi deployer nu.\n\n2\n01:01:01,050 --> 01:01:04,900\nTjek Kubernetes på staging.\n"
        );

        let vtt = format_vtt(&segs, "");
        assert_eq!(
            vtt,
            "WEBVTT\n\n00:00:00.000 --> 00:00:02.345\nHej team, vi deployer nu.\n\n01:01:01.050 --> 01:01:04.900\nTjek Kubernetes på staging.\n"
        );
    }

    #[test]
    fn afconvert_transcodes_m4a_or_aiff_into_16k_mono_pcm() {
        // Generate a tiny synthetic 16 kHz WAV -> convert to AIFF -> decode back via decode_audio_file_to_16k_mono
        let tmp_wav = std::env::temp_dir().join(format!("codictate_src_{}.wav", Uuid::new_v4()));
        let tmp_aiff = std::env::temp_dir().join(format!("codictate_src_{}.aiff", Uuid::new_v4()));
        let pcm_in: Vec<f32> = (0..1600)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin())
            .collect();
        codictate_audio::write_wav_16k_mono(&tmp_wav, &pcm_in).expect("write wav");

        let status = Command::new("/usr/bin/afconvert")
            .args(["-f", "AIFF", "-d", "BEI16@44100", "-c", "1"])
            .arg(&tmp_wav)
            .arg(&tmp_aiff)
            .status()
            .expect("run afconvert");
        let _ = fs::remove_file(&tmp_wav);
        assert!(status.success());

        let decoded = decode_audio_file_to_16k_mono(&tmp_aiff).expect("decode aiff via afconvert");
        let _ = fs::remove_file(&tmp_aiff);
        assert!((1_550..=1_650).contains(&decoded.len()), "got {}", decoded.len());
    }
}
