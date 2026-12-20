//! `codictate-app`: Native Apple Silicon macOS dictation orchestrator, Drop-to-Transcribe
//! recordings engine, Dotspeak-grade loopback OpenAI + MCP server, and unified `codictate` CLI.

pub mod cli;
pub mod orchestrator;
pub mod paths;
pub mod recordings;
pub mod server;
pub mod ui_bridge;

pub use cli::{run_cli, Cli, Commands};
pub use orchestrator::{
    build_core_screen_context, build_format_context, prompt_mode_to_format_mode,
    DictationOrchestrator, DictationOutcome,
};
pub use recordings::{
    decode_audio_file_to_16k_mono, format_srt, format_vtt, transcribe_audio_file, ExportFormat,
    FileTranscribeOptions, FileTranscriptionOutput,
};
pub use server::{
    constant_time_eq, default_server_token_path, is_valid_loopback_host,
    load_or_create_server_token, write_new_file_no_overwrite, LocalApiServer,
};
pub use ui_bridge::{
    build_ui_snapshot, HudPhase, LoggingUiBridge, MockUiBridge, NativeMacosUiBridge, TrayStatus,
    UiBridge,
};
