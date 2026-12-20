//! `codictate-core`: core configuration, word-boundary-safe bilingual dictionary & snippets,
//! macOS screen context & privacy filtering, Danglish formatter prompts/GBNF schemas,
//! and SQLite WAL dictation history.

pub mod config;
pub mod context;
pub mod dictionary;
pub mod history;
pub mod prompts;

pub use config::{
    app_support_dir, default_config_path, default_dictionary_path, default_history_db_path,
    default_models_dir, model_catalog, visk_models_dir, AirpodsHfpMode, AppConfig,
    AppFormattingOverride, FormattingMode, HotkeyMode, SpeechModelBackend, SpeechModelSpec,
    WhisperMode,
};
pub use context::{
    build_whisper_initial_prompt, classify_app, display_app_name, extract_context_terms,
    format_for_cursor_insertion, is_privacy_blocked, AppCategory, ScreenContext,
};
pub use dictionary::{
    is_safe_auto_learn_candidate, is_stopword, levenshtein_distance, normalized_similarity,
    ApplyResult, Dictionary, DictionaryEntry, DictionaryEntryKind, DictionaryEntrySource,
    SnippetEntry,
};
pub use history::{DictationRecord, HistoryStats, HistoryStore};
pub use prompts::{
    build_formatter_prompt, gbnf_grammar_for_mode, json_schema_for_mode,
    parse_formatter_response, CommandAction, FormattedOutput, FormatterOptions, FormatterPrompt,
    PromptMode,
};
