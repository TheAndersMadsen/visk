//! SQLite-backed dictation history store (WAL mode) with search and latency/WPM analytics.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config::default_history_db_path;
use crate::context::AppCategory;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DictationRecord {
    pub id: String,
    pub created_at: DateTime<Utc>,
    pub raw_text: String,
    pub formatted_text: String,
    pub app_name: String,
    pub bundle_id: String,
    pub window_title: String,
    pub category: AppCategory,
    pub mode: String,
    pub model_id: String,
    pub language: String,
    pub word_count: u32,
    pub audio_duration_ms: u64,
    pub asr_ms: u64,
    pub format_ms: u64,
    pub total_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_path: Option<String>,
}

impl DictationRecord {
    /// Creates a new dictation record with a fresh UUID v4, current UTC timestamp,
    /// and automatically computed word count from `formatted_text` (or `raw_text` if empty).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        raw_text: impl Into<String>,
        formatted_text: impl Into<String>,
        app_name: impl Into<String>,
        bundle_id: impl Into<String>,
        window_title: impl Into<String>,
        category: AppCategory,
        mode: impl Into<String>,
        model_id: impl Into<String>,
        language: impl Into<String>,
        audio_duration_ms: u64,
        asr_ms: u64,
        format_ms: u64,
        total_ms: u64,
    ) -> Self {
        let raw_text = raw_text.into();
        let formatted_text = formatted_text.into();
        let basis = if formatted_text.trim().is_empty() {
            raw_text.as_str()
        } else {
            formatted_text.as_str()
        };
        let word_count = basis.split_whitespace().count() as u32;

        Self {
            id: Uuid::new_v4().to_string(),
            created_at: Utc::now(),
            raw_text,
            formatted_text,
            app_name: app_name.into(),
            bundle_id: bundle_id.into(),
            window_title: window_title.into(),
            category,
            mode: mode.into(),
            model_id: model_id.into(),
            language: language.into(),
            word_count,
            audio_duration_ms,
            asr_ms,
            format_ms,
            total_ms,
            audio_path: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HistoryStats {
    pub total_dictations: u64,
    pub total_words: u64,
    pub total_audio_ms: u64,
    pub avg_asr_ms: f64,
    pub avg_format_ms: f64,
    pub avg_total_ms: f64,
    pub avg_wpm: f64,
}

pub struct HistoryStore {
    conn: Connection,
}

impl HistoryStore {
    /// Opens (creating if needed) the default SQLite history database at
    /// `~/Library/Application Support/codictate-rs/history.db` in WAL mode.
    pub fn open_default() -> Result<Self> {
        Self::open(&default_history_db_path())
    }

    /// Opens (creating parent directories if needed) a SQLite history database in WAL mode.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create history dir {}", parent.display()))?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("failed to open SQLite history at {}", path.display()))?;
        Self::initialize(conn, true)
    }

    /// Opens an isolated in-memory SQLite history store (ideal for tests).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("failed to open in-memory SQLite")?;
        Self::initialize(conn, false)
    }

    fn initialize(conn: Connection, enable_wal: bool) -> Result<Self> {
        if enable_wal {
            conn.pragma_update(None, "journal_mode", "WAL")
                .context("failed to enable SQLite WAL mode")?;
            conn.pragma_update(None, "synchronous", "NORMAL")
                .context("failed to set SQLite synchronous=NORMAL")?;
        }
        conn.pragma_update(None, "busy_timeout", 5000_i64)
            .context("failed to set SQLite busy_timeout")?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS dictations (
                id                TEXT PRIMARY KEY,
                created_at        TEXT NOT NULL,
                raw_text          TEXT NOT NULL,
                formatted_text    TEXT NOT NULL,
                app_name          TEXT NOT NULL,
                bundle_id         TEXT NOT NULL,
                window_title      TEXT NOT NULL,
                category          TEXT NOT NULL,
                mode              TEXT NOT NULL,
                model_id          TEXT NOT NULL,
                language          TEXT NOT NULL,
                word_count        INTEGER NOT NULL,
                audio_duration_ms INTEGER NOT NULL,
                asr_ms            INTEGER NOT NULL,
                format_ms         INTEGER NOT NULL,
                total_ms          INTEGER NOT NULL,
                audio_path        TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_dictations_created_at
                ON dictations (created_at DESC);",
        )
        .context("failed to initialize dictations table schema")?;

        Ok(Self { conn })
    }

    /// Returns the active SQLite `journal_mode` (e.g. `"wal"` for file-backed DBs).
    pub fn journal_mode(&self) -> Result<String> {
        let mode: String = self
            .conn
            .pragma_query_value(None, "journal_mode", |row| row.get(0))
            .context("failed to query SQLite journal_mode")?;
        Ok(mode)
    }

    /// Inserts (or replaces by ID) a dictation record.
    pub fn insert(&self, record: &DictationRecord) -> Result<()> {
        self.conn
            .execute(
                "INSERT OR REPLACE INTO dictations (
                    id, created_at, raw_text, formatted_text, app_name, bundle_id,
                    window_title, category, mode, model_id, language, word_count,
                    audio_duration_ms, asr_ms, format_ms, total_ms, audio_path
                ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6,
                    ?7, ?8, ?9, ?10, ?11, ?12,
                    ?13, ?14, ?15, ?16, ?17
                )",
                params![
                    record.id,
                    record.created_at.to_rfc3339(),
                    record.raw_text,
                    record.formatted_text,
                    record.app_name,
                    record.bundle_id,
                    record.window_title,
                    record.category.as_str(),
                    record.mode,
                    record.model_id,
                    record.language,
                    i64::from(record.word_count),
                    record.audio_duration_ms as i64,
                    record.asr_ms as i64,
                    record.format_ms as i64,
                    record.total_ms as i64,
                    record.audio_path,
                ],
            )
            .context("failed to insert dictation record")?;
        Ok(())
    }

    /// Fetches a single dictation record by ID.
    pub fn get(&self, id: &str) -> Result<Option<DictationRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, created_at, raw_text, formatted_text, app_name, bundle_id,
                    window_title, category, mode, model_id, language, word_count,
                    audio_duration_ms, asr_ms, format_ms, total_ms, audio_path
             FROM dictations
             WHERE id = ?1",
        )?;
        stmt.query_row(params![id], row_to_record)
            .optional()
            .context("failed to query dictation record by id")
    }

    /// Lists the `limit` most recent dictation records (newest first).
    pub fn list_recent(&self, limit: usize) -> Result<Vec<DictationRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, created_at, raw_text, formatted_text, app_name, bundle_id,
                    window_title, category, mode, model_id, language, word_count,
                    audio_duration_ms, asr_ms, format_ms, total_ms, audio_path
             FROM dictations
             ORDER BY created_at DESC, rowid DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], row_to_record)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Searches dictation history case-insensitively across formatted text, raw text,
    /// app name, and window title.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<DictationRecord>> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return self.list_recent(limit);
        }
        let escaped = trimmed
            .replace('\\', "\\\\")
            .replace('%', "\\%")
            .replace('_', "\\_");
        let pattern = format!("%{escaped}%");

        let mut stmt = self.conn.prepare(
            "SELECT id, created_at, raw_text, formatted_text, app_name, bundle_id,
                    window_title, category, mode, model_id, language, word_count,
                    audio_duration_ms, asr_ms, format_ms, total_ms, audio_path
             FROM dictations
             WHERE formatted_text LIKE ?1 ESCAPE '\\'
                OR raw_text LIKE ?1 ESCAPE '\\'
                OR app_name LIKE ?1 ESCAPE '\\'
                OR window_title LIKE ?1 ESCAPE '\\'
             ORDER BY created_at DESC, rowid DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![pattern, limit as i64], row_to_record)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Deletes a dictation record by ID. Returns `true` if a row was removed.
    pub fn delete(&self, id: &str) -> Result<bool> {
        let affected = self
            .conn
            .execute("DELETE FROM dictations WHERE id = ?1", params![id])
            .context("failed to delete dictation record")?;
        Ok(affected > 0)
    }

    /// Prunes oldest rows if the table exceeds `max_entries`. Returns number of rows removed.
    pub fn prune_to_max(&self, max_entries: usize) -> Result<usize> {
        let affected = self
            .conn
            .execute(
                "DELETE FROM dictations
                 WHERE rowid NOT IN (
                     SELECT rowid FROM dictations
                     ORDER BY created_at DESC, rowid DESC
                     LIMIT ?1
                 )",
                params![max_entries as i64],
            )
            .context("failed to prune history table")?;
        Ok(affected)
    }

    /// Deletes all dictation history records. Returns number of rows removed.
    pub fn clear(&self) -> Result<usize> {
        let affected = self
            .conn
            .execute("DELETE FROM dictations", [])
            .context("failed to clear history table")?;
        Ok(affected)
    }

    /// Computes aggregate dictation metrics: counts, words, mean latencies, and speaking WPM.
    pub fn stats(&self) -> Result<HistoryStats> {
        let mut stmt = self.conn.prepare(
            "SELECT
                COUNT(*),
                COALESCE(SUM(word_count), 0),
                COALESCE(SUM(audio_duration_ms), 0),
                COALESCE(AVG(CAST(asr_ms AS REAL)), 0.0),
                COALESCE(AVG(CAST(format_ms AS REAL)), 0.0),
                COALESCE(AVG(CAST(total_ms AS REAL)), 0.0)
             FROM dictations",
        )?;

        let (total_dictations, total_words, total_audio_ms, avg_asr_ms, avg_format_ms, avg_total_ms): (
            i64,
            i64,
            i64,
            f64,
            f64,
            f64,
        ) = stmt.query_row([], |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
                row.get(5)?,
            ))
        })?;

        let total_dictations = total_dictations.max(0) as u64;
        let total_words = total_words.max(0) as u64;
        let total_audio_ms = total_audio_ms.max(0) as u64;

        let avg_wpm = if total_audio_ms > 0 {
            (total_words as f64) / (total_audio_ms as f64 / 60_000.0)
        } else {
            0.0
        };

        Ok(HistoryStats {
            total_dictations,
            total_words,
            total_audio_ms,
            avg_asr_ms,
            avg_format_ms,
            avg_total_ms,
            avg_wpm,
        })
    }
}

fn row_to_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<DictationRecord> {
    let created_str: String = row.get(1)?;
    let created_at = DateTime::parse_from_rfc3339(&created_str)
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now());
    let category_str: String = row.get(7)?;
    let word_count: i64 = row.get(11)?;
    let audio_duration_ms: i64 = row.get(12)?;
    let asr_ms: i64 = row.get(13)?;
    let format_ms: i64 = row.get(14)?;
    let total_ms: i64 = row.get(15)?;

    Ok(DictationRecord {
        id: row.get(0)?,
        created_at,
        raw_text: row.get(2)?,
        formatted_text: row.get(3)?,
        app_name: row.get(4)?,
        bundle_id: row.get(5)?,
        window_title: row.get(6)?,
        category: AppCategory::from_str_lossy(&category_str),
        mode: row.get(8)?,
        model_id: row.get(9)?,
        language: row.get(10)?,
        word_count: word_count.max(0) as u32,
        audio_duration_ms: audio_duration_ms.max(0) as u64,
        asr_ms: asr_ms.max(0) as u64,
        format_ms: format_ms.max(0) as u64,
        total_ms: total_ms.max(0) as u64,
        audio_path: row.get(16)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    #[test]
    fn sqlite_history_wal_crud_search_prune_and_stats() {
        let db_path = std::env::temp_dir().join(format!(
            "codictate_history_test_{}.db",
            Uuid::new_v4()
        ));
        let store = HistoryStore::open(&db_path).expect("open WAL db");
        assert_eq!(store.journal_mode().expect("journal_mode").to_lowercase(), "wal");

        // Empty stats are clean zeroes (no NaN / div-by-zero).
        let empty = store.stats().expect("empty stats");
        assert_eq!(empty.total_dictations, 0);
        assert_eq!(empty.avg_wpm, 0.0);

        let now = Utc::now();

        let mut rec1 = DictationRecord::new(
            "vi deployer til kubernetes",
            "Vi deployer til Kubernetes.", // 4 words
            "Cursor",
            "com.todesktop.230313mzl4w4u92",
            "codictate-core",
            AppCategory::Code,
            "code",
            "large-v3-q5_0",
            "auto",
            2_000, // 2s audio
            180,
            120,
            320,
        );
        rec1.created_at = now - Duration::seconds(10);

        let mut rec2 = DictationRecord::new(
            "hej team kan vi merge pull request i dag",
            "Hej team, kan vi merge pull request i dag?", // 9 words -> wait: 9 words
            "Slack",
            "com.tinyspeck.slackmacgap",
            "#engineering",
            AppCategory::Slack,
            "slack",
            "danglish-turbo-q8",
            "auto",
            4_000, // 4s audio
            120,
            80,
            220,
        );
        rec2.created_at = now;

        store.insert(&rec1).expect("insert rec1");
        store.insert(&rec2).expect("insert rec2");

        // Get by ID
        let fetched = store.get(&rec1.id).expect("get").expect("exists");
        assert_eq!(fetched.formatted_text, "Vi deployer til Kubernetes.");
        assert_eq!(fetched.category, AppCategory::Code);

        // List recent (newest first)
        let recent = store.list_recent(10).expect("list_recent");
        assert_eq!(recent.len(), 2);
        assert_eq!(recent[0].id, rec2.id);
        assert_eq!(recent[1].id, rec1.id);

        // Search
        let hits_k8s = store.search("kubernetes", 10).expect("search k8s");
        assert_eq!(hits_k8s.len(), 1);
        assert_eq!(hits_k8s[0].id, rec1.id);

        let hits_slack = store.search("Slack", 10).expect("search slack");
        assert_eq!(hits_slack.len(), 1);
        assert_eq!(hits_slack[0].id, rec2.id);

        // Stats: 2 dictations, 4 + 9 = 13 words over 6000ms (0.1 min) => 130.0 WPM!
        let st = store.stats().expect("stats");
        assert_eq!(st.total_dictations, 2);
        assert_eq!(st.total_words, 13);
        assert_eq!(st.total_audio_ms, 6_000);
        assert!((st.avg_asr_ms - 150.0).abs() < 1e-6);
        assert!((st.avg_format_ms - 100.0).abs() < 1e-6);
        assert!((st.avg_total_ms - 270.0).abs() < 1e-6);
        assert!((st.avg_wpm - 130.0).abs() < 1e-6);

        // Delete
        assert!(store.delete(&rec1.id).expect("delete rec1"));
        assert!(!store.delete(&rec1.id).expect("delete missing"));
        assert_eq!(store.list_recent(10).expect("after delete").len(), 1);

        // Cleanup temp WAL files
        drop(store);
        let _ = fs::remove_file(&db_path);
        let _ = fs::remove_file(db_path.with_extension("db-wal"));
        let _ = fs::remove_file(db_path.with_extension("db-shm"));
    }

    #[test]
    fn in_memory_history_prune_clear_and_like_escape() {
        let store = HistoryStore::open_in_memory().expect("in-memory store");
        let base = Utc::now();
        for i in 0..5 {
            let mut rec = DictationRecord::new(
                format!("raw {i} 100% foo_bar"),
                format!("formatted {i} 100% foo_bar"),
                "Cursor",
                "com.todesktop.230313mzl4w4u92",
                "main.rs",
                AppCategory::Code,
                "code",
                "large-v3-q5_0",
                "auto",
                1_000,
                100,
                50,
                160,
            );
            rec.created_at = base + Duration::seconds(i);
            store.insert(&rec).expect("insert");
        }

        // Literal `%` search should match records containing `100%`, NOT arbitrary text
        assert_eq!(store.search("100%", 10).expect("search %").len(), 5);
        assert_eq!(store.search("999%", 10).expect("search 999%").len(), 0);

        // Prune to 2 newest entries
        let removed = store.prune_to_max(2).expect("prune");
        assert_eq!(removed, 3);
        let remaining = store.list_recent(10).expect("remaining");
        assert_eq!(remaining.len(), 2);
        assert!(remaining[0].formatted_text.contains("formatted 4"));
        assert!(remaining[1].formatted_text.contains("formatted 3"));

        // Clear removes all remaining
        assert_eq!(store.clear().expect("clear"), 2);
        assert_eq!(store.list_recent(10).expect("empty").len(), 0);
    }
}
