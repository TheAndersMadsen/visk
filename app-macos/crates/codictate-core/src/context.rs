//! Local macOS screen context classification, privacy filtering, identifier extraction,
//! Wispr-Flow-style cursor smart spacing, and compact Whisper initial-prompt builder.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::dictionary::{is_stopword, Dictionary};

/// Maximum length (in chars) of the Whisper `initial_prompt` string.
pub const MAX_WHISPER_PROMPT_CHARS: usize = 180;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AppCategory {
    Code,
    Email,
    Slack,
    IMessage,
    Document,
    Browser,
    #[default]
    General,
}

impl AppCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Email => "email",
            Self::Slack => "slack",
            Self::IMessage => "imessage",
            Self::Document => "document",
            Self::Browser => "browser",
            Self::General => "general",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "code" => Self::Code,
            "email" | "mail" => Self::Email,
            "slack" | "chat" => Self::Slack,
            "imessage" | "messages" => Self::IMessage,
            "document" | "doc" | "notes" => Self::Document,
            "browser" | "web" => Self::Browser,
            _ => Self::General,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenContext {
    #[serde(default)]
    pub app_name: String,
    #[serde(default)]
    pub bundle_id: String,
    #[serde(default)]
    pub window_title: String,
    #[serde(default)]
    pub category: AppCategory,
    #[serde(default)]
    pub text_before_cursor: String,
    #[serde(default)]
    pub text_after_cursor: String,
    #[serde(default)]
    pub selected_text: String,
    #[serde(default)]
    pub screen_terms: Vec<String>,
    #[serde(default)]
    pub blocked_for_privacy: bool,
}

impl ScreenContext {
    /// Applies privacy redaction if `is_privacy_blocked` triggers for this context or AX role.
    pub fn enforce_privacy(mut self, ax_role: Option<&str>) -> Self {
        if self.blocked_for_privacy
            || is_privacy_blocked(
                Some(self.bundle_id.as_str()),
                Some(self.window_title.as_str()),
                ax_role,
            )
        {
            self.blocked_for_privacy = true;
            self.text_before_cursor.clear();
            self.text_after_cursor.clear();
            self.selected_text.clear();
            self.screen_terms.clear();
        }
        self
    }
}

/// Classifies an active macOS application into an [`AppCategory`] using bundle ID,
/// localized app name, and window title (including browser web-app detection).
pub fn classify_app(
    bundle_id: Option<&str>,
    app_name: Option<&str>,
    window_title: Option<&str>,
) -> AppCategory {
    let bid = bundle_id.unwrap_or("").trim().to_lowercase();
    let name = app_name.unwrap_or("").trim().to_lowercase();
    let title = window_title.unwrap_or("").trim().to_lowercase();

    // 1. Direct bundle ID matches (highest precision on macOS).
    if !bid.is_empty() {
        if is_code_bundle(&bid) {
            return AppCategory::Code;
        }
        if is_email_bundle(&bid) {
            return AppCategory::Email;
        }
        if is_slack_bundle(&bid) {
            return AppCategory::Slack;
        }
        if is_imessage_bundle(&bid) {
            return AppCategory::IMessage;
        }
        if is_document_bundle(&bid) {
            return AppCategory::Document;
        }
        if is_browser_bundle(&bid) {
            return classify_browser_webapp(&title).unwrap_or(AppCategory::Browser);
        }
    }

    // 2. App name fallback (handles forks, nightly builds, Danish macOS names).
    if !name.is_empty() {
        if is_code_app_name(&name) {
            return AppCategory::Code;
        }
        if is_email_app_name(&name) {
            return AppCategory::Email;
        }
        if is_slack_app_name(&name) {
            return AppCategory::Slack;
        }
        if is_imessage_app_name(&name) {
            return AppCategory::IMessage;
        }
        if is_document_app_name(&name) {
            return AppCategory::Document;
        }
        if is_browser_app_name(&name) {
            return classify_browser_webapp(&title).unwrap_or(AppCategory::Browser);
        }
    }

    // 3. Window title fallback for web wrappers / Electron apps.
    if let Some(web_cat) = classify_browser_webapp(&title) {
        return web_cat;
    }

    AppCategory::General
}

/// Normalizes verbose app/channel names (e.g. `"T3 Code (Nightly)"`, `"Visual Studio Code"`)
/// into crisp display labels for Visk's floating HUD badge and Home dictation cards.
pub fn display_app_name(bundle_id: Option<&str>, app_name: Option<&str>) -> String {
    let bid = bundle_id.unwrap_or("").trim().to_ascii_lowercase();
    let raw_name = app_name.unwrap_or("").trim();
    let lower_name = raw_name.to_ascii_lowercase();

    if bid == "com.t3tools.t3code"
        || bid == "com.t3.code"
        || bid.starts_with("com.t3tools.")
        || bid.starts_with("dev.t3tools.")
        || bid.starts_with("app.t3code.")
        || lower_name == "t3 code"
        || lower_name == "t3code"
        || lower_name == "t3-code"
        || lower_name.starts_with("t3 code")
        || lower_name.contains("t3code")
    {
        return "T3 Code".to_string();
    }

    if matches!(
        bid.as_str(),
        "com.microsoft.vscode" | "com.microsoft.vscodeinsiders"
    ) || matches!(
        lower_name.as_str(),
        "visual studio code" | "code - insiders" | "visual studio code - insiders"
    ) {
        return "VS Code".to_string();
    }

    if !raw_name.is_empty() {
        const CHANNEL_SUFFIXES: &[&str] = &[
            " (nightly)",
            " (beta)",
            " (canary)",
            " (alpha)",
            " (dev)",
            " (preview)",
            " (insiders)",
        ];
        for suffix in CHANNEL_SUFFIXES {
            if lower_name.ends_with(suffix) && raw_name.len() > suffix.len() {
                let trimmed = raw_name[..raw_name.len() - suffix.len()].trim();
                if !trimmed.is_empty() {
                    return trimmed.to_string();
                }
            }
        }
        return raw_name.to_string();
    }

    if !bid.is_empty() {
        return bid
            .rsplit('.')
            .next()
            .unwrap_or(&bid)
            .to_string();
    }

    String::new()
}

fn is_code_bundle(bid: &str) -> bool {
    matches!(
        bid,
        "com.t3tools.t3code" // T3 Code
            | "com.t3.code"
            | "com.todesktop.230313mzl4w4u92" // Cursor
            | "com.microsoft.vscode"
            | "com.microsoft.vscodeinsiders"
            | "com.vscodium"
            | "dev.zed.zed"
            | "dev.zed.zed-preview"
            | "com.apple.dt.xcode"
            | "com.mitchellh.ghostty"
            | "com.googlecode.iterm2"
            | "com.apple.terminal"
            | "dev.warp.warp-stable"
            | "net.kovidgoyal.kitty"
            | "org.alacritty"
            | "io.alacritty"
            | "com.github.wez.wezterm"
            | "com.panic.nova"
            | "com.exafunction.windsurf"
            | "com.openai.codex"
    ) || bid.starts_with("com.t3tools.")
        || bid.starts_with("dev.t3tools.")
        || bid.starts_with("app.t3code.")
        || bid.starts_with("com.jetbrains.")
        || bid.starts_with("com.sublimetext.")
        || bid.starts_with("com.antigravity.")
}

fn is_email_bundle(bid: &str) -> bool {
    matches!(
        bid,
        "com.apple.mail"
            | "com.readdle.smartemail-mac"
            | "com.readdle.sparkdesktop"
            | "com.mimestream.mimestream"
            | "com.microsoft.outlook"
            | "org.mozilla.thunderbird"
            | "com.superhuman.electron"
            | "com.postbox-inc.postbox"
            | "com.freron.mailmate"
            | "com.hey.app.desktop"
            | "ch.protonmail.desktop"
            | "io.canarymail.mac"
    )
}

fn is_slack_bundle(bid: &str) -> bool {
    matches!(
        bid,
        "com.tinyspeck.slackmacgap"
            | "com.hnc.discord"
            | "com.hnc.discordptb"
            | "com.hnc.discordcanary"
            | "com.microsoft.teams"
            | "com.microsoft.teams2"
            | "com.mattermost.desktop"
            | "chat.rocket"
            | "im.riot.app"
            | "org.zulip.zulip-electron"
    )
}

fn is_imessage_bundle(bid: &str) -> bool {
    matches!(
        bid,
        "com.apple.mobilesms"
            | "net.whatsapp.whatsapp"
            | "desktop.whatsapp"
            | "im.beeper.beeper"
            | "com.automattic.beeper.desktop"
            | "ru.keepcoder.telegram"
            | "org.whispersystems.signal-desktop"
            | "com.facebook.archon"
    )
}

fn is_document_bundle(bid: &str) -> bool {
    matches!(
        bid,
        "notion.id"
            | "md.obsidian"
            | "com.linear"
            | "com.apple.iwork.pages"
            | "com.apple.notes"
            | "com.microsoft.word"
            | "net.shinyfrog.bear"
            | "com.craft.craftdocs"
            | "com.ulyssesapp.mac"
            | "com.typora.typora"
            | "com.logseq.logseq"
            | "com.coda.coda"
            | "com.apple.textedit"
    )
}

fn is_browser_bundle(bid: &str) -> bool {
    matches!(
        bid,
        "com.apple.safari"
            | "com.apple.safaritechnologypreview"
            | "com.google.chrome"
            | "com.google.chrome.canary"
            | "com.google.chrome.beta"
            | "company.thebrowser.browser"
            | "company.thebrowser.dia"
            | "org.mozilla.firefox"
            | "org.mozilla.firefoxdeveloperedition"
            | "com.brave.browser"
            | "com.microsoft.edgemac"
            | "com.operasoftware.opera"
            | "com.vivaldi.vivaldi"
            | "com.kagi.kagimacos"
            | "app.zen-browser.zen"
    )
}

fn is_code_app_name(name: &str) -> bool {
    matches!(
        name,
        "t3 code"
            | "t3code"
            | "t3-code"
            | "cursor"
            | "visual studio code"
            | "code"
            | "code - insiders"
            | "vscodium"
            | "zed"
            | "zed preview"
            | "xcode"
            | "ghostty"
            | "iterm"
            | "iterm2"
            | "terminal"
            | "warp"
            | "kitty"
            | "alacritty"
            | "wezterm"
            | "windsurf"
            | "antigravity"
            | "codex"
            | "sublime text"
            | "nova"
            | "neovide"
    ) || name.starts_with("t3 code")
        || name.contains("t3code")
        || name.contains("intellij")
        || name.contains("pycharm")
        || name.contains("rustrover")
        || name.contains("clion")
        || name.contains("webstorm")
        || name.contains("goland")
}

fn is_email_app_name(name: &str) -> bool {
    matches!(
        name,
        "mail"
            | "spark"
            | "spark desktop"
            | "mimestream"
            | "microsoft outlook"
            | "outlook"
            | "thunderbird"
            | "superhuman"
            | "mailmate"
            | "hey"
            | "proton mail"
            | "canary mail"
    )
}

fn is_slack_app_name(name: &str) -> bool {
    matches!(
        name,
        "slack" | "discord" | "microsoft teams" | "teams" | "mattermost" | "element" | "zulip"
    )
}

fn is_imessage_app_name(name: &str) -> bool {
    matches!(
        name,
        "messages"
            | "beskeder"
            | "imessage"
            | "whatsapp"
            | "beeper"
            | "telegram"
            | "signal"
            | "messenger"
    )
}

fn is_document_app_name(name: &str) -> bool {
    matches!(
        name,
        "notion"
            | "obsidian"
            | "linear"
            | "pages"
            | "notes"
            | "noter"
            | "microsoft word"
            | "word"
            | "bear"
            | "craft"
            | "ulysses"
            | "typora"
            | "logseq"
            | "google docs"
            | "textedit"
    )
}

fn is_browser_app_name(name: &str) -> bool {
    matches!(
        name,
        "safari"
            | "google chrome"
            | "chrome"
            | "arc"
            | "dia"
            | "firefox"
            | "brave browser"
            | "brave"
            | "microsoft edge"
            | "edge"
            | "opera"
            | "vivaldi"
            | "orion"
            | "zen"
            | "zen browser"
    )
}

fn classify_browser_webapp(title_lower: &str) -> Option<AppCategory> {
    if title_lower.is_empty() {
        return None;
    }
    if title_lower.contains("gmail")
        || title_lower.contains("fastmail")
        || title_lower.contains("proton mail")
        || title_lower.contains("outlook")
        || title_lower.contains("superhuman")
        || title_lower.contains("roundcube")
        || title_lower.contains("compose mail")
    {
        return Some(AppCategory::Email);
    }
    if title_lower.contains("slack")
        || title_lower.contains("discord")
        || title_lower.contains("microsoft teams")
        || title_lower.contains("zulip")
    {
        return Some(AppCategory::Slack);
    }
    if title_lower.contains("whatsapp")
        || title_lower.contains("telegram web")
        || title_lower.contains("google messages")
        || title_lower.contains("messenger")
    {
        return Some(AppCategory::IMessage);
    }
    if title_lower.contains("google docs")
        || title_lower.contains("notion")
        || title_lower.contains("linear")
        || title_lower.contains("confluence")
        || title_lower.contains("dropbox paper")
        || title_lower.contains("overleaf")
    {
        return Some(AppCategory::Document);
    }
    if title_lower.contains("github")
        || title_lower.contains("gitlab")
        || title_lower.contains("stackoverflow")
        || title_lower.contains("stack overflow")
        || title_lower.contains("replit")
    {
        return Some(AppCategory::Code);
    }
    None
}

/// Returns `true` when local screen context capture MUST be blocked for user privacy
/// (password fields, password managers, Keychain, banking/MitID domains, browser URL bars).
pub fn is_privacy_blocked(
    bundle_id: Option<&str>,
    window_title: Option<&str>,
    ax_role: Option<&str>,
) -> bool {
    let bid = bundle_id.unwrap_or("").trim().to_lowercase();
    let title = window_title.unwrap_or("").trim().to_lowercase();
    let role = ax_role.unwrap_or("").trim().to_lowercase();

    // 1. Sensitive Accessibility roles (secure fields & URL/address bars).
    if !role.is_empty()
        && (role.contains("axsecuretextfield")
            || role.contains("securetext")
            || role.contains("password")
            || role.contains("axurlfield")
            || role.contains("omnibox")
            || role.contains("address bar")
            || role.contains("location bar")
            || role == "url"
            || role.ends_with(":url"))
        {
            return true;
        }

    // 2. Password managers, Keychain, macOS auth agents.
    if !bid.is_empty() {
        let blocked_bundles = [
            "com.1password",
            "com.agilebits.onepassword",
            "com.bitwarden",
            "com.apple.keychainaccess",
            "com.apple.passwords",
            "com.apple.securityagent",
            "com.apple.localauthenticationuiagent",
            "org.keepassxc",
            "com.dashlane",
            "com.lastpass",
            "me.proton.pass",
            "com.nordpass",
            "com.authy",
            "com.enpass",
            "com.roboform",
        ];
        if blocked_bundles.iter().any(|prefix| bid.starts_with(prefix)) {
            return true;
        }
    }

    // 3. Sensitive window titles (password managers, Danish/international banking, private tabs).
    if !title.is_empty() {
        let blocked_keywords = [
            "1password",
            "bitwarden",
            "keychain",
            "nøglering",
            "keepass",
            "dashlane",
            "lastpass",
            "proton pass",
            "nordpass",
            "mitid",
            "nemid",
            "danske bank",
            "nordea",
            "jyske bank",
            "sydbank",
            "nykredit",
            "lunar bank",
            "sparekassen",
            "arbejdernes landsbank",
            "saxo bank",
            "netbank",
            "e-boks",
            "borger.dk",
            "skat.dk",
            "sundhed.dk",
            "chase.com",
            "bank of america",
            "wells fargo",
            "citibank",
            "hsbc",
            "barclays",
            "revolut",
            "online banking",
            "internet banking",
            "incognito",
            "private browsing",
            "privat browsing",
            "inprivate",
        ];
        if blocked_keywords.iter().any(|kw| title.contains(kw)) {
            return true;
        }
    }

    false
}

/// Extracts high-signal code identifiers (`camelCase`, `snake_case`, `PascalCase`,
/// `kebab-case`, filenames like `foo_bar.rs`, acronyms, and proper nouns) from visible
/// window text while filtering UI chrome and common Danish/English stopwords.
pub fn extract_context_terms(raw_window_text: &str, max_terms: usize) -> Vec<String> {
    if raw_window_text.trim().is_empty() || max_terms == 0 {
        return Vec::new();
    }

    // Map lowercased key -> (best_display_form, base_signal_score, frequency)
    let mut scores: HashMap<String, (String, u32, u32)> = HashMap::new();

    for raw_piece in raw_window_text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';' | '"' | '\'' | '`' | '|' | '=' | '+' | '*' | '?' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '~'
            )
    }) {
        // Trim outer punctuation while preserving internal `.`, `_`, `-`, `:` (for paths/Rust paths).
        let token = raw_piece.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        if token.len() < 2 || token.len() > 64 {
            continue;
        }
        // Skip URLs and hex hashes.
        if token.starts_with("http") || token.starts_with("www.") || is_hex_like(token) {
            continue;
        }

        // If it's a slash-separated path like `src/context.rs`, extract the filename component too.
        let candidates: Vec<&str> = if token.contains('/') {
            token
                .split('/')
                .filter(|seg| seg.len() >= 2)
                .collect()
        } else {
            vec![token]
        };

        for cand in candidates {
            let clean = cand.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            let char_len = clean.chars().count();
            if !(2..=48).contains(&char_len) || !clean.chars().any(|c| c.is_alphabetic()) {
                continue;
            }

            let lower = clean.to_lowercase();
            if is_stopword(&lower) || is_ui_chrome_noise(&lower) {
                continue;
            }

            let signal = classify_term_signal(clean);
            if signal == 0 {
                continue;
            }

            scores
                .entry(lower)
                .and_modify(|(best, best_sig, freq)| {
                    *freq = freq.saturating_add(1);
                    if signal > *best_sig
                        || (signal == *best_sig
                            && count_uppercase(clean) > count_uppercase(best))
                    {
                        *best = clean.to_string();
                        *best_sig = signal;
                    }
                })
                .or_insert_with(|| (clean.to_string(), signal, 1));
        }
    }

    let mut ranked: Vec<(u32, String)> = scores
        .into_values()
        .filter_map(|(term, signal, freq)| {
            // Proper nouns (signal == 10) require length >= 4 so stray capitalized short words stay out.
            if signal <= 10 && term.chars().count() < 4 {
                return None;
            }
            let total = signal + freq.min(10) * 3;
            Some((total, term))
        })
        .collect();

    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.truncate(max_terms);
    ranked.into_iter().map(|(_, t)| t).collect()
}

fn classify_term_signal(token: &str) -> u32 {
    // 1. Filename with recognized code/doc extension (`foo_bar.rs`, `config.json`, `Cargo.toml`).
    if let Some((stem, ext)) = token.rsplit_once('.')
        && !stem.is_empty() && is_code_extension(ext) {
            return 45;
        }

    // 2. `snake_case` or `SCREAMING_SNAKE_CASE` with at least two segments.
    if token.contains('_') {
        let parts: Vec<&str> = token.split('_').filter(|p| !p.is_empty()).collect();
        if parts.len() >= 2 && parts.iter().any(|p| p.chars().any(|c| c.is_alphabetic())) {
            return 40;
        }
    }

    // 3. `camelCase` or `PascalCase` (mixed internal uppercase + lowercase).
    let has_upper = token.chars().any(|c| c.is_uppercase());
    let has_lower = token.chars().any(|c| c.is_lowercase());
    let has_internal_upper = token.chars().skip(1).any(|c| c.is_uppercase());
    if has_upper && has_lower && has_internal_upper {
        return 38;
    }

    // 4. Dotted technical identifier (`whisper.cpp`, `Next.js`) or Rust path (`std::io`).
    if token.contains("::") && token.chars().filter(|&c| c.is_alphabetic()).count() >= 3 {
        return 36;
    }

    // 5. Technical `kebab-case` (`llama-server`, `codictate-core`).
    if token.contains('-') {
        let parts: Vec<&str> = token.split('-').filter(|p| !p.is_empty()).collect();
        if parts.len() >= 2 && parts.iter().all(|p| p.len() >= 2) {
            return 28;
        }
    }

    // 6. All-caps technical acronym (2..=6 uppercase letters, e.g. `ASR`, `VAD`, `GBNF`, `API`).
    let len = token.chars().count();
    if (2..=6).contains(&len)
        && token.chars().all(|c| c.is_uppercase() || c.is_ascii_digit())
        && token.chars().any(|c| c.is_uppercase())
    {
        return 25;
    }

    // 7. Capitalized proper noun (`Codictate`, `Kubernetes`, `Anthropic`, `København`).
    let mut chars = token.chars();
    if let Some(first) = chars.next()
        && first.is_uppercase() && chars.all(|c| c.is_lowercase() || c == '-') && len >= 4 {
            return 10;
        }

    0
}

fn is_code_extension(ext: &str) -> bool {
    matches!(
        ext.to_lowercase().as_str(),
        "rs" | "ts" | "tsx" | "js" | "jsx" | "py" | "go" | "swift" | "m" | "mm"
            | "c" | "cc" | "cpp" | "h" | "hpp" | "metal" | "json" | "toml" | "yaml"
            | "yml" | "sql" | "md" | "sh" | "zsh" | "html" | "css" | "scss" | "xml"
            | "env" | "lock" | "gguf" | "bin" | "dylib" | "txt" | "csv" | "proto"
    )
}

fn is_hex_like(token: &str) -> bool {
    token.len() >= 8 && token.chars().all(|c| c.is_ascii_hexdigit())
}

fn count_uppercase(s: &str) -> usize {
    s.chars().filter(|c| c.is_uppercase()).count()
}

fn is_ui_chrome_noise(lower: &str) -> bool {
    matches!(
        lower,
        "file" | "edit" | "view" | "window" | "help" | "format" | "tools" | "history"
            | "bookmarks" | "profiles" | "tab" | "tabs" | "settings" | "preferences"
            | "search" | "cancel" | "save" | "close" | "open" | "delete" | "remove"
            | "submit" | "send" | "reply" | "forward" | "inbox" | "drafts" | "sent"
            | "trash" | "spam" | "archive" | "untitled" | "loading" | "error"
            | "warning" | "info" | "debug" | "true" | "false" | "null" | "none"
            | "self" | "pub" | "fn" | "let" | "const" | "mut" | "return" | "struct"
            | "enum" | "impl" | "match" | "async" | "await" | "import" | "export"
            | "function" | "class" | "default" | "monday" | "tuesday" | "wednesday"
            | "thursday" | "friday" | "saturday" | "sunday" | "january" | "february"
            | "march" | "april" | "june" | "july" | "august" | "september"
            | "october" | "november" | "december" | "mandag" | "tirsdag" | "onsdag"
            | "torsdag" | "fredag" | "lørdag" | "søndag"
    )
}

/// Applies Wispr-Flow-style smart leading spacing and mid-sentence lowercase continuation
/// based on the text immediately preceding the cursor.
pub fn format_for_cursor_insertion(text: &str, before_cursor: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if before_cursor.is_empty() {
        return trimmed.to_string();
    }

    let first_new_char = trimmed.chars().next();
    let last_before_char = before_cursor.chars().next_back();

    // Determine whether we should prepend a single space.
    let starts_with_attached_punct = matches!(
        first_new_char,
        Some('.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '%')
    );
    let ends_with_no_space_char = match last_before_char {
        None => true,
        Some(c) if c.is_whitespace() => true,
        Some('(' | '[' | '{' | '"' | '\'' | '«' | '„' | '/' | '-') => true,
        _ => false,
    };
    let needs_leading_space = !starts_with_attached_punct && !ends_with_no_space_char;

    // Determine whether we are continuing an unfinished sentence mid-line.
    let continuing_sentence = is_mid_sentence(before_cursor);

    let adjusted = if continuing_sentence && should_lowercase_first_word(trimmed) {
        lowercase_first_char(trimmed)
    } else {
        trimmed.to_string()
    };

    if needs_leading_space {
        format!(" {adjusted}")
    } else {
        adjusted
    }
}

fn is_mid_sentence(before_cursor: &str) -> bool {
    if before_cursor.ends_with('\n') || before_cursor.ends_with('\r') {
        return false;
    }
    let trimmed_end = before_cursor.trim_end();
    if trimmed_end.is_empty() {
        return false;
    }
    match trimmed_end.chars().next_back() {
        Some('.' | '!' | '?' | '\n' | '\r' | '(' | '[' | '{' | '•') => false,
        Some(c) if c.is_alphanumeric() => true,
        Some(',' | ';' | ':' | '–' | '—' | ')') => true,
        _ => false,
    }
}

/// Decides whether the first word of a dictated fragment should be lowercased when
/// continuing mid-sentence. Preserves `"I"` / `"I'm"`, acronyms (`API`, `GPU`),
/// mixed-case proper nouns (`GitHub`, `ChatGPT`, `macOS`), and dotted identifiers (`Next.js`).
fn should_lowercase_first_word(text: &str) -> bool {
    let first_word = text
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '.' && c != '_');

    let mut chars = first_word.chars();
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

    // Preserve all-caps acronyms (API, GPU, PR, OK) and CamelCase/PascalCase (GitHub, ChatGPT, FastAPI).
    if chars.clone().any(|c| c.is_uppercase()) {
        return false;
    }

    // Preserve dotted or snake_case technical tokens (Next.js, Cargo.toml, Foo_bar).
    if first_word.contains('.') || first_word.contains('_') || first_word.contains('/') {
        return false;
    }

    true
}

fn lowercase_first_char(s: &str) -> String {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(s.len());
    for lc in first.to_lowercase() {
        out.push(lc);
    }
    out.push_str(chars.as_str());
    out
}

/// Builds a compact (`<= 180` chars) Whisper `initial_prompt` combining an optional base
/// bilingual hint, visible on-screen terms (when not privacy-blocked), and top dictionary terms.
pub fn build_whisper_initial_prompt(
    ctx: &ScreenContext,
    dict: &Dictionary,
    base_hint: &str,
) -> String {
    let mut prompt = String::new();
    let mut seen: HashSet<String> = HashSet::new();

    let hint = base_hint.trim();
    if !hint.is_empty() {
        let truncated = truncate_chars_on_word_boundary(hint, MAX_WHISPER_PROMPT_CHARS);
        for word in truncated.split(|c: char| !c.is_alphanumeric() && c != '.' && c != '-') {
            if !word.is_empty() {
                seen.insert(word.to_lowercase());
            }
        }
        prompt.push_str(&truncated);
    }

    let mut candidate_terms: Vec<String> = Vec::new();
    if !ctx.blocked_for_privacy {
        candidate_terms.extend(ctx.screen_terms.iter().cloned());
    }
    candidate_terms.extend(dict.top_terms(32));

    let mut added_any_term = false;
    for term in candidate_terms {
        let clean = term.trim();
        if clean.is_empty() {
            continue;
        }
        let key = clean.to_lowercase();
        if !seen.insert(key) {
            continue;
        }

        let sep = if prompt.is_empty() {
            ""
        } else if !added_any_term && !hint.is_empty() && !prompt.ends_with(',') {
            " "
        } else {
            ", "
        };

        let next_len = prompt.chars().count() + sep.chars().count() + clean.chars().count();
        if next_len > MAX_WHISPER_PROMPT_CHARS {
            continue;
        }

        prompt.push_str(sep);
        prompt.push_str(clean);
        added_any_term = true;
    }

    prompt
}

fn truncate_chars_on_word_boundary(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let clipped: String = s.chars().take(max_chars).collect();
    if let Some(pos) = clipped.rfind(char::is_whitespace) {
        clipped[..pos].trim_end().to_string()
    } else {
        clipped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_category_classifier_handles_macos_bundles_names_and_webapps() {
        assert_eq!(
            classify_app(Some("com.todesktop.230313mzl4w4u92"), Some("Cursor"), None),
            AppCategory::Code
        );
        assert_eq!(
            classify_app(Some("com.mitchellh.ghostty"), Some("Ghostty"), None),
            AppCategory::Code
        );
        assert_eq!(
            classify_app(Some("com.apple.mail"), Some("Mail"), None),
            AppCategory::Email
        );
        assert_eq!(
            classify_app(Some("com.mimestream.Mimestream"), Some("Mimestream"), None),
            AppCategory::Email
        );
        assert_eq!(
            classify_app(Some("com.tinyspeck.slackmacgap"), Some("Slack"), None),
            AppCategory::Slack
        );
        assert_eq!(
            classify_app(Some("com.apple.MobileSMS"), Some("Beskeder"), None),
            AppCategory::IMessage
        );
        assert_eq!(
            classify_app(Some("md.obsidian"), Some("Obsidian"), None),
            AppCategory::Document
        );
        assert_eq!(
            classify_app(Some("com.linear"), Some("Linear"), None),
            AppCategory::Document
        );
        // Browser web-app overrides
        assert_eq!(
            classify_app(
                Some("com.google.Chrome"),
                Some("Google Chrome"),
                Some("Inbox (3) - you@example.com - Gmail")
            ),
            AppCategory::Email
        );
        assert_eq!(
            classify_app(
                Some("company.thebrowser.Browser"),
                Some("Arc"),
                Some("Product Spec - Google Docs")
            ),
            AppCategory::Document
        );
        assert_eq!(
            classify_app(
                Some("com.apple.Safari"),
                Some("Safari"),
                Some("Hacker News")
            ),
            AppCategory::Browser
        );
    }

    #[test]
    fn privacy_blocklist_catches_password_managers_secure_fields_banking_and_url_bars() {
        assert!(is_privacy_blocked(Some("com.1password.1password"), None, None));
        assert!(is_privacy_blocked(Some("com.bitwarden.desktop"), None, None));
        assert!(is_privacy_blocked(Some("com.apple.keychainaccess"), None, None));
        assert!(is_privacy_blocked(
            Some("com.google.Chrome"),
            Some("Login"),
            Some("AXSecureTextField")
        ));
        assert!(is_privacy_blocked(
            Some("com.apple.Safari"),
            Some("Google"),
            Some("AXURLField")
        ));
        assert!(is_privacy_blocked(
            Some("com.google.Chrome"),
            Some("Danske Bank Netbank - MitID"),
            Some("AXTextArea")
        ));
        // Normal editor is NOT blocked.
        assert!(!is_privacy_blocked(
            Some("com.todesktop.230313mzl4w4u92"),
            Some("codictate-core — context.rs"),
            Some("AXTextArea")
        ));
    }

    #[test]
    fn screen_context_enforce_privacy_wipes_sensitive_fields() {
        let ctx = ScreenContext {
            app_name: "1Password".into(),
            bundle_id: "com.1password.1password".into(),
            window_title: "Vault".into(),
            category: AppCategory::General,
            text_before_cursor: "secret".into(),
            text_after_cursor: "after".into(),
            selected_text: "pass123".into(),
            screen_terms: vec!["SecretKey".into()],
            blocked_for_privacy: false,
        }
        .enforce_privacy(Some("AXSecureTextField"));

        assert!(ctx.blocked_for_privacy);
        assert!(ctx.text_before_cursor.is_empty());
        assert!(ctx.selected_text.is_empty());
        assert!(ctx.screen_terms.is_empty());
    }

    #[test]
    fn extracts_camel_case_snake_case_pascal_case_and_filenames() {
        let sample = r#"
            File Edit View Settings Cancel
            fn process_audio_frame(ctx: &ScreenContext) {
                let result = buildWhisperPrompt(foo_bar.rs, audio_ducking_level);
                // Working with llama-server and ChatGPT in Cargo.toml for ASR
            }
        "#;
        let terms = extract_context_terms(sample, 12);
        assert!(terms.iter().any(|t| t == "foo_bar.rs"), "got: {terms:?}");
        assert!(terms.iter().any(|t| t == "process_audio_frame"), "got: {terms:?}");
        assert!(terms.iter().any(|t| t == "audio_ducking_level"), "got: {terms:?}");
        assert!(terms.iter().any(|t| t == "buildWhisperPrompt"), "got: {terms:?}");
        assert!(terms.iter().any(|t| t == "ScreenContext"), "got: {terms:?}");
        assert!(terms.iter().any(|t| t == "Cargo.toml"), "got: {terms:?}");
        assert!(!terms.iter().any(|t| t.eq_ignore_ascii_case("File")));
        assert!(!terms.iter().any(|t| t.eq_ignore_ascii_case("Settings")));
    }

    #[test]
    fn cursor_smart_spacing_and_lowercase_continuation() {
        // Beginning of empty field
        assert_eq!(format_for_cursor_insertion("Hej verden", ""), "Hej verden");
        // Mid-sentence without trailing space -> adds space + lowercases plain sentence-start word
        assert_eq!(
            format_for_cursor_insertion("Og så deployer vi", "Jeg tænker"),
            " og så deployer vi"
        );
        // Mid-sentence WITH trailing space -> no extra space, lowercases plain word
        assert_eq!(
            format_for_cursor_insertion("Opdatere koden", "Jeg vil gerne "),
            "opdatere koden"
        );
        // Mid-sentence preserves CamelCase, acronyms, and English "I"
        assert_eq!(
            format_for_cursor_insertion("GitHub repoet", "Tjek lige"),
            " GitHub repoet"
        );
        assert_eq!(
            format_for_cursor_insertion("API kaldet", "Fix "),
            "API kaldet"
        );
        assert_eq!(
            format_for_cursor_insertion("I think we ship", "Honestly, "),
            "I think we ship"
        );
        // After sentence-ending period -> keeps uppercase, adds space if missing
        assert_eq!(
            format_for_cursor_insertion("Nu tester vi.", "Det virker."),
            " Nu tester vi."
        );
        assert_eq!(
            format_for_cursor_insertion("Nu tester vi.", "Det virker. "),
            "Nu tester vi."
        );
        // Attached punctuation -> no leading space
        assert_eq!(
            format_for_cursor_insertion(", ikke sandt?", "Det virker"),
            ", ikke sandt?"
        );
        // After newline -> sentence start, no space
        assert_eq!(
            format_for_cursor_insertion("Nyt afsnit.", "Første linje.\n"),
            "Nyt afsnit."
        );
    }

    #[test]
    fn whisper_initial_prompt_is_compact_and_respects_privacy() {
        let dict = Dictionary::default_danglish();
        let ctx = ScreenContext {
            app_name: "Cursor".into(),
            category: AppCategory::Code,
            screen_terms: vec!["ScreenContext".into(), "foo_bar.rs".into()],
            blocked_for_privacy: false,
            ..Default::default()
        };

        let prompt = build_whisper_initial_prompt(&ctx, &dict, "Danglish:");
        assert!(prompt.chars().count() <= MAX_WHISPER_PROMPT_CHARS);
        assert!(prompt.contains("ScreenContext"));
        assert!(prompt.contains("foo_bar.rs"));
        assert!(prompt.contains("Codictate"));

        // Privacy-blocked context must NEVER leak screen_terms into Whisper prompt!
        let private_ctx = ScreenContext {
            screen_terms: vec!["TopSecretBankToken".into()],
            blocked_for_privacy: true,
            ..Default::default()
        };
        let private_prompt = build_whisper_initial_prompt(&private_ctx, &dict, "Danglish:");
        assert!(!private_prompt.contains("TopSecretBankToken"));
        assert!(private_prompt.chars().count() <= MAX_WHISPER_PROMPT_CHARS);
    }

    #[test]
    fn t3_code_native_classification_and_display_app_name() {
        assert_eq!(
            classify_app(Some("com.t3tools.t3code"), Some("T3 Code (Nightly)"), None),
            AppCategory::Code
        );
        assert_eq!(
            classify_app(Some("com.t3tools.t3code"), None, None),
            AppCategory::Code
        );
        assert_eq!(
            classify_app(Some("dev.t3tools.t3code.nightly"), None, None),
            AppCategory::Code
        );
        assert_eq!(
            classify_app(None, Some("T3 Code (Nightly)"), None),
            AppCategory::Code
        );
        assert_eq!(
            classify_app(None, Some("T3 Code"), None),
            AppCategory::Code
        );
        assert_eq!(
            classify_app(None, Some("T3 Code (Beta)"), None),
            AppCategory::Code
        );

        assert_eq!(
            display_app_name(Some("com.t3tools.t3code"), Some("T3 Code (Nightly)")),
            "T3 Code"
        );
        assert_eq!(
            display_app_name(None, Some("T3 Code (Beta)")),
            "T3 Code"
        );
        assert_eq!(
            display_app_name(Some("com.t3tools.t3code"), None),
            "T3 Code"
        );
        assert_eq!(
            display_app_name(Some("com.microsoft.VSCode"), Some("Visual Studio Code")),
            "VS Code"
        );
        assert_eq!(
            display_app_name(None, Some("Code - Insiders")),
            "VS Code"
        );
        assert_eq!(
            display_app_name(None, Some("Zed (Nightly)")),
            "Zed"
        );
        assert_eq!(
            display_app_name(Some("com.tinyspeck.slackmacgap"), Some("Slack")),
            "Slack"
        );
        assert_eq!(
            display_app_name(Some("com.apple.mail"), Some("Mail")),
            "Mail"
        );
    }

    #[test]
    fn extended_app_classifier_and_context_filters() {
        assert_eq!(classify_app(Some("com.microsoft.VSCode"), None, None), AppCategory::Code);
        assert_eq!(classify_app(Some("dev.zed.Zed"), None, None), AppCategory::Code);
        assert_eq!(classify_app(Some("com.apple.dt.Xcode"), None, None), AppCategory::Code);
        assert_eq!(classify_app(Some("com.googlecode.iterm2"), None, None), AppCategory::Code);
        assert_eq!(classify_app(Some("com.apple.Terminal"), None, None), AppCategory::Code);
        assert_eq!(classify_app(Some("com.readdle.SparkDesktop"), None, None), AppCategory::Email);
        assert_eq!(classify_app(Some("com.hnc.Discord"), None, None), AppCategory::Slack);
        assert_eq!(classify_app(Some("com.microsoft.teams2"), None, None), AppCategory::Slack);
        assert_eq!(classify_app(Some("net.whatsapp.WhatsApp"), None, None), AppCategory::IMessage);
        assert_eq!(classify_app(Some("im.beeper.Beeper"), None, None), AppCategory::IMessage);
        assert_eq!(classify_app(Some("notion.id"), None, None), AppCategory::Document);
        assert_eq!(
            classify_app(Some("com.google.Chrome"), None, Some("Pull Request #42 - GitHub")),
            AppCategory::Code
        );

        // Hex hashes and URLs must be filtered out of extracted terms
        let noisy = "https://example.com/foo deadbeefcafebabe GGML_METAL llama-server";
        let terms = extract_context_terms(noisy, 5);
        assert!(terms.iter().any(|t| t == "GGML_METAL"), "got: {terms:?}");
        assert!(terms.iter().any(|t| t == "llama-server"), "got: {terms:?}");
        assert!(!terms.iter().any(|t| t.contains("deadbeef")));
        assert!(!terms.iter().any(|t| t.starts_with("http")));
    }
}
