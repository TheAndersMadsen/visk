//! 100% Local On-Screen & Cursor Context Engine via macOS Accessibility (AXUIElement).
//!
//! Captures strictly in-RAM context around the user's cursor (focused app, window title,
//! selected text for Command Mode, up to 300 chars before / 100 chars after the caret, and
//! a bounded shallow scan of visible window snippets) with:
//! - Hard 50ms per-IPC AX messaging timeout (`AXUIElementSetMessagingTimeout`)
//! - Strict 25ms / 50-node / depth-4 budget for window scanning
//! - Zero-text privacy blocklist for password fields, password managers, Keychain, and browser URL bars

use std::collections::{HashSet, VecDeque};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

/// Hard per-IPC timeout (50ms) so a hung target application can never stall dictation.
pub const AX_MESSAGING_TIMEOUT_SECS: f32 = 0.05;

/// Maximum Unicode scalar values captured immediately before the caret/selection.
pub const MAX_BEFORE_CURSOR_CHARS: usize = 300;

/// Maximum Unicode scalar values captured immediately after the caret/selection.
pub const MAX_AFTER_CURSOR_CHARS: usize = 100;

/// Maximum AX nodes visited during shallow visible-text scanning.
pub const MAX_SCAN_NODES: usize = 50;

/// Maximum tree depth during shallow visible-text scanning.
pub const MAX_SCAN_DEPTH: usize = 4;

/// Maximum wall-clock budget for shallow visible-text scanning.
pub const SCAN_WALL_BUDGET: Duration = Duration::from_millis(25);

/// Maximum number of deduplicated visible snippets returned.
pub const MAX_VISIBLE_SNIPPETS: usize = 32;

/// Maximum character length for a single visible snippet.
pub const MAX_SNIPPET_CHARS: usize = 160;

/// Threshold above which we attempt parameterized range reads instead of copying entire `AXValue`.
const LARGE_DOCUMENT_CHAR_THRESHOLD: usize = 50_000;

/// Bundle ID prefixes / exact IDs for Electron & Chromium apps that require
/// `AXManualAccessibility = kCFBooleanTrue` before macOS exposes DOM accessibility nodes.
const ELECTRON_OR_CHROMIUM_BUNDLE_PREFIXES: &[&str] = &[
    "com.t3tools.",
    "dev.t3tools.",
    "app.t3code.",
    "com.t3.code",
    "com.microsoft.vscode",
    "com.todesktop.230313mzl4w4u92", // Cursor
    "com.exafunction.windsurf",
    "com.tinyspeck.slackmacgap",
    "com.hnc.discord",
    "md.obsidian",
    "notion.id",
    "com.linear",
    "com.antigravity.",
    "com.google.chrome",
    "com.brave.browser",
    "company.thebrowser.",
    "com.microsoft.edgemac",
];

/// Returns `true` when the target app is an Electron/Chromium application whose DOM
/// accessibility tree stays dormant until `AXManualAccessibility = kCFBooleanTrue` is enabled.
pub fn is_electron_or_chromium_bundle(bundle_id: Option<&str>, app_name: Option<&str>) -> bool {
    if let Some(bid) = bundle_id {
        let lower = bid.trim().to_ascii_lowercase();
        if ELECTRON_OR_CHROMIUM_BUNDLE_PREFIXES
            .iter()
            .any(|prefix| lower == *prefix || lower.starts_with(prefix))
        {
            return true;
        }
    }
    if let Some(name) = app_name {
        let lower = name.trim().to_ascii_lowercase();
        if lower == "t3 code"
            || lower == "t3code"
            || lower.starts_with("t3 code")
            || lower.contains("t3code")
        {
            return true;
        }
    }
    false
}

/// Bundle ID prefixes / exact IDs that are always blocked for privacy.
const PRIVACY_BLOCKED_BUNDLE_PREFIXES: &[&str] = &[
    "com.1password.",
    "com.agilebits.onepassword",
    "com.bitwarden.",
    "com.apple.keychainaccess",
    "com.apple.passwords",
    "com.dashlane.",
    "com.lastpass.",
    "org.keepassxc.keepassxc",
    "com.keepersecurity.",
    "com.enpass.",
    "com.nordpass.",
    "com.proton.pass",
    "ch.protonmail.pass",
];

/// Metadata about the currently frontmost macOS application.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontmostApp {
    pub app_name: Option<String>,
    pub bundle_id: Option<String>,
    pub pid: i32,
}

/// Raw local on-screen and cursor context captured at dictation start.
///
/// Kept strictly in-RAM and scrubbed to zero text whenever [`Self::blocked_for_privacy`] is `true`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawScreenContext {
    pub app_name: Option<String>,
    pub bundle_id: Option<String>,
    pub pid: i32,
    pub window_title: Option<String>,
    pub focused_role: Option<String>,
    pub focused_subrole: Option<String>,
    pub focused_role_description: Option<String>,
    /// Currently highlighted text in the focused control (powers Command Mode).
    pub selected_text: Option<String>,
    /// Up to 300 characters immediately preceding the cursor/selection.
    pub text_before_cursor: Option<String>,
    /// Up to 100 characters immediately following the cursor/selection.
    pub text_after_cursor: Option<String>,
    /// UTF-16 caret/selection start offset reported by `kAXSelectedTextRangeAttribute`.
    pub cursor_utf16_location: Option<usize>,
    /// UTF-16 selection length reported by `kAXSelectedTextRangeAttribute`.
    pub cursor_utf16_length: Option<usize>,
    /// Deduplicated visible titles/labels harvested within the bounded shallow scan.
    pub visible_snippets: Vec<String>,
    /// `true` if a password field, password manager, Keychain, or browser URL bar was detected.
    pub blocked_for_privacy: bool,
    /// Diagnostic reason code when `blocked_for_privacy` is `true`.
    pub privacy_reason: Option<String>,
    /// Total wall-clock capture time in milliseconds.
    pub capture_elapsed_ms: u64,
}

impl RawScreenContext {
    /// Returns a privacy-redacted context preserving only non-sensitive app identity & reason.
    pub fn redacted(app: FrontmostApp, reason: impl Into<String>, elapsed_ms: u64) -> Self {
        Self {
            app_name: app.app_name,
            bundle_id: app.bundle_id,
            pid: app.pid,
            blocked_for_privacy: true,
            privacy_reason: Some(reason.into()),
            capture_elapsed_ms: elapsed_ms,
            ..Self::default()
        }
    }
}

/// Pure privacy classifier: returns `Some(reason)` if context capture MUST be blocked.
///
/// Blocks:
/// - Password managers / Keychain bundle IDs (e.g., 1Password, Bitwarden, Keychain Access, Apple Passwords)
/// - `AXSecureTextField` (role or subrole)
/// - Browser URL / address / omnibox bars (Safari, Chrome, Arc, Brave, Edge, Firefox)
/// - Controls explicitly describing passwords, passcodes, PINs, or payment card secrets
pub fn check_privacy_block(
    bundle_id: Option<&str>,
    role: Option<&str>,
    subrole: Option<&str>,
    role_description: Option<&str>,
    description_or_title: Option<&str>,
    identifier: Option<&str>,
) -> Option<&'static str> {
    if let Some(bid) = bundle_id {
        let lower = bid.to_ascii_lowercase();
        if PRIVACY_BLOCKED_BUNDLE_PREFIXES
            .iter()
            .any(|prefix| lower == *prefix || lower.starts_with(prefix))
        {
            return Some("blocked_bundle_id");
        }
    }

    if matches!(role, Some("AXSecureTextField")) || matches!(subrole, Some("AXSecureTextField")) {
        return Some("secure_text_field");
    }

    // Check identifier / role description / accessible label for browser URL bars & secret inputs.
    for candidate in [role_description, description_or_title, identifier]
        .into_iter()
        .flatten()
    {
        let lower = candidate.to_ascii_lowercase();
        if lower.contains("secure text")
            || lower.contains("password")
            || lower.contains("passcode")
            || lower.contains("secret key")
            || lower.contains("credit card")
            || lower.contains("cvv")
        {
            return Some("sensitive_field_label");
        }

        if lower.contains("address and search bar")
            || lower.contains("address bar")
            || lower.contains("location bar")
            || lower.contains("url bar")
            || lower.contains("urlbar")
            || lower.contains("omnibox")
            || lower.contains("web_browser_address")
            || lower.contains("smart search field")
            || (lower.contains("url")
                && matches!(role, Some("AXTextField") | Some("AXComboBox")))
        {
            return Some("browser_address_bar");
        }
    }

    None
}

/// Converts a Cocoa UTF-16 code-unit offset into a valid UTF-8 byte index in `text`.
///
/// Guarantees:
/// - Never panics on out-of-bounds offsets (clamps to `text.len()`).
/// - Never splits a multi-byte UTF-8 character or UTF-16 surrogate pair (clamps to scalar start).
pub fn utf16_offset_to_utf8_byte_index(text: &str, utf16_offset: usize) -> usize {
    let mut utf16_acc = 0usize;
    for (byte_idx, ch) in text.char_indices() {
        if utf16_acc >= utf16_offset {
            return byte_idx;
        }
        let next_acc = utf16_acc + ch.len_utf16();
        if next_acc > utf16_offset {
            // Offset fell inside a UTF-16 surrogate pair; clamp cleanly to scalar start.
            return byte_idx;
        }
        utf16_acc = next_acc;
    }
    text.len()
}

/// Extracts `(before_cursor, after_cursor, selected_text)` from `full_text` given a UTF-16 `CFRange`.
///
/// - `before_cursor`: up to `max_before_chars` Unicode characters immediately before `utf16_location`.
/// - `after_cursor`: up to `max_after_chars` Unicode characters immediately after `utf16_location + utf16_length`.
/// - `selected_text`: `Some(...)` when `utf16_length > 0` and the slice is non-empty.
pub fn extract_cursor_window(
    full_text: &str,
    utf16_location: usize,
    utf16_length: usize,
    max_before_chars: usize,
    max_after_chars: usize,
) -> (String, String, Option<String>) {
    let sel_start = utf16_offset_to_utf8_byte_index(full_text, utf16_location);
    let sel_end =
        utf16_offset_to_utf8_byte_index(full_text, utf16_location.saturating_add(utf16_length));

    let before_full = &full_text[..sel_start];
    let after_full = &full_text[sel_end..];

    let before = tail_chars(before_full, max_before_chars);
    let after = head_chars(after_full, max_after_chars);
    let selected = if sel_end > sel_start {
        Some(full_text[sel_start..sel_end].to_string())
    } else {
        None
    };

    (before, after, selected)
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 || s.is_empty() {
        return String::new();
    }
    let start = s
        .char_indices()
        .rev()
        .nth(max_chars.saturating_sub(1))
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    s[start..].to_string()
}

fn head_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 || s.is_empty() {
        return String::new();
    }
    let end = s
        .char_indices()
        .nth(max_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(s.len());
    s[..end].to_string()
}

fn normalize_snippet(raw: &str) -> Option<String> {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() < 2 {
        return None;
    }
    Some(head_chars(&collapsed, MAX_SNIPPET_CHARS))
}

#[cfg(target_os = "macos")]
pub(crate) mod ax {
    use super::*;
    use core_foundation::array::{CFArrayGetCount, CFArrayGetTypeID, CFArrayGetValueAtIndex, CFArrayRef};
    use core_foundation::base::{
        CFGetTypeID, CFIndex, CFRange, CFRelease, CFRetain, CFType, CFTypeID, CFTypeRef, TCFType,
    };
    use core_foundation::boolean::{kCFBooleanFalse, kCFBooleanTrue};
    use core_foundation::number::{CFNumber, CFNumberGetTypeID};
    use core_foundation::string::{CFString, CFStringGetTypeID, CFStringRef};
    use objc2::rc::autoreleasepool;
    use objc2_app_kit::NSWorkspace;
    use std::ffi::c_void;
    use std::ptr::{self, NonNull};

    static ENABLED_MANUAL_AX_PIDS: OnceLock<Mutex<HashSet<i32>>> = OnceLock::new();

    fn enabled_manual_ax_pids() -> &'static Mutex<HashSet<i32>> {
        ENABLED_MANUAL_AX_PIDS.get_or_init(|| Mutex::new(HashSet::new()))
    }

    /// Enables Chromium/Electron DOM Accessibility (`AXManualAccessibility = true`) once per PID.
    /// Non-fatal and strictly skipped for privacy-blocked bundle IDs.
    fn ensure_manual_accessibility_enabled(
        app_elem: &AxElement,
        pid: i32,
        bundle_id: Option<&str>,
        app_name: Option<&str>,
    ) {
        if pid <= 0 || !is_electron_or_chromium_bundle(bundle_id, app_name) {
            return;
        }
        if check_privacy_block(bundle_id, None, None, None, None, None).is_some() {
            return;
        }
        {
            let cache = enabled_manual_ax_pids().lock();
            if cache.contains(&pid) {
                return;
            }
        }
        let _ = app_elem.set_bool_attribute("AXManualAccessibility", true);
        let mut cache = enabled_manual_ax_pids().lock();
        if cache.len() > 256 {
            cache.clear();
        }
        cache.insert(pid);
    }

    pub type AXUIElementRef = *const c_void;
    pub type AXValueRef = *const c_void;
    pub type AXError = i32;

    pub const K_AX_ERROR_SUCCESS: AXError = 0;
    const K_AX_VALUE_TYPE_CF_RANGE: u32 = 4;

    unsafe extern "C" {
        fn AXUIElementGetTypeID() -> CFTypeID;
        fn AXUIElementCreateApplication(pid: libc::pid_t) -> AXUIElementRef;
        fn AXUIElementSetMessagingTimeout(element: AXUIElementRef, timeout_in_seconds: f32) -> AXError;
        fn AXUIElementCopyAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> AXError;
        fn AXUIElementCopyAttributeValues(
            element: AXUIElementRef,
            attribute: CFStringRef,
            index: CFIndex,
            max_values: CFIndex,
            values: *mut CFArrayRef,
        ) -> AXError;
        fn AXUIElementCopyParameterizedAttributeValue(
            element: AXUIElementRef,
            parameterized_attribute: CFStringRef,
            parameter: CFTypeRef,
            result: *mut CFTypeRef,
        ) -> AXError;
        fn AXUIElementIsAttributeSettable(
            element: AXUIElementRef,
            attribute: CFStringRef,
            settable: *mut u8,
        ) -> AXError;
        fn AXUIElementSetAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: CFTypeRef,
        ) -> AXError;

        fn AXValueGetTypeID() -> CFTypeID;
        fn AXValueGetType(value: AXValueRef) -> u32;
        fn AXValueGetValue(value: AXValueRef, value_type: u32, value_ptr: *mut c_void) -> u8;
        fn AXValueCreate(value_type: u32, value_ptr: *const c_void) -> AXValueRef;
    }

    /// RAII wrapper around an owned `AXUIElementRef` (`CFRelease` on drop).
    pub(crate) struct AxElement {
        ptr: NonNull<c_void>,
    }

    // `AXUIElementRef` is an immutable CoreFoundation reference safe to share/release across threads.
    unsafe impl Send for AxElement {}
    unsafe impl Sync for AxElement {}

    unsafe extern "C" {
        fn CFEqual(cf1: CFTypeRef, cf2: CFTypeRef) -> u8;
    }

    impl AxElement {
        pub(crate) fn is_same_element(&self, other: &Self) -> bool {
            unsafe { CFEqual(self.ptr.as_ptr() as CFTypeRef, other.ptr.as_ptr() as CFTypeRef) != 0 }
        }

        pub(crate) fn from_pid(pid: i32) -> Option<Self> {
            let raw = unsafe { AXUIElementCreateApplication(pid) };
            let ptr = NonNull::new(raw as *mut c_void)?;
            let elem = Self { ptr };
            elem.set_messaging_timeout(AX_MESSAGING_TIMEOUT_SECS);
            Some(elem)
        }

        pub(crate) fn set_messaging_timeout(&self, timeout_secs: f32) {
            unsafe {
                let _ = AXUIElementSetMessagingTimeout(self.as_ptr(), timeout_secs);
            }
        }

        #[inline]
        fn as_ptr(&self) -> AXUIElementRef {
            self.ptr.as_ptr() as AXUIElementRef
        }

        pub(crate) fn copy_attribute_cf(&self, attr: &str) -> Result<CFType, AXError> {
            let cf_attr = CFString::new(attr);
            let mut raw: CFTypeRef = ptr::null();
            let err = unsafe {
                AXUIElementCopyAttributeValue(self.as_ptr(), cf_attr.as_concrete_TypeRef(), &mut raw)
            };
            if err != K_AX_ERROR_SUCCESS || raw.is_null() {
                return Err(if err == K_AX_ERROR_SUCCESS { -25212 } else { err });
            }
            Ok(unsafe { CFType::wrap_under_create_rule(raw) })
        }

        pub(crate) fn copy_string(&self, attr: &str) -> Option<String> {
            let cf = self.copy_attribute_cf(attr).ok()?;
            let raw = cf.as_CFTypeRef();
            if unsafe { CFGetTypeID(raw) == CFStringGetTypeID() } {
                let cf_str = unsafe { CFString::wrap_under_get_rule(raw as CFStringRef) };
                Some(cf_str.to_string())
            } else {
                None
            }
        }

        pub(crate) fn copy_usize(&self, attr: &str) -> Option<usize> {
            let cf = self.copy_attribute_cf(attr).ok()?;
            let raw = cf.as_CFTypeRef();
            if unsafe { CFGetTypeID(raw) == CFNumberGetTypeID() } {
                let num = unsafe { CFNumber::wrap_under_get_rule(raw as *const _) };
                num.to_i64().and_then(|v| usize::try_from(v).ok())
            } else {
                None
            }
        }

        pub(crate) fn copy_element(&self, attr: &str) -> Option<Self> {
            let cf = self.copy_attribute_cf(attr).ok()?;
            let raw = cf.as_CFTypeRef();
            if unsafe { CFGetTypeID(raw) == AXUIElementGetTypeID() } {
                unsafe { CFRetain(raw) };
                let ptr = NonNull::new(raw as *mut c_void)?;
                let elem = Self { ptr };
                elem.set_messaging_timeout(AX_MESSAGING_TIMEOUT_SECS);
                Some(elem)
            } else {
                None
            }
        }

        pub(crate) fn copy_cfrange(&self, attr: &str) -> Option<(usize, usize)> {
            let cf = self.copy_attribute_cf(attr).ok()?;
            let raw = cf.as_CFTypeRef();
            if unsafe { CFGetTypeID(raw) != AXValueGetTypeID() } {
                return None;
            }
            if unsafe { AXValueGetType(raw) != K_AX_VALUE_TYPE_CF_RANGE } {
                return None;
            }
            let mut range = CFRange {
                location: 0,
                length: 0,
            };
            let ok = unsafe {
                AXValueGetValue(
                    raw,
                    K_AX_VALUE_TYPE_CF_RANGE,
                    (&mut range as *mut CFRange).cast::<c_void>(),
                ) != 0
            };
            if !ok || range.location < 0 || range.length < 0 {
                return None;
            }
            Some((range.location as usize, range.length as usize))
        }

        /// Reads a substring via `AXStringForRange` parameterized attribute (fast path for giant buffers).
        pub(crate) fn copy_string_for_range(&self, location: usize, length: usize) -> Option<String> {
            let range = CFRange {
                location: CFIndex::try_from(location).ok()?,
                length: CFIndex::try_from(length).ok()?,
            };
            let ax_range = unsafe {
                AXValueCreate(
                    K_AX_VALUE_TYPE_CF_RANGE,
                    (&range as *const CFRange).cast::<c_void>(),
                )
            };
            if ax_range.is_null() {
                return None;
            }
            let cf_range = unsafe { CFType::wrap_under_create_rule(ax_range) };
            let attr = CFString::new("AXStringForRange");
            let mut result: CFTypeRef = ptr::null();
            let err = unsafe {
                AXUIElementCopyParameterizedAttributeValue(
                    self.as_ptr(),
                    attr.as_concrete_TypeRef(),
                    cf_range.as_CFTypeRef(),
                    &mut result,
                )
            };
            if err != K_AX_ERROR_SUCCESS || result.is_null() {
                return None;
            }
            let cf_res = unsafe { CFType::wrap_under_create_rule(result) };
            let raw = cf_res.as_CFTypeRef();
            if unsafe { CFGetTypeID(raw) == CFStringGetTypeID() } {
                let cf_str = unsafe { CFString::wrap_under_get_rule(raw as CFStringRef) };
                Some(cf_str.to_string())
            } else {
                None
            }
        }

        pub(crate) fn copy_children(&self, max_children: usize) -> Vec<Self> {
            let cf_attr = CFString::new("AXChildren");
            let mut arr_ref: CFArrayRef = ptr::null();
            let err = unsafe {
                AXUIElementCopyAttributeValues(
                    self.as_ptr(),
                    cf_attr.as_concrete_TypeRef(),
                    0,
                    max_children as CFIndex,
                    &mut arr_ref,
                )
            };
            if err != K_AX_ERROR_SUCCESS || arr_ref.is_null() {
                return Vec::new();
            }

            let arr_cf = unsafe { CFType::wrap_under_create_rule(arr_ref as CFTypeRef) };
            if unsafe { CFGetTypeID(arr_cf.as_CFTypeRef()) != CFArrayGetTypeID() } {
                return Vec::new();
            }

            let count = unsafe { CFArrayGetCount(arr_ref) };
            let elem_type_id = unsafe { AXUIElementGetTypeID() };
            let mut out = Vec::with_capacity(count.max(0) as usize);
            for i in 0..count {
                let item = unsafe { CFArrayGetValueAtIndex(arr_ref, i) };
                if item.is_null() {
                    continue;
                }
                if unsafe { CFGetTypeID(item) == elem_type_id } {
                    unsafe { CFRetain(item) };
                    if let Some(ptr) = NonNull::new(item as *mut c_void) {
                        let child = Self { ptr };
                        child.set_messaging_timeout(AX_MESSAGING_TIMEOUT_SECS);
                        out.push(child);
                    }
                }
            }
            out
        }

        pub(crate) fn is_attribute_settable(&self, attr: &str) -> bool {
            let cf_attr = CFString::new(attr);
            let mut settable: u8 = 0;
            let err = unsafe {
                AXUIElementIsAttributeSettable(
                    self.as_ptr(),
                    cf_attr.as_concrete_TypeRef(),
                    &mut settable,
                )
            };
            err == K_AX_ERROR_SUCCESS && settable != 0
        }

        pub(crate) fn set_string_attribute(&self, attr: &str, value: &str) -> Result<(), AXError> {
            let cf_attr = CFString::new(attr);
            let cf_val = CFString::new(value);
            let err = unsafe {
                AXUIElementSetAttributeValue(
                    self.as_ptr(),
                    cf_attr.as_concrete_TypeRef(),
                    cf_val.as_CFTypeRef(),
                )
            };
            if err == K_AX_ERROR_SUCCESS {
                Ok(())
            } else {
                Err(err)
            }
        }

        pub(crate) fn set_bool_attribute(&self, attr: &str, value: bool) -> Result<(), AXError> {
            let cf_attr = CFString::new(attr);
            let cf_bool = unsafe {
                if value {
                    kCFBooleanTrue as CFTypeRef
                } else {
                    kCFBooleanFalse as CFTypeRef
                }
            };
            let err = unsafe {
                AXUIElementSetAttributeValue(
                    self.as_ptr(),
                    cf_attr.as_concrete_TypeRef(),
                    cf_bool,
                )
            };
            if err == K_AX_ERROR_SUCCESS {
                Ok(())
            } else {
                Err(err)
            }
        }
    }

    impl Drop for AxElement {
        fn drop(&mut self) {
            unsafe {
                CFRelease(self.ptr.as_ptr() as CFTypeRef);
            }
        }
    }

    pub(crate) fn frontmost_application() -> Option<FrontmostApp> {
        autoreleasepool(|_| {
            let workspace = NSWorkspace::sharedWorkspace();
            let app = workspace.frontmostApplication()?;
            let pid = app.processIdentifier();
            let app_name = app.localizedName().map(|s| s.to_string());
            let bundle_id = app.bundleIdentifier().map(|s| s.to_string());
            Some(FrontmostApp {
                app_name,
                bundle_id,
                pid,
            })
        })
    }

    /// Reads the current focused UI element's `AXValue` string (and optional privacy check) for `pid`.
    pub(crate) fn read_focused_value_for_pid(pid: i32) -> Option<String> {
        let front = frontmost_application().filter(|a| a.pid == pid);
        if let Some(ref app) = front
            && check_privacy_block(app.bundle_id.as_deref(), None, None, None, None, None).is_some()
        {
            return None;
        }
        let app_el = AxElement::from_pid(pid)?;
        if let Some(ref app) = front {
            ensure_manual_accessibility_enabled(
                &app_el,
                pid,
                app.bundle_id.as_deref(),
                app.app_name.as_deref(),
            );
        }
        let focused = app_el.copy_element("AXFocusedUIElement")?;
        let role = focused.copy_string("AXRole");
        let subrole = focused.copy_string("AXSubrole");
        let role_desc = focused.copy_string("AXRoleDescription");
        let desc = focused
            .copy_string("AXDescription")
            .or_else(|| focused.copy_string("AXTitle"));
        let ident = focused.copy_string("AXIdentifier");

        if check_privacy_block(
            None,
            role.as_deref(),
            subrole.as_deref(),
            role_desc.as_deref(),
            desc.as_deref(),
            ident.as_deref(),
        )
        .is_some()
        {
            return None;
        }
        focused.copy_string("AXValue")
    }

    fn harvest_visible_snippets(root: &AxElement) -> Vec<String> {
        let scan_start = Instant::now();
        let mut queue: VecDeque<(AxElement, usize)> = VecDeque::new();
        let mut visited = 0usize;
        let mut seen: HashSet<String> = HashSet::new();
        let mut snippets: Vec<String> = Vec::new();

        for child in root.copy_children(MAX_SCAN_NODES) {
            queue.push_back((child, 1));
        }

        while let Some((elem, depth)) = queue.pop_front() {
            if visited >= MAX_SCAN_NODES
                || snippets.len() >= MAX_VISIBLE_SNIPPETS
                || scan_start.elapsed() >= SCAN_WALL_BUDGET
            {
                break;
            }
            visited += 1;

            let role = elem.copy_string("AXRole");
            let subrole = elem.copy_string("AXSubrole");
            if matches!(role.as_deref(), Some("AXSecureTextField"))
                || matches!(subrole.as_deref(), Some("AXSecureTextField"))
            {
                // Never inspect or descend into password fields.
                continue;
            }

            let mut push_candidate = |raw: Option<String>| {
                if snippets.len() >= MAX_VISIBLE_SNIPPETS {
                    return;
                }
                if let Some(s) = raw.as_deref().and_then(normalize_snippet)
                    && seen.insert(s.clone())
                {
                    snippets.push(s);
                }
            };

            push_candidate(elem.copy_string("AXTitle"));

            if matches!(
                role.as_deref(),
                Some("AXStaticText" | "AXHeading" | "AXTabButton" | "AXLink" | "AXDocument")
            ) {
                push_candidate(elem.copy_string("AXValue"));
            }

            if matches!(
                role.as_deref(),
                Some("AXTabButton" | "AXRow" | "AXOutlineRow" | "AXCell" | "AXHeading")
            ) {
                push_candidate(elem.copy_string("AXDescription"));
            }

            if depth < MAX_SCAN_DEPTH
                && visited < MAX_SCAN_NODES
                && scan_start.elapsed() < SCAN_WALL_BUDGET
            {
                let remaining = MAX_SCAN_NODES.saturating_sub(visited);
                for child in elem.copy_children(remaining.min(16)) {
                    queue.push_back((child, depth + 1));
                }
            }
        }

        snippets
    }

    pub(crate) fn capture_screen_context() -> RawScreenContext {
        let start = Instant::now();
        let Some(app) = frontmost_application() else {
            return RawScreenContext {
                capture_elapsed_ms: start.elapsed().as_millis() as u64,
                ..RawScreenContext::default()
            };
        };

        // Early bundle-level privacy block before issuing a single AX IPC call.
        if let Some(reason) =
            check_privacy_block(app.bundle_id.as_deref(), None, None, None, None, None)
        {
            return RawScreenContext::redacted(app, reason, start.elapsed().as_millis() as u64);
        }

        let mut ctx = RawScreenContext {
            app_name: app.app_name.clone(),
            bundle_id: app.bundle_id.clone(),
            pid: app.pid,
            ..RawScreenContext::default()
        };

        let Some(app_elem) = AxElement::from_pid(app.pid) else {
            ctx.capture_elapsed_ms = start.elapsed().as_millis() as u64;
            return ctx;
        };

        // Unlock DOM Accessibility on Electron/Chromium apps (e.g. T3 Code, VS Code, Cursor, Slack) once per PID.
        ensure_manual_accessibility_enabled(
            &app_elem,
            app.pid,
            app.bundle_id.as_deref(),
            app.app_name.as_deref(),
        );

        let focused_window = app_elem.copy_element("AXFocusedWindow");
        if let Some(ref win) = focused_window {
            ctx.window_title = win.copy_string("AXTitle");
        }

        if let Some(focused) = app_elem.copy_element("AXFocusedUIElement") {
            let role = focused.copy_string("AXRole");
            let subrole = focused.copy_string("AXSubrole");
            let role_desc = focused.copy_string("AXRoleDescription");
            let desc_or_title = focused
                .copy_string("AXDescription")
                .or_else(|| focused.copy_string("AXTitle"));
            let identifier = focused.copy_string("AXIdentifier");

            if let Some(reason) = check_privacy_block(
                app.bundle_id.as_deref(),
                role.as_deref(),
                subrole.as_deref(),
                role_desc.as_deref(),
                desc_or_title.as_deref(),
                identifier.as_deref(),
            ) {
                return RawScreenContext::redacted(app, reason, start.elapsed().as_millis() as u64);
            }

            ctx.focused_role = role;
            ctx.focused_subrole = subrole;
            ctx.focused_role_description = role_desc;

            // Selected text for Command Mode.
            let direct_selected = focused
                .copy_string("AXSelectedText")
                .filter(|s| !s.is_empty());
            ctx.selected_text = direct_selected;

            // Cursor range + surrounding text window (300 chars before / 100 chars after).
            let range = focused.copy_cfrange("AXSelectedTextRange");
            if let Some((loc, len)) = range {
                ctx.cursor_utf16_location = Some(loc);
                ctx.cursor_utf16_length = Some(len);

                let total_chars = focused.copy_usize("AXNumberOfCharacters");
                let used_param_fast_path = if total_chars
                    .map(|n| n > LARGE_DOCUMENT_CHAR_THRESHOLD)
                    .unwrap_or(false)
                {
                    let win_start = loc.saturating_sub(MAX_BEFORE_CURSOR_CHARS * 2);
                    let win_len = (loc - win_start)
                        .saturating_add(len)
                        .saturating_add(MAX_AFTER_CURSOR_CHARS * 2);
                    if let Some(slice) = focused.copy_string_for_range(win_start, win_len) {
                        let rel_loc = loc.saturating_sub(win_start);
                        let (before, after, sel_fallback) = extract_cursor_window(
                            &slice,
                            rel_loc,
                            len,
                            MAX_BEFORE_CURSOR_CHARS,
                            MAX_AFTER_CURSOR_CHARS,
                        );
                        if !before.is_empty() {
                            ctx.text_before_cursor = Some(before);
                        }
                        if !after.is_empty() {
                            ctx.text_after_cursor = Some(after);
                        }
                        if ctx.selected_text.is_none() {
                            ctx.selected_text = sel_fallback;
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };

                if !used_param_fast_path
                    && let Some(full_val) = focused.copy_string("AXValue")
                {
                    let (before, after, sel_fallback) = extract_cursor_window(
                        &full_val,
                        loc,
                        len,
                        MAX_BEFORE_CURSOR_CHARS,
                        MAX_AFTER_CURSOR_CHARS,
                    );
                    if !before.is_empty() {
                        ctx.text_before_cursor = Some(before);
                    }
                    if !after.is_empty() {
                        ctx.text_after_cursor = Some(after);
                    }
                    if ctx.selected_text.is_none() {
                        ctx.selected_text = sel_fallback;
                    }
                }
            } else if let Some(full_val) = focused.copy_string("AXValue") {
                // App doesn't expose SelectedTextRange: still grab the tail up to 300 chars.
                let before = tail_chars(&full_val, MAX_BEFORE_CURSOR_CHARS);
                if !before.is_empty() {
                    ctx.text_before_cursor = Some(before);
                }
            }
        }

        // Bounded shallow scan for filenames, code symbols, Slack names, email subjects.
        if let Some(ref win) = focused_window {
            ctx.visible_snippets = harvest_visible_snippets(win);
        }

        ctx.capture_elapsed_ms = start.elapsed().as_millis() as u64;
        ctx
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) mod ax {
    use super::*;

    pub(crate) fn frontmost_application() -> Option<FrontmostApp> {
        None
    }

    pub(crate) fn capture_screen_context() -> RawScreenContext {
        RawScreenContext::default()
    }

    pub(crate) fn read_focused_value_for_pid(_pid: i32) -> Option<String> {
        None
    }
}

/// Returns metadata for the currently frontmost macOS application via `NSWorkspace`.
pub fn frontmost_application() -> Option<FrontmostApp> {
    ax::frontmost_application()
}

/// Captures local on-screen and cursor context from the frontmost macOS application.
///
/// Safe to invoke even when Accessibility permission is denied (returns partial metadata without panicking)
/// and guarantees zero text is returned for blocked privacy targets.
pub fn capture_screen_context() -> RawScreenContext {
    ax::capture_screen_context()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn privacy_blocklist_blocks_password_managers_and_keychain() {
        assert_eq!(
            check_privacy_block(Some("com.1password.1password"), None, None, None, None, None),
            Some("blocked_bundle_id")
        );
        assert_eq!(
            check_privacy_block(Some("com.bitwarden.desktop"), None, None, None, None, None),
            Some("blocked_bundle_id")
        );
        assert_eq!(
            check_privacy_block(
                Some("com.apple.keychainaccess"),
                None,
                None,
                None,
                None,
                None
            ),
            Some("blocked_bundle_id")
        );
        assert_eq!(
            check_privacy_block(Some("com.apple.Passwords"), None, None, None, None, None),
            Some("blocked_bundle_id")
        );
    }

    #[test]
    fn privacy_blocklist_blocks_secure_fields_and_browser_url_bars() {
        assert_eq!(
            check_privacy_block(
                Some("com.apple.Safari"),
                Some("AXSecureTextField"),
                None,
                None,
                None,
                None
            ),
            Some("secure_text_field")
        );
        assert_eq!(
            check_privacy_block(
                Some("com.google.Chrome"),
                Some("AXTextField"),
                Some("AXSecureTextField"),
                None,
                None,
                None
            ),
            Some("secure_text_field")
        );
        assert_eq!(
            check_privacy_block(
                Some("com.google.Chrome"),
                Some("AXTextField"),
                None,
                Some("Address and search bar"),
                None,
                None
            ),
            Some("browser_address_bar")
        );
        assert_eq!(
            check_privacy_block(
                Some("com.apple.Safari"),
                Some("AXTextField"),
                None,
                None,
                None,
                Some("WEB_BROWSER_ADDRESS_AND_SEARCH_FIELD")
            ),
            Some("browser_address_bar")
        );
        // Normal editor or chat input must NOT be blocked!
        assert_eq!(
            check_privacy_block(
                Some("com.microsoft.VSCode"),
                Some("AXTextArea"),
                None,
                Some("text area"),
                Some("editor"),
                Some("main-editor")
            ),
            None
        );
        assert_eq!(
            check_privacy_block(
                Some("com.tinyspeck.slackmacgap"),
                Some("AXTextArea"),
                None,
                Some("message input"),
                None,
                None
            ),
            None
        );
    }

    #[test]
    fn utf16_cursor_window_extraction_handles_ascii_and_caps() {
        let before_raw = "a".repeat(350);
        let after_raw = "b".repeat(150);
        let text = format!("{before_raw}SELECTED{after_raw}");
        let (before, after, selected) = extract_cursor_window(&text, 350, 8, 300, 100);
        assert_eq!(before.chars().count(), 300);
        assert!(before.chars().all(|c| c == 'a'));
        assert_eq!(after.chars().count(), 100);
        assert!(after.chars().all(|c| c == 'b'));
        assert_eq!(selected.as_deref(), Some("SELECTED"));
    }

    #[test]
    fn utf16_cursor_window_handles_emoji_surrogate_pairs_and_multibyte_utf8() {
        // "Hi 🚀 café! 世界"
        // UTF-16 code units:
        // H(1) i(1) ' '(1) 🚀(2) ' '(1) c(1) a(1) f(1) é(1) !(1) ' '(1) 世(1) 界(1)
        // Offset 0..3 = "Hi "
        // Offset 3..5 = "🚀" (surrogate pair = 2 UTF-16 units!)
        // Offset 5..11 = " café!"
        let text = "Hi 🚀 café! 世界";
        let (before, after, sel) = extract_cursor_window(text, 6, 4, 300, 100);
        assert_eq!(before, "Hi 🚀 ");
        assert_eq!(sel.as_deref(), Some("café"));
        assert_eq!(after, "! 世界");

        // Degenerate offset landing in the middle of surrogate pair (offset 4) must NOT panic!
        let (before_mid, after_mid, sel_mid) = extract_cursor_window(text, 4, 0, 300, 100);
        assert_eq!(before_mid, "Hi ");
        assert_eq!(after_mid, "🚀 café! 世界");
        assert_eq!(sel_mid, None);

        // Out-of-bounds offset and length must NOT panic!
        let (before_oob, after_oob, sel_oob) = extract_cursor_window(text, 9999, 500, 300, 100);
        assert_eq!(before_oob, text);
        assert_eq!(after_oob, "");
        assert_eq!(sel_oob, None);
    }

    #[test]
    fn electron_chromium_detection_covers_t3_code_and_excludes_native_cocoa() {
        assert!(is_electron_or_chromium_bundle(
            Some("com.t3tools.t3code"),
            Some("T3 Code (Nightly)")
        ));
        assert!(is_electron_or_chromium_bundle(
            Some("com.t3tools.t3code"),
            None
        ));
        assert!(is_electron_or_chromium_bundle(
            None,
            Some("T3 Code (Nightly)")
        ));
        assert!(is_electron_or_chromium_bundle(
            Some("com.todesktop.230313mzl4w4u92"),
            Some("Cursor")
        ));
        assert!(is_electron_or_chromium_bundle(
            Some("com.microsoft.VSCode"),
            Some("Visual Studio Code")
        ));
        assert!(is_electron_or_chromium_bundle(
            Some("com.tinyspeck.slackmacgap"),
            Some("Slack")
        ));
        assert!(is_electron_or_chromium_bundle(
            Some("com.exafunction.windsurf"),
            Some("Windsurf")
        ));

        // Native Cocoa apps do not need AXManualAccessibility.
        assert!(!is_electron_or_chromium_bundle(
            Some("com.apple.TextEdit"),
            Some("TextEdit")
        ));
        assert!(!is_electron_or_chromium_bundle(
            Some("com.apple.mail"),
            Some("Mail")
        ));
        assert!(!is_electron_or_chromium_bundle(
            Some("com.apple.Notes"),
            Some("Notes")
        ));
    }

    #[test]
    fn redacted_context_never_contains_text() {
        let app = FrontmostApp {
            app_name: Some("1Password".into()),
            bundle_id: Some("com.1password.1password".into()),
            pid: 4242,
        };
        let ctx = RawScreenContext::redacted(app, "blocked_bundle_id", 1);
        assert!(ctx.blocked_for_privacy);
        assert_eq!(ctx.privacy_reason.as_deref(), Some("blocked_bundle_id"));
        assert!(ctx.selected_text.is_none());
        assert!(ctx.text_before_cursor.is_none());
        assert!(ctx.text_after_cursor.is_none());
        assert!(ctx.visible_snippets.is_empty());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn live_macos_capture_screen_context_smoke_test() {
        // Strictly read-only local capture smoke test.
        let ctx = capture_screen_context();
        if ctx.blocked_for_privacy {
            assert!(ctx.selected_text.is_none());
            assert!(ctx.text_before_cursor.is_none());
            assert!(ctx.text_after_cursor.is_none());
            assert!(ctx.visible_snippets.is_empty());
        }
        eprintln!(
            "[live macOS capture_screen_context()] app={:?} bundle={:?} pid={} blocked={} snippets={} elapsed_ms={}",
            ctx.app_name,
            ctx.bundle_id,
            ctx.pid,
            ctx.blocked_for_privacy,
            ctx.visible_snippets.len(),
            ctx.capture_elapsed_ms
        );
    }
}
