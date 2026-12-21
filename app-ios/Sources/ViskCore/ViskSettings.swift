import Foundation

public enum ViskConstants {
    public static let appGroupID = "group.com.anders.visk.shared"
    public static let defaultServerURL = "https://visk-server.your-tailnet.ts.net:8843"
    public static let defaultBearerToken = ""
    public static let localServerURL = "http://127.0.0.1:8843"
    public static let urlScheme = "visk"
    public static let startSessionDeepLink = "visk://start-session"
    public static let darwinCommandNotification = "com.anders.visk.cmd"
    public static let darwinStateNotification = "com.anders.visk.state"
}

public enum ViskServerPreset: String, Codable, CaseIterable, Sendable, Identifiable {
    case tailscale = "m1boxTailscale"  // raw value kept so saved settings still decode
    case localDev
    case custom

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .tailscale: return "Visk server (Tailscale)"
        case .localDev: return "Localhost (8843)"
        case .custom: return "Custom URL"
        }
    }

    public var shortChipTitle: String {
        switch self {
        case .tailscale: return "Server · TS"
        case .localDev: return "Localhost"
        case .custom: return "Custom"
        }
    }

    public var defaultURL: String {
        switch self {
        case .tailscale: return ViskConstants.defaultServerURL
        case .localDev: return ViskConstants.localServerURL
        case .custom: return ViskConstants.defaultServerURL
        }
    }
}

public enum KeyboardLanguage: String, Codable, CaseIterable, Sendable, Identifiable {
    case danish = "da-DK"
    case english = "en-US"

    public var id: String { rawValue }

    public var shortCode: String {
        switch self {
        case .danish: return "DA"
        case .english: return "EN"
        }
    }

    public var displayName: String {
        switch self {
        case .danish: return "Dansk (ÆØÅ)"
        case .english: return "English (US)"
        }
    }

    public var spaceTitle: String {
        switch self {
        case .danish: return "mellemrum"
        case .english: return "space"
        }
    }

    public var togglePairTitle: String {
        switch self {
        case .danish: return "DA·EN"
        case .english: return "EN·DA"
        }
    }

    public var toggled: KeyboardLanguage {
        self == .danish ? .english : .danish
    }
}

public enum DictationEngineMode: String, Codable, CaseIterable, Sendable, Identifiable {
    case auto
    case inKeyboardOnly
    case flowSession

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .auto: return "Auto (In-Keyboard + Flow Fallback)"
        case .inKeyboardOnly: return "In-Keyboard Only (Zero Switch)"
        case .flowSession: return "Flow Session (AirPods & Lockdown)"
        }
    }

    public var subtitle: String {
        switch self {
        case .auto:
            return "Captures audio inline with zero app switching; falls back to Flow Session for AirPods HFP or Lockdown Mode."
        case .inKeyboardOnly:
            return "Always captures inline inside the keyboard extension via WebAudio AudioWorklet."
        case .flowSession:
            return "Uses Visk's background AVAudioEngine Flow Session for Bluetooth HFP mics and Lockdown Mode."
        }
    }
}

public struct ViskSettings: Codable, Equatable, Sendable {
    public var serverPreset: ViskServerPreset
    public var serverURL: String
    public var bearerToken: String
    public var language: KeyboardLanguage
    public var engineMode: DictationEngineMode
    public var whisperMode: Bool
    public var preferBuiltInMicInWhisperMode: Bool
    public var hapticsEnabled: Bool
    public var keyClicksEnabled: Bool
    public var autoCapsEnabled: Bool
    public var doubleSpacePeriodEnabled: Bool
    public var autocorrectEnabled: Bool
    public var predictionsEnabled: Bool
    public var flowIdleTimeoutMinutes: Int
    public var lastLatencyMs: Int?
    public var lastServerModel: String?

    public init(
        serverPreset: ViskServerPreset = .tailscale,
        serverURL: String = ViskConstants.defaultServerURL,
        bearerToken: String = ViskConstants.defaultBearerToken,
        language: KeyboardLanguage = .danish,
        engineMode: DictationEngineMode = .auto,
        whisperMode: Bool = false,
        preferBuiltInMicInWhisperMode: Bool = false,
        hapticsEnabled: Bool = true,
        keyClicksEnabled: Bool = true,
        autoCapsEnabled: Bool = true,
        doubleSpacePeriodEnabled: Bool = true,
        autocorrectEnabled: Bool = true,
        predictionsEnabled: Bool = true,
        flowIdleTimeoutMinutes: Int = 10,
        lastLatencyMs: Int? = nil,
        lastServerModel: String? = nil
    ) {
        self.serverPreset = serverPreset
        self.serverURL = serverURL
        self.bearerToken = bearerToken
        self.language = language
        self.engineMode = engineMode
        self.whisperMode = whisperMode
        self.preferBuiltInMicInWhisperMode = preferBuiltInMicInWhisperMode
        self.hapticsEnabled = hapticsEnabled
        self.keyClicksEnabled = keyClicksEnabled
        self.autoCapsEnabled = autoCapsEnabled
        self.doubleSpacePeriodEnabled = doubleSpacePeriodEnabled
        self.autocorrectEnabled = autocorrectEnabled
        self.predictionsEnabled = predictionsEnabled
        self.flowIdleTimeoutMinutes = flowIdleTimeoutMinutes
        self.lastLatencyMs = lastLatencyMs
        self.lastServerModel = lastServerModel
    }

    private enum CodingKeys: String, CodingKey {
        case serverPreset, serverURL, bearerToken, language, engineMode, whisperMode, preferBuiltInMicInWhisperMode
        case hapticsEnabled, keyClicksEnabled, autoCapsEnabled, doubleSpacePeriodEnabled
        case autocorrectEnabled, predictionsEnabled
        case flowIdleTimeoutMinutes, lastLatencyMs, lastServerModel
    }

    /// Backward-compatible decoder so existing persisted settings on physical devices seamlessly adopt new Whisper Mode defaults.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.serverPreset = try c.decodeIfPresent(ViskServerPreset.self, forKey: .serverPreset) ?? .tailscale
        self.serverURL = try c.decodeIfPresent(String.self, forKey: .serverURL) ?? ViskConstants.defaultServerURL
        self.bearerToken = try c.decodeIfPresent(String.self, forKey: .bearerToken) ?? ViskConstants.defaultBearerToken
        self.language = try c.decodeIfPresent(KeyboardLanguage.self, forKey: .language) ?? .danish
        self.engineMode = try c.decodeIfPresent(DictationEngineMode.self, forKey: .engineMode) ?? .auto
        self.whisperMode = try c.decodeIfPresent(Bool.self, forKey: .whisperMode) ?? false
        self.preferBuiltInMicInWhisperMode = try c.decodeIfPresent(Bool.self, forKey: .preferBuiltInMicInWhisperMode) ?? false
        self.hapticsEnabled = try c.decodeIfPresent(Bool.self, forKey: .hapticsEnabled) ?? true
        self.keyClicksEnabled = try c.decodeIfPresent(Bool.self, forKey: .keyClicksEnabled) ?? true
        self.autoCapsEnabled = try c.decodeIfPresent(Bool.self, forKey: .autoCapsEnabled) ?? true
        self.doubleSpacePeriodEnabled = try c.decodeIfPresent(Bool.self, forKey: .doubleSpacePeriodEnabled) ?? true
        self.autocorrectEnabled = try c.decodeIfPresent(Bool.self, forKey: .autocorrectEnabled) ?? true
        self.predictionsEnabled = try c.decodeIfPresent(Bool.self, forKey: .predictionsEnabled) ?? true
        self.flowIdleTimeoutMinutes = try c.decodeIfPresent(Int.self, forKey: .flowIdleTimeoutMinutes) ?? 10
        self.lastLatencyMs = try c.decodeIfPresent(Int.self, forKey: .lastLatencyMs)
        self.lastServerModel = try c.decodeIfPresent(String.self, forKey: .lastServerModel)
    }

    public var trimmedBearerToken: String {
        bearerToken.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public var normalizedBaseURL: URL? {
        var trimmed = serverURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        if trimmed.lowercased().hasPrefix("wss://") {
            trimmed = "https://" + trimmed.dropFirst(6)
        } else if trimmed.lowercased().hasPrefix("ws://") {
            trimmed = "http://" + trimmed.dropFirst(5)
        } else if !trimmed.lowercased().hasPrefix("http://") && !trimmed.lowercased().hasPrefix("https://") {
            trimmed = "https://\(trimmed)"
        }
        while trimmed.hasSuffix("/") {
            trimmed.removeLast()
        }
        return URL(string: trimmed)
    }

    public var webSocketStreamURL: URL? {
        guard let base = normalizedBaseURL,
              var components = URLComponents(url: base, resolvingAgainstBaseURL: false) else {
            return nil
        }
        components.scheme = (components.scheme?.lowercased() == "http") ? "ws" : "wss"
        let basePath = components.path.hasSuffix("/") ? String(components.path.dropLast()) : components.path
        components.path = "\(basePath)/v1/stream"
        return components.url
    }

    public var httpTranscriptionsURL: URL? {
        guard let base = normalizedBaseURL else { return nil }
        return base.appendingPathComponent("v1/audio/transcriptions")
    }

    public var healthURL: URL? {
        guard let base = normalizedBaseURL else { return nil }
        return base.appendingPathComponent("health")
    }

    public var shortHostLabel: String {
        guard let host = normalizedBaseURL?.host else { return "server" }
        return host
    }
}

public final class ViskSettingsStore: @unchecked Sendable {
    public static let shared = ViskSettingsStore()

    private let defaultsKey = "visk.settings.v1"
    private let whisperModeDefaultsKey = "visk.settings.whisperMode.v1"
    private let lock = NSLock()
    private let defaults: UserDefaults
    private let settingsFileURL: URL?

    private init() {
        self.defaults = UserDefaults(suiteName: ViskConstants.appGroupID) ?? .standard
        self.settingsFileURL = FileManager.default
            .containerURL(forSecurityApplicationGroupIdentifier: ViskConstants.appGroupID)?
            .appendingPathComponent("visk_settings.json")
    }

    public func load() -> ViskSettings {
        lock.lock()
        defer { lock.unlock() }
        if let url = settingsFileURL,
           let data = try? Data(contentsOf: url),
           let decoded = try? JSONDecoder().decode(ViskSettings.self, from: data) {
            return decoded
        }
        if let data = defaults.data(forKey: defaultsKey),
           let decoded = try? JSONDecoder().decode(ViskSettings.self, from: data) {
            return decoded
        }
        var fallback = ViskSettings()
        if defaults.object(forKey: whisperModeDefaultsKey) != nil {
            fallback.whisperMode = defaults.bool(forKey: whisperModeDefaultsKey)
        }
        return fallback
    }

    public func save(_ settings: ViskSettings) {
        lock.lock()
        defer { lock.unlock() }
        defaults.set(settings.whisperMode, forKey: whisperModeDefaultsKey)
        guard let data = try? JSONEncoder().encode(settings) else { return }
        if let url = settingsFileURL {
            try? data.write(to: url, options: .atomic)
        }
        defaults.set(data, forKey: defaultsKey)
    }

    public var whisperMode: Bool {
        get { load().whisperMode }
        set { _ = update { $0.whisperMode = newValue } }
    }

    @discardableResult
    public func update(_ mutate: (inout ViskSettings) -> Void) -> ViskSettings {
        var current = load()
        mutate(&current)
        save(current)
        return current
    }
}
