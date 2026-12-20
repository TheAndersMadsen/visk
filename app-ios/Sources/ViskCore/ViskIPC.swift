import Foundation

public enum ViskIPCCommandKind: String, Codable, Sendable {
    case startDictation
    case stopDictation
    case cancelDictation
    case stopSession
    case ping
}

public struct ViskIPCCommand: Codable, Equatable, Sendable {
    public var id: String
    public var kind: ViskIPCCommandKind
    public var languageCode: String
    public var contextBefore: String?
    public var whisperMode: Bool?
    public var timestamp: TimeInterval

    public init(
        id: String = UUID().uuidString,
        kind: ViskIPCCommandKind,
        languageCode: String = KeyboardLanguage.danish.rawValue,
        contextBefore: String? = nil,
        whisperMode: Bool? = nil,
        timestamp: TimeInterval = Date().timeIntervalSince1970
    ) {
        self.id = id
        self.kind = kind
        self.languageCode = languageCode
        self.contextBefore = contextBefore
        self.whisperMode = whisperMode
        self.timestamp = timestamp
    }
}

public enum ViskDictationPhase: String, Codable, Sendable, Equatable {
    case idle
    case warming
    case listening
    case processing
    case completed
    case error
}

public struct ViskIPCState: Codable, Equatable, Sendable {
    public var sessionActive: Bool
    public var sessionHeartbeatAt: TimeInterval
    public var phase: ViskDictationPhase
    public var sequenceID: String
    public var rmsLevel: Float
    public var elapsedSeconds: Double
    public var partialText: String
    public var finalText: String?
    public var rawText: String?
    public var asrMs: Int?
    public var totalMs: Int?
    public var errorMessage: String?
    public var updatedAt: TimeInterval

    public init(
        sessionActive: Bool = false,
        sessionHeartbeatAt: TimeInterval = 0,
        phase: ViskDictationPhase = .idle,
        sequenceID: String = "",
        rmsLevel: Float = 0,
        elapsedSeconds: Double = 0,
        partialText: String = "",
        finalText: String? = nil,
        rawText: String? = nil,
        asrMs: Int? = nil,
        totalMs: Int? = nil,
        errorMessage: String? = nil,
        updatedAt: TimeInterval = Date().timeIntervalSince1970
    ) {
        self.sessionActive = sessionActive
        self.sessionHeartbeatAt = sessionHeartbeatAt
        self.phase = phase
        self.sequenceID = sequenceID
        self.rmsLevel = rmsLevel
        self.elapsedSeconds = elapsedSeconds
        self.partialText = partialText
        self.finalText = finalText
        self.rawText = rawText
        self.asrMs = asrMs
        self.totalMs = totalMs
        self.errorMessage = errorMessage
        self.updatedAt = updatedAt
    }

    public func isSessionWarm(maxAgeSeconds: TimeInterval = 12.0, now: TimeInterval = Date().timeIntervalSince1970) -> Bool {
        guard sessionActive, sessionHeartbeatAt > 0 else { return false }
        let age = now - sessionHeartbeatAt
        return age <= maxAgeSeconds && age >= -5.0
    }
}

public final class ViskIPC: @unchecked Sendable {
    public static let shared = ViskIPC()

    private let lock = NSLock()
    private let defaults: UserDefaults
    private let containerURL: URL?
    private let commandKey = "visk.ipc.command.v1"
    private let stateKey = "visk.ipc.state.v1"

    public var isAppGroupAvailable: Bool { containerURL != nil }

    private init() {
        self.defaults = UserDefaults(suiteName: ViskConstants.appGroupID) ?? .standard
        self.containerURL = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: ViskConstants.appGroupID)
    }

    private var commandFileURL: URL? {
        containerURL?.appendingPathComponent("visk_ipc_cmd.json")
    }

    private var stateFileURL: URL? {
        containerURL?.appendingPathComponent("visk_ipc_state.json")
    }

    private func atomicWrite(_ data: Data, to url: URL) {
        do {
            try data.write(to: url, options: .atomic)
        } catch {
            // Ensure container directory exists if first launch races container setup, then retry once.
            try? FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try? data.write(to: url, options: .atomic)
        }
    }

    public func sendCommand(_ command: ViskIPCCommand) {
        lock.lock()
        if let data = try? JSONEncoder().encode(command) {
            if let url = commandFileURL {
                atomicWrite(data, to: url)
            }
            defaults.set(data, forKey: commandKey)
        }
        lock.unlock()
        postDarwinNotification(ViskConstants.darwinCommandNotification)
    }

    public func readCommand() -> ViskIPCCommand? {
        lock.lock()
        defer { lock.unlock() }
        if let url = commandFileURL,
           let data = try? Data(contentsOf: url),
           let cmd = try? JSONDecoder().decode(ViskIPCCommand.self, from: data) {
            return cmd
        }
        if let data = defaults.data(forKey: commandKey),
           let cmd = try? JSONDecoder().decode(ViskIPCCommand.self, from: data) {
            return cmd
        }
        return nil
    }

    public func publishState(_ state: ViskIPCState, notify: Bool = true) {
        lock.lock()
        if let data = try? JSONEncoder().encode(state) {
            if let url = stateFileURL {
                atomicWrite(data, to: url)
            }
            defaults.set(data, forKey: stateKey)
        }
        lock.unlock()
        if notify {
            postDarwinNotification(ViskConstants.darwinStateNotification)
        }
    }

    public func readState() -> ViskIPCState {
        lock.lock()
        defer { lock.unlock() }
        if let url = stateFileURL,
           let data = try? Data(contentsOf: url),
           let state = try? JSONDecoder().decode(ViskIPCState.self, from: data) {
            return state
        }
        if let data = defaults.data(forKey: stateKey),
           let state = try? JSONDecoder().decode(ViskIPCState.self, from: data) {
            return state
        }
        return ViskIPCState()
    }

    public func postDarwinNotification(_ name: String) {
        let center = CFNotificationCenterGetDarwinNotifyCenter()
        CFNotificationCenterPostNotification(
            center,
            CFNotificationName(name as CFString),
            nil,
            nil,
            true
        )
    }
}

public final class ViskDarwinObserver: @unchecked Sendable {
    private let name: String
    private let callback: @Sendable () -> Void
    private let lock = NSLock()
    private var isRegistered = false

    public init(name: String, callback: @escaping @Sendable () -> Void) {
        self.name = name
        self.callback = callback
        register()
    }

    deinit {
        unregister()
    }

    private func register() {
        lock.lock()
        guard !isRegistered else {
            lock.unlock()
            return
        }
        isRegistered = true
        lock.unlock()

        let center = CFNotificationCenterGetDarwinNotifyCenter()
        let observerPtr = Unmanaged.passUnretained(self).toOpaque()
        CFNotificationCenterAddObserver(
            center,
            observerPtr,
            { _, observer, _, _, _ in
                guard let observer else { return }
                let instance = Unmanaged<ViskDarwinObserver>.fromOpaque(observer).takeUnretainedValue()
                instance.callback()
            },
            name as CFString,
            nil,
            .deliverImmediately
        )
    }

    public func unregister() {
        lock.lock()
        guard isRegistered else {
            lock.unlock()
            return
        }
        isRegistered = false
        lock.unlock()

        let center = CFNotificationCenterGetDarwinNotifyCenter()
        let observerPtr = Unmanaged.passUnretained(self).toOpaque()
        CFNotificationCenterRemoveObserver(
            center,
            observerPtr,
            CFNotificationName(name as CFString),
            nil
        )
    }
}
