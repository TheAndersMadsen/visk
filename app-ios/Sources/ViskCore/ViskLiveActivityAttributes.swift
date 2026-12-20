import Foundation

#if canImport(ActivityKit)
import ActivityKit

public enum ViskLivePhase: String, Codable, Hashable, Sendable {
    case ready
    case listening
    case processing

    public var label: String {
        switch self {
        case .ready: return "Ready"
        case .listening: return "Listening"
        case .processing: return "Transcribing"
        }
    }
}

public struct ViskFlowAttributes: ActivityAttributes, Sendable {
    public struct ContentState: Codable, Hashable, Sendable {
        public var phase: ViskLivePhase
        public var rmsLevel: Float
        public var partialPreview: String
        public var elapsedSeconds: Int
        public var languageBadge: String

        public init(
            phase: ViskLivePhase = .ready,
            rmsLevel: Float = 0,
            partialPreview: String = "",
            elapsedSeconds: Int = 0,
            languageBadge: String = "DA"
        ) {
            self.phase = phase
            self.rmsLevel = rmsLevel
            self.partialPreview = partialPreview
            self.elapsedSeconds = elapsedSeconds
            self.languageBadge = languageBadge
        }
    }

    public var sessionStartedAt: Date
    public var serverLabel: String

    public init(sessionStartedAt: Date = Date(), serverLabel: String = "server") {
        self.sessionStartedAt = sessionStartedAt
        self.serverLabel = serverLabel
    }
}
#endif

#if canImport(AppIntents)
import AppIntents

@available(iOS 17.0, *)
public struct StopViskFlowSessionIntent: LiveActivityIntent {
    public static let title: LocalizedStringResource = "Stop Visk Flow Session"
    public static let description = IntentDescription("Ends the active Visk background audio Flow Session.")

    public init() {}

    public func perform() async throws -> some IntentResult {
        ViskIPC.shared.sendCommand(ViskIPCCommand(kind: .stopSession))
        return .result()
    }
}
#endif
