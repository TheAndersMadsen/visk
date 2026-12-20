import AppIntents
import ViskCore

/// Action Button & Control Center App Intent to warm up Visk's background Flow Session
@available(iOS 18.0, *)
public struct StartViskFlowSessionIntent: AudioRecordingIntent {
    public static let title: LocalizedStringResource = "Start Visk Dictation Flow"
    public static let description = IntentDescription("Warms Visk's background audio Flow Session for AirPods and zero-switch keyboard dictation.")

    public init() {}

    @MainActor
    public func perform() async throws -> some IntentResult {
        await FlowAudioSessionManager.shared.startFlowSession(autoStartDictation: false)
        return .result()
    }
}

@available(iOS 18.0, *)
public struct ViskAppShortcuts: AppShortcutsProvider {
    public static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: StartViskFlowSessionIntent(),
            phrases: [
                "Start \(.applicationName) Flow",
                "Warm \(.applicationName) Flow",
                "Start \(.applicationName) dictation"
            ],
            shortTitle: "Visk Flow",
            systemImageName: "mic.fill"
        )
    }
}
