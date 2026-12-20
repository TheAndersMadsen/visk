import SwiftUI
import ViskCore

@main
struct ViskApp: App {
    private let qaMode = QALaunchMode.fromProcessArguments()

    var body: some Scene {
        WindowGroup {
            ContentView(qaMode: qaMode)
                .onOpenURL { url in
                    handleDeepLink(url)
                }
        }
    }

    private func handleDeepLink(_ url: URL) {
        guard url.scheme?.lowercased() == ViskConstants.urlScheme else { return }
        if url.host?.lowercased() == "start-session" {
            Task { @MainActor in
                await FlowAudioSessionManager.shared.startFlowSession(autoStartDictation: true)
            }
        }
    }
}
