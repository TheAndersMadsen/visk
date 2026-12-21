import SwiftUI
import UIKit
import ViskCore

enum QALaunchMode: String {
    case darkDanish = "dark-danish"
    case lightDanish = "light-danish"
    case darkEnglish = "dark-english"
    case darkDictating = "dark-dictating"
    case darkDanish123 = "dark-danish-123"
    case companion = "companion"
    case duoFoldedPort = "duo-folded-port"
    case duoUnfoldedLand = "duo-unfolded-land"
    case duoUnfoldedPort = "duo-unfolded-port"
    case duoFoldedLand = "duo-folded-land"
    case duoAppDualpane = "duo-app-dualpane"
    case tryKeyboard = "try"

    static func fromProcessArguments() -> QALaunchMode? {
        let args = ProcessInfo.processInfo.arguments
        guard let idx = args.firstIndex(of: "--qa-mode"), idx + 1 < args.count else {
            return nil
        }
        return QALaunchMode(rawValue: args[idx + 1])
    }
}

struct ContentView: View {
    var qaMode: QALaunchMode?

    @State private var settings = ViskSettingsStore.shared.load()
    @State private var selectedTab = 0
    @State private var studioDark = true
    @State private var studioLanguage: KeyboardLanguage = .danish
    @State private var studioPage: KeyboardPage = .letters
    @State private var isDictatingDemo = false
    @State private var studioReturnKeyType: UIReturnKeyType = .send

    private var flowManager: FlowAudioSessionManager { .shared }

    var body: some View {
        Group {
            if let qaMode {
                qaScene(for: qaMode)
            } else {
                // Native iOS 27.1 adaptive TabView: vertical 84 pt side bar on closed outer display & open landscape, horizontal in open portrait!
                TabView(selection: $selectedTab) {
                    Tab("Setup", systemImage: "slider.horizontal.3", value: 0) {
                        NavigationStack {
                            ZStack {
                                companionBackdrop
                                SetupView(settings: $settings, flowManager: flowManager)
                            }
                            .navigationTitle("Visk")
                            .navigationBarTitleDisplayMode(.inline)
                        }
                    }

                    Tab("Studio", systemImage: "keyboard", value: 1) {
                        KeyboardStudioView(
                            settings: $settings,
                            studioDark: $studioDark,
                            studioLanguage: $studioLanguage,
                            studioPage: $studioPage,
                            isDictatingDemo: $isDictatingDemo,
                            studioReturnKeyType: studioReturnKeyType,
                            pureStockCanvas: false,
                            cleanQAFrame: false
                        )
                    }

                    Tab("Try", systemImage: "character.cursor.ibeam", value: 2) {
                        KeyboardPlaygroundView()
                    }
                }
                .tabViewStyle(.sidebarAdaptable)
                .tint(Color(red: 1.0, green: 0.69, blue: 0.18))
            }
        }
        .onAppear {
            configureInitialStateForQA()
        }
    }

    @ViewBuilder
    private func qaScene(for mode: QALaunchMode) -> some View {
        switch mode {
        case .companion, .duoAppDualpane:
            TabView(selection: $selectedTab) {
                Tab("Setup", systemImage: "slider.horizontal.3", value: 0) {
                    NavigationStack {
                        ZStack {
                            companionBackdrop
                            SetupView(settings: $settings, flowManager: flowManager, isQAPreview: true)
                        }
                        .navigationTitle("Visk")
                        .navigationBarTitleDisplayMode(.inline)
                    }
                }
                Tab("Studio", systemImage: "keyboard", value: 1) {
                    KeyboardStudioView(
                        settings: $settings,
                        studioDark: $studioDark,
                        studioLanguage: $studioLanguage,
                        studioPage: $studioPage,
                        isDictatingDemo: $isDictatingDemo,
                        studioReturnKeyType: studioReturnKeyType,
                        pureStockCanvas: false,
                        cleanQAFrame: false
                    )
                }
                Tab("Try", systemImage: "character.cursor.ibeam", value: 2) {
                    KeyboardPlaygroundView()
                }
            }
            .tabViewStyle(.sidebarAdaptable)
            .tint(Color(red: 1.0, green: 0.69, blue: 0.18))
            .preferredColorScheme(.dark)

        case .darkDanish, .lightDanish, .darkEnglish, .darkDanish123,
             .duoFoldedPort, .duoUnfoldedLand, .duoUnfoldedPort, .duoFoldedLand:
            KeyboardStudioView(
                settings: $settings,
                studioDark: $studioDark,
                studioLanguage: $studioLanguage,
                studioPage: $studioPage,
                isDictatingDemo: $isDictatingDemo,
                studioReturnKeyType: studioReturnKeyType,
                pureStockCanvas: true,
                cleanQAFrame: true
            )

        case .tryKeyboard:
            KeyboardPlaygroundView(autoFocusMessage: true)

        case .darkDictating:
            KeyboardStudioView(
                settings: $settings,
                studioDark: $studioDark,
                studioLanguage: $studioLanguage,
                studioPage: $studioPage,
                isDictatingDemo: $isDictatingDemo,
                studioReturnKeyType: studioReturnKeyType,
                pureStockCanvas: false,
                cleanQAFrame: true
            )
        }
    }

    private var companionBackdrop: some View {
        ZStack {
            LinearGradient(
                colors: [
                    Color(red: 0.05, green: 0.055, blue: 0.08),
                    Color(red: 0.08, green: 0.085, blue: 0.12),
                    Color(red: 0.05, green: 0.05, blue: 0.07)
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            Circle()
                .fill(Color(red: 1.0, green: 0.65, blue: 0.18).opacity(0.14))
                .frame(width: 320, height: 320)
                .blur(radius: 90)
                .offset(x: -110, y: -220)
            Circle()
                .fill(Color(red: 1.0, green: 0.37, blue: 0.27).opacity(0.10))
                .frame(width: 280, height: 280)
                .blur(radius: 90)
                .offset(x: 130, y: 200)
        }
        .ignoresSafeArea()
    }

    private func configureInitialStateForQA() {
        guard let qaMode else {
            studioLanguage = settings.language
            return
        }
        switch qaMode {
        case .darkDanish, .duoFoldedPort, .duoUnfoldedLand, .duoUnfoldedPort, .duoFoldedLand:
            studioDark = true
            studioLanguage = .danish
            studioPage = .letters
            studioReturnKeyType = .default
            isDictatingDemo = false
        case .lightDanish:
            studioDark = false
            studioLanguage = .danish
            studioPage = .letters
            studioReturnKeyType = .default
            isDictatingDemo = false
        case .darkEnglish:
            studioDark = true
            studioLanguage = .english
            studioPage = .letters
            studioReturnKeyType = .send
            isDictatingDemo = false
        case .darkDanish123:
            studioDark = true
            studioLanguage = .danish
            studioPage = .numbers
            studioReturnKeyType = .default
            isDictatingDemo = false
        case .darkDictating:
            studioDark = true
            studioLanguage = .danish
            studioPage = .letters
            studioReturnKeyType = .send
            isDictatingDemo = true
        case .companion, .duoAppDualpane:
            selectedTab = 0
        case .tryKeyboard:
            break
        }
    }
}
