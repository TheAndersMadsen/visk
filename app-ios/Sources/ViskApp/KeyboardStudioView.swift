import SwiftUI
import UIKit
import ViskCore

/// Thin UIViewRepresentable wrapping the EXACT pure UIKit ViskKeyboardView used inside ViskKeyboard.appex!
struct EmbeddedViskKeyboardRepresentable: UIViewRepresentable {
    @Binding var text: String
    @Binding var language: KeyboardLanguage
    @Binding var page: KeyboardPage
    var isDark: Bool
    var isDictatingDemo: Bool
    var demoPartialText: String
    var demoElapsedSeconds: Int
    var returnKeyType: UIReturnKeyType
    var predictions: [ViskSuggestion]
    var settings: ViskSettings
    var onToggleDictation: () -> Void
    var onTextChanged: () -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeUIView(context: Context) -> ViskKeyboardView {
        let view = ViskKeyboardView()
        view.showsOwnGlassBackdrop = true
        view.delegate = context.coordinator
        applyState(to: view)
        return view
    }

    func updateUIView(_ uiView: ViskKeyboardView, context: Context) {
        context.coordinator.parent = self
        applyState(to: uiView)
    }

    private func applyState(to view: ViskKeyboardView) {
        view.appearanceOverride = isDark
        view.hapticsEnabled = settings.hapticsEnabled
        view.keyClicksEnabled = settings.keyClicksEnabled
        view.whisperModeEnabled = settings.whisperMode
        view.returnKeyType = returnKeyType
        view.suggestions = predictions

        if view.language != language {
            view.setLanguage(language)
        }
        if view.page != page {
            view.setPage(page)
        }

        if isDictatingDemo {
            view.setTopBarMode(
                .listening(
                    partialText: demoPartialText,
                    elapsedSeconds: demoElapsedSeconds,
                    isProcessing: false,
                    demoWave: true
                ),
                animated: false
            )
        } else {
            view.setTopBarMode(.idle(predictions: predictions), animated: false)
        }
    }

    @MainActor
    final class Coordinator: NSObject, ViskKeyboardViewDelegate {
        var parent: EmbeddedViskKeyboardRepresentable
        private var lastSpaceTap: CFAbsoluteTime = 0

        init(parent: EmbeddedViskKeyboardRepresentable) {
            self.parent = parent
        }

        func keyboardViewDidInsertText(_ text: String) {
            lastSpaceTap = 0
            parent.text.append(text)
            parent.onTextChanged()
        }

        func keyboardViewDidDeleteBackward(deleteWord: Bool) {
            lastSpaceTap = 0
            guard !parent.text.isEmpty else { return }
            if !deleteWord {
                parent.text.removeLast()
            } else {
                while parent.text.last?.isWhitespace == true {
                    parent.text.removeLast()
                }
                while let last = parent.text.last, !last.isWhitespace {
                    parent.text.removeLast()
                }
            }
            parent.onTextChanged()
        }

        func keyboardViewDidPressSpace() {
            let now = CFAbsoluteTimeGetCurrent()
            if parent.settings.doubleSpacePeriodEnabled,
               (now - lastSpaceTap) < 3.0,
               parent.text.hasSuffix(" "),
               parent.text.count >= 2 {
                let prev = parent.text[parent.text.index(parent.text.endIndex, offsetBy: -2)]
                if prev.isLetter || prev.isNumber {
                    parent.text.removeLast()
                    parent.text.append(". ")
                    lastSpaceTap = 0
                    parent.onTextChanged()
                    return
                }
            }
            parent.text.append(" ")
            lastSpaceTap = now
            parent.onTextChanged()
        }

        func keyboardViewDidPressPrimaryAction() {
            parent.text.append("\n")
            parent.onTextChanged()
        }

        func keyboardViewDidPressGlobe() {
            parent.language = parent.language.toggled
            parent.onTextChanged()
        }

        func keyboardViewDidMoveCursor(byCharacterOffset offset: Int) {}

        func keyboardViewDidRequestStartDictation() {
            parent.onToggleDictation()
        }

        func keyboardViewDidRequestFinishDictation() {
            if parent.isDictatingDemo && !parent.demoPartialText.isEmpty {
                if !parent.text.isEmpty && !parent.text.hasSuffix(" ") {
                    parent.text.append(" ")
                }
                parent.text.append(parent.demoPartialText)
                parent.onTextChanged()
            }
            parent.onToggleDictation()
        }

        func keyboardViewDidRequestCancelDictation() {
            parent.onToggleDictation()
        }

        func keyboardViewDidRequestToggleRaw() {}
        func keyboardViewDidRequestUndoDictation() {}

        func keyboardViewDidTapSuggestion(_ suggestion: ViskSuggestion) {
            let word = suggestion.text
            let partialLen = ViskTypingAssistant.trailingWord(in: parent.text).count
            if partialLen > 0 {
                parent.text.removeLast(min(partialLen, parent.text.count))
                parent.text.append(word + " ")
            } else {
                if !parent.text.isEmpty && !parent.text.hasSuffix(" ") {
                    parent.text.append(" ")
                }
                parent.text.append(word + " ")
            }
            parent.onTextChanged()
        }
    }
}

/// Adaptive Multi-Mode Keyboard Studio embedding the EXACT pure UIKit ViskKeyboardView across all iPhone Duo poses!
struct KeyboardStudioView: View {
    @Binding var settings: ViskSettings
    @Binding var studioDark: Bool
    @Binding var studioLanguage: KeyboardLanguage
    @Binding var studioPage: KeyboardPage
    @Binding var isDictatingDemo: Bool
    var studioReturnKeyType: UIReturnKeyType = .default
    var pureStockCanvas: Bool = false
    var cleanQAFrame: Bool = false

    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.verticalSizeClass) private var verticalSizeClass

    @State private var composerText: String = ""
    @State private var predictions: [ViskSuggestion] = ["Det", "Jeg", "Men"]
    @State private var demoPartialText: String = "Vi skal deploye til staging før mødet"
    @State private var assistant = ViskTypingAssistant()

    var body: some View {
        GeometryReader { geo in
            // Full edge-to-edge width (including trailing bar region when pure stock calibration or bottom keyboard dock!)
            let fullWidth = geo.size.width + geo.safeAreaInsets.leading + geo.safeAreaInsets.trailing
            let uiHClass: UIUserInterfaceSizeClass = (horizontalSizeClass == .regular) ? .regular : .compact
            let uiVClass: UIUserInterfaceSizeClass = (verticalSizeClass == .compact) ? .compact : .regular
            let metrics = ViskKeyboardMetrics.resolve(
                width: fullWidth,
                horizontalSizeClass: uiHClass,
                verticalSizeClass: uiVClass,
                isHostedInExtension: false
            )
            let isShortHeight = (geo.size.height < 520 || metrics.mode == .compactLandscape)

            ZStack(alignment: .bottom) {
                canvasBackground

                VStack(spacing: 0) {
                    if pureStockCanvas {
                        HStack {
                            RoundedRectangle(cornerRadius: 1)
                                .fill(Color(red: 0.25, green: 0.45, blue: 1.0))
                                .frame(width: 2.2, height: 24)
                                .padding(.leading, 20)
                                .padding(.top, 16)
                            Spacer()
                        }
                        Spacer()
                    } else {
                        if !cleanQAFrame {
                            studioControlStrip
                                .padding(.horizontal, 14)
                                .padding(.top, 8)
                                .padding(.bottom, 6)
                        }

                        if !isShortHeight {
                            conversationCanvas
                                .frame(maxWidth: .infinity, maxHeight: .infinity)
                        } else {
                            Spacer(minLength: 4)
                        }

                        composerInputBar
                            .padding(.horizontal, 14)
                            .padding(.bottom, 10)
                    }

                    // EXACT Pure UIKit ViskKeyboardView dynamically sized by ViskKeyboardMetrics across ALL Duo poses!
                    EmbeddedViskKeyboardRepresentable(
                        text: $composerText,
                        language: $studioLanguage,
                        page: $studioPage,
                        isDark: studioDark,
                        isDictatingDemo: isDictatingDemo,
                        demoPartialText: demoPartialText,
                        demoElapsedSeconds: 4,
                        returnKeyType: studioReturnKeyType,
                        predictions: predictions,
                        settings: settings,
                        onToggleDictation: {
                            withAnimation(.easeInOut(duration: 0.16)) {
                                isDictatingDemo.toggle()
                            }
                        },
                        onTextChanged: {
                            refreshPredictions()
                        }
                    )
                    .frame(height: metrics.totalHeight)
                    .frame(maxWidth: .infinity)
                }
                .ignoresSafeArea(edges: [.bottom, .leading, .trailing])
            }
        }
        .preferredColorScheme(studioDark ? .dark : .light)
        .onAppear {
            if !pureStockCanvas && composerText.isEmpty {
                if isDictatingDemo {
                    composerText = "Hej team, "
                } else {
                    composerText = studioLanguage == .danish
                        ? "Hej! Skal vi lige deploye den nye build til staging?"
                        : "Shipping the new keyboard build to TestFlight tonight."
                }
            }
            refreshPredictions()
        }
        .onChange(of: studioLanguage) { _, _ in
            refreshPredictions()
        }
    }

    private func refreshPredictions() {
        predictions = assistant.state(
            contextBefore: composerText,
            contextAfter: nil,
            layout: studioLanguage,
            shiftState: .lower,
            allowsAutocorrect: settings.autocorrectEnabled,
            allowsPredictions: settings.predictionsEnabled
        ).suggestions
    }

    @ViewBuilder
    private var canvasBackground: some View {
        if pureStockCanvas {
            (studioDark ? Color.black : Color.white)
                .ignoresSafeArea()
        } else {
            (studioDark ? Color.black : Color(red: 0.96, green: 0.965, blue: 0.98))
                .ignoresSafeArea()
        }
    }

    private var studioControlStrip: some View {
        HStack(spacing: 8) {
            studioChip(title: studioDark ? "Dark" : "Light", icon: studioDark ? "moon.fill" : "sun.max.fill", active: true) {
                studioDark.toggle()
            }
            studioChip(title: studioLanguage == .danish ? "DA (ÆØÅ)" : "EN (US)", icon: "globe", active: true) {
                studioLanguage = studioLanguage.toggled
            }
            studioChip(title: studioPage == .letters ? "ABC" : "123", icon: "number", active: studioPage != .letters) {
                studioPage = (studioPage == .letters) ? .numbers : .letters
            }
            studioChip(title: isDictatingDemo ? "Listening" : "Mic Demo", icon: "waveform", active: isDictatingDemo) {
                withAnimation(.easeInOut(duration: 0.16)) {
                    isDictatingDemo.toggle()
                }
            }
        }
    }

    private func studioChip(title: String, icon: String, active: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: icon)
                    .font(.caption2.weight(.semibold))
                Text(title)
                    .font(.caption2.weight(.semibold))
                    .lineLimit(1)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(
                active
                    ? Color(red: 1.0, green: 0.69, blue: 0.18).opacity(studioDark ? 0.24 : 0.28)
                    : Color.primary.opacity(0.08),
                in: Capsule()
            )
            .foregroundStyle(active ? (studioDark ? Color(red: 1.0, green: 0.72, blue: 0.24) : Color(red: 0.75, green: 0.36, blue: 0.0)) : .secondary)
        }
        .buttonStyle(.plain)
    }

    private var conversationCanvas: some View {
        VStack(spacing: 12) {
            Spacer(minLength: 8)

            VStack(spacing: 10) {
                chatBubble(
                    text: studioLanguage == .danish
                        ? "Kører streaming-serveren over Tailscale nu?"
                        : "Is the Whisper stream running on the server?",
                    isOutgoing: false
                )
                chatBubble(
                    text: studioLanguage == .danish
                        ? "Ja! 16 kHz PCM direkte fra tastaturet, nul app-skift og ~240 ms latency."
                        : "Yes! 16 kHz PCM directly from the keyboard, zero app switching.",
                    isOutgoing: true
                )
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 8)
        }
    }

    private func chatBubble(text: String, isOutgoing: Bool) -> some View {
        HStack {
            if isOutgoing { Spacer(minLength: 48) }
            Text(text)
                .font(.subheadline)
                .foregroundStyle(isOutgoing ? .white : .primary)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(
                    isOutgoing
                        ? AnyShapeStyle(Color(red: 0.0, green: 0.478, blue: 1.0))
                        : AnyShapeStyle(studioDark ? Color(white: 0.16) : Color.white),
                    in: RoundedRectangle(cornerRadius: 18, style: .continuous)
                )
            if !isOutgoing { Spacer(minLength: 48) }
        }
    }

    private var composerInputBar: some View {
        HStack(spacing: 10) {
            HStack(spacing: 4) {
                Text(composerText.isEmpty ? (studioLanguage == .danish ? "Skriv eller diktér…" : "Type or dictate…") : composerText)
                    .font(.body)
                    .foregroundStyle(composerText.isEmpty ? .secondary : .primary)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)

                RoundedRectangle(cornerRadius: 1)
                    .fill(isDictatingDemo ? Color(red: 1.0, green: 0.69, blue: 0.18) : Color(red: 0.0, green: 0.478, blue: 1.0))
                    .frame(width: 2, height: 19)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(
                studioDark ? Color(white: 0.14) : Color.white,
                in: RoundedRectangle(cornerRadius: 20, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 20, style: .continuous)
                    .strokeBorder(
                        isDictatingDemo
                            ? Color(red: 1.0, green: 0.69, blue: 0.18).opacity(0.65)
                            : Color.primary.opacity(0.14),
                        lineWidth: isDictatingDemo ? 1.0 : 0.5
                    )
            )
        }
    }
}
