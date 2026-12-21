import AVFoundation
import SwiftUI
import UIKit
import ViskCore

private extension Color {
    static let viskAmber = Color(red: 1.00, green: 0.690, blue: 0.180)
    static let viskCoral = Color(red: 1.00, green: 0.369, blue: 0.271)
}

/// Matte Obsidian + Amber->Coral 9x9 LED Matrix V-Mark Logo
struct ViskMatrixLogoView: View {
    var size: CGFloat = 56

    private static let litCoords: Set<Int> = [
        1 * 9 + 1, 1 * 9 + 7,
        2 * 9 + 1, 2 * 9 + 2, 2 * 9 + 6, 2 * 9 + 7,
        3 * 9 + 1, 3 * 9 + 2, 3 * 9 + 6, 3 * 9 + 7,
        4 * 9 + 2, 4 * 9 + 3, 4 * 9 + 5, 4 * 9 + 6,
        5 * 9 + 3, 5 * 9 + 4, 5 * 9 + 5,
        6 * 9 + 3, 6 * 9 + 4, 6 * 9 + 5,
        7 * 9 + 4
    ]

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: size * 0.24, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: [Color(white: 0.12), Color(white: 0.05)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
                .overlay(
                    RoundedRectangle(cornerRadius: size * 0.24, style: .continuous)
                        .strokeBorder(Color.white.opacity(0.14), lineWidth: 0.75)
                )

            let pad = size * 0.16
            let gridSize = size - pad * 2
            let step = gridSize / 9.0
            let dotSize = step * 0.68

            Canvas { ctx, _ in
                for row in 0..<9 {
                    for col in 0..<9 {
                        let cx = pad + (CGFloat(col) + 0.5) * step
                        let cy = pad + (CGFloat(row) + 0.5) * step
                        let rect = CGRect(x: cx - dotSize / 2, y: cy - dotSize / 2, width: dotSize, height: dotSize)
                        let idx = row * 9 + col
                        if Self.litCoords.contains(idx) {
                            let t = Double(row - 1) / 6.0
                            let color = Color(
                                red: 1.0,
                                green: 0.690 + (0.369 - 0.690) * max(0, min(1, t)),
                                blue: 0.180 + (0.271 - 0.180) * max(0, min(1, t))
                            )
                            ctx.fill(Path(ellipseIn: rect.insetBy(dx: -dotSize * 0.22, dy: -dotSize * 0.22)), with: .color(color.opacity(0.32)))
                            ctx.fill(Path(ellipseIn: rect), with: .color(color))
                        } else {
                            ctx.fill(Path(ellipseIn: rect), with: .color(Color.white.opacity(0.08)))
                        }
                    }
                }
            }
        }
        .frame(width: size, height: size)
        .shadow(color: Color.viskCoral.opacity(0.24), radius: 10, y: 4)
    }
}

struct GlassCardModifier: ViewModifier {
    var cornerRadius: CGFloat = 22

    func body(content: Content) -> some View {
        if #available(iOS 26.0, *) {
            content
                .padding(16)
                .glassEffect(.regular, in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        } else {
            content
                .padding(16)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                        .strokeBorder(Color.white.opacity(0.14), lineWidth: 0.5)
                )
        }
    }
}

extension View {
    func viskGlassCard(cornerRadius: CGFloat = 22) -> some View {
        modifier(GlassCardModifier(cornerRadius: cornerRadius))
    }
}

struct SetupView: View {
    @Binding var settings: ViskSettings
    var flowManager: FlowAudioSessionManager
    var isQAPreview: Bool = false

    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.scenePhase) private var scenePhase

    @State private var isTestingHealth = false
    @State private var healthStatus: ViskHealthStatus?
    @State private var showToken = false
    @State private var micGranted = false

    private let streamClient = ViskStreamClient()

    var body: some View {
        GeometryReader { geo in
            let useDualPane = (horizontalSizeClass == .regular && geo.size.width >= 600)

            ScrollView {
                if useDualPane {
                    // Fold-aware 2-column iPhone Duo layout: 28 pt center gutter keeps all controls off the 475.5 pt center fold!
                    HStack(alignment: .top, spacing: 28) {
                        VStack(spacing: 16) {
                            heroHeaderCard
                            liveDictationTestCard
                            whisperModeCard
                            serverConnectionCard
                        }
                        .frame(maxWidth: .infinity)

                        VStack(spacing: 16) {
                            keyboardSetupCard
                            engineAndTypingCard
                        }
                        .frame(maxWidth: .infinity)
                    }
                    .padding(.horizontal, 20)
                    .padding(.top, 12)
                    .padding(.bottom, 88)
                } else {
                    VStack(spacing: 16) {
                        heroHeaderCard
                        liveDictationTestCard
                        whisperModeCard
                        serverConnectionCard
                        keyboardSetupCard
                        engineAndTypingCard
                    }
                    .padding(.horizontal, 16)
                    .padding(.top, 10)
                    .padding(.bottom, 88)
                }
            }
            .scrollIndicators(.hidden)
        }
        .task {
            flowManager.refreshRouteAndMicModeTelemetry()
            if healthStatus == nil {
                await runHealthCheck()
            }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                flowManager.refreshRouteAndMicModeTelemetry()
            }
        }
        .onChange(of: settings) { oldValue, newValue in
            ViskSettingsStore.shared.save(newValue)
            if oldValue.whisperMode != newValue.whisperMode
                || oldValue.preferBuiltInMicInWhisperMode != newValue.preferBuiltInMicInWhisperMode {
                Task {
                    await flowManager.applySettingsUpdate(newValue)
                }
            }
        }
    }

    // MARK: - Hero Card

    private var heroHeaderCard: some View {
        HStack(spacing: 14) {
            ViskMatrixLogoView(size: 56)

            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text("Visk")
                        .font(.title2.weight(.bold))
                    Text("iOS 27")
                        .font(.caption2.weight(.bold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(
                            LinearGradient(colors: [.viskAmber.opacity(0.24), .viskCoral.opacity(0.24)], startPoint: .leading, endPoint: .trailing),
                            in: Capsule()
                        )
                        .foregroundStyle(Color.viskAmber)
                }

                Text("Native Danish/English Keyboard & Danglish Voice")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }

            Spacer(minLength: 0)
        }
        .viskGlassCard(cornerRadius: 24)
    }

    // MARK: - 1-Tap Live Dictation Test Card (Live Mic -> server)

    private var liveDictationTestCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Live Dictation Test", systemImage: flowManager.isDictating ? "waveform" : "mic.badge.plus")
                    .font(.headline)
                    .foregroundStyle(flowManager.isDictating ? Color.viskAmber : .primary)
                Spacer()
                if settings.whisperMode {
                    Text("WHISPER")
                        .font(.caption2.weight(.bold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3.5)
                        .background(Color(red: 0.62, green: 0.78, blue: 1.0).opacity(0.20), in: Capsule())
                        .foregroundStyle(Color(red: 0.62, green: 0.78, blue: 1.0))
                }
                Text(flowManager.isDictating ? "LIVE" : (flowManager.isSessionActive ? "WARM" : "READY"))
                    .font(.caption2.weight(.bold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3.5)
                    .background(
                        (flowManager.isDictating ? Color.viskCoral : (flowManager.isSessionActive ? Color.green : Color.primary.opacity(0.10))).opacity(0.22),
                        in: Capsule()
                    )
                    .foregroundStyle(flowManager.isDictating ? Color.viskCoral : (flowManager.isSessionActive ? Color.green : .secondary))
            }

            Button {
                Task {
                    await flowManager.toggleDictationLocally()
                }
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: flowManager.isDictating ? "checkmark.circle.fill" : "mic.fill")
                        .font(.body.weight(.semibold))
                    Text(flowManager.isProcessing ? "Transcribing on your server…" : (flowManager.isDictating ? "Finish & Transcribe" : "Test Dictation Now"))
                        .font(.subheadline.weight(.semibold))
                        .lineLimit(1)
                        .minimumScaleFactor(0.84)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
                .background(
                    flowManager.isDictating
                        ? LinearGradient(colors: [.viskCoral, .viskAmber], startPoint: .leading, endPoint: .trailing)
                        : LinearGradient(colors: [.viskAmber, .viskCoral], startPoint: .leading, endPoint: .trailing),
                    in: Capsule()
                )
                .foregroundStyle(.black)
            }
            .buttonStyle(.plain)

            // Live 60/120Hz perceptual dB voice-reactive equalizer while recording
            if flowManager.isDictating {
                TimelineView(.animation) { timeline in
                    let t = timeline.date.timeIntervalSinceReferenceDate
                    let perceptual = ViskWaveformView.perceptualLevel(
                        fromLinearRMS: flowManager.rmsLevel,
                        whisperMode: settings.whisperMode
                    )
                    HStack(alignment: .center, spacing: 4) {
                        ForEach(0..<19, id: \.self) { idx in
                            let centerDist = abs(Double(idx) - 9.0) / 9.0
                            let env = max(0.32, 1.0 - centerDist * 0.55)
                            let breath = 0.22 + 0.10 * sin(t * 5.2 + Double(idx) * 0.55)
                            let ripple = 0.80 + 0.20 * sin(t * 8.5 - abs(Double(idx) - 9.0) * 0.85)
                            let energy = min(1.0, max(breath, perceptual * env * ripple * 1.15))
                            Capsule()
                                .fill(LinearGradient(colors: [.viskAmber, .viskCoral], startPoint: .top, endPoint: .bottom))
                                .frame(maxWidth: .infinity)
                                .frame(height: max(4.0, 26.0 * energy))
                        }
                    }
                    .frame(height: 26)
                }
            }

            // Live streaming partial / final transcript readout
            let displayTranscript: String = {
                if flowManager.isDictating && !flowManager.partialText.isEmpty {
                    return flowManager.partialText
                }
                if !flowManager.lastTranscript.isEmpty {
                    return flowManager.lastTranscript
                }
                return flowManager.statusMessage
            }()

            Text(displayTranscript)
                .font(.footnote)
                .foregroundStyle(flowManager.lastTranscript.isEmpty && flowManager.partialText.isEmpty ? .secondary : .primary)
                .lineLimit(3)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
                .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
        .viskGlassCard()
    }

    // MARK: - Whisper Mode & AirPods Pro 3 Mic Card

    private var whisperModeCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Label("Whisper Mode", systemImage: "waveform.and.mic")
                    .font(.headline)
                    .foregroundStyle(settings.whisperMode ? Color.viskAmber : .primary)
                Spacer()
                Text(settings.whisperMode ? "+30 dB · ON" : "OFF")
                    .font(.caption2.weight(.bold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3.5)
                    .background(
                        (settings.whisperMode ? Color.viskAmber : Color.primary.opacity(0.10)).opacity(settings.whisperMode ? 0.22 : 1.0),
                        in: Capsule()
                    )
                    .foregroundStyle(settings.whisperMode ? Color.viskAmber : .secondary)
            }

            Toggle(isOn: $settings.whisperMode) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Ultra-Quiet Whisper Boost")
                        .font(.subheadline.weight(.semibold))
                    Text("Boosts ultra-quiet whispers (+30 dB), works natively with AirPods Pro 3 Studio/HFP & iPhone mic, suppresses Taptic mic clicks, and relaxes server VAD.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .tint(.viskAmber)

            // Live active input & capture quality telemetry pill + Mic Mode picker chip
            HStack(spacing: 8) {
                HStack(spacing: 5) {
                    Image(systemName: flowManager.activeInputIsBluetooth ? "airpodspro" : "iphone")
                        .font(.caption.weight(.semibold))
                    Text(flowManager.activeInputBadgeText)
                        .font(.caption.monospacedDigit().weight(.medium))
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(
                    (flowManager.bluetoothHighQualityEnabled ? Color.green : Color.primary).opacity(flowManager.bluetoothHighQualityEnabled ? 0.16 : 0.08),
                    in: Capsule()
                )
                .foregroundStyle(flowManager.bluetoothHighQualityEnabled ? Color.green : Color.primary)

                Spacer(minLength: 4)

                Button {
                    AVCaptureDevice.showSystemUserInterface(.microphoneModes)
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "mic.badge.xmark")
                            .font(.caption2.weight(.semibold))
                            .opacity(flowManager.activeMicrophoneMode == .voiceIsolation ? 1.0 : 0.0)
                            .frame(width: flowManager.activeMicrophoneMode == .voiceIsolation ? nil : 0)
                        Text("Mic: \(flowManager.microphoneModeDisplayName)")
                            .font(.caption2.weight(.semibold))
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 6)
                    .background(
                        (flowManager.activeMicrophoneMode == .voiceIsolation ? Color.orange : Color.primary).opacity(flowManager.activeMicrophoneMode == .voiceIsolation ? 0.20 : 0.08),
                        in: Capsule()
                    )
                    .foregroundStyle(flowManager.activeMicrophoneMode == .voiceIsolation ? Color.orange : .secondary)
                }
                .buttonStyle(.plain)
            }

            // AirPods Pro 3 Voice Isolation Detector + 1-Tap Native Apple Mic Mode Picker
            if flowManager.activeMicrophoneMode == .voiceIsolation {
                VStack(alignment: .leading, spacing: 9) {
                    HStack(alignment: .top, spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.subheadline)
                            .foregroundStyle(.orange)
                            .padding(.top, 1)
                        Text("Mic Mode is set to Voice Isolation — AirPods may gate quiet whispers. Tap below and choose Standard or Wide Spectrum.")
                            .font(.caption)
                            .foregroundStyle(.primary)
                            .fixedSize(horizontal: false, vertical: true)
                    }

                    Button {
                        AVCaptureDevice.showSystemUserInterface(.microphoneModes)
                    } label: {
                        Label("Open Mic Mode Picker", systemImage: "slider.horizontal.3")
                            .font(.caption.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(Color.orange.opacity(0.24), in: Capsule())
                            .foregroundStyle(Color.orange)
                    }
                    .buttonStyle(.plain)
                }
                .padding(11)
                .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(Color.orange.opacity(0.32), lineWidth: 0.75)
                )
            }

            Divider().opacity(0.30)

            Toggle(isOn: $settings.preferBuiltInMicInWhisperMode) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Prefer iPhone Mic When Whispering")
                        .font(.footnote.weight(.medium))
                    Text("Off by default so AirPods Pro 3 stay primary; enable to force built-in iPhone mic during Whisper Mode.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .tint(.viskAmber)
        }
        .viskGlassCard()
    }

    // MARK: - Server Connection Card

    private var serverConnectionCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Visk Server", systemImage: "bolt.horizontal.circle.fill")
                    .font(.headline)
                    .foregroundStyle(.primary)
                Spacer()
                connectionBadge
            }

            HStack(spacing: 8) {
                ForEach(ViskServerPreset.allCases) { preset in
                    let isSelected = settings.serverPreset == preset
                    Button {
                        settings.serverPreset = preset
                        if preset != .custom {
                            settings.serverURL = preset.defaultURL
                        }
                    } label: {
                        Text(preset.shortChipTitle)
                            .font(.caption.weight(.semibold))
                            .lineLimit(1)
                            .minimumScaleFactor(0.85)
                            .padding(.horizontal, 10)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(
                                isSelected
                                    ? LinearGradient(colors: [.viskAmber, .viskCoral], startPoint: .leading, endPoint: .trailing)
                                    : LinearGradient(colors: [Color.white.opacity(0.08), Color.white.opacity(0.08)], startPoint: .leading, endPoint: .trailing),
                                in: Capsule()
                            )
                            .foregroundStyle(isSelected ? Color.black : Color.primary)
                    }
                    .buttonStyle(.plain)
                }
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("Server Endpoint")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                TextField("https://visk-server.your-tailnet.ts.net:8843", text: $settings.serverURL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                    .font(.footnote.monospaced())
                    .padding(.horizontal, 12)
                    .padding(.vertical, 10)
                    .background(Color.primary.opacity(0.07), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .onChange(of: settings.serverURL) { _, newValue in
                        if newValue == ViskConstants.defaultServerURL {
                            settings.serverPreset = .tailscale
                        } else if newValue == ViskConstants.localServerURL {
                            settings.serverPreset = .localDev
                        } else {
                            settings.serverPreset = .custom
                        }
                    }
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("Bearer Token")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                HStack(spacing: 8) {
                    Group {
                        if showToken {
                            TextField("Bearer secret token", text: $settings.bearerToken)
                        } else {
                            SecureField("Bearer secret token", text: $settings.bearerToken)
                        }
                    }
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .font(.footnote.monospaced())

                    Button {
                        showToken.toggle()
                    } label: {
                        Image(systemName: showToken ? "eye.slash" : "eye")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
                .background(Color.primary.opacity(0.07), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            }

            HStack(spacing: 10) {
                Button {
                    Task { await runHealthCheck() }
                } label: {
                    HStack(spacing: 6) {
                        if isTestingHealth {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: "waveform.path.ecg")
                        }
                        Text(isTestingHealth ? "Testing…" : "Test Connection")
                            .font(.subheadline.weight(.semibold))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 11)
                    .background(Color.blue.opacity(0.92), in: Capsule())
                    .foregroundStyle(.white)
                }
                .buttonStyle(.plain)
                .disabled(isTestingHealth)

                Button {
                    Task {
                        if flowManager.isSessionActive {
                            flowManager.stopFlowSession()
                        } else {
                            await flowManager.startFlowSession(autoStartDictation: false)
                        }
                    }
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: flowManager.isSessionActive ? "stop.fill" : "airpodspro")
                        Text(flowManager.isSessionActive ? "Stop Flow" : "Warm Flow")
                            .font(.subheadline.weight(.semibold))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 11)
                    .background(
                        flowManager.isSessionActive
                            ? Color.red.opacity(0.85)
                            : Color.viskAmber.opacity(0.24),
                        in: Capsule()
                    )
                    .foregroundStyle(flowManager.isSessionActive ? .white : Color.viskAmber)
                }
                .buttonStyle(.plain)
            }

            if let status = healthStatus {
                HStack(spacing: 8) {
                    Image(systemName: status.ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(status.ok ? .green : .orange)
                    if status.ok {
                        Text("\(status.latencyMs) ms · \(status.modelName)")
                            .font(.caption.monospacedDigit().weight(.medium))
                            .foregroundStyle(.primary)
                            .lineLimit(1)
                            .minimumScaleFactor(0.78)
                    } else {
                        Text(status.detail)
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                    Spacer()
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background((status.ok ? Color.green : Color.orange).opacity(0.12), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
            }
        }
        .viskGlassCard()
    }

    @ViewBuilder
    private var connectionBadge: some View {
        if let status = healthStatus, status.ok {
            HStack(spacing: 5) {
                Circle().fill(.green).frame(width: 7, height: 7)
                Text("\(status.latencyMs) ms")
                    .font(.caption2.monospacedDigit().weight(.bold))
                    .foregroundStyle(.green)
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(Color.green.opacity(0.14), in: Capsule())
        } else {
            Text(settings.shortHostLabel)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .background(Color.primary.opacity(0.08), in: Capsule())
        }
    }

    // MARK: - 3-Step iOS Keyboard Setup Card

    private var keyboardSetupCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("3-Step iOS Keyboard Setup", systemImage: "keyboard.badge.ellipsis")
                .font(.headline)

            setupStepRow(
                number: "1",
                title: "Enable Visk Keyboard",
                detail: "Settings → Visk → Keyboards → Toggle Visk ON"
            )
            setupStepRow(
                number: "2",
                title: "Allow Full Access",
                detail: "Required for streaming to your server over Tailscale"
            )
            setupStepRow(
                number: "3",
                title: "Grant Microphone",
                detail: micGranted ? "Microphone authorized for Flow & inline capture" : "Allows AirPods Flow Session & inline dictation"
            )

            HStack(spacing: 10) {
                Button {
                    if let url = URL(string: UIApplication.openSettingsURLString) {
                        UIApplication.shared.open(url)
                    }
                } label: {
                    Label("Open iOS Settings", systemImage: "gear")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                        .background(Color.primary.opacity(0.11), in: Capsule())
                }
                .buttonStyle(.plain)

                Button {
                    Task {
                        micGranted = await flowManager.requestMicrophonePermission()
                    }
                } label: {
                    Label(micGranted ? "Mic Ready" : "Allow Mic", systemImage: micGranted ? "checkmark.circle.fill" : "mic.fill")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                        .background(micGranted ? Color.green.opacity(0.20) : Color.viskAmber.opacity(0.22), in: Capsule())
                        .foregroundStyle(micGranted ? Color.green : Color.viskAmber)
                }
                .buttonStyle(.plain)
            }
            .padding(.top, 2)
        }
        .viskGlassCard()
    }

    private func setupStepRow(number: String, title: String, detail: String) -> some View {
        HStack(alignment: .top, spacing: 11) {
            Text(number)
                .font(.caption.weight(.bold))
                .foregroundStyle(.black)
                .frame(width: 22, height: 22)
                .background(
                    LinearGradient(colors: [.viskAmber, .viskCoral], startPoint: .topLeading, endPoint: .bottomTrailing),
                    in: Circle()
                )
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.subheadline.weight(.semibold))
                Text(detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    // MARK: - Engine & Typing Card

    private var engineAndTypingCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label("Dictation & Keyboard", systemImage: "slider.horizontal.3")
                .font(.headline)

            VStack(alignment: .leading, spacing: 6) {
                Text("Default Layout")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                Picker("Default Layout", selection: $settings.language) {
                    ForEach(KeyboardLanguage.allCases) { lang in
                        Text(lang.displayName).tag(lang)
                    }
                }
                .pickerStyle(.segmented)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("Dictation Engine")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                Picker("Dictation Engine", selection: $settings.engineMode) {
                    ForEach(DictationEngineMode.allCases) { mode in
                        Text(mode.title).tag(mode)
                    }
                }
                .pickerStyle(.menu)
                .tint(.viskAmber)

                Text(settings.engineMode.subtitle)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Divider().opacity(0.35)

            Toggle("Haptic Key Feedback", isOn: $settings.hapticsEnabled)
                .tint(.viskAmber)
            Toggle("Native iOS Key Clicks", isOn: $settings.keyClicksEnabled)
                .tint(.viskAmber)
            Toggle("Auto-Correction", isOn: $settings.autocorrectEnabled)
                .tint(.viskAmber)
            Toggle("Predictive Text", isOn: $settings.predictionsEnabled)
                .tint(.viskAmber)
            Toggle("Auto-Capitalization", isOn: $settings.autoCapsEnabled)
                .tint(.viskAmber)
            Toggle("Double-Space Period (”. ”)", isOn: $settings.doubleSpacePeriodEnabled)
                .tint(.viskAmber)

            HStack {
                Text("Flow Session Idle Timeout")
                    .font(.subheadline)
                Spacer()
                Stepper("\(settings.flowIdleTimeoutMinutes) min", value: $settings.flowIdleTimeoutMinutes, in: 1...30)
                    .labelsHidden()
                Text("\(settings.flowIdleTimeoutMinutes) min")
                    .font(.subheadline.monospacedDigit().weight(.medium))
                    .foregroundStyle(.secondary)
            }
        }
        .viskGlassCard()
    }

    private func runHealthCheck() async {
        isTestingHealth = true
        let status = await streamClient.checkHealth(settings: settings)
        healthStatus = status
        if status.ok {
            settings.lastLatencyMs = status.latencyMs
            settings.lastServerModel = status.modelName
        }
        isTestingHealth = false
    }
}
