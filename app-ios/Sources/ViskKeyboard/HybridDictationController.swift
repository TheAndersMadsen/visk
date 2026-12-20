import Foundation
import UIKit
import ViskCore

@MainActor
public protocol HybridDictationDelegate: AnyObject {
    func dictationDidUpdateListening(partialText: String, elapsedSeconds: Int, isProcessing: Bool)
    func dictationDidUpdateAudioLevel(_ rms: Float)
    func dictationDidComplete(result: ViskTranscriptionResult)
    func dictationDidFail(message: String)
    func dictationDidCancel()
    func dictationRequestOpenCompanionURL(_ url: URL)
}

/// Dual-Engine Dictation Controller:
/// - Smart Priority (Auto): If ViskApp's background Flow Session is ALREADY warm, prefers Engine B
///   immediately (<5 ms trigger, zero app switch, native AVAudioEngine, 300 ms pre-roll, AirPods HFP).
/// - Engine A (Inline Fallback / Cold Auto): Zero-switch inline WKWebView (AudioWorklet -> ScriptProcessor)
///   streaming via ViskStreamClient WebSocket + HTTP fallback.
/// - Engine B (Companion Flow Session): Background AVAudioEngine via atomic App Group IPC + Darwin
///   notifications (plus 120 ms fallback poll), or `visk://start-session` deep link if cold.
@MainActor
public final class HybridDictationController {
    public weak var delegate: HybridDictationDelegate?

    private enum ActiveEngine {
        case none
        case inlineWebAudio
        case flowSessionIPC
    }

    private let audioBridge: WKAudioBridge
    private let streamClient = ViskStreamClient()
    private var darwinObserver: ViskDarwinObserver?

    private let startImpactGenerator = UIImpactFeedbackGenerator(style: .light)
    private let stopImpactGenerator = UIImpactFeedbackGenerator(style: .soft)
    private let notificationGenerator = UINotificationFeedbackGenerator()

    private var activeEngine: ActiveEngine = .none
    private var startTimestamp: CFAbsoluteTime = 0
    private var elapsedTimer: Timer?
    private var flowPollTimer: Timer?
    private var flowWatchdogTimer: Timer?

    private var latestPartialText: String = ""
    private var isProcessing: Bool = false
    private var activeSettings = ViskSettings()
    private var activeLanguage: KeyboardLanguage = .danish
    private var activeContextBefore: String?

    // Engine A serialized session tracking
    private var inlineAttemptID: UInt64 = 0
    private var activeStreamGeneration: UInt64?
    private var inlineSendChain: Task<Void, Never>?

    // Engine B IPC sequence tracking
    private var activeFlowSequenceID: String = ""
    private var flowSessionAcknowledged: Bool = false
    private var lastHandledTerminalSequenceID: String = ""

    public var isActive: Bool { activeEngine != .none }

    public init(hostView: UIView) {
        self.audioBridge = WKAudioBridge(hostView: hostView)
        self.audioBridge.delegate = self

        self.darwinObserver = ViskDarwinObserver(name: ViskConstants.darwinStateNotification) { [weak self] in
            Task { @MainActor in
                self?.handleFlowIPCStateUpdate()
            }
        }
    }

    deinit {
        darwinObserver?.unregister()
    }

    public func prewarm() {
        let settings = ViskSettingsStore.shared.load()
        activeSettings = settings
        prepareHaptics()

        let flowWarm = ViskIPC.shared.readState().isSessionWarm()
        if settings.engineMode != .flowSession && !flowWarm {
            Task {
                await streamClient.prewarm(settings: settings)
            }
            audioBridge.prewarm()
        }
    }

    public func start(
        language: KeyboardLanguage,
        contextBefore: String?,
        hasFullAccess: Bool
    ) {
        activeSettings = ViskSettingsStore.shared.load()
        guard hasFullAccess else {
            playErrorHaptic()
            delegate?.dictationDidFail(message: "Enable Allow Full Access in Settings")
            return
        }
        guard activeEngine == .none else { return }

        activeLanguage = language
        activeContextBefore = contextBefore
        latestPartialText = ""
        isProcessing = false
        startTimestamp = CFAbsoluteTimeGetCurrent()

        // In Whisper Mode, suppress Start Taptic click so zero mechanical thump couples into the mic / 300ms pre-roll!
        if !activeSettings.whisperMode {
            playStartHaptic()
        }

        switch activeSettings.engineMode {
        case .flowSession:
            startEngineBFlowSession()
        case .auto:
            // SMART PRIORITY: If Flow Session is already warm in ViskApp, prefer Engine B immediately!
            // Zero app switch, native AVAudioEngine, 300ms pre-roll, rock-solid AirPods HFP.
            if ViskIPC.shared.readState().isSessionWarm() {
                startEngineBFlowSession()
            } else {
                startEngineAInline()
            }
        case .inKeyboardOnly:
            startEngineAInline()
        }
    }

    public func finish() {
        switch activeEngine {
        case .none:
            return
        case .inlineWebAudio:
            guard !isProcessing else { return }
            isProcessing = true
            audioBridge.stopCapture()
            if !activeSettings.whisperMode {
                playStopHaptic()
            }
            notifyListeningUI()

            let attemptID = inlineAttemptID
            let pendingChain = inlineSendChain
            Task { @MainActor [weak self] in
                guard let self else { return }
                _ = await pendingChain?.value
                guard self.activeEngine == .inlineWebAudio, self.inlineAttemptID == attemptID else { return }

                guard let gen = self.activeStreamGeneration else {
                    self.resetState()
                    self.playErrorHaptic()
                    self.delegate?.dictationDidFail(message: "No audio recorded.")
                    return
                }

                do {
                    let result = try await self.streamClient.finishStream(generation: gen)
                    guard self.activeEngine == .inlineWebAudio, self.inlineAttemptID == attemptID else { return }
                    self.resetState()
                    if result.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        self.playErrorHaptic()
                        self.delegate?.dictationDidFail(message: "No speech detected")
                    } else {
                        self.playSuccessHaptic()
                        self.delegate?.dictationDidComplete(result: result)
                    }
                } catch {
                    guard self.activeEngine == .inlineWebAudio, self.inlineAttemptID == attemptID else { return }
                    self.resetState()
                    self.playErrorHaptic()
                    self.delegate?.dictationDidFail(message: error.localizedDescription)
                }
            }
        case .flowSessionIPC:
            guard !isProcessing else { return }
            isProcessing = true
            if !activeSettings.whisperMode {
                playStopHaptic()
            }
            notifyListeningUI()
            startFlowWatchdog(timeoutSeconds: 20.0, message: "Flow Session timed out finalizing")
            ViskIPC.shared.sendCommand(ViskIPCCommand(
                id: activeFlowSequenceID,
                kind: .stopDictation,
                languageCode: activeLanguage.rawValue,
                whisperMode: activeSettings.whisperMode
            ))
        }
    }

    public func cancel() {
        switch activeEngine {
        case .none:
            return
        case .inlineWebAudio:
            let gen = activeStreamGeneration
            audioBridge.stopCapture()
            inlineSendChain?.cancel()
            inlineSendChain = nil
            Task { await streamClient.cancelStream(generation: gen) }
            resetState()
            if !activeSettings.whisperMode {
                playCancelHaptic()
            }
            delegate?.dictationDidCancel()
        case .flowSessionIPC:
            ViskIPC.shared.sendCommand(ViskIPCCommand(
                id: activeFlowSequenceID,
                kind: .cancelDictation,
                languageCode: activeLanguage.rawValue,
                whisperMode: activeSettings.whisperMode
            ))
            resetState()
            if !activeSettings.whisperMode {
                playCancelHaptic()
            }
            delegate?.dictationDidCancel()
        }
    }

    public func teardown() {
        cancel()
        audioBridge.teardown()
    }

    // MARK: - Engine A (Inline WKWebView + Serialized Buffered Stream)

    private func startEngineAInline() {
        inlineAttemptID &+= 1
        let attemptID = inlineAttemptID
        activeEngine = .inlineWebAudio
        activeStreamGeneration = nil
        inlineSendChain?.cancel()
        inlineSendChain = nil

        startElapsedTimer()
        notifyListeningUI()

        let settings = activeSettings
        let langCode = activeLanguage.rawValue
        let ctx = activeContextBefore

        // Serialize stream initialization BEFORE starting audio capture so ZERO early PCM chunks
        // are ever wiped or sent ahead of `{"type":"start"}`.
        inlineSendChain = Task { @MainActor [weak self] in
            guard let self, self.activeEngine == .inlineWebAudio, self.inlineAttemptID == attemptID else { return }
            let gen = await self.streamClient.beginBufferedSession(
                settings: settings,
                languageCode: langCode,
                contextBefore: ctx
            ) { [weak self] partial in
                Task { @MainActor in
                    guard let self,
                          self.activeEngine == .inlineWebAudio,
                          self.inlineAttemptID == attemptID else { return }
                    self.latestPartialText = partial
                    self.notifyListeningUI()
                }
            }

            guard self.activeEngine == .inlineWebAudio, self.inlineAttemptID == attemptID else {
                await self.streamClient.cancelStream(generation: gen)
                return
            }

            self.activeStreamGeneration = gen
            self.audioBridge.startCapture(whisperMode: settings.whisperMode)
        }
    }

    // MARK: - Engine B (Flow Session Darwin IPC + 120 ms Fallback Poll / Deep Link)

    private func startEngineBFlowSession() {
        let currentState = ViskIPC.shared.readState()
        if currentState.isSessionWarm() {
            activeEngine = .flowSessionIPC
            activeFlowSequenceID = UUID().uuidString
            flowSessionAcknowledged = false
            startElapsedTimer()
            startFlowPollTimer()
            startFlowWatchdog(timeoutSeconds: 2.5, reopenOnTimeout: true, message: "Opening Visk Flow Session…")
            notifyListeningUI()

            ViskIPC.shared.sendCommand(ViskIPCCommand(
                id: activeFlowSequenceID,
                kind: .startDictation,
                languageCode: activeLanguage.rawValue,
                contextBefore: activeContextBefore,
                whisperMode: activeSettings.whisperMode
            ))
        } else {
            openCompanionFlowSession()
        }
    }

    private func openCompanionFlowSession() {
        resetState()
        if let url = URL(string: ViskConstants.startSessionDeepLink) {
            delegate?.dictationRequestOpenCompanionURL(url)
        }
        delegate?.dictationDidFail(message: "Opening Visk Flow Session…")
    }

    private func startFlowPollTimer() {
        flowPollTimer?.invalidate()
        flowPollTimer = Timer.scheduledTimer(withTimeInterval: 0.12, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.handleFlowIPCStateUpdate()
            }
        }
    }

    private func startFlowWatchdog(
        timeoutSeconds: TimeInterval,
        reopenOnTimeout: Bool = false,
        message: String
    ) {
        flowWatchdogTimer?.invalidate()
        let expectedSeq = activeFlowSequenceID
        flowWatchdogTimer = Timer.scheduledTimer(withTimeInterval: timeoutSeconds, repeats: false) { [weak self] _ in
            Task { @MainActor in
                guard let self,
                      self.activeEngine == .flowSessionIPC,
                      self.activeFlowSequenceID == expectedSeq else {
                    return
                }
                if reopenOnTimeout {
                    guard !self.flowSessionAcknowledged else { return }
                    self.openCompanionFlowSession()
                } else {
                    self.resetState()
                    self.playErrorHaptic()
                    self.delegate?.dictationDidFail(message: message)
                }
            }
        }
    }

    private func handleFlowIPCStateUpdate() {
        guard activeEngine == .flowSessionIPC else { return }
        let state = ViskIPC.shared.readState()

        // Require exact sequence match so stale terminal states from prior utterances never fire!
        guard state.sequenceID == activeFlowSequenceID else { return }

        if !flowSessionAcknowledged {
            flowSessionAcknowledged = true
            if !isProcessing {
                flowWatchdogTimer?.invalidate()
                flowWatchdogTimer = nil
            }
        }

        switch state.phase {
        case .listening:
            isProcessing = false
            latestPartialText = state.partialText
            delegate?.dictationDidUpdateAudioLevel(state.rmsLevel)
            notifyListeningUI()
        case .processing:
            isProcessing = true
            latestPartialText = state.partialText
            notifyListeningUI()
        case .completed:
            guard lastHandledTerminalSequenceID != activeFlowSequenceID else { return }
            lastHandledTerminalSequenceID = activeFlowSequenceID
            let finalText = state.finalText ?? state.partialText
            let result = ViskTranscriptionResult(
                text: finalText,
                raw: state.rawText ?? finalText,
                asrMs: state.asrMs,
                totalMs: state.totalMs
            )
            resetState()
            if result.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                playErrorHaptic()
                delegate?.dictationDidFail(message: "No speech detected")
            } else {
                playSuccessHaptic()
                delegate?.dictationDidComplete(result: result)
            }
        case .error:
            guard lastHandledTerminalSequenceID != activeFlowSequenceID else { return }
            lastHandledTerminalSequenceID = activeFlowSequenceID
            let msg = state.errorMessage ?? "Flow Session error"
            resetState()
            playErrorHaptic()
            delegate?.dictationDidFail(message: msg)
        case .idle, .warming:
            break
        }
    }

    // MARK: - Haptics (Crisp, Subtle Native iOS Feedback)

    private func prepareHaptics() {
        guard activeSettings.hapticsEnabled else { return }
        startImpactGenerator.prepare()
        stopImpactGenerator.prepare()
        notificationGenerator.prepare()
    }

    private func playStartHaptic() {
        guard activeSettings.hapticsEnabled else { return }
        startImpactGenerator.impactOccurred(intensity: 0.72)
        stopImpactGenerator.prepare()
    }

    private func playStopHaptic() {
        guard activeSettings.hapticsEnabled else { return }
        stopImpactGenerator.impactOccurred(intensity: 0.55)
        notificationGenerator.prepare()
    }

    private func playSuccessHaptic() {
        guard activeSettings.hapticsEnabled else { return }
        notificationGenerator.notificationOccurred(.success)
    }

    private func playErrorHaptic() {
        guard activeSettings.hapticsEnabled else { return }
        notificationGenerator.notificationOccurred(.warning)
    }

    private func playCancelHaptic() {
        guard activeSettings.hapticsEnabled else { return }
        stopImpactGenerator.impactOccurred(intensity: 0.45)
    }

    // MARK: - Helpers

    private func startElapsedTimer() {
        elapsedTimer?.invalidate()
        elapsedTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.notifyListeningUI()
            }
        }
    }

    private func notifyListeningUI() {
        guard activeEngine != .none else { return }
        let elapsed = max(0, Int(CFAbsoluteTimeGetCurrent() - startTimestamp))
        delegate?.dictationDidUpdateListening(
            partialText: latestPartialText,
            elapsedSeconds: elapsed,
            isProcessing: isProcessing
        )
    }

    private func resetState() {
        elapsedTimer?.invalidate()
        elapsedTimer = nil
        flowPollTimer?.invalidate()
        flowPollTimer = nil
        flowWatchdogTimer?.invalidate()
        flowWatchdogTimer = nil
        activeEngine = .none
        isProcessing = false
        latestPartialText = ""
        activeStreamGeneration = nil
        inlineSendChain = nil
        flowSessionAcknowledged = false
    }
}

extension HybridDictationController: WKAudioBridgeDelegate {
    public func audioBridgeDidStartCapture() {
        // Inline mic stream is live!
    }

    public func audioBridgeDidProducePCMChunk(_ pcm16LE: Data, rms: Float) {
        guard activeEngine == .inlineWebAudio, !isProcessing, let gen = activeStreamGeneration else { return }
        delegate?.dictationDidUpdateAudioLevel(rms)
        let previous = inlineSendChain
        let client = streamClient
        inlineSendChain = Task {
            _ = await previous?.value
            await client.sendPCMChunk(pcm16LE, generation: gen)
        }
    }

    public func audioBridgeDidFail(reason: String) {
        guard activeEngine == .inlineWebAudio else { return }
        let gen = activeStreamGeneration
        inlineSendChain?.cancel()
        inlineSendChain = nil
        Task { await streamClient.cancelStream(generation: gen) }

        if activeSettings.engineMode == .auto {
            // Seamlessly fall back to Engine B (Flow Session) for AirPods, Lockdown Mode, or iOS WebKit mic block!
            resetState()
            startEngineBFlowSession()
        } else {
            resetState()
            playErrorHaptic()
            delegate?.dictationDidFail(message: reason)
        }
    }
}
