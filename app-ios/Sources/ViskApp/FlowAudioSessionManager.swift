import AVFoundation
import Foundation
import Observation
import UIKit
import ViskCore
#if canImport(ActivityKit)
import ActivityKit
#endif

// MARK: - Zero-Allocation Rolling Pre-Roll Circular Ring Buffer (300 ms Built-In / 500 ms AirPods)

/// Rolling circular PCM16 byte buffer (up to 500 ms = 16,000 bytes @ 16 kHz mono Int16 LE).
/// Uses 500 ms for AirPods/Bluetooth (compensates for `.bluetoothHighQualityRecording` latency +
/// AirPods H2 gate attack) and 300 ms for built-in iPhone MEMS mic so the very first whispered
/// syllable is NEVER clipped!
internal final class ViskPreRollRingBuffer {
    private var storage: [UInt8]
    private var writeIndex: Int = 0
    private var count: Int = 0
    let maxCapacity: Int
    private(set) var activeCapacity: Int

    init(maxDurationMs: Int = 500, initialDurationMs: Int = 300, sampleRate: Int = 16_000) {
        let maxRaw = (sampleRate * maxDurationMs / 1000) * 2
        self.maxCapacity = max(2, maxRaw - (maxRaw % 2))
        let initRaw = (sampleRate * min(initialDurationMs, maxDurationMs) / 1000) * 2
        self.activeCapacity = max(2, initRaw - (initRaw % 2))
        self.storage = Array(repeating: 0, count: self.maxCapacity)
    }

    func setDurationMs(_ durationMs: Int, sampleRate: Int = 16_000) {
        let raw = (sampleRate * max(50, durationMs) / 1000) * 2
        let aligned = min(maxCapacity, max(2, raw - (raw % 2)))
        activeCapacity = aligned
        if count > activeCapacity {
            count = activeCapacity
        }
    }

    func write(_ bytes: UnsafeRawBufferPointer) {
        let n = bytes.count
        guard n > 0, let src = bytes.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }

        if n >= activeCapacity {
            let offset = n - activeCapacity
            storage.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress?.update(from: src.advanced(by: offset), count: activeCapacity)
            }
            writeIndex = activeCapacity % maxCapacity
            count = activeCapacity
            return
        }

        let firstPart = min(n, maxCapacity - writeIndex)
        let secondPart = n - firstPart
        storage.withUnsafeMutableBufferPointer { dst in
            guard let base = dst.baseAddress else { return }
            base.advanced(by: writeIndex).update(from: src, count: firstPart)
            if secondPart > 0 {
                base.update(from: src.advanced(by: firstPart), count: secondPart)
            }
        }
        writeIndex = (writeIndex + n) % maxCapacity
        count = min(activeCapacity, count + n)
    }

    func drain() -> Data {
        guard count > 0 else { return Data() }
        var out = Data(count: count)
        let readStart = (writeIndex - count + maxCapacity) % maxCapacity
        let firstPart = min(count, maxCapacity - readStart)
        let secondPart = count - firstPart

        out.withUnsafeMutableBytes { dstRaw in
            guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            storage.withUnsafeBufferPointer { srcBuf in
                guard let src = srcBuf.baseAddress else { return }
                dst.update(from: src.advanced(by: readStart), count: firstPart)
                if secondPart > 0 {
                    dst.advanced(by: firstPart).update(from: src, count: secondPart)
                }
            }
        }
        writeIndex = 0
        count = 0
        return out
    }

    func clear() {
        writeIndex = 0
        count = 0
    }
}

// MARK: - Thread-Safe Audio Capture Pipeline (Float32 ViskWhisperPreconditioner -> Pre-Roll / Serial Chunks)

private enum FlowAudioPacket: Sendable {
    case pcm(generation: UInt64, data: Data, rms: Float)
    case flushBarrier(generation: UInt64, continuation: CheckedContinuation<Void, Never>)
}

private final class ViskFlowAudioPipeline: @unchecked Sendable {
    private let lock = NSLock()
    private let preconditioner = ViskWhisperPreconditioner(inputSampleRate: 48_000.0, whisperMode: false)
    private let preRoll = ViskPreRollRingBuffer(maxDurationMs: 500, initialDurationMs: 300, sampleRate: 16_000)
    private var shouldForward = false
    private var activeGeneration: UInt64 = 0
    private var pcmAccumulator = Data()
    private let chunkByteSize = 2560 // 80 ms @ 16 kHz Int16 LE (1280 samples * 2 bytes)
    private var continuation: AsyncStream<FlowAudioPacket>.Continuation?

    func attachContinuation(_ cont: AsyncStream<FlowAudioPacket>.Continuation) {
        lock.lock()
        continuation = cont
        lock.unlock()
    }

    func configure(inputSampleRate: Double, whisperMode: Bool, preRollDurationMs: Int) {
        lock.lock()
        preconditioner.whisperMode = whisperMode
        preconditioner.configure(inputSampleRate: inputSampleRate)
        preRoll.setDurationMs(preRollDurationMs)
        lock.unlock()
    }

    func setWhisperMode(_ enabled: Bool) {
        lock.lock()
        preconditioner.whisperMode = enabled
        lock.unlock()
    }

    /// Atomically drains the 300/500 ms pre-roll ring buffer (already Float32-preconditioned & TPDF-dithered!),
    /// arms live forwarding for `generation`, and enqueues pre-roll ahead of live audio in strict FIFO order.
    func beginForwarding(generation: UInt64, whisperMode: Bool) {
        lock.lock()
        preconditioner.whisperMode = whisperMode
        activeGeneration = generation
        shouldForward = true
        pcmAccumulator.removeAll(keepingCapacity: true)

        let preRollData = preRoll.drain()
        var initialChunks: [Data] = []
        if !preRollData.isEmpty {
            pcmAccumulator.append(preRollData)
            while pcmAccumulator.count >= chunkByteSize {
                let chunk = Data(pcmAccumulator.prefix(chunkByteSize))
                pcmAccumulator.removeFirst(chunkByteSize)
                initialChunks.append(chunk)
            }
        }
        let cont = continuation
        lock.unlock()

        for chunk in initialChunks {
            cont?.yield(.pcm(generation: generation, data: chunk, rms: 0.04))
        }
    }

    /// Stops live forwarding, flushes the preconditioner's 5 ms lookahead + partial 10 ms AGC frame +
    /// remaining <80 ms accumulator tail into the serial queue, and yields a flush barrier so `finishDictation`
    /// knows EVERY byte reached `ViskStreamClient` in exact FIFO order.
    func stopForwardingAndEnqueueBarrier(
        generation: UInt64,
        barrierContinuation: CheckedContinuation<Void, Never>
    ) {
        lock.lock()
        shouldForward = false
        preRoll.clear()

        var tailChunks: [Data] = []
        if activeGeneration == generation {
            preconditioner.flush { pcmBytes, _ in
                if let base = pcmBytes.baseAddress, pcmBytes.count > 0 {
                    pcmAccumulator.append(base.assumingMemoryBound(to: UInt8.self), count: pcmBytes.count)
                }
            }
            while pcmAccumulator.count >= chunkByteSize {
                let chunk = Data(pcmAccumulator.prefix(chunkByteSize))
                pcmAccumulator.removeFirst(chunkByteSize)
                tailChunks.append(chunk)
            }
            if pcmAccumulator.count >= 2 {
                let evenCount = pcmAccumulator.count - (pcmAccumulator.count % 2)
                tailChunks.append(Data(pcmAccumulator.prefix(evenCount)))
            }
        }
        pcmAccumulator.removeAll(keepingCapacity: false)
        let cont = continuation
        lock.unlock()

        for chunk in tailChunks where !chunk.isEmpty {
            cont?.yield(.pcm(generation: generation, data: chunk, rms: 0))
        }
        if let cont {
            cont.yield(.flushBarrier(generation: generation, continuation: barrierContinuation))
        } else {
            barrierContinuation.resume()
        }
    }

    func cancelForwarding() {
        lock.lock()
        shouldForward = false
        pcmAccumulator.removeAll(keepingCapacity: false)
        preRoll.clear()
        lock.unlock()
    }

    /// Invoked on CoreAudio's real-time tap thread (zero-allocation Float32 preconditioner + TPDF dither).
    func handleTapBuffer(_ buffer: AVAudioPCMBuffer) {
        lock.lock()
        var readyChunks: [Data] = []
        var latestRMS: Float = 0
        let forwarding = shouldForward
        let gen = activeGeneration
        let cont = continuation

        preconditioner.process(buffer: buffer) { pcmBytes, postAGCRMS in
            latestRMS = postAGCRMS
            if forwarding {
                if let base = pcmBytes.baseAddress {
                    pcmAccumulator.append(base.assumingMemoryBound(to: UInt8.self), count: pcmBytes.count)
                }
                while pcmAccumulator.count >= chunkByteSize {
                    let chunk = Data(pcmAccumulator.prefix(chunkByteSize))
                    pcmAccumulator.removeFirst(chunkByteSize)
                    readyChunks.append(chunk)
                }
            } else {
                // Keep rolling 300 ms (built-in) or 500 ms (AirPods) pre-roll warm in standby!
                preRoll.write(pcmBytes)
            }
        }
        lock.unlock()

        if forwarding && !readyChunks.isEmpty, let cont {
            for chunk in readyChunks {
                cont.yield(.pcm(generation: gen, data: chunk, rms: latestRMS))
            }
        }
    }
}

// MARK: - Crisp 1-Tap Native iOS Feedback Banner (Displayed on visk://start-session)

@MainActor
private final class ViskFlowReadyBannerPresenter {
    private var bannerView: UIView?
    private var dismissTimer: Timer?

    func show(subtitle: String = "Swipe Home bar or tap < Back top-left") {
        dismiss(animated: false)

        guard UIApplication.shared.applicationState == .active,
              let windowScene = UIApplication.shared.connectedScenes
                .compactMap({ $0 as? UIWindowScene })
                .first(where: { $0.activationState == .foregroundActive }) ?? UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).first,
              let window = windowScene.windows.first(where: { $0.isKeyWindow }) ?? windowScene.windows.first else {
            return
        }

        let blur = UIVisualEffectView(effect: UIBlurEffect(style: .systemChromeMaterialDark))
        blur.translatesAutoresizingMaskIntoConstraints = false
        blur.layer.cornerRadius = 22
        blur.layer.cornerCurve = .continuous
        blur.clipsToBounds = true
        blur.layer.borderWidth = 0.75
        blur.layer.borderColor = UIColor(red: 1.0, green: 0.69, blue: 0.18, alpha: 0.45).cgColor

        let dot = UIView()
        dot.translatesAutoresizingMaskIntoConstraints = false
        dot.backgroundColor = UIColor(red: 1.0, green: 0.69, blue: 0.18, alpha: 1.0)
        dot.layer.cornerRadius = 5
        dot.layer.shadowColor = UIColor(red: 1.0, green: 0.37, blue: 0.27, alpha: 1.0).cgColor
        dot.layer.shadowOpacity = 0.85
        dot.layer.shadowRadius = 6
        dot.layer.shadowOffset = .zero

        let titleLabel = UILabel()
        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        titleLabel.text = "Flow Session Ready"
        titleLabel.font = .systemFont(ofSize: 14, weight: .semibold)
        titleLabel.textColor = .white

        let subLabel = UILabel()
        subLabel.translatesAutoresizingMaskIntoConstraints = false
        subLabel.text = subtitle
        subLabel.font = .systemFont(ofSize: 12, weight: .medium)
        subLabel.textColor = UIColor.white.withAlphaComponent(0.78)
        subLabel.numberOfLines = 2

        let textStack = UIStackView(arrangedSubviews: [titleLabel, subLabel])
        textStack.translatesAutoresizingMaskIntoConstraints = false
        textStack.axis = .vertical
        textStack.spacing = 2

        let dismissIcon = UIImageView(image: UIImage(systemName: "checkmark.circle.fill"))
        dismissIcon.translatesAutoresizingMaskIntoConstraints = false
        dismissIcon.tintColor = UIColor(red: 1.0, green: 0.69, blue: 0.18, alpha: 1.0)
        dismissIcon.contentMode = .scaleAspectFit

        let content = blur.contentView
        content.addSubview(dot)
        content.addSubview(textStack)
        content.addSubview(dismissIcon)

        NSLayoutConstraint.activate([
            dot.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 15),
            dot.centerYAnchor.constraint(equalTo: content.centerYAnchor),
            dot.widthAnchor.constraint(equalToConstant: 10),
            dot.heightAnchor.constraint(equalToConstant: 10),

            textStack.leadingAnchor.constraint(equalTo: dot.trailingAnchor, constant: 11),
            textStack.topAnchor.constraint(equalTo: content.topAnchor, constant: 11),
            textStack.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -11),

            dismissIcon.leadingAnchor.constraint(equalTo: textStack.trailingAnchor, constant: 10),
            dismissIcon.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -14),
            dismissIcon.centerYAnchor.constraint(equalTo: content.centerYAnchor),
            dismissIcon.widthAnchor.constraint(equalToConstant: 22),
            dismissIcon.heightAnchor.constraint(equalToConstant: 22)
        ])

        let tap = UITapGestureRecognizer(target: self, action: #selector(handleTap))
        blur.addGestureRecognizer(tap)

        window.addSubview(blur)
        NSLayoutConstraint.activate([
            blur.topAnchor.constraint(equalTo: window.safeAreaLayoutGuide.topAnchor, constant: 8),
            blur.leadingAnchor.constraint(greaterThanOrEqualTo: window.leadingAnchor, constant: 16),
            blur.trailingAnchor.constraint(lessThanOrEqualTo: window.trailingAnchor, constant: -16),
            blur.centerXAnchor.constraint(equalTo: window.centerXAnchor)
        ])

        blur.alpha = 0
        blur.transform = CGAffineTransform(translationX: 0, y: -18)
        self.bannerView = blur

        UIView.animate(
            withDuration: 0.32,
            delay: 0,
            usingSpringWithDamping: 0.82,
            initialSpringVelocity: 0.5,
            options: [.allowUserInteraction]
        ) {
            blur.alpha = 1
            blur.transform = .identity
        }

        dismissTimer = Timer.scheduledTimer(withTimeInterval: 7.0, repeats: false) { [weak self] _ in
            Task { @MainActor in
                self?.dismiss(animated: true)
            }
        }
    }

    func dismiss(animated: Bool = true) {
        dismissTimer?.invalidate()
        dismissTimer = nil
        guard let view = bannerView else { return }
        bannerView = nil
        if animated {
            UIView.animate(withDuration: 0.22, animations: {
                view.alpha = 0
                view.transform = CGAffineTransform(translationX: 0, y: -14)
            }, completion: { _ in
                view.removeFromSuperview()
            })
        } else {
            view.removeFromSuperview()
        }
    }

    @objc private func handleTap() {
        dismiss(animated: true)
    }
}

// MARK: - KVO Observer for AVCaptureDevice.activeMicrophoneMode

private final class MicModeKVOObserver: NSObject, @unchecked Sendable {
    private let onChange: @Sendable () -> Void

    init(onChange: @escaping @Sendable () -> Void) {
        self.onChange = onChange
        super.init()
        AVCaptureDevice.addObserver(
            self,
            forKeyPath: "activeMicrophoneMode",
            options: [.new],
            context: nil
        )
    }

    deinit {
        AVCaptureDevice.removeObserver(self, forKeyPath: "activeMicrophoneMode")
    }

    override func observeValue(
        forKeyPath keyPath: String?,
        of object: Any?,
        change: [NSKeyValueChangeKey: Any]?,
        context: UnsafeMutableRawPointer?
    ) {
        if keyPath == "activeMicrophoneMode" {
            onChange()
        }
    }
}

// MARK: - FlowAudioSessionManager

@MainActor
@Observable
public final class FlowAudioSessionManager {
    public static let shared = FlowAudioSessionManager()

    public private(set) var isSessionActive = false
    public private(set) var isDictating = false
    public private(set) var isProcessing = false
    public private(set) var rmsLevel: Float = 0
    public private(set) var partialText: String = ""
    public private(set) var lastTranscript: String = ""
    public private(set) var statusMessage: String = "Flow Session standby"

    // Live AirPods Pro 3 & Mic Telemetry
    public private(set) var activeInputPortName: String = "iPhone Microphone"
    public private(set) var activeInputIsBluetooth: Bool = false
    public private(set) var activeSampleRateHz: Double = 48_000
    public private(set) var bluetoothHighQualitySupported: Bool = false
    public private(set) var bluetoothHighQualityEnabled: Bool = false
    public private(set) var activeMicrophoneMode: AVCaptureDevice.MicrophoneMode = .standard

    /// Human-readable active microphone & capture quality badge (e.g., "AirPods Pro 3 · 48 kHz Studio").
    public var activeInputBadgeText: String {
        let khz = activeSampleRateHz >= 1000 ? Int((activeSampleRateHz / 1000.0).rounded()) : 48
        if activeInputIsBluetooth {
            if bluetoothHighQualityEnabled {
                return "\(activeInputPortName) · \(khz) kHz Studio"
            }
            return "\(activeInputPortName) · \(khz) kHz"
        }
        return "\(activeInputPortName) · \(khz) kHz"
    }

    public var microphoneModeDisplayName: String {
        switch activeMicrophoneMode {
        case .standard: return "Standard"
        case .wideSpectrum: return "Wide Spectrum"
        case .voiceIsolation: return "Voice Isolation"
        @unknown default: return "Standard"
        }
    }

    private let streamClient = ViskStreamClient()
    private let audioPipeline = ViskFlowAudioPipeline()
    private let bannerPresenter = ViskFlowReadyBannerPresenter()
    private var audioEngine: AVAudioEngine?
    private var packetConsumerTask: Task<Void, Never>?

    private var commandObserver: ViskDarwinObserver?
    private var micModeObserver: MicModeKVOObserver?
    private var heartbeatTimer: Timer?
    private var idleExpiryDate: Date = Date()
    private var activeSequenceID: String = ""
    private var activeStreamGeneration: UInt64?
    private var dictationStartTime: CFAbsoluteTime = 0
    private var lastProcessedCommandID: String = ""
    private var activeLanguageCode: String = KeyboardLanguage.danish.rawValue
    private var lastTerminalIPCState: ViskIPCState?
    private var notificationTokens: [NSObjectProtocol] = []
    private var configuredWhisperMode: Bool = false
    private var configuredPreferBuiltInMic: Bool = false

    #if canImport(ActivityKit)
    private var liveActivityID: String?
    #endif

    private init() {
        startPacketConsumer()
        registerAudioSessionObservers()
        refreshRouteAndMicModeTelemetry()

        commandObserver = ViskDarwinObserver(name: ViskConstants.darwinCommandNotification) { [weak self] in
            Task { @MainActor in
                self?.handleIncomingIPCCommand()
            }
        }
        micModeObserver = MicModeKVOObserver { [weak self] in
            Task { @MainActor in
                self?.refreshRouteAndMicModeTelemetry()
            }
        }
    }

    public func requestMicrophonePermission() async -> Bool {
        await withCheckedContinuation { continuation in
            AVAudioApplication.requestRecordPermission { granted in
                continuation.resume(returning: granted)
            }
        }
    }

    /// Refreshes active input port name, Bluetooth High Quality Recording capability/enabled state,
    /// hardware sample rate, and system `AVCaptureDevice.activeMicrophoneMode`.
    public func refreshRouteAndMicModeTelemetry() {
        let session = AVAudioSession.sharedInstance()
        activeMicrophoneMode = AVCaptureDevice.activeMicrophoneMode
        if session.sampleRate > 0 {
            activeSampleRateHz = session.sampleRate
        }

        if let port = session.currentRoute.inputs.first {
            activeInputPortName = port.portName.isEmpty ? "iPhone Microphone" : port.portName
            activeInputIsBluetooth = Self.isBluetoothPort(port)
            if #available(iOS 26.0, *), let ext = port.bluetoothMicrophoneExtension {
                bluetoothHighQualitySupported = ext.highQualityRecording.isSupported
                bluetoothHighQualityEnabled = ext.highQualityRecording.isEnabled
            } else {
                bluetoothHighQualitySupported = false
                bluetoothHighQualityEnabled = false
            }
        } else if let btPort = session.availableInputs?.first(where: { Self.isBluetoothPort($0) }) {
            activeInputPortName = btPort.portName
            activeInputIsBluetooth = true
            if #available(iOS 26.0, *), let ext = btPort.bluetoothMicrophoneExtension {
                bluetoothHighQualitySupported = ext.highQualityRecording.isSupported
                bluetoothHighQualityEnabled = ext.highQualityRecording.isEnabled
            } else {
                bluetoothHighQualitySupported = false
                bluetoothHighQualityEnabled = false
            }
        } else {
            activeInputPortName = "iPhone Microphone"
            activeInputIsBluetooth = false
            bluetoothHighQualitySupported = false
            bluetoothHighQualityEnabled = false
        }
    }

    /// Live-applies settings changes (e.g., toggling Whisper Mode or "Prefer iPhone Mic When Whispering" in SetupView).
    public func applySettingsUpdate(_ settings: ViskSettings) async {
        audioPipeline.setWhisperMode(settings.whisperMode)
        guard isSessionActive else {
            refreshRouteAndMicModeTelemetry()
            return
        }
        let needsSessionReconfig =
            (configuredWhisperMode != settings.whisperMode) ||
            (configuredPreferBuiltInMic != settings.preferBuiltInMicInWhisperMode)
        guard needsSessionReconfig else { return }

        do {
            try configureAndActivateAudioSession(settings: settings)
            try startAudioEngine(settings: settings)
            refreshRouteAndMicModeTelemetry()
        } catch {
            statusMessage = "Audio reconfiguration failed: \(error.localizedDescription)"
        }
    }

    public func startFlowSession(autoStartDictation: Bool = false) async {
        let granted = await requestMicrophonePermission()
        guard granted else {
            statusMessage = "Microphone permission required"
            return
        }

        let settings = ViskSettingsStore.shared.load()
        idleExpiryDate = Date().addingTimeInterval(TimeInterval(max(1, settings.flowIdleTimeoutMinutes) * 60))

        do {
            try configureAndActivateAudioSession(settings: settings)
            if audioEngine?.isRunning != true
                || configuredWhisperMode != settings.whisperMode
                || configuredPreferBuiltInMic != settings.preferBuiltInMicInWhisperMode {
                try startAudioEngine(settings: settings)
            }
            refreshRouteAndMicModeTelemetry()

            isSessionActive = true
            let readyText = "Flow Session Ready — swipe Home bar or tap < Back top-left"
            statusMessage = readyText

            await streamClient.prewarm(settings: settings)
            startHeartbeat()
            startOrUpdateLiveActivity(phase: isDictating ? .listening : .ready, serverLabel: settings.shortHostLabel)
            publishCurrentIPCState(phase: isDictating ? .listening : .idle, notify: true)

            if settings.hapticsEnabled && !settings.whisperMode {
                UINotificationFeedbackGenerator().notificationOccurred(.success)
            }

            if UIApplication.shared.applicationState == .active {
                bannerPresenter.show(subtitle: "Swipe Home bar or tap < Back top-left")
            }
            _ = autoStartDictation
        } catch {
            statusMessage = "Audio session failed: \(error.localizedDescription)"
            stopFlowSession()
        }
    }

    public func stopFlowSession() {
        audioPipeline.cancelForwarding()
        bannerPresenter.dismiss(animated: true)
        heartbeatTimer?.invalidate()
        heartbeatTimer = nil
        lastTerminalIPCState = nil

        if let engine = audioEngine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            audioEngine = nil
        }
        let session = AVAudioSession.sharedInstance()
        try? session.setPrefersNoInterruptionsFromSystemAlerts(false)
        try? session.setActive(false, options: .notifyOthersOnDeactivation)

        let gen = activeStreamGeneration
        activeStreamGeneration = nil
        isSessionActive = false
        isDictating = false
        isProcessing = false
        rmsLevel = 0
        partialText = ""
        statusMessage = "Flow Session stopped"
        refreshRouteAndMicModeTelemetry()

        Task {
            await streamClient.cancelStream(generation: gen)
            await endAllLiveActivities()
        }
        publishCurrentIPCState(phase: .idle, notify: true)
    }

    public func toggleDictationLocally() async {
        if !isSessionActive {
            await startFlowSession(autoStartDictation: false)
            guard isSessionActive else { return }
            let settings = ViskSettingsStore.shared.load()
            await beginDictation(
                sequenceID: UUID().uuidString,
                languageCode: settings.language.rawValue,
                contextBefore: nil
            )
            return
        }
        if isDictating {
            await finishDictation()
        } else {
            let settings = ViskSettingsStore.shared.load()
            await beginDictation(
                sequenceID: UUID().uuidString,
                languageCode: settings.language.rawValue,
                contextBefore: nil
            )
        }
    }

    // MARK: - First-Class AirPods Pro 3 (iOS 26/27) & Built-In Mic AVAudioSession Configuration

    private static func isBluetoothPort(_ port: AVAudioSessionPortDescription?) -> Bool {
        guard let port else { return false }
        if port.portType == .bluetoothHFP || port.portType == .bluetoothLE || port.portType == .bluetoothA2DP {
            return true
        }
        if #available(iOS 26.0, *), port.bluetoothMicrophoneExtension != nil {
            return true
        }
        return false
    }

    private func configureAndActivateAudioSession(settings: ViskSettings) throws {
        let session = AVAudioSession.sharedInstance()
        configuredWhisperMode = settings.whisperMode
        configuredPreferBuiltInMic = settings.preferBuiltInMicInWhisperMode

        let forceBuiltInMic = settings.whisperMode && settings.preferBuiltInMicInWhisperMode

        if forceBuiltInMic {
            // Explicit user override: capture from built-in iPhone MEMS mic in uncolored `.measurement` mode!
            try session.setCategory(
                .playAndRecord,
                mode: .measurement,
                options: [.mixWithOthers, .defaultToSpeaker]
            )
            if let builtIn = session.availableInputs?.first(where: { $0.portType == .builtInMic }) {
                try? session.setPreferredInput(builtIn)
            }
            try? session.setPreferredSampleRate(48_000)
            try? session.setPreferredIOBufferDuration(0.02)
            try? session.setPrefersNoInterruptionsFromSystemAlerts(true)
            try session.setActive(true)
            if session.isInputGainSettable {
                try? session.setInputGain(1.0)
            }
            refreshRouteAndMicModeTelemetry()
            return
        }

        // Default AirPods Pro 3-first path (iOS 26/27):
        // CRITICAL SDK REQUIREMENT: `AVAudioSessionCategoryOptionBluetoothHighQualityRecording` ONLY activates
        // with `mode: .default` (`.measurement` disables it!). Request `.bluetoothHighQualityRecording` +
        // `.allowBluetoothHFP` so AirPods Pro 3 get 48 kHz Studio Recording wherever supported and gracefully
        // fall back to 24 kHz AAC-ELD / 16 kHz mSBC HFP without breaking!
        let btOptions: AVAudioSession.CategoryOptions
        if #available(iOS 26.0, *) {
            btOptions = [.bluetoothHighQualityRecording, .allowBluetoothHFP, .mixWithOthers, .defaultToSpeaker]
        } else {
            btOptions = [.allowBluetoothHFP, .mixWithOthers, .defaultToSpeaker]
        }

        try? session.setPreferredInput(nil)
        try session.setCategory(.playAndRecord, mode: .default, options: btOptions)
        try? session.setPreferredSampleRate(48_000)
        try? session.setPreferredIOBufferDuration(0.02)
        try? session.setPrefersNoInterruptionsFromSystemAlerts(true)
        try session.setActive(true)

        // Check whether a Bluetooth / AirPods microphone is actually connected on this route.
        let activeInput = session.currentRoute.inputs.first
        let hasBluetoothMic = Self.isBluetoothPort(activeInput)
            || (session.availableInputs?.contains(where: { Self.isBluetoothPort($0) }) ?? false)

        if !hasBluetoothMic {
            // No Bluetooth mic connected: switch to pure uncolored `.measurement` mode for the iPhone MEMS mic
            // while keeping `.allowBluetoothHFP` so plugging/putting in AirPods triggers a clean route change!
            try session.setCategory(
                .playAndRecord,
                mode: .measurement,
                options: [.allowBluetoothHFP, .mixWithOthers, .defaultToSpeaker]
            )
            try? session.setPreferredSampleRate(48_000)
            try? session.setPreferredIOBufferDuration(0.02)
            try session.setActive(true)
            if settings.whisperMode && session.isInputGainSettable {
                try? session.setInputGain(1.0)
            }
        }

        refreshRouteAndMicModeTelemetry()
    }

    private func startAudioEngine(settings: ViskSettings) throws {
        if let existing = audioEngine {
            existing.inputNode.removeTap(onBus: 0)
            existing.stop()
            audioEngine = nil
        }

        let engine = AVAudioEngine()
        let inputNode = engine.inputNode
        // NEVER enable `inputNode.setVoiceProcessingEnabled(true)` — kills whispers & breaks Bluetooth HQR!
        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            throw NSError(domain: "ViskFlow", code: -1, userInfo: [NSLocalizedDescriptionKey: "No audio input available"])
        }

        // 500 ms rolling pre-roll for AirPods/Bluetooth (compensates for HQR latency + H2 gate attack);
        // 300 ms rolling pre-roll for built-in iPhone mic.
        let isBT = Self.isBluetoothPort(AVAudioSession.sharedInstance().currentRoute.inputs.first)
        let preRollMs = isBT ? 500 : 300
        audioPipeline.configure(
            inputSampleRate: inputFormat.sampleRate,
            whisperMode: settings.whisperMode,
            preRollDurationMs: preRollMs
        )
        let pipeline = self.audioPipeline

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { buffer, _ in
            pipeline.handleTapBuffer(buffer)
        }

        engine.prepare()
        try engine.start()
        self.audioEngine = engine
        if inputFormat.sampleRate > 0 {
            activeSampleRateHz = inputFormat.sampleRate
        }
    }

    private func startPacketConsumer() {
        let stream = AsyncStream<FlowAudioPacket> { continuation in
            self.audioPipeline.attachContinuation(continuation)
        }
        let client = self.streamClient
        packetConsumerTask = Task { [weak self] in
            for await packet in stream {
                switch packet {
                case .pcm(let generation, let data, let rms):
                    await client.sendPCMChunk(data, generation: generation)
                    await MainActor.run { [weak self] in
                        guard let self,
                              self.isDictating,
                              !self.isProcessing,
                              self.activeStreamGeneration == generation else { return }
                        self.rmsLevel = rms
                        self.publishCurrentIPCState(phase: .listening, notify: true)
                    }
                case .flushBarrier(_, let continuation):
                    continuation.resume()
                }
            }
        }
    }

    // MARK: - Audio Interruptions & Route Changes (AirPods Pro 3 Connect / Disconnect!)

    private func registerAudioSessionObservers() {
        let nc = NotificationCenter.default

        let interruptionToken = nc.addObserver(
            forName: AVAudioSession.interruptionNotification,
            object: AVAudioSession.sharedInstance(),
            queue: .main
        ) { [weak self] notification in
            let typeRaw = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            let optionsRaw = notification.userInfo?[AVAudioSessionInterruptionOptionKey] as? UInt
            Task { @MainActor in
                self?.handleAudioInterruption(typeRaw: typeRaw, optionsRaw: optionsRaw)
            }
        }

        let routeToken = nc.addObserver(
            forName: AVAudioSession.routeChangeNotification,
            object: AVAudioSession.sharedInstance(),
            queue: .main
        ) { [weak self] notification in
            let reasonRaw = notification.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
            Task { @MainActor in
                self?.handleAudioRouteChange(reasonRaw: reasonRaw)
            }
        }

        let resetToken = nc.addObserver(
            forName: AVAudioSession.mediaServicesWereResetNotification,
            object: AVAudioSession.sharedInstance(),
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                await self?.recoverAfterMediaServicesReset()
            }
        }

        let bgToken = nc.addObserver(
            forName: UIApplication.didEnterBackgroundNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.bannerPresenter.dismiss(animated: false)
            }
        }

        let activeToken = nc.addObserver(
            forName: UIApplication.didBecomeActiveNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.refreshRouteAndMicModeTelemetry()
            }
        }

        notificationTokens = [interruptionToken, routeToken, resetToken, bgToken, activeToken]
    }

    private func handleAudioInterruption(typeRaw: UInt?, optionsRaw: UInt?) {
        guard isSessionActive,
              let typeRaw,
              let type = AVAudioSession.InterruptionType(rawValue: typeRaw) else {
            return
        }

        switch type {
        case .began:
            audioEngine?.pause()
            if isDictating && !isProcessing {
                statusMessage = "Audio interrupted — finalizing…"
                Task { await finishDictation() }
            } else {
                statusMessage = "Flow Session paused (audio interruption)"
            }
        case .ended:
            let options = AVAudioSession.InterruptionOptions(rawValue: optionsRaw ?? 0)
            Task { @MainActor [weak self] in
                guard let self, self.isSessionActive else { return }
                do {
                    let settings = ViskSettingsStore.shared.load()
                    try self.configureAndActivateAudioSession(settings: settings)
                    try self.startAudioEngine(settings: settings)
                    await self.streamClient.prewarm(settings: settings)
                    self.statusMessage = options.contains(.shouldResume)
                        ? "Flow Session active (\(settings.shortHostLabel))"
                        : "Flow Session resumed (\(settings.shortHostLabel))"
                    self.publishCurrentIPCState(phase: self.isDictating ? .listening : .idle, notify: true)
                    self.updateLiveActivity()
                } catch {
                    self.statusMessage = "Resume audio failed: \(error.localizedDescription)"
                }
            }
        @unknown default:
            break
        }
    }

    private func handleAudioRouteChange(reasonRaw: UInt?) {
        refreshRouteAndMicModeTelemetry()
        guard isSessionActive,
              let reasonRaw,
              let reason = AVAudioSession.RouteChangeReason(rawValue: reasonRaw) else {
            return
        }

        switch reason {
        case .newDeviceAvailable, .oldDeviceUnavailable, .override, .wakeFromSleep, .routeConfigurationChange, .noSuitableRouteForCategory:
            // AirPods Pro 3 connected/disconnected or hardware sample rate changed (48 kHz Studio <-> 24/16 kHz HFP <-> Built-In).
            // Rebuild AVAudioSession + AVAudioEngine tap seamlessly without dropping an active dictation stream!
            do {
                let settings = ViskSettingsStore.shared.load()
                try configureAndActivateAudioSession(settings: settings)
                try startAudioEngine(settings: settings)
                if !isDictating {
                    statusMessage = "Flow Session active (\(activeInputBadgeText))"
                }
                publishCurrentIPCState(
                    phase: isProcessing ? .processing : (isDictating ? .listening : .idle),
                    notify: false
                )
            } catch {
                statusMessage = "Audio route switch failed: \(error.localizedDescription)"
            }
        default:
            break
        }
    }

    private func recoverAfterMediaServicesReset() async {
        guard isSessionActive else { return }
        do {
            let settings = ViskSettingsStore.shared.load()
            try configureAndActivateAudioSession(settings: settings)
            try startAudioEngine(settings: settings)
            await streamClient.prewarm(settings: settings)
            statusMessage = "Flow Session recovered (\(settings.shortHostLabel))"
            publishCurrentIPCState(phase: .idle, notify: true)
        } catch {
            statusMessage = "Media reset recovery failed: \(error.localizedDescription)"
            stopFlowSession()
        }
    }

    // MARK: - Dictation Lifecycle

    private func beginDictation(
        sequenceID: String,
        languageCode: String,
        contextBefore: String?,
        whisperModeOverride: Bool? = nil
    ) async {
        var settings = ViskSettingsStore.shared.load()
        if let whisperModeOverride {
            settings.whisperMode = whisperModeOverride
        }
        idleExpiryDate = Date().addingTimeInterval(TimeInterval(max(1, settings.flowIdleTimeoutMinutes) * 60))

        // Ensure audio session & engine match current Whisper / AirPods settings (recovers from silent OS pause too).
        let needsReconfig = audioEngine?.isRunning != true
            || configuredWhisperMode != settings.whisperMode
            || configuredPreferBuiltInMic != settings.preferBuiltInMicInWhisperMode
        if needsReconfig {
            do {
                try configureAndActivateAudioSession(settings: settings)
                try startAudioEngine(settings: settings)
            } catch {
                activeSequenceID = sequenceID
                statusMessage = error.localizedDescription
                publishErrorIPCState(error.localizedDescription)
                return
            }
        }
        refreshRouteAndMicModeTelemetry()

        lastTerminalIPCState = nil
        activeSequenceID = sequenceID
        activeLanguageCode = languageCode
        dictationStartTime = CFAbsoluteTimeGetCurrent()
        partialText = ""
        isDictating = true
        isProcessing = false
        statusMessage = settings.whisperMode ? "Whispering…" : "Listening…"

        guard settings.webSocketStreamURL != nil else {
            isDictating = false
            statusMessage = ViskStreamError.invalidURL.localizedDescription
            publishErrorIPCState(ViskStreamError.invalidURL.localizedDescription)
            return
        }

        // Open buffered stream immediately (zero network wait!), drain 300/500ms pre-roll + start live forwarding!
        let gen = await streamClient.beginBufferedSession(
            settings: settings,
            languageCode: languageCode,
            contextBefore: contextBefore
        ) { [weak self] partial in
            Task { @MainActor in
                guard let self, self.isDictating, self.activeSequenceID == sequenceID else { return }
                self.partialText = partial
                self.publishCurrentIPCState(phase: .listening, notify: true)
                self.updateLiveActivity()
            }
        }

        activeStreamGeneration = gen
        audioPipeline.beginForwarding(generation: gen, whisperMode: settings.whisperMode)
        publishCurrentIPCState(phase: .listening, notify: true)
        updateLiveActivity()
    }

    private func finishDictation() async {
        guard isDictating, !isProcessing else { return }
        let seq = activeSequenceID
        guard let gen = activeStreamGeneration else {
            isDictating = false
            publishErrorIPCState("No active audio stream")
            return
        }

        isProcessing = true
        statusMessage = "Transcribing…"
        publishCurrentIPCState(phase: .processing, notify: true)
        updateLiveActivity()

        // Flush preconditioner lookahead + trailing <80ms tail and wait for FIFO delivery to ViskStreamClient!
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            audioPipeline.stopForwardingAndEnqueueBarrier(generation: gen, barrierContinuation: cont)
        }

        do {
            let result = try await streamClient.finishStream(generation: gen)
            guard activeSequenceID == seq else { return }

            activeStreamGeneration = nil
            isDictating = false
            isProcessing = false
            rmsLevel = 0
            lastTranscript = result.text
            statusMessage = "Inserted (\(result.totalMs ?? result.asrMs ?? 0) ms)"

            let now = Date().timeIntervalSince1970
            let completed = ViskIPCState(
                sessionActive: isSessionActive,
                sessionHeartbeatAt: now,
                phase: .completed,
                sequenceID: seq,
                rmsLevel: 0,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - dictationStartTime,
                partialText: result.text,
                finalText: result.text,
                rawText: result.raw,
                asrMs: result.asrMs,
                totalMs: result.totalMs,
                errorMessage: nil,
                updatedAt: now
            )
            lastTerminalIPCState = completed
            ViskIPC.shared.publishState(completed, notify: true)
            updateLiveActivity()
        } catch {
            guard activeSequenceID == seq else { return }
            activeStreamGeneration = nil
            isDictating = false
            isProcessing = false
            rmsLevel = 0
            statusMessage = error.localizedDescription
            publishErrorIPCState(error.localizedDescription)
            updateLiveActivity()
        }
    }

    private func cancelDictation() {
        let gen = activeStreamGeneration
        activeStreamGeneration = nil
        audioPipeline.cancelForwarding()
        lastTerminalIPCState = nil
        isDictating = false
        isProcessing = false
        rmsLevel = 0
        partialText = ""
        statusMessage = "Flow Session ready"
        Task { await streamClient.cancelStream(generation: gen) }
        publishCurrentIPCState(phase: .idle, notify: true)
        updateLiveActivity()
    }

    // MARK: - Darwin IPC Handling

    private func handleIncomingIPCCommand() {
        guard let cmd = ViskIPC.shared.readCommand(), cmd.id != lastProcessedCommandID else { return }
        lastProcessedCommandID = cmd.id

        switch cmd.kind {
        case .startDictation:
            Task {
                activeSequenceID = cmd.id
                if !isSessionActive {
                    await startFlowSession(autoStartDictation: false)
                }
                guard isSessionActive else {
                    publishErrorIPCState(statusMessage)
                    return
                }
                await beginDictation(
                    sequenceID: cmd.id,
                    languageCode: cmd.languageCode,
                    contextBefore: cmd.contextBefore,
                    whisperModeOverride: cmd.whisperMode
                )
            }
        case .stopDictation:
            Task { await finishDictation() }
        case .cancelDictation:
            cancelDictation()
        case .stopSession:
            stopFlowSession()
        case .ping:
            publishCurrentIPCState(phase: isProcessing ? .processing : (isDictating ? .listening : .idle), notify: true)
        }
    }

    private func startHeartbeat() {
        heartbeatTimer?.invalidate()
        heartbeatTimer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.isSessionActive else { return }
                if !self.isDictating && !self.isProcessing && Date() >= self.idleExpiryDate {
                    self.stopFlowSession()
                    return
                }
                self.publishHeartbeatIPCState()
                if self.isDictating || self.isProcessing {
                    self.updateLiveActivity()
                }
            }
        }
    }

    /// Publishes periodic heartbeat WITHOUT clobbering a recently published `.completed` or `.error`
    /// terminal result before the keyboard extension has read it!
    private func publishHeartbeatIPCState() {
        let now = Date().timeIntervalSince1970
        if !isDictating && !isProcessing, var terminal = lastTerminalIPCState {
            if (now - terminal.updatedAt) < 15.0 {
                terminal.sessionActive = isSessionActive
                terminal.sessionHeartbeatAt = isSessionActive ? now : 0
                ViskIPC.shared.publishState(terminal, notify: false)
                return
            } else {
                lastTerminalIPCState = nil
            }
        }
        publishCurrentIPCState(
            phase: isProcessing ? .processing : (isDictating ? .listening : .idle),
            notify: false
        )
    }

    private func publishCurrentIPCState(phase: ViskDictationPhase, notify: Bool) {
        let now = Date().timeIntervalSince1970
        let elapsed = isDictating ? max(0, CFAbsoluteTimeGetCurrent() - dictationStartTime) : 0
        let state = ViskIPCState(
            sessionActive: isSessionActive,
            sessionHeartbeatAt: isSessionActive ? now : 0,
            phase: phase,
            sequenceID: activeSequenceID,
            rmsLevel: rmsLevel,
            elapsedSeconds: elapsed,
            partialText: partialText,
            finalText: nil,
            rawText: nil,
            asrMs: nil,
            totalMs: nil,
            errorMessage: nil,
            updatedAt: now
        )
        ViskIPC.shared.publishState(state, notify: notify)
    }

    private func publishErrorIPCState(_ message: String) {
        let now = Date().timeIntervalSince1970
        let state = ViskIPCState(
            sessionActive: isSessionActive,
            sessionHeartbeatAt: isSessionActive ? now : 0,
            phase: .error,
            sequenceID: activeSequenceID,
            rmsLevel: 0,
            elapsedSeconds: 0,
            partialText: "",
            errorMessage: message,
            updatedAt: now
        )
        lastTerminalIPCState = state
        ViskIPC.shared.publishState(state, notify: true)
    }

    // MARK: - ActivityKit Live Activity (Dynamic Island)

    private func startOrUpdateLiveActivity(phase: ViskLivePhase, serverLabel: String) {
        #if canImport(ActivityKit)
        guard ActivityAuthorizationInfo().areActivitiesEnabled else { return }
        let contentState = ViskFlowAttributes.ContentState(
            phase: phase,
            rmsLevel: rmsLevel,
            partialPreview: partialText,
            elapsedSeconds: 0,
            languageBadge: activeLanguageCode.hasPrefix("en") ? "EN" : "DA"
        )

        if liveActivityID == nil,
           let existing = Activity<ViskFlowAttributes>.activities.first(where: { $0.activityState == .active }) {
            liveActivityID = existing.id
        }

        if let id = liveActivityID,
           Activity<ViskFlowAttributes>.activities.contains(where: { $0.id == id && $0.activityState == .active }) {
            Task.detached {
                await Self.updateActivity(id: id, state: contentState)
            }
        } else {
            let attributes = ViskFlowAttributes(sessionStartedAt: Date(), serverLabel: serverLabel)
            if let created = try? Activity.request(
                attributes: attributes,
                content: ActivityContent(state: contentState, staleDate: nil),
                pushType: nil
            ) {
                liveActivityID = created.id
            }
        }
        #endif
    }

    private func updateLiveActivity() {
        #if canImport(ActivityKit)
        guard let id = liveActivityID else { return }
        let phase: ViskLivePhase = isProcessing ? .processing : (isDictating ? .listening : .ready)
        let elapsed = isDictating ? max(0, Int(CFAbsoluteTimeGetCurrent() - dictationStartTime)) : 0
        let contentState = ViskFlowAttributes.ContentState(
            phase: phase,
            rmsLevel: rmsLevel,
            partialPreview: partialText,
            elapsedSeconds: elapsed,
            languageBadge: activeLanguageCode.hasPrefix("en") ? "EN" : "DA"
        )
        Task.detached {
            await Self.updateActivity(id: id, state: contentState)
        }
        #endif
    }

    private func endAllLiveActivities() async {
        #if canImport(ActivityKit)
        liveActivityID = nil
        await Self.endAllActivities()
        #endif
    }

    #if canImport(ActivityKit)
    private nonisolated static func updateActivity(id: String, state: ViskFlowAttributes.ContentState) async {
        guard let activity = Activity<ViskFlowAttributes>.activities.first(where: { $0.id == id }) else { return }
        await activity.update(ActivityContent(state: state, staleDate: nil))
    }

    private nonisolated static func endAllActivities() async {
        for activity in Activity<ViskFlowAttributes>.activities {
            await activity.end(nil, dismissalPolicy: .immediate)
        }
    }
    #endif
}
