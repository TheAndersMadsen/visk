import Foundation

public struct ViskTranscriptionResult: Sendable, Equatable {
    public let text: String
    public let raw: String
    public let asrMs: Int?
    public let totalMs: Int?

    public init(text: String, raw: String? = nil, asrMs: Int? = nil, totalMs: Int? = nil) {
        self.text = text
        self.raw = raw ?? text
        self.asrMs = asrMs
        self.totalMs = totalMs
    }
}

public struct ViskHealthStatus: Sendable, Equatable {
    public let ok: Bool
    public let latencyMs: Int
    public let modelName: String
    public let detail: String

    public init(ok: Bool, latencyMs: Int, modelName: String, detail: String) {
        self.ok = ok
        self.latencyMs = latencyMs
        self.modelName = modelName
        self.detail = detail
    }
}

public enum ViskStreamError: LocalizedError, Sendable {
    case invalidURL
    case notConnected
    case serverError(String)
    case emptyAudio
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .invalidURL: return "Invalid Visk server URL."
        case .notConnected: return "Not connected to Visk server."
        case .serverError(let msg): return msg
        case .emptyAudio: return "No audio recorded."
        case .cancelled: return "Dictation cancelled."
        }
    }
}

public actor ViskStreamClient {
    private enum StreamPhase: Equatable {
        case idle
        case starting(generation: UInt64)
        case streaming(generation: UInt64)
        case finishing(generation: UInt64)
    }

    private let session: URLSession
    private var webSocketTask: URLSessionWebSocketTask?
    private var activeSocketID: UUID?
    private var connectedURL: URL?
    private var connectedToken: String = ""
    private var receiveTask: Task<Void, Never>?
    private var handshakeTask: Task<Void, Never>?
    private var flushTask: Task<Void, Never>?
    private var finalTimeoutTask: Task<Void, Never>?

    private var streamGeneration: UInt64 = 0
    private var phase: StreamPhase = .idle
    private var partialHandler: (@Sendable (String) -> Void)?
    private var finalContinuation: (generation: UInt64, continuation: CheckedContinuation<ViskTranscriptionResult, Error>)?
    private var pendingFinalResult: (generation: UInt64, result: Result<ViskTranscriptionResult, Error>)?

    private var recordedPCM = Data()
    private var pendingChunks: [Data] = []
    private var currentSettings = ViskSettings()
    private var currentLanguage = KeyboardLanguage.danish.rawValue
    private var currentContextBefore: String?
    private var socketHealthy = false
    private var lastSocketActivityAt: CFAbsoluteTime = 0
    private var lastTransportWasWebSocket = false

    private let maxFallbackPCMBytes = 4_800_000 // ~2.5 min of 16kHz Int16 mono
    private let maxIdleSocketAgeSeconds: CFAbsoluteTime = 45.0

    public init() {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 15
        config.timeoutIntervalForResource = 90
        config.waitsForConnectivity = false
        self.session = URLSession(configuration: config)
    }

    /// True when the most recent completed dictation succeeded over WebSocket (useful for diagnostics/tests).
    public func lastUsedWebSocketTransport() -> Bool {
        lastTransportWasWebSocket
    }

    public func prewarm(settings: ViskSettings) {
        guard let wsURL = settings.webSocketStreamURL else { return }
        let token = settings.trimmedBearerToken
        if canReuseCurrentSocket(for: wsURL, token: token) {
            return
        }
        _ = openFreshSocket(url: wsURL, token: token)
    }

    /// Synchronously opens a buffered dictation session (zero network await) and begins the WebSocket
    /// handshake + `{"type":"start"}` frame in the background. Any PCM chunks delivered via `sendPCMChunk`
    /// while handshaking are buffered and flushed in strict FIFO order right after `start` is sent.
    @discardableResult
    public func beginBufferedSession(
        settings: ViskSettings,
        languageCode: String,
        contextBefore: String?,
        onPartial: @escaping @Sendable (String) -> Void
    ) -> UInt64 {
        handshakeTask?.cancel()
        handshakeTask = nil
        flushTask?.cancel()
        flushTask = nil
        cancelPendingFinalContinuation(throwing: ViskStreamError.cancelled)
        pendingFinalResult = nil

        streamGeneration &+= 1
        let gen = streamGeneration

        currentSettings = settings
        currentLanguage = languageCode
        currentContextBefore = contextBefore
        partialHandler = onPartial
        recordedPCM.removeAll(keepingCapacity: true)
        pendingChunks.removeAll(keepingCapacity: true)
        phase = .starting(generation: gen)

        handshakeTask = Task { [weak self] in
            await self?.performStartHandshake(generation: gen)
        }
        return gen
    }

    /// Starts a dictation stream and awaits completion of the initial WebSocket `start` handshake.
    /// Early audio is still protected against races and HTTP fallback remains armed if WebSocket fails.
    public func startStream(
        settings: ViskSettings,
        languageCode: String,
        contextBefore: String?,
        onPartial: @escaping @Sendable (String) -> Void
    ) async throws {
        guard settings.webSocketStreamURL != nil else { throw ViskStreamError.invalidURL }
        _ = beginBufferedSession(
            settings: settings,
            languageCode: languageCode,
            contextBefore: contextBefore,
            onPartial: onPartial
        )
        await handshakeTask?.value
    }

    public func sendPCMChunk(_ pcm16LEData: Data, generation: UInt64? = nil) async {
        guard !pcm16LEData.isEmpty else { return }

        let activeGen: UInt64
        switch phase {
        case .starting(let g), .streaming(let g):
            activeGen = g
        case .idle, .finishing:
            return
        }

        if let expected = generation, expected != activeGen {
            return
        }

        if recordedPCM.count + pcm16LEData.count <= maxFallbackPCMBytes {
            recordedPCM.append(pcm16LEData)
        }

        switch phase {
        case .starting:
            // Buffer in strict chronological order until `{"type":"start"}` succeeds on the WebSocket.
            pendingChunks.append(pcm16LEData)
        case .streaming:
            guard socketHealthy, webSocketTask != nil else { return }
            pendingChunks.append(pcm16LEData)
            ensureChunkFlushRunning(generation: activeGen)
        case .idle, .finishing:
            break
        }
    }

    public func finishStream(generation: UInt64? = nil) async throws -> ViskTranscriptionResult {
        if let expected = generation, expected != streamGeneration {
            throw ViskStreamError.cancelled
        }

        let gen = streamGeneration
        switch phase {
        case .idle:
            throw ViskStreamError.emptyAudio
        case .starting(let g), .streaming(let g), .finishing(let g):
            guard g == gen else { throw ViskStreamError.cancelled }
        }

        // 1. Wait for the `start` handshake to finish (and kick off initial chunk flush).
        if let hs = handshakeTask {
            await hs.value
        }
        guard gen == streamGeneration, phase != .idle else {
            throw ViskStreamError.cancelled
        }

        // 2. Drain EVERY pending PCM chunk over WebSocket before sending `{"type":"stop"}`.
        while gen == streamGeneration && phase != .idle && socketHealthy {
            if let flusher = flushTask {
                await flusher.value
            } else if !pendingChunks.isEmpty {
                ensureChunkFlushRunning(generation: gen)
                if let flusher = flushTask {
                    await flusher.value
                }
            } else {
                break
            }
        }
        guard gen == streamGeneration, phase != .idle else {
            throw ViskStreamError.cancelled
        }

        phase = .finishing(generation: gen)
        let pcmSnapshot = recordedPCM
        let settingsSnapshot = currentSettings
        let languageSnapshot = currentLanguage
        let contextSnapshot = currentContextBefore

        guard !pcmSnapshot.isEmpty else {
            resetSessionState()
            throw ViskStreamError.emptyAudio
        }

        if socketHealthy, let ws = webSocketTask, let sid = activeSocketID {
            pendingFinalResult = nil
            do {
                try await ws.send(.string(#"{"type":"stop"}"#))
                if activeSocketID == sid {
                    lastSocketActivityAt = CFAbsoluteTimeGetCurrent()
                }
                let result = try await waitForFinalResult(generation: gen, timeoutSeconds: 15.0)
                if gen == streamGeneration {
                    lastTransportWasWebSocket = true
                    resetSessionState()
                }
                return result
            } catch {
                if case ViskStreamError.cancelled = error {
                    throw error
                }
                if activeSocketID == sid {
                    closeSocket()
                }
                // Seamlessly fall back to HTTP POST /v1/audio/transcriptions using our buffered PCM.
                let fallback = try await transcribeViaHTTPFallback(
                    pcm16LE: pcmSnapshot,
                    settings: settingsSnapshot,
                    languageCode: languageSnapshot,
                    contextBefore: contextSnapshot
                )
                if gen == streamGeneration {
                    lastTransportWasWebSocket = false
                    resetSessionState()
                    prewarm(settings: settingsSnapshot)
                }
                return fallback
            }
        }

        let fallback = try await transcribeViaHTTPFallback(
            pcm16LE: pcmSnapshot,
            settings: settingsSnapshot,
            languageCode: languageSnapshot,
            contextBefore: contextSnapshot
        )
        if gen == streamGeneration {
            lastTransportWasWebSocket = false
            resetSessionState()
            prewarm(settings: settingsSnapshot)
        }
        return fallback
    }

    public func cancelStream(generation: UInt64? = nil) {
        if let expected = generation, expected != streamGeneration {
            return
        }
        streamGeneration &+= 1
        handshakeTask?.cancel()
        handshakeTask = nil
        flushTask?.cancel()
        flushTask = nil
        cancelPendingFinalContinuation(throwing: ViskStreamError.cancelled)
        pendingFinalResult = nil
        resetSessionState()

        if socketHealthy, let ws = webSocketTask {
            ws.send(.string(#"{"type":"cancel"}"#)) { _ in }
        } else {
            closeSocket()
        }
    }

    /// Directly invokes the HTTP `POST /v1/audio/transcriptions` fallback endpoint with 16 kHz mono Int16 LE PCM.
    public func transcribePCMDirect(
        pcm16LE: Data,
        settings: ViskSettings,
        languageCode: String,
        contextBefore: String?
    ) async throws -> ViskTranscriptionResult {
        guard !pcm16LE.isEmpty else { throw ViskStreamError.emptyAudio }
        let res = try await transcribeViaHTTPFallback(
            pcm16LE: pcm16LE,
            settings: settings,
            languageCode: languageCode,
            contextBefore: contextBefore
        )
        lastTransportWasWebSocket = false
        return res
    }

    public func checkHealth(settings: ViskSettings) async -> ViskHealthStatus {
        guard let url = settings.healthURL else {
            return ViskHealthStatus(ok: false, latencyMs: 0, modelName: "—", detail: "Invalid URL")
        }
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.timeoutInterval = 8
        let token = settings.trimmedBearerToken
        if !token.isEmpty {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let start = CFAbsoluteTimeGetCurrent()
        do {
            let (data, response) = try await session.data(for: request)
            let latencyMs = max(1, Int(((CFAbsoluteTimeGetCurrent() - start) * 1000.0).rounded()))
            guard let http = response as? HTTPURLResponse else {
                return ViskHealthStatus(ok: false, latencyMs: latencyMs, modelName: "—", detail: "No HTTP response")
            }
            guard (200...299).contains(http.statusCode) else {
                return ViskHealthStatus(ok: false, latencyMs: latencyMs, modelName: "—", detail: "HTTP \(http.statusCode)")
            }
            var modelName = "visk-server"
            var isReady = true
            var detail = "Connected"
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let ready = obj["ready"] as? Bool {
                    isReady = ready
                }
                if let model = obj["model"] as? String, !model.isEmpty {
                    modelName = model
                } else if let asr = obj["asr_model"] as? String, !asr.isEmpty {
                    modelName = asr
                } else if let service = obj["service"] as? String, !service.isEmpty {
                    modelName = service
                }
                if let dictCount = obj["dictionary_entries"] as? Int, dictCount > 0 {
                    detail = "Ready · \(dictCount) dict entries"
                } else if let service = obj["service"] as? String, !service.isEmpty {
                    detail = service
                }
            }
            return ViskHealthStatus(ok: isReady, latencyMs: latencyMs, modelName: modelName, detail: detail)
        } catch {
            let latencyMs = max(0, Int(((CFAbsoluteTimeGetCurrent() - start) * 1000.0).rounded()))
            return ViskHealthStatus(ok: false, latencyMs: latencyMs, modelName: "—", detail: error.localizedDescription)
        }
    }

    // MARK: - Private Handshake & Serialized FIFO Chunk Pump

    private func canReuseCurrentSocket(for wsURL: URL, token: String) -> Bool {
        guard let task = webSocketTask,
              task.state == .running,
              socketHealthy,
              connectedURL == wsURL,
              connectedToken == token else {
            return false
        }
        return (CFAbsoluteTimeGetCurrent() - lastSocketActivityAt) < maxIdleSocketAgeSeconds
    }

    @discardableResult
    private func openFreshSocket(url: URL, token: String) -> (URLSessionWebSocketTask, UUID) {
        closeSocket()
        var request = URLRequest(url: url)
        request.timeoutInterval = 10
        if !token.isEmpty {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let task = session.webSocketTask(with: request)
        task.maximumMessageSize = 2 * 1024 * 1024
        let socketID = UUID()
        self.webSocketTask = task
        self.activeSocketID = socketID
        self.connectedURL = url
        self.connectedToken = token
        self.socketHealthy = true
        self.lastSocketActivityAt = CFAbsoluteTimeGetCurrent()
        task.resume()
        startReceiveLoop(for: task, socketID: socketID)
        return (task, socketID)
    }

    private func performStartHandshake(generation: UInt64) async {
        guard case .starting(let activeGen) = phase, activeGen == generation else { return }

        guard let wsURL = currentSettings.webSocketStreamURL else {
            socketHealthy = false
            pendingChunks.removeAll(keepingCapacity: false)
            phase = .streaming(generation: generation)
            return
        }

        let token = currentSettings.trimmedBearerToken
        var payload: [String: Any] = [
            "type": "start",
            "format": "pcm_s16le",
            "sample_rate": 16000,
            "channels": 1,
            "layout_lang": currentLanguage,
            "mode": "ios",
            "whisper_mode": currentSettings.whisperMode,
            "preconditioned": true
        ]
        if let ctx = currentContextBefore, !ctx.isEmpty {
            payload["context_before"] = String(ctx.suffix(200))
        }

        guard let jsonData = try? JSONSerialization.data(withJSONObject: payload),
              let jsonText = String(data: jsonData, encoding: .utf8) else {
            socketHealthy = false
            pendingChunks.removeAll(keepingCapacity: false)
            phase = .streaming(generation: generation)
            return
        }

        let reusedExisting = canReuseCurrentSocket(for: wsURL, token: token)
        let firstTask: URLSessionWebSocketTask
        let firstSocketID: UUID
        if reusedExisting, let existing = webSocketTask, let sid = activeSocketID {
            firstTask = existing
            firstSocketID = sid
        } else {
            (firstTask, firstSocketID) = openFreshSocket(url: wsURL, token: token)
        }

        var startSucceeded = false
        do {
            try await firstTask.send(.string(jsonText))
            if activeSocketID == firstSocketID {
                lastSocketActivityAt = CFAbsoluteTimeGetCurrent()
                startSucceeded = true
            }
        } catch {
            if activeSocketID == firstSocketID {
                closeSocket()
            }
        }

        // If a prewarmed socket went stale over Tailscale/iOS idle, transparently retry ONCE on a fresh socket.
        if !startSucceeded && reusedExisting && generation == streamGeneration && !Task.isCancelled {
            let (freshTask, freshSocketID) = openFreshSocket(url: wsURL, token: token)
            do {
                try await freshTask.send(.string(jsonText))
                if activeSocketID == freshSocketID {
                    lastSocketActivityAt = CFAbsoluteTimeGetCurrent()
                    startSucceeded = true
                }
            } catch {
                if activeSocketID == freshSocketID {
                    closeSocket()
                }
            }
        }

        guard generation == streamGeneration, !Task.isCancelled else { return }

        if startSucceeded && socketHealthy {
            if case .starting(generation) = phase {
                phase = .streaming(generation: generation)
            }
            if !pendingChunks.isEmpty {
                ensureChunkFlushRunning(generation: generation)
            }
        } else {
            // Socket unavailable: keep recording into `recordedPCM` for seamless HTTP fallback.
            socketHealthy = false
            pendingChunks.removeAll(keepingCapacity: false)
            if case .starting(generation) = phase {
                phase = .streaming(generation: generation)
            }
        }
    }

    private func ensureChunkFlushRunning(generation: UInt64) {
        guard flushTask == nil else { return }
        flushTask = Task { [weak self] in
            await self?.drainPendingChunksLoop(generation: generation)
        }
    }

    private func drainPendingChunksLoop(generation: UInt64) async {
        defer { flushTask = nil }

        while !pendingChunks.isEmpty {
            guard generation == streamGeneration,
                  !Task.isCancelled,
                  socketHealthy,
                  let ws = webSocketTask,
                  let sid = activeSocketID else {
                pendingChunks.removeAll(keepingCapacity: false)
                return
            }

            let chunk = pendingChunks.removeFirst()
            do {
                try await ws.send(.data(chunk))
                if activeSocketID == sid {
                    lastSocketActivityAt = CFAbsoluteTimeGetCurrent()
                }
            } catch {
                if activeSocketID == sid {
                    closeSocket()
                }
                pendingChunks.removeAll(keepingCapacity: false)
                return
            }
        }
    }

    // MARK: - Private WebSocket Receive Loop

    private func startReceiveLoop(for task: URLSessionWebSocketTask, socketID: UUID) {
        receiveTask?.cancel()
        receiveTask = Task { [weak self] in
            while !Task.isCancelled {
                do {
                    let message = try await task.receive()
                    guard let self else { return }
                    await self.handleWebSocketMessage(message, socketID: socketID)
                } catch {
                    guard let self else { return }
                    await self.handleWebSocketFailure(error, socketID: socketID)
                    return
                }
            }
        }
    }

    private func handleWebSocketMessage(_ message: URLSessionWebSocketTask.Message, socketID: UUID) {
        guard socketID == activeSocketID else { return }
        lastSocketActivityAt = CFAbsoluteTimeGetCurrent()

        let data: Data
        switch message {
        case .string(let text):
            data = Data(text.utf8)
        case .data(let raw):
            data = raw
        @unknown default:
            return
        }

        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        let msgType = (obj["type"] as? String)?.lowercased() ?? ""

        switch msgType {
        case "ready", "cancelled":
            break
        case "partial":
            if let text = obj["text"] as? String {
                partialHandler?(text)
            }
        case "final":
            let text = (obj["text"] as? String) ?? ""
            let raw = (obj["raw"] as? String) ?? text
            let asrMs = (obj["asr_ms"] as? Int) ?? (obj["asr_ms"] as? Double).map { Int($0.rounded()) }
            let totalMs = (obj["total_ms"] as? Int) ?? (obj["total_ms"] as? Double).map { Int($0.rounded()) }
            let result = ViskTranscriptionResult(text: text, raw: raw, asrMs: asrMs, totalMs: totalMs)
            deliverFinalResult(.success(result), generation: streamGeneration)
        case "error":
            let msg = (obj["message"] as? String) ?? (obj["error"] as? String) ?? "Server transcription error"
            deliverFinalResult(.failure(ViskStreamError.serverError(msg)), generation: streamGeneration)
        default:
            break
        }
    }

    private func handleWebSocketFailure(_ error: Error, socketID: UUID) {
        guard socketID == activeSocketID else { return }
        socketHealthy = false
        webSocketTask = nil
        activeSocketID = nil
        connectedURL = nil
        if let pending = finalContinuation {
            finalTimeoutTask?.cancel()
            finalTimeoutTask = nil
            finalContinuation = nil
            pending.continuation.resume(throwing: error)
        }
    }

    private func deliverFinalResult(_ outcome: Result<ViskTranscriptionResult, Error>, generation: UInt64) {
        if let waiting = finalContinuation, waiting.generation == generation {
            finalTimeoutTask?.cancel()
            finalTimeoutTask = nil
            finalContinuation = nil
            waiting.continuation.resume(with: outcome)
        } else if case .finishing(generation) = phase {
            pendingFinalResult = (generation, outcome)
        }
    }

    private func waitForFinalResult(generation: UInt64, timeoutSeconds: Double) async throws -> ViskTranscriptionResult {
        if let early = pendingFinalResult, early.generation == generation {
            pendingFinalResult = nil
            return try early.result.get()
        }

        return try await withCheckedThrowingContinuation { continuation in
            self.finalContinuation = (generation, continuation)
            self.finalTimeoutTask?.cancel()
            self.finalTimeoutTask = Task { [weak self] in
                try? await Task.sleep(for: .seconds(timeoutSeconds))
                guard !Task.isCancelled else { return }
                await self?.timeoutFinalContinuation(generation: generation)
            }
        }
    }

    private func timeoutFinalContinuation(generation: UInt64) {
        guard let waiting = finalContinuation, waiting.generation == generation else { return }
        finalContinuation = nil
        finalTimeoutTask = nil
        waiting.continuation.resume(throwing: ViskStreamError.serverError("Stream response timed out"))
    }

    private func cancelPendingFinalContinuation(throwing error: Error) {
        finalTimeoutTask?.cancel()
        finalTimeoutTask = nil
        if let waiting = finalContinuation {
            finalContinuation = nil
            waiting.continuation.resume(throwing: error)
        }
    }

    private func resetSessionState() {
        recordedPCM.removeAll(keepingCapacity: false)
        pendingChunks.removeAll(keepingCapacity: false)
        partialHandler = nil
        pendingFinalResult = nil
        phase = .idle
    }

    private func closeSocket() {
        receiveTask?.cancel()
        receiveTask = nil
        activeSocketID = nil
        webSocketTask?.cancel(with: .normalClosure, reason: nil)
        webSocketTask = nil
        connectedURL = nil
        connectedToken = ""
        socketHealthy = false
    }

    // MARK: - HTTP Fallback (POST /v1/audio/transcriptions)

    private func transcribeViaHTTPFallback(
        pcm16LE: Data,
        settings: ViskSettings,
        languageCode: String,
        contextBefore: String?
    ) async throws -> ViskTranscriptionResult {
        guard let url = settings.httpTranscriptionsURL else {
            throw ViskStreamError.invalidURL
        }
        // Ensure strict 16-bit sample alignment before wrapping in RIFF/WAVE.
        let alignedPCM = (pcm16LE.count % 2 == 0) ? pcm16LE : pcm16LE.dropLast()
        guard !alignedPCM.isEmpty else {
            throw ViskStreamError.emptyAudio
        }

        let wavData = Self.makeWAV(pcm16LE: alignedPCM, sampleRate: 16000, channels: 1)
        let boundary = "Boundary-\(UUID().uuidString)"
        var body = Data()

        func appendField(_ name: String, _ value: String) {
            body.append(Data("--\(boundary)\r\n".utf8))
            body.append(Data("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".utf8))
            body.append(Data("\(value)\r\n".utf8))
        }

        appendField("mode", "ios")
        appendField("layout_lang", languageCode)
        appendField("whisper_mode", settings.whisperMode ? "true" : "false")
        appendField("preconditioned", "true")
        if let contextBefore, !contextBefore.isEmpty {
            appendField("context_before", String(contextBefore.suffix(200)))
        }
        body.append(Data("--\(boundary)\r\n".utf8))
        body.append(Data("Content-Disposition: form-data; name=\"file\"; filename=\"visk.wav\"\r\n".utf8))
        body.append(Data("Content-Type: audio/wav\r\n\r\n".utf8))
        body.append(wavData)
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 25
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        let token = settings.trimmedBearerToken
        if !token.isEmpty {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = body

        let start = CFAbsoluteTimeGetCurrent()
        let (data, response) = try await session.data(for: request)
        let elapsedMs = max(1, Int(((CFAbsoluteTimeGetCurrent() - start) * 1000.0).rounded()))

        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let serverMsg = (obj["error"] as? String) ?? (obj["message"] as? String),
               !serverMsg.isEmpty {
                throw ViskStreamError.serverError("HTTP \(code): \(serverMsg)")
            }
            throw ViskStreamError.serverError("HTTP fallback failed (\(code))")
        }

        if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            let text = (obj["text"] as? String) ?? ""
            let raw = (obj["raw"] as? String) ?? text
            let asrMs = (obj["asr_ms"] as? Int) ?? (obj["asr_ms"] as? Double).map { Int($0.rounded()) }
            let totalMs = (obj["total_ms"] as? Int) ?? elapsedMs
            return ViskTranscriptionResult(text: text, raw: raw, asrMs: asrMs, totalMs: totalMs)
        }
        let plain = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return ViskTranscriptionResult(text: plain, raw: plain, asrMs: nil, totalMs: elapsedMs)
    }

    public static func makeWAV(pcm16LE: Data, sampleRate: UInt32, channels: UInt16) -> Data {
        let bitsPerSample: UInt16 = 16
        let alignedPCM = (pcm16LE.count % 2 == 0) ? pcm16LE : pcm16LE.dropLast()
        let byteRate = sampleRate * UInt32(channels) * UInt32(bitsPerSample / 8)
        let blockAlign = channels * (bitsPerSample / 8)
        let dataSize = UInt32(alignedPCM.count)
        let chunkSize = 36 + dataSize

        var wav = Data(capacity: 44 + alignedPCM.count)
        wav.append(Data("RIFF".utf8))
        wav.append(withUnsafeBytes(of: chunkSize.littleEndian) { Data($0) })
        wav.append(Data("WAVE".utf8))
        wav.append(Data("fmt ".utf8))
        wav.append(withUnsafeBytes(of: UInt32(16).littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: UInt16(1).littleEndian) { Data($0) }) // PCM
        wav.append(withUnsafeBytes(of: channels.littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: sampleRate.littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: byteRate.littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: blockAlign.littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: bitsPerSample.littleEndian) { Data($0) })
        wav.append(Data("data".utf8))
        wav.append(withUnsafeBytes(of: dataSize.littleEndian) { Data($0) })
        wav.append(alignedPCM)
        return wav
    }
}
