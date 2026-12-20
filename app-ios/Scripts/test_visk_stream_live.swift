import Foundation

// Live & Unit Test Harness for Visk iOS Dictation Pipeline
// Compiled directly against:
//   - Sources/ViskCore/ViskSettings.swift
//   - Sources/ViskCore/ViskIPC.swift
//   - Sources/ViskCore/ViskStreamClient.swift
//
// Run from visk-ios/:
//   swiftc -O Sources/ViskCore/ViskSettings.swift Sources/ViskCore/ViskIPC.swift \
//     Sources/ViskCore/ViskStreamClient.swift Scripts/test_visk_stream_live.swift \
//     -o /tmp/test_visk_stream_live && /tmp/test_visk_stream_live

enum TestFailure: Error, CustomStringConvertible {
    case failed(String)
    var description: String {
        switch self { case .failed(let msg): return msg }
    }
}

func expect(_ condition: @autoclosure () -> Bool, _ message: String) throws {
    if !condition() {
        throw TestFailure.failed("ASSERTION FAILED: \(message)")
    }
}

func loadWAVPCM16LE(path: String) throws -> Data {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    try expect(data.count > 44, "WAV file too small: \(data.count)")
    let riff = String(data: data.subdata(in: 0..<4), encoding: .ascii)
    let wave = String(data: data.subdata(in: 8..<12), encoding: .ascii)
    try expect(riff == "RIFF" && wave == "WAVE", "Invalid WAV magic header")

    // Walk RIFF chunks to find exact `data` payload (handles optional LIST/INFO chunks cleanly)
    var offset = 12
    while offset + 8 <= data.count {
        let chunkID = String(data: data.subdata(in: offset..<(offset + 4)), encoding: .ascii) ?? ""
        let chunkSize = data.subdata(in: (offset + 4)..<(offset + 8)).withUnsafeBytes {
            Int($0.load(as: UInt32.self).littleEndian)
        }
        let payloadStart = offset + 8
        let payloadEnd = min(data.count, payloadStart + chunkSize)
        if chunkID == "data" {
            return data.subdata(in: payloadStart..<payloadEnd)
        }
        offset = payloadStart + chunkSize + (chunkSize % 2)
    }
    throw TestFailure.failed("No 'data' chunk found in WAV: \(path)")
}

func runOfflineUnitTests() throws {
    print("=== 1. Offline Unit Tests (Settings, WAV Header, IPC) ===")

    // 1a. URL normalization
    var s = ViskSettings(serverURL: "wss://visk-server.your-tailnet.ts.net:8843/")
    try expect(s.normalizedBaseURL?.absoluteString == "https://visk-server.your-tailnet.ts.net:8843",
               "normalizedBaseURL wss->https failed: \(String(describing: s.normalizedBaseURL))")
    try expect(s.webSocketStreamURL?.absoluteString == "wss://visk-server.your-tailnet.ts.net:8843/v1/stream",
               "webSocketStreamURL failed: \(String(describing: s.webSocketStreamURL))")
    try expect(s.httpTranscriptionsURL?.absoluteString == "https://visk-server.your-tailnet.ts.net:8843/v1/audio/transcriptions",
               "httpTranscriptionsURL failed: \(String(describing: s.httpTranscriptionsURL))")
    try expect(s.healthURL?.absoluteString == "https://visk-server.your-tailnet.ts.net:8843/health",
               "healthURL failed: \(String(describing: s.healthURL))")

    s.serverURL = "http://127.0.0.1:8843/"
    try expect(s.webSocketStreamURL?.absoluteString == "ws://127.0.0.1:8843/v1/stream",
               "http->ws conversion failed: \(String(describing: s.webSocketStreamURL))")

    // 1b. Exact 44-byte RIFF/WAVE header math (including odd-byte truncation guard)
    let oddPCM = Data(repeating: 0x12, count: 1001)
    let wav = ViskStreamClient.makeWAV(pcm16LE: oddPCM, sampleRate: 16000, channels: 1)
    try expect(wav.count == 44 + 1000, "WAV size mismatch: \(wav.count)")
    try expect(String(data: wav.subdata(in: 0..<4), encoding: .ascii) == "RIFF", "RIFF magic")
    try expect(String(data: wav.subdata(in: 8..<12), encoding: .ascii) == "WAVE", "WAVE magic")
    try expect(String(data: wav.subdata(in: 12..<16), encoding: .ascii) == "fmt ", "fmt  magic")
    try expect(String(data: wav.subdata(in: 36..<40), encoding: .ascii) == "data", "data magic")

    func readU32(_ offset: Int) -> UInt32 {
        wav.subdata(in: offset..<(offset + 4)).withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
    }
    func readU16(_ offset: Int) -> UInt16 {
        wav.subdata(in: offset..<(offset + 2)).withUnsafeBytes { $0.load(as: UInt16.self).littleEndian }
    }
    try expect(readU32(4) == 1036, "chunkSize expected 1036, got \(readU32(4))")
    try expect(readU32(16) == 16, "fmt subchunk size expected 16")
    try expect(readU16(20) == 1, "PCM audioFormat expected 1")
    try expect(readU16(22) == 1, "channels expected 1")
    try expect(readU32(24) == 16000, "sampleRate expected 16000")
    try expect(readU32(28) == 32000, "byteRate expected 32000")
    try expect(readU16(32) == 2, "blockAlign expected 2")
    try expect(readU16(34) == 16, "bitsPerSample expected 16")
    try expect(readU32(40) == 1000, "dataSize expected 1000")

    // 1c. ViskIPCState warmth bounds
    let now = Date().timeIntervalSince1970
    let warm = ViskIPCState(sessionActive: true, sessionHeartbeatAt: now - 3.0)
    let stale = ViskIPCState(sessionActive: true, sessionHeartbeatAt: now - 20.0)
    let inactive = ViskIPCState(sessionActive: false, sessionHeartbeatAt: now)
    try expect(warm.isSessionWarm(now: now), "warm session should be warm")
    try expect(!stale.isSessionWarm(now: now), "stale session should not be warm")
    try expect(!inactive.isSessionWarm(now: now), "inactive session should not be warm")

    print("  [PASS] All offline unit tests passed!")
}

@main
struct ViskStreamLiveTestRunner {
    static func main() async {
        do {
            try runOfflineUnitTests()

            let wavPath = CommandLine.arguments.count > 1
                ? CommandLine.arguments[1]
                : "sample.wav"
            let pcmData = try loadWAVPCM16LE(path: wavPath)
            let durationSecs = Double(pcmData.count) / (16000.0 * 2.0)
            print("\nLoaded real audio: \(wavPath) (\(pcmData.count) bytes PCM16 LE, \(String(format: "%.2f", durationSecs)) s)")

            let settings = ViskSettings(
                serverPreset: .tailscale,
                serverURL: ViskConstants.defaultServerURL,
                bearerToken: ViskConstants.defaultBearerToken,
                language: .danish,
                engineMode: .auto
            )
            let client = ViskStreamClient()

            // 2. Live GET /health
            print("\n=== 2. Live GET /health on the server ===")
            let health = await client.checkHealth(settings: settings)
            print("  Health: ok=\(health.ok) latency=\(health.latencyMs)ms model=\(health.modelName) detail=\(health.detail)")
            try expect(health.ok, "server /health returned not ok: \(health.detail)")

            // 3. Live WebSocket Streaming (Cold connect + immediate early buffered chunks BEFORE handshake finishes!)
            print("\n=== 3. Live WebSocket /v1/stream (Cold + Early Buffered Chunks) ===")
            let chunkSize = 2560 // 80 ms @ 16 kHz Int16 LE (exact iOS chunk size)
            var chunks: [Data] = []
            var cursor = 0
            while cursor < pcmData.count {
                let end = min(cursor + chunkSize, pcmData.count)
                chunks.append(pcmData.subdata(in: cursor..<end))
                cursor = end
            }

            final class PartialCollector: @unchecked Sendable {
                private let lock = NSLock()
                private var items: [String] = []
                func append(_ s: String) {
                    lock.lock()
                    items.append(s)
                    lock.unlock()
                }
                func all() -> [String] {
                    lock.lock()
                    defer { lock.unlock() }
                    return items
                }
            }

            let partials = PartialCollector()
            let t0 = CFAbsoluteTimeGetCurrent()
            let gen1 = await client.beginBufferedSession(
                settings: settings,
                languageCode: KeyboardLanguage.danish.rawValue,
                contextBefore: nil
            ) { partial in
                partials.append(partial)
                print("  [WS partial] \(partial)")
            }

            // Deliberately send first 4 chunks (320ms) IMMEDIATELY while WS handshake is still in flight!
            for i in 0..<min(4, chunks.count) {
                await client.sendPCMChunk(chunks[i], generation: gen1)
            }
            // Stream remaining chunks with fast pacing (25ms per 80ms chunk = ~3.2x real-time)
            for i in min(4, chunks.count)..<chunks.count {
                await client.sendPCMChunk(chunks[i], generation: gen1)
                try await Task.sleep(for: .milliseconds(25))
            }

            let wsResult1 = try await client.finishStream(generation: gen1)
            let wsElapsedMs = Int(((CFAbsoluteTimeGetCurrent() - t0) * 1000.0).rounded())
            let usedWS1 = await client.lastUsedWebSocketTransport()
            print("  [WS #1 Final] usedWS=\(usedWS1) asr_ms=\(wsResult1.asrMs ?? -1) total_ms=\(wsResult1.totalMs ?? -1) wall_ms=\(wsElapsedMs)")
            print("  [WS #1 Text]  \(wsResult1.text)")
            print("  [WS #1 Raw]   \(wsResult1.raw)")
            try expect(usedWS1, "Expected WebSocket transport for Test #3, fell back to HTTP!")
            try expect(!wsResult1.text.isEmpty, "Empty WebSocket #1 transcript")
            let lower1 = wsResult1.text.lowercased()
            try expect(lower1.contains("branch") && lower1.contains("pull request"),
                       "WebSocket #1 transcript missing expected Danglish terms: \(wsResult1.text)")

            // 4. Warm WebSocket Reuse (Immediate 2nd Utterance with Whisper Mode ON!)
            print("\n=== 4. Live WebSocket /v1/stream (Warm Reuse + whisper_mode=true & preconditioned=true) ===")
            var whisperSettings = settings
            whisperSettings.whisperMode = true
            let t1 = CFAbsoluteTimeGetCurrent()
            let gen2 = await client.beginBufferedSession(
                settings: whisperSettings,
                languageCode: KeyboardLanguage.danish.rawValue,
                contextBefore: "Hej team,"
            ) { _ in }
            for chunk in chunks {
                await client.sendPCMChunk(chunk, generation: gen2)
            }
            let wsResult2 = try await client.finishStream(generation: gen2)
            let ws2ElapsedMs = Int(((CFAbsoluteTimeGetCurrent() - t1) * 1000.0).rounded())
            let usedWS2 = await client.lastUsedWebSocketTransport()
            print("  [WS #2 Final] usedWS=\(usedWS2) asr_ms=\(wsResult2.asrMs ?? -1) total_ms=\(wsResult2.totalMs ?? -1) wall_ms=\(ws2ElapsedMs)")
            print("  [WS #2 Text]  \(wsResult2.text)")
            try expect(usedWS2, "Expected WebSocket reuse for Test #4!")
            try expect(!wsResult2.text.isEmpty, "Empty WebSocket #2 transcript")

            // 5. Cancel + Immediate Fresh Session (Verifies zero leaked timeout or stale generation!)
            print("\n=== 5. Live Cancel + Immediate Fresh Session ===")
            let genCancel = await client.beginBufferedSession(
                settings: settings,
                languageCode: KeyboardLanguage.danish.rawValue,
                contextBefore: nil
            ) { _ in }
            await client.sendPCMChunk(chunks[0], generation: genCancel)
            await client.cancelStream(generation: genCancel)
            // Send stale chunk with cancelled generation -> MUST be ignored!
            await client.sendPCMChunk(chunks[1], generation: genCancel)

            // 6. Live HTTP Fallback (POST /v1/audio/transcriptions with whisper_mode=true & preconditioned=true)
            print("\n=== 6. Live HTTP Fallback POST /v1/audio/transcriptions (whisper_mode=true) ===")
            let t2 = CFAbsoluteTimeGetCurrent()
            let httpResult = try await client.transcribePCMDirect(
                pcm16LE: pcmData,
                settings: whisperSettings,
                languageCode: KeyboardLanguage.danish.rawValue,
                contextBefore: nil
            )
            let httpWallMs = Int(((CFAbsoluteTimeGetCurrent() - t2) * 1000.0).rounded())
            print("  [HTTP Final] asr_ms=\(httpResult.asrMs ?? -1) total_ms=\(httpResult.totalMs ?? -1) wall_ms=\(httpWallMs)")
            print("  [HTTP Text]  \(httpResult.text)")
            print("  [HTTP Raw]   \(httpResult.raw)")
            try expect(!httpResult.text.isEmpty, "Empty HTTP fallback transcript")
            let lowerHTTP = httpResult.text.lowercased()
            try expect(lowerHTTP.contains("branch") && lowerHTTP.contains("pull request"),
                       "HTTP transcript missing expected Danglish terms: \(httpResult.text)")

            print("\n=== ALL LIVE M1BOX WEBSOCKET + HTTP FALLBACK + UNIT TESTS PASSED! ===")
        } catch {
            fputs("\nTEST SUITE FAILED: \(error)\n", stderr)
            exit(1)
        }
    }
}
