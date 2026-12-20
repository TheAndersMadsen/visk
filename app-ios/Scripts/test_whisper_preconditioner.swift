import AVFoundation
import Foundation

// Unit Test Suite for ViskWhisperPreconditioner (Float32 HPF + LPF + Lookahead Limiter + Noise-Gated AGC + TPDF Dither)
// Run from visk-ios/:
//   swiftc -O -swift-version 6 Sources/ViskCore/ViskWhisperPreconditioner.swift Scripts/test_whisper_preconditioner.swift \
//     -o /tmp/test_whisper_preconditioner && /tmp/test_whisper_preconditioner

@main
struct WhisperPreconditionerTestRunner {
    static func expect(_ cond: Bool, _ msg: String) {
        if !cond {
            fputs("FAIL: \(msg)\n", stderr)
            exit(1)
        }
    }

    static func rmsDBFS(_ samples: [Int16]) -> Double {
        guard !samples.isEmpty else { return -120.0 }
        let sumSq = samples.reduce(0.0) { $0 + Double($1) * Double($1) / (32768.0 * 32768.0) }
        let rms = sqrt(sumSq / Double(samples.count))
        return 20.0 * log10(max(1e-7, rms))
    }

    static func peakDBFS(_ samples: [Int16]) -> Double {
        let peak = samples.reduce(0) { max($0, abs(Int($1))) }
        return 20.0 * log10(max(1e-7, Double(peak) / 32768.0))
    }

    static func runPrecond(_ samples: [Float], rate: Double = 48_000.0, whisperMode: Bool) -> ([Int16], [Float]) {
        let p = ViskWhisperPreconditioner(inputSampleRate: rate, whisperMode: whisperMode)
        var out: [Int16] = []
        var rmsVals: [Float] = []
        let strideSize = 1024
        var i = 0
        while i < samples.count {
            let end = min(i + strideSize, samples.count)
            samples[i..<end].withUnsafeBufferPointer { buf in
                p.processFloat32(buf) { raw, rms in
                    out.append(contentsOf: raw.bindMemory(to: Int16.self))
                    rmsVals.append(rms)
                }
            }
            i = end
        }
        p.flush { raw, rms in
            out.append(contentsOf: raw.bindMemory(to: Int16.self))
            rmsVals.append(rms)
        }
        return (out, rmsVals)
    }

    static func main() {
        let fs = 48_000.0

        // 1. -45 dBFS quiet whisper in Whisper Mode (+27 dB boost -> target -18 dBFS)
        do {
            let amp = Float(pow(10.0, -45.0 / 20.0) * sqrt(2.0))
            let input = (0..<Int(fs * 1.0)).map { i in amp * sin(Float(2.0 * .pi * 1000.0 * Double(i) / fs)) }
            let (out, rmsVals) = runPrecond(input, rate: fs, whisperMode: true)
            let steady = Array(out[4800..<15200])
            let outDB = rmsDBFS(steady)
            let outPeak = peakDBFS(steady)
            print(String(format: "[PASS 1: -45 dBFS Whisper] outRMS=%.2f dBFS, peak=%.2f dBFS, postAGCRMS=%.4f", outDB, outPeak, rmsVals.last ?? 0))
            expect(outDB > -20.0 && outDB < -16.0, "Expected -45 dBFS whisper boosted near -18 dBFS, got \(outDB)")
            expect(outPeak <= -5.8, "Expected peak <= -6 dBFS ceiling, got \(outPeak)")
        }

        // 2. -45 dBFS whisper + HUGE 0.95 amplitude 3 ms click spike at t=0.45s
        do {
            let amp = Float(pow(10.0, -45.0 / 20.0) * sqrt(2.0))
            var input = (0..<Int(fs * 1.2)).map { i in amp * sin(Float(2.0 * .pi * 1000.0 * Double(i) / fs)) }
            let spikeStart = Int(fs * 0.45)
            let spikeLen = Int(fs * 0.003) // 3 ms click
            for k in 0..<spikeLen {
                input[spikeStart + k] += Float(0.95 * sin(2.0 * .pi * 2200.0 * Double(k) / fs))
            }
            let (out, _) = runPrecond(input, rate: fs, whisperMode: true)
            let overallPeak = peakDBFS(out)
            let rightAfterClick = Array(out[7600..<14400]) // t=0.475s .. 0.90s
            let afterDB = rmsDBFS(rightAfterClick)
            print(String(format: "[PASS 2: -45 dBFS + 0.95 Click] overallPeak=%.2f dBFS, postClickWhisperRMS=%.2f dBFS", overallPeak, afterDB))
            expect(overallPeak <= -5.8, "Click spike exceeded -6 dBFS ceiling: \(overallPeak)")
            expect(afterDB > -20.5 && afterDB < -15.5, "Click starved AGC! Post-click whisper RMS=\(afterDB)")
        }

        // 3a. Pure digital silence (0.0) -> stays at dither floor (< -80 dBFS)
        do {
            let input = Array(repeating: Float(0.0), count: Int(fs * 1.0))
            let (out, _) = runPrecond(input, rate: fs, whisperMode: true)
            let outDB = rmsDBFS(out)
            print(String(format: "[PASS 3a: Pure Silence] outRMS=%.2f dBFS", outDB))
            expect(outDB < -80.0, "Pure silence was boosted! outRMS=\(outDB)")
        }

        // 3b. Quiet room noise (-62 dBFS broadband) -> noise-floor freeze prevents boosting into hiss!
        do {
            var seed: UInt64 = 12345
            let noiseScale = Float(pow(10.0, -62.0 / 20.0) * sqrt(3.0))
            let input: [Float] = (0..<Int(fs * 1.0)).map { _ in
                seed = seed &* 6364136223846793005 &+ 1
                let u = Float(Int64(bitPattern: seed) >> 40) / Float(1 << 23)
                return u * noiseScale
            }
            let (out, _) = runPrecond(input, rate: fs, whisperMode: true)
            let outDB = rmsDBFS(Array(out[1600..<15000]))
            print(String(format: "[PASS 3b: -62 dBFS Room Noise] outRMS=%.2f dBFS (noise-floor frozen)", outDB))
            expect(outDB < -55.0, "Room noise was boosted into hiss! outRMS=\(outDB)")
        }

        // 4. Normal conversational speech (-20 dBFS & -12 dBFS) in Normal Mode
        do {
            let amp20 = Float(pow(10.0, -20.0 / 20.0) * sqrt(2.0))
            let input20 = (0..<Int(fs * 1.0)).map { i in amp20 * sin(Float(2.0 * .pi * 800.0 * Double(i) / fs)) }
            let (out20, _) = runPrecond(input20, rate: fs, whisperMode: false)
            let db20 = rmsDBFS(Array(out20[4800..<15200]))

            let amp12 = Float(pow(10.0, -12.0 / 20.0) * sqrt(2.0))
            let input12 = (0..<Int(fs * 1.0)).map { i in amp12 * sin(Float(2.0 * .pi * 800.0 * Double(i) / fs)) }
            let (out12, _) = runPrecond(input12, rate: fs, whisperMode: false)
            let db12 = rmsDBFS(Array(out12[4800..<15200]))

            print(String(format: "[PASS 4: Normal Speech] -20dBFS->%.2f dBFS, -12dBFS->%.2f dBFS", db20, db12))
            expect(db20 > -20.0 && db20 < -16.0, "Normal -20dBFS speech out of range: \(db20)")
            expect(db12 > -20.0 && db12 < -16.0, "Loud -12dBFS speech out of range: \(db12)")
        }

        // 5. 90 Hz 4th-order Butterworth HPF rumble rejection (40 Hz rumble @ -24 dBFS -> >24 dB attenuation)
        do {
            let amp = Float(pow(10.0, -24.0 / 20.0) * sqrt(2.0))
            let rumble = (0..<Int(fs * 1.0)).map { i in amp * sin(Float(2.0 * .pi * 40.0 * Double(i) / fs)) }
            let (outRumble, _) = runPrecond(rumble, rate: fs, whisperMode: false)
            let rumbleDB = rmsDBFS(Array(outRumble[4800..<15200]))
            print(String(format: "[PASS 5: 40 Hz Rumble @ -24 dBFS] attenuated to %.2f dBFS", rumbleDB))
            expect(rumbleDB < -44.0, "40 Hz rumble not attenuated enough: \(rumbleDB)")
        }

        // 6. Multi-rate AirPods / iPhone sample rate continuity (48k, 44.1k, 24k, 16k, 8k -> 16k exact sample count)
        for rate in [48_000.0, 44_100.0, 24_000.0, 16_000.0, 8_000.0] {
            let amp = Float(pow(10.0, -35.0 / 20.0) * sqrt(2.0))
            let input = (0..<Int(rate * 1.0)).map { i in amp * sin(Float(2.0 * .pi * 440.0 * Double(i) / rate)) }
            let (out, _) = runPrecond(input, rate: rate, whisperMode: true)
            expect(abs(out.count - 16_000) <= 90, "Rate \(rate): expected ~16000 samples, got \(out.count)")
            let steadyDB = rmsDBFS(Array(out[4800..<15000]))
            expect(steadyDB > -20.5 && steadyDB < -15.5, "Rate \(rate): expected ~-18 dBFS, got \(steadyDB)")
        }
        print("[PASS 6: Multi-rate 48k/44.1k/24k/16k/8k -> 16kHz exact & leveled to -18 dBFS]")

        print("\n=== ALL VISK WHISPER PRECONDITIONER DSP UNIT TESTS PASSED! ===")
    }
}
