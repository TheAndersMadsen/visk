import AVFoundation
import Foundation

/// Zero-allocation Float32 audio preconditioning & resampling engine (any hardware rate -> 16 kHz mono Int16 LE).
///
/// Signal Chain (100% Float32/Double BEFORE Int16 quantization):
/// 1. 90 Hz 4th-order Butterworth HPF (2 cascaded biquads at input rate — kills DC, handling rumble, plosives & Taptic thumps)
/// 2. 7.2 kHz 2nd-order Butterworth anti-aliasing LPF (when downsampling) + phase-continuous linear resampler -> 16 kHz Float32
/// 3. 5 ms lookahead (80 samples @ 16 kHz) peak-envelope + C1 soft-knee `tanh` transient limiter (ceiling -6 dBFS)
/// 4. Noise-gated adaptive RMS AGC targeting -18 dBFS (up to +12 dB normal, +30 dB Whisper Mode) with click-immune
///    median-of-subframes RMS & noise-floor freeze (never boosts silence into hiss!)
/// 5. Post-AGC C1 soft-knee `tanh` safety ceiling (-6 dBFS) + true calibrated post-AGC linear RMS output
/// 6. Rounded + TPDF-dithered Float32 -> Int16 quantization (eliminates raw truncation dead-zone, preserves ~12-14 ENOB)
public final class ViskWhisperPreconditioner {
    public struct Diagnostics: Sendable {
        public let currentGainDB: Float
        public let noiseFloorDBFS: Float
        public let postAGCRMS: Float
        public let isSpeechGateOpen: Bool
    }

    private struct Biquad {
        var b0: Double = 1.0
        var b1: Double = 0.0
        var b2: Double = 0.0
        var a1: Double = 0.0
        var a2: Double = 0.0
        var z1: Double = 0.0
        var z2: Double = 0.0

        mutating func reset() {
            z1 = 0.0
            z2 = 0.0
        }

        mutating func configureHighPass(cutoffHz: Double, sampleRate: Double, q: Double) {
            let clampedCutoff = min(cutoffHz, sampleRate * 0.45)
            let omega = 2.0 * Double.pi * clampedCutoff / sampleRate
            let sinW = sin(omega)
            let cosW = cos(omega)
            let alpha = sinW / (2.0 * q)
            let a0 = 1.0 + alpha
            b0 = ((1.0 + cosW) * 0.5) / a0
            b1 = -(1.0 + cosW) / a0
            b2 = b0
            a1 = (-2.0 * cosW) / a0
            a2 = (1.0 - alpha) / a0
            reset()
        }

        mutating func configureLowPass(cutoffHz: Double, sampleRate: Double, q: Double) {
            let clampedCutoff = min(cutoffHz, sampleRate * 0.45)
            let omega = 2.0 * Double.pi * clampedCutoff / sampleRate
            let sinW = sin(omega)
            let cosW = cos(omega)
            let alpha = sinW / (2.0 * q)
            let a0 = 1.0 + alpha
            b0 = ((1.0 - cosW) * 0.5) / a0
            b1 = (1.0 - cosW) / a0
            b2 = b0
            a1 = (-2.0 * cosW) / a0
            a2 = (1.0 - alpha) / a0
            reset()
        }

        @inline(__always)
        mutating func process(_ sample: Double) -> Double {
            let y = b0 * sample + z1
            z1 = b1 * sample - a1 * y + z2
            z2 = b2 * sample - a2 * y
            return y
        }
    }

    // Constants
    public static let targetSampleRate: Double = 16_000.0
    private static let ceilingLinear: Float = 0.50118723 // -6.0 dBFS
    private static let kneeLinear: Float = 0.32577170    // 0.65 * ceiling (-9.74 dBFS)
    private static let targetRMSLinear: Float = 0.12589254 // -18.0 dBFS
    private static let maxGainNormal: Float = 3.9810717  // +12.0 dB
    private static let maxGainWhisper: Float = 31.622776 // +30.0 dB
    private static let minGainLinear: Float = 0.25118864 // -12.0 dB
    private static let lookaheadSamples: Int = 80        // 5.0 ms @ 16 kHz
    private static let agcFrameSamples: Int = 160        // 10.0 ms @ 16 kHz (4 x 2.5 ms sub-frames)

    // Mode configuration
    public var whisperMode: Bool

    // Input rate & filter states
    private var inputRate: Double = 48_000.0
    private var ratio: Double = 3.0
    private var isUnityRate: Bool = false
    private var needsLowPass: Bool = true
    private var hpf1 = Biquad()
    private var hpf2 = Biquad()
    private var aaLpf = Biquad()

    // Phase-continuous resampler state
    private var resamplePhase: Double = 0.0
    private var prevResampleSample: Float = 0.0
    private var hasPrevResampleSample: Bool = false

    // 5 ms lookahead transient limiter ring buffer
    private var lookaheadDelay: [Float] = Array(repeating: 0.0, count: 80)
    private var lookaheadAbs: [Float] = Array(repeating: 0.0, count: 80)
    private var lookaheadIndex: Int = 0
    private var lookaheadPeakEnv: Float = 0.0
    private var lookaheadGainEnv: Float = 1.0
    private let lookaheadReleaseCoeff: Float = Float(exp(-1.0 / (0.025 * 16_000.0)))
    private let lookaheadAttackCoeff: Float = Float(exp(-1.0 / (0.0015 * 16_000.0)))

    // Noise-gated adaptive RMS AGC state (10 ms frames)
    private var agcFrameBuffer: [Float] = Array(repeating: 0.0, count: 160)
    private var agcFramePos: Int = 0
    private var noiseFloorRMS: Float = 0.0005 // -66 dBFS conservative start
    private var currentGain: Float = 1.0
    private var prevAppliedGain: Float = 1.0
    private var silenceHangoverFrames: Int = 100 // Start relaxed so leading silence is never boosted
    private var isGateOpen: Bool = false
    private var lastPostAGCRMS: Float = 0.0

    // Zero-allocation fast TPDF dither PRNG (xorshift64*)
    private var prngState: UInt64 = 0x9E37_79B9_7F4A_7C15

    // Pre-allocated scratch arrays (zero per-callback allocations after init)
    private var monoScratch: [Float] = Array(repeating: 0.0, count: 4096)
    private var resampledScratch: [Float] = Array(repeating: 0.0, count: 4096)
    private var outInt16Scratch: [Int16] = Array(repeating: 0, count: 4096)

    public init(inputSampleRate: Double = 48_000.0, whisperMode: Bool = false) {
        self.whisperMode = whisperMode
        configure(inputSampleRate: inputSampleRate)
    }

    public var diagnostics: Diagnostics {
        let gainDB = 20.0 * log10(max(1e-6, currentGain))
        let floorDB = 20.0 * log10(max(1e-6, noiseFloorRMS))
        return Diagnostics(
            currentGainDB: gainDB,
            noiseFloorDBFS: floorDB,
            postAGCRMS: lastPostAGCRMS,
            isSpeechGateOpen: isGateOpen
        )
    }

    public func configure(inputSampleRate: Double) {
        let safeRate = max(8_000.0, inputSampleRate.isFinite ? inputSampleRate : 48_000.0)
        inputRate = safeRate
        ratio = safeRate / Self.targetSampleRate
        isUnityRate = abs(safeRate - Self.targetSampleRate) < 1.0
        needsLowPass = safeRate > (Self.targetSampleRate * 1.01)

        // Exact 4th-order Butterworth HPF Q-factors: Q1 = 1/(2*cos(3pi/8)), Q2 = 1/(2*cos(pi/8))
        hpf1.configureHighPass(cutoffHz: 90.0, sampleRate: safeRate, q: 0.541196100146197)
        hpf2.configureHighPass(cutoffHz: 90.0, sampleRate: safeRate, q: 1.3065629648763766)

        // 2nd-order Butterworth anti-aliasing LPF at 7.2 kHz (clean speech passband, anti-aliased below 8 kHz Nyquist)
        if needsLowPass {
            let cutoff = min(7_200.0, Self.targetSampleRate * 0.45)
            aaLpf.configureLowPass(cutoffHz: cutoff, sampleRate: safeRate, q: 1.0 / sqrt(2.0))
        } else {
            aaLpf.reset()
        }

        resamplePhase = 0.0
        prevResampleSample = 0.0
        hasPrevResampleSample = false
    }

    /// Resets dynamic state (AGC, noise floor, lookahead delay, filter histories) cleanly for a brand-new capture session.
    public func resetDynamics() {
        hpf1.reset()
        hpf2.reset()
        aaLpf.reset()
        resamplePhase = 0.0
        prevResampleSample = 0.0
        hasPrevResampleSample = false

        for i in 0..<Self.lookaheadSamples {
            lookaheadDelay[i] = 0.0
            lookaheadAbs[i] = 0.0
        }
        lookaheadIndex = 0
        lookaheadPeakEnv = 0.0
        lookaheadGainEnv = 1.0

        agcFramePos = 0
        noiseFloorRMS = 0.0005
        currentGain = 1.0
        prevAppliedGain = 1.0
        silenceHangoverFrames = 100
        isGateOpen = false
        lastPostAGCRMS = 0.0
    }

    /// Processes an `AVAudioPCMBuffer` (Float32 or Int16, mono or multi-channel, any hardware rate) into
    /// preconditioned 16 kHz mono Int16 LE PCM and invokes `consumer` with the raw bytes and true linear post-AGC RMS.
    public func process(
        buffer: AVAudioPCMBuffer,
        consumer: (_ pcmBytes: UnsafeRawBufferPointer, _ postAGCRMS: Float) -> Void
    ) {
        let frameCount = Int(buffer.frameLength)
        guard frameCount > 0 else { return }

        if monoScratch.count < frameCount {
            monoScratch = Array(repeating: 0.0, count: frameCount)
        }

        let channels = max(1, Int(buffer.format.channelCount))

        if let floatChannels = buffer.floatChannelData {
            if channels == 1 {
                let ch0 = floatChannels[0]
                for i in 0..<frameCount {
                    let v = ch0[i]
                    monoScratch[i] = v.isFinite ? v : 0.0
                }
            } else {
                let invCh = 1.0 / Float(channels)
                for i in 0..<frameCount {
                    var acc: Float = 0.0
                    for c in 0..<channels {
                        let v = floatChannels[c][i]
                        if v.isFinite { acc += v }
                    }
                    monoScratch[i] = acc * invCh
                }
            }
        } else if let int16Channels = buffer.int16ChannelData {
            let scale: Float = 1.0 / 32768.0
            if channels == 1 {
                let ch0 = int16Channels[0]
                for i in 0..<frameCount {
                    monoScratch[i] = Float(ch0[i]) * scale
                }
            } else {
                let invCh = scale / Float(channels)
                for i in 0..<frameCount {
                    var acc: Float = 0.0
                    for c in 0..<channels {
                        acc += Float(int16Channels[c][i])
                    }
                    monoScratch[i] = acc * invCh
                }
            }
        } else {
            return
        }

        processMonoScratch(frameCount: frameCount, consumer: consumer)
    }

    /// Processes raw mono Float32 samples at `inputSampleRate` (ideal for unit testing and non-AVAudioBuffer sources).
    public func processFloat32(
        _ samples: UnsafeBufferPointer<Float>,
        consumer: (_ pcmBytes: UnsafeRawBufferPointer, _ postAGCRMS: Float) -> Void
    ) {
        let frameCount = samples.count
        guard frameCount > 0, let base = samples.baseAddress else { return }

        if monoScratch.count < frameCount {
            monoScratch = Array(repeating: 0.0, count: frameCount)
        }
        for i in 0..<frameCount {
            let v = base[i]
            monoScratch[i] = v.isFinite ? v : 0.0
        }

        processMonoScratch(frameCount: frameCount, consumer: consumer)
    }

    /// Flushes any buffered lookahead + partial 10 ms AGC frame tail at the end of an utterance
    /// so the final 10-15 ms of spoken consonants are never truncated.
    public func flush(
        consumer: (_ pcmBytes: UnsafeRawBufferPointer, _ postAGCRMS: Float) -> Void
    ) {
        let flushCount = Self.lookaheadSamples + agcFramePos
        guard flushCount > 0 else { return }

        let totalNeeded = Self.lookaheadSamples + Self.agcFrameSamples
        if resampledScratch.count < totalNeeded {
            resampledScratch = Array(repeating: 0.0, count: totalNeeded)
        }
        for i in 0..<Self.lookaheadSamples {
            resampledScratch[i] = 0.0
        }
        var outCount = 0
        var postSumSq: Double = 0.0
        ensureOutInt16Capacity(totalNeeded)

        for i in 0..<Self.lookaheadSamples {
            let limited = processLookaheadSample(resampledScratch[i])
            agcFrameBuffer[agcFramePos] = limited
            agcFramePos += 1
            if agcFramePos >= Self.agcFrameSamples {
                processCompletedAGCFrame(outCount: &outCount, postSumSq: &postSumSq)
                agcFramePos = 0
            }
        }

        // Flush any partial residual (<160 samples) using currentGain directly (no extra zero padding!)
        if agcFramePos > 0 {
            let g = currentGain
            for i in 0..<agcFramePos {
                let conditioned = Self.softKneeTanhLimit(agcFrameBuffer[i] * g)
                postSumSq += Double(conditioned) * Double(conditioned)
                outInt16Scratch[outCount] = quantizeDitheredInt16(conditioned)
                outCount += 1
            }
            agcFramePos = 0
        }

        guard outCount > 0 else { return }
        let rms = Float(sqrt(postSumSq / Double(outCount)))
        lastPostAGCRMS = rms
        outInt16Scratch.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            let raw = UnsafeRawBufferPointer(start: base, count: outCount * MemoryLayout<Int16>.size)
            consumer(raw, rms)
        }
    }

    // MARK: - Internal DSP Stages

    private func processMonoScratch(
        frameCount: Int,
        consumer: (_ pcmBytes: UnsafeRawBufferPointer, _ postAGCRMS: Float) -> Void
    ) {
        // Stage 1 & 2a: 90 Hz 4th-order Butterworth HPF + 7.2 kHz anti-aliasing LPF at inputSampleRate
        if needsLowPass {
            for i in 0..<frameCount {
                let s0 = Double(monoScratch[i])
                let s1 = hpf1.process(s0)
                let s2 = hpf2.process(s1)
                let s3 = aaLpf.process(s2)
                monoScratch[i] = Float(s3)
            }
        } else {
            for i in 0..<frameCount {
                let s0 = Double(monoScratch[i])
                let s1 = hpf1.process(s0)
                let s2 = hpf2.process(s1)
                monoScratch[i] = Float(s2)
            }
        }

        // Stage 2b: Phase-continuous linear resampler -> 16 kHz Float32
        let maxResampled = Int(ceil(Double(frameCount) / ratio)) + 4
        if resampledScratch.count < maxResampled {
            resampledScratch = Array(repeating: 0.0, count: maxResampled)
        }

        var resampledCount = 0
        if isUnityRate {
            for i in 0..<frameCount {
                resampledScratch[i] = monoScratch[i]
            }
            resampledCount = frameCount
        } else {
            if !hasPrevResampleSample {
                prevResampleSample = monoScratch[0]
                hasPrevResampleSample = true
            }
            var pos = resamplePhase
            let limit = Double(frameCount)
            while pos < limit {
                let idx = Int(floor(pos))
                let frac = Float(pos - Double(idx))
                let s0: Float = (idx >= 0) ? monoScratch[idx] : prevResampleSample
                let s1: Float = (idx + 1 < frameCount) ? monoScratch[idx + 1] : monoScratch[frameCount - 1]
                resampledScratch[resampledCount] = s0 + (s1 - s0) * frac
                resampledCount += 1
                pos += ratio
            }
            resamplePhase = pos - limit
            prevResampleSample = monoScratch[frameCount - 1]
        }

        guard resampledCount > 0 else { return }

        // Ensure output scratch can hold all completed 10 ms frames from this callback
        let maxOut = resampledCount + Self.agcFrameSamples
        ensureOutInt16Capacity(maxOut)

        var outCount = 0
        var postSumSq: Double = 0.0

        // Stage 3, 4, 5, 6: Lookahead limiter -> 10 ms Noise-Gated AGC -> Soft-Knee Ceiling -> TPDF Dithered Int16
        for i in 0..<resampledCount {
            let preLimited = processLookaheadSample(resampledScratch[i])
            agcFrameBuffer[agcFramePos] = preLimited
            agcFramePos += 1
            if agcFramePos >= Self.agcFrameSamples {
                processCompletedAGCFrame(outCount: &outCount, postSumSq: &postSumSq)
                agcFramePos = 0
            }
        }

        guard outCount > 0 else { return }
        let postRMS = Float(sqrt(postSumSq / Double(outCount)))
        lastPostAGCRMS = postRMS

        outInt16Scratch.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            let raw = UnsafeRawBufferPointer(start: base, count: outCount * MemoryLayout<Int16>.size)
            consumer(raw, postRMS)
        }
    }

    private func ensureOutInt16Capacity(_ needed: Int) {
        if outInt16Scratch.count < needed {
            outInt16Scratch = Array(repeating: 0, count: needed)
        }
    }

    /// Stage 3: 5 ms lookahead peak-envelope + C1 soft-knee tanh transient limiter (ceiling -6 dBFS).
    @inline(__always)
    private func processLookaheadSample(_ incoming: Float) -> Float {
        let delayed = lookaheadDelay[lookaheadIndex]
        lookaheadDelay[lookaheadIndex] = incoming
        lookaheadAbs[lookaheadIndex] = abs(incoming)
        lookaheadIndex += 1
        if lookaheadIndex >= Self.lookaheadSamples {
            lookaheadIndex = 0
        }

        // Exact peak across the 5 ms lookahead window (80 samples)
        var windowPeak: Float = 0.0
        for i in 0..<Self.lookaheadSamples {
            let a = lookaheadAbs[i]
            if a > windowPeak { windowPeak = a }
        }

        if windowPeak > lookaheadPeakEnv {
            lookaheadPeakEnv = windowPeak
        } else {
            lookaheadPeakEnv = lookaheadReleaseCoeff * lookaheadPeakEnv + (1.0 - lookaheadReleaseCoeff) * windowPeak
        }

        let targetLimitGain: Float = (lookaheadPeakEnv > Self.ceilingLinear)
            ? (Self.ceilingLinear / lookaheadPeakEnv)
            : 1.0

        let coeff = (targetLimitGain < lookaheadGainEnv) ? lookaheadAttackCoeff : lookaheadReleaseCoeff
        lookaheadGainEnv = coeff * lookaheadGainEnv + (1.0 - coeff) * targetLimitGain

        return Self.softKneeTanhLimit(delayed * lookaheadGainEnv)
    }

    /// Stage 4 + 5 + 6: Click-immune median-of-subframes noise-gated AGC -> post-AGC soft-knee ceiling -> TPDF Int16.
    private func processCompletedAGCFrame(outCount: inout Int, postSumSq: inout Double) {
        // Compute 4 x 2.5 ms (40-sample) sub-frame RMS values so 2-5 ms mechanical clicks cannot starve AGC!
        var r0: Float = 0.0
        var r1: Float = 0.0
        var r2: Float = 0.0
        var r3: Float = 0.0

        for i in 0..<40 { let s = agcFrameBuffer[i]; r0 += s * s }
        for i in 40..<80 { let s = agcFrameBuffer[i]; r1 += s * s }
        for i in 80..<120 { let s = agcFrameBuffer[i]; r2 += s * s }
        for i in 120..<160 { let s = agcFrameBuffer[i]; r3 += s * s }

        r0 = sqrt(r0 * 0.025)
        r1 = sqrt(r1 * 0.025)
        r2 = sqrt(r2 * 0.025)
        r3 = sqrt(r3 * 0.025)

        // Inline 4-element sorting network (zero allocations) -> take 2nd-lowest (click-immune robust RMS!)
        var a = r0, b = r1, c = r2, d = r3
        if a > b { swap(&a, &b) }
        if c > d { swap(&c, &d) }
        if a > c { swap(&a, &c) }
        if b > d { swap(&b, &d) }
        if b > c { swap(&b, &c) }
        let robustRMS = b

        // Adaptive noise-floor tracker (tracks down fast, tracks steady room noise up very slowly)
        if robustRMS < noiseFloorRMS {
            noiseFloorRMS = noiseFloorRMS * 0.85 + robustRMS * 0.15
        } else if robustRMS < noiseFloorRMS * 2.2 {
            noiseFloorRMS = noiseFloorRMS * 0.996 + robustRMS * 0.004
        }
        noiseFloorRMS = max(0.0001, min(0.015, noiseFloorRMS))

        let minSpeechRMS: Float = whisperMode ? 0.00141 : 0.00398 // -57 dBFS (Whisper) / -48 dBFS (Normal)
        let snrMargin: Float = whisperMode ? 1.8 : 2.2            // +5.1 dB / +6.8 dB above noise floor
        let maxGain: Float = whisperMode ? Self.maxGainWhisper : Self.maxGainNormal
        let gateThreshold = max(minSpeechRMS, noiseFloorRMS * snrMargin)

        prevAppliedGain = currentGain

        if robustRMS >= gateThreshold {
            isGateOpen = true
            silenceHangoverFrames = 0
            let desiredGain = max(Self.minGainLinear, min(maxGain, Self.targetRMSLinear / max(robustRMS, 1e-6)))
            let alpha: Float
            if desiredGain > currentGain {
                alpha = whisperMode ? 0.22 : 0.10 // Brisk ~45 ms rise for whispers, smooth ~100 ms normal
            } else {
                alpha = 0.28 // Fast ~35 ms gain reduction for loud syllables
            }
            currentGain += (desiredGain - currentGain) * alpha
        } else {
            isGateOpen = false
            silenceHangoverFrames += 1
            if silenceHangoverFrames > 30 {
                // After 300 ms sustained silence, relax smoothly back to unity (0 dB) so silence never becomes hiss!
                currentGain += (1.0 - currentGain) * 0.08
            }
            // During short <=300 ms pauses between whispered words, hold gain frozen cleanly.
        }

        currentGain = max(Self.minGainLinear, min(maxGain, currentGain))

        // Apply per-sample linear gain ramp -> post-AGC -6 dBFS soft-knee tanh ceiling -> TPDF dithered Int16
        let startGain = prevAppliedGain
        let gainStep = (currentGain - startGain) / Float(Self.agcFrameSamples)

        for i in 0..<Self.agcFrameSamples {
            let g = startGain + gainStep * Float(i)
            let conditioned = Self.softKneeTanhLimit(agcFrameBuffer[i] * g)
            postSumSq += Double(conditioned) * Double(conditioned)
            outInt16Scratch[outCount] = quantizeDitheredInt16(conditioned)
            outCount += 1
        }
    }

    /// C1-continuous soft-knee `tanh` limiter: 100% linear below knee (-9.74 dBFS), smooth asymptote at -6 dBFS.
    @inline(__always)
    private static func softKneeTanhLimit(_ x: Float) -> Float {
        let absX = abs(x)
        if absX <= kneeLinear {
            return x
        }
        let headroom = ceilingLinear - kneeLinear
        let excess = (absX - kneeLinear) / headroom
        let limited = kneeLinear + headroom * tanhf(excess)
        return x >= 0 ? limited : -limited
    }

    /// Triangular PDF (TPDF) dithered + rounded Float32 -> Int16 quantization (eliminates raw truncation dead-zone).
    @inline(__always)
    private func quantizeDitheredInt16(_ sample: Float) -> Int16 {
        let clamped = max(-1.0, min(1.0, sample))
        let u1 = nextUniformFloat()
        let u2 = nextUniformFloat()
        let dither = u1 - u2 // Triangular PDF in (-1.0, +1.0) LSB, zero mean
        let scaled = clamped * 32767.0 + dither
        return Int16(clamping: Int(lrintf(scaled)))
    }

    /// Zero-allocation xorshift64* uniform float in [0.0, 1.0).
    @inline(__always)
    private func nextUniformFloat() -> Float {
        var x = prngState
        x ^= x >> 12
        x ^= x << 25
        x ^= x >> 27
        prngState = x
        let mixed = x &* 0x2545_F491_4F6C_DD1D
        // Top 24 bits -> exact [0, 1) IEEE-754 mantissa
        return Float(mixed >> 40) * (1.0 / 16_777_216.0)
    }
}
