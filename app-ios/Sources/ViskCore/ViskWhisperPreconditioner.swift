import Accelerate
import AVFoundation
import Foundation

/// Audio preconditioning for the Visk server: any hardware rate -> 16 kHz mono Int16 LE.
///
/// Normal mode keeps speech as clean as possible. Whisper is trained on clean 16 kHz audio, and in offline tests
/// the earlier chain (7.2 kHz biquad + linear resampler, lookahead limiter, syllabic AGC, `tanh` ceiling) raised
/// the word error rate by 10-15% relative. Any time-varying gain hurt, even a slow boost-only one, while
/// unprocessed audio 20 dB below normal recording level transcribed as well as normal-level audio. So:
/// 1. One-pole DC blocker (20 Hz)
/// 2. Kaiser-windowed sinc resampler to 16 kHz (passband to about 7.4 kHz, stopband from about 8.2 kHz)
/// 3. Rounded + TPDF-dithered Float32 -> Int16, no gain
///
/// Whisper Mode keeps its 90 Hz 4th-order HPF, 5 ms lookahead `tanh` limiter and fast noise-gated AGC
/// (up to +30 dB), because whispered speech has to be lifted far above the room noise. It shares the resampler.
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
    private static let targetRMSLinear: Float = 0.12589254 // -18.0 dBFS (Whisper Mode AGC)
    private static let maxGainWhisper: Float = 31.622776 // +30.0 dB
    private static let minGainLinear: Float = 0.25118864 // -12.0 dB
    private static let lookaheadSamples: Int = 80        // 5.0 ms @ 16 kHz
    private static let agcFrameSamples: Int = 160        // 10.0 ms @ 16 kHz (4 x 2.5 ms sub-frames)

    // Mode configuration
    public var whisperMode: Bool {
        didSet {
            if whisperMode != oldValue {
                resetLookahead()
                agcFramePos = 0
                currentGain = 1.0
            }
        }
    }

    // Input rate & filter states
    private var inputRate: Double = 48_000.0
    private var resampler = ViskSincResampler(inputRate: 48_000.0, outputRate: 16_000.0)
    private var hpf1 = Biquad()
    private var hpf2 = Biquad()
    private var dcCoeff: Float = 0.9974
    private var dcPrevInput: Float = 0.0
    private var dcPrevOutput: Float = 0.0

    // 5 ms lookahead transient limiter ring buffer (Whisper Mode)
    private var lookaheadDelay: [Float] = Array(repeating: 0.0, count: 80)
    private var lookaheadAbs: [Float] = Array(repeating: 0.0, count: 80)
    private var lookaheadIndex: Int = 0
    private var lookaheadPeakEnv: Float = 0.0
    private var lookaheadGainEnv: Float = 1.0
    private let lookaheadReleaseCoeff: Float = Float(exp(-1.0 / (0.025 * 16_000.0)))
    private let lookaheadAttackCoeff: Float = Float(exp(-1.0 / (0.0015 * 16_000.0)))

    // Whisper Mode noise-gated AGC state (10 ms frames)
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

    // Pre-allocated scratch arrays (no per-callback allocations after warm-up)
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
        if safeRate != inputRate {
            resampler = ViskSincResampler(inputRate: safeRate, outputRate: Self.targetSampleRate)
        }
        inputRate = safeRate

        // Exact 4th-order Butterworth HPF Q-factors: Q1 = 1/(2*cos(3pi/8)), Q2 = 1/(2*cos(pi/8))
        hpf1.configureHighPass(cutoffHz: 90.0, sampleRate: safeRate, q: 0.541196100146197)
        hpf2.configureHighPass(cutoffHz: 90.0, sampleRate: safeRate, q: 1.3065629648763766)
        dcCoeff = Float(1.0 - 2.0 * Double.pi * 20.0 / safeRate)
        dcPrevInput = 0.0
        dcPrevOutput = 0.0
        resampler.reset()
    }

    /// Resets dynamic state (gain, noise floor, lookahead delay, filter histories) for a brand-new capture session.
    public func resetDynamics() {
        hpf1.reset()
        hpf2.reset()
        dcPrevInput = 0.0
        dcPrevOutput = 0.0
        resampler.reset()
        resetLookahead()

        agcFramePos = 0
        noiseFloorRMS = 0.0005
        currentGain = 1.0
        prevAppliedGain = 1.0
        silenceHangoverFrames = 100
        isGateOpen = false
        lastPostAGCRMS = 0.0
    }

    private func resetLookahead() {
        for i in 0..<Self.lookaheadSamples {
            lookaheadDelay[i] = 0.0
            lookaheadAbs[i] = 0.0
        }
        lookaheadIndex = 0
        lookaheadPeakEnv = 0.0
        lookaheadGainEnv = 1.0
    }

    /// Processes an `AVAudioPCMBuffer` (Float32 or Int16, mono or multi-channel, any hardware rate) into
    /// preconditioned 16 kHz mono Int16 LE PCM and invokes `consumer` with the raw bytes and the output RMS.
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

    /// Flushes the resampler lookahead, plus the limiter lookahead and partial 10 ms AGC frame in Whisper Mode, at the
    /// end of an utterance so the final consonants are never truncated. The resampler state is left untouched, so a
    /// continuously running capture (pre-roll) carries on seamlessly.
    public func flush(
        consumer: (_ pcmBytes: UnsafeRawBufferPointer, _ postAGCRMS: Float) -> Void
    ) {
        let tailCount = resampler.renderTail(into: &resampledScratch)
        let maxOut = tailCount + Self.lookaheadSamples + 2 * Self.agcFrameSamples
        ensureOutInt16Capacity(maxOut)

        var outCount = 0
        var postSumSq: Double = 0.0

        for i in 0..<tailCount {
            pushResampledSample(resampledScratch[i], outCount: &outCount, postSumSq: &postSumSq)
        }
        if whisperMode {
            for _ in 0..<Self.lookaheadSamples {
                agcFrameBuffer[agcFramePos] = processLookaheadSample(0.0)
                agcFramePos += 1
                if agcFramePos >= Self.agcFrameSamples {
                    processCompletedAGCFrame(outCount: &outCount, postSumSq: &postSumSq)
                    agcFramePos = 0
                }
            }
        }

        // Flush any partial residual (<160 samples) with the current gain (no extra zero padding)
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
        // Stage 1: 90 Hz 4th-order HPF (Whisper Mode) or 20 Hz DC blocker (normal), at the input rate
        if whisperMode {
            for i in 0..<frameCount {
                monoScratch[i] = Float(hpf2.process(hpf1.process(Double(monoScratch[i]))))
            }
        } else {
            let r = dcCoeff
            var x1 = dcPrevInput
            var y1 = dcPrevOutput
            for i in 0..<frameCount {
                let x = monoScratch[i]
                let y = x - x1 + r * y1
                x1 = x
                y1 = y
                monoScratch[i] = y
            }
            dcPrevInput = x1
            dcPrevOutput = y1
        }

        // Stage 2: Kaiser-windowed sinc resampler -> 16 kHz Float32
        let resampledCount = monoScratch.withUnsafeBufferPointer { buf in
            resampler.process(buf.baseAddress!, count: frameCount, into: &resampledScratch)
        }
        guard resampledCount > 0 else { return }

        // Ensure output scratch can hold all completed 10 ms frames from this callback
        ensureOutInt16Capacity(resampledCount + Self.agcFrameSamples)

        var outCount = 0
        var postSumSq: Double = 0.0
        for i in 0..<resampledCount {
            pushResampledSample(resampledScratch[i], outCount: &outCount, postSumSq: &postSumSq)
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

    /// Stage 3: normal mode quantizes the clean signal directly; Whisper Mode runs the lookahead limiter and the
    /// noise-gated AGC first.
    @inline(__always)
    private func pushResampledSample(_ sample: Float, outCount: inout Int, postSumSq: inout Double) {
        guard whisperMode else {
            postSumSq += Double(sample) * Double(sample)
            outInt16Scratch[outCount] = quantizeDitheredInt16(sample)
            outCount += 1
            return
        }
        agcFrameBuffer[agcFramePos] = processLookaheadSample(sample)
        agcFramePos += 1
        if agcFramePos >= Self.agcFrameSamples {
            processCompletedAGCFrame(outCount: &outCount, postSumSq: &postSumSq)
            agcFramePos = 0
        }
    }

    private func ensureOutInt16Capacity(_ needed: Int) {
        if outInt16Scratch.count < needed {
            outInt16Scratch = Array(repeating: 0, count: needed)
        }
    }

    /// Adaptive noise-floor tracker (tracks down fast, tracks steady room noise up very slowly).
    @inline(__always)
    private func trackNoiseFloor(_ rms: Float) {
        if rms < noiseFloorRMS {
            noiseFloorRMS = noiseFloorRMS * 0.85 + rms * 0.15
        } else if rms < noiseFloorRMS * 2.2 {
            noiseFloorRMS = noiseFloorRMS * 0.996 + rms * 0.004
        }
        noiseFloorRMS = max(0.0001, min(0.015, noiseFloorRMS))
    }

    /// Whisper Mode: 5 ms lookahead peak-envelope + C1 soft-knee tanh transient limiter (ceiling -6 dBFS).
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

    /// Whisper Mode: click-immune median-of-subframes noise-gated AGC -> post-AGC soft-knee ceiling -> TPDF Int16.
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

        trackNoiseFloor(robustRMS)

        let minSpeechRMS: Float = 0.00141 // -57 dBFS
        let snrMargin: Float = 1.8        // +5.1 dB above noise floor
        let maxGain = Self.maxGainWhisper
        let gateThreshold = max(minSpeechRMS, noiseFloorRMS * snrMargin)

        prevAppliedGain = currentGain

        if robustRMS >= gateThreshold {
            isGateOpen = true
            silenceHangoverFrames = 0
            let desiredGain = max(Self.minGainLinear, min(maxGain, Self.targetRMSLinear / max(robustRMS, 1e-6)))
            // Brisk ~45 ms rise for whispers, fast ~35 ms gain reduction for loud syllables
            let alpha: Float = desiredGain > currentGain ? 0.22 : 0.28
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

/// Kaiser-windowed sinc resampler (bandlimited interpolation) for streaming mono Float32 audio.
/// The cutoff sits at 97% of the lower Nyquist rate; at 16 kHz output the passband reaches about 7.4 kHz and
/// the stopband (about -70 dB) starts near 8.2 kHz. The WebAudio bridge (`WKAudioBridge`) runs the same design.
final class ViskSincResampler {
    let isUnity: Bool
    private let step: Double          // input samples per output sample
    private let halfWidth: Int        // kernel half-width in input samples
    private static let tableResolution: Int = 64 // table points per input sample
    private var table: [Float]
    private var kernel: [Float]       // integer ratios (48 -> 16 kHz): one fixed polyphase kernel, no interpolation
    private var tapIndex: [Float]     // fractional path scratch: table positions and weights of one kernel
    private var tapWeight: [Float]
    private var history: [Float]
    private var historyCount: Int
    private var position: Double      // input position (history index) of the next output sample

    init(inputRate: Double, outputRate: Double) {
        step = inputRate / outputRate
        isUnity = abs(step - 1.0) < 1e-6
        let cutoff = 0.485 * min(1.0, outputRate / inputRate) // cycles per input sample
        halfWidth = Int((20.7 / cutoff).rounded(.up))
        let beta = 6.76
        let i0Beta = Self.besselI0(beta)
        let hw = halfWidth
        let resolution = Self.tableResolution
        let count = hw * resolution + 2
        var tab = [Float](repeating: 0.0, count: count)
        for k in 0..<count {
            let x = Double(k) / Double(resolution)
            if x >= Double(hw) { break }
            let u = x / Double(hw)
            let arg = 2.0 * cutoff * x
            let sinc = arg == 0 ? 1.0 : sin(Double.pi * arg) / (Double.pi * arg)
            tab[k] = Float(2.0 * cutoff * sinc * Self.besselI0(beta * (1.0 - u * u).squareRoot()) / i0Beta)
        }
        var ker: [Float] = []
        if !isUnity, step == step.rounded() {
            ker = (-hw...hw).map { tab[abs($0) * resolution] }
            let sum = ker.reduce(0, +)
            if sum > 0 { ker = ker.map { $0 / sum } }
        }
        table = tab
        kernel = ker
        tapIndex = [Float](repeating: 0.0, count: 2 * hw + 2)
        tapWeight = [Float](repeating: 0.0, count: 2 * hw + 2)
        history = [Float](repeating: 0.0, count: 8192)
        historyCount = hw
        position = Double(hw)
    }

    /// Starts a new stream: clears the history to silence.
    func reset() {
        for i in 0..<min(history.count, historyCount + halfWidth) { history[i] = 0.0 }
        historyCount = halfWidth
        position = Double(halfWidth)
    }

    /// Appends `count` input samples and writes every output sample that is now complete into `output`
    /// (grown when needed). Returns the number of samples written.
    func process(_ input: UnsafePointer<Float>, count: Int, into output: inout [Float]) -> Int {
        if isUnity {
            if output.count < count { output = [Float](repeating: 0.0, count: count) }
            for i in 0..<count { output[i] = input[i] }
            return count
        }
        ensureHistoryCapacity(historyCount + count)
        let base = historyCount
        history.withUnsafeMutableBufferPointer { h in
            for i in 0..<count { h[base + i] = input[i] }
        }
        historyCount += count

        var t = position
        let produced = render(available: historyCount, position: &t, into: &output)
        position = t

        // Drop input that no future output sample needs.
        let drop = Int((position - Double(halfWidth)).rounded(.down))
        if drop > 0 {
            let keep = historyCount - drop
            history.withUnsafeMutableBufferPointer { h in
                guard let p = h.baseAddress else { return }
                memmove(p, p + drop, keep * MemoryLayout<Float>.size)
            }
            historyCount = keep
            position -= Double(drop)
        }
        return produced
    }

    /// Renders the output samples still held back for lookahead as if the input ended in silence.
    /// Leaves the stream state untouched.
    func renderTail(into output: inout [Float]) -> Int {
        if isUnity { return 0 }
        let padded = historyCount + halfWidth
        ensureHistoryCapacity(padded)
        let start = historyCount
        history.withUnsafeMutableBufferPointer { h in
            for i in start..<padded { h[i] = 0.0 }
        }
        var t = position
        return render(available: padded, position: &t, into: &output)
    }

    private func ensureHistoryCapacity(_ needed: Int) {
        if history.count < needed {
            history.append(contentsOf: [Float](repeating: 0.0, count: needed - history.count + 4096))
        }
    }

    /// The inner products run through vDSP, so the resampler stays cheap on the real-time audio thread even in
    /// unoptimized Debug builds.
    private func render(available: Int, position t: inout Double, into output: inout [Float]) -> Int {
        let hw = Double(halfWidth)
        let last = Double(available - 1)
        guard t + hw <= last else { return 0 }
        let maxOut = Int(((last - hw - t) / step).rounded(.down)) + 2
        if output.count < maxOut { output = [Float](repeating: 0.0, count: maxOut) }
        let step = self.step
        var produced = 0
        if !kernel.isEmpty {
            // Integer ratio: every output sample sits on an input sample, so one fixed kernel covers all of them.
            let taps = vDSP_Length(kernel.count)
            history.withUnsafeBufferPointer { h in
                kernel.withUnsafeBufferPointer { ker in
                    output.withUnsafeMutableBufferPointer { out in
                        guard let hp = h.baseAddress, let kp = ker.baseAddress, let op = out.baseAddress else { return }
                        while t + hw <= last {
                            vDSP_dotpr(kp, 1, hp + (Int(t) - halfWidth), 1, op + produced, taps)
                            produced += 1
                            t += step
                        }
                    }
                }
            }
            return produced
        }
        // Fractional ratio (for example 44.1 -> 16 kHz): interpolate the kernel from the table per output sample.
        let tableCount = vDSP_Length(table.count)
        var inc = Float(Self.tableResolution)
        history.withUnsafeBufferPointer { h in
            table.withUnsafeBufferPointer { tab in
                tapIndex.withUnsafeMutableBufferPointer { idx in
                    tapWeight.withUnsafeMutableBufferPointer { wts in
                        output.withUnsafeMutableBufferPointer { out in
                            guard let hp = h.baseAddress, let tp = tab.baseAddress, let ip = idx.baseAddress,
                                  let wp = wts.baseAddress, let op = out.baseAddress else { return }
                            while t + hw <= last {
                                let j0 = Int((t - hw).rounded(.up))
                                let n = vDSP_Length(Int((t + hw).rounded(.down)) - j0 + 1)
                                var start = Float((Double(j0) - t) * Double(Self.tableResolution))
                                vDSP_vramp(&start, &inc, ip, 1, n)
                                vDSP_vabs(ip, 1, ip, 1, n)
                                vDSP_vlint(tp, ip, 1, wp, 1, n, tableCount)
                                var acc: Float = 0.0
                                var wsum: Float = 0.0
                                vDSP_dotpr(wp, 1, hp + j0, 1, &acc, n)
                                vDSP_sve(wp, 1, &wsum, n)
                                op[produced] = wsum > 0 ? acc / wsum : 0.0
                                produced += 1
                                t += step
                            }
                        }
                    }
                }
            }
        }
        return produced
    }

    private static func besselI0(_ x: Double) -> Double {
        var sum = 1.0
        var term = 1.0
        for k in 1..<64 {
            let h = x / Double(2 * k)
            term *= h * h
            sum += term
            if term < sum * 1e-12 { break }
        }
        return sum
    }
}
