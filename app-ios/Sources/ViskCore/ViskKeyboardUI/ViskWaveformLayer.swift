import UIKit
import QuartzCore

/// 120Hz CoreAnimation Voice-Reactive Amber (#FFB02E) -> Coral (#FF5E45) LED Dot-Matrix Waveform
/// - Perceptual dB loudness mapping (-44 dB .. -8 dB) so soft conversational speech drives full 5-row dynamics
/// - Center-outward propagating 11-column energy history + gentle alive breathing ripple during quiet listening
/// - Continuous fractional dot glow & scale at 120Hz (zero binary stair-stepping or flat-line dead zone!)
public final class ViskWaveformView: UIView {
    private let columns = 11
    private let rows = 5
    private var dotLayers: [[CALayer]] = []
    private nonisolated(unsafe) var displayLink: CADisplayLink?

    private var phase: Double = 0
    private var lastFrameTimestamp: CFTimeInterval = 0
    private var lastSampleTime: CFTimeInterval = 0

    // Perceptual energy state (0.0 ... 1.0)
    private var latestPerceptualEnergy: Double = 0.0
    private var smoothedCenterEnergy: Double = 0.24
    private var historyHalf: [Double] = Array(repeating: 0.22, count: 6) // center (0) -> outer edge (5)
    private var displayColumns: [Double] = Array(repeating: 0.22, count: 11)
    private var propagationAccumulator: Double = 0

    public var whisperMode: Bool = false

    private var isProcessing: Bool = false
    private var isDemoActive: Bool = false
    private var inactiveColor: UIColor = UIColor(white: 1.0, alpha: 0.14)

    public override init(frame: CGRect) {
        super.init(frame: frame)
        isUserInteractionEnabled = false
        setupGrid()
    }

    public required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    deinit {
        displayLink?.invalidate()
    }

    private func setupGrid() {
        dotLayers = (0..<columns).map { _ in
            (0..<rows).map { _ in
                let dot = CALayer()
                dot.backgroundColor = inactiveColor.cgColor
                layer.addSublayer(dot)
                return dot
            }
        }
    }

    public func applyTheme(_ theme: ViskKeyboardTheme) {
        inactiveColor = theme.ledInactiveDot
        renderFrame()
    }

    /// Maps the linear RMS of the audio sent to the server (0...1) onto a perceptual dB scale (0...1).
    /// - Normal Mode: -62 dB (quiet room) -> 0.0, -18 dB -> 1.0. Normal-mode audio has no gain applied, so quiet
    ///   speech has to register too.
    /// - Whisper Mode (AGC-boosted): -58 dB (ultra-quiet whisper floor) -> 0.0, -10 dB -> 1.0
    public static func perceptualLevel(fromLinearRMS rms: Float, whisperMode: Bool = false) -> Double {
        let clamped = max(1e-4, Double(rms.isFinite ? rms : 0))
        let db = 20.0 * log10(clamped)
        if whisperMode {
            let normalized = max(0.0, min(1.0, (db + 58.0) / 48.0))
            return pow(normalized, 0.68)
        }
        let normalized = max(0.0, min(1.0, (db + 62.0) / 44.0))
        return pow(normalized, 0.72)
    }

    public func setLevel(_ rms: Float) {
        let perceptual = Self.perceptualLevel(fromLinearRMS: rms, whisperMode: whisperMode)
        latestPerceptualEnergy = perceptual
        lastSampleTime = CACurrentMediaTime()

        // Push fresh energy into the center of the symmetric wave immediately so syllables ripple outward live!
        for i in stride(from: historyHalf.count - 1, through: 1, by: -1) {
            historyHalf[i] = historyHalf[i - 1] * 0.90
        }
        historyHalf[0] = max(perceptual, historyHalf[0] * 0.45)
    }

    public func setProcessing(_ processing: Bool) {
        self.isProcessing = processing
    }

    public func startAnimating(processing: Bool = false, demoWave: Bool = false) {
        let alreadyRunning = (displayLink != nil)
        isProcessing = processing
        isDemoActive = demoWave
        if !alreadyRunning {
            lastFrameTimestamp = CACurrentMediaTime()
            let link = CADisplayLink(target: self, selector: #selector(tick(_:)))
            link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
            link.add(to: .main, forMode: .common)
            displayLink = link
            renderFrame()
        }
    }

    public func stopAnimating() {
        displayLink?.invalidate()
        displayLink = nil
        isProcessing = false
        isDemoActive = false
        latestPerceptualEnergy = 0
        smoothedCenterEnergy = 0.16
        historyHalf = Array(repeating: 0.16, count: 6)
        displayColumns = Array(repeating: 0.16, count: columns)
        renderFrame()
    }

    /// Snapshots a vivid organic waveform pattern immediately (for deterministic showcase rendering).
    public func renderStaticShowcasePattern() {
        isDemoActive = true
        smoothedCenterEnergy = 0.85
        historyHalf = [0.92, 0.84, 0.72, 0.58, 0.44, 0.34]
        displayColumns = [0.34, 0.44, 0.58, 0.72, 0.84, 0.92, 0.84, 0.72, 0.58, 0.44, 0.34]
        phase = 1.65
        renderFrame()
    }

    public override func layoutSubviews() {
        super.layoutSubviews()
        guard bounds.width > 0, bounds.height > 0 else { return }

        let dotSize: CGFloat = 3.2
        let colStep = (bounds.width - dotSize) / CGFloat(max(1, columns - 1))
        let rowStep = (bounds.height - dotSize) / CGFloat(max(1, rows - 1))

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for col in 0..<columns {
            for row in 0..<rows {
                let dot = dotLayers[col][row]
                dot.bounds = CGRect(x: 0, y: 0, width: dotSize, height: dotSize)
                dot.position = CGPoint(
                    x: CGFloat(col) * colStep + dotSize * 0.5,
                    y: CGFloat(row) * rowStep + dotSize * 0.5
                )
                dot.cornerRadius = dotSize * 0.5
            }
        }
        CATransaction.commit()
    }

    @objc private func tick(_ link: CADisplayLink) {
        let now = link.timestamp
        let dt = lastFrameTimestamp > 0 ? min(0.05, max(0.004, now - lastFrameTimestamp)) : (1.0 / 60.0)
        lastFrameTimestamp = now

        phase += dt * (isProcessing ? 7.8 : 6.2)

        // Decay stale audio sample gently if > 160 ms since last chunk so waveform never freezes on a loud frame
        let sampleAge = now - lastSampleTime
        let liveEnergy: Double
        if isDemoActive {
            let synthetic = 0.74 + 0.20 * sin(phase * 1.1) + 0.08 * cos(phase * 2.1)
            liveEnergy = max(0.55, min(0.98, synthetic))
        } else if sampleAge > 0.18 {
            liveEnergy = latestPerceptualEnergy * exp(-(sampleAge - 0.18) * 5.0)
        } else {
            liveEnergy = latestPerceptualEnergy
        }

        // Fast attack / smooth decay on center energy
        let attackRate = min(1.0, dt * 24.0)
        let releaseRate = min(1.0, dt * 8.5)
        let rate = liveEnergy > smoothedCenterEnergy ? attackRate : releaseRate
        smoothedCenterEnergy += (liveEnergy - smoothedCenterEnergy) * rate

        // Keep wave propagating smoothly between 80 ms audio chunks (every ~45 ms)
        propagationAccumulator += dt
        if propagationAccumulator >= 0.045 {
            propagationAccumulator = 0
            for i in stride(from: historyHalf.count - 1, through: 1, by: -1) {
                historyHalf[i] = historyHalf[i] * 0.55 + historyHalf[i - 1] * 0.40
            }
            historyHalf[0] = max(smoothedCenterEnergy, historyHalf[0] * 0.65)
        }

        let centerCol = (columns - 1) / 2 // 5
        for col in 0..<columns {
            let distIdx = abs(col - centerCol) // 0...5
            let distNorm = Double(distIdx) / Double(max(1, centerCol))
            let targetColEnergy: Double

            if isProcessing {
                let sweep = 0.5 + 0.5 * sin(phase * 1.35 - Double(col) * 0.65)
                let envelope = max(0.35, 1.0 - distNorm * 0.45)
                targetColEnergy = 0.28 + 0.68 * sweep * envelope
            } else {
                // Alive organic listening floor (0.24..0.40) so meter is visibly breathing immediately on mic tap,
                // seamlessly overtaken by real voice energy (up to 1.0 -> all 5 rows blazing!) as soon as you speak.
                let breath = 0.26 + 0.11 * sin(phase * 1.15 + Double(col) * 0.62) + 0.04 * cos(phase * 1.9 - Double(col) * 0.9)
                let voiceEnvelope = max(0.45, 1.0 - distNorm * 0.48)
                let ripple = 0.86 + 0.14 * sin(phase * 1.85 - Double(distIdx) * 0.95)
                let voiceCol = historyHalf[min(distIdx, historyHalf.count - 1)] * voiceEnvelope * ripple * 1.18
                targetColEnergy = min(1.0, max(breath, voiceCol))
            }

            let colRate = targetColEnergy > displayColumns[col] ? min(1.0, dt * 26.0) : min(1.0, dt * 11.0)
            displayColumns[col] += (targetColEnergy - displayColumns[col]) * colRate
        }

        renderFrame()
    }

    private func renderFrame() {
        let centerRow = Double(rows - 1) * 0.5 // 2.0

        CATransaction.begin()
        CATransaction.setDisableActions(true)

        for col in 0..<columns {
            let colEnergy = displayColumns[col]
            // Map 0.25 -> ~0.7 rows (soft center + inner glow), 0.65 -> 1.7 rows (3-4 rows), 0.95 -> 2.45 rows (all 5 rows!)
            let litHalfSpan = colEnergy * (centerRow + 0.55)

            for row in 0..<rows {
                let rowDist = abs(Double(row) - centerRow) // 2.0, 1.0, 0.0, 1.0, 2.0
                let dot = dotLayers[col][row]

                // Continuous fractional dot coverage so every 120Hz frame animates smoothly!
                let coverage = max(0.0, min(1.0, (litHalfSpan - rowDist + 0.52) / 0.82))

                if coverage > 0.05 {
                    let t = CGFloat(min(1.0, max(0.0, 1.0 - (rowDist / max(1.0, centerRow)))))
                    let r: CGFloat = 1.0
                    let g: CGFloat = 0.690 + (0.369 - 0.690) * t * 0.85
                    let b: CGFloat = 0.180 + (0.271 - 0.180) * t * 0.85
                    let alpha = CGFloat(0.22 + 0.78 * coverage)
                    let color = UIColor(red: r, green: g, blue: b, alpha: alpha)

                    dot.backgroundColor = color.cgColor
                    dot.shadowColor = UIColor(red: r, green: g, blue: b, alpha: 1.0).cgColor
                    dot.shadowRadius = CGFloat(2.0 + 1.4 * coverage)
                    dot.shadowOpacity = Float(0.74 * coverage)
                    dot.shadowOffset = .zero
                    let scale = CGFloat(0.88 + 0.20 * coverage)
                    dot.transform = CATransform3DMakeScale(scale, scale, 1.0)
                } else {
                    dot.backgroundColor = inactiveColor.cgColor
                    dot.shadowOpacity = 0
                    dot.transform = CATransform3DIdentity
                }
            }
        }

        CATransaction.commit()
    }
}
