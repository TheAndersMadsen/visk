import UIKit

/// One slot in the suggestion bar.
public struct ViskSuggestion: Equatable, Sendable, ExpressibleByStringLiteral {
    public enum Kind: Equatable, Sendable {
        /// A completion or prediction. Tapping inserts it.
        case plain
        /// Exactly what the user typed, shown in quotes. Tapping keeps it and stops autocorrect.
        case verbatim
        /// The word that space will put in. Drawn highlighted, like the stock keyboard.
        case autocorrect
    }

    public let text: String
    public let kind: Kind

    public init(_ text: String, kind: Kind = .plain) {
        self.text = text
        self.kind = kind
    }

    public init(stringLiteral value: String) {
        self.init(value)
    }
}

public enum ViskTopBarMode: Equatable, Sendable {
    case idle(predictions: [ViskSuggestion])
    case listening(partialText: String, elapsedSeconds: Int, isProcessing: Bool, demoWave: Bool)
    case postInsert(latencyMs: Int?, hasRawVariant: Bool, showingRaw: Bool)
    case error(message: String)
}

@MainActor
public protocol ViskTopBarDelegate: AnyObject {
    func topBarDidTapSuggestion(_ suggestion: ViskSuggestion)
    func topBarDidTapCancelDictation()
    func topBarDidTapFinishDictation()
    func topBarDidTapToggleRaw()
    func topBarDidTapUndoDictation()
    func topBarDidTapDismissError()
    func topBarDidTapMic()
}

/// 100% FLAT & BORDERLESS 50.0 pt Stock iOS 27.1 Predictive Bar:
/// - Idle: 3 bare 17.0 pt SF Pro Regular prediction columns separated by two 1.0 x 24.0 pt vertical hairlines.
///   ZERO floating capsules, ZERO borders, ZERO permanent mic pill!
/// - Listening/Processing: Smoothly cross-fades to a clean Apple-minimal dictation strip (bare xmark,
///   compact Amber->Coral waveform + live streaming Danglish transcript + tabular clock, flat #007AFF checkmark).
/// - Post-Insert (3.5s): Reuses the exact 3 flat predictive slots (✓ 240 ms | Raw | Undo).
public final class ViskTopBarView: UIView {
    public weak var delegate: ViskTopBarDelegate?

    private var theme: ViskKeyboardTheme
    private var mode: ViskTopBarMode = .idle(predictions: [])

    // Idle & Post-Insert flat 3-column predictive bar
    private let flatSlotsContainer = UIView()
    private let slotButtons: [UIButton] = (0..<3).map { _ in UIButton(type: .custom) }
    private let slotHighlights: [CALayer] = (0..<3).map { _ in CALayer() }
    private let dividerLeft = CALayer()
    private let dividerRight = CALayer()
    private var currentPredictions: [ViskSuggestion] = []
    /// Visk mic at the right end of the idle bar, for devices where iOS keeps the bottom-right corner for its own mic.
    private let micButton = UIButton(type: .custom)
    public var showsMicButton: Bool = false {
        didSet {
            guard oldValue != showsMicButton else { return }
            refreshMicVisibility()
            setNeedsLayout()
        }
    }

    // Active Dictation flat native strip (only visible while actively listening/processing!)
    private let listeningContainer = UIView()
    private let cancelButton = UIButton(type: .system)
    private let waveformView = ViskWaveformView()
    private let whisperBadgeLabel = UILabel()
    private let partialLabel = UILabel()
    private let timerLabel = UILabel()
    private let doneButton = UIButton(type: .system)
    public private(set) var whisperModeEnabled: Bool = false

    // Flat Error banner
    private let errorButton = UIButton(type: .system)

    public init(theme: ViskKeyboardTheme) {
        self.theme = theme
        super.init(frame: .zero)
        setupHierarchy()
        applyTheme(theme)
        setMode(mode, animated: false)
    }

    public required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    private func setupHierarchy() {
        backgroundColor = .clear

        // Flat 3-column predictive bar
        flatSlotsContainer.backgroundColor = .clear
        addSubview(flatSlotsContainer)

        flatSlotsContainer.layer.addSublayer(dividerLeft)
        flatSlotsContainer.layer.addSublayer(dividerRight)

        for (index, button) in slotButtons.enumerated() {
            let highlight = slotHighlights[index]
            highlight.cornerRadius = 9.0
            highlight.cornerCurve = .continuous
            highlight.isHidden = true
            flatSlotsContainer.layer.insertSublayer(highlight, at: 0)

            button.tag = index
            button.backgroundColor = .clear
            button.titleLabel?.font = UIFont.systemFont(ofSize: 17.0, weight: .regular)
            button.titleLabel?.lineBreakMode = .byTruncatingTail
            button.addTarget(self, action: #selector(onTapSlot(_:)), for: .touchUpInside)
            button.addTarget(self, action: #selector(onSlotTouchDown(_:)), for: [.touchDown, .touchDragEnter])
            button.addTarget(self, action: #selector(onSlotTouchUp(_:)), for: [.touchUpInside, .touchUpOutside, .touchCancel, .touchDragExit])
            flatSlotsContainer.addSubview(button)
        }

        let micConfig = UIImage.SymbolConfiguration(pointSize: 16.0, weight: .semibold)
        micButton.setImage(UIImage(systemName: "mic.fill", withConfiguration: micConfig), for: .normal)
        micButton.layer.cornerCurve = .continuous
        micButton.accessibilityLabel = "Dictate with Visk"
        micButton.isHidden = true
        micButton.addTarget(self, action: #selector(onTapMic), for: .touchUpInside)
        micButton.addTarget(self, action: #selector(onMicTouchDown), for: [.touchDown, .touchDragEnter])
        micButton.addTarget(self, action: #selector(onMicTouchUp), for: [.touchUpInside, .touchUpOutside, .touchCancel, .touchDragExit])
        addSubview(micButton)

        // Active Dictation strip (flat & sleek right on the dock glass)
        listeningContainer.backgroundColor = .clear
        listeningContainer.isHidden = true
        addSubview(listeningContainer)

        let xConfig = UIImage.SymbolConfiguration(pointSize: 17.0, weight: .medium)
        cancelButton.setImage(UIImage(systemName: "xmark", withConfiguration: xConfig), for: .normal)
        cancelButton.tintColor = .systemRed
        cancelButton.accessibilityLabel = "Cancel Dictation"
        cancelButton.addTarget(self, action: #selector(onTapCancel), for: .touchUpInside)
        listeningContainer.addSubview(cancelButton)

        listeningContainer.addSubview(waveformView)

        whisperBadgeLabel.text = "WHISPER"
        whisperBadgeLabel.font = UIFont.systemFont(ofSize: 9.5, weight: .bold)
        whisperBadgeLabel.textAlignment = .center
        whisperBadgeLabel.layer.cornerRadius = 9.0
        whisperBadgeLabel.layer.cornerCurve = .continuous
        whisperBadgeLabel.clipsToBounds = true
        whisperBadgeLabel.isHidden = true
        listeningContainer.addSubview(whisperBadgeLabel)

        partialLabel.font = UIFont.systemFont(ofSize: 16.0, weight: .regular)
        partialLabel.lineBreakMode = .byTruncatingHead
        partialLabel.numberOfLines = 1
        listeningContainer.addSubview(partialLabel)

        timerLabel.font = UIFont.monospacedDigitSystemFont(ofSize: 13.0, weight: .medium)
        timerLabel.textAlignment = .right
        listeningContainer.addSubview(timerLabel)

        let checkConfig = UIImage.SymbolConfiguration(pointSize: 14.5, weight: .semibold)
        doneButton.setImage(UIImage(systemName: "checkmark", withConfiguration: checkConfig), for: .normal)
        doneButton.tintColor = .white
        doneButton.backgroundColor = ViskKeyboardTheme.stockSystemBlue
        doneButton.layer.cornerRadius = 15.0
        doneButton.layer.cornerCurve = .continuous
        doneButton.accessibilityLabel = "Insert Dictation"
        doneButton.addTarget(self, action: #selector(onTapDone), for: .touchUpInside)
        listeningContainer.addSubview(doneButton)

        // Flat error button
        errorButton.titleLabel?.font = UIFont.systemFont(ofSize: 15.0, weight: .regular)
        errorButton.titleLabel?.lineBreakMode = .byTruncatingTail
        errorButton.isHidden = true
        errorButton.addTarget(self, action: #selector(onTapDismissError), for: .touchUpInside)
        addSubview(errorButton)
    }

    public func applyTheme(_ theme: ViskKeyboardTheme) {
        self.theme = theme
        waveformView.applyTheme(theme)

        dividerLeft.backgroundColor = theme.predictiveDividerColor.cgColor
        dividerRight.backgroundColor = theme.predictiveDividerColor.cgColor

        for button in slotButtons {
            button.setTitleColor(theme.predictiveTextColor, for: .normal)
        }
        refreshSlotHighlights()

        partialLabel.textColor = theme.primaryGlyphColor
        timerLabel.textColor = theme.isDark ? ViskKeyboardTheme.viskAmber : ViskKeyboardTheme.viskCoral
        let whisperAccent = theme.isDark
            ? UIColor(red: 0.62, green: 0.78, blue: 1.0, alpha: 1.0)
            : UIColor(red: 0.22, green: 0.42, blue: 0.88, alpha: 1.0)
        whisperBadgeLabel.textColor = whisperAccent
        whisperBadgeLabel.backgroundColor = whisperAccent.withAlphaComponent(theme.isDark ? 0.18 : 0.14)
        errorButton.setTitleColor(theme.isDark ? UIColor(red: 1.0, green: 0.48, blue: 0.45, alpha: 1.0) : .systemRed, for: .normal)
        micButton.tintColor = theme.isDark ? ViskKeyboardTheme.viskAmber : ViskKeyboardTheme.viskCoral
        micButton.backgroundColor = micFill(pressed: false)
        refreshModeContent()
    }

    private enum ModeKind: Equatable {
        case idle, listening, postInsert, error
    }

    private func kind(of m: ViskTopBarMode) -> ModeKind {
        switch m {
        case .idle: return .idle
        case .listening: return .listening
        case .postInsert: return .postInsert
        case .error: return .error
        }
    }

    public func setMode(_ newMode: ViskTopBarMode, animated: Bool = true) {
        let oldKind = kind(of: self.mode)
        let newKind = kind(of: newMode)
        self.mode = newMode

        // Fast path when already in `.listening`: update partial text, timer & processing flag
        // directly WITHOUT cross-dissolving or restarting the 120Hz waveform animation!
        if oldKind == .listening && newKind == .listening {
            if case .listening(_, _, let isProcessing, let demoWave) = newMode {
                waveformView.setProcessing(isProcessing)
                if demoWave {
                    waveformView.renderStaticShowcasePattern()
                }
            }
            refreshModeContent()
            return
        }

        let apply = {
            self.flatSlotsContainer.isHidden = true
            self.listeningContainer.isHidden = true
            self.errorButton.isHidden = true

            switch newMode {
            case .idle:
                self.flatSlotsContainer.isHidden = false
                self.waveformView.stopAnimating()
            case .listening(_, _, let isProcessing, let demoWave):
                self.listeningContainer.isHidden = false
                self.waveformView.startAnimating(processing: isProcessing, demoWave: demoWave)
                if demoWave {
                    self.waveformView.renderStaticShowcasePattern()
                }
            case .postInsert:
                self.flatSlotsContainer.isHidden = false
                self.waveformView.stopAnimating()
            case .error:
                self.errorButton.isHidden = false
                self.waveformView.stopAnimating()
            }
            self.refreshModeContent()
            self.refreshMicVisibility()
            self.setNeedsLayout()
            self.layoutIfNeeded()
        }

        if animated && oldKind != newKind {
            UIView.transition(with: self, duration: 0.16, options: .transitionCrossDissolve, animations: apply)
        } else {
            apply()
        }
    }

    public func updateAudioLevel(_ rms: Float) {
        waveformView.setLevel(rms)
    }

    public func setWhisperMode(_ enabled: Bool) {
        guard whisperModeEnabled != enabled else { return }
        whisperModeEnabled = enabled
        waveformView.whisperMode = enabled
        whisperBadgeLabel.isHidden = !enabled
        refreshModeContent()
        setNeedsLayout()
    }

    private func refreshModeContent() {
        switch mode {
        case .idle(let predictions):
            currentPredictions = predictions
            for i in 0..<3 {
                let item: ViskSuggestion? = i < predictions.count ? predictions[i] : nil
                let word = item?.text ?? ""
                let title = (item?.kind == .verbatim && !word.isEmpty) ? "\u{201C}\(word)\u{201D}" : word
                slotButtons[i].setTitle(title, for: .normal)
                slotButtons[i].setTitleColor(
                    item?.kind == .autocorrect ? theme.primaryGlyphColor : theme.predictiveTextColor,
                    for: .normal
                )
                slotButtons[i].isEnabled = !word.isEmpty
            }
            refreshSlotHighlights()

        case .listening(let partialText, let elapsedSeconds, let isProcessing, _):
            whisperBadgeLabel.isHidden = !whisperModeEnabled
            if partialText.isEmpty {
                partialLabel.text = isProcessing ? "Transcribing…" : (whisperModeEnabled ? "Whispering…" : "Listening…")
                partialLabel.textColor = theme.predictiveTextColor
            } else {
                partialLabel.text = partialText
                partialLabel.textColor = theme.primaryGlyphColor
            }
            let mins = elapsedSeconds / 60
            let secs = elapsedSeconds % 60
            timerLabel.text = String(format: "%d:%02d", mins, secs)

        case .postInsert(let latencyMs, let hasRawVariant, let showingRaw):
            currentPredictions = []
            refreshSlotHighlights()
            let msTitle = latencyMs.map { "✓ \($0) ms" } ?? "✓ Inserted"
            slotButtons[0].setTitle(msTitle, for: .normal)
            slotButtons[0].setTitleColor(theme.predictiveTextColor, for: .normal)
            slotButtons[0].isEnabled = false

            if hasRawVariant {
                slotButtons[1].setTitle(showingRaw ? "Formatted" : "Raw", for: .normal)
                slotButtons[1].setTitleColor(ViskKeyboardTheme.stockSystemBlue, for: .normal)
                slotButtons[1].isEnabled = true
            } else {
                slotButtons[1].setTitle("", for: .normal)
                slotButtons[1].isEnabled = false
            }

            slotButtons[2].setTitle("Undo", for: .normal)
            slotButtons[2].setTitleColor(ViskKeyboardTheme.stockSystemBlue, for: .normal)
            slotButtons[2].isEnabled = true

        case .error(let message):
            errorButton.setTitle(message, for: .normal)
        }
    }

    public override func layoutSubviews() {
        super.layoutSubviews()
        let w = bounds.width
        let h = bounds.height
        guard w > 40, h > 10 else { return }

        let micSide: CGFloat = 36.0
        let micTrailing: CGFloat = (w >= 450) ? 14.0 : 10.0
        let micReserved = micButton.isHidden ? 0 : micSide + micTrailing + 4.0
        micButton.frame = CGRect(x: w - micTrailing - micSide, y: floor((h - micSide) * 0.5), width: micSide, height: micSide)
        micButton.layer.cornerRadius = micSide * 0.5

        flatSlotsContainer.frame = CGRect(x: 0, y: 0, width: w - micReserved, height: h)
        listeningContainer.frame = bounds
        errorButton.frame = bounds.insetBy(dx: 18, dy: 0)

        // Exact stock iOS 27.1 predictive bar divider positions: 34.2% & 65.6%, 1.0 x 24.0 pt centered vertically
        let slotsW = w - micReserved
        let div1X = floor(slotsW * 0.342)
        let div2X = floor(slotsW * 0.656)
        let divH: CGFloat = 24.0
        let divY = floor((h - divH) * 0.5)

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        dividerLeft.frame = CGRect(x: div1X, y: divY, width: 1.0, height: divH)
        dividerRight.frame = CGRect(x: div2X, y: divY, width: 1.0, height: divH)
        CATransaction.commit()

        // 3 equal-feeling columns matching Apple's 18.6% / 50.0% / 81.4% centers
        let padX: CGFloat = 12.0
        slotButtons[0].frame = CGRect(x: padX, y: 0, width: max(20, div1X - padX - 4), height: h)
        slotButtons[1].frame = CGRect(x: div1X + 4, y: 0, width: max(20, div2X - div1X - 8), height: h)
        slotButtons[2].frame = CGRect(x: div2X + 4, y: 0, width: max(20, slotsW - div2X - (micReserved > 0 ? 4 : padX) - 4), height: h)
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for (index, highlight) in slotHighlights.enumerated() {
            highlight.frame = slotButtons[index].frame.insetBy(dx: 2, dy: 7)
        }
        CATransaction.commit()

        // Active Dictation flat strip layout (aligned cleanly with outer margins)
        let sidePad: CGFloat = (w >= 450) ? 20.0 : 14.0
        let cancelSize: CGFloat = 32.0
        let doneSize: CGFloat = 30.0
        let centerY = h * 0.5

        cancelButton.frame = CGRect(x: sidePad, y: floor(centerY - cancelSize * 0.5), width: cancelSize, height: cancelSize)
        doneButton.frame = CGRect(x: w - sidePad - doneSize, y: floor(centerY - doneSize * 0.5), width: doneSize, height: doneSize)

        let waveW: CGFloat = 46.0
        let waveH: CGFloat = 18.0
        waveformView.frame = CGRect(
            x: cancelButton.frame.maxX + 10.0,
            y: floor(centerY - waveH * 0.5),
            width: waveW,
            height: waveH
        )

        let timerW: CGFloat = 36.0
        timerLabel.frame = CGRect(
            x: doneButton.frame.minX - timerW - 10.0,
            y: 0,
            width: timerW,
            height: h
        )

        let partialX: CGFloat
        if whisperModeEnabled {
            let badgeW: CGFloat = 54.0
            let badgeH: CGFloat = 18.0
            whisperBadgeLabel.frame = CGRect(
                x: waveformView.frame.maxX + 8.0,
                y: floor(centerY - badgeH * 0.5),
                width: badgeW,
                height: badgeH
            )
            partialX = whisperBadgeLabel.frame.maxX + 8.0
        } else {
            whisperBadgeLabel.frame = .zero
            partialX = waveformView.frame.maxX + 10.0
        }
        let partialW = max(24.0, timerLabel.frame.minX - partialX - 8.0)
        partialLabel.frame = CGRect(x: partialX, y: 0, width: partialW, height: h)
    }

    // MARK: - Actions

    /// Autocorrect slot gets a soft rounded fill (like the stock QuickType bar); a pressed slot gets the same fill.
    private var pressedSlotIndex: Int?

    private func refreshSlotHighlights() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for (index, highlight) in slotHighlights.enumerated() {
            let isAutocorrect = index < currentPredictions.count && currentPredictions[index].kind == .autocorrect
            let isPressed = pressedSlotIndex == index
            highlight.isHidden = !(isAutocorrect || isPressed)
            if isPressed {
                highlight.backgroundColor = (theme.isDark ? UIColor(white: 1.0, alpha: 0.22) : UIColor(white: 0.0, alpha: 0.10)).cgColor
            } else {
                highlight.backgroundColor = (theme.isDark ? UIColor(white: 1.0, alpha: 0.13) : UIColor(white: 1.0, alpha: 0.95)).cgColor
            }
        }
        CATransaction.commit()
    }

    @objc private func onSlotTouchDown(_ sender: UIButton) {
        guard sender.isEnabled else { return }
        if case .idle = mode {
            pressedSlotIndex = sender.tag
            refreshSlotHighlights()
        }
    }

    @objc private func onSlotTouchUp(_ sender: UIButton) {
        guard pressedSlotIndex != nil else { return }
        pressedSlotIndex = nil
        refreshSlotHighlights()
    }

    @objc private func onTapSlot(_ sender: UIButton) {
        switch mode {
        case .idle:
            guard sender.tag < currentPredictions.count else { return }
            let item = currentPredictions[sender.tag]
            if !item.text.isEmpty {
                delegate?.topBarDidTapSuggestion(item)
            }
        case .postInsert:
            if sender.tag == 1 {
                delegate?.topBarDidTapToggleRaw()
            } else if sender.tag == 2 {
                delegate?.topBarDidTapUndoDictation()
            }
        default:
            break
        }
    }

    private func micFill(pressed: Bool) -> UIColor {
        if theme.isDark {
            return UIColor(white: 1.0, alpha: pressed ? 0.24 : 0.12)
        }
        return UIColor(white: 0.0, alpha: pressed ? 0.12 : 0.06)
    }

    private func refreshMicVisibility() {
        var isIdle = false
        if case .idle = mode { isIdle = true }
        let hidden = !(showsMicButton && isIdle)
        if micButton.isHidden != hidden {
            micButton.isHidden = hidden
            setNeedsLayout()
        }
    }

    @objc private func onTapMic() { delegate?.topBarDidTapMic() }
    @objc private func onMicTouchDown() { micButton.backgroundColor = micFill(pressed: true) }
    @objc private func onMicTouchUp() { micButton.backgroundColor = micFill(pressed: false) }

    @objc private func onTapCancel() { delegate?.topBarDidTapCancelDictation() }
    @objc private func onTapDone() { delegate?.topBarDidTapFinishDictation() }
    @objc private func onTapDismissError() { delegate?.topBarDidTapDismissError() }
}
