import UIKit
import ViskCore

/// Pure UIKit Stock iOS 27.1 Liquid Glass Keyboard Extension Controller (Zero SwiftUI, < 20 MB RSS)
public final class KeyboardViewController: UIInputViewController, UIInputViewAudioFeedback {
    public var enableInputClicksWhenVisible: Bool { true }

    private lazy var keyboardView = ViskKeyboardView()
    private let textPredictor = ViskTextPredictor()
    private var dictationController: HybridDictationController?
    private var heightConstraint: NSLayoutConstraint?

    private var settings = ViskSettings()
    private var lastSpaceTapTime: CFAbsoluteTime = 0

    // Post-insert quick-revert (Raw / Undo) state
    private var lastFormattedText: String?
    private var lastRawText: String?
    private var lastInsertedText: String?
    private var isShowingRawVariant: Bool = false
    private var postInsertResetTimer: Timer?

    public override func viewDidLoad() {
        super.viewDidLoad()
        settings = ViskSettingsStore.shared.load()

        // Eliminate double-glass inner box seam: iOS 27's own native Liquid Glass keyboard sheet
        // sits right behind UIInputViewController.view and refracts the wallpaper seamlessly edge-to-edge!
        view.backgroundColor = .clear
        inputView?.allowsSelfSizing = true

        keyboardView.showsOwnGlassBackdrop = false
        keyboardView.translatesAutoresizingMaskIntoConstraints = false
        keyboardView.delegate = self
        view.addSubview(keyboardView)

        let hConstraint = keyboardView.heightAnchor.constraint(equalToConstant: ViskKeyboardView.preferredExtensionHeight)
        hConstraint.priority = UILayoutPriority(999)
        self.heightConstraint = hConstraint

        NSLayoutConstraint.activate([
            keyboardView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            keyboardView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            keyboardView.topAnchor.constraint(equalTo: view.topAnchor),
            keyboardView.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            hConstraint
        ])

        let controller = HybridDictationController(hostView: view)
        controller.delegate = self
        self.dictationController = controller

        registerForTraitChanges([
            UITraitHorizontalSizeClass.self,
            UITraitVerticalSizeClass.self
        ]) { (self: Self, _) in
            self.updateDynamicKeyboardHeight()
        }

        applySettingsToView()
        syncProxyTraits()
        refreshPredictions()
        updateDynamicKeyboardHeight()
    }

    public override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        settings = ViskSettingsStore.shared.load()
        applySettingsToView()
        syncProxyTraits()
        refreshPredictions()
        updateDynamicKeyboardHeight()
        keyboardView.prepareHaptics()
        dictationController?.prewarm()
    }

    public override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        updateDynamicKeyboardHeight()
    }

    public override func viewWillTransition(to size: CGSize, with coordinator: any UIViewControllerTransitionCoordinator) {
        super.viewWillTransition(to: size, with: coordinator)
        coordinator.animate(alongsideTransition: { _ in
            self.updateDynamicKeyboardHeight(overrideWidth: size.width)
        })
    }

    private func updateDynamicKeyboardHeight(overrideWidth: CGFloat? = nil) {
        let width = overrideWidth ?? (view.bounds.width > 50 ? view.bounds.width : (view.window?.bounds.width ?? 466.0))
        let metrics = ViskKeyboardMetrics.resolve(
            width: width,
            horizontalSizeClass: traitCollection.horizontalSizeClass,
            verticalSizeClass: traitCollection.verticalSizeClass,
            isHostedInExtension: true
        )
        if abs((heightConstraint?.constant ?? 0) - metrics.totalHeight) > 0.5 {
            heightConstraint?.constant = metrics.totalHeight
            view.setNeedsLayout()
        }
    }

    public override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        postInsertResetTimer?.invalidate()
        dictationController?.cancel()
    }

    public override func textWillChange(_ textInput: UITextInput?) {
        super.textWillChange(textInput)
    }

    public override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        syncProxyTraits()
        refreshPredictions()
    }

    private func applySettingsToView() {
        keyboardView.setLanguage(settings.language)
        keyboardView.hapticsEnabled = settings.hapticsEnabled
        keyboardView.keyClicksEnabled = settings.keyClicksEnabled
        keyboardView.whisperModeEnabled = settings.whisperMode
    }

    private func syncProxyTraits() {
        keyboardView.returnKeyType = textDocumentProxy.returnKeyType ?? .default
        keyboardView.updateKeyboardAppearance(proxyAppearance: textDocumentProxy.keyboardAppearance ?? .default)
        updateAutoCapitalization()
    }

    private func refreshPredictions() {
        let preds = textPredictor.predictions(
            forContextBefore: textDocumentProxy.documentContextBeforeInput,
            language: keyboardView.language,
            shiftState: keyboardView.shiftState
        )
        keyboardView.suggestions = preds
    }

    private func updateAutoCapitalization() {
        guard settings.autoCapsEnabled, keyboardView.page == .letters, keyboardView.shiftState != .capsLock else {
            return
        }
        let capType = textDocumentProxy.autocapitalizationType ?? .sentences
        let before = textDocumentProxy.documentContextBeforeInput ?? ""

        switch capType {
        case .none:
            keyboardView.setShiftState(.lower)
        case .allCharacters:
            keyboardView.setShiftState(.upper)
        case .words:
            let shouldCap = before.isEmpty || before.last?.isWhitespace == true || before.last == "\n"
            keyboardView.setShiftState(shouldCap ? .upper : .lower)
        case .sentences:
            let trimmed = before.trimmingCharacters(in: .whitespaces)
            let shouldCap = before.isEmpty
                || before.hasSuffix("\n")
                || ((before.hasSuffix(" ") || before.hasSuffix("\t"))
                    && (trimmed.hasSuffix(".") || trimmed.hasSuffix("!") || trimmed.hasSuffix("?")))
            keyboardView.setShiftState(shouldCap ? .upper : .lower)
        @unknown default:
            break
        }
    }

    /// iOS 18+ compliant responder-chain URL open (opens visk://start-session without deprecated selectors)
    private func openURLViaResponderChain(_ url: URL) {
        var responder: UIResponder? = self
        while let current = responder {
            if let application = current as? UIApplication {
                application.open(url, options: [:], completionHandler: nil)
                return
            }
            responder = current.next
        }
    }

    private func resetToIdleTopBar() {
        postInsertResetTimer?.invalidate()
        postInsertResetTimer = nil
        refreshPredictions()
        keyboardView.setTopBarMode(.idle(predictions: keyboardView.suggestions), animated: true)
    }

    private func scheduleIdleReturn(after seconds: TimeInterval = 3.5) {
        postInsertResetTimer?.invalidate()
        postInsertResetTimer = Timer.scheduledTimer(withTimeInterval: seconds, repeats: false) { [weak self] _ in
            Task { @MainActor in
                self?.resetToIdleTopBar()
            }
        }
    }

    private func smartSpacedInsertion(_ text: String) -> String {
        guard let before = textDocumentProxy.documentContextBeforeInput,
              let last = before.last,
              !last.isWhitespace,
              !last.isNewline,
              !"([{\"'-/".contains(last),
              let first = text.first,
              !first.isWhitespace,
              !".,!?;:)]}\"'".contains(first) else {
            return text
        }
        return " " + text
    }
}

// MARK: - ViskKeyboardViewDelegate

extension KeyboardViewController: ViskKeyboardViewDelegate {
    public func keyboardViewDidInsertText(_ text: String) {
        lastSpaceTapTime = 0
        textDocumentProxy.insertText(text)
        updateAutoCapitalization()
        refreshPredictions()
    }

    public func keyboardViewDidDeleteBackward(deleteWord: Bool) {
        lastSpaceTapTime = 0
        guard deleteWord else {
            textDocumentProxy.deleteBackward()
            updateAutoCapitalization()
            refreshPredictions()
            return
        }

        let before = textDocumentProxy.documentContextBeforeInput ?? ""
        guard !before.isEmpty else {
            textDocumentProxy.deleteBackward()
            return
        }
        var count = 0
        var idx = before.endIndex
        while idx > before.startIndex {
            let prev = before.index(before: idx)
            if before[prev].isWhitespace {
                count += 1
                idx = prev
            } else {
                break
            }
        }
        while idx > before.startIndex {
            let prev = before.index(before: idx)
            if !before[prev].isWhitespace {
                count += 1
                idx = prev
            } else {
                break
            }
        }
        for _ in 0..<max(1, count) {
            textDocumentProxy.deleteBackward()
        }
        updateAutoCapitalization()
        refreshPredictions()
    }

    public func keyboardViewDidPressSpace() {
        let now = CFAbsoluteTimeGetCurrent()
        if settings.doubleSpacePeriodEnabled,
           (now - lastSpaceTapTime) < 0.42,
           let before = textDocumentProxy.documentContextBeforeInput,
           before.hasSuffix(" "),
           before.count >= 2 {
            let charBeforeSpace = before[before.index(before.endIndex, offsetBy: -2)]
            if charBeforeSpace.isLetter || charBeforeSpace.isNumber {
                textDocumentProxy.deleteBackward()
                textDocumentProxy.insertText(". ")
                lastSpaceTapTime = 0
                updateAutoCapitalization()
                refreshPredictions()
                return
            }
        }
        textDocumentProxy.insertText(" ")
        lastSpaceTapTime = now
        updateAutoCapitalization()
        refreshPredictions()
    }

    public func keyboardViewDidPressPrimaryAction() {
        lastSpaceTapTime = 0
        textDocumentProxy.insertText("\n")
        updateAutoCapitalization()
        refreshPredictions()
    }

    public func keyboardViewDidPressGlobe() {
        if needsInputModeSwitchKey {
            advanceToNextInputMode()
        } else {
            let next = keyboardView.language.toggled
            keyboardView.setLanguage(next)
            keyboardViewDidSwitchLanguage(next)
        }
    }

    public func keyboardViewDidSwitchLanguage(_ language: KeyboardLanguage) {
        settings = ViskSettingsStore.shared.update { $0.language = language }
        refreshPredictions()
    }

    public func keyboardViewDidMoveCursor(byCharacterOffset offset: Int) {
        textDocumentProxy.adjustTextPosition(byCharacterOffset: offset)
    }

    public func keyboardViewDidRequestStartDictation() {
        postInsertResetTimer?.invalidate()
        settings = ViskSettingsStore.shared.load()
        keyboardView.whisperModeEnabled = settings.whisperMode
        if dictationController?.isActive == true {
            dictationController?.finish()
            return
        }
        dictationController?.start(
            language: keyboardView.language,
            contextBefore: textDocumentProxy.documentContextBeforeInput,
            hasFullAccess: hasFullAccess
        )
    }

    public func keyboardViewDidRequestFinishDictation() {
        dictationController?.finish()
    }

    public func keyboardViewDidRequestCancelDictation() {
        dictationController?.cancel()
    }

    public func keyboardViewDidRequestToggleRaw() {
        guard let currentInserted = lastInsertedText,
              let formatted = lastFormattedText,
              let raw = lastRawText else { return }

        for _ in 0..<currentInserted.count {
            textDocumentProxy.deleteBackward()
        }
        isShowingRawVariant.toggle()
        let replacement = isShowingRawVariant ? raw : formatted
        textDocumentProxy.insertText(replacement)
        lastInsertedText = replacement

        keyboardView.setTopBarMode(
            .postInsert(latencyMs: nil, hasRawVariant: formatted != raw, showingRaw: isShowingRawVariant),
            animated: false
        )
        scheduleIdleReturn(after: 3.5)
    }

    public func keyboardViewDidRequestUndoDictation() {
        guard let inserted = lastInsertedText else { return }
        for _ in 0..<inserted.count {
            textDocumentProxy.deleteBackward()
        }
        lastInsertedText = nil
        lastFormattedText = nil
        lastRawText = nil
        resetToIdleTopBar()
    }

    public func keyboardViewDidTapSuggestion(_ word: String) {
        let partialLen = textPredictor.currentPartialWordLength(in: textDocumentProxy.documentContextBeforeInput)
        if partialLen > 0 {
            for _ in 0..<partialLen {
                textDocumentProxy.deleteBackward()
            }
            textDocumentProxy.insertText(word + " ")
        } else {
            textDocumentProxy.insertText(smartSpacedInsertion(word) + " ")
        }
        updateAutoCapitalization()
        refreshPredictions()
    }
}

// MARK: - HybridDictationDelegate

extension KeyboardViewController: HybridDictationDelegate {
    public func dictationDidUpdateListening(partialText: String, elapsedSeconds: Int, isProcessing: Bool) {
        keyboardView.setTopBarMode(
            .listening(partialText: partialText, elapsedSeconds: elapsedSeconds, isProcessing: isProcessing, demoWave: false),
            animated: false
        )
    }

    public func dictationDidUpdateAudioLevel(_ rms: Float) {
        keyboardView.updateDictationAudioLevel(rms)
    }

    public func dictationDidComplete(result: ViskTranscriptionResult) {
        let formatted = smartSpacedInsertion(result.text.trimmingCharacters(in: .whitespacesAndNewlines))
        let raw = smartSpacedInsertion(result.raw.trimmingCharacters(in: .whitespacesAndNewlines))
        textDocumentProxy.insertText(formatted)

        lastFormattedText = formatted
        lastRawText = raw
        lastInsertedText = formatted
        isShowingRawVariant = false

        let hasRawDiff = (raw != formatted)
        keyboardView.setTopBarMode(
            .postInsert(latencyMs: result.totalMs ?? result.asrMs, hasRawVariant: hasRawDiff, showingRaw: false),
            animated: true
        )
        scheduleIdleReturn(after: 3.5)
        updateAutoCapitalization()
    }

    public func dictationDidFail(message: String) {
        keyboardView.setTopBarMode(.error(message: message), animated: true)
        scheduleIdleReturn(after: 3.5)
    }

    public func dictationDidCancel() {
        resetToIdleTopBar()
    }

    public func dictationRequestOpenCompanionURL(_ url: URL) {
        openURLViaResponderChain(url)
    }
}
