import UIKit
import ViskCore

/// Keyboard extension controller.
///
/// Typing behaviour mirrors the stock keyboard: auto-capitalisation from the field's settings, double-space
/// period, autocorrect on space / punctuation / return with backspace-to-undo, suggestions computed after the
/// key has gone in (never on the keystroke path), and keyboard switching through the system input-mode list.
public final class KeyboardViewController: UIInputViewController, UIInputViewAudioFeedback {
    public var enableInputClicksWhenVisible: Bool { true }

    private lazy var keyboardView = ViskKeyboardView()
    private let assistant = ViskTypingAssistant()
    private var dictationController: HybridDictationController?
    private var heightConstraint: NSLayoutConstraint?

    private var settings = ViskSettings()

    // Typing state
    private var lastSpaceTime: CFTimeInterval = 0
    private var pendingAutocorrection: (word: String, replacement: String)?
    private var lastAutocorrect: (original: String, replacement: String, suffix: String)?
    /// Context right after our own last edit, so the echo in `textDidChange` is not mistaken for a cursor move.
    private var expectedContextBefore: String?
    private var lastDocumentID: UUID?
    private var predictionRefreshQueued = false

    // Post-insert quick-revert (Raw / Undo) state
    private var lastFormattedText: String?
    private var lastRawText: String?
    private var lastInsertedText: String?
    private var isShowingRawVariant: Bool = false
    private var postInsertResetTimer: Timer?

    private static let autocorrectTriggers: Set<Character> = [".", ",", "!", "?", ";", ":"]

    public override func viewDidLoad() {
        super.viewDidLoad()
        settings = ViskSettingsStore.shared.load()

        // iOS draws its own keyboard glass behind this view; keep ours transparent so there is no seam.
        view.backgroundColor = .clear
        inputView?.allowsSelfSizing = true

        keyboardView.showsOwnGlassBackdrop = false
        keyboardView.translatesAutoresizingMaskIntoConstraints = false
        keyboardView.delegate = self
        keyboardView.globeControl.addTarget(
            self,
            action: #selector(UIInputViewController.handleInputModeList(from:with:)),
            for: .allTouchEvents
        )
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
        updateDynamicKeyboardHeight()
        loadUserLexicon()
    }

    public override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        settings = ViskSettingsStore.shared.load()
        applySettingsToView()
        syncProxyTraits()
        resetForNewField()
        updateAutoCapitalization()
        refreshPredictionsNow()
        updateDynamicKeyboardHeight()
        keyboardView.prepareHaptics()
        dictationController?.prewarm()
    }

    public override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        removeSystemTouchDelays()
    }

    public override func viewWillLayoutSubviews() {
        super.viewWillLayoutSubviews()
        updateSystemControls()
    }

    public override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        updateDynamicKeyboardHeight()
        updateSystemControls()
    }

    public override func viewWillTransition(to size: CGSize, with coordinator: any UIViewControllerTransitionCoordinator) {
        super.viewWillTransition(to: size, with: coordinator)
        coordinator.animate(alongsideTransition: { _ in
            self.updateDynamicKeyboardHeight(overrideWidth: size.width)
        })
    }

    public override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        postInsertResetTimer?.invalidate()
        dictationController?.cancel()
        keyboardView.resetTouches()
    }

    public override func textWillChange(_ textInput: UITextInput?) {
        super.textWillChange(textInput)
    }

    public override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        let documentID = textDocumentProxy.documentIdentifier
        if documentID != lastDocumentID {
            lastDocumentID = documentID
            resetForNewField()
        }
        syncProxyTraits()
        let before = textDocumentProxy.documentContextBeforeInput
        if before != expectedContextBefore {
            // The host moved the cursor or changed the text itself.
            expectedContextBefore = before
            lastAutocorrect = nil
            lastSpaceTime = 0
            updateAutoCapitalization()
        }
        schedulePredictionRefresh()
    }

    // MARK: - Setup helpers

    /// Edge keys (q, a, p, shift, backspace) otherwise wait for the system edge-swipe recognisers.
    private func removeSystemTouchDelays() {
        var current: UIView? = view
        while let v = current {
            v.gestureRecognizers?.forEach { $0.delaysTouchesBegan = false }
            current = v.superview
        }
        view.window?.gestureRecognizers?.forEach { $0.delaysTouchesBegan = false }
    }

    private func loadUserLexicon() {
        Task { @MainActor [weak self] in
            guard let self else { return }
            let lexicon = await self.requestSupplementaryLexicon()
            let entries = lexicon.entries.map { (userInput: $0.userInput, documentText: $0.documentText) }
            self.assistant.setLexicon(entries: entries)
        }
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

    private func applySettingsToView() {
        keyboardView.setLanguage(settings.language)
        keyboardView.hapticsEnabled = settings.hapticsEnabled
        keyboardView.keyClicksEnabled = settings.keyClicksEnabled
        keyboardView.whisperModeEnabled = settings.whisperMode
    }

    private func syncProxyTraits() {
        let proxy = textDocumentProxy
        keyboardView.returnKeyType = proxy.returnKeyType ?? .default
        keyboardView.keyboardType = proxy.keyboardType ?? .default
        keyboardView.updateKeyboardAppearance(proxyAppearance: proxy.keyboardAppearance ?? .default)
        updateSystemControls()
        updateReturnKeyEnabled()
    }

    /// When iOS supplies the globe and mic itself (`needsInputModeSwitchKey == false`) we draw neither, and
    /// the Visk mic moves to the suggestion bar. On some layouts (foldables, after switching keyboards) iOS
    /// gives the keyboard nearly the full width and draws its globe and mic over our bottom corners; the
    /// row then keeps clear of them. Their outer edge sits about 64 pt in from the screen edge.
    private func updateSystemControls() {
        let systemDock = !needsInputModeSwitchKey
        keyboardView.showsGlobeKey = !systemDock
        keyboardView.showsMicKey = !systemDock
        keyboardView.showsTopBarMic = systemDock

        var overlap: CGFloat = 0
        if systemDock, view.bounds.width > 100, let screenWidth = view.window?.windowScene?.screen.bounds.width {
            let sideInset = (screenWidth - view.bounds.width) * 0.5
            // Full-width keyboards (regular iPhones) have the system controls in a dock below, not beside.
            if sideInset > 0.5 {
                overlap = max(0, 64.0 - sideInset)
                if overlap < 12 { overlap = 0 }
            }
        }
        keyboardView.systemControlInset = overlap
    }

    private func updateReturnKeyEnabled() {
        let automatic = textDocumentProxy.enablesReturnKeyAutomatically ?? false
        keyboardView.isReturnKeyEnabled = !automatic || textDocumentProxy.hasText
    }

    private func resetForNewField() {
        lastAutocorrect = nil
        pendingAutocorrection = nil
        lastSpaceTime = 0
        expectedContextBefore = textDocumentProxy.documentContextBeforeInput
        keyboardView.resetTouches()
        keyboardView.setPage(Self.prefersNumbers(textDocumentProxy.keyboardType ?? .default) ? .numbers : .letters)
        updateAutoCapitalization()
    }

    private static func prefersNumbers(_ type: UIKeyboardType) -> Bool {
        switch type {
        case .numberPad, .decimalPad, .asciiCapableNumberPad, .numbersAndPunctuation, .phonePad, .namePhonePad:
            return true
        default:
            return false
        }
    }

    // MARK: - Field capabilities

    private var autocorrectAllowed: Bool {
        guard settings.autocorrectEnabled else { return false }
        let proxy = textDocumentProxy
        if proxy.autocorrectionType == .no { return false }
        switch proxy.keyboardType ?? .default {
        case .emailAddress, .URL, .numberPad, .decimalPad, .asciiCapableNumberPad, .phonePad, .namePhonePad, .numbersAndPunctuation:
            return false
        default:
            break
        }
        if let type = proxy.textContentType,
           [UITextContentType.username, .password, .newPassword, .emailAddress, .URL, .oneTimeCode].contains(type) {
            return false
        }
        return true
    }

    private var predictionsAllowed: Bool {
        guard settings.predictionsEnabled else { return false }
        let proxy = textDocumentProxy
        if proxy.autocorrectionType == .no && proxy.spellCheckingType == .no { return false }
        switch proxy.keyboardType ?? .default {
        case .emailAddress, .URL, .webSearch, .numberPad, .decimalPad, .asciiCapableNumberPad, .phonePad, .namePhonePad:
            return false
        default:
            break
        }
        if let type = proxy.textContentType,
           [UITextContentType.username, .password, .newPassword, .oneTimeCode].contains(type) {
            return false
        }
        return true
    }

    // MARK: - Text helpers

    private func afterEdit() {
        expectedContextBefore = textDocumentProxy.documentContextBeforeInput
        updateAutoCapitalization()
        updateReturnKeyEnabled()
        schedulePredictionRefresh()
    }

    private func updateAutoCapitalization() {
        guard keyboardView.shiftState != .capsLock, !keyboardView.isShiftHeld else { return }
        guard settings.autoCapsEnabled else {
            keyboardView.setShiftState(.lower)
            return
        }
        let proxy = textDocumentProxy
        let before = proxy.documentContextBeforeInput ?? ""
        let shouldCapitalize: Bool
        switch proxy.autocapitalizationType ?? .sentences {
        case .none:
            shouldCapitalize = false
        case .allCharacters:
            shouldCapitalize = true
        case .words:
            shouldCapitalize = before.isEmpty || before.last?.isWhitespace == true || before.last?.isNewline == true
        case .sentences:
            shouldCapitalize = ViskTypingAssistant.isAtSentenceStart(before)
        @unknown default:
            shouldCapitalize = false
        }
        keyboardView.setShiftState(shouldCapitalize ? .upper : .lower)
    }

    /// Suggestions run after the keystroke has been handed to the host, never in the middle of it.
    private func schedulePredictionRefresh() {
        guard !predictionRefreshQueued else { return }
        predictionRefreshQueued = true
        DispatchQueue.main.async { [weak self] in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.predictionRefreshQueued = false
                self.refreshPredictionsNow()
            }
        }
    }

    private func refreshPredictionsNow() {
        let proxy = textDocumentProxy
        let state = assistant.state(
            contextBefore: proxy.documentContextBeforeInput,
            contextAfter: proxy.documentContextAfterInput,
            layout: keyboardView.language,
            shiftState: keyboardView.shiftState,
            allowsAutocorrect: autocorrectAllowed,
            allowsPredictions: predictionsAllowed
        )
        if let correction = state.autocorrection {
            pendingAutocorrection = (state.word, correction)
        } else {
            pendingAutocorrection = nil
        }
        keyboardView.suggestions = state.suggestions
    }

    /// Replaces the word before the cursor with its autocorrection and inserts `trailing`.
    /// Returns false (and inserts nothing) when there is nothing to correct.
    @discardableResult
    private func applyAutocorrect(thenInsert trailing: String) -> Bool {
        guard autocorrectAllowed else { return false }
        let proxy = textDocumentProxy
        let before = proxy.documentContextBeforeInput ?? ""
        let word = ViskTypingAssistant.trailingWord(in: before)
        guard !word.isEmpty else { return false }
        if let next = proxy.documentContextAfterInput?.first, next.isLetter || next.isNumber { return false }

        let replacement: String?
        if let pending = pendingAutocorrection, pending.word == word {
            replacement = pending.replacement
        } else {
            replacement = assistant.autocorrection(for: word, contextBefore: before, layout: keyboardView.language)
        }
        guard let replacement, replacement != word else { return false }

        for _ in 0..<word.count {
            proxy.deleteBackward()
        }
        proxy.insertText(replacement + trailing)
        lastAutocorrect = (word, replacement, trailing)
        pendingAutocorrection = nil
        return true
    }

    private func deleteWordBackward() {
        let proxy = textDocumentProxy
        let before = proxy.documentContextBeforeInput ?? ""
        guard !before.isEmpty else {
            proxy.deleteBackward()
            return
        }
        var count = 0
        var idx = before.endIndex
        while idx > before.startIndex {
            let prev = before.index(before: idx)
            guard before[prev].isWhitespace else { break }
            count += 1
            idx = prev
        }
        while idx > before.startIndex {
            let prev = before.index(before: idx)
            guard !before[prev].isWhitespace else { break }
            count += 1
            idx = prev
        }
        for _ in 0..<max(1, count) {
            proxy.deleteBackward()
        }
    }

    /// Opens visk://start-session through the responder chain (no deprecated selectors).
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
        refreshPredictionsNow()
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
        lastSpaceTime = 0
        if text.count == 1, let ch = text.first, Self.autocorrectTriggers.contains(ch),
           applyAutocorrect(thenInsert: text) {
            afterEdit()
            return
        }
        lastAutocorrect = nil
        textDocumentProxy.insertText(text)
        afterEdit()
    }

    public func keyboardViewDidDeleteBackward(deleteWord: Bool) {
        lastSpaceTime = 0
        let proxy = textDocumentProxy

        // First backspace after an autocorrection puts back what was typed (and remembers it).
        if !deleteWord, let correction = lastAutocorrect {
            let before = proxy.documentContextBeforeInput ?? ""
            if before.hasSuffix(correction.replacement + correction.suffix) {
                for _ in 0..<(correction.replacement.count + correction.suffix.count) {
                    proxy.deleteBackward()
                }
                proxy.insertText(correction.original)
                assistant.learn(correction.original)
                lastAutocorrect = nil
                afterEdit()
                return
            }
        }
        lastAutocorrect = nil

        if deleteWord {
            deleteWordBackward()
        } else {
            proxy.deleteBackward()
        }
        afterEdit()
    }

    public func keyboardViewDidPressSpace() {
        let now = CACurrentMediaTime()
        let proxy = textDocumentProxy
        let before = proxy.documentContextBeforeInput ?? ""

        // Double space after a word ends the sentence (". "), like stock.
        if settings.doubleSpacePeriodEnabled,
           now - lastSpaceTime < 3.0,
           before.hasSuffix(" "),
           !before.hasSuffix("  "),
           let wordEnd = before.dropLast().last,
           wordEnd.isLetter || wordEnd.isNumber || "\"”’)".contains(wordEnd) {
            proxy.deleteBackward()
            proxy.insertText(". ")
            lastSpaceTime = 0
            lastAutocorrect = nil
            afterEdit()
            return
        }

        if !applyAutocorrect(thenInsert: " ") {
            lastAutocorrect = nil
            proxy.insertText(" ")
        }
        lastSpaceTime = now
        afterEdit()
    }

    public func keyboardViewDidPressPrimaryAction() {
        lastSpaceTime = 0
        if !applyAutocorrect(thenInsert: "\n") {
            textDocumentProxy.insertText("\n")
        }
        lastAutocorrect = nil
        afterEdit()
    }

    public func keyboardViewDidPressGlobe() {
        // `handleInputModeList(from:with:)` on the globe control does the switching (tap = next keyboard,
        // hold = list), so there is nothing to do here.
    }

    public func keyboardViewDidMoveCursor(byCharacterOffset offset: Int) {
        guard offset != 0 else { return }
        let proxy = textDocumentProxy
        // `adjustTextPosition` counts UTF-16 units; step over whole characters so emoji never get split.
        var units = 0
        if offset > 0 {
            let after = Array(proxy.documentContextAfterInput ?? "")
            guard !after.isEmpty else { return }
            for ch in after.prefix(offset) { units += ch.utf16.count }
        } else {
            let before = Array(proxy.documentContextBeforeInput ?? "")
            guard !before.isEmpty else { return }
            for ch in before.suffix(-offset) { units -= ch.utf16.count }
        }
        guard units != 0 else { return }
        proxy.adjustTextPosition(byCharacterOffset: units)
        lastAutocorrect = nil
        lastSpaceTime = 0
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
        expectedContextBefore = textDocumentProxy.documentContextBeforeInput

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
        expectedContextBefore = textDocumentProxy.documentContextBeforeInput
        updateAutoCapitalization()
        resetToIdleTopBar()
    }

    public func keyboardViewDidTapSuggestion(_ suggestion: ViskSuggestion) {
        let proxy = textDocumentProxy
        let word = ViskTypingAssistant.trailingWord(in: proxy.documentContextBeforeInput ?? "")
        lastAutocorrect = nil
        if !word.isEmpty {
            for _ in 0..<word.count {
                proxy.deleteBackward()
            }
            proxy.insertText(suggestion.text + " ")
        } else {
            proxy.insertText(smartSpacedInsertion(suggestion.text) + " ")
        }
        if suggestion.kind == .verbatim {
            assistant.learn(suggestion.text)
        }
        lastSpaceTime = CACurrentMediaTime()
        afterEdit()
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
        expectedContextBefore = textDocumentProxy.documentContextBeforeInput
        lastAutocorrect = nil
        updateAutoCapitalization()
        updateReturnKeyEnabled()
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
