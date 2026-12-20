import UIKit

@MainActor
public protocol KeyboardTouchRouterDelegate: AnyObject {
    func touchRouterKeyLayers() -> [ViskKeycapLayer]
    func touchRouterKeyAreaFrame() -> CGRect
    func touchRouterDidActivateKey(_ layer: ViskKeycapLayer?)
    func touchRouterDidShowPopout(for layer: ViskKeycapLayer)
    func touchRouterDidShowAccents(_ accents: [String], anchorLayer: ViskKeycapLayer)
    func touchRouterDidUpdateAccentSelection(at point: CGPoint) -> Bool
    func touchRouterSelectedAccent() -> String?
    func touchRouterDidHidePopout()
    func touchRouterDidSetTrackpadMode(_ active: Bool)
    func touchRouterDidMoveCursor(byCharacterOffset offset: Int)
    func touchRouterDidCommitKey(_ spec: KeySpec, accentOverride: String?)
    func touchRouterDidTriggerBackspace(deleteWord: Bool)
    func touchRouterDidRequestToggleLanguage()
    func touchRouterPlayKeyClickAndHaptic(isModifier: Bool)
    func touchRouterPlaySelectionTick()
    func touchRouterPlayLightImpact()
    func touchRouterShouldSuppressDictationHaptics() -> Bool
}

public extension KeyboardTouchRouterDelegate {
    func touchRouterShouldSuppressDictationHaptics() -> Bool { false }
}

@MainActor
public final class KeyboardTouchRouter {
    public weak var delegate: KeyboardTouchRouterDelegate?

    private weak var activeTouch: UITouch?
    private weak var activeKeyLayer: ViskKeycapLayer?

    private var accentTimer: Timer?
    private var trackpadTimer: Timer?
    private var globeLongPressTimer: Timer?
    private var backspaceDelayTimer: Timer?
    private var backspaceRepeatTimer: Timer?
    private var backspaceHoldStart: CFAbsoluteTime = 0

    private var isInTrackpadMode = false
    private var spaceDownPoint: CGPoint = .zero
    private var spaceDownInBadgeCorner = false
    private var spaceSwipeTriggeredLanguage = false
    private var globeLongPressTriggered = false
    private var lastTrackpadX: CGFloat = 0
    private var trackpadAccumulatedDX: CGFloat = 0
    private let trackpadStepPoints: CGFloat = 11.0

    public init() {}

    public func cancelAll() {
        invalidateTimers()
        if isInTrackpadMode {
            isInTrackpadMode = false
            delegate?.touchRouterDidSetTrackpadMode(false)
        }
        activeKeyLayer?.isPressed = false
        activeKeyLayer = nil
        activeTouch = nil
        spaceSwipeTriggeredLanguage = false
        globeLongPressTriggered = false
        delegate?.touchRouterDidActivateKey(nil)
        delegate?.touchRouterDidHidePopout()
    }

    public func touchesBegan(_ touches: Set<UITouch>, in view: UIView) {
        guard let touch = touches.first else { return }
        let point = touch.location(in: view)
        guard let delegate, delegate.touchRouterKeyAreaFrame().contains(point) else { return }

        // Multi-touch roll-over: commit previous character key immediately for fast two-thumb typing
        if let prevTouch = activeTouch, prevTouch !== touch, let prevLayer = activeKeyLayer {
            let prevSpec = prevLayer.spec
            let accent = delegate.touchRouterSelectedAccent()
            clearInteractionState(hidePopout: true)
            if case .character = prevSpec.kind {
                delegate.touchRouterDidCommitKey(prevSpec, accentOverride: accent)
            }
        }

        guard let nearest = hitKeyLayer(for: point) else { return }
        activeTouch = touch
        activeKeyLayer = nearest
        nearest.isPressed = true
        delegate.touchRouterDidActivateKey(nearest)

        switch nearest.spec.kind {
        case .character:
            delegate.touchRouterPlayKeyClickAndHaptic(isModifier: false)
            delegate.touchRouterDidShowPopout(for: nearest)
            scheduleAccentTimerIfNeeded(for: nearest)

        case .backspace:
            delegate.touchRouterPlayKeyClickAndHaptic(isModifier: true)
            delegate.touchRouterDidTriggerBackspace(deleteWord: false)
            startBackspaceRepeat()

        case .space:
            delegate.touchRouterPlayKeyClickAndHaptic(isModifier: false)
            spaceDownPoint = point
            lastTrackpadX = point.x
            trackpadAccumulatedDX = 0
            spaceSwipeTriggeredLanguage = false
            spaceDownInBadgeCorner = nearest.spaceBadgeHitRectInSuperlayer().contains(point)
            scheduleTrackpadTimer()

        case .globe:
            delegate.touchRouterPlayKeyClickAndHaptic(isModifier: true)
            globeLongPressTriggered = false
            scheduleGlobeLongPressTimer()

        case .dictationMic:
            if !delegate.touchRouterShouldSuppressDictationHaptics() {
                delegate.touchRouterPlayKeyClickAndHaptic(isModifier: true)
            }

        case .shift, .modeSwitch, .emojiSwitch, .primaryAction:
            delegate.touchRouterPlayKeyClickAndHaptic(isModifier: true)
        }
    }

    public func touchesMoved(_ touches: Set<UITouch>, in view: UIView) {
        guard let touch = activeTouch, touches.contains(touch), let delegate else { return }
        let point = touch.location(in: view)

        // 1. Spacebar Trackpad Cursor Movement
        if isInTrackpadMode {
            let dx = point.x - lastTrackpadX
            lastTrackpadX = point.x
            trackpadAccumulatedDX += dx
            while abs(trackpadAccumulatedDX) >= trackpadStepPoints {
                let step = trackpadAccumulatedDX > 0 ? 1 : -1
                trackpadAccumulatedDX -= CGFloat(step) * trackpadStepPoints
                delegate.touchRouterDidMoveCursor(byCharacterOffset: step)
                delegate.touchRouterPlaySelectionTick()
            }
            return
        }

        // 2. Long-Press Accent Picker horizontal drag
        if delegate.touchRouterSelectedAccent() != nil {
            if delegate.touchRouterDidUpdateAccentSelection(at: point) {
                delegate.touchRouterPlaySelectionTick()
            }
            return
        }

        // 3. Quick horizontal swipe across Spacebar switches DA <-> EN cleanly!
        if activeKeyLayer?.spec.kind == .space {
            let totalDX = abs(point.x - spaceDownPoint.x)
            let totalDY = abs(point.y - spaceDownPoint.y)
            if !spaceSwipeTriggeredLanguage && totalDX >= 30.0 && totalDY < 24.0 {
                trackpadTimer?.invalidate()
                trackpadTimer = nil
                spaceSwipeTriggeredLanguage = true
                delegate.touchRouterPlayLightImpact()
                delegate.touchRouterDidRequestToggleLanguage()
            }
            return
        }

        // 4. Backspace & bare flank glyphs stay locked while holding
        if let kind = activeKeyLayer?.spec.kind,
           kind == .backspace || kind == .globe || kind == .dictationMic {
            return
        }

        // 5. Slide-to-correct on character/modifier keys (excluding bare flanks)
        guard let candidate = nearestKeycapOnly(to: point) else { return }
        if candidate !== activeKeyLayer {
            accentTimer?.invalidate()
            accentTimer = nil
            activeKeyLayer?.isPressed = false
            activeKeyLayer = candidate
            candidate.isPressed = true
            delegate.touchRouterDidActivateKey(candidate)
            if case .character = candidate.spec.kind {
                delegate.touchRouterDidShowPopout(for: candidate)
                scheduleAccentTimerIfNeeded(for: candidate)
            } else {
                delegate.touchRouterDidHidePopout()
            }
        }
    }

    public func touchesEnded(_ touches: Set<UITouch>, in view: UIView) {
        guard let touch = activeTouch, touches.contains(touch), let delegate else { return }
        let selectedAccent = delegate.touchRouterSelectedAccent()
        let committedSpec = activeKeyLayer?.spec
        let wasTrackpad = isInTrackpadMode
        let didSpaceSwipe = spaceSwipeTriggeredLanguage
        let wasBadgeTap = spaceDownInBadgeCorner
        let didGlobeLongPress = globeLongPressTriggered
        let endPoint = touch.location(in: view)

        clearInteractionState(hidePopout: true)

        if wasTrackpad || didSpaceSwipe || didGlobeLongPress {
            return
        }

        guard let spec = committedSpec else { return }
        switch spec.kind {
        case .backspace:
            break
        case .space:
            // Direct tap on the subtle bottom-right DA/EN badge toggles language effortlessly!
            if wasBadgeTap && abs(endPoint.x - spaceDownPoint.x) < 12 && abs(endPoint.y - spaceDownPoint.y) < 12 {
                delegate.touchRouterPlayLightImpact()
                delegate.touchRouterDidRequestToggleLanguage()
            } else {
                delegate.touchRouterDidCommitKey(spec, accentOverride: nil)
            }
        default:
            delegate.touchRouterDidCommitKey(spec, accentOverride: selectedAccent)
        }
    }

    public func touchesCancelled(_ touches: Set<UITouch>, in view: UIView) {
        guard let touch = activeTouch, touches.contains(touch) else { return }
        cancelAll()
    }

    // MARK: - Direct + Voronoi Nearest-Key Hit Testing

    private func hitKeyLayer(for point: CGPoint) -> ViskKeycapLayer? {
        guard let layers = delegate?.touchRouterKeyLayers(), !layers.isEmpty else { return nil }

        // Direct hit first (covers bare flank Globe & Mic cleanly!)
        for layer in layers {
            if layer.frame.contains(point) {
                return layer
            }
        }

        // Voronoi nearest-keycap (excluding bare flanks so slight slips near 123/Return never accidentally trigger Globe/Mic)
        return nearestKeycapOnly(to: point)
    }

    private func nearestKeycapOnly(to point: CGPoint) -> ViskKeycapLayer? {
        guard let layers = delegate?.touchRouterKeyLayers(), !layers.isEmpty else { return nil }

        var bestLayer: ViskKeycapLayer?
        var bestDistSq: CGFloat = .greatestFiniteMagnitude

        for layer in layers where !layer.spec.isBareGlyph {
            let r = layer.frame
            let clampedX = max(r.minX, min(point.x, r.maxX))
            let clampedY = max(r.minY, min(point.y, r.maxY))
            let dx = point.x - clampedX
            let dy = point.y - clampedY
            let distSq = dx * dx + dy * dy
            if distSq < bestDistSq {
                bestDistSq = distSq
                bestLayer = layer
            }
        }
        return bestLayer
    }

    // MARK: - Timers

    private func scheduleAccentTimerIfNeeded(for keyLayer: ViskKeycapLayer) {
        accentTimer?.invalidate()
        guard keyLayer.spec.accents.count > 1 else { return }
        let targetKeyID = keyLayer.spec.id
        accentTimer = Timer.scheduledTimer(withTimeInterval: 0.32, repeats: false) { [weak self] _ in
            Task { @MainActor in
                guard let self, let activeLayer = self.activeKeyLayer, activeLayer.spec.id == targetKeyID else { return }
                self.delegate?.touchRouterDidShowAccents(activeLayer.spec.accents, anchorLayer: activeLayer)
                self.delegate?.touchRouterPlayLightImpact()
            }
        }
    }

    private func scheduleTrackpadTimer() {
        trackpadTimer?.invalidate()
        trackpadTimer = Timer.scheduledTimer(withTimeInterval: 0.35, repeats: false) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.activeKeyLayer?.spec.kind == .space, !self.spaceSwipeTriggeredLanguage else { return }
                self.isInTrackpadMode = true
                self.trackpadAccumulatedDX = 0
                self.delegate?.touchRouterDidSetTrackpadMode(true)
                self.delegate?.touchRouterPlayLightImpact()
            }
        }
    }

    private func scheduleGlobeLongPressTimer() {
        globeLongPressTimer?.invalidate()
        globeLongPressTimer = Timer.scheduledTimer(withTimeInterval: 0.35, repeats: false) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.activeKeyLayer?.spec.kind == .globe else { return }
                self.globeLongPressTriggered = true
                self.delegate?.touchRouterPlayLightImpact()
                self.delegate?.touchRouterDidRequestToggleLanguage()
            }
        }
    }

    private func startBackspaceRepeat() {
        backspaceDelayTimer?.invalidate()
        backspaceRepeatTimer?.invalidate()
        backspaceHoldStart = CFAbsoluteTimeGetCurrent()

        backspaceDelayTimer = Timer.scheduledTimer(withTimeInterval: 0.38, repeats: false) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.activeKeyLayer?.spec.kind == .backspace else { return }
                self.backspaceRepeatTimer = Timer.scheduledTimer(withTimeInterval: 0.09, repeats: true) { [weak self] _ in
                    Task { @MainActor in
                        guard let self, self.activeKeyLayer?.spec.kind == .backspace else { return }
                        let heldFor = CFAbsoluteTimeGetCurrent() - self.backspaceHoldStart
                        let deleteWord = heldFor >= 0.98
                        self.delegate?.touchRouterDidTriggerBackspace(deleteWord: deleteWord)
                        self.delegate?.touchRouterPlayKeyClickAndHaptic(isModifier: true)
                    }
                }
            }
        }
    }

    private func clearInteractionState(hidePopout: Bool) {
        invalidateTimers()
        if isInTrackpadMode {
            isInTrackpadMode = false
            delegate?.touchRouterDidSetTrackpadMode(false)
        }
        activeKeyLayer?.isPressed = false
        activeKeyLayer = nil
        activeTouch = nil
        spaceSwipeTriggeredLanguage = false
        spaceDownInBadgeCorner = false
        globeLongPressTriggered = false
        delegate?.touchRouterDidActivateKey(nil)
        if hidePopout {
            delegate?.touchRouterDidHidePopout()
        }
    }

    private func invalidateTimers() {
        accentTimer?.invalidate()
        accentTimer = nil
        trackpadTimer?.invalidate()
        trackpadTimer = nil
        globeLongPressTimer?.invalidate()
        globeLongPressTimer = nil
        backspaceDelayTimer?.invalidate()
        backspaceDelayTimer = nil
        backspaceRepeatTimer?.invalidate()
        backspaceRepeatTimer = nil
    }
}
