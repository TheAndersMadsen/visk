import UIKit

/// Which click/haptic a key press should play.
public enum KeyFeedbackKind: Sendable {
    case character
    case space
    case delete
    case modifier
}

@MainActor
public protocol KeyboardTouchRouterDelegate: AnyObject {
    func touchRouterKeyLayers() -> [ViskKeycapLayer]
    func touchRouterKeyAreaFrame() -> CGRect
    func touchRouterIsKeyEnabled(_ spec: KeySpec) -> Bool

    func touchRouterDidShowPopout(for layer: ViskKeycapLayer)
    func touchRouterDidShowAccents(_ accents: [String], anchorLayer: ViskKeycapLayer)
    func touchRouterDidUpdateAccentSelection(at point: CGPoint) -> Bool
    func touchRouterSelectedAccent() -> String?
    func touchRouterDidHidePopout()
    func touchRouterDidSetTrackpadMode(_ active: Bool)

    /// Shift acts on touch-down, like the stock keyboard.
    func touchRouterDidPressShift()
    /// `typedWhileHeld` is true when letters were typed while shift was held down.
    func touchRouterDidReleaseShift(typedWhileHeld: Bool)
    /// 123 / ABC / #+= switch the page on touch-down. Returns the page that was showing before.
    func touchRouterDidPressModeSwitch(_ spec: KeySpec) -> KeyboardPage?
    func touchRouterRevertPage(to page: KeyboardPage)
    func touchRouterDidCommitKey(_ spec: KeySpec, accentOverride: String?)
    func touchRouterDidTriggerBackspace(deleteWord: Bool)
    func touchRouterDidMoveCursor(by steps: Int)

    func touchRouterPlayKeyFeedback(_ kind: KeyFeedbackKind)
    func touchRouterPlaySelectionTick()
    func touchRouterPlayLongPressFeedback()
    func touchRouterShouldSuppressDictationHaptics() -> Bool
}

/// A one-shot or repeating main-thread timer that can be cancelled without races.
@MainActor
final class MainThreadTimer {
    private var timer: Timer?

    func schedule(after interval: TimeInterval, repeats: Bool = false, _ block: @escaping @MainActor @Sendable () -> Void) {
        cancel()
        let t = Timer(timeInterval: interval, repeats: repeats) { _ in
            MainActor.assumeIsolated { block() }
        }
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    func cancel() {
        timer?.invalidate()
        timer = nil
    }

    var isActive: Bool { timer != nil }
}

/// Multi-touch key router.
///
/// Behaviour follows the stock iPhone keyboard (timings cross-checked with KeyboardKit 9.9.2, MIT):
/// - Characters, space and return commit on touch-up. A new touch commits a still-held character or space
///   right away (rollover), so fast two-thumb typing never drops or reorders keys.
/// - Shift and 123/ABC/#+= act on touch-down. Holding shift types capitals; sliding from 123 to a key and
///   letting go types that key and goes back to letters.
/// - Backspace deletes on touch-down, repeats after a short hold and switches to whole words after a longer one.
/// - Long-press space (or drag along it) turns the keyboard into a trackpad.
/// - Long-press a letter for accents.
@MainActor
public final class KeyboardTouchRouter {
    public weak var delegate: KeyboardTouchRouterDelegate?

    // Timings
    private let accentDelay: TimeInterval = 0.40
    private let trackpadDelay: TimeInterval = 0.45
    private let trackpadDragActivation: CGFloat = 14.0
    private let trackpadPointsPerCharacter: CGFloat = 8.5
    private let backspaceRepeatDelay: TimeInterval = 0.45
    private let backspaceCharacterInterval: TimeInterval = 0.085
    private let backspaceWordAfter: TimeInterval = 1.9
    private let backspaceWordInterval: TimeInterval = 0.17

    @MainActor
    private final class TrackedTouch {
        let id: ObjectIdentifier
        let startPoint: CGPoint
        let originKind: KeyKind
        var layer: ViskKeycapLayer?
        var committed = false
        var modeSlideOrigin: KeyboardPage?
        var trackpad = false
        var lastTrackpadX: CGFloat = 0
        var trackpadRemainder: CGFloat = 0
        let longPressTimer: MainThreadTimer
        let repeatTimer: MainThreadTimer
        var holdStart: CFTimeInterval = 0
        var deletingWords = false

        init(id: ObjectIdentifier, startPoint: CGPoint, layer: ViskKeycapLayer) {
            self.id = id
            self.startPoint = startPoint
            self.layer = layer
            self.originKind = layer.spec.kind
            self.longPressTimer = MainThreadTimer()
            self.repeatTimer = MainThreadTimer()
        }

        var spec: KeySpec? { layer?.spec }
    }

    private var tracked: [ObjectIdentifier: TrackedTouch] = [:]
    private var order: [ObjectIdentifier] = []
    private var popoutOwner: ObjectIdentifier?
    private var accentOwner: ObjectIdentifier?
    private var trackpadOwner: ObjectIdentifier?
    private var typedWhileShiftHeld = false
    private var typedWhileModeHeld = false

    public init() {}

    /// True while a finger is resting on shift.
    public var isShiftHeld: Bool {
        tracked.values.contains { $0.originKind == .shift && !$0.committed }
    }

    public var isTrackpadActive: Bool { trackpadOwner != nil }

    public func cancelAll() {
        for touch in tracked.values {
            touch.longPressTimer.cancel()
            touch.repeatTimer.cancel()
            touch.layer?.isPressed = false
        }
        let shiftWasHeld = isShiftHeld
        tracked.removeAll()
        order.removeAll()
        if trackpadOwner != nil {
            trackpadOwner = nil
            delegate?.touchRouterDidSetTrackpadMode(false)
        }
        accentOwner = nil
        popoutOwner = nil
        delegate?.touchRouterDidHidePopout()
        if shiftWasHeld {
            delegate?.touchRouterDidReleaseShift(typedWhileHeld: typedWhileShiftHeld)
        }
        typedWhileShiftHeld = false
        typedWhileModeHeld = false
    }

    // MARK: - Touch entry points

    public func touchesBegan(_ touches: Set<UITouch>, in view: UIView) {
        let sorted = touches.sorted { $0.timestamp < $1.timestamp }
        for touch in sorted {
            begin(touch, in: view)
        }
    }

    public func touchesMoved(_ touches: Set<UITouch>, in view: UIView) {
        for touch in touches {
            guard let t = tracked[ObjectIdentifier(touch)] else { continue }
            move(t, to: touch.location(in: view))
        }
    }

    public func touchesEnded(_ touches: Set<UITouch>, in view: UIView) {
        let sorted = touches.sorted { $0.timestamp < $1.timestamp }
        for touch in sorted {
            guard let t = tracked[ObjectIdentifier(touch)] else { continue }
            end(t, at: touch.location(in: view))
        }
    }

    public func touchesCancelled(_ touches: Set<UITouch>, in view: UIView) {
        for touch in touches {
            guard let t = tracked[ObjectIdentifier(touch)] else { continue }
            finish(t)
            if t.originKind == .shift {
                delegate?.touchRouterDidReleaseShift(typedWhileHeld: typedWhileShiftHeld)
                typedWhileShiftHeld = false
            }
        }
    }

    // MARK: - Begin

    private func begin(_ touch: UITouch, in view: UIView) {
        guard let delegate else { return }
        let point = touch.location(in: view)
        guard delegate.touchRouterKeyAreaFrame().contains(point) else { return }
        // The trackpad owns the keyboard until it is released.
        guard trackpadOwner == nil else { return }

        rollOverHeldKeys()

        guard let layer = hitKeyLayer(for: point) else { return }
        guard delegate.touchRouterIsKeyEnabled(layer.spec) else { return }

        let t = TrackedTouch(id: ObjectIdentifier(touch), startPoint: point, layer: layer)
        tracked[t.id] = t
        order.append(t.id)

        switch layer.spec.kind {
        case .character:
            delegate.touchRouterPlayKeyFeedback(.character)
            layer.isPressed = true
            showPopout(for: t)

        case .space:
            delegate.touchRouterPlayKeyFeedback(.space)
            layer.isPressed = true
            t.lastTrackpadX = point.x
            t.longPressTimer.schedule(after: trackpadDelay) { [weak self, weak t] in
                guard let self, let t, self.tracked[t.id] != nil, !t.committed else { return }
                self.enterTrackpad(t, atX: t.lastTrackpadX)
            }

        case .backspace:
            delegate.touchRouterPlayKeyFeedback(.delete)
            layer.isPressed = true
            delegate.touchRouterDidTriggerBackspace(deleteWord: false)
            startBackspaceRepeat(t)

        case .shift:
            delegate.touchRouterPlayKeyFeedback(.modifier)
            typedWhileShiftHeld = false
            delegate.touchRouterDidPressShift()
            // Shift re-renders the keys; re-resolve so the pressed state lands on the new layer.
            t.layer = hitKeyLayer(for: point)
            t.layer?.isPressed = true

        case .modeSwitch:
            delegate.touchRouterPlayKeyFeedback(.modifier)
            typedWhileModeHeld = false
            t.modeSlideOrigin = delegate.touchRouterDidPressModeSwitch(layer.spec)
            // The page changed under the finger: track the key that now sits there (ABC / 123).
            t.layer = hitKeyLayer(for: point)
            t.layer?.isPressed = true

        case .dictationMic:
            if !delegate.touchRouterShouldSuppressDictationHaptics() {
                delegate.touchRouterPlayKeyFeedback(.modifier)
            }
            layer.isPressed = true

        case .emojiSwitch, .primaryAction, .globe:
            delegate.touchRouterPlayKeyFeedback(.modifier)
            layer.isPressed = true
        }
    }

    /// A new finger landed while others are still down. Commit held characters and spaces now so the
    /// text comes out in the order it was typed, and stop a held backspace.
    private func rollOverHeldKeys() {
        for id in order {
            guard let held = tracked[id], !held.committed, !held.trackpad else { continue }
            guard let spec = held.spec else { continue }
            switch spec.kind {
            case .character, .space:
                let accent = (accentOwner == held.id) ? delegate?.touchRouterSelectedAccent() : nil
                held.committed = true
                held.longPressTimer.cancel()
                held.layer?.isPressed = false
                if popoutOwner == held.id || accentOwner == held.id {
                    hidePopout()
                }
                commit(spec, accent: accent, from: held)
                if held.originKind == .shift {
                    delegate?.touchRouterDidReleaseShift(typedWhileHeld: true)
                    typedWhileShiftHeld = false
                } else if let origin = held.modeSlideOrigin {
                    delegate?.touchRouterRevertPage(to: origin)
                }
            case .backspace:
                held.committed = true
                held.repeatTimer.cancel()
                held.layer?.isPressed = false
            default:
                break
            }
        }
    }

    // MARK: - Move

    private func move(_ t: TrackedTouch, to point: CGPoint) {
        guard let delegate, !t.committed else { return }

        if t.trackpad {
            moveTrackpad(t, toX: point.x)
            return
        }

        if accentOwner == t.id {
            if delegate.touchRouterDidUpdateAccentSelection(at: point) {
                delegate.touchRouterPlaySelectionTick()
            }
            return
        }

        guard let current = t.layer else { return }

        switch t.originKind {
        case .space:
            // Dragging along the space bar starts the trackpad right away (no need to wait for the hold).
            if abs(point.x - t.startPoint.x) >= trackpadDragActivation {
                t.longPressTimer.cancel()
                enterTrackpad(t, atX: point.x)
            }
            return
        case .backspace:
            return
        default:
            break
        }

        // Slide to correct: follow the finger to the nearest key.
        guard let candidate = nearestKeycapOnly(to: point), candidate !== current else { return }
        if candidate.spec.kind == .backspace { return }
        current.isPressed = false
        t.longPressTimer.cancel()
        t.layer = candidate
        candidate.isPressed = true
        if case .character = candidate.spec.kind {
            showPopout(for: t)
        } else if popoutOwner == t.id {
            hidePopout()
        }
    }

    // MARK: - End

    private func end(_ t: TrackedTouch, at point: CGPoint) {
        let selectedAccent = (accentOwner == t.id) ? delegate?.touchRouterSelectedAccent() : nil
        let wasTrackpad = t.trackpad
        let spec = t.spec
        finish(t)

        if wasTrackpad || t.committed { return }

        // Touch that started on shift
        if t.originKind == .shift {
            if let spec, case .character = spec.kind {
                commit(spec, accent: selectedAccent, from: t)
                delegate?.touchRouterDidReleaseShift(typedWhileHeld: true)
            } else {
                delegate?.touchRouterDidReleaseShift(typedWhileHeld: typedWhileShiftHeld)
            }
            typedWhileShiftHeld = false
            return
        }

        // Touch that started on 123 / ABC / #+=
        if let origin = t.modeSlideOrigin {
            guard let spec else { return }
            switch spec.kind {
            case .modeSwitch:
                // A plain tap keeps the new page; a hold while the other thumb typed goes back.
                if typedWhileModeHeld {
                    delegate?.touchRouterRevertPage(to: origin)
                }
            case .character, .space, .primaryAction:
                commit(spec, accent: selectedAccent, from: t)
                delegate?.touchRouterRevertPage(to: origin)
            default:
                break
            }
            typedWhileModeHeld = false
            return
        }

        guard let spec else { return }
        switch spec.kind {
        case .backspace, .shift, .modeSwitch:
            break
        default:
            commit(spec, accent: selectedAccent, from: t)
        }
    }

    private func finish(_ t: TrackedTouch) {
        t.longPressTimer.cancel()
        t.repeatTimer.cancel()
        t.layer?.isPressed = false
        tracked[t.id] = nil
        order.removeAll { $0 == t.id }
        if trackpadOwner == t.id {
            trackpadOwner = nil
            delegate?.touchRouterDidSetTrackpadMode(false)
        }
        if popoutOwner == t.id || accentOwner == t.id {
            hidePopout()
        }
    }

    private func commit(_ spec: KeySpec, accent: String?, from t: TrackedTouch) {
        guard let delegate else { return }
        if case .character = spec.kind {
            if t.originKind != .shift, isShiftHeld { typedWhileShiftHeld = true }
            if t.modeSlideOrigin == nil, tracked.values.contains(where: { $0.modeSlideOrigin != nil && !$0.committed && $0.id != t.id }) {
                typedWhileModeHeld = true
            }
        }
        delegate.touchRouterDidCommitKey(spec, accentOverride: accent)
    }

    // MARK: - Popout & accents

    private func showPopout(for t: TrackedTouch) {
        guard let delegate, let layer = t.layer else { return }
        if accentOwner != nil, accentOwner != t.id {
            accentOwner = nil
        }
        popoutOwner = t.id
        delegate.touchRouterDidShowPopout(for: layer)

        t.longPressTimer.cancel()
        guard layer.spec.accents.count > 1 else { return }
        let keyID = layer.spec.id
        t.longPressTimer.schedule(after: accentDelay) { [weak self, weak t] in
            guard let self, let t, self.tracked[t.id] != nil, !t.committed,
                  let current = t.layer, current.spec.id == keyID else { return }
            self.popoutOwner = t.id
            self.accentOwner = t.id
            self.delegate?.touchRouterDidShowAccents(current.spec.accents, anchorLayer: current)
            self.delegate?.touchRouterPlayLongPressFeedback()
        }
    }

    private func hidePopout() {
        popoutOwner = nil
        accentOwner = nil
        delegate?.touchRouterDidHidePopout()
    }

    // MARK: - Trackpad

    private func enterTrackpad(_ t: TrackedTouch, atX x: CGFloat) {
        guard trackpadOwner == nil else { return }
        t.trackpad = true
        t.lastTrackpadX = x
        t.trackpadRemainder = 0
        t.layer?.isPressed = false
        trackpadOwner = t.id
        if popoutOwner != nil { hidePopout() }
        delegate?.touchRouterDidSetTrackpadMode(true)
        delegate?.touchRouterPlayLongPressFeedback()
    }

    private func moveTrackpad(_ t: TrackedTouch, toX x: CGFloat) {
        let dx = x - t.lastTrackpadX
        t.lastTrackpadX = x
        t.trackpadRemainder += dx
        let steps = Int(t.trackpadRemainder / trackpadPointsPerCharacter)
        guard steps != 0 else { return }
        t.trackpadRemainder -= CGFloat(steps) * trackpadPointsPerCharacter
        delegate?.touchRouterDidMoveCursor(by: steps)
    }

    // MARK: - Backspace

    private func startBackspaceRepeat(_ t: TrackedTouch) {
        t.holdStart = CACurrentMediaTime()
        t.deletingWords = false
        t.repeatTimer.schedule(after: backspaceRepeatDelay) { [weak self, weak t] in
            guard let self, let t else { return }
            self.scheduleBackspaceTick(t, interval: self.backspaceCharacterInterval)
            self.backspaceTick(t)
        }
    }

    private func scheduleBackspaceTick(_ t: TrackedTouch, interval: TimeInterval) {
        t.repeatTimer.schedule(after: interval, repeats: true) { [weak self, weak t] in
            guard let self, let t else { return }
            self.backspaceTick(t)
        }
    }

    private func backspaceTick(_ t: TrackedTouch) {
        guard tracked[t.id] != nil, !t.committed, t.spec?.kind == .backspace else {
            t.repeatTimer.cancel()
            return
        }
        let heldFor = CACurrentMediaTime() - t.holdStart
        if !t.deletingWords && heldFor >= backspaceWordAfter {
            t.deletingWords = true
            scheduleBackspaceTick(t, interval: backspaceWordInterval)
        }
        delegate?.touchRouterDidTriggerBackspace(deleteWord: t.deletingWords)
        delegate?.touchRouterPlayKeyFeedback(.delete)
    }

    // MARK: - Hit testing

    private func hitKeyLayer(for point: CGPoint) -> ViskKeycapLayer? {
        guard let layers = delegate?.touchRouterKeyLayers(), !layers.isEmpty else { return nil }
        for layer in layers where !layer.isHidden && layer.frame.contains(point) {
            return layer
        }
        // Gaps between keys go to the nearest keycap. Bare glyphs (globe, mic) only react to direct hits,
        // so a sloppy tap near 123 or return never fires them.
        return nearestKeycapOnly(to: point)
    }

    private func nearestKeycapOnly(to point: CGPoint) -> ViskKeycapLayer? {
        guard let layers = delegate?.touchRouterKeyLayers(), !layers.isEmpty else { return nil }
        var best: ViskKeycapLayer?
        var bestDistSq: CGFloat = .greatestFiniteMagnitude
        for layer in layers where !layer.spec.isBareGlyph && !layer.isHidden {
            let r = layer.frame
            let dx = point.x - max(r.minX, min(point.x, r.maxX))
            let dy = point.y - max(r.minY, min(point.y, r.maxY))
            let d = dx * dx + dy * dy
            if d < bestDistSq {
                bestDistSq = d
                best = layer
            }
        }
        return best
    }
}
