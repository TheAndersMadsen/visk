import UIKit
import QuartzCore

@MainActor
public protocol ViskKeyboardViewDelegate: AnyObject {
    func keyboardViewDidInsertText(_ text: String)
    func keyboardViewDidDeleteBackward(deleteWord: Bool)
    func keyboardViewDidPressSpace()
    func keyboardViewDidPressPrimaryAction()
    /// Globe tapped. Inside the extension the system input-mode switcher (`handleInputModeList`) does the
    /// actual switching; this callback is for hosts without one, like the in-app studio.
    func keyboardViewDidPressGlobe()
    /// Move the cursor by whole characters (positive = forward).
    func keyboardViewDidMoveCursor(byCharacterOffset offset: Int)
    func keyboardViewDidRequestStartDictation()
    func keyboardViewDidRequestFinishDictation()
    func keyboardViewDidRequestCancelDictation()
    func keyboardViewDidRequestToggleRaw()
    func keyboardViewDidRequestUndoDictation()
    func keyboardViewDidTapSuggestion(_ suggestion: ViskSuggestion)
    /// Shift was changed by hand (tap, double tap or release after holding).
    func keyboardViewDidChangeShiftManually()
}

public extension ViskKeyboardViewDelegate {
    func keyboardViewDidChangeShiftManually() {}
}

/// 100% Pure UIKit + CALayer Stock iOS 27.1 Liquid Glass Keyboard View (ZERO SwiftUI inside!)
/// Adaptive across ALL iPhone Duo poses (`IPHONE_DUO_ALL_MODES_SPEC.md`) + standard iPhones:
/// - Folded Portrait (`466x678`) & Split View (`475x669`): 10 pt radius, bare flanking Globe & Mic
/// - Folded Landscape (`678x466`): 230 pt short height, 33.3 pt keys, flush Row 4 + large bare flanking Globe & Mic
/// - Unfolded Portrait (`669x951`): 342 pt height, 12.5 pt radius, bottom chin holding bare Globe & Mic
/// - Unfolded Landscape (`951x669` / `800 pt` ext, `IMG_0119`): 12.5 pt radius, 6-keycap flush Row 4 `[123][🌐][😀][Space][🎙][↩]`!
/// - `showsOwnGlassBackdrop = false` in `UIInputViewController` eliminates double-glass seam so iOS 27's native
///   Liquid Glass sheet refracts the wallpaper seamlessly edge-to-edge!
public final class ViskKeyboardView: UIView, UIInputViewAudioFeedback {
    public var enableInputClicksWhenVisible: Bool { true }

    /// Default fallback extension height (dynamically overridden via `ViskKeyboardMetrics.resolve(...)`)
    public static let preferredExtensionHeight: CGFloat = 256.0
    /// Folded Portrait full dock height (dynamically overridden via `ViskKeyboardMetrics.resolve(...)`)
    public static let fullStockDockHeight: CGFloat = 289.0

    public weak var delegate: ViskKeyboardViewDelegate?

    /// Set to `false` inside `UIInputViewController` so Apple's native Liquid Glass keyboard sheet shines
    /// directly behind translucent keycaps with ZERO inner dark rectangle seam! Keep `true` for standalone Studio preview.
    public var showsOwnGlassBackdrop: Bool = true {
        didSet {
            guard oldValue != showsOwnGlassBackdrop else { return }
            dockGlassView.isHidden = !showsOwnGlassBackdrop
            recomputeMetricsAndRebuildIfNeeded(forceRebuild: true)
        }
    }

    public private(set) var language: KeyboardLanguage = .danish
    public private(set) var page: KeyboardPage = .letters
    public private(set) var shiftState: ShiftState = .lower
    public private(set) var currentMetrics: ViskKeyboardMetrics = ViskKeyboardMetrics.resolve(
        width: 466.0,
        horizontalSizeClass: .compact,
        verticalSizeClass: .regular,
        isHostedInExtension: false
    )

    public var returnKeyType: UIReturnKeyType = .default {
        didSet {
            if oldValue != returnKeyType { rebuildKeys() }
        }
    }
    /// Field type from the text proxy. Adds `@` `.` `/` `.com` `#` next to space like the stock layouts.
    public var keyboardType: UIKeyboardType = .default {
        didSet {
            if oldValue != keyboardType { rebuildKeys() }
        }
    }
    /// False when the system already shows its own keyboard switcher (`needsInputModeSwitchKey == false`).
    public var showsGlobeKey: Bool = true {
        didSet {
            if oldValue != showsGlobeKey { rebuildKeys() }
        }
    }
    /// False when the system draws its own mic in that corner. The Visk mic then sits at the end of the
    /// suggestion bar instead (`showsTopBarMic`).
    public var showsMicKey: Bool = true {
        didSet {
            if oldValue != showsMicKey { rebuildKeys() }
        }
    }
    /// Visk mic button at the right end of the suggestion bar.
    public var showsTopBarMic: Bool = false {
        didSet {
            if oldValue != showsTopBarMic { topBarView.showsMicButton = showsTopBarMic }
        }
    }
    /// Width at each end of the bottom row that the system's own globe and mic sit on top of. On some
    /// devices iOS draws them over the keyboard's bottom corners, so keys there could never be tapped.
    public var systemControlInset: CGFloat = 0 {
        didSet {
            if abs(oldValue - systemControlInset) > 0.5 { setNeedsLayout() }
        }
    }
    /// `enablesReturnKeyAutomatically` with an empty field greys out return, like stock.
    public var isReturnKeyEnabled: Bool = true {
        didSet {
            guard oldValue != isReturnKeyEnabled else { return }
            for layer in keyLayers where layer.spec.kind == .primaryAction {
                layer.isDisabledLook = !isReturnKeyEnabled
            }
        }
    }
    /// Transparent control over the globe key. The extension attaches `handleInputModeList(from:with:)`.
    public let globeControl = UIControl()
    /// True while a finger rests on shift (auto-capitalisation must not fight it).
    public var isShiftHeld: Bool { touchRouter.isShiftHeld }
    public var hapticsEnabled: Bool = true
    public var keyClicksEnabled: Bool = true
    public var whisperModeEnabled: Bool = false {
        didSet {
            topBarView.setWhisperMode(whisperModeEnabled)
        }
    }
    public var suggestions: [ViskSuggestion] = [] {
        didSet {
            if oldValue != suggestions { refreshIdleTopBarIfNeeded() }
        }
    }
    public var appearanceOverride: Bool? = nil {
        didSet {
            if oldValue != appearanceOverride { updateTheme() }
        }
    }

    private var theme: ViskKeyboardTheme = .make(isDark: true)
    private var currentTopBarMode: ViskTopBarMode = .idle(predictions: [])
    private var isDictationActive: Bool {
        if case .listening = currentTopBarMode { return true }
        return false
    }

    // Subviews & pure CALayer keycap tree (attached directly to `self` above `dockGlassView` so hiding `dockGlassView` never hides keys!)
    private let dockGlassView: UIVisualEffectView
    private let topBarView: ViskTopBarView
    private let keysHostLayer = CALayer()
    private var keyLayers: [ViskKeycapLayer] = []
    private var keyRows: [KeyRowSpec] = []
    private let popoutView: ViskPopoutView

    // Touch routing & pre-warmed haptics. One crisp light tap for every key, like the stock keyboard.
    private let touchRouter = KeyboardTouchRouter()
    private lazy var keyImpact = UIImpactFeedbackGenerator(style: .light, view: self)
    private lazy var longPressImpact = UIImpactFeedbackGenerator(style: .medium, view: self)
    private lazy var selectionFeedback = UISelectionFeedbackGenerator(view: self)
    private var lastShiftDownTime: CFTimeInterval = 0
    private var emojiPanel: ViskEmojiPanelView?

    private var keyAreaFrame: CGRect = .zero

    public override init(frame: CGRect) {
        self.dockGlassView = Self.makeDockGlassView()
        self.topBarView = ViskTopBarView(theme: .make(isDark: true))
        self.popoutView = ViskPopoutView(theme: .make(isDark: true))
        super.init(frame: frame)
        setup()
    }

    public required init?(coder: NSCoder) {
        self.dockGlassView = Self.makeDockGlassView()
        self.topBarView = ViskTopBarView(theme: .make(isDark: true))
        self.popoutView = ViskPopoutView(theme: .make(isDark: true))
        super.init(coder: coder)
        setup()
    }

    public override var intrinsicContentSize: CGSize {
        CGSize(width: UIView.noIntrinsicMetric, height: currentMetrics.totalHeight)
    }

    private static func makeDockGlassView() -> UIVisualEffectView {
        if #available(iOS 26.0, *) {
            let glass = UIGlassEffect(style: .regular)
            glass.isInteractive = false
            let view = UIVisualEffectView(effect: glass)
            view.cornerConfiguration = .uniformTopRadius(
                .fixed(27.0),
                bottomLeftRadius: .fixed(0.0),
                bottomRightRadius: .fixed(0.0)
            )
            return view
        } else {
            let blur = UIBlurEffect(style: .systemChromeMaterial)
            let view = UIVisualEffectView(effect: blur)
            view.layer.cornerRadius = 27.0
            view.layer.cornerCurve = .continuous
            view.layer.maskedCorners = [.layerMinXMinYCorner, .layerMaxXMinYCorner]
            view.clipsToBounds = true
            return view
        }
    }

    private func setup() {
        backgroundColor = .clear
        clipsToBounds = false
        isMultipleTouchEnabled = true

        // Backdrop sits behind everything and can be cleanly hidden in UIInputViewController!
        dockGlassView.isUserInteractionEnabled = false
        addSubview(dockGlassView)

        topBarView.delegate = self
        addSubview(topBarView)

        keysHostLayer.masksToBounds = false
        layer.addSublayer(keysHostLayer)

        globeControl.backgroundColor = .clear
        globeControl.isAccessibilityElement = true
        globeControl.accessibilityLabel = "Next keyboard"
        globeControl.accessibilityTraits = .keyboardKey
        globeControl.addTarget(self, action: #selector(onGlobeDown), for: .touchDown)
        globeControl.addTarget(self, action: #selector(onGlobeUp), for: [.touchUpInside, .touchUpOutside, .touchCancel])
        globeControl.addTarget(self, action: #selector(onGlobeTap), for: .touchUpInside)
        addSubview(globeControl)

        addSubview(popoutView)

        touchRouter.delegate = self
        prepareHaptics()

        registerForTraitChanges([
            UITraitUserInterfaceStyle.self,
            UITraitHorizontalSizeClass.self,
            UITraitVerticalSizeClass.self
        ]) { (self: Self, _) in
            self.updateTheme()
            self.recomputeMetricsAndRebuildIfNeeded(forceRebuild: false)
        }

        updateTheme()
        rebuildKeys()
    }

    public func prepareHaptics() {
        keyImpact.prepare()
        longPressImpact.prepare()
        selectionFeedback.prepare()
    }

    // MARK: - Public State API

    public func setLanguage(_ newLanguage: KeyboardLanguage) {
        language = newLanguage
        rebuildKeys()
    }

    public func setPage(_ newPage: KeyboardPage) {
        guard newPage != page else { return }
        page = newPage
        if newPage == .emoji {
            touchRouter.cancelAll()
            showEmojiPanel()
        } else {
            hideEmojiPanel()
        }
        rebuildKeys()
    }

    private func showEmojiPanel() {
        let panel: ViskEmojiPanelView
        if let existing = emojiPanel {
            panel = existing
        } else {
            panel = ViskEmojiPanelView(theme: theme)
            panel.delegate = self
            insertSubview(panel, belowSubview: popoutView)
            emojiPanel = panel
        }
        panel.applyTheme(theme)
        panel.reloadSections()
        panel.isHidden = false
        keysHostLayer.isHidden = true
        globeControl.isHidden = true
        popoutView.hideAll()
        setNeedsLayout()
    }

    private func hideEmojiPanel() {
        guard let panel = emojiPanel, !panel.isHidden else { return }
        panel.isHidden = true
        keysHostLayer.isHidden = false
    }

    public func setShiftState(_ newShift: ShiftState) {
        guard shiftState != newShift else { return }
        shiftState = newShift
        rebuildKeys()
    }

    /// Drop any finger state (keyboard hidden, field changed).
    public func resetTouches() {
        touchRouter.cancelAll()
        popoutView.hideAll()
    }

    public func setTopBarMode(_ mode: ViskTopBarMode, animated: Bool = true) {
        let wasDictating = isDictationActive
        currentTopBarMode = mode
        topBarView.setMode(mode, animated: animated)
        if wasDictating != isDictationActive {
            rebuildKeys()
        }
    }

    public func updateDictationAudioLevel(_ rms: Float) {
        topBarView.updateAudioLevel(rms)
    }

    public func updateKeyboardAppearance(proxyAppearance: UIKeyboardAppearance) {
        switch proxyAppearance {
        case .dark:
            appearanceOverride = true
        case .light:
            appearanceOverride = false
        default:
            appearanceOverride = nil
        }
    }

    private func refreshIdleTopBarIfNeeded() {
        if case .idle = currentTopBarMode {
            let updated: ViskTopBarMode = .idle(predictions: suggestions)
            currentTopBarMode = updated
            topBarView.setMode(updated, animated: false)
        }
    }

    // MARK: - Theme

    private func resolvedIsDark() -> Bool {
        if let override = appearanceOverride {
            return override
        }
        return traitCollection.userInterfaceStyle == .dark
    }

    private func updateTheme() {
        let isDark = resolvedIsDark()
        theme = ViskKeyboardTheme.make(isDark: isDark)

        dockGlassView.isHidden = !showsOwnGlassBackdrop
        if showsOwnGlassBackdrop {
            if #available(iOS 26.0, *) {
                let glass = UIGlassEffect(style: .regular)
                glass.isInteractive = false
                if isDark {
                    glass.tintColor = UIColor(white: 0.14, alpha: 0.18)
                    dockGlassView.contentView.backgroundColor = UIColor(white: 0.125, alpha: 0.88)
                } else {
                    glass.tintColor = theme.dockGlassTint
                    dockGlassView.contentView.backgroundColor = .clear
                }
                dockGlassView.effect = glass
                dockGlassView.cornerConfiguration = .uniformTopRadius(
                    .fixed(27.0),
                    bottomLeftRadius: .fixed(0.0),
                    bottomRightRadius: .fixed(0.0)
                )
            } else {
                dockGlassView.effect = UIBlurEffect(style: isDark ? .systemChromeMaterialDark : .systemChromeMaterialLight)
                dockGlassView.contentView.backgroundColor = theme.dockFallbackBackground
            }
        }

        topBarView.applyTheme(theme)
        popoutView.applyTheme(theme)
        emojiPanel?.applyTheme(theme)
        rebuildKeys()
    }

    private func recomputeMetricsAndRebuildIfNeeded(forceRebuild: Bool) {
        let w = bounds.width > 50 ? bounds.width : 466.0
        let next = ViskKeyboardMetrics.resolve(
            width: w,
            horizontalSizeClass: traitCollection.horizontalSizeClass,
            verticalSizeClass: traitCollection.verticalSizeClass,
            isHostedInExtension: !showsOwnGlassBackdrop
        )
        let changed = (next != currentMetrics)
        if changed {
            currentMetrics = next
            invalidateIntrinsicContentSize()
        }
        if changed || forceRebuild {
            rebuildKeys()
        }
    }

    // MARK: - Keycaps & Multi-Mode Stock iOS 27.1 Layout Engine

    private func rebuildKeys() {
        keyRows = KeyboardLayoutEngine.rows(
            language: language,
            page: page,
            shiftState: shiftState,
            returnKeyType: returnKeyType,
            keyboardType: keyboardType,
            showsGlobe: showsGlobeKey,
            showsMic: showsMicKey,
            row4Style: currentMetrics.row4Style
        )

        let scale = max(2.0, traitCollection.displayScale)
        let returnAppearance = ReturnKeyAppearance.from(returnKeyType)
        let isUpper = (shiftState != .lower)
        let isDenseDA = (language == .danish && page == .letters)
        let isNumOrSym = (page == .numbers || page == .symbols)
        let isEmoji = (page == .emoji)
        let spaceBadge = language.shortCode
        let dictating = isDictationActive

        let allSpecs = keyRows.flatMap { $0.keys }

        while keyLayers.count < allSpecs.count {
            let newLayer = ViskKeycapLayer(spec: allSpecs[keyLayers.count], theme: theme, scale: scale)
            keysHostLayer.addSublayer(newLayer)
            keyLayers.append(newLayer)
        }
        while keyLayers.count > allSpecs.count {
            keyLayers.removeLast().removeFromSuperlayer()
        }

        for (index, spec) in allSpecs.enumerated() {
            let isActionTinted = (spec.kind == .primaryAction && returnAppearance.isAccentTinted)
            keyLayers[index].configure(
                spec: spec,
                theme: theme,
                metrics: currentMetrics,
                isUppercaseLetter: isUpper,
                isActionTinted: isActionTinted,
                isActionMediumWeight: returnAppearance.isMediumWeight,
                isDenseDanish: isDenseDA,
                isNumberOrSymbolPage: isNumOrSym,
                isEmojiPage: isEmoji,
                spaceBadgeCode: spaceBadge,
                isDictatingHighlight: dictating,
                scale: scale
            )
            keyLayers[index].isDisabledLook = (spec.kind == .primaryAction && !isReturnKeyEnabled)
        }

        setNeedsLayout()
    }

    public override func layoutSubviews() {
        super.layoutSubviews()
        let w = bounds.width
        let h = bounds.height
        guard w > 40, h > 100 else { return }

        // Dynamically resolve metrics for current bounds & size classes (fold/unfold/rotation/Split View!)
        let resolved = ViskKeyboardMetrics.resolve(
            width: w,
            horizontalSizeClass: traitCollection.horizontalSizeClass,
            verticalSizeClass: traitCollection.verticalSizeClass,
            isHostedInExtension: !showsOwnGlassBackdrop
        )
        if resolved != currentMetrics {
            currentMetrics = resolved
            invalidateIntrinsicContentSize()
            rebuildKeys()
        }

        let m = currentMetrics

        dockGlassView.frame = bounds
        topBarView.frame = CGRect(x: 0, y: 0, width: w, height: m.topBarHeight)

        let keysTop = m.topBarHeight
        let keyHeight = m.keyHeight
        let rowSpacing = m.rowSpacing
        let rowPitch = keyHeight + rowSpacing

        keysHostLayer.frame = bounds
        keyAreaFrame = CGRect(x: 0, y: keysTop - 4, width: w, height: h - keysTop + 4)
        popoutView.frame = bounds

        let outerMargin = m.sideMargin
        let gridWidth = w - outerMargin * 2.0
        let hGap = m.horizontalGap
        let daGap = (m.mode == .compactPortrait && w < 415.0) ? min(hGap, 5.0) : hGap

        let enUnit = (gridWidth - 9.0 * hGap) / 10.0
        let daUnit = (gridWidth - 10.0 * daGap) / 11.0

        CATransaction.begin()
        CATransaction.setDisableActions(true)

        var layerIndex = 0
        for (rowIdx, row) in keyRows.enumerated() {
            let y = round((keysTop + CGFloat(rowIdx) * rowPitch) * 3.0) / 3.0
            let rowCount = row.keys.count

            switch row.layoutKind {
            case .uniformLetters(let insetHalfPitch):
                let isDA11 = (rowCount == 11)
                let gap = isDA11 ? daGap : hGap
                let unit = isDA11 ? daUnit : enUnit
                let startX: CGFloat = insetHalfPitch
                    ? outerMargin + 0.5 * (enUnit + hGap)
                    : outerMargin

                for i in 0..<rowCount {
                    guard layerIndex < keyLayers.count else { break }
                    let x = round((startX + CGFloat(i) * (unit + gap)) * 3.0) / 3.0
                    let nextX = round((startX + CGFloat(i + 1) * (unit + gap) - gap) * 3.0) / 3.0
                    let kw = (i == rowCount - 1 && !insetHalfPitch) ? (w - outerMargin - x) : max(20.0, nextX - x)
                    keyLayers[layerIndex].frame = CGRect(x: x, y: y, width: kw, height: keyHeight)
                    keyLayers[layerIndex].layoutSublayers()
                    layerIndex += 1
                }

            case .row3Letters(let isDanish11):
                let gap = isDanish11 ? daGap : hGap
                let unit = isDanish11 ? daUnit : enUnit
                let lettersCount = max(1, rowCount - 2)
                let centerStartX: CGFloat = isDanish11
                    ? outerMargin + 2.0 * (daUnit + daGap)
                    : outerMargin + 1.5 * (enUnit + hGap)
                let modWidth = round(min(unit * 1.352, centerStartX - outerMargin - 10.0) * 3.0) / 3.0

                if layerIndex < keyLayers.count {
                    keyLayers[layerIndex].frame = CGRect(x: outerMargin, y: y, width: modWidth, height: keyHeight)
                    keyLayers[layerIndex].layoutSublayers()
                    layerIndex += 1
                }
                for j in 0..<lettersCount {
                    guard layerIndex < keyLayers.count else { break }
                    let x = round((centerStartX + CGFloat(j) * (unit + gap)) * 3.0) / 3.0
                    let nextX = round((centerStartX + CGFloat(j + 1) * (unit + gap) - gap) * 3.0) / 3.0
                    keyLayers[layerIndex].frame = CGRect(x: x, y: y, width: max(20.0, nextX - x), height: keyHeight)
                    keyLayers[layerIndex].layoutSublayers()
                    layerIndex += 1
                }
                if layerIndex < keyLayers.count {
                    let bx = round((w - outerMargin - modWidth) * 3.0) / 3.0
                    keyLayers[layerIndex].frame = CGRect(x: bx, y: y, width: w - outerMargin - bx, height: keyHeight)
                    keyLayers[layerIndex].layoutSublayers()
                    layerIndex += 1
                }

            case .row3Symbols:
                let centerStartX = outerMargin + 1.5 * (enUnit + hGap)
                let centerEndX = w - centerStartX
                let modWidth = round(min(enUnit * 1.345, centerStartX - outerMargin - 10.0) * 3.0) / 3.0
                let punctCount = max(1, rowCount - 2)
                let punctSpan = centerEndX - centerStartX
                let punctW = (punctSpan - CGFloat(punctCount - 1) * hGap) / CGFloat(punctCount)

                if layerIndex < keyLayers.count {
                    keyLayers[layerIndex].frame = CGRect(x: outerMargin, y: y, width: modWidth, height: keyHeight)
                    keyLayers[layerIndex].layoutSublayers()
                    layerIndex += 1
                }
                for j in 0..<punctCount {
                    guard layerIndex < keyLayers.count else { break }
                    let x = round((centerStartX + CGFloat(j) * (punctW + hGap)) * 3.0) / 3.0
                    let nextX = (j == punctCount - 1)
                        ? centerEndX
                        : round((centerStartX + CGFloat(j + 1) * (punctW + hGap) - hGap) * 3.0) / 3.0
                    keyLayers[layerIndex].frame = CGRect(x: x, y: y, width: max(24.0, nextX - x), height: keyHeight)
                    keyLayers[layerIndex].layoutSublayers()
                    layerIndex += 1
                }
                if layerIndex < keyLayers.count {
                    let bx = round((w - outerMargin - modWidth) * 3.0) / 3.0
                    keyLayers[layerIndex].frame = CGRect(x: bx, y: y, width: w - outerMargin - bx, height: keyHeight)
                    keyLayers[layerIndex].layoutSublayers()
                    layerIndex += 1
                }

            case .row4Stock(let hasEmojiKey, let hasGlobe, let hasMic, let hasSpace, let centerKeyCount, let r4Style):
                layoutRow4(
                    style: r4Style,
                    row: Row4Shape(
                        hasEmojiKey: hasEmojiKey,
                        hasGlobe: hasGlobe,
                        hasMic: hasMic,
                        hasSpace: hasSpace,
                        centerKeyCount: centerKeyCount
                    ),
                    y: y,
                    w: w,
                    outerMargin: outerMargin,
                    gridWidth: gridWidth,
                    enUnit: enUnit,
                    hGap: hGap,
                    keyHeight: keyHeight,
                    bottomChinHeight: m.bottomChinHeight,
                    layerIndex: &layerIndex
                )
            }
        }

        CATransaction.commit()

        // Globe overlay follows the globe key (bare glyph or keycap).
        if let globeLayer = keyLayers.first(where: { $0.spec.kind == .globe }), page != .emoji {
            globeControl.isHidden = false
            globeControl.frame = globeLayer.frame.insetBy(dx: -4, dy: -4)
        } else {
            globeControl.isHidden = true
        }

        if let panel = emojiPanel, !panel.isHidden {
            panel.frame = CGRect(x: 0, y: keysTop, width: w, height: h - keysTop)
        }
    }

    private struct Row4Shape {
        let hasEmojiKey: Bool
        let hasGlobe: Bool
        let hasMic: Bool
        let hasSpace: Bool
        let centerKeyCount: Int
    }

    private func place(_ layerIndex: inout Int, _ frame: CGRect) {
        guard layerIndex < keyLayers.count else { return }
        keyLayers[layerIndex].frame = frame
        keyLayers[layerIndex].layoutSublayers()
        layerIndex += 1
    }

    /// Lays out the space bar and any extra keys (`@` `.` `/` `.com` `#`) in `x ..< x + width`.
    private func layoutCenterKeys(
        row: Row4Shape,
        x startX: CGFloat,
        width: CGFloat,
        y: CGFloat,
        keyHeight: CGFloat,
        hGap: CGFloat,
        extraUnit: CGFloat,
        layerIndex: inout Int
    ) {
        let count = max(1, row.centerKeyCount)
        if row.hasSpace {
            let extras = count - 1
            var extraW = extraUnit
            var spaceW = width - CGFloat(extras) * (extraW + hGap)
            if spaceW < 64.0, extras > 0 {
                extraW = max(30.0, (width - 64.0) / CGFloat(extras) - hGap)
                spaceW = width - CGFloat(extras) * (extraW + hGap)
            }
            var x = startX
            place(&layerIndex, CGRect(x: round(x * 3.0) / 3.0, y: y, width: spaceW, height: keyHeight))
            x += spaceW + hGap
            for _ in 0..<extras {
                place(&layerIndex, CGRect(x: round(x * 3.0) / 3.0, y: y, width: extraW, height: keyHeight))
                x += extraW + hGap
            }
        } else {
            let keyW = (width - CGFloat(count - 1) * hGap) / CGFloat(count)
            for i in 0..<count {
                let x = startX + CGFloat(i) * (keyW + hGap)
                place(&layerIndex, CGRect(x: round(x * 3.0) / 3.0, y: y, width: keyW, height: keyHeight))
            }
        }
    }

    private func layoutRow4(
        style: ViskKeyboardMetrics.Row4Style,
        row: Row4Shape,
        y: CGFloat,
        w: CGFloat,
        outerMargin: CGFloat,
        gridWidth: CGFloat,
        enUnit: CGFloat,
        hGap: CGFloat,
        keyHeight: CGFloat,
        bottomChinHeight: CGFloat,
        layerIndex: inout Int
    ) {
        // Keys never go under the system's own globe / mic when iOS draws them over our corners.
        let systemLeft = row.hasGlobe ? 0 : systemControlInset
        let systemRight = row.hasMic ? 0 : systemControlInset

        switch style {
        case .sixKeycapsFlush:
            // Unfolded landscape: every key is a flush keycap.
            // [123] [globe?] [emoji] [space + extras] [mic?] [return]
            let startX = max(outerMargin, systemLeft)
            let endX = min(w - outerMargin, w - systemRight)
            let rowW = endX - startX
            let smallW = round((gridWidth * 0.0816) * 3.0) / 3.0
            let globeW = round((gridWidth * 0.0822) * 3.0) / 3.0
            let returnW = round((gridWidth * 0.1291) * 3.0) / 3.0
            let modeW = row.hasEmojiKey ? smallW : (smallW * 2.0 + hGap)
            var used = modeW + hGap
            if row.hasGlobe { used += globeW + hGap }
            if row.hasEmojiKey { used += smallW + hGap }
            if row.hasMic { used += smallW + hGap }
            used += returnW
            let centerW = max(120.0, rowW - used - hGap)

            var x = startX
            place(&layerIndex, CGRect(x: x, y: y, width: modeW, height: keyHeight))
            x += modeW + hGap
            if row.hasGlobe {
                place(&layerIndex, CGRect(x: x, y: y, width: globeW, height: keyHeight))
                x += globeW + hGap
            }
            if row.hasEmojiKey {
                place(&layerIndex, CGRect(x: x, y: y, width: smallW, height: keyHeight))
                x += smallW + hGap
            }
            layoutCenterKeys(row: row, x: x, width: centerW, y: y, keyHeight: keyHeight, hGap: hGap, extraUnit: smallW, layerIndex: &layerIndex)
            x += centerW + hGap
            if row.hasMic {
                place(&layerIndex, CGRect(x: x, y: y, width: smallW, height: keyHeight))
                x += smallW + hGap
            }
            place(&layerIndex, CGRect(x: x, y: y, width: max(44.0, endX - x), height: keyHeight))

        case .flushWithFlankingGlyphs:
            // Folded landscape: core keys flush with rows 1-3; bare globe and mic in the outer flanks.
            let innerStartX = max(outerMargin, systemLeft)
            let innerEndX = min(w - outerMargin, w - systemRight)
            let hitW: CGFloat = 52.0
            if row.hasGlobe {
                place(&layerIndex, CGRect(x: round((outerMargin * 0.53 - hitW * 0.5) * 3.0) / 3.0, y: y, width: hitW, height: keyHeight))
            }
            layoutRow4CoreKeys(row: row, innerStartX: innerStartX, innerEndX: innerEndX, enUnit: enUnit, hGap: hGap, y: y, keyHeight: keyHeight, layerIndex: &layerIndex)
            if row.hasMic {
                place(&layerIndex, CGRect(x: round((w - outerMargin * 0.53 - hitW * 0.5) * 3.0) / 3.0, y: y, width: hitW, height: keyHeight))
            }

        case .insetWithBottomChinGlyphs:
            // Unfolded portrait: row 4 inset above a chin that holds the bare globe and mic.
            let row4Inset = round((w * 0.145) * 3.0) / 3.0
            let innerStartX = row4Inset
            let innerEndX = w - row4Inset
            let chinGlyphY = y + keyHeight + max(10.0, min(28.0, (bottomChinHeight - 40.0) * 0.55))
            let chinGlyphH: CGFloat = 40.0
            let hitW: CGFloat = 52.0
            if row.hasGlobe {
                place(&layerIndex, CGRect(x: round((w * 0.14 - hitW * 0.5) * 3.0) / 3.0, y: chinGlyphY, width: hitW, height: chinGlyphH))
            }
            let innerWidth = innerEndX - innerStartX
            let smallW = round((innerWidth * 0.156) * 3.0) / 3.0
            layoutRow4CoreKeys(row: row, innerStartX: innerStartX, innerEndX: innerEndX, enUnit: smallW, hGap: hGap, y: y, keyHeight: keyHeight, layerIndex: &layerIndex)
            if row.hasMic {
                place(&layerIndex, CGRect(x: round((w * 0.86 - hitW * 0.5) * 3.0) / 3.0, y: chinGlyphY, width: hitW, height: chinGlyphH))
            }

        case .insetWithFlankingGlyphs(let flankW):
            // Folded portrait, split view and regular iPhones. Flanks only exist for glyphs we draw ourselves;
            // without them the core keys line up with the letter rows.
            let innerStartX = row.hasGlobe ? outerMargin + flankW : max(outerMargin, systemLeft)
            let innerEndX = row.hasMic ? w - outerMargin - flankW : min(w - outerMargin, w - systemRight)
            let hitW: CGFloat = 44.0
            if row.hasGlobe {
                let globeCenterX = (w >= 450.0) ? 37.8 : ((outerMargin + flankW) * 0.54)
                place(&layerIndex, CGRect(x: round((globeCenterX - hitW * 0.5) * 3.0) / 3.0, y: y, width: hitW, height: keyHeight))
            }
            layoutRow4CoreKeys(row: row, innerStartX: innerStartX, innerEndX: innerEndX, enUnit: enUnit, hGap: hGap, y: y, keyHeight: keyHeight, layerIndex: &layerIndex)
            if row.hasMic {
                let micCenterX = (w >= 450.0) ? (w - 38.3) : (w - (outerMargin + flankW) * 0.54)
                place(&layerIndex, CGRect(x: round((micCenterX - hitW * 0.5) * 3.0) / 3.0, y: y, width: hitW, height: keyHeight))
            }
        }
    }

    /// [123] [emoji?] | space + extras | [return]
    private func layoutRow4CoreKeys(
        row: Row4Shape,
        innerStartX: CGFloat,
        innerEndX: CGFloat,
        enUnit: CGFloat,
        hGap: CGFloat,
        y: CGFloat,
        keyHeight: CGFloat,
        layerIndex: inout Int
    ) {
        let sideBlockW = round((enUnit * 2.0 + hGap) * 3.0) / 3.0
        if row.hasEmojiKey {
            let smallW = round(((sideBlockW - hGap) * 0.5) * 3.0) / 3.0
            place(&layerIndex, CGRect(x: innerStartX, y: y, width: smallW, height: keyHeight))
            let ex = round((innerStartX + smallW + hGap) * 3.0) / 3.0
            place(&layerIndex, CGRect(x: ex, y: y, width: innerStartX + sideBlockW - ex, height: keyHeight))
        } else {
            place(&layerIndex, CGRect(x: innerStartX, y: y, width: sideBlockW, height: keyHeight))
        }

        let centerX = round((innerStartX + sideBlockW + hGap) * 3.0) / 3.0
        let returnX = round((innerEndX - sideBlockW) * 3.0) / 3.0
        let centerW = max(60.0, returnX - hGap - centerX)
        layoutCenterKeys(row: row, x: centerX, width: centerW, y: y, keyHeight: keyHeight, hGap: hGap, extraUnit: enUnit, layerIndex: &layerIndex)
        place(&layerIndex, CGRect(x: returnX, y: y, width: max(44.0, innerEndX - returnX), height: keyHeight))
    }

    // MARK: - Single-View Touch Forwarding

    public override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        touchRouter.touchesBegan(touches, in: self)
    }

    public override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        touchRouter.touchesMoved(touches, in: self)
    }

    public override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        touchRouter.touchesEnded(touches, in: self)
    }

    public override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        touchRouter.touchesCancelled(touches, in: self)
    }
}

// MARK: - KeyboardTouchRouterDelegate

extension ViskKeyboardView: KeyboardTouchRouterDelegate {
    public func touchRouterKeyLayers() -> [ViskKeycapLayer] {
        keyLayers
    }

    public func touchRouterKeyAreaFrame() -> CGRect {
        page == .emoji ? .zero : keyAreaFrame
    }

    public func touchRouterIsKeyEnabled(_ spec: KeySpec) -> Bool {
        if spec.kind == .primaryAction { return isReturnKeyEnabled }
        // Globe touches belong to `globeControl` (system input-mode switcher).
        if spec.kind == .globe { return false }
        return true
    }

    public func touchRouterDidShowPopout(for layer: ViskKeycapLayer) {
        popoutView.showPopout(for: layer.spec.displayLabel, keyFrame: layer.frame)
    }

    public func touchRouterDidShowAccents(_ accents: [String], anchorLayer: ViskKeycapLayer) {
        popoutView.showAccents(accents, anchorKeyFrame: anchorLayer.frame)
    }

    public func touchRouterDidUpdateAccentSelection(at point: CGPoint) -> Bool {
        popoutView.updateAccentSelection(at: point)
    }

    public func touchRouterSelectedAccent() -> String? {
        popoutView.selectedAccent
    }

    public func touchRouterDidHidePopout() {
        popoutView.hideAll()
    }

    public func touchRouterDidSetTrackpadMode(_ active: Bool) {
        for layer in keyLayers {
            layer.isTrackpadDimmed = active
        }
    }

    public func touchRouterDidMoveCursor(by steps: Int) {
        delegate?.keyboardViewDidMoveCursor(byCharacterOffset: steps)
    }

    public func touchRouterDidPressShift() {
        let now = CACurrentMediaTime()
        let isDoubleTap = (now - lastShiftDownTime) < 0.4
        lastShiftDownTime = now
        if isDoubleTap && shiftState != .capsLock {
            setShiftState(.capsLock)
            lastShiftDownTime = 0
        } else {
            setShiftState(shiftState == .lower ? .upper : .lower)
        }
        layoutIfNeeded()
        delegate?.keyboardViewDidChangeShiftManually()
    }

    public func touchRouterDidReleaseShift(typedWhileHeld: Bool) {
        if typedWhileHeld && shiftState == .upper {
            setShiftState(.lower)
            delegate?.keyboardViewDidChangeShiftManually()
        }
    }

    public func touchRouterDidPressModeSwitch(_ spec: KeySpec) -> KeyboardPage? {
        guard case .modeSwitch(let target, _) = spec.kind else { return nil }
        let origin = page
        setPage(target)
        layoutIfNeeded()
        return origin
    }

    public func touchRouterRevertPage(to page: KeyboardPage) {
        guard self.page != page else { return }
        setPage(page)
        layoutIfNeeded()
    }

    public func touchRouterDidCommitKey(_ spec: KeySpec, accentOverride: String?) {
        switch spec.kind {
        case .character(let defaultChar):
            let text = accentOverride ?? defaultChar
            // One-shot shift drops back to lowercase before the text goes in, so auto-capitalisation
            // (run by the delegate right after inserting) gets the final say.
            if shiftState == .upper && !touchRouter.isShiftHeld {
                setShiftState(.lower)
            }
            delegate?.keyboardViewDidInsertText(text)
            // Stock behaviour: an apostrophe from the 123 page goes straight back to letters.
            if (page == .numbers || page == .symbols), "'’‘`".contains(text) {
                setPage(.letters)
            }

        case .shift, .backspace, .modeSwitch:
            break

        case .emojiSwitch:
            setPage(page == .emoji ? .letters : .emoji)

        case .globe:
            delegate?.keyboardViewDidPressGlobe()

        case .dictationMic:
            delegate?.keyboardViewDidRequestStartDictation()

        case .space:
            // Space on 123 / #+= goes back to letters (stock), before auto-capitalisation runs.
            if page == .numbers || page == .symbols {
                setPage(.letters)
            }
            delegate?.keyboardViewDidPressSpace()

        case .primaryAction:
            delegate?.keyboardViewDidPressPrimaryAction()
        }
    }

    public func touchRouterDidTriggerBackspace(deleteWord: Bool) {
        delegate?.keyboardViewDidDeleteBackward(deleteWord: deleteWord)
    }

    public func touchRouterPlayKeyFeedback(_ kind: KeyFeedbackKind) {
        if keyClicksEnabled {
            UIDevice.current.playInputClick()
        }
        if hapticsEnabled {
            keyImpact.impactOccurred(intensity: 0.8)
            keyImpact.prepare()
        }
    }

    public func touchRouterPlaySelectionTick() {
        if hapticsEnabled {
            selectionFeedback.selectionChanged()
            selectionFeedback.prepare()
        }
    }

    public func touchRouterPlayLongPressFeedback() {
        if hapticsEnabled {
            longPressImpact.impactOccurred(intensity: 0.7)
            longPressImpact.prepare()
        }
    }

    public func touchRouterShouldSuppressDictationHaptics() -> Bool {
        whisperModeEnabled
    }

    // MARK: Globe

    @objc private func onGlobeDown() {
        keyLayers.first { $0.spec.kind == .globe }?.isPressed = true
        touchRouterPlayKeyFeedback(.modifier)
    }

    @objc private func onGlobeUp() {
        keyLayers.first { $0.spec.kind == .globe }?.isPressed = false
    }

    @objc private func onGlobeTap() {
        delegate?.keyboardViewDidPressGlobe()
    }
}

// MARK: - ViskEmojiPanelDelegate

extension ViskKeyboardView: ViskEmojiPanelDelegate {
    public func emojiPanelDidSelect(_ emoji: String) {
        delegate?.keyboardViewDidInsertText(emoji)
    }

    public func emojiPanelDidTapAlphabet() {
        setPage(.letters)
    }

    public func emojiPanelDidTriggerBackspace(deleteWord: Bool) {
        delegate?.keyboardViewDidDeleteBackward(deleteWord: deleteWord)
    }

    public func emojiPanelPlayFeedback(_ kind: KeyFeedbackKind) {
        touchRouterPlayKeyFeedback(kind)
    }
}

// MARK: - ViskTopBarDelegate

extension ViskKeyboardView: ViskTopBarDelegate {
    public func topBarDidTapSuggestion(_ suggestion: ViskSuggestion) {
        touchRouterPlayKeyFeedback(.character)
        delegate?.keyboardViewDidTapSuggestion(suggestion)
    }

    public func topBarDidTapCancelDictation() {
        if !whisperModeEnabled {
            touchRouterPlayKeyFeedback(.modifier)
        }
        delegate?.keyboardViewDidRequestCancelDictation()
    }

    public func topBarDidTapFinishDictation() {
        if !whisperModeEnabled {
            touchRouterPlayLongPressFeedback()
        }
        delegate?.keyboardViewDidRequestFinishDictation()
    }

    public func topBarDidTapToggleRaw() {
        touchRouterPlayKeyFeedback(.modifier)
        delegate?.keyboardViewDidRequestToggleRaw()
    }

    public func topBarDidTapUndoDictation() {
        touchRouterPlayKeyFeedback(.modifier)
        delegate?.keyboardViewDidRequestUndoDictation()
    }

    public func topBarDidTapDismissError() {
        setTopBarMode(.idle(predictions: suggestions))
    }

    public func topBarDidTapMic() {
        touchRouterPlayKeyFeedback(.modifier)
        delegate?.keyboardViewDidRequestStartDictation()
    }
}
