import UIKit
import QuartzCore

@MainActor
public protocol ViskKeyboardViewDelegate: AnyObject {
    func keyboardViewDidInsertText(_ text: String)
    func keyboardViewDidDeleteBackward(deleteWord: Bool)
    func keyboardViewDidPressSpace()
    func keyboardViewDidPressPrimaryAction()
    func keyboardViewDidPressGlobe()
    func keyboardViewDidSwitchLanguage(_ language: KeyboardLanguage)
    func keyboardViewDidMoveCursor(byCharacterOffset offset: Int)
    func keyboardViewDidRequestStartDictation()
    func keyboardViewDidRequestFinishDictation()
    func keyboardViewDidRequestCancelDictation()
    func keyboardViewDidRequestToggleRaw()
    func keyboardViewDidRequestUndoDictation()
    func keyboardViewDidTapSuggestion(_ word: String)
}

/// 100% Pure UIKit + CALayer Stock iOS 27.1 Liquid Glass Keyboard View (ZERO SwiftUI inside!)
/// Adaptive across ALL iPhone Duo poses (`IPHONE_DUO_ALL_MODES_SPEC.md`) + standard iPhones:
/// - Folded Portrait (`466x678`) & Split View (`475x669`): 10 pt radius, bare flanking Globe & Mic
/// - Folded Landscape (`678x466`): 230 pt short height, 33.3 pt keys, flush Row 4 + large bare flanking Globe & Mic
/// - Unfolded Portrait (`669x951`): 342 pt height, 12.5 pt radius, bottom chin holding bare Globe & Mic
/// - Unfolded Landscape (`951x669` / `800 pt` ext, `IMG_0119`): 12.5 pt radius, 6-keycap flush Row 4 `[123][🌐][😀][Space][🎙][↩]`!
/// - `showsOwnGlassBackdrop = false` in `UIInputViewController` eliminates double-glass seam so iOS 27's native
///   Liquid Glass sheet refracts the wallpaper seamlessly edge-to-edge!
public final class ViskKeyboardView: UIView {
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
    public var hapticsEnabled: Bool = true
    public var keyClicksEnabled: Bool = true
    public var whisperModeEnabled: Bool = false {
        didSet {
            topBarView.setWhisperMode(whisperModeEnabled)
        }
    }
    public var suggestions: [String] = ["Det", "Jeg", "Men"] {
        didSet {
            if oldValue != suggestions { refreshIdleTopBarIfNeeded() }
        }
    }
    public var appearanceOverride: Bool? = nil {
        didSet { updateTheme() }
    }

    private var theme: ViskKeyboardTheme = .make(isDark: true)
    private var currentTopBarMode: ViskTopBarMode = .idle(predictions: ["Det", "Jeg", "Men"])
    private var isDictationActive: Bool {
        if case .listening = currentTopBarMode { return true }
        return false
    }
    private var lastShiftTapTime: CFAbsoluteTime = 0

    // Subviews & pure CALayer keycap tree (attached directly to `self` above `dockGlassView` so hiding `dockGlassView` never hides keys!)
    private let dockGlassView: UIVisualEffectView
    private let topBarView: ViskTopBarView
    private let keysHostLayer = CALayer()
    private var keyLayers: [ViskKeycapLayer] = []
    private var keyRows: [KeyRowSpec] = []
    private let popoutView: ViskPopoutView

    // Touch routing & pre-warmed haptics
    private let touchRouter = KeyboardTouchRouter()
    private let lightImpact = UIImpactFeedbackGenerator(style: .light)
    private let softImpact = UIImpactFeedbackGenerator(style: .soft)
    private let selectionFeedback = UISelectionFeedbackGenerator()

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
        lightImpact.prepare()
        softImpact.prepare()
        selectionFeedback.prepare()
    }

    // MARK: - Public State API

    public func setLanguage(_ newLanguage: KeyboardLanguage) {
        language = newLanguage
        rebuildKeys()
    }

    public func setPage(_ newPage: KeyboardPage) {
        page = newPage
        rebuildKeys()
    }

    public func setShiftState(_ newShift: ShiftState) {
        guard shiftState != newShift else { return }
        shiftState = newShift
        rebuildKeys()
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

            case .row4Stock(let hasEmojiKey, let r4Style):
                layoutRow4(
                    style: r4Style,
                    hasEmojiKey: hasEmojiKey,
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
    }

    private func layoutRow4(
        style: ViskKeyboardMetrics.Row4Style,
        hasEmojiKey: Bool,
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
        switch style {
        case .sixKeycapsFlush:
            // Physical IMG_0119 Unfolded Landscape: ALL keycaps flush from outerMargin .. w - outerMargin!
            // Letters (6 keycaps): [123 (63.7)] [🌐 (64.2)] [😀 (63.7)] [Space (374.7)] [🎙 (63.7)] [↩ (100.8)]
            // 123/#+= (5 keycaps): [ABC (137.4)] [🌐 (64.2)] [Space (374.7)] [🎙 (63.7)] [↩ (100.8)]
            let smallW = round((gridWidth * 0.0816) * 3.0) / 3.0
            let globeW = round((gridWidth * 0.0822) * 3.0) / 3.0
            let returnW = round((gridWidth * 0.1291) * 3.0) / 3.0
            let modeW = hasEmojiKey ? smallW : (smallW * 2.0 + hGap)
            let gapCount: CGFloat = hasEmojiKey ? 5.0 : 4.0
            let nonSpaceTotal = modeW + globeW + (hasEmojiKey ? smallW : 0.0) + smallW + returnW + gapCount * hGap
            let spaceW = max(120.0, gridWidth - nonSpaceTotal)

            var x = outerMargin
            // 123 / ABC
            if layerIndex < keyLayers.count {
                keyLayers[layerIndex].frame = CGRect(x: x, y: y, width: modeW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
            x += modeW + hGap
            // [🌐] keycap
            if layerIndex < keyLayers.count {
                keyLayers[layerIndex].frame = CGRect(x: x, y: y, width: globeW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
            x += globeW + hGap
            // [😀] keycap (letters page only)
            if hasEmojiKey, layerIndex < keyLayers.count {
                keyLayers[layerIndex].frame = CGRect(x: x, y: y, width: smallW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
                x += smallW + hGap
            }
            // [Space (DA/EN)]
            if layerIndex < keyLayers.count {
                keyLayers[layerIndex].frame = CGRect(x: x, y: y, width: spaceW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
            x += spaceW + hGap
            // [🎙] Visk Dictation Mic keycap (immediately left of Return!)
            if layerIndex < keyLayers.count {
                keyLayers[layerIndex].frame = CGRect(x: x, y: y, width: smallW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
            x += smallW + hGap
            // [↩] Return / Send (flush right edge)
            if layerIndex < keyLayers.count {
                keyLayers[layerIndex].frame = CGRect(x: x, y: y, width: max(44.0, (w - outerMargin) - x), height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }

        case .flushWithFlankingGlyphs:
            // Folded Landscape (678x466): 4 keycaps flush with Rows 1-3; bare 🌐 & 🎙 centered in 80 pt outer flanks!
            let innerStartX = outerMargin
            let innerEndX = w - outerMargin
            let innerWidth = innerEndX - innerStartX
            let sideBlockW = round((enUnit * 2.0 + hGap) * 3.0) / 3.0
            let spaceW = max(100.0, innerWidth - sideBlockW * 2.0 - hGap * 2.0)

            // Bare Globe (left outer flank)
            if layerIndex < keyLayers.count {
                let globeCenterX = outerMargin * 0.53
                let hitW: CGFloat = 52.0
                keyLayers[layerIndex].frame = CGRect(x: round((globeCenterX - hitW * 0.5) * 3.0) / 3.0, y: y, width: hitW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
            layoutRow4CoreFourKeys(
                hasEmojiKey: hasEmojiKey,
                innerStartX: innerStartX,
                innerEndX: innerEndX,
                sideBlockW: sideBlockW,
                spaceW: spaceW,
                hGap: hGap,
                y: y,
                keyHeight: keyHeight,
                layerIndex: &layerIndex
            )
            // Bare Mic (right outer flank)
            if layerIndex < keyLayers.count {
                let micCenterX = w - outerMargin * 0.53
                let hitW: CGFloat = 52.0
                keyLayers[layerIndex].frame = CGRect(x: round((micCenterX - hitW * 0.5) * 3.0) / 3.0, y: y, width: hitW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }

        case .insetWithBottomChinGlyphs:
            // Unfolded Portrait (669x951): Row 4 inset ~14.5% each side above 80 pt bottom chin holding bare 🌐 & 🎙!
            let row4Inset = round((w * 0.145) * 3.0) / 3.0
            let innerStartX = row4Inset
            let innerEndX = w - row4Inset
            let innerWidth = innerEndX - innerStartX
            let smallW = round((innerWidth * 0.156) * 3.0) / 3.0 // ~74.3 pt on 669 pt
            let sideBlockW = smallW * 2.0 + hGap // ~157.7 pt
            let spaceW = max(100.0, innerWidth - sideBlockW * 2.0 - hGap * 2.0) // ~141.3 pt

            let chinGlyphY = y + keyHeight + max(10.0, min(28.0, (bottomChinHeight - 40.0) * 0.55))
            let chinGlyphH: CGFloat = 40.0
            let hitW: CGFloat = 52.0

            // Bare Globe in bottom chin (x = 14% W)
            if layerIndex < keyLayers.count {
                let gx = round((w * 0.14 - hitW * 0.5) * 3.0) / 3.0
                keyLayers[layerIndex].frame = CGRect(x: gx, y: chinGlyphY, width: hitW, height: chinGlyphH)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
            layoutRow4CoreFourKeys(
                hasEmojiKey: hasEmojiKey,
                innerStartX: innerStartX,
                innerEndX: innerEndX,
                sideBlockW: sideBlockW,
                spaceW: spaceW,
                hGap: hGap,
                y: y,
                keyHeight: keyHeight,
                layerIndex: &layerIndex
            )
            // Bare Mic in bottom chin (x = 86% W)
            if layerIndex < keyLayers.count {
                let mx = round((w * 0.86 - hitW * 0.5) * 3.0) / 3.0
                keyLayers[layerIndex].frame = CGRect(x: mx, y: chinGlyphY, width: hitW, height: chinGlyphH)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }

        case .insetWithFlankingGlyphs(let flankW):
            // Folded Portrait (466 pt), Split View (475 pt), Standard iPhone (375-430 pt)
            let innerStartX = outerMargin + flankW
            let innerEndX = w - outerMargin - flankW
            let innerWidth = innerEndX - innerStartX
            let sideBlockW = round((enUnit * 2.0 + hGap) * 3.0) / 3.0
            let spaceW = max(90.0, innerWidth - sideBlockW * 2.0 - hGap * 2.0)

            if layerIndex < keyLayers.count {
                let globeCenterX = (w >= 450.0) ? 37.8 : ((outerMargin + flankW) * 0.54)
                let hitW: CGFloat = 44.0
                keyLayers[layerIndex].frame = CGRect(x: round((globeCenterX - hitW * 0.5) * 3.0) / 3.0, y: y, width: hitW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
            layoutRow4CoreFourKeys(
                hasEmojiKey: hasEmojiKey,
                innerStartX: innerStartX,
                innerEndX: innerEndX,
                sideBlockW: sideBlockW,
                spaceW: spaceW,
                hGap: hGap,
                y: y,
                keyHeight: keyHeight,
                layerIndex: &layerIndex
            )
            if layerIndex < keyLayers.count {
                let micCenterX = (w >= 450.0) ? (w - 38.3) : (w - (outerMargin + flankW) * 0.54)
                let hitW: CGFloat = 44.0
                keyLayers[layerIndex].frame = CGRect(x: round((micCenterX - hitW * 0.5) * 3.0) / 3.0, y: y, width: hitW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
        }
    }

    private func layoutRow4CoreFourKeys(
        hasEmojiKey: Bool,
        innerStartX: CGFloat,
        innerEndX: CGFloat,
        sideBlockW: CGFloat,
        spaceW: CGFloat,
        hGap: CGFloat,
        y: CGFloat,
        keyHeight: CGFloat,
        layerIndex: inout Int
    ) {
        if hasEmojiKey {
            let smallW = round(((sideBlockW - hGap) * 0.5) * 3.0) / 3.0
            if layerIndex < keyLayers.count {
                keyLayers[layerIndex].frame = CGRect(x: innerStartX, y: y, width: smallW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
            if layerIndex < keyLayers.count {
                let ex = round((innerStartX + smallW + hGap) * 3.0) / 3.0
                keyLayers[layerIndex].frame = CGRect(x: ex, y: y, width: innerStartX + sideBlockW - ex, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
        } else {
            if layerIndex < keyLayers.count {
                keyLayers[layerIndex].frame = CGRect(x: innerStartX, y: y, width: sideBlockW, height: keyHeight)
                keyLayers[layerIndex].layoutSublayers()
                layerIndex += 1
            }
        }

        let spaceX = round((innerStartX + sideBlockW + hGap) * 3.0) / 3.0
        if layerIndex < keyLayers.count {
            keyLayers[layerIndex].frame = CGRect(x: spaceX, y: y, width: spaceW, height: keyHeight)
            keyLayers[layerIndex].layoutSublayers()
            layerIndex += 1
        }

        let returnX = round((spaceX + spaceW + hGap) * 3.0) / 3.0
        if layerIndex < keyLayers.count {
            keyLayers[layerIndex].frame = CGRect(x: returnX, y: y, width: max(44.0, innerEndX - returnX), height: keyHeight)
            keyLayers[layerIndex].layoutSublayers()
            layerIndex += 1
        }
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
        keyAreaFrame
    }

    public func touchRouterDidActivateKey(_ layer: ViskKeycapLayer?) {}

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

    public func touchRouterDidMoveCursor(byCharacterOffset offset: Int) {
        delegate?.keyboardViewDidMoveCursor(byCharacterOffset: offset)
    }

    public func touchRouterDidRequestToggleLanguage() {
        let next = language.toggled
        setLanguage(next)
        delegate?.keyboardViewDidSwitchLanguage(next)
    }

    public func touchRouterDidCommitKey(_ spec: KeySpec, accentOverride: String?) {
        switch spec.kind {
        case .character(let defaultChar):
            let text = accentOverride ?? defaultChar
            delegate?.keyboardViewDidInsertText(text)
            if shiftState == .upper {
                setShiftState(.lower)
            }

        case .shift:
            let now = CFAbsoluteTimeGetCurrent()
            if shiftState == .capsLock {
                setShiftState(.lower)
            } else if shiftState == .upper && (now - lastShiftTapTime) < 0.35 {
                setShiftState(.capsLock)
            } else {
                setShiftState(shiftState == .lower ? .upper : .lower)
            }
            lastShiftTapTime = now

        case .backspace:
            break

        case .modeSwitch(let targetPage, _):
            setPage(targetPage)

        case .emojiSwitch:
            setPage(page == .emoji ? .letters : .emoji)

        case .globe:
            delegate?.keyboardViewDidPressGlobe()

        case .dictationMic:
            delegate?.keyboardViewDidRequestStartDictation()

        case .space:
            delegate?.keyboardViewDidPressSpace()
            if page != .letters {
                setPage(.letters)
            }

        case .primaryAction:
            delegate?.keyboardViewDidPressPrimaryAction()
        }
    }

    public func touchRouterDidTriggerBackspace(deleteWord: Bool) {
        delegate?.keyboardViewDidDeleteBackward(deleteWord: deleteWord)
    }

    public func touchRouterPlayKeyClickAndHaptic(isModifier: Bool) {
        if keyClicksEnabled {
            UIDevice.current.playInputClick()
        }
        if hapticsEnabled {
            if isModifier {
                lightImpact.impactOccurred(intensity: 0.72)
                lightImpact.prepare()
            } else {
                softImpact.impactOccurred(intensity: 0.58)
                softImpact.prepare()
            }
        }
    }

    public func touchRouterPlaySelectionTick() {
        if hapticsEnabled {
            selectionFeedback.selectionChanged()
            selectionFeedback.prepare()
        }
    }

    public func touchRouterPlayLightImpact() {
        if hapticsEnabled {
            lightImpact.impactOccurred(intensity: 0.85)
            lightImpact.prepare()
        }
    }

    public func touchRouterShouldSuppressDictationHaptics() -> Bool {
        whisperModeEnabled
    }
}

// MARK: - ViskTopBarDelegate

extension ViskKeyboardView: ViskTopBarDelegate {
    public func topBarDidTapSuggestion(_ text: String) {
        touchRouterPlayKeyClickAndHaptic(isModifier: false)
        delegate?.keyboardViewDidTapSuggestion(text)
    }

    public func topBarDidTapCancelDictation() {
        if !whisperModeEnabled {
            touchRouterPlayKeyClickAndHaptic(isModifier: true)
        }
        delegate?.keyboardViewDidRequestCancelDictation()
    }

    public func topBarDidTapFinishDictation() {
        if !whisperModeEnabled {
            touchRouterPlayLightImpact()
        }
        delegate?.keyboardViewDidRequestFinishDictation()
    }

    public func topBarDidTapToggleRaw() {
        touchRouterPlayKeyClickAndHaptic(isModifier: true)
        delegate?.keyboardViewDidRequestToggleRaw()
    }

    public func topBarDidTapUndoDictation() {
        touchRouterPlayKeyClickAndHaptic(isModifier: true)
        delegate?.keyboardViewDidRequestUndoDictation()
    }

    public func topBarDidTapDismissError() {
        setTopBarMode(.idle(predictions: suggestions))
    }
}
