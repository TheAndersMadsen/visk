import UIKit
import QuartzCore

/// 100% Pure CALayer Stock iOS 27.1 Keycap:
/// - ZERO borders, ZERO specular rims, ZERO drop shadows
/// - Adaptive continuous corner radius (10.0 pt compact, 12.5 pt regular/unfolded Duo)
/// - Unified matte translucent fill across letters & modifiers (including Shift-Active & Unfolded Landscape [🌐]/[🎙] keycaps!)
/// - Flat opaque #007AFF for tinted primary action keys
/// - Optional bare glyph mode for Folded Portrait / Folded Landscape / Unfolded Portrait Globe & Mic
public final class ViskKeycapLayer: CALayer {
    public static let defaultCornerRadius: CGFloat = 10.0

    public private(set) var spec: KeySpec
    public var isPressed: Bool = false {
        didSet {
            guard oldValue != isPressed else { return }
            updateAppearance()
        }
    }
    public var isActionTinted: Bool = false {
        didSet {
            guard oldValue != isActionTinted else { return }
            updateAppearance()
        }
    }
    public var isActionMediumWeight: Bool = false
    /// Return key with `enablesReturnKeyAutomatically` in an empty field: gray and dimmed, like stock.
    public var isDisabledLook: Bool = false {
        didSet {
            guard oldValue != isDisabledLook else { return }
            updateAppearance()
        }
    }
    public var isDictatingHighlight: Bool = false {
        didSet {
            guard oldValue != isDictatingHighlight else { return }
            updateAppearance()
        }
    }
    public var isTrackpadDimmed: Bool = false {
        didSet {
            guard oldValue != isTrackpadDimmed else { return }
            let alpha: Float = isTrackpadDimmed ? 0.15 : 1.0
            CATransaction.begin()
            CATransaction.setAnimationDuration(0.14)
            textLayer.opacity = alpha
            symbolLayer.opacity = alpha
            spaceBadgeLayer.opacity = alpha
            CATransaction.commit()
        }
    }

    private var theme: ViskKeyboardTheme
    private var isUppercaseLetter: Bool = false
    private var isDenseDanish: Bool = false
    private var isNumberOrSymbolPage: Bool = false
    private var isEmojiPage: Bool = false
    private var spaceBadgeCode: String = ""
    private var keyCornerRadius: CGFloat = ViskKeycapLayer.defaultCornerRadius
    private var letterFontLower: CGFloat = 25.0
    private var letterFontUpper: CGFloat = 21.5
    private var bareFlankIconSize: CGFloat = 22.0

    private let surfaceLayer = CALayer()
    private let textLayer = CATextLayer()
    private let symbolLayer = CALayer()
    private let spaceBadgeLayer = CATextLayer()

    private var cachedSymbolKey: String?

    public init(spec: KeySpec, theme: ViskKeyboardTheme, scale: CGFloat) {
        self.spec = spec
        self.theme = theme
        super.init()
        self.contentsScale = scale
        setupLayers(scale: scale)
        updateAppearance()
    }

    public required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    private func setupLayers(scale: CGFloat) {
        masksToBounds = false
        shadowOpacity = 0.0 // Stock iOS 27.1: ZERO drop shadow!

        surfaceLayer.cornerRadius = keyCornerRadius
        surfaceLayer.cornerCurve = .continuous
        surfaceLayer.masksToBounds = true
        surfaceLayer.borderWidth = 0.0 // Stock iOS 27.1: ZERO border / specular rim!
        surfaceLayer.contentsScale = scale
        addSublayer(surfaceLayer)

        textLayer.alignmentMode = .center
        textLayer.truncationMode = .none
        textLayer.contentsScale = scale
        surfaceLayer.addSublayer(textLayer)

        symbolLayer.contentsGravity = .center
        symbolLayer.contentsScale = scale
        surfaceLayer.addSublayer(symbolLayer)

        spaceBadgeLayer.alignmentMode = .right
        spaceBadgeLayer.truncationMode = .none
        spaceBadgeLayer.contentsScale = scale
        spaceBadgeLayer.isHidden = true
        surfaceLayer.addSublayer(spaceBadgeLayer)
    }

    public func configure(
        spec: KeySpec,
        theme: ViskKeyboardTheme,
        metrics: ViskKeyboardMetrics,
        isUppercaseLetter: Bool,
        isActionTinted: Bool,
        isActionMediumWeight: Bool,
        isDenseDanish: Bool,
        isNumberOrSymbolPage: Bool,
        isEmojiPage: Bool,
        spaceBadgeCode: String,
        isDictatingHighlight: Bool,
        scale: CGFloat
    ) {
        self.spec = spec
        self.theme = theme
        self.keyCornerRadius = metrics.cornerRadius
        self.letterFontLower = isDenseDanish ? metrics.lowerFontDA : metrics.lowerFontEN
        self.letterFontUpper = isDenseDanish ? metrics.upperFontDA : metrics.upperFontEN
        self.bareFlankIconSize = metrics.bareFlankIconSize
        self.isUppercaseLetter = isUppercaseLetter
        self.isActionTinted = isActionTinted
        self.isActionMediumWeight = isActionMediumWeight
        self.isDenseDanish = isDenseDanish
        self.isNumberOrSymbolPage = isNumberOrSymbolPage
        self.isEmojiPage = isEmojiPage
        self.spaceBadgeCode = spaceBadgeCode
        self.isDictatingHighlight = isDictatingHighlight
        self.contentsScale = scale

        surfaceLayer.cornerRadius = metrics.cornerRadius
        surfaceLayer.contentsScale = scale
        textLayer.contentsScale = scale
        symbolLayer.contentsScale = scale
        spaceBadgeLayer.contentsScale = scale

        updateAppearance()
        layoutSublayers()
    }

    public override func layoutSublayers() {
        super.layoutSublayers()
        CATransaction.begin()
        CATransaction.setDisableActions(true)

        surfaceLayer.frame = bounds
        surfaceLayer.cornerRadius = keyCornerRadius
        symbolLayer.frame = bounds

        // Re-check font sizing for narrow vs wide 123 / ABC keys once frame width is known
        if case .modeSwitch = spec.kind, spec.sfSymbol == nil {
            updateTextAttribution()
        }

        if let attr = textLayer.string as? NSAttributedString, !textLayer.isHidden {
            let textSize = attr.size()
            let opticalDY = opticalTextYOffset()
            let y = floor((bounds.height - textSize.height) * 0.5 + opticalDY)
            textLayer.frame = CGRect(x: 0, y: y, width: bounds.width, height: ceil(textSize.height) + 2)
        }

        if spec.kind == .space && !spaceBadgeCode.isEmpty {
            let badgeW: CGFloat = 28.0
            let badgeH: CGFloat = 15.0
            spaceBadgeLayer.frame = CGRect(
                x: bounds.width - badgeW - 6.0,
                y: bounds.height - badgeH - 4.0,
                width: badgeW,
                height: badgeH
            )
        }

        CATransaction.commit()
    }

    private func updateAppearance() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)

        shadowOpacity = 0.0

        if spec.isBareGlyph {
            surfaceLayer.backgroundColor = UIColor.clear.cgColor
            let baseColor: UIColor
            if spec.kind == .dictationMic && isDictatingHighlight {
                baseColor = ViskKeyboardTheme.viskAmber
            } else {
                baseColor = theme.bareFlankGlyphColor
            }
            let glyphColor = isPressed ? baseColor.withAlphaComponent(0.45) : baseColor
            textLayer.isHidden = true
            spaceBadgeLayer.isHidden = true
            symbolLayer.isHidden = false
            if let symbolName = spec.sfSymbol {
                updateSymbolImage(name: symbolName, tintColor: glyphColor)
            }
            CATransaction.commit()
            return
        }

        // Unified flat stock iOS 27.1 keycap fill (letters, Shift, Shift-Active, Backspace, 123, Emoji, Space, Return, Unfolded [🌐]/[🎙])
        let fillColor: UIColor
        let glyphColor: UIColor

        if spec.kind == .primaryAction && isDisabledLook {
            fillColor = theme.keyFill
            glyphColor = theme.primaryGlyphColor.withAlphaComponent(0.3)
        } else if spec.kind == .primaryAction && isActionTinted {
            fillColor = isPressed ? theme.actionTintedFillPressed : theme.actionTintedFill
            glyphColor = theme.actionTintedGlyph
        } else if spec.kind == .dictationMic && isDictatingHighlight {
            fillColor = isPressed ? theme.keyFillPressed : theme.keyFill
            glyphColor = ViskKeyboardTheme.viskAmber
        } else {
            fillColor = isPressed ? theme.keyFillPressed : theme.keyFill
            glyphColor = theme.primaryGlyphColor
        }

        surfaceLayer.backgroundColor = fillColor.cgColor

        if spec.kind == .space {
            textLayer.isHidden = true
            symbolLayer.isHidden = true
            if !spaceBadgeCode.isEmpty {
                spaceBadgeLayer.isHidden = false
                let badgeFont = condensedSpaceBadgeFont()
                spaceBadgeLayer.string = NSAttributedString(
                    string: spaceBadgeCode,
                    attributes: [
                        .font: badgeFont,
                        .foregroundColor: theme.spaceLanguageBadgeColor
                    ]
                )
            } else {
                spaceBadgeLayer.isHidden = true
            }
        } else if let symbolName = spec.sfSymbol {
            textLayer.isHidden = true
            spaceBadgeLayer.isHidden = true
            symbolLayer.isHidden = false
            let resolvedSymbol = (spec.kind == .emojiSwitch && theme.isDark) ? "face.smiling.inverse" : symbolName
            updateSymbolImage(name: resolvedSymbol, tintColor: glyphColor)
        } else {
            symbolLayer.isHidden = true
            spaceBadgeLayer.isHidden = true
            textLayer.isHidden = false
            updateTextAttribution(glyphColor: glyphColor)
        }

        CATransaction.commit()
    }

    private func updateTextAttribution(glyphColor: UIColor? = nil) {
        let color = glyphColor ?? ((spec.kind == .primaryAction && isActionTinted) ? theme.actionTintedGlyph : theme.primaryGlyphColor)
        let attributed = NSAttributedString(
            string: spec.displayLabel,
            attributes: [
                .font: fontForSpec(),
                .foregroundColor: color
            ]
        )
        textLayer.string = attributed
    }

    private func condensedSpaceBadgeFont() -> UIFont {
        let base = UIFont.systemFont(ofSize: 13.5, weight: .regular)
        if let condensedDesc = base.fontDescriptor.withDesign(.default)?.withSymbolicTraits(.traitCondensed) {
            return UIFont(descriptor: condensedDesc, size: 13.5)
        }
        return UIFont.systemFont(ofSize: 12.5, weight: .regular)
    }

    private func fontForSpec() -> UIFont {
        switch spec.kind {
        case .character(let ch):
            if isEmojiPage {
                return UIFont.systemFont(ofSize: 23.0, weight: .regular)
            }
            if ch == "kr" {
                return UIFont.systemFont(ofSize: max(20.0, letterFontUpper + 0.5), weight: .regular)
            }
            if ch.count > 2 {
                return UIFont.systemFont(ofSize: 17.0, weight: .regular)
            }
            if isNumberOrSymbolPage {
                if ch == "." || ch == "," {
                    return UIFont.systemFont(ofSize: 27.0, weight: .regular)
                }
                return UIFont.systemFont(ofSize: max(21.5, letterFontUpper), weight: .regular)
            }
            return UIFont.systemFont(ofSize: isUppercaseLetter ? letterFontUpper : letterFontLower, weight: .regular)
        case .modeSwitch(_, let label):
            if label == "#+=" {
                return UIFont.systemFont(ofSize: 15.0, weight: .regular)
            }
            let isNarrow = bounds.width > 0 && bounds.width < 56.0
            return UIFont.systemFont(ofSize: isNarrow ? 14.5 : 19.0, weight: .regular)
        default:
            return UIFont.systemFont(ofSize: 16.0, weight: .regular)
        }
    }

    private func opticalTextYOffset() -> CGFloat {
        switch spec.kind {
        case .character(let ch):
            if isEmojiPage { return 0.0 }
            if ch == "kr" { return -1.0 }
            if ch.count > 2 { return 0.0 }
            if isNumberOrSymbolPage { return -0.5 }
            if isUppercaseLetter { return -0.5 }
            return -1.5
        case .modeSwitch:
            return -0.5
        default:
            return 0.0
        }
    }

    private func symbolSpec() -> (pointSize: CGFloat, weight: UIImage.SymbolWeight, dy: CGFloat) {
        let isWideKeycap = (keyCornerRadius >= 12.0)
        switch spec.kind {
        case .primaryAction:
            let weight: UIImage.SymbolWeight = isActionMediumWeight ? .medium : .regular
            let dy: CGFloat = isActionTinted ? -0.5 : -0.3
            return (isWideKeycap ? 20.5 : 19.0, weight, dy)
        case .shift, .backspace:
            return (isWideKeycap ? 20.5 : 19.0, .regular, -0.4)
        case .emojiSwitch:
            return (isWideKeycap ? 21.0 : 20.0, .regular, -0.3)
        case .globe:
            if spec.isBareGlyph {
                return (bareFlankIconSize + 0.5, .light, 0.0)
            }
            return (20.5, .regular, -0.2)
        case .dictationMic:
            if spec.isBareGlyph {
                return (bareFlankIconSize, .regular, -0.7)
            }
            return (20.5, .regular, -0.3)
        default:
            return (19.0, .regular, 0.0)
        }
    }

    private func updateSymbolImage(name: String, tintColor: UIColor) {
        let s = symbolSpec()
        var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
        tintColor.getRed(&r, green: &g, blue: &b, alpha: &a)
        let key = "\(name)_\(Int(s.pointSize * 10))_\(s.weight.rawValue)_\(Int(r*255))_\(Int(g*255))_\(Int(b*255))_\(Int(a*255))"
        if cachedSymbolKey == key && symbolLayer.contents != nil {
            return
        }
        cachedSymbolKey = key

        let config = UIImage.SymbolConfiguration(pointSize: s.pointSize, weight: s.weight)
        let traits = UITraitCollection(userInterfaceStyle: theme.isDark ? .dark : .light)
        guard let symbol = UIImage(systemName: name, compatibleWith: traits)?
            .applyingSymbolConfiguration(config)?
            .withTintColor(tintColor, renderingMode: .alwaysOriginal) else {
            return
        }

        let format = UIGraphicsImageRendererFormat()
        format.scale = max(2.0, contentsScale)
        format.opaque = false
        let canvasSize = CGSize(width: ceil(symbol.size.width + 4), height: ceil(symbol.size.height + 4))
        let renderer = UIGraphicsImageRenderer(size: canvasSize, format: format)
        let rendered = renderer.image { _ in
            let drawOrigin = CGPoint(
                x: (canvasSize.width - symbol.size.width) * 0.5,
                y: (canvasSize.height - symbol.size.height) * 0.5 + s.dy
            )
            symbol.draw(in: CGRect(origin: drawOrigin, size: symbol.size))
        }
        symbolLayer.contents = rendered.cgImage
        symbolLayer.contentsScale = format.scale
    }
}
