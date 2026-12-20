import UIKit

/// Ground-Truth Stock iOS 27.1 Color & Material Specification (deconvolved over #000000 & #FFFFFF).
public struct ViskKeyboardTheme: Sendable {
    public let isDark: Bool

    // Visk Signature Accent (ONLY used while actively dictating!)
    public static let viskAmber = UIColor(red: 1.00, green: 0.690, blue: 0.180, alpha: 1.0) // #FFB02E
    public static let viskCoral = UIColor(red: 1.00, green: 0.369, blue: 0.271, alpha: 1.0) // #FF5E45
    public static let stockSystemBlue = UIColor(red: 0.0, green: 0.478, blue: 1.0, alpha: 1.0) // #007AFF

    // Outer Dock Backdrop (Pure neutral gray dark #202020 over black; cool pale #E2E3E8 light over white)
    public let dockGlassTint: UIColor
    public let dockFallbackBackground: UIColor

    // Unified Keycap Fill — ZERO modifier contrast, ZERO shift-active inversion!
    public let keyFill: UIColor
    public let keyFillPressed: UIColor

    // Primary Action Blue (.send, .search, .done, .go) — flat opaque #007AFF
    public let actionTintedFill: UIColor
    public let actionTintedFillPressed: UIColor
    public let actionTintedGlyph: UIColor

    // Glyphs & Badges
    public let primaryGlyphColor: UIColor
    public let spaceLanguageBadgeColor: UIColor
    public let bareFlankGlyphColor: UIColor

    // Flat Borderless 50 pt Predictive Bar
    public let predictiveTextColor: UIColor
    public let predictiveDividerColor: UIColor

    // Popout & Accent Picker
    public let popoutFill: UIColor
    public let popoutBorder: UIColor
    public let popoutShadowOpacity: Float

    // Waveform inactive dot (active dictation state only)
    public let ledInactiveDot: UIColor

    public static func make(isDark: Bool) -> ViskKeyboardTheme {
        if isDark {
            return ViskKeyboardTheme(
                isDark: true,
                // Pure neutral gray RGB(32,32,32) over #000000 -> white 0.138 @ 0.91 (ZERO blue/navy cast!)
                dockGlassTint: UIColor(white: 0.138, alpha: 0.91),
                dockFallbackBackground: UIColor(white: 0.125, alpha: 0.94),
                // Unified keycap fill RGB(68,68,68) over #202020 -> white 1.0 @ 0.165
                keyFill: UIColor(white: 1.0, alpha: 0.165),
                keyFillPressed: UIColor(white: 1.0, alpha: 0.30),
                actionTintedFill: stockSystemBlue,
                actionTintedFillPressed: stockSystemBlue.withAlphaComponent(0.76),
                actionTintedGlyph: .white,
                primaryGlyphColor: .white,
                // Subtle bottom-right DA / EN badge: RGB(124,124,124) over #444444
                spaceLanguageBadgeColor: UIColor(white: 1.0, alpha: 0.35),
                // Bare stock globe & mic glyphs: pure white in Dark Mode
                bareFlankGlyphColor: .white,
                // Predictive bar: RGB(181,181,181) text + RGB(59,59,61) 1x24pt dividers
                predictiveTextColor: UIColor(white: 1.0, alpha: 0.67),
                predictiveDividerColor: UIColor(white: 1.0, alpha: 0.12),
                popoutFill: UIColor(white: 0.267, alpha: 1.0), // #444444
                popoutBorder: UIColor(white: 1.0, alpha: 0.10),
                popoutShadowOpacity: 0.32,
                ledInactiveDot: UIColor(white: 1.0, alpha: 0.13)
            )
        } else {
            return ViskKeyboardTheme(
                isDark: false,
                // Cool pale gray RGB(226,227,232) over #FFFFFF -> #DDE0E4 @ 0.87
                dockGlassTint: UIColor(red: 0.868, green: 0.877, blue: 0.895, alpha: 0.87),
                dockFallbackBackground: UIColor(red: 0.886, green: 0.890, blue: 0.910, alpha: 0.96),
                // Unified pure white keycap fill RGB(255,255,255) over light dock
                keyFill: UIColor(white: 1.0, alpha: 0.92),
                keyFillPressed: UIColor(red: 0.82, green: 0.835, blue: 0.86, alpha: 0.96),
                actionTintedFill: stockSystemBlue,
                actionTintedFillPressed: stockSystemBlue.withAlphaComponent(0.78),
                actionTintedGlyph: .white,
                primaryGlyphColor: .black,
                // Subtle bottom-right DA / EN badge: RGB(204,204,204) over #FFFFFF
                spaceLanguageBadgeColor: UIColor(white: 0.0, alpha: 0.20),
                // Bare stock globe & mic glyphs: RGB(113,114,116) #717274 in Light Mode
                bareFlankGlyphColor: UIColor(red: 0.443, green: 0.447, blue: 0.455, alpha: 1.0),
                // Predictive bar: RGB(54,55,60) #36373C text + RGB(208,209,215) 1x24pt dividers
                predictiveTextColor: UIColor(red: 0.212, green: 0.216, blue: 0.235, alpha: 1.0),
                predictiveDividerColor: UIColor(white: 0.0, alpha: 0.08),
                popoutFill: .white,
                popoutBorder: UIColor(white: 0.0, alpha: 0.08),
                popoutShadowOpacity: 0.16,
                ledInactiveDot: UIColor(white: 0.0, alpha: 0.12)
            )
        }
    }
}
