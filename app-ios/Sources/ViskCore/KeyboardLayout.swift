import UIKit

public enum KeyboardPage: Equatable, Sendable {
    case letters
    case numbers
    case symbols
    case emoji
}

public enum ShiftState: Equatable, Sendable {
    case lower
    case upper
    case capsLock
}

public enum KeyKind: Equatable, Sendable {
    case character(String)
    case shift
    case backspace
    case modeSwitch(KeyboardPage, label: String)
    case emojiSwitch
    case globe
    case dictationMic
    case space
    case primaryAction
}

public struct KeySpec: Equatable, Sendable {
    public let id: String
    public let kind: KeyKind
    public let displayLabel: String
    public let sfSymbol: String?
    public let isBareGlyph: Bool
    public let accents: [String]

    public init(
        id: String,
        kind: KeyKind,
        displayLabel: String = "",
        sfSymbol: String? = nil,
        isBareGlyph: Bool = false,
        accents: [String] = []
    ) {
        self.id = id
        self.kind = kind
        self.displayLabel = displayLabel
        self.sfSymbol = sfSymbol
        self.isBareGlyph = isBareGlyph
        self.accents = accents
    }
}

public enum KeyRowLayoutKind: Equatable, Sendable {
    case uniformLetters(insetHalfPitch: Bool)
    case row3Letters(isDanish11: Bool)
    case row3Symbols
    /// Bottom row. `centerKeyCount` = keys between the 123/emoji block and Return (space and/or extras like `@` `.` `/`).
    case row4Stock(hasEmojiKey: Bool, hasGlobe: Bool, hasMic: Bool, hasSpace: Bool, centerKeyCount: Int, style: ViskKeyboardMetrics.Row4Style)
}

public struct KeyRowSpec: Equatable, Sendable {
    public let layoutKind: KeyRowLayoutKind
    public let keys: [KeySpec]

    public init(layoutKind: KeyRowLayoutKind, keys: [KeySpec]) {
        self.layoutKind = layoutKind
        self.keys = keys
    }
}

// MARK: - Responsive Multi-Mode Metrics (All iPhone Duo Poses + Standard iPhones)

public enum ViskKeyboardLayoutMode: Equatable, Sendable {
    case compactPortrait      // Standard iPhone (320-440 pt), Folded Portrait (466 pt), Split View (475 pt)
    case compactLandscape     // Folded Landscape (678x466 pt, vSizeClass == .compact)
    case regularPortrait      // Unfolded Portrait (669x951 pt, regular x regular, w < 720 pt)
    case regularWide          // Unfolded Landscape (800 pt extension view or 951 pt Studio screen, w >= 720 pt)
}

public struct ViskKeyboardMetrics: Equatable, Sendable {
    public enum Row4Style: Equatable, Sendable {
        case insetWithFlankingGlyphs(flankWidth: CGFloat) // Folded Portrait / Split View / Standard iPhone
        case flushWithFlankingGlyphs                      // Folded Landscape (Row 4 flush; large bare globe & mic in flanks)
        case insetWithBottomChinGlyphs                    // Unfolded Portrait (Row 4 inset above 80 pt chin with bare globe & mic)
        case sixKeycapsFlush                              // Unfolded Landscape (IMG_0119): [123][🌐][😀][Space][🎙][↩] ALL keycaps flush!
    }

    public let mode: ViskKeyboardLayoutMode
    public let totalHeight: CGFloat
    public let topBarHeight: CGFloat
    public let keyHeight: CGFloat
    public let rowSpacing: CGFloat
    public let horizontalGap: CGFloat
    public let sideMargin: CGFloat
    public let cornerRadius: CGFloat
    public let bottomChinHeight: CGFloat
    public let row4Style: Row4Style
    public let lowerFontEN: CGFloat
    public let upperFontEN: CGFloat
    public let lowerFontDA: CGFloat
    public let upperFontDA: CGFloat
    public let bareFlankIconSize: CGFloat

    public init(
        mode: ViskKeyboardLayoutMode,
        totalHeight: CGFloat,
        topBarHeight: CGFloat,
        keyHeight: CGFloat,
        rowSpacing: CGFloat,
        horizontalGap: CGFloat,
        sideMargin: CGFloat,
        cornerRadius: CGFloat,
        bottomChinHeight: CGFloat,
        row4Style: Row4Style,
        lowerFontEN: CGFloat,
        upperFontEN: CGFloat,
        lowerFontDA: CGFloat,
        upperFontDA: CGFloat,
        bareFlankIconSize: CGFloat
    ) {
        self.mode = mode
        self.totalHeight = totalHeight
        self.topBarHeight = topBarHeight
        self.keyHeight = keyHeight
        self.rowSpacing = rowSpacing
        self.horizontalGap = horizontalGap
        self.sideMargin = sideMargin
        self.cornerRadius = cornerRadius
        self.bottomChinHeight = bottomChinHeight
        self.row4Style = row4Style
        self.lowerFontEN = lowerFontEN
        self.upperFontEN = upperFontEN
        self.lowerFontDA = lowerFontDA
        self.upperFontDA = upperFontDA
        self.bareFlankIconSize = bareFlankIconSize
    }

    public static func resolve(
        width: CGFloat,
        horizontalSizeClass: UIUserInterfaceSizeClass,
        verticalSizeClass: UIUserInterfaceSizeClass,
        isHostedInExtension: Bool
    ) -> ViskKeyboardMetrics {
        let safeW = max(320.0, width)

        // 1. Wide Unfolded Landscape (800 pt extension view inside 951 pt glass sheet, OR 951 pt full Studio preview — IMG_0119!)
        if safeW >= 720.0 {
            let sideMargin: CGFloat = isHostedInExtension
                ? max(10.0, (safeW - 780.8) * 0.5)
                : max(16.0, (safeW - 780.8) * 0.5)
            let bottomChin: CGFloat = isHostedInExtension ? 16.0 : 20.0
            let keyH: CGFloat = 42.3
            let vGap: CGFloat = 13.3
            return ViskKeyboardMetrics(
                mode: .regularWide,
                totalHeight: round(50.0 + keyH * 4.0 + vGap * 3.0 + bottomChin), // ~275-279 pt (IMG_0119 = 278 pt!)
                topBarHeight: 50.0,
                keyHeight: keyH,
                rowSpacing: vGap,
                horizontalGap: 10.0,
                sideMargin: sideMargin,
                cornerRadius: 12.5,
                bottomChinHeight: bottomChin,
                row4Style: .sixKeycapsFlush,
                lowerFontEN: 29.0,
                upperFontEN: 25.0,
                lowerFontDA: 28.0,
                upperFontDA: 24.0,
                bareFlankIconSize: 20.0
            )
        }

        // 2. Folded Landscape (678x466 pt, compact vertical height)
        if verticalSizeClass == .compact || (horizontalSizeClass == .compact && safeW >= 540.0) {
            let sideMargin: CGFloat = isHostedInExtension
                ? max(10.0, (safeW - 518.0) * 0.5)
                : max(56.0, (safeW - 518.0) * 0.5)
            let bottomChin: CGFloat = isHostedInExtension ? 12.0 : 20.0
            let keyH: CGFloat = 33.3
            let vGap: CGFloat = 9.0
            let r4Style: Row4Style = sideMargin >= 52.0 ? .flushWithFlankingGlyphs : .sixKeycapsFlush
            return ViskKeyboardMetrics(
                mode: .compactLandscape,
                totalHeight: round(50.0 + keyH * 4.0 + vGap * 3.0 + bottomChin), // ~222-230 pt (Stock = 230 pt!)
                topBarHeight: 50.0,
                keyHeight: keyH,
                rowSpacing: vGap,
                horizontalGap: 7.0,
                sideMargin: sideMargin,
                cornerRadius: 10.0,
                bottomChinHeight: bottomChin,
                row4Style: r4Style,
                lowerFontEN: 25.0,
                upperFontEN: 21.5,
                lowerFontDA: 24.5,
                upperFontDA: 21.0,
                bareFlankIconSize: 27.0
            )
        }

        // 3. Unfolded Portrait (669x951 pt, regular x regular, 560 <= width < 720)
        if horizontalSizeClass == .regular || safeW >= 560.0 {
            let sideMargin: CGFloat = 5.5
            let bottomChin: CGFloat = isHostedInExtension ? 62.0 : 80.0
            let keyH: CGFloat = 42.5
            let vGap: CGFloat = 14.0
            return ViskKeyboardMetrics(
                mode: .regularPortrait,
                totalHeight: round(50.0 + keyH * 4.0 + vGap * 3.0 + bottomChin), // ~324-342 pt (Stock = 342 pt!)
                topBarHeight: 50.0,
                keyHeight: keyH,
                rowSpacing: vGap,
                horizontalGap: 9.0,
                sideMargin: sideMargin,
                cornerRadius: 12.5,
                bottomChinHeight: bottomChin,
                row4Style: .insetWithBottomChinGlyphs,
                lowerFontEN: 28.0,
                upperFontEN: 24.0,
                lowerFontDA: 27.0,
                upperFontDA: 23.0,
                bareFlankIconSize: 23.0
            )
        }

        // 4. Compact Portrait / Folded Portrait (466 pt) / Split View (475 pt) / Standard iPhone (375-430 pt) / Narrow (320 pt)
        let isUltraNarrow = safeW < 360.0
        let isStandardPhone = safeW < 430.0
        let sideMargin: CGFloat = safeW >= 450.0 ? 17.67 : (isUltraNarrow ? 3.5 : 3.5)
        let hGap: CGFloat = isUltraNarrow ? 4.0 : (isStandardPhone ? 5.0 : 6.0)
        let keyH: CGFloat = isStandardPhone ? 40.0 : 41.67
        let vGap: CGFloat = 11.0
        let bottomChin: CGFloat = isHostedInExtension ? 6.0 : (isStandardPhone ? 28.0 : 39.0)
        let flankW: CGFloat = isUltraNarrow ? 34.0 : (isStandardPhone ? 40.0 : 48.0)
        return ViskKeyboardMetrics(
            mode: .compactPortrait,
            totalHeight: round(50.0 + keyH * 4.0 + vGap * 3.0 + bottomChin), // 256 pt ext / 289 pt Studio Folded Portrait
            topBarHeight: 50.0,
            keyHeight: keyH,
            rowSpacing: vGap,
            horizontalGap: hGap,
            sideMargin: sideMargin,
            cornerRadius: 10.0,
            bottomChinHeight: bottomChin,
            row4Style: .insetWithFlankingGlyphs(flankWidth: flankW),
            lowerFontEN: isStandardPhone ? 24.0 : 26.0,
            upperFontEN: isStandardPhone ? 21.0 : 22.5,
            lowerFontDA: isStandardPhone ? 23.0 : 25.0,
            upperFontDA: isStandardPhone ? 20.0 : 21.5,
            bareFlankIconSize: 22.0
        )
    }
}

public struct ReturnKeyAppearance: Equatable, Sendable {
    public let symbolName: String
    public let isAccentTinted: Bool
    public let isMediumWeight: Bool
    public let accessibilityLabel: String

    public static func from(_ returnKeyType: UIReturnKeyType) -> ReturnKeyAppearance {
        switch returnKeyType {
        case .search, .google, .yahoo:
            return ReturnKeyAppearance(
                symbolName: "magnifyingglass",
                isAccentTinted: true,
                isMediumWeight: false,
                accessibilityLabel: "Search"
            )
        case .send:
            return ReturnKeyAppearance(
                symbolName: "arrow.up",
                isAccentTinted: true,
                isMediumWeight: true,
                accessibilityLabel: "Send"
            )
        case .done:
            return ReturnKeyAppearance(
                symbolName: "checkmark",
                isAccentTinted: true,
                isMediumWeight: true,
                accessibilityLabel: "Done"
            )
        case .go, .route, .join, .next, .continue:
            return ReturnKeyAppearance(
                symbolName: "arrow.right",
                isAccentTinted: true,
                isMediumWeight: true,
                accessibilityLabel: "Go"
            )
        default:
            return ReturnKeyAppearance(
                symbolName: "return",
                isAccentTinted: false,
                isMediumWeight: false,
                accessibilityLabel: "Return"
            )
        }
    }
}

public enum KeyboardLayoutEngine {
    /// Long-press alternates. The first entry is the key itself. Letter sets follow the stock Danish/English
    /// keyboards; symbol and currency sets come from KeyboardKit 9.9.2 (MIT, Daniel Saidi).
    public static let accentMap: [String: [String]] = [
        "a": ["a", "å", "æ", "ä", "á", "à", "â", "ã", "ā"],
        "e": ["e", "é", "è", "ê", "ë", "ē", "ė", "ę"],
        "o": ["o", "ø", "ö", "ó", "ò", "ô", "õ", "œ", "ō"],
        "u": ["u", "ü", "ú", "ù", "û", "ū"],
        "i": ["i", "í", "ì", "î", "ï", "ī", "į"],
        "n": ["n", "ñ", "ń", "ň"],
        "s": ["s", "ß", "ś", "š"],
        "c": ["c", "ç", "ć", "č"],
        "y": ["y", "ý", "ÿ"],
        "d": ["d", "ð", "ď"],
        "l": ["l", "ł", "ľ"],
        "z": ["z", "ž", "ź", "ż"],
        "g": ["g", "ğ"],
        "r": ["r", "ř"],
        "t": ["t", "þ", "ť"],
        "å": ["å", "à", "á", "â", "ä", "ã", "ā"],
        "æ": ["æ", "ä"],
        "ø": ["ø", "ö", "ó", "ò", "ô", "õ", "œ"],
        "0": ["0", "°"],
        "kr": ["kr", "€", "$", "£", "¥", "¢", "₩"],
        "$": ["$", "€", "£", "¥", "¢", "₩", "kr"],
        "€": ["€", "$", "£", "¥", "¢", "kr"],
        "-": ["-", "–", "—", "•"],
        "/": ["/", "\\"],
        "&": ["&", "§"],
        "\"": ["\"", "„", "“", "”", "«", "»"],
        "'": ["'", "’", "‘", "`"],
        "?": ["?", "¿"],
        "!": ["!", "¡"],
        ".": [".", "…"],
        "%": ["%", "‰"],
        "=": ["=", "≠", "≈"],
        ".com": [".com", ".dk", ".net", ".org", ".eu", ".io"]
    ]

    public static func accents(for base: String, uppercase: Bool) -> [String] {
        let lower = base.lowercased()
        guard let list = accentMap[lower] else { return [] }
        if !uppercase { return list }
        return list.map { item in
            // Only single letters change case (ß has no single uppercase form; ".com" and "kr" stay as they are).
            guard item.count == 1, item != "ß", item.first?.isLetter == true else { return item }
            return item.uppercased()
        }
    }

    public static func rows(
        language: KeyboardLanguage,
        page: KeyboardPage,
        shiftState: ShiftState,
        returnKeyType: UIReturnKeyType,
        keyboardType: UIKeyboardType = .default,
        showsGlobe: Bool = true,
        showsMic: Bool = true,
        row4Style: ViskKeyboardMetrics.Row4Style = .insetWithFlankingGlyphs(flankWidth: 48.0)
    ) -> [KeyRowSpec] {
        let isUpper = (shiftState != .lower)
        let bottom = BottomRowConfig(
            returnKeyType: returnKeyType,
            keyboardType: keyboardType,
            showsGlobe: showsGlobe,
            showsMic: showsMic,
            row4Style: row4Style
        )
        switch page {
        case .letters:
            return letterRows(language: language, isUpper: isUpper, shiftState: shiftState, bottom: bottom)
        case .numbers:
            return numberRows(language: language, bottom: bottom)
        case .symbols:
            return symbolRows(bottom: bottom)
        case .emoji:
            // The emoji panel draws its own grid; the rows underneath only keep the bottom row metrics sane.
            return letterRows(language: language, isUpper: false, shiftState: .lower, bottom: bottom)
        }
    }

    private struct BottomRowConfig {
        let returnKeyType: UIReturnKeyType
        let keyboardType: UIKeyboardType
        let showsGlobe: Bool
        /// False when iOS draws its own globe and mic next to the keyboard (then Visk's mic lives in the top bar).
        let showsMic: Bool
        let row4Style: ViskKeyboardMetrics.Row4Style
    }

    /// Extra keys next to the space bar, matching the stock layouts for each `UIKeyboardType`.
    private static func centerExtras(for keyboardType: UIKeyboardType) -> (hasSpace: Bool, extras: [String]) {
        switch keyboardType {
        case .emailAddress: return (true, ["@", "."])
        case .URL: return (false, [".", "/", ".com"])
        case .webSearch: return (true, ["."])
        case .twitter: return (true, ["@", "#"])
        default: return (true, [])
        }
    }

    private static func makeCharKey(_ raw: String, uppercase: Bool) -> KeySpec {
        let canChangeCase = raw.count == 1 && raw.first?.isLetter == true
        let label = (uppercase && canChangeCase) ? raw.uppercased() : raw
        return KeySpec(
            id: "char_\(raw)",
            kind: .character(label),
            displayLabel: label,
            sfSymbol: nil,
            isBareGlyph: false,
            accents: accents(for: raw, uppercase: uppercase)
        )
    }

    private static func shiftSymbol(for state: ShiftState) -> String {
        switch state {
        case .lower: return "shift"
        case .upper: return "shift.fill"
        case .capsLock: return "capslock.fill"
        }
    }

    private static func letterRows(
        language: KeyboardLanguage,
        isUpper: Bool,
        shiftState: ShiftState,
        bottom: BottomRowConfig
    ) -> [KeyRowSpec] {
        let isDA = (language == .danish)
        let row1Chars = isDA
            ? ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p", "å"]
            : ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"]
        let row2Chars = isDA
            ? ["a", "s", "d", "f", "g", "h", "j", "k", "l", "æ", "ø"]
            : ["a", "s", "d", "f", "g", "h", "j", "k", "l"]

        let row1 = KeyRowSpec(
            layoutKind: .uniformLetters(insetHalfPitch: false),
            keys: row1Chars.map { makeCharKey($0, uppercase: isUpper) }
        )
        let row2 = KeyRowSpec(
            layoutKind: .uniformLetters(insetHalfPitch: !isDA),
            keys: row2Chars.map { makeCharKey($0, uppercase: isUpper) }
        )

        let row3Letters = ["z", "x", "c", "v", "b", "n", "m"].map { makeCharKey($0, uppercase: isUpper) }
        let shiftKey = KeySpec(id: "shift", kind: .shift, sfSymbol: shiftSymbol(for: shiftState))
        let backspaceKey = KeySpec(id: "backspace", kind: .backspace, sfSymbol: "delete.left")
        let row3 = KeyRowSpec(
            layoutKind: .row3Letters(isDanish11: isDA),
            keys: [shiftKey] + row3Letters + [backspaceKey]
        )

        let extras = centerExtras(for: bottom.keyboardType)
        let row4 = bottomRow(
            modeTarget: .numbers,
            modeLabel: "123",
            includeEmoji: true,
            hasSpace: extras.hasSpace,
            extras: extras.extras,
            bottom: bottom
        )
        return [row1, row2, row3, row4]
    }

    private static func numberRows(
        language: KeyboardLanguage,
        bottom: BottomRowConfig
    ) -> [KeyRowSpec] {
        let row1 = KeyRowSpec(
            layoutKind: .uniformLetters(insetHalfPitch: false),
            keys: ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"].map { makeCharKey($0, uppercase: false) }
        )
        let currency = (language == .danish) ? "kr" : "$"
        let row2 = KeyRowSpec(
            layoutKind: .uniformLetters(insetHalfPitch: false),
            keys: ["-", "/", ":", ";", "(", ")", currency, "&", "@", "\""].map { makeCharKey($0, uppercase: false) }
        )
        let symKey = KeySpec(id: "to_symbols", kind: .modeSwitch(.symbols, label: "#+="), displayLabel: "#+=")
        let punct = [".", ",", "?", "!", "'"].map { makeCharKey($0, uppercase: false) }
        let backspaceKey = KeySpec(id: "backspace", kind: .backspace, sfSymbol: "delete.left")
        let row3 = KeyRowSpec(layoutKind: .row3Symbols, keys: [symKey] + punct + [backspaceKey])
        let row4 = bottomRow(
            modeTarget: .letters,
            modeLabel: "ABC",
            includeEmoji: false,
            hasSpace: true,
            extras: [],
            bottom: bottom
        )
        return [row1, row2, row3, row4]
    }

    private static func symbolRows(
        bottom: BottomRowConfig
    ) -> [KeyRowSpec] {
        let row1 = KeyRowSpec(
            layoutKind: .uniformLetters(insetHalfPitch: false),
            keys: ["[", "]", "{", "}", "#", "%", "^", "*", "+", "="].map { makeCharKey($0, uppercase: false) }
        )
        let row2 = KeyRowSpec(
            layoutKind: .uniformLetters(insetHalfPitch: false),
            keys: ["_", "\\", "|", "~", "<", ">", "€", "£", "¥", "•"].map { makeCharKey($0, uppercase: false) }
        )
        let numKey = KeySpec(id: "to_numbers", kind: .modeSwitch(.numbers, label: "123"), displayLabel: "123")
        let punct = [".", ",", "?", "!", "'"].map { makeCharKey($0, uppercase: false) }
        let backspaceKey = KeySpec(id: "backspace", kind: .backspace, sfSymbol: "delete.left")
        let row3 = KeyRowSpec(layoutKind: .row3Symbols, keys: [numKey] + punct + [backspaceKey])
        let row4 = bottomRow(
            modeTarget: .letters,
            modeLabel: "ABC",
            includeEmoji: false,
            hasSpace: true,
            extras: [],
            bottom: bottom
        )
        return [row1, row2, row3, row4]
    }

    private static func bottomRow(
        modeTarget: KeyboardPage,
        modeLabel: String,
        includeEmoji: Bool,
        hasSpace: Bool,
        extras: [String],
        bottom: BottomRowConfig
    ) -> KeyRowSpec {
        let returnAppearance = ReturnKeyAppearance.from(bottom.returnKeyType)
        let modeKey = KeySpec(id: "mode_\(modeLabel)", kind: .modeSwitch(modeTarget, label: modeLabel), displayLabel: modeLabel)
        let emojiKey = KeySpec(id: "emoji", kind: .emojiSwitch, sfSymbol: "face.smiling")
        let spaceKey = KeySpec(id: "space", kind: .space, displayLabel: "")
        let returnKey = KeySpec(id: "return", kind: .primaryAction, sfSymbol: returnAppearance.symbolName)
        let extraKeys = extras.map { raw in
            KeySpec(
                id: "extra_\(raw)",
                kind: .character(raw),
                displayLabel: raw,
                accents: accents(for: raw, uppercase: false)
            )
        }
        let centerKeys = (hasSpace ? [spaceKey] : []) + extraKeys

        var keys: [KeySpec] = []
        if case .sixKeycapsFlush = bottom.row4Style {
            // Unfolded landscape: every key is a keycap.
            // [123] [globe] [emoji] [space + extras] [mic] [return]
            keys.append(modeKey)
            if bottom.showsGlobe {
                keys.append(KeySpec(id: "globe", kind: .globe, sfSymbol: "globe", isBareGlyph: false))
            }
            if includeEmoji { keys.append(emojiKey) }
            keys.append(contentsOf: centerKeys)
            if bottom.showsMic {
                keys.append(KeySpec(id: "mic", kind: .dictationMic, sfSymbol: "mic", isBareGlyph: false))
            }
            keys.append(returnKey)
        } else {
            // Bare globe and mic glyphs in the flanks or the chin:
            // [globe] [123] [emoji] [space + extras] [return] [mic]
            if bottom.showsGlobe {
                keys.append(KeySpec(id: "globe", kind: .globe, sfSymbol: "globe", isBareGlyph: true))
            }
            keys.append(modeKey)
            if includeEmoji { keys.append(emojiKey) }
            keys.append(contentsOf: centerKeys)
            keys.append(returnKey)
            if bottom.showsMic {
                keys.append(KeySpec(id: "mic", kind: .dictationMic, sfSymbol: "mic", isBareGlyph: true))
            }
        }

        return KeyRowSpec(
            layoutKind: .row4Stock(
                hasEmojiKey: includeEmoji,
                hasGlobe: bottom.showsGlobe,
                hasMic: bottom.showsMic,
                hasSpace: hasSpace,
                centerKeyCount: centerKeys.count,
                style: bottom.row4Style
            ),
            keys: keys
        )
    }
}
