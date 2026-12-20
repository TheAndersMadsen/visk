import UIKit

/// Lightweight native UIKit UITextChecker predictor for Apple-identical 3-slot predictions (da_DK & en_US).
@MainActor
public final class ViskTextPredictor {
    private let checker = UITextChecker()

    public init() {}

    public func predictions(
        forContextBefore context: String?,
        language: KeyboardLanguage,
        shiftState: ShiftState
    ) -> [String] {
        let defaults = sentenceStartDefaults(for: language, shiftState: shiftState)
        guard let context, !context.isEmpty else {
            return defaults
        }

        // Check if at start of a new sentence
        let trimmedRight = context.trimmingCharacters(in: .whitespaces)
        if context.hasSuffix("\n")
            || ((context.hasSuffix(" ") || context.hasSuffix("\t"))
                && (trimmedRight.isEmpty || trimmedRight.hasSuffix(".") || trimmedRight.hasSuffix("!") || trimmedRight.hasSuffix("?"))) {
            return defaults
        }

        // If cursor is right after a space (between words), offer natural next-word starters
        if context.last?.isWhitespace == true {
            return nextWordDefaults(for: language, shiftState: shiftState)
        }

        // Extract current partial word
        let currentWord = trailingWord(in: context)
        guard !currentWord.isEmpty else {
            return defaults
        }

        let nsWord = currentWord as NSString
        let range = NSRange(location: 0, length: nsWord.length)
        let localeID = resolvedCheckerLanguage(for: language)

        var candidates: [String] = []
        if let completions = checker.completions(forPartialWordRange: range, in: currentWord, language: localeID) {
            for c in completions where !candidates.contains(c) {
                candidates.append(c)
                if candidates.count >= 3 { break }
            }
        }
        if candidates.count < 3 {
            let misspelled = checker.rangeOfMisspelledWord(
                in: currentWord,
                range: range,
                startingAt: 0,
                wrap: false,
                language: localeID
            )
            if misspelled.location != NSNotFound,
               let guesses = checker.guesses(forWordRange: misspelled, in: currentWord, language: localeID) {
                for g in guesses where !candidates.contains(g) {
                    candidates.append(g)
                    if candidates.count >= 3 { break }
                }
            }
        }

        if candidates.isEmpty {
            return defaults
        }

        // Preserve casing style (Caps Lock or Initial Cap)
        let formatted = candidates.prefix(3).map { word -> String in
            if shiftState == .capsLock {
                return word.uppercased()
            }
            if currentWord.first?.isUppercase == true {
                return word.prefix(1).uppercased() + word.dropFirst()
            }
            return word
        }

        var result = Array(formatted)
        for fallback in nextWordDefaults(for: language, shiftState: shiftState) where result.count < 3 {
            if !result.contains(fallback) {
                result.append(fallback)
            }
        }
        return Array(result.prefix(3))
    }

    /// Returns the character count of the trailing partial word that should be replaced when accepting a prediction.
    public func currentPartialWordLength(in context: String?) -> Int {
        guard let context, !context.isEmpty, context.last?.isWhitespace != true else { return 0 }
        return trailingWord(in: context).count
    }

    private func trailingWord(in text: String) -> String {
        var chars: [Character] = []
        for ch in text.reversed() {
            if ch.isLetter || ch == "'" || ch == "’" || ch == "-" {
                chars.append(ch)
            } else {
                break
            }
        }
        return String(chars.reversed())
    }

    private func resolvedCheckerLanguage(for language: KeyboardLanguage) -> String {
        let available = UITextChecker.availableLanguages
        switch language {
        case .danish:
            if available.contains("da_DK") { return "da_DK" }
            if available.contains("da") { return "da" }
            return available.first ?? "en_US"
        case .english:
            if available.contains("en_US") { return "en_US" }
            if available.contains("en") { return "en" }
            return available.first ?? "en_US"
        }
    }

    private func sentenceStartDefaults(for language: KeyboardLanguage, shiftState: ShiftState) -> [String] {
        let base: [String]
        switch language {
        case .danish:
            base = ["Det", "Jeg", "Men"]
        case .english:
            base = ["I", "The", "I'm"]
        }
        return shiftState == .capsLock ? base.map { $0.uppercased() } : base
    }

    private func nextWordDefaults(for language: KeyboardLanguage, shiftState: ShiftState) -> [String] {
        let base: [String]
        switch language {
        case .danish:
            base = ["det", "er", "jeg"]
        case .english:
            base = ["I", "the", "to"]
        }
        if shiftState == .capsLock { return base.map { $0.uppercased() } }
        if shiftState == .upper { return base.map { $0.prefix(1).uppercased() + $0.dropFirst() } }
        return base
    }
}
