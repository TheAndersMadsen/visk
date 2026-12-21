import UIKit
import NaturalLanguage

/// Bilingual (Danish + English) word completion and a deliberately conservative autocorrect.
///
/// The hard part of Danglish is that a normal spell checker flags half of it. So a word counts as known when:
/// - either the Danish or the English dictionary has it, or the user's lexicon / learned words do;
/// - it is an English stem with a Danish ending ("deploye", "pushet", "reviewede", "committe");
/// - it is a Danish compound of two known parts ("standupmødet", "kodereview").
///
/// Only near misses of unknown words are corrected: one edit for words up to four letters, two edits for
/// longer ones (same first letter), never splitting a word, never touching acronyms, camelCase or a
/// capitalised word in the middle of a sentence.
@MainActor
public final class ViskTypingAssistant {
    public struct WordState: Equatable, Sendable {
        /// The (partial) word right before the cursor.
        public var word: String
        public var suggestions: [ViskSuggestion]
        /// What the next space or punctuation turns `word` into, if anything.
        public var autocorrection: String?
    }

    private let checker = UITextChecker()
    private let danishCode: String?
    private let englishCode: String?
    private let recognizer = NLLanguageRecognizer()

    private var learnedWords: Set<String>
    private var lexiconWords: Set<String> = []
    private var shortcuts: [String: String] = [:]
    private static let learnedKey = "visk.learnedWords"

    private static let danishEndings: [String] = [
        "ingerne", "ingens", "ingen", "inger", "ende", "edes", "ede", "ene", "ens", "ers",
        "ing", "er", "et", "en", "es", "ne", "de", "te", "e", "s", "r", "t", "n"
    ]

    public init() {
        let available = Set(UITextChecker.availableLanguages)
        danishCode = ["da_DK", "da"].first { available.contains($0) }
        englishCode = ["en_US", "en_GB", "en"].first { available.contains($0) }
        learnedWords = Set(UserDefaults.standard.stringArray(forKey: Self.learnedKey) ?? [])
        recognizer.languageConstraints = [.danish, .english]
    }

    // MARK: - User vocabulary

    /// Text replacements and names from `requestSupplementaryLexicon`.
    public func setLexicon(entries: [(userInput: String, documentText: String)]) {
        var words = Set<String>()
        var map: [String: String] = [:]
        for entry in entries {
            let input = entry.userInput.trimmingCharacters(in: .whitespaces)
            let text = entry.documentText
            guard !input.isEmpty, !text.isEmpty else { continue }
            if input.lowercased() != text.lowercased(), !input.contains(" ") {
                map[input.lowercased()] = text
            }
            for part in text.split(whereSeparator: { !$0.isLetter && $0 != "'" && $0 != "’" }) {
                words.insert(part.lowercased())
            }
        }
        lexiconWords = words
        shortcuts = map
    }

    /// Remember a word the user insisted on (tapped the quoted word, or undid a correction).
    public func learn(_ word: String) {
        let lower = word.lowercased()
        guard !lower.isEmpty, !learnedWords.contains(lower) else { return }
        learnedWords.insert(lower)
        UITextChecker.learnWord(word)
        var list = UserDefaults.standard.stringArray(forKey: Self.learnedKey) ?? []
        list.append(lower)
        if list.count > 2000 { list.removeFirst(list.count - 2000) }
        UserDefaults.standard.set(list, forKey: Self.learnedKey)
    }

    // MARK: - Suggestion bar

    public func state(
        contextBefore: String?,
        contextAfter: String?,
        layout: KeyboardLanguage,
        shiftState: ShiftState,
        allowsAutocorrect: Bool,
        allowsPredictions: Bool
    ) -> WordState {
        let before = contextBefore ?? ""
        let word = Self.trailingWord(in: before)

        guard allowsPredictions || allowsAutocorrect else {
            return WordState(word: word, suggestions: [], autocorrection: nil)
        }

        if word.isEmpty {
            guard allowsPredictions, Self.isAtSentenceStart(before) else {
                return WordState(word: "", suggestions: [], autocorrection: nil)
            }
            let english = primaryIsEnglish(context: before, layout: layout)
            var starters = english ? ["I", "The", "I'm"] : ["Det", "Jeg", "Men"]
            if shiftState == .capsLock { starters = starters.map { $0.uppercased() } }
            return WordState(word: "", suggestions: starters.map { ViskSuggestion($0) }, autocorrection: nil)
        }

        // Cursor in the middle of a word: leave it alone.
        if let next = contextAfter?.first, next.isLetter || next.isNumber {
            return WordState(word: word, suggestions: [], autocorrection: nil)
        }

        let correction = allowsAutocorrect ? autocorrection(for: word, contextBefore: before, layout: layout) : nil
        guard allowsPredictions else {
            return WordState(word: word, suggestions: [], autocorrection: correction)
        }

        let languages = orderedLanguages(context: before, layout: layout)
        var completions = mergedCompletions(for: word, languages: languages).map { matchCase($0, to: word, shiftState: shiftState) }
        completions.removeAll { $0 == word || $0 == correction }

        var slots: [ViskSuggestion]
        if let correction {
            slots = [ViskSuggestion(word, kind: .verbatim), ViskSuggestion(correction, kind: .autocorrect)]
            if let first = completions.first { slots.append(ViskSuggestion(first)) }
        } else if completions.isEmpty {
            slots = []
        } else {
            slots = completions.prefix(3).map { ViskSuggestion($0) }
        }
        return WordState(word: word, suggestions: slots, autocorrection: correction)
    }

    // MARK: - Autocorrect

    public func autocorrection(for word: String, contextBefore: String, layout: KeyboardLanguage) -> String? {
        let lower = word.lowercased()
        if let replacement = shortcuts[lower] { return replacement }

        let wordStart = String(contextBefore.dropLast(word.count))
        guard isEligibleForCorrection(word, atSentenceStart: Self.isAtSentenceStart(wordStart)) else { return nil }
        guard !isKnown(word), !looksLikeDanglish(word), !isCompound(word) else { return nil }

        for language in orderedLanguages(context: contextBefore, layout: layout) {
            let ns = word as NSString
            let guesses = checker.guesses(forWordRange: NSRange(location: 0, length: ns.length), in: word, language: language) ?? []
            for guess in guesses.prefix(5) where isAcceptable(guess: guess, for: word) {
                return matchCase(guess, to: word, shiftState: .lower)
            }
        }
        return nil
    }

    public func isKnown(_ word: String) -> Bool {
        let lower = word.lowercased()
        if learnedWords.contains(lower) || lexiconWords.contains(lower) { return true }
        if UITextChecker.hasLearnedWord(word) || UITextChecker.hasLearnedWord(lower) { return true }
        return isInDictionary(word)
    }

    private func isInDictionary(_ word: String) -> Bool {
        isSpelledCorrectly(word, language: danishCode) || isSpelledCorrectly(word, language: englishCode)
    }

    private func isSpelledCorrectly(_ word: String, language: String?) -> Bool {
        guard let language, !word.isEmpty else { return false }
        let ns = word as NSString
        let range = checker.rangeOfMisspelledWord(
            in: word,
            range: NSRange(location: 0, length: ns.length),
            startingAt: 0,
            wrap: false,
            language: language
        )
        return range.location == NSNotFound
    }

    /// English stem + Danish ending: "deploye", "deployede", "pushet", "committe", "merget".
    private func looksLikeDanglish(_ word: String) -> Bool {
        guard englishCode != nil else { return false }
        let lower = word.lowercased()
        for ending in Self.danishEndings where lower.hasSuffix(ending) {
            let stem = String(lower.dropLast(ending.count))
            guard stem.count >= 3 else { continue }
            if isSpelledCorrectly(stem, language: englishCode) { return true }
            if isSpelledCorrectly(stem + "e", language: englishCode) { return true }
            // Danish doubles the last consonant: committe -> commit, shippet -> ship
            if stem.count >= 4, let last = stem.last, stem.dropLast().last == last, !"aeiouyæøå".contains(last),
               isSpelledCorrectly(String(stem.dropLast()), language: englishCode) {
                return true
            }
        }
        return false
    }

    /// Two known parts, optionally joined by the Danish linking "s": "kodereview", "arbejdsdag".
    private func isCompound(_ word: String) -> Bool {
        let chars = Array(word.lowercased())
        guard chars.count >= 7 else { return false }
        for split in 3...(chars.count - 3) {
            let left = String(chars[..<split])
            let right = String(chars[split...])
            let leftKnown = isInDictionary(left)
                || (left.count > 3 && left.hasSuffix("s") && isInDictionary(String(left.dropLast())))
            guard leftKnown else { continue }
            if isInDictionary(right) || looksLikeDanglish(right) { return true }
        }
        return false
    }

    private func isEligibleForCorrection(_ word: String, atSentenceStart: Bool) -> Bool {
        guard word.count >= 3, word.count <= 20 else { return false }
        guard word.allSatisfy({ $0.isLetter || $0 == "'" || $0 == "’" }) else { return false }
        let letters = word.filter(\.isLetter)
        if letters.count >= 2 && letters.allSatisfy(\.isUppercase) { return false }   // NASA, API
        if word.dropFirst().contains(where: \.isUppercase) { return false }           // iPhone, GitHub
        if word.first?.isUppercase == true && !atSentenceStart { return false }        // a name, on purpose
        return true
    }

    private func isAcceptable(guess: String, for word: String) -> Bool {
        guard !guess.contains(" "), !guess.contains("-") else { return false }
        let a = Array(word.lowercased())
        let b = Array(guess.lowercased())
        if a == b { return guess != word } // capitalisation only: danmark -> Danmark
        let distance = Self.damerauLevenshtein(a, b)
        let limit = a.count <= 4 ? 1 : 2
        guard distance <= limit else { return false }
        if distance == 2 && a.first != b.first { return false }
        return true
    }

    // MARK: - Completions

    private func mergedCompletions(for word: String, languages: [String]) -> [String] {
        let lists = languages.map { completions(for: word, language: $0) }
        var result: [String] = []
        var seen = Set([word.lowercased()])
        func take(_ candidate: String) {
            let key = candidate.lowercased()
            guard !seen.contains(key) else { return }
            seen.insert(key)
            result.append(candidate)
        }
        // Primary language gets two picks for each one from the other language.
        let primary = lists.first ?? []
        let secondary = lists.count > 1 ? lists[1] : []
        var p = 0
        var s = 0
        while result.count < 6 && (p < primary.count || s < secondary.count) {
            for _ in 0..<2 where p < primary.count {
                take(primary[p]); p += 1
            }
            if s < secondary.count {
                take(secondary[s]); s += 1
            }
        }
        return result
    }

    private func completions(for word: String, language: String) -> [String] {
        let ns = word as NSString
        let found = checker.completions(forPartialWordRange: NSRange(location: 0, length: ns.length), in: word, language: language) ?? []
        return Array(found.prefix(6))
    }

    // MARK: - Language order

    private func orderedLanguages(context: String, layout: KeyboardLanguage) -> [String] {
        let english = primaryIsEnglish(context: context, layout: layout)
        let ordered = english ? [englishCode, danishCode] : [danishCode, englishCode]
        return ordered.compactMap { $0 }
    }

    private func primaryIsEnglish(context: String, layout: KeyboardLanguage) -> Bool {
        var english = (layout == .english)
        let tail = String(context.suffix(140))
        guard tail.split(whereSeparator: \.isWhitespace).count >= 3 else { return english }
        recognizer.reset()
        recognizer.languageConstraints = [.danish, .english]
        recognizer.processString(tail)
        let hypotheses = recognizer.languageHypotheses(withMaximum: 2)
        let en = hypotheses[.english] ?? 0
        let da = hypotheses[.danish] ?? 0
        if en > da * 1.5 { english = true } else if da > en * 1.5 { english = false }
        return english
    }

    // MARK: - Helpers

    private func matchCase(_ candidate: String, to word: String, shiftState: ShiftState) -> String {
        let letters = word.filter(\.isLetter)
        if shiftState == .capsLock || (letters.count >= 2 && letters.allSatisfy(\.isUppercase)) {
            return candidate.uppercased()
        }
        if word.first?.isUppercase == true, let first = candidate.first {
            return first.uppercased() + candidate.dropFirst()
        }
        return candidate
    }

    /// The word (letters, digits, apostrophes, hyphens) that ends at the cursor.
    public static func trailingWord(in text: String) -> String {
        var chars: [Character] = []
        for ch in text.reversed() {
            if ch.isLetter || ch.isNumber || ch == "'" || ch == "’" || ch == "-" {
                chars.append(ch)
            } else {
                break
            }
        }
        var word = String(chars.reversed())
        while let first = word.first, first == "'" || first == "’" || first == "-" {
            word.removeFirst()
        }
        return word
    }

    /// Start of text, after a newline, or after `.` `!` `?` (optionally closed by a quote or bracket) and a space.
    public static func isAtSentenceStart(_ before: String) -> Bool {
        if before.isEmpty { return true }
        guard let last = before.last else { return true }
        if last.isNewline { return true }
        guard last.isWhitespace else { return false }
        var trimmed = Substring(before)
        while let end = trimmed.last, end.isWhitespace, !end.isNewline {
            trimmed = trimmed.dropLast()
        }
        guard let end = trimmed.last else { return true }
        if end.isNewline { return true }
        while let closing = trimmed.last, "\"'”’»)]".contains(closing) {
            trimmed = trimmed.dropLast()
        }
        guard let mark = trimmed.last else { return true }
        return ".!?".contains(mark)
    }

    static func damerauLevenshtein(_ a: [Character], _ b: [Character]) -> Int {
        let n = a.count
        let m = b.count
        if n == 0 { return m }
        if m == 0 { return n }
        var d = Array(repeating: Array(repeating: 0, count: m + 1), count: n + 1)
        for i in 0...n { d[i][0] = i }
        for j in 0...m { d[0][j] = j }
        for i in 1...n {
            for j in 1...m {
                let cost = a[i - 1] == b[j - 1] ? 0 : 1
                d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
                if i > 1, j > 1, a[i - 1] == b[j - 2], a[i - 2] == b[j - 1] {
                    d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
                }
            }
        }
        return d[n][m]
    }
}
