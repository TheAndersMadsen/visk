#!/usr/bin/env python3
"""
Round-3 label text utilities (pure Python, no model):

  clean_label(text)        filler removal + punctuation repair + term canonicalisation
  label_problem(text, dur) reason string when a machine label should not be trained on
  RULES                    the canonicalisation table: unambiguous misspellings of product /
                           company names and a few Danish spellings that the teachers get wrong.

Only rewrites that are safe without hearing the audio are in the table. Anything that needs
context ("cloud" vs "Claude") is restricted to contexts where one reading is clearly intended.
"""
from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter
from typing import Callable, List, Optional, Tuple, Union

WS_RE = re.compile(r"\s+")
# Same filler inventory as the Open Danish ASR Leaderboard normaliser, plus "æh" and "mm".
FILLER_RE = re.compile(r"(?<!\d)(?<!\d\s)\b(?:eh+m*|øh+m*|æh+m*|h+m+|m+h+m*|mm+|u+h+m*|u+m+|erm+)\b,?", re.I)
_SENT_START_RE = re.compile(r"([.!?]\s+)([a-zæøå])")
_LEAD_PUNCT_RE = re.compile(r"^[\s,.;:!?…-]+")

_CLAUDE_BAD = r"(?:cloud|clod|claud|clawd|klod|klaud|clort|klort|cloude|clawed)"
_CLAUDE_BAD_NO_CLOUD = r"(?:clod|claud|clawd|klaud|clort|klort|cloude|clawed)"

Rep = Union[str, Callable[[re.Match], str]]


def _r(pat: str, rep: Rep, flags: int = re.I) -> Tuple[str, re.Pattern, Rep]:
    return (pat, re.compile(pat, flags), rep)


RULES: List[Tuple[str, re.Pattern, Rep]] = [
    # --- product and company names ---------------------------------------------------------
    _r(r"\bchat[\s-]?g(?:pt|bt|tp|bd|pd|bp)(?![a-rt-zæøå])", "ChatGPT"),
    _r(r"\bopen[\s-]?ai\b", "OpenAI"),
    _r(r"\bant(?:h)?rop(?:ic|ik|ix)(s?)\b", lambda m: "Anthropic" + m.group(1)),
    _r(r"\b(?:" + _CLAUDE_BAD + r"|club)[\s-]?code\b", "Claude Code"),
    _r(r"\bClaude[\s-]?(?:coate|coat|kode|cod)\b", "Claude Code"),
    _r(r"\b" + _CLAUDE_BAD_NO_CLOUD + r"[\s-]?kode\b", "Claude Code"),
    _r(r"\b" + _CLAUDE_BAD + r"\s+(opus|sonnet|sunnet|haiku)\b",
       lambda m: "Claude " + {"sunnet": "Sonnet"}.get(m.group(1).lower(), m.group(1).capitalize())),
    _r(r"\b(Anthropics?)\s+" + _CLAUDE_BAD + r"\b", lambda m: m.group(1) + " Claude"),
    _r(r"\b" + _CLAUDE_BAD + r"\s+fra\s+Anthropic\b", "Claude fra Anthropic"),
    _r(r"\b(ChatGPT|Gemini|Copilot|Grok)(\s+(?:og|eller)\s+)" + _CLAUDE_BAD + r"\b",
       lambda m: m.group(1) + m.group(2) + "Claude"),
    _r(r"\b" + _CLAUDE_BAD + r"(\s+(?:og|eller)\s+)(ChatGPT|Gemini|Copilot|Grok)\b",
       lambda m: "Claude" + m.group(1) + m.group(2)),
    _r(r"\b(?:clod|claud|clawd)\b", "Claude"),
    _r(r"\bsunnet\b", "Sonnet"),
    _r(r"\b(?:linkin|linkedin|linkdin|linked[\s-]in|linket[\s-]in)\b(?!\s+park)", "LinkedIn"),
    _r(r"\bco[\s-]pilot(en|ens|er|s)?\b", lambda m: "Copilot" + (m.group(1) or "")),
    _r(r"\bgit[\s-]?hub\b", "GitHub"),
    _r(r"\bsiso\b", "CISO"),
    _r(r"\bsiso(en|er|erne)\b", lambda m: "CISO'" + m.group(1)),
    _r(r"\blarav(?:ille|elle)\b", "Laravel"),
    _r(r"\bvibe[\s-]?cording\b", "vibe coding"),
    _r(r"\btektopia\b", "Techtopia"),
    _r(r"\bz[\s-]land\b", "Zetland"),
    _r(r"\bci(?:tec|s)trix\b", "Citrix"),
    _r(r"\bgrock\b", "Grok"),
    _r(r"\bco[\s-]?funder(en|e|ne|s|ens)?\b", lambda m: "co-founder" + (m.group(1) or "")),
    _r(r"\bfunder(en|ne|s|ens|nes)?\b", lambda m: "founder" + (m.group(1) or "")),
    # --- stress accents that only CoRal transcribers write (dér, dét, dén); "én/ét" stay ----------
    _r(r"\b([Dd])ér\b", lambda m: m.group(1) + "er", 0),
    _r(r"\b([Dd])ét\b", lambda m: m.group(1) + "et", 0),
    _r(r"\b([Dd])én\b", lambda m: m.group(1) + "en", 0),
    _r(r"\b(?:eu|Eu)(?=$|[\s.,?!:;-])", "EU", 0),
    _r(r"\b(?:usa|Usa)(?=$|[\s.,?!:;-])", "USA", 0),
    _r(r"\b(?:nato|Nato)(?=$|[\s.,?!:;-])", "NATO", 0),
    # --- casing of two ubiquitous abbreviations (case-sensitive patterns) ------------------------
    _r(r"(?<![.\w@/])(?:ai|Ai)\b(?!\.\w)", "AI", 0),
    _r(r"\b(?:api|Api)(?=$|['’\s.,?!:;-])", "API", 0),
    # --- Danish spellings the Danish-only teachers get wrong -------------------------------------
    _r(r"\bkommersi(el|elt|elle|alisere|aliserer|aliseret|alisering)\b", lambda m: "kommerci" + m.group(1)),
    _r(r"\blanser(e|er|et|ede|ing|ingen)\b", lambda m: "lancer" + m.group(1)),
]


def _match_case(src: str, rep: str) -> str:
    """Keep a leading capital when a lower-case replacement starts a sentence."""
    if src[:1].isupper() and rep[:1].islower():
        return rep[:1].upper() + rep[1:]
    return rep


def canonicalise(text: str, counter: Optional[Counter] = None) -> str:
    for name, rx, rep in RULES:
        def sub(m: re.Match, rep=rep, name=name) -> str:
            out = rep(m) if callable(rep) else rep
            out = _match_case(m.group(0), out)
            if counter is not None and out != m.group(0):
                counter[name] += 1
            return out
        text = rx.sub(sub, text)
    return text


def strip_fillers(text: str) -> str:
    # all-caps tokens are abbreviations (HM, MM), not hesitations
    t = FILLER_RE.sub(lambda m: m.group(0) if (len(m.group(0).rstrip(",")) > 1 and m.group(0).rstrip(",").isupper()) else " ", text or "")
    t = WS_RE.sub(" ", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)          # no space before punctuation
    t = re.sub(r",(\s*[,.;:!?])", r"\1", t)          # ", ." -> "."
    t = re.sub(r"([.!?])(?:\s*[.,])+", r"\1", t)      # ". ." / ".," -> "."
    t = _LEAD_PUNCT_RE.sub("", t).strip()
    t = _SENT_START_RE.sub(lambda m: m.group(1) + m.group(2).upper(), t)
    return t[:1].upper() + t[1:] if t else t


def tidy(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace(" ", " ").replace("“", '"').replace("”", '"').replace("„", '"')
    t = t.replace("’", "'").replace("‘", "'").replace("`", "'").replace("…", "...")
    return WS_RE.sub(" ", t).strip()


def clean_label(text: str, counter: Optional[Counter] = None) -> str:
    return canonicalise(strip_fillers(tidy(text)), counter)


_ALLOWED_RE = re.compile(r"^[\w\s.,;:!?'\"()\[\]%&/+*=#@€$£°§<>~^|\\-]*$", re.UNICODE)
_NON_LATIN_RE = re.compile(r"[^\u0000-ɏḀ-ỿ -⁯₠-⃏]")


def label_problem(text: str, duration_s: float) -> Optional[str]:
    """Checks that need no reference: empty, non-Latin script, runaway or sparse rate, repetition."""
    t = (text or "").strip()
    words = re.findall(r"[\w']+", t.lower())
    if not words:
        return "empty"
    if _NON_LATIN_RE.search(t):
        return "non_latin_script"
    if "\\" in t or "<|" in t:
        return "markup"
    if duration_s and duration_s > 0.5:
        wps = len(words) / duration_s
        if wps > 6.0:
            return "runaway_rate"
        if duration_s >= 5.0 and wps < 0.6:
            return "too_sparse"
    raw = t.encode("utf-8")
    if len(raw) >= 80 and len(raw) / max(len(zlib.compress(raw)), 1) > 2.4:
        return "compression_ratio"
    run = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b else 1
        if run >= 4:
            return "word_repeat"
    for n in range(2, 9):
        for i in range(len(words) - 3 * n + 1):
            g = words[i:i + n]
            if words[i + n:i + 2 * n] == g and words[i + 2 * n:i + 3 * n] == g:
                return "ngram_repeat"
    return None


_TESTS = [
    ("Øh, jeg tror, øh, at chat-gbt er bedre.", "Jeg tror, at ChatGPT er bedre."),
    ("Det tror jeg, øh. Men altså, hmm, antropic har lavet Clod Code.", "Det tror jeg. Men altså, Anthropic har lavet Claude Code."),
    ("Øh.", ""),
    ("Ja. øhm, det kan man godt.", "Ja. Det kan man godt."),
    ("Vi bruger cloud code og open ai hver dag.", "Vi bruger Claude Code og OpenAI hver dag."),
    ("Det kører i cloud hos Microsoft.", "Det kører i cloud hos Microsoft."),
    ("Han er funder af et sas-firma og sidder og funderer.", "Han er founder af et sas-firma og sidder og funderer."),
    ("Jeg fundere lidt over det.", "Jeg fundere lidt over det."),
    ("Funderne mødtes på linkin.", "Founderne mødtes på LinkedIn."),
    ("Jeg hørte Linkin Park i går.", "Jeg hørte Linkin Park i går."),
    ("ai er stort, og Ai-agenter bruger et api. API'et virker.", "AI er stort, og AI-agenter bruger et API. API'et virker."),
    ("Han sagde: maile mig, hvis kaien er fri.", "Han sagde: maile mig, hvis kaien er fri."),
    ("De lanserede et kommersielt produkt.", "De lancerede et kommercielt produkt."),
    ("ChatGPT og cloud er de største, men clawd opus er bedst.", "ChatGPT og Claude er de største, men Claude Opus er bedst."),
    ("Jeg bruger chatgpt's nye model og co-piloten i git hub.", "Jeg bruger ChatGPT's nye model og Copiloten i GitHub."),
    ("Mm. Det er rigtigt, mhm.", "Det er rigtigt."),
    ("Um, so both those parameters, uh, are affected.", "So both those parameters, are affected."),
    ("Det er dér, eu og usa mødes, og dét er én ting. UM har sagt det.", "Det er der, EU og USA mødes, og det er én ting. UM har sagt det."),
    ("Den er 5 mm bred, og HM Kongen kom. Gå ind på muse.ai og ai.dk.", "Den er 5 mm bred, og HM Kongen kom. Gå ind på muse.ai og ai.dk."),
    ("Det gør vi i Club Code og Claude Coate.", "Det gør vi i Claude Code og Claude Code."),
    ("Hmm, hm, det ved jeg ikke.", "Det ved jeg ikke."),
    ("Min co-funder og jeg er siso'er.", "Min co-founder og jeg er CISO'er."),
]

if __name__ == "__main__":
    bad = 0
    for src, want in _TESTS:
        got = clean_label(src)
        flag = "ok " if got == want else "BAD"
        bad += got != want
        if got != want:
            print(f"{flag} {src!r}\n      got  {got!r}\n      want {want!r}")
    assert label_problem("ja ja ja ja ja", 3.0) == "word_repeat"
    assert label_problem("det er godt det er godt det er godt", 4.0) == "ngram_repeat"
    assert label_problem("Vi taler om AI i dag, og det er spændende.", 4.0) is None
    assert label_problem("こんにちは", 2.0) == "non_latin_script"
    assert label_problem("Ja.", 12.0) == "too_sparse"
    print(f"{len(_TESTS) - bad}/{len(_TESTS)} label tests passed")
    raise SystemExit(1 if bad else 0)
