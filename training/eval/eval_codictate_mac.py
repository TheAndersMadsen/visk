#!/usr/bin/env python3
"""
Reusable macOS Apple Silicon (crispasr) ASR Benchmark Harness for Codictate.

Replicates Codictate's exact production `crispasr` invocation paths:
  - `nt-vad`:     Energy-based `planVadSlices()` -> `--vad-import slices.json` + `-nt -sns [-bs 5]`
                  (matches Codictate's `large-v3-q5_0`, `large-v3`, `edda-v0.2-*`)
  - `timestamps`: Silero VAD `--vad -vm ggml-silero-v6.2.0.bin -vt 0.25 -bs 5`
                  (matches Codictate's `large-v3-turbo-q8_0`, `large-v3-turbo-q5_0`, `small`)
  - `cohere`:     `--backend cohere -nt` (matches Codictate's `hviske-v5-tiny-*`)
  - `cohere_v2`:  `--backend cohere_v2 --transcript-mode clean` (matches `cohere-transcribe-2*`)
  - `both`:       Runs BOTH `nt-vad` and `timestamps` sequentially (ideal with `--long-audio`)

Also replicates Codictate's exact two-step language auto-detection (`auto` -> Silero VAD raw export
-> speech-only PCM16 WAV -> `crispasr -dl --lid-backend whisper --lid-model <model>` -> language-matched
`DICTATION_PROMPT` for `da` or `en`), as well as fixed language (`da`/`en`) and `--prompt-mode none`.

Metrics computed (zero external dependencies; stdlib only):
  - Micro-averaged (corpus) & per-utterance WER and CER (Danish-safe normalization preserving æ/ø/å)
  - ETPR (English-Term Preservation Rate): exact & compound-tolerant, for DA->EN code-switching
  - DTPR (Danish-Term Preservation Rate): exact & compound-tolerant, for EN->DA code-switching
  - Per-bucket breakdown across canonical buckets:
      `en_to_da`, `real_podcast_danglish`, `hard_codeswitch_danglish`,
      `danglish`, `pure_da`, `pure_en`, `accented_en`
  - Wall-clock latency breakdown (LID, VAD slicing, decode, total) & RTF (end-to-end and decode-only)
  - Prompt-echo, repetition-loop, runaway-length, and long-audio coverage / early-stop flags (`--long-audio`)
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Codictate production paths & constants (verified from Codictate bun/index.js)
# ---------------------------------------------------------------------------

DEFAULT_CRISPASR_BIN = (
    "/Applications/Codictate.app/Contents/Resources/app/native-helpers/crispasr/crispasr"
)
DEFAULT_SILERO_VAD = (
    "/Applications/Codictate.app/Contents/Resources/app/native-helpers/crispasr/"
    "ggml-silero-v6.2.0.bin"
)
DEFAULT_MODELS_DIR = os.path.expanduser(
    "~/Library/Application Support/codictate/models"
)

DICTATION_PROMPT: dict[str, str] = {
    "en": "Hello, this is a dictation. I write in full sentences, with commas where I pause.",
    "da": "Hej, dette er en diktering. Jeg skriver i hele sætninger, med kommaer hvor jeg holder pause.",
}

VAD_THRESHOLD = "0.25"

CANONICAL_BUCKETS = [
    "en_to_da",
    "real_podcast_danglish",
    "hard_codeswitch_danglish",
    "danglish",
    "pure_da",
    "pure_en",
    "accented_en",
]

# Codictate energy-based VAD slice planner constants (src/bun/utils/whisper/engines/vad-slices.ts)
DEFAULT_VAD_SLICE_OPTIONS = {
    "max_slice_seconds": 30.0,
    "min_pause_ms": 98.0,
    "pad_ms": 200.0,
    "min_speech_ms": 250.0,
    "max_merge_gap_ms": 1500.0,
    "pause_below_speech_db": None,
}
FRAME_SECONDS = 0.01
QUIET_WINDOW_SECONDS = 0.1
NOISE_FLOOR_PERCENTILE = 0.1
SPEECH_LEVEL_PERCENTILE = 0.9
SILENCE_MARGIN_DB = 6.0
SPEECH_HEADROOM_DB = 10.0
LOUD_FRAME_DB = -30.0
DIGITAL_SILENCE_DB = -80.0
SILENT_CLIP_DB = -60.0
SPEECH_ONLY_GAP_SECONDS = 0.1

# ---------------------------------------------------------------------------
# WAV reading / writing & Codictate's exact planVadSlices / speechOnlyWav
# ---------------------------------------------------------------------------


def read_wav_samples(wav_path: str) -> tuple[list[float], int]:
    """Read 16-bit PCM or 32-bit float WAV and downmix to mono float [-1, 1].
    Matches `readWavSamples` in Codictate's vad-slices.ts.
    """
    data = Path(wav_path).read_bytes()
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"Not a RIFF/WAVE file: {wav_path}")

    fmt: dict[str, int] | None = None
    offset = 12
    n = len(data)
    while offset + 8 <= n:
        chunk_id = data[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
        body = offset + 8
        if chunk_id == b"fmt ":
            if body + 16 > n:
                raise ValueError("WAV fmt chunk truncated")
            encoding, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", data, body
            )
            if encoding == 65534 and chunk_size >= 40 and body + 26 <= n:
                encoding = struct.unpack_from("<H", data, body + 24)[0]
            fmt = {
                "encoding": encoding,
                "channels": channels,
                "sample_rate": sample_rate,
                "bits_per_sample": bits_per_sample,
            }
        elif chunk_id == b"data":
            if fmt is None:
                raise ValueError("WAV data chunk before fmt chunk")
            encoding = fmt["encoding"]
            channels = fmt["channels"]
            sample_rate = fmt["sample_rate"]
            bits = fmt["bits_per_sample"]
            pcm16 = encoding == 1 and bits == 16
            float32 = encoding == 3 and bits == 32
            if not (pcm16 or float32):
                raise ValueError(f"Unsupported WAV format {encoding} @ {bits}-bit")
            if channels < 1 or sample_rate < 1:
                raise ValueError(f"Invalid WAV {channels}ch @ {sample_rate}Hz")

            unfinished = chunk_size == 0 or chunk_size == 0xFFFFFFFF
            end = n if unfinished else min(n, body + chunk_size)
            bytes_per_sample = bits // 8
            frame_bytes = bytes_per_sample * channels
            frame_count = max(0, (end - body) // frame_bytes)
            raw_slice = data[body : body + frame_count * frame_bytes]

            if pcm16:
                arr = array.array("h")
                arr.frombytes(raw_slice)
                if sys.byteorder != "little":
                    arr.byteswap()
                if channels == 1:
                    samples = [v / 32768.0 for v in arr]
                else:
                    inv = 1.0 / (32768.0 * channels)
                    samples = [
                        sum(arr[i * channels : (i + 1) * channels]) * inv
                        for i in range(frame_count)
                    ]
            else:
                arr = array.array("f")
                arr.frombytes(raw_slice)
                if sys.byteorder != "little":
                    arr.byteswap()
                if channels == 1:
                    samples = list(arr)
                else:
                    inv = 1.0 / channels
                    samples = [
                        sum(arr[i * channels : (i + 1) * channels]) * inv
                        for i in range(frame_count)
                    ]
            return samples, sample_rate

        offset = body + chunk_size + (chunk_size % 2)

    raise ValueError(f"WAV missing fmt or data chunk: {wav_path}")


def wav_duration_seconds(wav_path: str) -> float:
    samples, sr = read_wav_samples(wav_path)
    return len(samples) / float(sr)


def write_pcm16_wav(path: str, samples: list[float], sample_rate: int) -> None:
    pcm = array.array("h")
    for s in samples:
        c = -1.0 if s < -1.0 else (1.0 if s > 1.0 else s)
        v = int(round(c * 32768.0)) if c < 0 else int(round(c * 32767.0))
        if v < -32768:
            v = -32768
        elif v > 32767:
            v = 32767
        pcm.append(v)
    if sys.byteorder != "little":
        pcm.byteswap()
    pcm_bytes = pcm.tobytes()
    data_bytes = len(pcm_bytes)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_bytes,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_bytes,
    )
    Path(path).write_bytes(header + pcm_bytes)


def speech_only_wav(
    wav_path: str, segments: list[tuple[int, int]], out_path: str
) -> bool:
    """Port of `speechOnlyWav` from Codictate's language-detection.ts."""
    samples, sr = read_wav_samples(wav_path)
    gap_len = int(round(SPEECH_ONLY_GAP_SECONDS * sr))
    kept: list[list[float]] = []
    n = len(samples)
    for start_s, end_s in segments:
        s0 = max(0, math.floor(start_s))
        s1 = min(n, math.ceil(end_s))
        if s1 > s0:
            kept.append(samples[s0:s1])
    if not kept:
        return False
    combined: list[float] = []
    gap = [0.0] * gap_len
    for idx, part in enumerate(kept):
        if idx > 0 and gap_len > 0:
            combined.extend(gap)
        combined.extend(part)
    write_pcm16_wav(out_path, combined, sr)
    return True


def _frame_loudness(
    samples: list[float], sample_rate: int, pause_below_speech_db: float | None
) -> dict[str, Any] | None:
    frame_length = max(1, int(round(sample_rate * FRAME_SECONDS)))
    n = len(samples)
    frame_count = math.ceil(n / frame_length)
    energy = [0.0] * frame_count
    levels = [0.0] * frame_count
    loudest = -math.inf

    for f in range(frame_count):
        start = f * frame_length
        end = min(n, start + frame_length)
        s = 0.0
        for v in samples[start:end]:
            s += v * v
        e = s / (end - start)
        energy[f] = e
        lvl = 10.0 * math.log10(max(e, 1e-20))
        levels[f] = lvl
        if lvl > loudest:
            loudest = lvl

    if not (loudest >= SILENT_CLIP_DB):
        return None

    audible = sorted(lvl for lvl in levels if lvl > DIGITAL_SILENCE_DB)
    if not audible:
        return None
    floor = audible[int(math.floor((len(audible) - 1) * NOISE_FLOOR_PERCENTILE))]
    if pause_below_speech_db is None:
        above_floor = floor + SILENCE_MARGIN_DB
    else:
        speech_lvl = audible[
            int(math.floor((len(audible) - 1) * SPEECH_LEVEL_PERCENTILE))
        ]
        above_floor = max(
            floor + SILENCE_MARGIN_DB, speech_lvl - pause_below_speech_db
        )
    threshold = min(above_floor, max(loudest - SPEECH_HEADROOM_DB, LOUD_FRAME_DB))
    silent = [1 if lvl < threshold else 0 for lvl in levels]
    return {"frame_length": frame_length, "energy": energy, "silent": silent}


def _loud_speech(
    loudness: dict[str, Any], min_pause_samples: int, sample_count: int
) -> list[dict[str, int]]:
    fl = loudness["frame_length"]
    silent = loudness["silent"]
    spans: list[dict[str, int]] = []
    f = 0
    nf = len(silent)
    while f < nf:
        if silent[f] == 1:
            f += 1
            continue
        end = f
        while end < nf and silent[end] == 0:
            end += 1
        span = {"start": f * fl, "end": min(sample_count, end * fl)}
        if spans and span["start"] - spans[-1]["end"] < min_pause_samples:
            spans[-1]["end"] = span["end"]
        else:
            spans.append(span)
        f = end
    return spans


def _longer(a: dict[str, Any] | None, b: dict[str, Any]) -> dict[str, Any]:
    if a is None:
        return b
    if b["length"] > a["length"] or (
        b["length"] == a["length"] and b["end"] > a["end"]
    ):
        return b
    return a


def _longest_silence(
    loudness: dict[str, Any], from_s: int, to_s: int, min_pause_samples: int
) -> dict[str, Any] | None:
    fl = loudness["frame_length"]
    silent = loudness["silent"]
    first = math.ceil(from_s / fl)
    last = math.floor(to_s / fl)
    longest: dict[str, Any] | None = None
    f = first
    while f < last:
        if silent[f] == 0:
            f += 1
            continue
        end = f
        while end < last and silent[end] == 1:
            end += 1
        length = (end - f) * fl
        if length >= min_pause_samples:
            centre = math.floor((f + end) * fl / 2)
            longest = _longer(
                longest,
                {
                    "end": centre,
                    "resume": centre,
                    "length": length,
                    "in_speech": True,
                },
            )
        f = end
    return longest


def _quietest_point(
    loudness: dict[str, Any],
    slice_start: int,
    from_s: int,
    to_s: int,
    sample_rate: int,
) -> int:
    fl = loudness["frame_length"]
    energy = loudness["energy"]
    first = math.ceil(from_s / fl)
    last = math.floor(to_s / fl)
    window = max(1, int(round(QUIET_WINDOW_SECONDS * sample_rate / fl)))
    if last - first < window:
        return max(slice_start + 1, last * fl)
    s = sum(energy[first : first + window])
    quietest = s
    quietest_start = first
    for i in range(first + 1, last - window + 1):
        s += energy[i + window - 1] - energy[i - 1]
        if s < quietest:
            quietest = s
            quietest_start = i
    return math.floor((quietest_start * 2 + window) * fl / 2)


def _cut_point(
    loudness: dict[str, Any],
    speech: list[dict[str, int]],
    next_idx: int,
    slice_start: int,
    cap: int,
    min_pause_samples: int,
    sample_rate: int,
) -> dict[str, Any]:
    from_s = slice_start + cap // 2
    to_s = slice_start + cap
    longest: dict[str, Any] | None = None
    i = next_idx
    while i < len(speech) and speech[i]["start"] < to_s:
        inside = _longest_silence(
            loudness,
            max(from_s, speech[i]["start"]),
            min(to_s, speech[i]["end"]),
            min_pause_samples,
        )
        if inside is not None:
            longest = _longer(longest, inside)
        if i + 1 < len(speech):
            following = speech[i + 1]
            if (
                speech[i]["end"] >= from_s
                and speech[i]["end"] <= to_s
                and following["start"] - speech[i]["end"] >= min_pause_samples
            ):
                longest = _longer(
                    longest,
                    {
                        "end": speech[i]["end"],
                        "resume": following["start"],
                        "length": following["start"] - speech[i]["end"],
                        "in_speech": False,
                    },
                )
        i += 1
    if longest is not None:
        return longest
    forced = _quietest_point(loudness, slice_start, from_s, to_s, sample_rate)
    return {"end": forced, "resume": forced, "length": 0, "in_speech": True}


def _speech_within(speech: list[dict[str, int]], span: dict[str, Any]) -> int:
    total = 0
    for region in speech:
        if region["start"] >= span["end"]:
            break
        total += max(
            0, min(region["end"], span["end"]) - max(region["start"], span["start"])
        )
    return total


def plan_vad_slices(
    samples: list[float],
    sample_rate: int,
    options: dict[str, Any] | None = None,
) -> list[dict[str, int]]:
    """Exact port of `planVadSlices` from Codictate's vad-slices.ts."""
    opts = {**DEFAULT_VAD_SLICE_OPTIONS, **(options or {})}
    loudness = _frame_loudness(samples, sample_rate, opts["pause_below_speech_db"])
    if loudness is None:
        return []

    def to_samples(ms: float) -> int:
        return max(0, int(round(ms / 1000.0 * sample_rate)))

    min_pause_samples = to_samples(opts["min_pause_ms"])
    pad = to_samples(opts["pad_ms"])
    cap = math.floor(opts["max_slice_seconds"] * sample_rate)
    speech_cap = math.floor(max(cap / 2, cap - 2 * pad))
    speech = _loud_speech(loudness, min_pause_samples, len(samples))
    if not speech:
        return []

    max_gap = to_samples(opts["max_merge_gap_ms"])
    planned: list[dict[str, Any]] = []
    nxt = 0
    start = speech[0]["start"]
    starts_at_cut = False
    while nxt < len(speech):
        last = nxt
        while (
            last + 1 < len(speech)
            and speech[last + 1]["start"] - speech[last]["end"] <= max_gap
        ):
            last += 1
        if speech[last]["end"] - start <= speech_cap:
            planned.append(
                {"start": start, "end": speech[last]["end"], "starts_at_cut": starts_at_cut}
            )
            nxt = last + 1
            if nxt < len(speech):
                start = speech[nxt]["start"]
                starts_at_cut = False
            continue
        cut = _cut_point(
            loudness, speech, nxt, start, speech_cap, min_pause_samples, sample_rate
        )
        planned.append({"start": start, "end": cut["end"], "starts_at_cut": starts_at_cut})
        start = cut["resume"]
        starts_at_cut = cut["in_speech"]
        while nxt < len(speech) and speech[nxt]["end"] <= start:
            nxt += 1

    min_speech = to_samples(opts["min_speech_ms"])
    kept = [
        sl
        for i, sl in enumerate(planned)
        if sl["starts_at_cut"]
        or (i + 1 < len(planned) and planned[i + 1]["starts_at_cut"])
        or _speech_within(speech, sl) >= min_speech
    ]
    midpoints = [
        (kept[i]["end"] + kept[i + 1]["start"]) // 2 for i in range(len(kept) - 1)
    ]
    out: list[dict[str, int]] = []
    for i, sl in enumerate(kept):
        s0 = max(sl["start"] - pad, midpoints[i - 1] if i > 0 else 0)
        s1 = min(sl["end"] + pad, midpoints[i] if i < len(midpoints) else len(samples))
        if s1 - s0 > cap:
            s1 = max(sl["end"], s0 + cap)
            s0 = max(s0, s1 - cap)
        out.append({"start_sample": int(s0), "end_sample": int(s1)})
    return out


def vad_import_json(slices: list[dict[str, int]], sample_rate: int) -> str:
    """Exact port of `vadImportJson` from Codictate's vad-slices.ts."""
    return json.dumps(
        {
            "crispasr_vad": {
                "version": 1,
                "kind": "chunks",
                "sample_rate": int(sample_rate),
                "num_slices": len(slices),
                "slices": [
                    {
                        "start": int(sl["start_sample"]),
                        "end": int(sl["end_sample"]),
                        "t0_cs": int(round(sl["start_sample"] / sample_rate * 100.0)),
                        "t1_cs": int(round(sl["end_sample"] / sample_rate * 100.0)),
                    }
                    for sl in slices
                ],
            }
        }
    )


# ---------------------------------------------------------------------------
# Codictate crispasr JSON parsing & transcript joining
# ---------------------------------------------------------------------------

_GLUED_SENTENCE_RE = re.compile(
    r"([a-zæøåäöüßéèêëàáâãçíìîïñóòôõúùûüýÿ][.!?])(?=[A-ZÆØÅÄÖÜÉÈÊËÀÁÂÃÇÍÌÎÏÑÓÒÔÕÚÙÛÜÝŸ])"
)
_BARE_NAN_INF_RE = re.compile(r"^-?(?:nan|inf(?:inity)?)", re.IGNORECASE)


def strict_json_text(raw_bytes: bytes) -> str:
    """Port of `strictJsonText` in crispasr-json.ts (sanitizes bare NaN/Inf and raw control chars)."""
    text = raw_bytes.decode("utf-8", errors="replace")
    out: list[str] = []
    in_str = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        code = ord(ch)
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            elif code < 32:
                out.append(f"\\u{code:04x}")
                i += 1
                continue
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch in "nNiI-":
            m = _BARE_NAN_INF_RE.match(text[i : i + 9])
            if m and (i == 0 or not text[i - 1].isalnum()):
                out.append("null")
                i += len(m.group(0))
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def join_transcript_pieces(pieces: list[str], separate_decodes: bool = False) -> str:
    """Port of `joinTranscriptPieces` from Codictate's timed-transcript.ts."""
    kept = [p for p in pieces if p.strip() != ""]
    if not kept:
        return ""
    leading_spaces = not separate_decodes and any(
        p[:1].isspace() for p in kept[1:]
    )
    out = kept[0]
    for p in kept[1:]:
        if leading_spaces or (out and out[-1].isspace()) or (p and p[0].isspace()):
            out += p
        else:
            out += " " + p
    return out.strip()


def parse_crispasr_transcript(json_path: str, decoding: str) -> dict[str, Any]:
    """Parse crispasr `-ojf` output JSON -> transcript, reported lang, and timing metadata."""
    raw_bytes = Path(json_path).read_bytes()
    root = json.loads(strict_json_text(raw_bytes))
    segs = root.get("transcription", [])
    if decoding == "nt-vad":
        pieces = [_GLUED_SENTENCE_RE.sub(r"\1 ", s.get("text", "")) for s in segs]
        text = join_transcript_pieces(pieces, separate_decodes=True)
    else:
        pieces = [s.get("text", "") for s in segs]
        text = join_transcript_pieces(pieces, separate_decodes=False)

    non_empty_segs = [s for s in segs if str(s.get("text", "")).strip() != ""]
    first_start_s: float | None = None
    last_end_s: float | None = None
    for s in non_empty_segs:
        off = s.get("offsets")
        if isinstance(off, dict):
            fr = off.get("from")
            to = off.get("to")
            if isinstance(fr, (int, float)) and fr >= 0:
                if first_start_s is None or fr / 1000.0 < first_start_s:
                    first_start_s = fr / 1000.0
            if isinstance(to, (int, float)) and to >= 0:
                if last_end_s is None or to / 1000.0 > last_end_s:
                    last_end_s = to / 1000.0

    reported_lang = None
    for candidate in (
        root.get("crispasr", {}).get("language_detected")
        if isinstance(root.get("crispasr"), dict)
        else None,
        root.get("crispasr", {}).get("language")
        if isinstance(root.get("crispasr"), dict)
        else None,
        root.get("result", {}).get("language")
        if isinstance(root.get("result"), dict)
        else None,
        root.get("params", {}).get("language")
        if isinstance(root.get("params"), dict)
        else None,
    ):
        if isinstance(candidate, str) and candidate:
            reported_lang = candidate
            break
    return {
        "text": text,
        "reported_lang": reported_lang,
        "num_segments": len(segs),
        "non_empty_segments": len(non_empty_segs),
        "first_seg_start_s": first_start_s,
        "last_seg_end_s": last_end_s,
    }


# ---------------------------------------------------------------------------
# Text normalization, WER, CER, ETPR, DTPR, prompt-echo & loop detectors
# ---------------------------------------------------------------------------

_PUNCT_SPACE_RE = re.compile(r"[-–—/]+")
_NON_WORD_RE = re.compile(r"[^\w\s']", re.UNICODE)
_DANISH_SPECIAL_CHARS = frozenset("æøå")


def normalize_text(text: str) -> str:
    """Danish-safe ASR normalization: NFC, lowercase, preserves æ/ø/å and internal apostrophes."""
    s = unicodedata.normalize("NFC", text).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = _PUNCT_SPACE_RE.sub(" ", s)
    s = _NON_WORD_RE.sub(" ", s)
    tokens = [tok.strip("'") for tok in s.split()]
    tokens = [tok for tok in tokens if tok]
    return " ".join(tokens)


def levenshtein_distance(seq_a: list[Any] | str, seq_b: list[Any] | str) -> int:
    """Classic O(min(m,n)) space Levenshtein edit distance."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, a in enumerate(seq_a, 1):
        curr = [i] + [0] * len(seq_b)
        for j, b in enumerate(seq_b, 1):
            cost = 0 if a == b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_wer_cer(ref: str, hyp: str) -> dict[str, Any]:
    ref_norm = normalize_text(ref)
    hyp_norm = normalize_text(hyp)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    if not ref_words:
        return {
            "has_reference": False,
            "ref_norm": ref_norm,
            "hyp_norm": hyp_norm,
            "ref_words": 0,
            "hyp_words": len(hyp_words),
            "word_edits": 0,
            "wer": None,
            "ref_chars": 0,
            "char_edits": 0,
            "cer": None,
        }
    word_edits = levenshtein_distance(ref_words, hyp_words)
    char_edits = levenshtein_distance(ref_norm, hyp_norm)
    return {
        "has_reference": True,
        "ref_norm": ref_norm,
        "hyp_norm": hyp_norm,
        "ref_words": len(ref_words),
        "hyp_words": len(hyp_words),
        "word_edits": word_edits,
        "wer": word_edits / len(ref_words),
        "ref_chars": len(ref_norm),
        "char_edits": char_edits,
        "cer": char_edits / len(ref_norm) if ref_norm else 0.0,
    }


# Common Danish words (used as exclusion list for auto-ETPR)
_DANISH_WORDS = {
    "jeg", "du", "han", "hun", "den", "det", "vi", "i", "de", "mig", "dig", "ham", "hende",
    "os", "jer", "dem", "min", "mit", "mine", "din", "dit", "dine", "sin", "sit", "sine",
    "vores", "jeres", "deres", "en", "et", "denne", "dette", "disse", "her", "der", "hvor",
    "hvad", "hvem", "hvilken", "hvilket", "hvilke", "hvorfor", "hvordan", "hvornår", "når",
    "hvis", "fordi", "men", "og", "eller", "så", "at", "om", "som", "til", "fra", "på", "af",
    "med", "for", "ved", "over", "under", "efter", "før", "mellem", "gennem", "mod", "hos",
    "uden", "ind", "ud", "op", "ned", "hen", "hjem", "ikke", "også", "bare", "lige", "kun",
    "altid", "aldrig", "ofte", "meget", "mere", "mest", "lidt", "mange", "flere", "alle",
    "alt", "noget", "nogen", "nogle", "ingen", "intet", "hele", "helt", "selv", "samme",
    "andre", "anden", "andet", "ny", "nyt", "nye", "sidste", "første", "næste", "god", "godt",
    "gode", "stor", "stort", "store", "lille", "små", "er", "var", "være", "været", "bliver",
    "blev", "blive", "blevet", "har", "havde", "have", "haft", "kan", "kunne", "skal", "skulle",
    "vil", "ville", "må", "måtte", "bør", "burde", "gør", "gjorde", "gøre", "gjort", "får",
    "fik", "få", "fået", "går", "gik", "gå", "gået", "kommer", "kom", "komme", "kommet",
    "ser", "se", "set", "siger", "sagde", "sige", "sagt", "vidste", "vide",
    "tager", "tog", "tage", "taget", "giver", "gav", "give", "givet", "finder", "fandt",
    "finde", "fundet", "laver", "lavede", "lave", "lavet", "bruger", "brugte", "bruge",
    "tænker", "tænkte", "tænke", "mener", "mente", "mene", "forstår", "forstod", "forstå",
    "hedder", "hed", "hedde", "installeret", "fejler", "tjekke", "tjekker", "flytte",
    "mødet", "morgen", "klokken", "ti", "sidder", "fast", "trafikken", "motorvejen", "hej",
    "overhovedet", "ting", "dag", "tid", "år", "gang", "vej", "mand", "folk", "verden",
    "del", "sted", "arbejde", "arbejder", "arbejdede", "serveren", "koden", "filen",
}

# Unambiguous Danish words (excluding English homographs like i/for/at/men/her/over/under/god/mine/man/fast/bare/far)
# Used for auto-DTPR on `en_to_da` clips when a manifest does not supply explicit `danish_terms`.
_UNAMBIGUOUS_DANISH_WORDS = {
    "jeg", "ikke", "også", "eller", "fordi", "hvad", "hvor", "hvem", "hvorfor", "hvordan",
    "hvornår", "når", "hvis", "skal", "skulle", "kan", "kunne", "vil", "ville", "bliver",
    "blev", "blive", "blevet", "har", "havde", "have", "haft", "vores", "deres", "jeres",
    "dette", "denne", "disse", "noget", "nogen", "nogle", "ingen", "intet", "meget", "mange",
    "flere", "altid", "aldrig", "ofte", "hele", "helt", "selv", "samme", "andre", "anden",
    "andet", "sidste", "første", "næste", "efter", "mellem", "gennem", "uden", "hjem", "lige",
    "siger", "sagde", "sige", "sagt", "laver", "lavede", "lave", "lavet", "bruger", "brugte",
    "bruge", "tænker", "tænkte", "tænke", "mener", "mente", "mene", "forstår", "forstod",
    "forstå", "hedder", "installeret", "fejler", "tjekke", "tjekker", "flytte", "mødet",
    "morgen", "klokken", "sidder", "trafikken", "motorvejen", "overhovedet", "arbejde",
    "arbejder", "arbejdede", "opdatering", "opdatere", "projektet", "koden", "filen",
    "fredag", "mandag", "tirsdag", "onsdag", "torsdag", "lørdag", "søndag", "ugen", "uge",
    "senere", "tidligere", "faktisk", "egentlig", "virkelig", "selvfølgelig", "desværre",
    "måske", "stadig", "allerede", "nemlig", "altså", "ligesom", "sammen", "tilbage",
    "videre", "færdig", "hurtigt", "langsomt", "nemt", "svært", "vigtigt", "bedre", "bedst",
    "værre", "værst", "større", "mindre", "gammel", "gamle", "rigtig", "rigtigt", "forkert",
    "sikker", "sikkert", "muligt", "umuligt", "spørgsmål", "problemet", "løsning", "løsningen",
    "fejl", "fejlen", "brugere", "brugerne", "kunden", "kunderne", "holdet", "kontoret",
    "skriv", "skrive", "skriver", "sende", "sender", "ringe", "ringer", "snakke", "snakker",
    "taler", "høre", "hører", "kigge", "kigger", "vise", "viser", "hjælpe", "hjælper",
    "vente", "venter", "starte", "starter", "stoppe", "stopper", "ændre", "ændrer",
    "tilføje", "fjerne", "gemme", "lukke", "åbne", "køre", "kører", "kommer", "komme",
    "kommet", "finder", "finde", "fundet", "giver", "give", "givet", "tager", "tage",
    "taget", "serveren", "systemet", "møder", "aftale", "aftalen", "besked", "beskeden",
    "svar", "svare", "svarer", "tidspunkt", "frokost", "eftermiddag", "formiddag", "aften",
    "imorgen", "idag", "igår", "tak", "hej", "hejsa", "venligst", "hilsen", "gerne",
    "hellere", "helst", "lidt", "meget", "nok", "vel", "jo", "da", "til", "fra", "med",
    "ved", "mod", "hos", "hvilken", "hvilket", "hvilke", "mig", "dig", "hende", "jer",
    "din", "dit", "dine", "mit", "sin", "sit", "sine", "alene", "nemmere", "bedste",
    "fungerer", "virker", "mangler", "behøver", "husker", "huske", "glemmer", "glemme",
}

_DANISH_SUFFIXES = ("erne", "elsen", "ningen", "heden", "heder", "skabet")

# High-confidence English / Danglish technical & conversational terms for auto-ETPR
_KNOWN_ENGLISH_DANGLISH_TERMS = {
    "app", "api", "aws", "azure", "backend", "before", "branch", "branches", "bug", "bugs",
    "build", "cache", "ci", "cd", "cli", "cloud", "cluster", "code", "commit", "commits",
    "container", "cpu", "cron", "dashboard", "data", "database", "debug", "debugging",
    "default", "deploy", "deploye", "deployer", "deployed", "deployment", "dev", "devops",
    "diff", "docker", "docs", "dotspeak", "codictate", "endpoint", "env", "error", "feature",
    "feedback", "fix", "fixes", "flow", "framework", "frontend", "function", "git", "github",
    "gitlab", "gpu", "hotfix", "issue", "issues", "json", "kubernetes", "k8s", "latency",
    "latest", "library", "lint", "llm", "log", "logging", "logs", "main", "master", "meeting",
    "meetings", "memory", "merge", "merged", "merging", "metrics", "microservice", "ml",
    "mock", "model", "models", "monitoring", "node", "npm", "onboarding", "our", "package",
    "patch", "performance", "pipeline", "pipelines", "please", "pod", "pr", "prod",
    "production", "prompt", "pull", "push", "pushe", "pusher", "pushed", "python", "query",
    "queue", "react", "refactor", "refactoring", "release", "releases", "repo", "repository",
    "request", "requests", "review", "roadmap", "rollback", "runtime", "scale", "scaling",
    "schema", "script", "sdk", "server", "service", "setup", "slack", "sprint", "sql",
    "ssh", "stack", "staging", "standup", "startup", "state", "stream", "streaming", "sync",
    "tag", "team", "test", "testing", "tests", "the", "thread", "ticket", "timeout", "to",
    "token", "tokens", "tool", "trace", "training", "trigger", "typescript", "ui", "unit",
    "update", "upgrade", "upload", "user", "ux", "version", "webhook", "whisper", "workflow",
    "workspace", "yaml",
}


def normalize_bucket_name(raw_bucket: str) -> str:
    """Normalize common bucket aliases to canonical names."""
    low = raw_bucket.strip().lower().replace("-", "_")
    aliases = {
        "podcast_danglish": "real_podcast_danglish",
        "real_podcast": "real_podcast_danglish",
        "podcast": "real_podcast_danglish",
        "en2da": "en_to_da",
        "english_to_danish": "en_to_da",
        "en_da": "en_to_da",
        "en_accented": "accented_en",
        "voxpopuli_en": "accented_en",
        "voxpopuli_en_accented": "accented_en",
        "hard_codeswitch": "hard_codeswitch_danglish",
        "heavy_codeswitch": "hard_codeswitch_danglish",
    }
    return aliases.get(low, low)


def infer_bucket(item_id: str, audio_path: str, ref_text: str) -> str:
    """Infer evaluation bucket when not explicitly provided in a manifest."""
    id_low = item_id.lower().replace("-", "_")
    dir_low = Path(audio_path).parent.name.lower().replace("-", "_")

    # 1. Check clip ID first so pure_da / pure_en / en_to_da inside mixed dirs classify accurately
    if "en_to_da" in id_low or "en2da" in id_low or "english_to_danish" in id_low:
        return "en_to_da"
    if "podcast" in id_low:
        return "real_podcast_danglish"
    if "hard" in id_low or "heavy" in id_low or "codeswitch" in id_low:
        return "hard_codeswitch_danglish"
    if "accented" in id_low or "voxpopuli" in id_low:
        return "accented_en"
    if id_low.startswith("da_") or "pure_da" in id_low or "coral" in id_low:
        return "pure_da"
    if id_low.startswith("en_") or "pure_en" in id_low:
        return "pure_en"
    if "danglish" in id_low:
        return "danglish"

    # 2. Fall back to parent directory name
    if "en_to_da" in dir_low or "en2da" in dir_low:
        return "en_to_da"
    if "podcast" in dir_low:
        return "real_podcast_danglish"
    if "hard" in dir_low or "heavy" in dir_low or "codeswitch" in dir_low:
        return "hard_codeswitch_danglish"
    if "accented" in dir_low or "voxpopuli" in dir_low:
        return "accented_en"
    if "fleurs_da" in dir_low or "coral" in dir_low or "pure_da" in dir_low:
        return "pure_da"
    if "fleurs_en" in dir_low or "pure_en" in dir_low:
        return "pure_en"
    if "danglish" in dir_low:
        return "danglish"
    return "general"


def auto_extract_english_terms(ref_text: str, bucket: str) -> list[str]:
    """Automatically extract English/Danglish terms from a Danglish reference sentence
    when no explicit `english_terms` list is supplied in a manifest.
    """
    if not ref_text or bucket in ("pure_da", "pure_en", "accented_en"):
        return []
    tokens = normalize_text(ref_text).split()
    terms: list[str] = []
    for tok in tokens:
        if tok in _DANISH_WORDS:
            continue
        if tok in _KNOWN_ENGLISH_DANGLISH_TERMS:
            terms.append(tok)
    return terms


def auto_extract_danish_terms(ref_text: str, bucket: str) -> list[str]:
    """Automatically extract non-trivial Danish words (æ/ø/å + unambiguous Danish words)
    on `en_to_da` clips when no explicit `danish_terms` list is supplied in a manifest.
    """
    if not ref_text or bucket != "en_to_da":
        return []
    tokens = normalize_text(ref_text).split()
    terms: list[str] = []
    for tok in tokens:
        if tok in _KNOWN_ENGLISH_DANGLISH_TERMS:
            continue
        has_da_char = any(ch in _DANISH_SPECIAL_CHARS for ch in tok)
        is_known_da = tok in _UNAMBIGUOUS_DANISH_WORDS
        has_da_suffix = len(tok) >= 6 and tok.endswith(_DANISH_SUFFIXES)
        if has_da_char or is_known_da or has_da_suffix:
            terms.append(tok)
    return terms


def _find_subsequence(haystack: list[str], needle: list[str], used: list[bool]) -> int:
    """Find unused occurrence of token sequence `needle` in `haystack`."""
    m = len(needle)
    if m == 0:
        return -1
    for i in range(len(haystack) - m + 1):
        if any(used[i : i + m]):
            continue
        if haystack[i : i + m] == needle:
            return i
    return -1


def compute_term_preservation(
    hyp: str, terms: list[str], prefix: str = "etpr"
) -> dict[str, Any]:
    """Compute Term Preservation Rate (exact & compound-tolerant) for ETPR or DTPR."""
    key_exact = f"{prefix}_exact"
    key_relaxed = f"{prefix}_relaxed"
    if not terms:
        return {
            "total_terms": 0,
            "matched_exact": 0,
            "matched_relaxed": 0,
            key_exact: None,
            key_relaxed: None,
            "terms": [],
            "hits_exact": [],
            "misses_exact": [],
            "misses_relaxed": [],
        }

    hyp_norm = normalize_text(hyp)
    hyp_tokens = hyp_norm.split()
    hyp_joined = "".join(hyp_tokens)

    used_exact = [False] * len(hyp_tokens)
    hits_exact: list[str] = []
    misses_exact: list[str] = []
    misses_relaxed: list[str] = []
    matched_exact = 0
    matched_relaxed = 0

    norm_terms = [normalize_text(t) for t in terms if normalize_text(t)]
    for term in norm_terms:
        t_toks = term.split()
        idx = _find_subsequence(hyp_tokens, t_toks, used_exact)
        if idx >= 0:
            for k in range(idx, idx + len(t_toks)):
                used_exact[k] = True
            matched_exact += 1
            matched_relaxed += 1
            hits_exact.append(term)
        else:
            misses_exact.append(term)
            t_compact = "".join(t_toks)
            if len(t_compact) >= 4 and t_compact in hyp_joined:
                matched_relaxed += 1
            else:
                misses_relaxed.append(term)

    total = len(norm_terms)
    return {
        "total_terms": total,
        "matched_exact": matched_exact,
        "matched_relaxed": matched_relaxed,
        key_exact: matched_exact / total if total else None,
        key_relaxed: matched_relaxed / total if total else None,
        "terms": norm_terms,
        "hits_exact": hits_exact,
        "misses_exact": misses_exact,
        "misses_relaxed": misses_relaxed,
    }


def compute_etpr(hyp: str, english_terms: list[str]) -> dict[str, Any]:
    return compute_term_preservation(hyp, english_terms, prefix="etpr")


def compute_dtpr(hyp: str, danish_terms: list[str]) -> dict[str, Any]:
    return compute_term_preservation(hyp, danish_terms, prefix="dtpr")


_PROMPT_ECHO_PHRASES = [
    "dette er en diktering",
    "skriver i hele sætninger",
    "med kommaer hvor jeg holder pause",
    "hvor jeg holder pause",
    "this is a dictation",
    "write in full sentences",
    "with commas where i pause",
    "commas where i pause",
]


def detect_hallucination_flags(
    ref: str, hyp: str, prompt_used: str | None
) -> dict[str, Any]:
    """Check for prompt echoing, repetition loops, and runaway hallucinations."""
    ref_norm = normalize_text(ref)
    hyp_norm = normalize_text(hyp)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()

    # 1. Prompt echo check
    prompt_echo_matches: list[str] = []
    phrases_to_check = list(_PROMPT_ECHO_PHRASES)
    if prompt_used:
        p_words = normalize_text(prompt_used).split()
        for n in (4, 3):
            for i in range(len(p_words) - n + 1):
                phrases_to_check.append(" ".join(p_words[i : i + n]))
    for phrase in dict.fromkeys(phrases_to_check):
        if phrase in hyp_norm and (not ref_norm or phrase not in ref_norm):
            prompt_echo_matches.append(phrase)

    # 2. Consecutive word / n-gram / sentence repetition loop check
    rep_reasons: list[str] = []
    run = 1
    for i in range(1, len(hyp_words)):
        if hyp_words[i] == hyp_words[i - 1]:
            run += 1
            if run == 4:
                rep_reasons.append(f"word_repeat_4x:{hyp_words[i]}")
        else:
            run = 1

    # Consecutive n-gram (2..12 words) repeated >= 3x
    for n in range(2, 13):
        if len(hyp_words) < n * 3:
            continue
        i = 0
        while i <= len(hyp_words) - n * 3:
            gram = hyp_words[i : i + n]
            if (
                hyp_words[i + n : i + 2 * n] == gram
                and hyp_words[i + 2 * n : i + 3 * n] == gram
            ):
                rep_reasons.append(f"ngram_{n}_repeat_3x:{' '.join(gram[:6])}")
                break
            i += 1
        if rep_reasons:
            break

    # Consecutive duplicate sentences (>= 3 identical sentences of >= 4 words)
    if not rep_reasons:
        sents = [
            normalize_text(s)
            for s in re.split(r"[.!?]+", hyp)
            if len(normalize_text(s).split()) >= 4
        ]
        s_run = 1
        for i in range(1, len(sents)):
            if sents[i] == sents[i - 1]:
                s_run += 1
                if s_run == 3:
                    rep_reasons.append(f"sentence_repeat_3x:{sents[i][:50]}")
                    break
            else:
                s_run = 1

    # Global trigram/4-gram dominance on medium & long transcripts
    if len(hyp_words) >= 20:
        trigrams = [tuple(hyp_words[i : i + 3]) for i in range(len(hyp_words) - 2)]
        top_gram, top_cnt = Counter(trigrams).most_common(1)[0]
        if top_cnt >= 4 and (top_cnt * 3) / len(hyp_words) > 0.35:
            rep_reasons.append(f"trigram_dominance:{' '.join(top_gram)}({top_cnt}x)")
    if len(hyp_words) >= 80:
        fourgrams = [tuple(hyp_words[i : i + 4]) for i in range(len(hyp_words) - 3)]
        top4, cnt4 = Counter(fourgrams).most_common(1)[0]
        if cnt4 >= 6 and (cnt4 * 4) / len(hyp_words) > 0.15:
            rep_reasons.append(f"4gram_saturation:{' '.join(top4)}({cnt4}x)")

    # 3. Runaway length anomaly (when reference exists)
    length_ratio = (len(hyp_words) / len(ref_words)) if ref_words else None
    runaway = bool(ref_words) and len(hyp_words) > max(
        int(2.5 * len(ref_words)), len(ref_words) + 20
    )

    return {
        "prompt_echo": len(prompt_echo_matches) > 0,
        "prompt_echo_matches": prompt_echo_matches[:5],
        "repetition_loop": len(rep_reasons) > 0,
        "repetition_reasons": rep_reasons,
        "runaway_length": runaway,
        "length_ratio": round(length_ratio, 3) if length_ratio is not None else None,
    }


# ---------------------------------------------------------------------------
# crispasr execution engine & Silero speech-activity profiler (long-audio)
# ---------------------------------------------------------------------------


def _run_subprocess(
    argv: list[str], timeout_s: float = 600.0
) -> tuple[int, str, str, float]:
    env = os.environ.copy()
    env["LC_ALL"] = "en_US.UTF-8"
    env["LANG"] = "en_US.UTF-8"
    t0 = time.perf_counter()
    proc = subprocess.run(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout_s,
    )
    elapsed = time.perf_counter() - t0
    return proc.returncode, proc.stdout, proc.stderr, elapsed


def resolve_prompt(
    language_arg: str, prompt_mode: str, custom_prompt: str | None
) -> str | None:
    if prompt_mode == "none":
        return None
    if prompt_mode == "custom":
        return custom_prompt
    return DICTATION_PROMPT.get(language_arg)


def profile_speech_activity_silero(
    crispasr_bin: str, silero_vad: str, audio_path: str
) -> dict[str, Any]:
    """Run Silero VAD raw export to measure true speech activity span & voiced duration."""
    with tempfile.TemporaryDirectory(prefix="codictate-vadprof-") as tmpdir:
        vad_json = os.path.join(tmpdir, "speech.json")
        argv = [
            crispasr_bin,
            "-f",
            audio_path,
            "--no-prints",
            "--vad",
            "-vm",
            silero_vad,
            "-vt",
            VAD_THRESHOLD,
            "--vad-export-raw",
            vad_json,
        ]
        rc, _, err, _ = _run_subprocess(argv)
        if rc != 0 or not os.path.exists(vad_json):
            return {
                "ok": False,
                "error": f"silero_profile_failed(rc={rc}): {err.strip()[:200]}",
                "first_speech_start_s": None,
                "last_speech_end_s": None,
                "voiced_speech_s": 0.0,
                "num_speech_segments": 0,
            }
        root = json.loads(Path(vad_json).read_text("utf-8"))
        vad = root["crispasr_vad"]
        sr = float(vad["sample_rate"])
        slices = [s for s in vad["slices"] if s["end"] > s["start"]]
        if not slices:
            return {
                "ok": True,
                "error": None,
                "first_speech_start_s": None,
                "last_speech_end_s": None,
                "voiced_speech_s": 0.0,
                "num_speech_segments": 0,
            }
        first_s = slices[0]["start"] / sr
        last_s = slices[-1]["end"] / sr
        voiced_s = sum((s["end"] - s["start"]) / sr for s in slices)
        return {
            "ok": True,
            "error": None,
            "first_speech_start_s": round(first_s, 3),
            "last_speech_end_s": round(last_s, 3),
            "voiced_speech_s": round(voiced_s, 3),
            "num_speech_segments": len(slices),
        }


def compute_long_audio_coverage(
    *,
    audio_duration_s: float,
    speech_profile: dict[str, Any] | None,
    last_seg_end_s: float | None,
    num_slices: int,
    non_empty_segments: int,
    hyp_words: int,
    ref_words: int,
    decoding: str,
) -> dict[str, Any]:
    """Compute spoken coverage, dropped-tail, and early-stop diagnostics for long audio."""
    last_speech_end_s = (
        speech_profile.get("last_speech_end_s") if speech_profile else None
    )
    voiced_speech_s = (
        speech_profile.get("voiced_speech_s", 0.0) if speech_profile else 0.0
    )

    dropped_tail_s: float | None = None
    tail_coverage: float | None = None
    if last_speech_end_s and last_speech_end_s > 0 and last_seg_end_s is not None:
        dropped_tail_s = round(max(0.0, last_speech_end_s - last_seg_end_s), 3)
        tail_coverage = round(min(1.0, last_seg_end_s / last_speech_end_s), 4)

    wpm = round(hyp_words / (audio_duration_s / 60.0), 1) if audio_duration_s > 0 else 0.0
    wpsm = round(hyp_words / (voiced_speech_s / 60.0), 1) if voiced_speech_s > 0 else None
    word_cov = round(hyp_words / ref_words, 4) if ref_words > 0 else None
    slice_cov = (
        round(min(1.0, non_empty_segments / num_slices), 4)
        if decoding == "nt-vad" and num_slices > 0
        else None
    )

    early_stop_reasons: list[str] = []
    if hyp_words == 0 and (voiced_speech_s >= 1.0 or ref_words > 0):
        early_stop_reasons.append("empty_transcript")
    if (
        dropped_tail_s is not None
        and last_speech_end_s is not None
        and last_speech_end_s >= 30.0
        and (dropped_tail_s > 12.0 or (tail_coverage is not None and tail_coverage < 0.85))
    ):
        early_stop_reasons.append(
            f"dropped_tail:{dropped_tail_s:.1f}s(cov={tail_coverage*100:.1f}%)"
        )
    if word_cov is not None and word_cov < 0.70:
        early_stop_reasons.append(f"low_ref_word_coverage:{word_cov*100:.1f}%")
    if (
        ref_words == 0
        and voiced_speech_s >= 30.0
        and wpsm is not None
        and wpsm < 60.0
    ):
        early_stop_reasons.append(f"low_speech_density:{wpsm:.1f}_wpsm")
    if decoding == "nt-vad" and num_slices >= 3 and non_empty_segments < num_slices:
        early_stop_reasons.append(
            f"missing_ntvad_slices:{non_empty_segments}/{num_slices}"
        )

    return {
        "last_speech_end_s": last_speech_end_s,
        "voiced_speech_s": voiced_speech_s if speech_profile else None,
        "last_transcript_end_s": round(last_seg_end_s, 3) if last_seg_end_s is not None else None,
        "dropped_tail_s": dropped_tail_s,
        "tail_coverage": tail_coverage,
        "wpm": wpm,
        "wpsm": wpsm,
        "word_coverage": word_cov,
        "slice_coverage": slice_cov,
        "early_stop": len(early_stop_reasons) > 0,
        "early_stop_reasons": early_stop_reasons,
    }


def detect_language_codictate(
    crispasr_bin: str,
    silero_vad: str,
    model_path: str,
    audio_path: str,
    threads: int,
    work_dir: str,
) -> tuple[str | None, float, str]:
    """Exact replica of Codictate's two-step language detection."""
    t0 = time.perf_counter()
    vad_json = os.path.join(work_dir, "transcript-speech.json")
    speech_wav = os.path.join(work_dir, "transcript-speech.wav")

    vad_argv = [
        crispasr_bin,
        "-f",
        audio_path,
        "--no-prints",
        "--vad",
        "-vm",
        silero_vad,
        "-vt",
        VAD_THRESHOLD,
        "--vad-export-raw",
        vad_json,
    ]
    rc, _, err, _ = _run_subprocess(vad_argv)
    if rc != 0 or not os.path.exists(vad_json):
        return None, time.perf_counter() - t0, f"vad_failed(rc={rc}): {err.strip()[:200]}"

    try:
        vad_root = json.loads(Path(vad_json).read_text("utf-8"))
        slices = vad_root["crispasr_vad"]["slices"]
        segments = [(int(s["start"]), int(s["end"])) for s in slices if s["end"] > s["start"]]
    except Exception as exc:
        return None, time.perf_counter() - t0, f"vad_parse_error: {exc}"

    if not segments:
        return None, time.perf_counter() - t0, "no_speech_in_vad"

    if not speech_only_wav(audio_path, segments, speech_wav):
        return None, time.perf_counter() - t0, "empty_speech_wav"

    lid_argv = [
        crispasr_bin,
        "-t",
        str(threads),
        "-f",
        speech_wav,
        "--no-prints",
        "-dl",
        "--lid-backend",
        "whisper",
        "--lid-model",
        model_path,
    ]
    rc2, out2, err2, _ = _run_subprocess(lid_argv)
    elapsed = time.perf_counter() - t0
    if rc2 != 0:
        return None, elapsed, f"lid_failed(rc={rc2}): {err2.strip()[:200]}"

    m = re.search(r"^lang=([^\s]+)", out2, re.MULTILINE)
    if not m or m.group(1) == "auto":
        return None, elapsed, f"lid_unreadable(stdout={out2.strip()[:120]})"
    return m.group(1), elapsed, "ok"


def transcribe_clip(
    *,
    crispasr_bin: str,
    silero_vad: str,
    model_path: str,
    audio_path: str,
    decoding: str,
    language: str,
    prompt_mode: str,
    custom_prompt: str | None,
    threads: int,
    beam_size: int,
    two_step_lid: bool,
) -> dict[str, Any]:
    """Transcribe a single WAV clip using Codictate's exact `crispasr` pipeline."""
    with tempfile.TemporaryDirectory(prefix="codictate-eval-") as tmpdir:
        json_base = os.path.join(tmpdir, "transcript")
        json_path = f"{json_base}.json"
        slices_path = os.path.join(tmpdir, "slices.json")

        effective_lang = language
        detected_lang: str | None = None
        lid_time_s = 0.0
        lid_note = "skipped"

        should_lid = (
            two_step_lid
            and language == "auto"
            and decoding in ("nt-vad", "timestamps")
            and (decoding == "timestamps" or prompt_mode != "none")
        )
        if should_lid:
            detected_lang, lid_time_s, lid_note = detect_language_codictate(
                crispasr_bin=crispasr_bin,
                silero_vad=silero_vad,
                model_path=model_path,
                audio_path=audio_path,
                threads=threads,
                work_dir=tmpdir,
            )
            if detected_lang:
                effective_lang = detected_lang
            elif lid_note in ("no_speech_in_vad", "empty_speech_wav"):
                return {
                    "transcript": "",
                    "detected_language": None,
                    "effective_language": "auto",
                    "prompt_used": None,
                    "lid_note": lid_note,
                    "t_lid_s": lid_time_s,
                    "t_vad_slice_s": 0.0,
                    "t_decode_s": 0.0,
                    "t_total_s": lid_time_s,
                    "num_segments": 0,
                    "non_empty_segments": 0,
                    "first_seg_start_s": None,
                    "last_seg_end_s": None,
                    "num_slices": 0,
                    "argv": [],
                    "error": None,
                }

        vad_slice_time_s = 0.0
        num_slices = 0
        if decoding == "nt-vad":
            ts0 = time.perf_counter()
            samples, sr = read_wav_samples(audio_path)
            slices = plan_vad_slices(samples, sr)
            vad_slice_time_s = time.perf_counter() - ts0
            num_slices = len(slices)
            if not slices:
                return {
                    "transcript": "",
                    "detected_language": detected_lang,
                    "effective_language": effective_lang,
                    "prompt_used": None,
                    "lid_note": lid_note,
                    "t_lid_s": lid_time_s,
                    "t_vad_slice_s": vad_slice_time_s,
                    "t_decode_s": 0.0,
                    "t_total_s": lid_time_s + vad_slice_time_s,
                    "num_segments": 0,
                    "non_empty_segments": 0,
                    "first_seg_start_s": None,
                    "last_seg_end_s": None,
                    "num_slices": 0,
                    "argv": [],
                    "error": None,
                }
            Path(slices_path).write_text(vad_import_json(slices, sr), encoding="utf-8")

        argv = [crispasr_bin]
        if decoding == "cohere":
            argv += ["--backend", "cohere"]
        elif decoding == "cohere_v2":
            argv += ["--backend", "cohere_v2"]
        elif decoding == "nt-vad":
            argv += ["--backend", "whisper"]

        argv += [
            "-m",
            model_path,
            "-t",
            str(threads),
            "--language",
            effective_lang,
            "-f",
            audio_path,
            "--no-prints",
        ]

        prompt_used: str | None = None
        if decoding == "timestamps":
            argv += ["--vad", "-vm", silero_vad, "-vt", VAD_THRESHOLD]
            if beam_size > 1:
                argv += ["-bs", str(beam_size)]
            prompt_used = resolve_prompt(effective_lang, prompt_mode, custom_prompt)
            if prompt_used is not None:
                argv += ["--prompt", prompt_used]
        elif decoding == "nt-vad":
            argv += ["-nt", "--vad-import", slices_path, "-sns"]
            if beam_size > 1:
                argv += ["-bs", str(beam_size)]
            prompt_used = resolve_prompt(effective_lang, prompt_mode, custom_prompt)
            if prompt_used is not None:
                argv += ["--prompt", prompt_used]
        elif decoding == "cohere":
            argv += ["-nt"]
        elif decoding == "cohere_v2":
            argv += ["--transcript-mode", "clean"]

        argv += ["-ojf", "-of", json_base]

        rc, out, err, decode_time_s = _run_subprocess(argv)
        total_time_s = lid_time_s + vad_slice_time_s + decode_time_s

        if rc != 0:
            return {
                "transcript": "",
                "detected_language": detected_lang,
                "effective_language": effective_lang,
                "prompt_used": prompt_used,
                "lid_note": lid_note,
                "t_lid_s": lid_time_s,
                "t_vad_slice_s": vad_slice_time_s,
                "t_decode_s": decode_time_s,
                "t_total_s": total_time_s,
                "num_segments": 0,
                "non_empty_segments": 0,
                "first_seg_start_s": None,
                "last_seg_end_s": None,
                "num_slices": num_slices,
                "argv": argv,
                "error": f"crispasr rc={rc}: {err.strip()[:400]}",
            }

        if not os.path.exists(json_path):
            if "no speech detected" in err.lower():
                return {
                    "transcript": "",
                    "detected_language": detected_lang,
                    "effective_language": effective_lang,
                    "prompt_used": prompt_used,
                    "lid_note": lid_note,
                    "t_lid_s": lid_time_s,
                    "t_vad_slice_s": vad_slice_time_s,
                    "t_decode_s": decode_time_s,
                    "t_total_s": total_time_s,
                    "num_segments": 0,
                    "non_empty_segments": 0,
                    "first_seg_start_s": None,
                    "last_seg_end_s": None,
                    "num_slices": num_slices,
                    "argv": argv,
                    "error": None,
                }
            return {
                "transcript": "",
                "detected_language": detected_lang,
                "effective_language": effective_lang,
                "prompt_used": prompt_used,
                "lid_note": lid_note,
                "t_lid_s": lid_time_s,
                "t_vad_slice_s": vad_slice_time_s,
                "t_decode_s": decode_time_s,
                "t_total_s": total_time_s,
                "num_segments": 0,
                "non_empty_segments": 0,
                "first_seg_start_s": None,
                "last_seg_end_s": None,
                "num_slices": num_slices,
                "argv": argv,
                "error": f"missing json output: {err.strip()[:400]}",
            }

        parsed = parse_crispasr_transcript(json_path, decoding)
        return {
            "transcript": parsed["text"],
            "detected_language": detected_lang or parsed["reported_lang"],
            "effective_language": effective_lang,
            "prompt_used": prompt_used,
            "lid_note": lid_note,
            "t_lid_s": lid_time_s,
            "t_vad_slice_s": vad_slice_time_s,
            "t_decode_s": decode_time_s,
            "t_total_s": total_time_s,
            "num_segments": parsed["num_segments"],
            "non_empty_segments": parsed["non_empty_segments"],
            "first_seg_start_s": parsed["first_seg_start_s"],
            "last_seg_end_s": parsed["last_seg_end_s"],
            "num_slices": num_slices,
            "argv": argv,
            "error": None,
        }


# ---------------------------------------------------------------------------
# Dataset loading (directory, JSONL/JSON manifest, or standalone .wav files)
# ---------------------------------------------------------------------------


def load_dataset(
    inputs: list[str],
    bucket_override: str | None = None,
    allow_unreferenced_wav: bool = False,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for raw_inp in inputs:
        p = Path(raw_inp).expanduser().resolve()
        if p.is_dir():
            dataset_name = p.name
            for wav_path in sorted(p.glob("*.wav")):
                txt_path = wav_path.with_suffix(".txt")
                if not txt_path.exists():
                    if not allow_unreferenced_wav:
                        continue
                    ref = ""
                else:
                    ref = txt_path.read_text(encoding="utf-8").strip()
                item_id = wav_path.stem
                bucket = normalize_bucket_name(
                    bucket_override or infer_bucket(item_id, str(wav_path), ref)
                )
                items.append(
                    {
                        "id": item_id,
                        "dataset": dataset_name,
                        "bucket": bucket,
                        "audio_path": str(wav_path),
                        "reference": ref,
                        "english_terms": auto_extract_english_terms(ref, bucket),
                        "danish_terms": auto_extract_danish_terms(ref, bucket),
                    }
                )
        elif p.is_file() and p.suffix.lower() == ".wav":
            txt_path = p.with_suffix(".txt")
            ref = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else ""
            item_id = p.stem
            bucket = normalize_bucket_name(
                bucket_override or infer_bucket(item_id, str(p), ref)
            )
            items.append(
                {
                    "id": item_id,
                    "dataset": p.parent.name,
                    "bucket": bucket,
                    "audio_path": str(p),
                    "reference": ref,
                    "english_terms": auto_extract_english_terms(ref, bucket),
                    "danish_terms": auto_extract_danish_terms(ref, bucket),
                }
            )
        elif p.is_file() and p.suffix.lower() in (".jsonl", ".json"):
            base_dir = p.parent
            dataset_name = p.stem
            if p.suffix.lower() == ".json":
                parsed = json.loads(p.read_text(encoding="utf-8"))
                records = parsed if isinstance(parsed, list) else parsed.get("items", [])
            else:
                records = [
                    json.loads(ln)
                    for ln in p.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            for idx, rec in enumerate(records):
                audio_rel = (
                    rec.get("audio_path")
                    or rec.get("audio")
                    or rec.get("wav")
                    or rec.get("path")
                )
                if not audio_rel:
                    raise ValueError(f"Record {idx} in {p} missing audio path")
                audio_p = Path(audio_rel)
                if not audio_p.is_absolute():
                    audio_p = (base_dir / audio_p).resolve()
                ref = (
                    rec.get("reference")
                    or rec.get("text")
                    or rec.get("transcript")
                    or rec.get("ref")
                    or ""
                ).strip()
                item_id = str(rec.get("id") or audio_p.stem)
                bucket = normalize_bucket_name(
                    bucket_override
                    or rec.get("bucket")
                    or infer_bucket(item_id, str(audio_p), ref)
                )
                en_terms = (
                    rec["english_terms"]
                    if "english_terms" in rec and rec["english_terms"] is not None
                    else auto_extract_english_terms(ref, bucket)
                )
                da_terms = (
                    rec["danish_terms"]
                    if "danish_terms" in rec and rec["danish_terms"] is not None
                    else auto_extract_danish_terms(ref, bucket)
                )
                items.append(
                    {
                        "id": item_id,
                        "dataset": rec.get("dataset") or dataset_name,
                        "bucket": bucket,
                        "audio_path": str(audio_p),
                        "reference": ref,
                        "english_terms": en_terms,
                        "danish_terms": da_terms,
                    }
                )
        else:
            raise ValueError(f"Unsupported input path: {raw_inp}")
    return items


# ---------------------------------------------------------------------------
# Aggregation & Markdown reporting
# ---------------------------------------------------------------------------


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ref_rows = [r for r in rows if r["has_reference"]]
    total_word_edits = sum(r["word_edits"] for r in ref_rows)
    total_ref_words = sum(r["ref_words"] for r in ref_rows)
    total_char_edits = sum(r["char_edits"] for r in ref_rows)
    total_ref_chars = sum(r["ref_chars"] for r in ref_rows)
    total_audio_s = sum(r["audio_duration_s"] for r in rows)
    total_wall_s = sum(r["t_total_s"] for r in rows)
    total_decode_s = sum(r["t_decode_s"] for r in rows)
    total_lid_s = sum(r["t_lid_s"] for r in rows)

    etpr_total = sum(r["etpr"]["total_terms"] for r in rows)
    etpr_exact_m = sum(r["etpr"]["matched_exact"] for r in rows)
    etpr_relaxed_m = sum(r["etpr"]["matched_relaxed"] for r in rows)

    dtpr_total = sum(r["dtpr"]["total_terms"] for r in rows)
    dtpr_exact_m = sum(r["dtpr"]["matched_exact"] for r in rows)
    dtpr_relaxed_m = sum(r["dtpr"]["matched_relaxed"] for r in rows)

    prompt_echoes = sum(1 for r in rows if r["flags"]["prompt_echo"])
    rep_loops = sum(1 for r in rows if r["flags"]["repetition_loop"])
    runaways = sum(1 for r in rows if r["flags"]["runaway_length"])
    early_stops = sum(
        1 for r in rows if r.get("long_audio") and r["long_audio"]["early_stop"]
    )
    errors = sum(1 for r in rows if r["error"])

    return {
        "clips": len(rows),
        "referenced_clips": len(ref_rows),
        "audio_s": round(total_audio_s, 3),
        "wer": (total_word_edits / total_ref_words) if total_ref_words else None,
        "cer": (total_char_edits / total_ref_chars) if total_ref_chars else None,
        "word_edits": total_word_edits,
        "ref_words": total_ref_words,
        "char_edits": total_char_edits,
        "ref_chars": total_ref_chars,
        "etpr_exact": (etpr_exact_m / etpr_total) if etpr_total else None,
        "etpr_relaxed": (etpr_relaxed_m / etpr_total) if etpr_total else None,
        "etpr_matched_exact": etpr_exact_m,
        "etpr_matched_relaxed": etpr_relaxed_m,
        "etpr_total_terms": etpr_total,
        "dtpr_exact": (dtpr_exact_m / dtpr_total) if dtpr_total else None,
        "dtpr_relaxed": (dtpr_relaxed_m / dtpr_total) if dtpr_total else None,
        "dtpr_matched_exact": dtpr_exact_m,
        "dtpr_matched_relaxed": dtpr_relaxed_m,
        "dtpr_total_terms": dtpr_total,
        "t_total_s": round(total_wall_s, 3),
        "t_decode_s": round(total_decode_s, 3),
        "t_lid_s": round(total_lid_s, 3),
        "rtf_total": (total_wall_s / total_audio_s) if total_audio_s else 0.0,
        "rtf_decode": (total_decode_s / total_audio_s) if total_audio_s else 0.0,
        "avg_latency_s": (total_wall_s / len(rows)) if rows else 0.0,
        "prompt_echoes": prompt_echoes,
        "repetition_loops": rep_loops,
        "runaways": runaways,
        "early_stops": early_stops,
        "errors": errors,
    }


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


def _ordered_buckets(bucket_map: dict[str, Any]) -> list[str]:
    ordered = [b for b in CANONICAL_BUCKETS if b in bucket_map]
    extras = sorted(b for b in bucket_map if b not in CANONICAL_BUCKETS)
    return ordered + extras


def format_markdown_report(result: dict[str, Any], show_utterances: bool = True) -> str:
    cfg = result["config"]
    ov = result["overall"]
    lines: list[str] = []
    lines.append(
        f"### {cfg['label']} (`{Path(cfg['model_path']).name}` | "
        f"decoding=`{cfg['decoding']}` | lang=`{cfg['language']}` | prompt=`{cfg['prompt_mode']}`)"
    )
    lines.append("")
    lines.append(
        "| Slice | Clips | Audio (s) | WER | CER | ETPR (Exact) | DTPR (Exact) | Wall (s) | RTF (E2E) | RTF (Dec) | Flags (E/L/R) |"
    )
    lines.append(
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    )

    def add_row(name: str, agg: dict[str, Any]) -> None:
        etpr_e = (
            f"{_fmt_pct(agg['etpr_exact'])} ({agg['etpr_matched_exact']}/{agg['etpr_total_terms']})"
            if agg["etpr_total_terms"]
            else "n/a"
        )
        dtpr_e = (
            f"{_fmt_pct(agg['dtpr_exact'])} ({agg['dtpr_matched_exact']}/{agg['dtpr_total_terms']})"
            if agg["dtpr_total_terms"]
            else "n/a"
        )
        flags = f"{agg['prompt_echoes']}/{agg['repetition_loops']}/{agg['runaways']}"
        lines.append(
            f"| {name} | {agg['clips']} | {agg['audio_s']:.1f} | "
            f"{_fmt_pct(agg['wer'])} | {_fmt_pct(agg['cer'])} | "
            f"{etpr_e} | {dtpr_e} | {agg['t_total_s']:.2f} | "
            f"{agg['rtf_total']:.3f} | {agg['rtf_decode']:.3f} | {flags} |"
        )

    add_row("**OVERALL**", ov)
    for ds_name, agg in sorted(result["by_dataset"].items()):
        add_row(f"dataset: `{ds_name}`", agg)
    for b_name in _ordered_buckets(result["by_bucket"]):
        add_row(f"bucket: `{b_name}`", result["by_bucket"][b_name])

    if cfg.get("long_audio"):
        lines.append("")
        lines.append("#### Long-Audio Stress Summary")
        lines.append(
            "| Clip | Audio(s) | Voiced(s) | LastSpeech(s) | LastHyp(s) | DropTail(s) | TailCov | HypWords | WPSM | Wall(s) | RTF(E2E) | Echo/Loop/EarlyStop | Verdict |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        )
        for r in result["utterances"]:
            la = r.get("long_audio") or {}
            sp_v = f"{la['voiced_speech_s']:.1f}" if la.get("voiced_speech_s") is not None else "n/a"
            ls_s = f"{la['last_speech_end_s']:.1f}" if la.get("last_speech_end_s") is not None else "n/a"
            lh_s = f"{la['last_transcript_end_s']:.1f}" if la.get("last_transcript_end_s") is not None else "n/a"
            dt_s = f"{la['dropped_tail_s']:.1f}" if la.get("dropped_tail_s") is not None else "n/a"
            tc_s = _fmt_pct(la.get("tail_coverage"))
            wpsm_s = f"{la['wpsm']:.0f}" if la.get("wpsm") is not None else "n/a"
            tri = (
                f"{int(r['flags']['prompt_echo'])}/"
                f"{int(r['flags']['repetition_loop'])}/"
                f"{int(bool(la.get('early_stop')))}"
            )
            verdict = "**PASS**" if r.get("stress_pass") else "**FAIL**"
            lines.append(
                f"| `{r['id']}` | {r['audio_duration_s']:.1f} | {sp_v} | {ls_s} | {lh_s} | {dt_s} | "
                f"{tc_s} | {r['hyp_words']} | {wpsm_s} | {r['t_total_s']:.2f} | {r['rtf_total']:.3f} | "
                f"{tri} | {verdict} |"
            )

    if show_utterances:
        lines.append("")
        lines.append(
            "| Clip | Bucket | DetLang | WER | CER | ETPR | DTPR | Wall(s) | Flags | Misses / Notes |"
        )
        lines.append("| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |")
        for r in result["utterances"]:
            etpr_str = (
                f"{_fmt_pct(r['etpr']['etpr_exact'])} ({r['etpr']['matched_exact']}/{r['etpr']['total_terms']})"
                if r["etpr"]["total_terms"]
                else "n/a"
            )
            dtpr_str = (
                f"{_fmt_pct(r['dtpr']['dtpr_exact'])} ({r['dtpr']['matched_exact']}/{r['dtpr']['total_terms']})"
                if r["dtpr"]["total_terms"]
                else "n/a"
            )
            fl: list[str] = []
            if r["flags"]["prompt_echo"]:
                fl.append("ECHO")
            if r["flags"]["repetition_loop"]:
                fl.append("LOOP")
            if r["flags"]["runaway_length"]:
                fl.append("RUNAWAY")
            if r.get("long_audio") and r["long_audio"].get("early_stop"):
                fl.append("EARLY_STOP")
            if r["error"]:
                fl.append("ERR")
            flag_str = ",".join(fl) if fl else "ok"
            note_parts: list[str] = []
            if r["etpr"]["misses_exact"]:
                note_parts.append(f"en_miss={r['etpr']['misses_exact']}")
            if r["dtpr"]["misses_exact"]:
                note_parts.append(f"da_miss={r['dtpr']['misses_exact']}")
            if r.get("long_audio") and r["long_audio"].get("early_stop_reasons"):
                note_parts.append(f"cov={r['long_audio']['early_stop_reasons']}")
            if r["flags"]["repetition_reasons"]:
                note_parts.append(f"loop={r['flags']['repetition_reasons']}")
            if r["error"]:
                note_parts.append(r["error"])
            lines.append(
                f"| `{r['id']}` | `{r['bucket']}` | `{r['detected_language'] or r['effective_language']}` | "
                f"{_fmt_pct(r['wer'])} | {_fmt_pct(r['cer'])} | {etpr_str} | {dtpr_str} | "
                f"{r['t_total_s']:.2f} | {flag_str} | {'; '.join(note_parts)} |"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------


def run_single_decoding(
    *,
    args: argparse.Namespace,
    model_path: str,
    decoding: str,
    items: list[dict[str, Any]],
    speech_profiles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    label = (
        f"{args.label} [{decoding}]"
        if args.label and args.decoding == "both"
        else (
            args.label
            or f"{Path(model_path).stem} [{decoding}, {args.language}, prompt={args.prompt_mode}]"
        )
    )

    rows: list[dict[str, Any]] = []
    for item in items:
        dur_s = wav_duration_seconds(item["audio_path"])
        res = transcribe_clip(
            crispasr_bin=args.crispasr_bin,
            silero_vad=args.silero_vad,
            model_path=model_path,
            audio_path=item["audio_path"],
            decoding=decoding,
            language=args.language,
            prompt_mode=args.prompt_mode,
            custom_prompt=args.prompt_text,
            threads=args.threads,
            beam_size=args.beam_size,
            two_step_lid=not args.no_two_step_lid,
        )
        metrics = compute_wer_cer(item["reference"], res["transcript"])
        etpr = compute_etpr(res["transcript"], item["english_terms"])
        dtpr = compute_dtpr(res["transcript"], item["danish_terms"])
        flags = detect_hallucination_flags(
            item["reference"], res["transcript"], res["prompt_used"]
        )

        long_audio_info = None
        stress_pass = None
        if args.long_audio:
            sp = speech_profiles.get(item["audio_path"])
            long_audio_info = compute_long_audio_coverage(
                audio_duration_s=dur_s,
                speech_profile=sp,
                last_seg_end_s=res["last_seg_end_s"],
                num_slices=res["num_slices"],
                non_empty_segments=res["non_empty_segments"],
                hyp_words=metrics["hyp_words"],
                ref_words=metrics["ref_words"],
                decoding=decoding,
            )
            stress_pass = (
                res["error"] is None
                and not flags["prompt_echo"]
                and not flags["repetition_loop"]
                and not flags["runaway_length"]
                and not long_audio_info["early_stop"]
            )

        row = {
            "id": item["id"],
            "dataset": item["dataset"],
            "bucket": item["bucket"],
            "audio_path": item["audio_path"],
            "audio_duration_s": round(dur_s, 3),
            "reference": item["reference"],
            "hypothesis": res["transcript"],
            "detected_language": res["detected_language"],
            "effective_language": res["effective_language"],
            "prompt_used": res["prompt_used"],
            "lid_note": res["lid_note"],
            "num_segments": res["num_segments"],
            "non_empty_segments": res["non_empty_segments"],
            "first_seg_start_s": res["first_seg_start_s"],
            "last_seg_end_s": res["last_seg_end_s"],
            "num_slices": res["num_slices"],
            "t_lid_s": round(res["t_lid_s"], 4),
            "t_vad_slice_s": round(res["t_vad_slice_s"], 4),
            "t_decode_s": round(res["t_decode_s"], 4),
            "t_total_s": round(res["t_total_s"], 4),
            "rtf_total": round(res["t_total_s"] / dur_s, 4) if dur_s else 0.0,
            "rtf_decode": round(res["t_decode_s"] / dur_s, 4) if dur_s else 0.0,
            "error": res["error"],
            **metrics,
            "etpr": etpr,
            "dtpr": dtpr,
            "flags": flags,
            "long_audio": long_audio_info,
            "stress_pass": stress_pass,
        }
        rows.append(row)

    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dataset[r["dataset"]].append(r)
        by_bucket[r["bucket"]].append(r)

    return {
        "config": {
            "label": label,
            "model_path": os.path.abspath(model_path),
            "decoding": decoding,
            "language": args.language,
            "prompt_mode": args.prompt_mode,
            "custom_prompt": args.prompt_text,
            "two_step_lid": not args.no_two_step_lid,
            "beam_size": args.beam_size,
            "threads": args.threads,
            "long_audio": args.long_audio,
            "crispasr_bin": args.crispasr_bin,
            "silero_vad": args.silero_vad,
        },
        "overall": aggregate_metrics(rows),
        "by_dataset": {k: aggregate_metrics(v) for k, v in sorted(by_dataset.items())},
        "by_bucket": {
            k: aggregate_metrics(by_bucket[k]) for k in _ordered_buckets(by_bucket)
        },
        "utterances": rows,
    }


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reusable macOS Apple Silicon (crispasr) benchmark harness for Codictate."
    )
    p.add_argument(
        "--model",
        required=True,
        help="Path to GGML/GGUF model (or filename inside Codictate models dir).",
    )
    p.add_argument(
        "--decoding",
        default=None,
        choices=["nt-vad", "timestamps", "cohere", "cohere_v2", "both"],
        help="Codictate decoding mode ('both' runs nt-vad + timestamps; default 'both' when --long-audio).",
    )
    p.add_argument(
        "--language",
        default="auto",
        help="Language argument: 'auto', 'da', 'en', etc. (default: auto).",
    )
    p.add_argument(
        "--input",
        action="append",
        required=True,
        help="Input directory of .wav+.txt pairs, standalone .wav file, or JSONL/JSON manifest (repeatable).",
    )
    p.add_argument(
        "--bucket",
        default=None,
        help="Optional override bucket name for all loaded items.",
    )
    p.add_argument(
        "--prompt-mode",
        choices=["codictate", "none", "custom"],
        default="codictate",
        help="Prompt behavior: Codictate's DICTATION_PROMPT (da/en), none, or custom.",
    )
    p.add_argument(
        "--prompt-text",
        default=None,
        help="Custom prompt string (used when --prompt-mode custom).",
    )
    p.add_argument(
        "--no-two-step-lid",
        action="store_true",
        help="Disable Codictate's two-step Silero+Whisper LID when --language auto.",
    )
    p.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Beam size for Whisper decoding (Codictate production default: 5; use 1 for greedy).",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=max(4, os.cpu_count() or 4),
        help="Thread count (Codictate uses max(4, availableParallelism)).",
    )
    p.add_argument(
        "--long-audio",
        action="store_true",
        help="Enable long-audio (120-300s) stress-test mode: Silero speech coverage, dropped-tail/early-stop, loop/echo & RTF checks. Defaults --decoding to 'both' (nt-vad + timestamps) if unset.",
    )
    p.add_argument("--crispasr-bin", default=DEFAULT_CRISPASR_BIN)
    p.add_argument("--silero-vad", default=DEFAULT_SILERO_VAD)
    p.add_argument("--label", default=None, help="Human-readable label for report.")
    p.add_argument("--json-out", default=None, help="Path to write detailed JSON report.")
    p.add_argument("--md-out", default=None, help="Path to write Markdown summary table.")
    p.add_argument(
        "--print-transcripts",
        action="store_true",
        help="Print REF vs HYP for every utterance to stdout.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.decoding is None:
        if args.long_audio:
            args.decoding = "both"
        else:
            print(
                "ERROR: --decoding is required (unless --long-audio is set, which defaults to 'both').",
                file=sys.stderr,
            )
            return 2

    model_path = args.model
    if not os.path.exists(model_path):
        candidate = os.path.join(DEFAULT_MODELS_DIR, model_path)
        if os.path.exists(candidate):
            model_path = candidate
        else:
            print(f"ERROR: model not found: {model_path}", file=sys.stderr)
            return 2

    items = load_dataset(
        args.input,
        bucket_override=args.bucket,
        allow_unreferenced_wav=args.long_audio,
    )
    if not items:
        print("ERROR: no evaluation clips found.", file=sys.stderr)
        return 2

    # Profile speech activity once per clip in --long-audio mode
    speech_profiles: dict[str, dict[str, Any]] = {}
    if args.long_audio:
        for item in items:
            ap = item["audio_path"]
            if ap not in speech_profiles:
                speech_profiles[ap] = profile_speech_activity_silero(
                    args.crispasr_bin, args.silero_vad, ap
                )

    decodings = ["nt-vad", "timestamps"] if args.decoding == "both" else [args.decoding]
    reports: list[dict[str, Any]] = []
    md_blocks: list[str] = []

    for dec in decodings:
        rep = run_single_decoding(
            args=args,
            model_path=model_path,
            decoding=dec,
            items=items,
            speech_profiles=speech_profiles,
        )
        reports.append(rep)
        md = format_markdown_report(rep, show_utterances=True)
        md_blocks.append(md)
        print(md)
        if args.print_transcripts:
            print("\n#### Utterance Transcripts")
            for r in rep["utterances"]:
                print(
                    f"- **{r['id']}** (`{r['bucket']}`, det=`{r['detected_language']}`, "
                    f"WER={_fmt_pct(r['wer'])}, ETPR={_fmt_pct(r['etpr']['etpr_exact'])}, "
                    f"DTPR={_fmt_pct(r['dtpr']['dtpr_exact'])})"
                )
                if r["reference"]:
                    print(f"  - REF: {r['reference']}")
                print(f"  - HYP: {r['hypothesis']}")
                if r["etpr"]["terms"]:
                    print(
                        f"  - EN terms: {r['etpr']['terms']} | misses_exact={r['etpr']['misses_exact']}"
                    )
                if r["dtpr"]["terms"]:
                    print(
                        f"  - DA terms: {r['dtpr']['terms']} | misses_exact={r['dtpr']['misses_exact']}"
                    )
        if len(decodings) > 1:
            print("")

    combined_md = "\n\n".join(md_blocks)
    out_payload: Any = reports[0] if len(reports) == 1 else {"runs": reports}

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if args.md_out:
        out_p = Path(args.md_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(combined_md + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
