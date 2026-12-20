#!/usr/bin/env python3
"""
Curated Danish Tech/AI/Dev Podcast Download, 16 kHz Normalization & Silero-VAD Slicing Pipeline.

Reads `$DANGLISH_ROOT/data/podcasts/rss_catalog.json` (strictly preserving show-level
train/val/test splits), downloads recent Danglish/AI/tech episodes in parallel with retries &
automatic per-show fallback, trims intro/outro 45s, runs Silero VAD (ONNX, 1-thread per worker
across CPU cores), merges speech into natural 4–24s dictation chunks (preferring 8–18s),
quality-filters clips, extracts 2 continuous 180s test long-audio eval files, writes JSONL
manifests, and verifies split disjointness & WAV readability.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import requests
import soundfile as sf
import torch

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------

ROOT = Path(os.environ.get("DANGLISH_ROOT", Path.home() / "danglish-asr"))
CATALOG_PATH = ROOT / "data/podcasts/rss_catalog.json"
RAW_DIR = ROOT / "data/podcasts/raw"
CLIPS_DIR = ROOT / "data/podcasts/clips"
MANIFEST_DIR = ROOT / "data/podcasts/manifests"
EP_STATE_DIR = MANIFEST_DIR / "episodes"
TMP_WAV_DIR = ROOT / "data/podcasts/tmp_wav"
LONG_AUDIO_DIR = ROOT / "data/eval/long_audio"

FFMPEG_BIN = ROOT / "bin/ffmpeg"
FFPROBE_BIN = ROOT / "bin/ffprobe"

SAMPLE_RATE = 16000
TRIM_INTRO_S = 45.0
TRIM_OUTRO_S = 45.0

# Silero VAD & Chunking parameters
VAD_THRESHOLD = 0.5
VAD_MIN_SPEECH_MS = 250
VAD_MIN_SILENCE_MS = 300
VAD_SPEECH_PAD_MS = 30
CHUNK_PAD_S = 0.100  # +-100ms padding

# Quality filters
MIN_CLIP_DUR_S = 3.5
MAX_CLIP_DUR_S = 26.0
MIN_RMS = 0.008
MAX_CLIP_RATIO_099 = 0.05
MIN_SPEECH_RATIO = 0.55

# Show quotas (strictly obeying rss_catalog.json show-level splits)
TOP_TRAIN_QUOTAS: dict[str, int] = {
    "verbos": 6,
    "saas_koebmaend": 5,
    "bootstrapping": 6,
    "ai_denmark": 5,
    "ai_revolutionen": 6,
    "ai_dans_paa_roser": 5,
    "edb_5_0": 5,
    "revenue_aligned": 5,
    "founders_and_finance": 5,
    "udviklere_er_ogsaa_mennesker": 5,
    "johnnys_garage": 5,
    "innovators_club": 6,
}

REM_TRAIN_QUOTAS: dict[str, int] = {
    "techtopia": 3,
    "teknisk_set": 3,
    "elektronista": 2,
    "cybernormer": 2,
    "datarodet": 3,
    "tech_og_strategi": 3,
    "kpmg_tech_talk": 2,
    "frederik_forklarer_internettet": 3,
}

VAL_QUOTAS: dict[str, int] = {
    "dataklubben": 2,
    "onsdagstanker": 2,
}

TEST_QUOTAS: dict[str, int] = {
    "ai_bros": 2,
    "noget_for_noget": 2,
    "produktland": 2,
    "prompt_dr": 2,
}

HOLIDAY_RE = re.compile(
    r"\b(glædelig jul|juleshow|julekalender|låge\s*\d+|allan tiders jul)\b",
    re.I,
)

TECH_RE = re.compile(
    r"\b(ai|kunstig intelligens|llm|gpt|chatgpt|claude|anthropic|openai|nvidia|gemini|"
    r"agent|agenter|vibe[\s-]*cod\w*|kode\w*|software|saas|startup\w*|founder\w*|cloud|"
    r"api|mcp|rust|python|github|devops|data\w*|cyber\w*|security|sikkerhed|soc|ciso|nis2|"
    r"vmware|hypervisor|kubernetes|docker|infra\w*|inference|token\w*|open\s*weights|"
    r"model\w*|machine\s*learning|automatis\w*|digitalis\w*|digital\w*|tech\w*|teknologi\w*|"
    r"produkt\w*|product|udvikler\w*|udvikling|teknisk gæld|pipeline|gtm|b2b|enterprise|"
    r"chip|robot\w*|bitcoin|krypto\w*|governance|chatbot\w*|algoritm\w*|prompt|agile|agil\w*|"
    r"deploy|scrum|server\w*|hacker\w*|hacking|microsoft|google|apple|meta|copilot|citrix|"
    r"hugging\s*face|deep\s*fake\w*|smartglasses|apps?|internet\w*)\b",
    re.I,
)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 "
    "DanglishASR-Research/1.0"
)

# Worker-local Silero VAD model
_WORKER_VAD_MODEL = None


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def tech_score(ep: dict[str, Any]) -> int:
    title = ep.get("title") or ""
    desc = ep.get("description") or ""
    t_hits = len({m.group(0).lower() for m in TECH_RE.finditer(title)})
    d_hits = len({m.group(0).lower() for m in TECH_RE.finditer(desc)})
    return t_hits * 3 + d_hits


def infer_extension(ep: dict[str, Any]) -> str:
    ctype = (ep.get("enclosure_type") or "").lower()
    url_path = urlparse(ep.get("enclosure_url") or "").path.lower()
    if "mp4" in ctype or "m4a" in ctype or url_path.endswith(".m4a") or url_path.endswith(".mp4"):
        return ".m4a"
    if "wav" in ctype or url_path.endswith(".wav"):
        return ".wav"
    if "ogg" in ctype or url_path.endswith(".ogg"):
        return ".ogg"
    return ".mp3"


# ---------------------------------------------------------------------------
# Episode Selection (Show-Disjoint)
# ---------------------------------------------------------------------------


def build_selection_plan(catalog: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """
    Returns per-show selection entries:
      {show_id: {"show": ..., "quota": N, "candidates": [ep0, ep1, ...]}}
    where candidates[:quota] are primary selections and candidates[quota:] are
    same-show fallbacks if any download/decode fails.
    """
    shows_by_split: dict[str, set[str]] = defaultdict(set)
    for show in catalog["shows"]:
        shows_by_split[show["split"]].add(show["show_id"])

    # Strict disjointness check on catalog itself
    assert not (shows_by_split["train"] & shows_by_split["val"])
    assert not (shows_by_split["train"] & shows_by_split["test"])
    assert not (shows_by_split["val"] & shows_by_split["test"])

    expected_train = set(TOP_TRAIN_QUOTAS) | set(REM_TRAIN_QUOTAS)
    assert shows_by_split["train"] == expected_train, (
        f"Train show mismatch: {shows_by_split['train'] ^ expected_train}"
    )
    assert shows_by_split["val"] == set(VAL_QUOTAS)
    assert shows_by_split["test"] == set(TEST_QUOTAS)

    plan_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for show in catalog["shows"]:
        sid = show["show_id"]
        sp = show["split"]
        eps = [
            e
            for e in show["episodes"]
            if (e.get("duration_s") or 0) >= 600 and e.get("enclosure_url")
        ]
        eps.sort(key=lambda e: (e.get("pub_date") or "", e.get("episode_id") or ""), reverse=True)

        non_holiday = [
            e
            for e in eps
            if not HOLIDAY_RE.search(
                (e.get("title") or "") + " " + (e.get("description") or "")[:150]
            )
        ]
        if len(non_holiday) >= 6:
            eps = non_holiday

        if sp == "train" and sid in TOP_TRAIN_QUOTAS:
            quota = TOP_TRAIN_QUOTAS[sid]
            if sid == "innovators_club":
                long_recent = [e for e in eps[:14] if (e.get("duration_s") or 0) >= 1200]
                primary = long_recent[:quota]
                used = {e["episode_id"] for e in primary}
                rest = [e for e in eps if e["episode_id"] not in used]
                ordered = primary + rest
            elif sid == "udviklere_er_ogsaa_mennesker":
                pool = eps[:10]
                primary = sorted(
                    pool,
                    key=lambda e: (tech_score(e) > 0, tech_score(e), e.get("pub_date") or ""),
                    reverse=True,
                )[:quota]
                primary.sort(key=lambda e: e.get("pub_date") or "", reverse=True)
                used = {e["episode_id"] for e in primary}
                ordered = primary + [e for e in eps if e["episode_id"] not in used]
            else:
                ordered = eps
        elif sp == "train" and sid in REM_TRAIN_QUOTAS:
            quota = REM_TRAIN_QUOTAS[sid]
            pool = [e for e in eps[:14] if (e.get("duration_s") or 0) >= 1000]
            if len(pool) < quota:
                pool = eps[:14]
            min_score = 2 if sid == "elektronista" else 4
            strong = [e for e in pool if tech_score(e) >= min_score]
            if len(strong) >= quota:
                primary = strong[:quota]
            else:
                primary = sorted(
                    pool,
                    key=lambda e: (tech_score(e), e.get("pub_date") or ""),
                    reverse=True,
                )[:quota]
            primary.sort(key=lambda e: e.get("pub_date") or "", reverse=True)
            used = {e["episode_id"] for e in primary}
            ordered = primary + [e for e in eps if e["episode_id"] not in used]
        elif sp == "val":
            quota = VAL_QUOTAS[sid]
            ordered = eps
        elif sp == "test":
            quota = TEST_QUOTAS[sid]
            pool = eps[:15]
            strong = [e for e in pool if tech_score(e) >= 4]
            if len(strong) >= quota:
                primary = strong[:quota]
            else:
                primary = sorted(
                    pool,
                    key=lambda e: (tech_score(e), e.get("pub_date") or ""),
                    reverse=True,
                )[:quota]
            primary.sort(key=lambda e: e.get("pub_date") or "", reverse=True)
            used = {e["episode_id"] for e in primary}
            ordered = primary + [e for e in eps if e["episode_id"] not in used]
        else:
            raise ValueError(f"Unknown show {sp}/{sid}")

        plan_by_split[sp].append(
            {
                "split": sp,
                "show_slug": sid,
                "show_name": show["show_name"],
                "quota": quota,
                "candidates": ordered[: quota + 4],  # keep up to 4 same-show fallbacks
            }
        )

    return plan_by_split


# ---------------------------------------------------------------------------
# FFmpeg / FFprobe Utilities
# ---------------------------------------------------------------------------


def probe_duration(path: Path) -> float | None:
    cmd = [
        str(FFPROBE_BIN),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
        val = float(res.stdout.strip())
        if np.isfinite(val) and val > 0:
            return val
    except Exception:
        return None
    return None


def decode_trim_to_wav(
    raw_path: Path,
    out_wav: Path,
    start_s: float,
    dur_s: float,
) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    # Output-side seeking (-i before -ss) avoids MP3 VBR seek drift while remaining very fast.
    cmd = [
        str(FFMPEG_BIN),
        "-y",
        "-v",
        "error",
        "-i",
        str(raw_path),
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{dur_s:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300)


# ---------------------------------------------------------------------------
# Phase 1: Parallel Downloading with Retries & Same-Show Fallback
# ---------------------------------------------------------------------------


def download_single_episode(
    split: str,
    show_slug: str,
    ep: dict[str, Any],
    max_retries: int = 4,
) -> tuple[bool, Path, float | None, str]:
    ext = infer_extension(ep)
    out_path = RAW_DIR / split / show_slug / f"{ep['episode_id']}{ext}"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Check existing file
    if out_path.exists() and out_path.stat().st_size > 100_000:
        dur = probe_duration(out_path)
        if dur is not None and dur >= 120.0:
            return True, out_path, dur, "cached"

    url = ep["enclosure_url"]
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    backoffs = [2, 5, 10, 20]

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})

    last_err = ""
    for attempt in range(max_retries):
        try:
            with session.get(url, stream=True, timeout=(20, 120), allow_redirects=True) as resp:
                if resp.status_code >= 400:
                    last_err = f"HTTP {resp.status_code}"
                    if resp.status_code in (403, 404, 410):
                        # Retry once for transient CDN 403/404, otherwise abort early
                        if attempt >= 1:
                            break
                    raise RuntimeError(last_err)

                bytes_written = 0
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=262144):
                        if chunk:
                            f.write(chunk)
                            bytes_written += len(chunk)

                if bytes_written < 100_000:
                    last_err = f"too_small ({bytes_written} bytes)"
                    raise RuntimeError(last_err)

                dur = probe_duration(tmp_path)
                if dur is None or dur < 120.0:
                    last_err = f"ffprobe_invalid (dur={dur})"
                    raise RuntimeError(last_err)

                os.replace(tmp_path, out_path)
                return True, out_path, dur, f"downloaded ({bytes_written / 1e6:.1f} MB)"
        except Exception as exc:
            last_err = str(exc)
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt < max_retries - 1:
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])

    return False, out_path, None, f"FAILED: {last_err}"


def download_show_quota(show_plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Downloads up to `quota` valid episodes for one show, using fallbacks if needed."""
    split = show_plan["split"]
    show_slug = show_plan["show_slug"]
    show_name = show_plan["show_name"]
    quota = show_plan["quota"]

    ready: list[dict[str, Any]] = []
    for idx, ep in enumerate(show_plan["candidates"]):
        if len(ready) >= quota:
            break
        ok, raw_path, probed_dur, status = download_single_episode(split, show_slug, ep)
        if ok:
            ready.append(
                {
                    "split": split,
                    "show_slug": show_slug,
                    "show_name": show_name,
                    "episode_id": ep["episode_id"],
                    "episode_title": ep["title"],
                    "pub_date": ep.get("pub_date") or "",
                    "rss_duration_s": ep.get("duration_s"),
                    "probed_duration_s": probed_dur,
                    "raw_path": str(raw_path),
                    "download_status": status,
                }
            )
            tag = "" if idx < quota else " [FALLBACK]"
            log(
                f"  DL OK [{split}/{show_slug}] {ep['episode_id']} "
                f"({(probed_dur or 0)/60:.1f}m) - {status}{tag}"
            )
        else:
            log(f"  DL ERR [{split}/{show_slug}] {ep['episode_id']} - {status}")

    if len(ready) < quota:
        log(f"  WARN [{split}/{show_slug}]: only got {len(ready)}/{quota} episodes!")
    return ready


# ---------------------------------------------------------------------------
# Phase 2: Silero VAD + Natural Dictation Chunking + Quality Filtering
# ---------------------------------------------------------------------------


def _init_vad_worker() -> None:
    global _WORKER_VAD_MODEL
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    from silero_vad import load_silero_vad

    _WORKER_VAD_MODEL = load_silero_vad(onnx=True)


def _split_by_energy(
    audio: np.ndarray,
    seg_s: int,
    seg_e: int,
    sr: int = SAMPLE_RATE,
    max_len_s: float = 21.0,
) -> list[tuple[int, int]]:
    """Fallback split on lowest-RMS 120ms frame between 10s and 20s."""
    max_len = int(max_len_s * sr)
    if seg_e - seg_s <= max_len:
        return [(seg_s, seg_e)]

    out: list[tuple[int, int]] = []
    cur = seg_s
    win = int(0.12 * sr)  # 120ms window
    hop = int(0.04 * sr)  # 40ms hop

    while seg_e - cur > max_len:
        lo = cur + int(10.0 * sr)
        hi = min(cur + int(20.0 * sr), seg_e - int(4.0 * sr))
        if hi <= lo + win:
            split_pt = cur + int(16.0 * sr)
        else:
            sub = audio[lo:hi]
            # Vectorized strided frame energy
            n_frames = (len(sub) - win) // hop + 1
            best_e = float("inf")
            best_pos = lo + (hi - lo) // 2
            for k in range(n_frames):
                off = k * hop
                frame = sub[off : off + win]
                e = float(np.dot(frame, frame))
                if e < best_e:
                    best_e = e
                    best_pos = lo + off + win // 2
            split_pt = best_pos
        out.append((cur, split_pt))
        cur = split_pt
    if seg_e - cur >= int(0.25 * sr):
        out.append((cur, seg_e))
    return out


def split_overlong_segment(
    audio: np.ndarray,
    vad_model: Any,
    seg_s: int,
    seg_e: int,
    sr: int = SAMPLE_RATE,
) -> list[tuple[int, int]]:
    """Splits any raw VAD speech segment > 22s cleanly on micro-pauses."""
    if (seg_e - seg_s) / sr <= 22.0:
        return [(seg_s, seg_e)]

    from silero_vad import get_speech_timestamps

    sub_tensor = torch.from_numpy(audio[seg_s:seg_e])
    sub_ts = get_speech_timestamps(
        sub_tensor,
        vad_model,
        sampling_rate=sr,
        threshold=VAD_THRESHOLD,
        min_speech_duration_ms=200,
        min_silence_duration_ms=100,
        max_speech_duration_s=18.0,
        min_silence_at_max_speech=98,
        use_max_poss_sil_at_max_speech=True,
        speech_pad_ms=20,
        return_seconds=False,
    )
    if not sub_ts:
        return _split_by_energy(audio, seg_s, seg_e, sr=sr)

    results: list[tuple[int, int]] = []
    for item in sub_ts:
        a = seg_s + int(item["start"])
        b = seg_s + int(item["end"])
        if (b - a) / sr > 22.0:
            results.extend(_split_by_energy(audio, a, b, sr=sr))
        else:
            results.append((a, b))
    return results


def merge_speech_segments(
    segments: list[tuple[int, int]],
    sr: int = SAMPLE_RATE,
) -> list[tuple[int, int]]:
    """
    Intelligently merges atomic speech segments into natural dictation chunks between
    4.0s and 24.0s (preferring ~8–18s), cutting cleanly on natural pauses.
    """
    if not segments:
        return []

    chunks: list[tuple[int, int]] = []
    cur_s, cur_e = segments[0]

    for i in range(1, len(segments)):
        ns, ne = segments[i]
        cur_dur = (cur_e - cur_s) / sr
        next_dur = (ne - ns) / sr
        gap = (ns - cur_e) / sr
        merged_dur = (ne - cur_s) / sr

        # Lookahead: would the next segment be an isolated short orphan?
        gap_after_next = (
            (segments[i + 1][0] - ne) / sr if i + 1 < len(segments) else 999.0
        )
        next_is_orphan = next_dur < 3.5 and gap_after_next > 1.2

        should_merge = False
        if merged_dur <= 24.0 and gap <= 2.2:
            if cur_dur < 4.0:
                should_merge = gap <= 2.0 and merged_dur <= 22.0
            elif cur_dur < 8.0:
                should_merge = gap <= 1.6 and merged_dur <= 21.0
            elif cur_dur < 14.0:
                should_merge = (gap <= 0.90 and merged_dur <= 18.5) or (
                    next_is_orphan and gap <= 1.1 and merged_dur <= 23.5
                )
            elif cur_dur < 18.0:
                should_merge = (gap <= 0.45 and merged_dur <= 21.5) or (
                    next_is_orphan and gap <= 0.85 and merged_dur <= 23.5
                )
            else:
                should_merge = next_is_orphan and gap <= 0.60 and merged_dur <= 23.5

        if should_merge:
            cur_e = ne
        else:
            chunks.append((cur_s, cur_e))
            cur_s, cur_e = ns, ne

    chunks.append((cur_s, cur_e))
    return chunks


def pad_non_overlapping(
    chunks: list[tuple[int, int]],
    total_samples: int,
    pad_samples: int = int(CHUNK_PAD_S * SAMPLE_RATE),
    max_samples: int = int(MAX_CLIP_DUR_S * SAMPLE_RATE),
) -> list[tuple[int, int]]:
    """Pads +-100ms around each chunk without ever overlapping adjacent chunks."""
    if not chunks:
        return []

    padded: list[list[int]] = []
    for s, e in chunks:
        ps = max(0, s - pad_samples)
        pe = min(total_samples, e + pad_samples)
        padded.append([ps, pe])

    # Resolve any pad overlap at the exact midpoint of the silence gap
    for i in range(1, len(padded)):
        if padded[i - 1][1] > padded[i][0]:
            mid = (chunks[i - 1][1] + chunks[i][0]) // 2
            padded[i - 1][1] = mid
            padded[i][0] = mid

    result: list[tuple[int, int]] = []
    for ps, pe in padded:
        if pe - ps > max_samples:
            pe = ps + max_samples
        if pe > ps:
            result.append((ps, pe))
    return result


def process_one_episode(ep_info: dict[str, Any]) -> dict[str, Any]:
    """Full worker pipeline for one episode: decode -> trim -> VAD -> merge -> filter -> save."""
    global _WORKER_VAD_MODEL
    if _WORKER_VAD_MODEL is None:
        _init_vad_worker()

    from silero_vad import get_speech_timestamps

    t0 = time.time()
    split = ep_info["split"]
    show_slug = ep_info["show_slug"]
    show_name = ep_info["show_name"]
    ep_id = ep_info["episode_id"]
    ep_title = ep_info["episode_title"]
    pub_date = ep_info["pub_date"]
    raw_path = Path(ep_info["raw_path"])

    state_path = EP_STATE_DIR / f"{ep_id}.json"
    if state_path.exists():
        try:
            cached = json.loads(state_path.read_text(encoding="utf-8"))
            if cached.get("status") == "ok" and cached.get("clips"):
                # Quick spot check that first & last clip exist
                first_p = Path(cached["clips"][0]["audio_path"])
                last_p = Path(cached["clips"][-1]["audio_path"])
                if first_p.exists() and last_p.exists():
                    cached["resumed"] = True
                    return cached
        except Exception:
            pass

    orig_dur_s = ep_info.get("probed_duration_s") or probe_duration(raw_path)
    if orig_dur_s is None or orig_dur_s < 120.0:
        return {"status": "error", "episode_id": ep_id, "error": f"bad_duration={orig_dur_s}"}

    if orig_dur_s > (TRIM_INTRO_S + TRIM_OUTRO_S + 60.0):
        trim_start_s = TRIM_INTRO_S
        trim_dur_s = orig_dur_s - TRIM_INTRO_S - TRIM_OUTRO_S
    else:
        trim_start_s = min(15.0, orig_dur_s * 0.1)
        trim_dur_s = max(30.0, orig_dur_s - 2.0 * trim_start_s)

    tmp_wav = TMP_WAV_DIR / f"{ep_id}_{os.getpid()}.wav"
    out_dir = CLIPS_DIR / split / show_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        decode_trim_to_wav(raw_path, tmp_wav, trim_start_s, trim_dur_s)
        audio, sr = sf.read(tmp_wav, dtype="float32")
        if sr != SAMPLE_RATE:
            raise RuntimeError(f"Expected {SAMPLE_RATE}Hz, got {sr}Hz")
        if audio.ndim > 1:
            audio = audio.mean(axis=1).astype(np.float32)

        total_samples = len(audio)
        if total_samples < int(MIN_CLIP_DUR_S * sr):
            raise RuntimeError("Trimmed audio too short")

        # 1. Silero VAD pass with exact spec thresholds
        raw_ts = get_speech_timestamps(
            torch.from_numpy(audio),
            _WORKER_VAD_MODEL,
            sampling_rate=SAMPLE_RATE,
            threshold=VAD_THRESHOLD,
            min_speech_duration_ms=VAD_MIN_SPEECH_MS,
            min_silence_duration_ms=VAD_MIN_SILENCE_MS,
            speech_pad_ms=VAD_SPEECH_PAD_MS,
            return_seconds=False,
        )

        # Build exact speech mask from original VAD pass
        speech_mask = np.zeros(total_samples, dtype=np.bool_)
        for seg in raw_ts:
            speech_mask[int(seg["start"]) : int(seg["end"])] = True

        # 2. Split any overly long raw speech segment (>22s) on micro-pauses
        atomic_segments: list[tuple[int, int]] = []
        for seg in raw_ts:
            s, e = int(seg["start"]), int(seg["end"])
            if (e - s) / sr > 22.0:
                atomic_segments.extend(split_overlong_segment(audio, _WORKER_VAD_MODEL, s, e, sr))
            else:
                atomic_segments.append((s, e))

        # 3. Intelligently merge adjacent segments into natural dictation chunks (4–24s, pref 8–18s)
        merged_chunks = merge_speech_segments(atomic_segments, sr=sr)

        # 4. Pad +-100ms cleanly without overlap
        padded_chunks = pad_non_overlapping(merged_chunks, total_samples)

        # 5. Quality filter and write 16 kHz mono PCM16 WAV clips
        clips_meta: list[dict[str, Any]] = []
        drops = defaultdict(int)
        clip_idx = 0

        for s_idx, e_idx in padded_chunks:
            dur_s = (e_idx - s_idx) / sr
            if dur_s < MIN_CLIP_DUR_S or dur_s > MAX_CLIP_DUR_S:
                drops["duration"] += 1
                continue

            clip_audio = audio[s_idx:e_idx]
            rms = float(np.sqrt(np.mean(clip_audio.astype(np.float64) ** 2)))
            if rms < MIN_RMS:
                drops["rms_silent"] += 1
                continue

            peak_ratio_099 = float(np.mean(np.abs(clip_audio) >= 0.99))
            if peak_ratio_099 > MAX_CLIP_RATIO_099:
                drops["clipping"] += 1
                continue

            speech_ratio = float(speech_mask[s_idx:e_idx].mean())
            if speech_ratio < MIN_SPEECH_RATIO:
                drops["speech_ratio"] += 1
                continue

            clip_idx += 1
            clip_id = f"{ep_id}__c{clip_idx:04d}"
            clip_path = out_dir / f"{clip_id}.wav"
            sf.write(clip_path, clip_audio, SAMPLE_RATE, subtype="PCM_16")

            abs_start_s = round(trim_start_s + s_idx / sr, 3)
            abs_end_s = round(trim_start_s + e_idx / sr, 3)

            clips_meta.append(
                {
                    "clip_id": clip_id,
                    "split": split,
                    "source": "danish_podcast_rss",
                    "podcast_or_dataset": show_name,
                    "speaker_or_show_id": show_slug,
                    "show_name": show_name,
                    "show_slug": show_slug,
                    "episode_id": ep_id,
                    "episode_title": ep_title,
                    "pub_date": pub_date,
                    "start_s": abs_start_s,
                    "end_s": abs_end_s,
                    "duration_s": round(dur_s, 3),
                    "rms": round(rms, 5),
                    "speech_ratio": round(speech_ratio, 4),
                    "audio_path": str(clip_path),
                }
            )

        elapsed = time.time() - t0
        kept_s = sum(c["duration_s"] for c in clips_meta)
        result = {
            "status": "ok",
            "resumed": False,
            "split": split,
            "show_slug": show_slug,
            "show_name": show_name,
            "episode_id": ep_id,
            "episode_title": ep_title,
            "pub_date": pub_date,
            "raw_duration_s": round(orig_dur_s, 2),
            "trimmed_duration_s": round(total_samples / sr, 2),
            "kept_duration_s": round(kept_s, 2),
            "clip_count": len(clips_meta),
            "candidate_chunks": len(padded_chunks),
            "drops": dict(drops),
            "elapsed_s": round(elapsed, 2),
            "clips": clips_meta,
        }

        EP_STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp_state = state_path.with_suffix(".json.tmp")
        tmp_state.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_state, state_path)
        return result
    except Exception as exc:
        return {"status": "error", "episode_id": ep_id, "split": split, "show_slug": show_slug, "error": str(exc)}
    finally:
        if tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Phase 3: Continuous 180s Test Long-Audio Eval Segments
# ---------------------------------------------------------------------------


def extract_long_audio_eval(test_episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Extracts 2 continuous 3-minute (180s) speech segments starting at 600s from two distinct
    test shows into ~/danglish-asr/data/eval/long_audio/.
    """
    from silero_vad import get_speech_timestamps, load_silero_vad

    LONG_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    vad_model = load_silero_vad(onnx=True)

    # Prefer ai_bros and produktland (both heavy Danglish AI/dev test shows), fallback to any 2 distinct test shows
    preferred_order = ["ai_bros", "produktland", "prompt_dr", "noget_for_noget"]
    by_show: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in test_episodes:
        if (ep.get("probed_duration_s") or 0) >= 840.0:  # >= 14 min so 600..780s is safely inside
            by_show[ep["show_slug"]].append(ep)

    chosen_eps: list[dict[str, Any]] = []
    for slug in preferred_order:
        if by_show.get(slug):
            chosen_eps.append(by_show[slug][0])
        if len(chosen_eps) == 2:
            break

    records: list[dict[str, Any]] = []
    for idx, ep in enumerate(chosen_eps, start=1):
        out_wav = LONG_AUDIO_DIR / f"long_eval_{idx:02d}_{ep['show_slug']}_{ep['episode_id']}.wav"
        decode_trim_to_wav(Path(ep["raw_path"]), out_wav, start_s=600.0, dur_s=180.0)

        audio, sr = sf.read(out_wav, dtype="float32")
        assert sr == SAMPLE_RATE and audio.ndim == 1
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        peak_ratio = float(np.mean(np.abs(audio) >= 0.99))
        ts = get_speech_timestamps(
            torch.from_numpy(audio),
            vad_model,
            sampling_rate=SAMPLE_RATE,
            threshold=VAD_THRESHOLD,
            min_speech_duration_ms=VAD_MIN_SPEECH_MS,
            min_silence_duration_ms=VAD_MIN_SILENCE_MS,
            speech_pad_ms=VAD_SPEECH_PAD_MS,
            return_seconds=False,
        )
        speech_samples = sum(int(x["end"]) - int(x["start"]) for x in ts)
        speech_ratio = speech_samples / len(audio)

        rec = {
            "clip_id": f"long_eval_{idx:02d}_{ep['episode_id']}",
            "split": "test",
            "source": "danish_podcast_rss_long_eval",
            "podcast_or_dataset": ep["show_name"],
            "speaker_or_show_id": ep["show_slug"],
            "show_name": ep["show_name"],
            "show_slug": ep["show_slug"],
            "episode_id": ep["episode_id"],
            "episode_title": ep["episode_title"],
            "pub_date": ep["pub_date"],
            "start_s": 600.0,
            "end_s": 780.0,
            "duration_s": round(len(audio) / sr, 3),
            "rms": round(rms, 5),
            "peak_ratio_099": round(peak_ratio, 5),
            "speech_ratio": round(speech_ratio, 4),
            "audio_path": str(out_wav),
        }
        records.append(rec)
        log(
            f"  LONG EVAL {idx}: {out_wav.name} | dur={rec['duration_s']}s | "
            f"rms={rec['rms']:.4f} | speech_ratio={rec['speech_ratio']:.3f}"
        )

    manifest_path = LONG_AUDIO_DIR / "long_audio_manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return records


# ---------------------------------------------------------------------------
# Phase 4: Manifest Assembly & Strict Verification
# ---------------------------------------------------------------------------


def assemble_and_verify(
    all_results: list[dict[str, Any]],
    active_splits: list[str],
    long_eval_records: list[dict[str, Any]],
) -> dict[str, Any]:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    clips_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ep_stats_by_show: dict[tuple[str, str], dict[str, Any]] = {}

    for res in all_results:
        if res.get("status") != "ok":
            continue
        sp = res["split"]
        slug = res["show_slug"]
        clips_by_split[sp].extend(res["clips"])
        key = (sp, slug)
        if key not in ep_stats_by_show:
            ep_stats_by_show[key] = {
                "split": sp,
                "show_slug": slug,
                "show_name": res["show_name"],
                "episodes": 0,
                "raw_hours": 0.0,
                "trimmed_hours": 0.0,
                "kept_hours": 0.0,
                "clips": 0,
                "drops": defaultdict(int),
            }
        st = ep_stats_by_show[key]
        st["episodes"] += 1
        st["raw_hours"] += res["raw_duration_s"] / 3600.0
        st["trimmed_hours"] += res["trimmed_duration_s"] / 3600.0
        st["kept_hours"] += res["kept_duration_s"] / 3600.0
        st["clips"] += res["clip_count"]
        for dk, dv in res.get("drops", {}).items():
            st["drops"][dk] += dv

    # Write JSONL manifests for every active split
    manifest_paths: dict[str, str] = {}
    for sp in active_splits:
        clips = sorted(clips_by_split[sp], key=lambda c: c["clip_id"])
        out_path = MANIFEST_DIR / f"{sp}_clips.jsonl"
        tmp_path = out_path.with_suffix(".jsonl.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            for c in clips:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        os.replace(tmp_path, out_path)
        manifest_paths[sp] = str(out_path)

    # Load ALL existing manifests on disk (train/val/test) to verify global zero-overlap!
    disk_manifests: dict[str, list[dict[str, Any]]] = {}
    for sp in ("train", "val", "test"):
        p = MANIFEST_DIR / f"{sp}_clips.jsonl"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                disk_manifests[sp] = [json.loads(line) for line in f if line.strip()]
        else:
            disk_manifests[sp] = []

    shows_in_manifest = {
        sp: {c["show_slug"] for c in rows} for sp, rows in disk_manifests.items()
    }
    eps_in_manifest = {
        sp: {c["episode_id"] for c in rows} for sp, rows in disk_manifests.items()
    }

    overlap_tv = shows_in_manifest["train"] & shows_in_manifest["val"]
    overlap_tt = shows_in_manifest["train"] & shows_in_manifest["test"]
    overlap_vt = shows_in_manifest["val"] & shows_in_manifest["test"]
    assert not overlap_tv, f"Show overlap train/val: {overlap_tv}"
    assert not overlap_tt, f"Show overlap train/test: {overlap_tt}"
    assert not overlap_vt, f"Show overlap val/test: {overlap_vt}"

    assert not (eps_in_manifest["train"] & eps_in_manifest["val"])
    assert not (eps_in_manifest["train"] & eps_in_manifest["test"])
    assert not (eps_in_manifest["val"] & eps_in_manifest["test"])

    # Validate quality invariants & uniqueness across all loaded manifests
    all_clips = [c for rows in disk_manifests.values() for c in rows]
    clip_ids = [c["clip_id"] for c in all_clips]
    audio_paths = [c["audio_path"] for c in all_clips]
    assert len(clip_ids) == len(set(clip_ids)), "Duplicate clip_id detected!"
    assert len(audio_paths) == len(set(audio_paths)), "Duplicate audio_path detected!"

    for c in all_clips:
        assert MIN_CLIP_DUR_S - 0.002 <= c["duration_s"] <= MAX_CLIP_DUR_S + 0.002, f"Bad dur: {c}"
        assert c["rms"] >= MIN_RMS - 1e-5, f"Bad rms: {c}"
        assert c["speech_ratio"] >= MIN_SPEECH_RATIO - 1e-4, f"Bad speech_ratio: {c}"

    # Verify >=10 random WAVs across active splits load cleanly with soundfile
    rng = random.Random(42)
    sample_pool = [c for sp in active_splits for c in disk_manifests[sp]]
    sample_n = min(15, len(sample_pool))
    sampled = rng.sample(sample_pool, sample_n) if sample_n > 0 else []
    verified_samples = []
    for c in sampled:
        info = sf.info(c["audio_path"])
        wav, sr = sf.read(c["audio_path"], dtype="float32")
        assert sr == SAMPLE_RATE, f"Bad sr {sr} in {c['audio_path']}"
        assert info.channels == 1, f"Bad channels {info.channels}"
        assert info.subtype == "PCM_16", f"Bad subtype {info.subtype}"
        assert np.all(np.isfinite(wav)), f"Non-finite samples in {c['audio_path']}"
        assert abs(len(wav) / sr - c["duration_s"]) < 0.01, f"Duration mismatch in {c['audio_path']}"
        verified_samples.append(
            {
                "clip_id": c["clip_id"],
                "split": c["split"],
                "duration_s": c["duration_s"],
                "sr": sr,
                "subtype": info.subtype,
                "rms": c["rms"],
                "speech_ratio": c["speech_ratio"],
            }
        )

    # Also verify long audio WAVs
    for r in long_eval_records:
        info = sf.info(r["audio_path"])
        wav, sr = sf.read(r["audio_path"], dtype="float32")
        assert sr == SAMPLE_RATE and info.channels == 1 and info.subtype == "PCM_16"
        assert abs(len(wav) / sr - 180.0) < 0.1

    # Compute duration percentiles for active splits
    durs = np.array([c["duration_s"] for c in sample_pool], dtype=np.float64)
    rms_vals = np.array([c["rms"] for c in sample_pool], dtype=np.float64)
    sr_vals = np.array([c["speech_ratio"] for c in sample_pool], dtype=np.float64)

    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "active_splits": active_splits,
        "manifest_paths": manifest_paths,
        "zero_show_overlap_verified": True,
        "zero_episode_overlap_verified": True,
        "random_wav_checks_passed": len(verified_samples),
        "splits": {},
        "shows": [],
        "clip_stats": {
            "total_clips": int(len(durs)),
            "duration_mean_s": round(float(durs.mean()), 2) if len(durs) else 0,
            "duration_p10_s": round(float(np.percentile(durs, 10)), 2) if len(durs) else 0,
            "duration_p50_s": round(float(np.percentile(durs, 50)), 2) if len(durs) else 0,
            "duration_p90_s": round(float(np.percentile(durs, 90)), 2) if len(durs) else 0,
            "duration_min_s": round(float(durs.min()), 2) if len(durs) else 0,
            "duration_max_s": round(float(durs.max()), 2) if len(durs) else 0,
            "rms_median": round(float(np.median(rms_vals)), 4) if len(rms_vals) else 0,
            "speech_ratio_median": round(float(np.median(sr_vals)), 4) if len(sr_vals) else 0,
        },
        "long_audio_eval": long_eval_records,
    }

    for sp in ("train", "val", "test"):
        rows = disk_manifests[sp]
        show_rows = [v for (k_sp, _), v in ep_stats_by_show.items() if k_sp == sp]
        summary["splits"][sp] = {
            "shows": len({c["show_slug"] for c in rows}),
            "episodes": len({c["episode_id"] for c in rows}),
            "clips": len(rows),
            "kept_hours": round(sum(c["duration_s"] for c in rows) / 3600.0, 3),
            "raw_hours_this_run": round(sum(x["raw_hours"] for x in show_rows), 3),
        }

    for (_, _), st in sorted(ep_stats_by_show.items()):
        summary["shows"].append(
            {
                "split": st["split"],
                "show_slug": st["show_slug"],
                "show_name": st["show_name"],
                "episodes": st["episodes"],
                "raw_hours": round(st["raw_hours"], 3),
                "trimmed_hours": round(st["trimmed_hours"], 3),
                "kept_hours": round(st["kept_hours"], 3),
                "clips": st["clips"],
                "drops": dict(st["drops"]),
            }
        )

    summary_path = MANIFEST_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Download, normalize & Silero-VAD-slice Danish tech podcasts.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Splits to process (default: train val test)",
    )
    parser.add_argument("--dl-workers", type=int, default=10, help="Concurrent download workers")
    parser.add_argument("--vad-workers", type=int, default=16, help="Parallel VAD/ffmpeg worker processes")
    parser.add_argument("--dry-run", action="store_true", help="Print selection plan and exit")
    args = parser.parse_args()

    t_start = time.time()
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    plan_by_split = build_selection_plan(catalog)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    # Print & save selection plan
    log("=== SELECTION PLAN (PRIMARY EPISODES) ===")
    plan_dump: dict[str, Any] = {}
    for sp in args.splits:
        sp_eps = 0
        sp_hrs = 0.0
        plan_dump[sp] = []
        for s_plan in plan_by_split[sp]:
            prim = s_plan["candidates"][: s_plan["quota"]]
            hrs = sum((e.get("duration_s") or 0) for e in prim) / 3600.0
            sp_eps += len(prim)
            sp_hrs += hrs
            log(f"  [{sp:5s}] {s_plan['show_slug']:30s} | n={len(prim):2d} | {hrs:5.2f}h raw")
            plan_dump[sp].append(
                {
                    "show_slug": s_plan["show_slug"],
                    "show_name": s_plan["show_name"],
                    "quota": s_plan["quota"],
                    "primary_episodes": [
                        {
                            "episode_id": e["episode_id"],
                            "pub_date": e.get("pub_date"),
                            "duration_s": e.get("duration_s"),
                            "title": e.get("title"),
                        }
                        for e in prim
                    ],
                }
            )
        log(f"  --> {sp.upper()} TOTAL: {sp_eps} episodes, {sp_hrs:.2f} hours raw")

    (MANIFEST_DIR / "selection_plan.json").write_text(
        json.dumps(plan_dump, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.dry_run:
        log("Dry run complete.")
        return 0

    # Phase 1: Parallel Downloads (parallelized by show to respect per-host politeness while fast)
    show_plans = [s_plan for sp in args.splits for s_plan in plan_by_split[sp]]
    log(f"\n=== PHASE 1: DOWNLOADING ({len(show_plans)} shows, {args.dl_workers} workers) ===")
    ready_episodes: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.dl_workers) as pool:
        futs = [pool.submit(download_show_quota, sp_item) for sp_item in show_plans]
        for fut in concurrent.futures.as_completed(futs):
            ready_episodes.extend(fut.result())

    ready_episodes.sort(key=lambda x: (x["split"], x["show_slug"], x["episode_id"]))
    dl_hrs = sum((e.get("probed_duration_s") or 0) for e in ready_episodes) / 3600.0
    log(
        f"Phase 1 complete: {len(ready_episodes)} episodes ready ({dl_hrs:.2f}h raw) "
        f"in {time.time() - t_start:.1f}s"
    )

    # Phase 2: Parallel Decode + Trim + Silero VAD + Merge + Quality Filter + Slice
    log(
        f"\n=== PHASE 2: FFMPEG + SILERO VAD + SLICING "
        f"({len(ready_episodes)} episodes, {args.vad_workers} CPU workers) ==="
    )
    TMP_WAV_DIR.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []
    t_vad = time.time()
    done_cnt = 0

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.vad_workers, initializer=_init_vad_worker
    ) as pool:
        futs = {pool.submit(process_one_episode, ep): ep for ep in ready_episodes}
        for fut in concurrent.futures.as_completed(futs):
            done_cnt += 1
            res = fut.result()
            all_results.append(res)
            if res.get("status") == "ok":
                tag = " [RESUMED]" if res.get("resumed") else ""
                log(
                    f"  [{done_cnt:3d}/{len(ready_episodes)}] OK  [{res['split']}/{res['show_slug']}] "
                    f"{res['episode_id']} -> {res['clip_count']} clips "
                    f"({res['kept_duration_s']/60:.1f}m / {res['raw_duration_s']/60:.1f}m raw, "
                    f"drops={res['drops']}, {res['elapsed_s']:.1f}s){tag}"
                )
            else:
                log(
                    f"  [{done_cnt:3d}/{len(ready_episodes)}] ERR {res.get('episode_id')}: "
                    f"{res.get('error')}"
                )

    errors = [r for r in all_results if r.get("status") != "ok"]
    log(
        f"Phase 2 complete in {time.time() - t_vad:.1f}s "
        f"({len(all_results) - len(errors)} ok, {len(errors)} errors)"
    )

    # Clean up empty tmp_wav directory if empty
    try:
        for leftover in TMP_WAV_DIR.glob("*.wav"):
            leftover.unlink()
    except OSError:
        pass

    # Phase 3: Extract 2 continuous 180s test long-audio eval segments (when test is active)
    long_eval_records: list[dict[str, Any]] = []
    if "test" in args.splits:
        log("\n=== PHASE 3: EXTRACTING 2x 180s TEST LONG-AUDIO EVAL SEGMENTS ===")
        test_ready = [e for e in ready_episodes if e["split"] == "test"]
        long_eval_records = extract_long_audio_eval(test_ready)

    # Phase 4: Assemble JSONL manifests and verify everything
    log("\n=== PHASE 4: ASSEMBLING MANIFESTS & VERIFYING ===")
    summary = assemble_and_verify(all_results, args.splits, long_eval_records)

    log("\n=== FINAL SUMMARY ===")
    for sp, st in summary["splits"].items():
        log(
            f"  {sp:5s}: shows={st['shows']:2d} | eps={st['episodes']:2d} | "
            f"clips={st['clips']:5d} | kept={st['kept_hours']:6.2f}h | raw_run={st['raw_hours_this_run']:6.2f}h"
        )
    cs = summary["clip_stats"]
    log(
        f"  Clip stats: n={cs['total_clips']} | mean={cs['duration_mean_s']}s | "
        f"p10={cs['duration_p10_s']}s | p50={cs['duration_p50_s']}s | p90={cs['duration_p90_s']}s | "
        f"min={cs['duration_min_s']}s | max={cs['duration_max_s']}s | "
        f"med_rms={cs['rms_median']} | med_speech_ratio={cs['speech_ratio_median']}"
    )
    log(
        f"  Verified: zero_show_overlap={summary['zero_show_overlap_verified']} | "
        f"random_wav_checks_passed={summary['random_wav_checks_passed']} | "
        f"total_elapsed={time.time() - t_start:.1f}s"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
