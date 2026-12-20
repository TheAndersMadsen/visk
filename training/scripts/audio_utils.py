import io
import math
import os
import re
import subprocess
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

PUNCT_RE = re.compile(r"[.,!?;:]")
END_PUNCT_RE = re.compile(r"[.!?]$")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    if text is None:
        return ""
    return WHITESPACE_RE.sub(" ", str(text)).strip()


def has_punctuation(text: str) -> bool:
    return bool(PUNCT_RE.search(text or ""))


def ends_with_punctuation(text: str) -> bool:
    return bool(END_PUNCT_RE.search((text or "").strip()))


def frame_snr_db(x: np.ndarray, sr: int = 16000) -> float:
    fl = int(0.025 * sr)
    hop = int(0.010 * sr)
    if len(x) < fl * 4:
        return 0.0
    n_frames = (len(x) - fl) // hop + 1
    # Vectorized frame RMS via strided view
    idx = np.arange(fl)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = x[idx]
    energies = np.sqrt(np.mean(frames * frames, axis=1))
    speech = float(np.percentile(energies, 90))
    noise = float(np.percentile(energies, 15)) + 1e-9
    return float(20.0 * np.log10((speech + 1e-9) / noise))


def read_parquet_audio_rows(parquet_path: str, wanted_rows: set[int], audio_col: str = "audio") -> dict[int, bytes]:
    """
    Stream a parquet file in small batches (128 rows) and extract raw audio bytes
    only for row indices in wanted_rows. Immune to PyArrow 2GB binary offset overflow!
    """
    out: dict[int, bytes] = {}
    if not wanted_rows:
        return out
    pf = pq.ParquetFile(parquet_path)
    max_row = max(wanted_rows)
    row_offset = 0
    for batch in pf.iter_batches(batch_size=128, columns=[audio_col]):
        n = batch.num_rows
        if row_offset > max_row:
            break
        hits = [r for r in range(row_offset, row_offset + n) if r in wanted_rows]
        if hits:
            col = batch.column(0)
            for r in hits:
                val = col[r - row_offset].as_py()
                if isinstance(val, dict) and val.get("bytes"):
                    out[r] = val["bytes"]
        row_offset += n
        if len(out) == len(wanted_rows):
            break
    return out


def decode_audio_bytes(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode audio bytes to float32 array and sample rate via soundfile, falling back to ffmpeg."""
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        return data, int(sr)
    except Exception:
        proc = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "wav", "-acodec", "pcm_f32le", "pipe:1"
            ],
            input=audio_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        data, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
        return data, int(sr)


def normalize_and_verify_audio(
    audio_bytes: bytes,
    out_wav_path: str,
    min_dur: float = 2.0,
    max_dur: float = 26.0,
    min_rms: float = 0.008,
    max_clip_ratio: float = 0.05,
    target_sr: int = 16000,
    normalize_low_gain: bool = False,
    min_raw_rms_for_gain: float = 0.0003,
    min_snr_db_for_gain: float = 12.0,
    target_gain_rms: float = 0.06,
) -> dict | None:
    """
    Decode, convert to 16 kHz mono PCM16 WAV, and check quality gates.
    When normalize_low_gain=True (for low-preamp studio float OGG corpora like CoRal-v3 conversation),
    clean speech clips with raw_rms in [min_raw_rms_for_gain, 0.05) and frame SNR >= min_snr_db_for_gain
    are linearly gain-normalized in float32 before PCM16 export (peak capped at 0.85, zero clipping).
    """
    if os.path.exists(out_wav_path) and os.path.getsize(out_wav_path) > 1000:
        try:
            info = sf.info(out_wav_path)
            if info.samplerate == target_sr and info.channels == 1 and info.subtype == "PCM_16":
                x, sr = sf.read(out_wav_path, dtype="float32", always_2d=False)
                dur = len(x) / float(sr)
                rms = float(np.sqrt(np.mean(x * x))) if len(x) > 0 else 0.0
                clip = float(np.mean(np.abs(x) >= 0.99)) if len(x) > 0 else 1.0
                if min_dur <= dur <= max_dur and rms >= min_rms and clip <= max_clip_ratio:
                    return {
                        "duration_s": round(dur, 4),
                        "rms": round(rms, 6),
                        "peak_clip_ratio": round(clip, 6),
                        "audio_path": os.path.abspath(out_wav_path),
                    }
        except Exception:
            pass

    try:
        x, sr = decode_audio_bytes(audio_bytes)
    except Exception:
        return None

    if x is None or x.size == 0:
        return None

    if x.ndim > 1:
        x = np.mean(x, axis=1, dtype=np.float32)
    else:
        x = np.asarray(x, dtype=np.float32)

    if not np.all(np.isfinite(x)):
        return None

    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
        sr = target_sr

    dur = len(x) / float(sr)
    if not (min_dur <= dur <= max_dur):
        return None

    raw_rms = float(np.sqrt(np.mean(x * x)))
    if normalize_low_gain:
        if raw_rms < min_raw_rms_for_gain:
            return None
        snr = frame_snr_db(x, sr)
        if snr < min_snr_db_for_gain:
            return None
        if raw_rms < 0.05:
            peak = float(np.max(np.abs(x)))
            if peak <= 1e-6:
                return None
            gain = min(target_gain_rms / raw_rms, 0.85 / peak)
            x = (x * gain).astype(np.float32)

    rms = float(np.sqrt(np.mean(x * x)))
    if rms < min_rms:
        return None

    clip = float(np.mean(np.abs(x) >= 0.99))
    if clip > max_clip_ratio:
        return None

    x_clamped = np.clip(x, -1.0, 1.0)
    os.makedirs(os.path.dirname(out_wav_path), exist_ok=True)
    tmp_path = out_wav_path + f".tmp.{os.getpid()}.wav"
    sf.write(tmp_path, x_clamped, target_sr, subtype="PCM_16", format="WAV")
    os.replace(tmp_path, out_wav_path)

    return {
        "duration_s": round(dur, 4),
        "rms": round(rms, 6),
        "peak_clip_ratio": round(clip, 6),
        "audio_path": os.path.abspath(out_wav_path),
    }


def make_manifest_record(
    clip_id: str,
    split: str,
    source: str,
    language: str,
    text: str,
    speaker_id: str,
    audio_meta: dict,
) -> dict:
    t = clean_text(text)
    return {
        "clip_id": str(clip_id),
        "split": str(split),
        "source": str(source),
        "language": str(language),
        "text": t,
        "has_punctuation": has_punctuation(t),
        "speaker_id": str(speaker_id),
        "duration_s": float(audio_meta["duration_s"]),
        "rms": float(audio_meta["rms"]),
        "audio_path": str(audio_meta["audio_path"]),
    }
